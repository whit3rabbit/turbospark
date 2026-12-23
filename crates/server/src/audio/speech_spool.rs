//! Decouples speech synthesis from how fast the client reads it.
//!
//! The model worker holds the process-wide heavy-work permit until the last
//! sample leaves it, and its channel is two chunks deep. Pulled directly by
//! the response body, that tied the permit to the client: one playing the
//! audio as it arrived kept every other audio model waiting for the whole
//! playback, and one that stopped reading kept them waiting for good. So a
//! task takes the audio as fast as it is made and holds what the client has
//! not read yet, as the non-streaming response always did.

use std::collections::VecDeque;
use std::io;
use std::time::Duration;

use axum::body::Bytes;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_stream::wrappers::ReceiverStream;

use super::{pcm_s16le, AudioError};

type Chunks = mpsc::Receiver<Result<Vec<f32>, AudioError>>;

#[derive(Clone, Copy)]
struct Limits {
    /// Unread audio held for one client. Past it the worker waits, and with
    /// it the permit, so this is sized to hold a whole request: 46 minutes at
    /// 24 kHz or 25 at 44.1 kHz, against the 4096 characters one may carry.
    max_held: usize,
    /// How long a client may take nothing while audio waits for it. The
    /// socket buffers hide steady reading behind bursts: a few megabytes of
    /// them is over a minute of audio, so the limit sits well above that.
    stall: Duration,
}

const LIMITS: Limits = Limits {
    max_held: 128 << 20,
    stall: Duration::from_secs(180),
};

/// The response body for `first` and then `chunks`, as s16le PCM.
pub(super) fn spool(
    first: Option<Vec<f32>>,
    chunks: Chunks,
) -> ReceiverStream<Result<Bytes, io::Error>> {
    spool_with(LIMITS, first, chunks)
}

fn spool_with(
    limits: Limits,
    first: Option<Vec<f32>>,
    chunks: Chunks,
) -> ReceiverStream<Result<Bytes, io::Error>> {
    let (tx, rx) = mpsc::channel(1);
    tokio::spawn(run(limits, first, chunks, tx));
    ReceiverStream::new(rx)
}

/// Dropping `chunks`, on every return, is what tells the provider to stop.
async fn run(
    limits: Limits,
    first: Option<Vec<f32>>,
    mut chunks: Chunks,
    tx: mpsc::Sender<Result<Bytes, io::Error>>,
) {
    let pcm = |samples: Vec<f32>| Bytes::from(pcm_s16le(&samples));
    let mut unread: VecDeque<Bytes> = first.map(pcm).into_iter().collect();
    let mut held: usize = unread.iter().map(Bytes::len).sum();
    let mut failure = None;
    let mut producing = true;
    let mut deadline = Instant::now() + limits.stall;
    while producing || !unread.is_empty() {
        tokio::select! {
            slot = tx.reserve(), if !unread.is_empty() => {
                // An error is the body dropped: the client went away.
                let (Ok(slot), Some(chunk)) = (slot, unread.pop_front()) else {
                    return;
                };
                held -= chunk.len();
                slot.send(Ok(chunk));
                deadline = Instant::now() + limits.stall;
            }
            // `reserve` reports this too, but only while something is unread.
            _ = tx.closed(), if unread.is_empty() => return,
            next = chunks.recv(), if producing && held < limits.max_held => match next {
                Some(Ok(samples)) => {
                    if unread.is_empty() {
                        deadline = Instant::now() + limits.stall;
                    }
                    let chunk = pcm(samples);
                    held += chunk.len();
                    unread.push_back(chunk);
                }
                Some(Err(e)) => {
                    failure = Some(io::Error::other(format!("{e:?}")));
                    producing = false;
                }
                None => producing = false,
            },
            _ = tokio::time::sleep_until(deadline), if !unread.is_empty() => {
                failure = Some(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "the client stopped reading the audio",
                ));
                break;
            }
        }
    }
    // Released before the last send, which waits on a stalled client too.
    drop(chunks);
    drop(unread);
    // The body must end in an error, not a clean end that reads as complete.
    if let Some(e) = failure {
        let _ = tx.send(Err(e)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_stream::StreamExt;

    const CHUNK: usize = 1000;

    fn limits(chunks_held: usize, stall: Duration) -> Limits {
        Limits {
            max_held: chunks_held * CHUNK * 2,
            stall,
        }
    }

    /// `n` chunks through a two-deep channel, as the real provider sends them.
    fn synthesis(n: usize) -> (Chunks, tokio::task::JoinHandle<usize>) {
        let (tx, rx) = mpsc::channel(2);
        let worker = tokio::spawn(async move {
            for i in 0..n {
                if tx.send(Ok(vec![i as f32 / n as f32; CHUNK])).await.is_err() {
                    return i;
                }
            }
            n
        });
        (rx, worker)
    }

    async fn finished(worker: tokio::task::JoinHandle<usize>) -> usize {
        tokio::time::timeout(Duration::from_secs(20), worker)
            .await
            .expect("synthesis is still waiting on the client")
            .unwrap()
    }

    #[tokio::test]
    async fn synthesis_finishes_while_the_client_reads_nothing_and_no_audio_is_lost() {
        let (rx, worker) = synthesis(50);
        let mut body = spool_with(limits(100, Duration::from_secs(60)), None, rx);
        assert_eq!(finished(worker).await, 50);
        let mut bytes = Vec::new();
        while let Some(chunk) = body.next().await {
            bytes.extend_from_slice(&chunk.expect("no failure"));
        }
        let expected: Vec<u8> = (0..50)
            .flat_map(|i| pcm_s16le(&[i as f32 / 50.0; CHUNK]))
            .collect();
        assert!(bytes == expected, "the audio arrives complete and in order");
    }

    /// Longer than the buffer, read steadily, each read well inside the stall
    /// limit but the whole playback well past it.
    #[tokio::test]
    async fn a_slow_reader_gets_every_sample_of_audio_longer_than_the_buffer() {
        let (rx, worker) = synthesis(40);
        let mut body = spool_with(limits(2, Duration::from_millis(1000)), None, rx);
        let mut bytes = 0;
        while let Some(chunk) = body.next().await {
            bytes += chunk.expect("a reading client is never cut off").len();
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(bytes, 40 * CHUNK * 2);
        assert_eq!(finished(worker).await, 40);
    }

    #[tokio::test]
    async fn a_stalled_reader_stops_synthesis_and_sees_an_error_not_an_end() {
        let (rx, worker) = synthesis(1000);
        let mut body = spool_with(limits(2, Duration::from_millis(200)), None, rx);
        assert!(finished(worker).await < 1000, "synthesis was cancelled");
        let mut last = None;
        while let Some(chunk) = body.next().await {
            last = Some(chunk.is_err());
        }
        assert_eq!(last, Some(true), "a cut stream must not look complete");
    }

    #[tokio::test]
    async fn dropping_the_body_stops_synthesis_between_chunks() {
        let (tx, rx) = mpsc::channel(2);
        let body = spool_with(limits(2, Duration::from_secs(60)), None, rx);
        drop(body);
        tokio::time::timeout(Duration::from_secs(20), tx.closed())
            .await
            .expect("the provider learns the client is gone with nothing to send");
    }
}
