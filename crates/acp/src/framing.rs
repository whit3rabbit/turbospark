//! Newline-delimited frame reader with a hard size bound.
//!
//! ACP over stdio is one JSON message per line. `BufRead::read_line` would
//! buffer an unbounded line, so a hostile or broken client could make the
//! adapter allocate without limit. This reader stops accumulating at `max`,
//! discards the rest of the line, and reports the frame as oversized so the
//! caller can answer with an error and keep the stream aligned. While
//! discarding it still picks out which request the line was answering, in
//! constant memory, so that request can fail now instead of timing out.

use std::io::{self, BufRead};

#[derive(Debug, PartialEq, Eq)]
pub enum Frame {
    /// One complete line, without its terminator. Never empty.
    Line(Vec<u8>),
    /// A line longer than the bound. Its bytes were discarded. `reply_to` is
    /// the raw JSON id when the line was a response (an `id` and no `method`).
    Oversized { reply_to: Option<String> },
    /// End of input.
    Eof,
}

/// Longest top-level key or id worth remembering. Our own request ids are
/// integers, so anything longer cannot be a reply to us.
const MAX_TOKEN: usize = 32;

/// Finds the top-level `id` and `method` of a JSON object fed in pieces,
/// whatever the key order, keeping at most [`MAX_TOKEN`] bytes. It does not
/// validate: a malformed line yields an id that matches no pending request.
#[derive(Default)]
struct EnvelopeScan {
    depth: usize,
    in_string: bool,
    escaped: bool,
    /// True between a top-level `:` and the `,` or `}` that ends its value.
    in_value: bool,
    token: Vec<u8>,
    token_too_long: bool,
    key: Vec<u8>,
    id: Option<Vec<u8>>,
    has_method: bool,
}

impl EnvelopeScan {
    fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.step(b);
        }
    }

    fn step(&mut self, b: u8) {
        if self.in_string {
            self.keep(b);
            if self.escaped {
                self.escaped = false;
            } else if b == b'\\' {
                self.escaped = true;
            } else if b == b'"' {
                self.in_string = false;
            }
            return;
        }
        match b {
            b'"' => {
                self.in_string = true;
                self.keep(b);
            }
            b'{' | b'[' => {
                self.depth += 1;
                // A nested value is not an id we ever sent.
                self.token_too_long |= self.depth > 1;
            }
            b'}' | b']' => {
                if self.depth == 1 {
                    self.end_value();
                }
                self.depth = self.depth.saturating_sub(1);
            }
            b':' if self.depth == 1 && !self.in_value => {
                self.key = self.take_token().unwrap_or_default();
                self.has_method |= self.key == b"\"method\"";
                self.in_value = true;
            }
            b',' if self.depth == 1 => self.end_value(),
            _ if b.is_ascii_whitespace() => {}
            _ => self.keep(b),
        }
    }

    fn keep(&mut self, b: u8) {
        if self.depth != 1 {
            return;
        }
        if self.token.len() < MAX_TOKEN {
            self.token.push(b);
        } else {
            self.token_too_long = true;
        }
    }

    fn take_token(&mut self) -> Option<Vec<u8>> {
        let token = std::mem::take(&mut self.token);
        (!std::mem::take(&mut self.token_too_long)).then_some(token)
    }

    fn end_value(&mut self) {
        let value = self.take_token();
        if self.in_value && self.key == b"\"id\"" {
            self.id = value;
        }
        self.in_value = false;
    }

    fn reply_to(self) -> Option<String> {
        if self.has_method {
            return None;
        }
        self.id.and_then(|id| String::from_utf8(id).ok())
    }
}

pub fn read_frame<R: BufRead>(reader: &mut R, max: usize) -> io::Result<Frame> {
    let mut buf: Vec<u8> = Vec::new();
    let mut oversized: Option<EnvelopeScan> = None;
    loop {
        let chunk = match reader.fill_buf() {
            Ok(c) => c,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if chunk.is_empty() {
            // EOF. A final line without a newline still counts.
            return Ok(if let Some(scan) = oversized {
                Frame::Oversized {
                    reply_to: scan.reply_to(),
                }
            } else if buf.is_empty() {
                Frame::Eof
            } else {
                Frame::Line(buf)
            });
        }
        let (take, found_newline) = match chunk.iter().position(|&b| b == b'\n') {
            Some(i) => (i, true),
            None => (chunk.len(), false),
        };
        if let Some(scan) = oversized.as_mut() {
            scan.feed(&chunk[..take]);
        } else if buf.len() + take > max {
            let mut scan = EnvelopeScan::default();
            scan.feed(&buf);
            scan.feed(&chunk[..take]);
            oversized = Some(scan);
            buf = Vec::new();
        } else {
            buf.extend_from_slice(&chunk[..take]);
        }
        let consume = take + usize::from(found_newline);
        reader.consume(consume);
        if found_newline {
            if let Some(scan) = oversized {
                return Ok(Frame::Oversized {
                    reply_to: scan.reply_to(),
                });
            }
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            if buf.is_empty() {
                // Blank line: keep reading.
                continue;
            }
            return Ok(Frame::Line(buf));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn splits_lines_and_skips_blanks() {
        let mut r = Cursor::new(b"{\"a\":1}\n\n\r\n{\"b\":2}\r\n".to_vec());
        assert_eq!(
            read_frame(&mut r, 100).unwrap(),
            Frame::Line(b"{\"a\":1}".to_vec())
        );
        assert_eq!(
            read_frame(&mut r, 100).unwrap(),
            Frame::Line(b"{\"b\":2}".to_vec())
        );
        assert_eq!(read_frame(&mut r, 100).unwrap(), Frame::Eof);
    }

    #[test]
    fn oversized_line_is_discarded_and_stream_realigns() {
        let mut data = vec![b'x'; 50];
        data.push(b'\n');
        data.extend_from_slice(b"ok\n");
        let mut r = Cursor::new(data);
        assert_eq!(
            read_frame(&mut r, 10).unwrap(),
            Frame::Oversized { reply_to: None }
        );
        assert_eq!(read_frame(&mut r, 10).unwrap(), Frame::Line(b"ok".to_vec()));
    }

    #[test]
    fn exactly_at_bound_is_accepted() {
        let mut data = vec![b'x'; 10];
        data.push(b'\n');
        let mut r = Cursor::new(data);
        assert_eq!(read_frame(&mut r, 10).unwrap(), Frame::Line(vec![b'x'; 10]));
    }

    #[test]
    fn oversized_across_small_buffer_chunks() {
        // A 4-byte BufReader forces many fill_buf calls per line.
        let mut data = vec![b'y'; 100];
        data.push(b'\n');
        data.extend_from_slice(b"z\n");
        let mut r = std::io::BufReader::with_capacity(4, Cursor::new(data));
        assert_eq!(
            read_frame(&mut r, 10).unwrap(),
            Frame::Oversized { reply_to: None }
        );
        assert_eq!(read_frame(&mut r, 10).unwrap(), Frame::Line(b"z".to_vec()));
    }

    #[test]
    fn an_oversized_reply_names_the_request_it_answers() {
        let pad = "p".repeat(200);
        let cases = [
            // The usual order, and the id after the large value.
            (
                format!(r#"{{"jsonrpc":"2.0","id":7,"result":{{"content":"{pad}"}}}}"#),
                Some("7"),
            ),
            (
                format!(r#"{{"result":{{"content":"{pad}"}}, "id" : 42 , "jsonrpc":"2.0"}}"#),
                Some("42"),
            ),
            (format!(r#"{{"id":"a","result":"{pad}"}}"#), Some("\"a\"")),
            // Requests are not replies, wherever `method` sits.
            (
                format!(r#"{{"id":7,"method":"session/prompt","params":"{pad}"}}"#),
                None,
            ),
            (
                format!(r#"{{"id":7,"params":"{pad}","method":"session/prompt"}}"#),
                None,
            ),
            // File text that looks like an envelope is only file text.
            (
                format!(r#"{{"result":{{"id":9,"content":"\",\"id\":9,{pad}"}},"id":3}}"#),
                Some("3"),
            ),
            (
                format!(r#"{{"result":{{"id":9,"method":"x","content":"{pad}"}}}}"#),
                None,
            ),
            // A huge or nested id is not one of ours and is not buffered.
            (format!(r#"{{"id":"{pad}","result":1}}"#), None),
            (format!(r#"{{"id":[7],"result":"{pad}"}}"#), None),
        ];
        for (line, want) in cases {
            for cap in [3, 4096] {
                let data = format!("{line}\nnext\n").into_bytes();
                let mut r = std::io::BufReader::with_capacity(cap, Cursor::new(data));
                assert_eq!(
                    read_frame(&mut r, 100).unwrap(),
                    Frame::Oversized {
                        reply_to: want.map(str::to_string)
                    },
                    "{line}"
                );
                assert_eq!(
                    read_frame(&mut r, 100).unwrap(),
                    Frame::Line(b"next".to_vec())
                );
            }
        }
    }

    #[test]
    fn unterminated_final_line_counts() {
        let mut r = Cursor::new(b"tail".to_vec());
        assert_eq!(
            read_frame(&mut r, 100).unwrap(),
            Frame::Line(b"tail".to_vec())
        );
        assert_eq!(read_frame(&mut r, 100).unwrap(), Frame::Eof);
    }
}
