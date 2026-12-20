//! The FP16 copy of a quantized layer's first and most recent rows
//! ([`model_io::keeps_recent_rows`]), and the one-layer FP16 scratch attention
//! reads the packed rows back into.
//!
//! Every row is packed when it is written, so the FP16 copy is never the only
//! one: a position it no longer holds (aged out, or overwritten before a
//! rewind) is read from the packed cache instead.

use metal::{Device, MTLResourceOptions};
use model_io::{ArchConfig, KV_RECENT_FIRST_ROWS, KV_RECENT_WINDOW};

use super::KvCacheManager;

pub(super) struct RecentRows {
    /// Per layer, `[slots, num_kv_heads, head_dim]` FP16; `None` on a layer
    /// that is not quantized.
    k: Vec<Option<metal::Buffer>>,
    v: Vec<Option<metal::Buffer>>,
    row_bytes: usize,
    /// The position each slot was last claimed for. One copy serves every
    /// layer, since a pass writes them all.
    held: Vec<Option<usize>>,
    unpacked_k: metal::Buffer,
    unpacked_v: metal::Buffer,
}

/// Where attention over `[0, end)` finds each row: FP16 below `first`, packed
/// over `[first, recent)`, FP16 from `recent` up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecentSplit {
    pub first: usize,
    pub recent: usize,
}

/// Slot of `position`: the first rows keep their own, the rest share a ring.
fn slot(position: usize, slots: usize) -> usize {
    if position < slots {
        position
    } else {
        KV_RECENT_FIRST_ROWS + (position - KV_RECENT_FIRST_ROWS) % KV_RECENT_WINDOW
    }
}

impl RecentRows {
    pub(super) fn new(
        device: &Device,
        arch: &ArchConfig,
        max_context: usize,
        quant: &[Option<(u8, u8)>],
    ) -> Self {
        let slots = max_context.min(KV_RECENT_FIRST_ROWS + KV_RECENT_WINDOW);
        let row_bytes = arch.num_full_kv_heads as usize * arch.full_head_dim as usize * 2;
        let buffer = |rows: usize| {
            device.new_buffer(
                (rows * row_bytes).max(1) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let per_layer = || quant.iter().map(|q| q.map(|_| buffer(slots))).collect();
        Self {
            k: per_layer(),
            v: per_layer(),
            row_bytes,
            held: vec![None; slots],
            unpacked_k: buffer(max_context),
            unpacked_v: buffer(max_context),
        }
    }

    pub(super) fn buffers(&self) -> impl Iterator<Item = &metal::Buffer> {
        let rows = self.k.iter().chain(&self.v).flatten();
        rows.chain([&self.unpacked_k, &self.unpacked_v])
    }

    /// The oldest position from which every row up to `end` is still held.
    fn split(&self, end: usize) -> RecentSplit {
        let slots = self.held.len();
        let holds = |p: usize| self.held[slot(p, slots)] == Some(p);
        let mut recent = end;
        while recent > 0 && holds(recent - 1) {
            recent -= 1;
        }
        let mut first = 0;
        while first < KV_RECENT_FIRST_ROWS.min(recent) && holds(first) {
            first += 1;
        }
        RecentSplit { first, recent }
    }
}

impl KvCacheManager {
    /// Whether the quantized layers keep recent rows in FP16.
    pub fn keeps_recent_rows(&self) -> bool {
        self.recent.is_some()
    }

    /// Marks `[start, start + count)` as the rows the next pass writes. Call
    /// it before encoding the pass: the slots stop standing for the positions
    /// they held, so a pass that fails cannot leave an overwritten row
    /// readable. No-op without recent rows.
    pub fn claim_recent_rows(&mut self, start: usize, count: usize) {
        self.validate_range(start, count);
        if let Some(recent) = &mut self.recent {
            assert!(
                count <= KV_RECENT_WINDOW,
                "a pass would overwrite its own rows"
            );
            let slots = recent.held.len();
            for position in start..start + count {
                recent.held[slot(position, slots)] = Some(position);
            }
        }
    }

    /// How many rows from `position` on sit in consecutive slots, which is
    /// the widest pass an M-row projection can write in one dispatch.
    /// `usize::MAX` without recent rows.
    pub fn recent_run(&self, position: usize) -> usize {
        self.recent.as_ref().map_or(usize::MAX, |recent| {
            let slots = recent.held.len();
            slots - slot(position, slots)
        })
    }

    /// The FP16 K and V slots `position` writes on a quantized `layer`, as
    /// `(k, v, byte offset)`.
    pub fn recent_slot(
        &self,
        layer: usize,
        position: usize,
    ) -> Option<(&metal::Buffer, &metal::Buffer, usize)> {
        let recent = self.recent.as_ref()?;
        let offset = slot(position, recent.held.len()) * recent.row_bytes;
        Some((recent.k[layer].as_ref()?, recent.v[layer].as_ref()?, offset))
    }

    /// The slot index of `position`, for a reader that addresses rows.
    pub fn recent_slot_index(&self, position: usize) -> Option<usize> {
        Some(slot(position, self.recent.as_ref()?.held.len()))
    }

    /// Where attention over `[0, end)` reads each row from.
    pub fn recent_split(&self, end: usize) -> Option<RecentSplit> {
        Some(self.recent.as_ref()?.split(end))
    }

    /// The one-layer FP16 K and V scratch, linear from position 0. Every
    /// quantized layer shares it, so it is only valid until the next layer.
    pub fn unpacked_rows(&self) -> Option<(&metal::Buffer, &metal::Buffer)> {
        let recent = self.recent.as_ref()?;
        Some((&recent.unpacked_k, &recent.unpacked_v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(slots: usize) -> RecentRows {
        let device = Device::system_default().expect("metal");
        let buffer = || device.new_buffer(1, MTLResourceOptions::StorageModeShared);
        RecentRows {
            k: Vec::new(),
            v: Vec::new(),
            row_bytes: 1,
            held: vec![None; slots],
            unpacked_k: buffer(),
            unpacked_v: buffer(),
        }
    }

    fn claim(r: &mut RecentRows, range: std::ops::Range<usize>) {
        let slots = r.held.len();
        range.for_each(|p| r.held[slot(p, slots)] = Some(p));
    }

    #[test]
    fn split_follows_the_ring_and_falls_back_after_a_rewind() {
        const SLOTS: usize = KV_RECENT_FIRST_ROWS + KV_RECENT_WINDOW;
        let mut r = rows(SLOTS);
        claim(&mut r, 0..SLOTS);
        // Nothing has aged out: all FP16.
        assert_eq!(
            r.split(SLOTS),
            RecentSplit {
                first: 0,
                recent: 0
            }
        );

        const END: usize = 4 * SLOTS;
        claim(&mut r, SLOTS..END);
        let want = RecentSplit {
            first: KV_RECENT_FIRST_ROWS,
            recent: END - KV_RECENT_WINDOW,
        };
        assert_eq!(r.split(END), want);

        // Back 100 rows: the ring starts where it did, and the rows it lost
        // to those 100 are only in the packed cache.
        const BACK: usize = END - 100;
        assert_eq!(r.split(BACK).recent, END - KV_RECENT_WINDOW);
        // Rewriting one takes the slot of a row that is already gone.
        claim(&mut r, BACK..BACK + 1);
        assert_eq!(r.split(BACK + 1).recent, END - KV_RECENT_WINDOW);
        // Past the ring entirely: every row but the first few is packed.
        assert_eq!(
            r.split(2 * SLOTS),
            RecentSplit {
                first: KV_RECENT_FIRST_ROWS,
                recent: 2 * SLOTS
            }
        );
    }
}
