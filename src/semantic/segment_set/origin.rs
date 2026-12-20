//! Where a compacted segment's slots came from: `segments/<id>.origin`.
//!
//! A server's retrain release assigns a list to every slot of the segments it published
//! (a base and its deltas); a compaction on a device renumbers those slots into a segment
//! the server never saw. The compaction writes this file beside its segment, naming each
//! slot's published segment and slot — composed through earlier compactions — so a later
//! retrain can still find every slot's list.
//!
//! ```text
//! "OXVORIG1"
//! segment id [16], slots u32         the segment it describes
//! sources u32, runs u32
//! sources × (segment id [16], slots u32)
//! runs × (source u32, first slot u32, length u32)   consecutive slots from slot 0
//! CRC-32 of everything before, u32
//! ```
//!
//! Little-endian. It goes with its segment's other files.

use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"OXVORIG1";
const HEAD: usize = 8 + 16 + 4 + 4 + 4;
const SOURCE: usize = 20;
const RUN: usize = 12;

/// Each slot's published segment and slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Origin {
    pub segment_id: [u8; 16],
    pub slots: u32,
    /// The published segments, with their slot counts.
    pub sources: Vec<([u8; 16], u32)>,
    runs: Vec<(u32, u32, u32)>,
    /// The first slot of each run.
    starts: Vec<u32>,
}

/// The origin file beside `segment`.
pub(crate) fn origin_path(segment: &Path) -> PathBuf {
    segment.with_extension("origin")
}

impl Origin {
    /// The origin of a segment whose slots are `from`, each a `(source, slot)` of `sources`.
    pub fn from_slots(
        segment_id: [u8; 16],
        sources: Vec<([u8; 16], u32)>,
        from: impl IntoIterator<Item = (u32, u32)>,
    ) -> Self {
        let mut runs: Vec<(u32, u32, u32)> = Vec::new();
        let mut slots = 0u32;
        for (source, slot) in from {
            match runs.last_mut() {
                Some(run) if run.0 == source && run.1 + run.2 == slot => run.2 += 1,
                _ => runs.push((source, slot, 1)),
            }
            slots += 1;
        }
        let starts = starts(&runs);
        Self {
            segment_id,
            slots,
            sources,
            runs,
            starts,
        }
    }

    /// The same slots' origin for segment `segment_id`: one written again under another id.
    pub fn renamed(&self, segment_id: [u8; 16]) -> Self {
        Self {
            segment_id,
            ..self.clone()
        }
    }

    /// Slot `slot`'s source and slot there.
    pub fn lookup(&self, slot: u32) -> Option<(u32, u32)> {
        let at = self
            .starts
            .partition_point(|&start| start <= slot)
            .checked_sub(1)?;
        let (source, first, len) = self.runs[at];
        let offset = slot - self.starts[at];
        (offset < len).then_some((source, first + offset))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out =
            Vec::with_capacity(HEAD + SOURCE * self.sources.len() + RUN * self.runs.len() + 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.segment_id);
        out.extend_from_slice(&self.slots.to_le_bytes());
        out.extend_from_slice(&(self.sources.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.runs.len() as u32).to_le_bytes());
        for (id, slots) in &self.sources {
            out.extend_from_slice(id);
            out.extend_from_slice(&slots.to_le_bytes());
        }
        for &(source, first, len) in &self.runs {
            for value in [source, first, len] {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        let crc = crc32fast::hash(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// The origin at `path`, checked to describe segment `segment_id` of `slots` slots.
    pub fn read(path: &Path, segment_id: [u8; 16], slots: u32) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let bad = |reason: &str| format!("{}: {reason}", path.display());
        if bytes.len() < HEAD + 4 || &bytes[..8] != MAGIC {
            return Err(bad("not an origin file"));
        }
        let (body, crc) = bytes.split_at(bytes.len() - 4);
        if crc32fast::hash(body) != u32::from_le_bytes(crc.try_into().expect("4 bytes")) {
            return Err(bad("its CRC does not match"));
        }
        let u32_at = |at: usize| u32::from_le_bytes(body[at..at + 4].try_into().expect("4 bytes"));
        let id: [u8; 16] = body[8..24].try_into().expect("16 bytes");
        let (count, sources, runs) = (u32_at(24), u32_at(28) as usize, u32_at(32) as usize);
        if id != segment_id || count != slots {
            return Err(bad("it describes another segment"));
        }
        if body.len() != HEAD + SOURCE * sources + RUN * runs {
            return Err(bad("its length does not add up"));
        }
        let sources: Vec<([u8; 16], u32)> = (0..sources)
            .map(|i| {
                let at = HEAD + SOURCE * i;
                (
                    body[at..at + 16].try_into().expect("16 bytes"),
                    u32_at(at + 16),
                )
            })
            .collect();
        let at = HEAD + SOURCE * sources.len();
        let runs: Vec<(u32, u32, u32)> = (0..runs)
            .map(|i| {
                let at = at + RUN * i;
                (u32_at(at), u32_at(at + 4), u32_at(at + 8))
            })
            .collect();
        let mut total = 0u64;
        for &(source, first, len) in &runs {
            let held = sources
                .get(source as usize)
                .map(|s| s.1)
                .ok_or_else(|| bad("a run names no source"))?;
            if len == 0 || u64::from(first) + u64::from(len) > u64::from(held) {
                return Err(bad("a run lies outside its source"));
            }
            total += u64::from(len);
        }
        if total != u64::from(slots) {
            return Err(bad("its runs do not cover the segment"));
        }
        let starts = starts(&runs);
        Ok(Self {
            segment_id,
            slots,
            sources,
            runs,
            starts,
        })
    }
}

fn starts(runs: &[(u32, u32, u32)]) -> Vec<u32> {
    let mut next = 0;
    runs.iter()
        .map(|run| {
            let start = next;
            next += run.2;
            start
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantic::oxv::testing::TempDir;

    #[test]
    fn runs_round_trip_and_find_every_slot() {
        let dir = TempDir::new("origin_round_trip");
        let from = [(0, 5), (0, 6), (0, 7), (1, 0), (0, 9), (1, 1), (1, 2)];
        let origin = Origin::from_slots([7; 16], vec![([1; 16], 10), ([2; 16], 3)], from);
        assert_eq!(origin.runs.len(), 4);
        let path = dir.join("x.origin");
        std::fs::write(&path, origin.to_bytes()).unwrap();
        let read = Origin::read(&path, [7; 16], 7).unwrap();
        assert_eq!(read, origin);
        for (slot, expected) in from.iter().enumerate() {
            assert_eq!(read.lookup(slot as u32), Some(*expected));
        }
        assert_eq!(read.lookup(7), None);
    }

    #[test]
    fn another_segment_s_or_a_damaged_origin_is_refused() {
        let dir = TempDir::new("origin_refused");
        let origin = Origin::from_slots([7; 16], vec![([1; 16], 10)], [(0, 1), (0, 2)]);
        let path = dir.join("x.origin");
        std::fs::write(&path, origin.to_bytes()).unwrap();
        assert!(Origin::read(&path, [8; 16], 2).is_err());
        assert!(Origin::read(&path, [7; 16], 3).is_err());
        let mut bytes = origin.to_bytes();
        bytes[HEAD + 2] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        assert!(Origin::read(&path, [7; 16], 2).unwrap_err().contains("CRC"));
        let outside = Origin::from_slots([7; 16], vec![([1; 16], 2)], [(0, 1), (0, 2)]);
        std::fs::write(&path, outside.to_bytes()).unwrap();
        assert!(Origin::read(&path, [7; 16], 2)
            .unwrap_err()
            .contains("outside"));
    }
}
