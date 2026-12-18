//! A segment's vectors as its IVF index holds them: the 8-bit code of each slot, found by
//! the list the runs table names and a binary search of that list's ascending ids, scored
//! against a query or decoded.
//!
//! What scores a single slot of a segment searched through its index — one a filter
//! gathers, one a host names — so every slot of it is scored on the index's scale; and
//! what a vectorless segment has instead of VECTORS. Pure Rust: no FAISS call.

use super::layout::{IvfLayout, QueryScorer};
use super::runs::Runs;
use crate::errors::VectorStoreError;
use crate::semantic::oxv::reader::Segment;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// The index files beside a segment: `X.ivf.faiss` and `X.ivf.runs`.
pub fn sidecar_paths(segment: &Path) -> (PathBuf, PathBuf) {
    (
        segment.with_extension("ivf.faiss"),
        segment.with_extension("ivf.runs"),
    )
}

pub struct IvfVectors {
    layout: IvfLayout,
    runs: Runs,
}

impl std::fmt::Debug for IvfVectors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IvfVectors")
            .field("layout", &self.layout)
            .field("runs", &self.runs)
            .finish()
    }
}

impl IvfVectors {
    /// The index and runs table beside `segment`, or `None` when it has no index.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::OpenFailed`] when the files are there but describe another
    /// segment or, for a vectorless segment, another index than the one it names; whatever
    /// [`IvfLayout::open`] and [`Runs::open`] refuse.
    pub fn open_beside(segment: &Segment) -> Result<Option<Self>, VectorStoreError> {
        let (index, runs) = sidecar_paths(segment.path());
        if !index.exists() {
            return Ok(None);
        }
        let layout = IvfLayout::open(&index)?;
        if layout.ntotal() != u64::from(segment.slot_count())
            || layout.dim() != segment.codec().dim()
        {
            return Err(VectorStoreError::OpenFailed {
                reason: format!(
                    "{}: {} vectors of width {}, and {} holds {} of width {}",
                    index.display(),
                    layout.ntotal(),
                    layout.dim(),
                    segment.path().display(),
                    segment.slot_count(),
                    segment.codec().dim()
                ),
            });
        }
        if let Some(binding) = segment.ivf_binding() {
            if layout.file_len() != binding.index_len
                || layout.nlist() as u64 != u64::from(binding.nlist)
                || layout.head_crc32() != binding.index_head_crc32
            {
                return Err(VectorStoreError::OpenFailed {
                    reason: format!(
                        "{} is not the index whose codes are the vectors of {}",
                        index.display(),
                        segment.path().display()
                    ),
                });
            }
        }
        let runs = Runs::open(&runs, &layout, segment)?;
        Ok(Some(Self { layout, runs }))
    }

    pub fn layout(&self) -> &IvfLayout {
        &self.layout
    }

    pub fn runs(&self) -> &Runs {
        &self.runs
    }

    /// `query` as the index scores it: every search and every slot scored through the
    /// index takes its query from here, so a transform the index was built under — a
    /// rotation of its vectors — is applied once, in this one place.
    pub fn index_query<'q>(&self, query: &'q [f32]) -> Cow<'q, [f32]> {
        Cow::Borrowed(query)
    }

    /// Where `slot`'s code is: `(list, offset)`.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::Corrupted`] when the list the runs table names does not hold
    /// the slot — an index whose ids are not what the table was built from.
    ///
    /// # Panics
    ///
    /// When `slot` is not one of the segment's.
    pub fn locate(&self, slot: u32) -> Result<(usize, usize), VectorStoreError> {
        let list = self.runs.slot_list(slot);
        let ids = self.layout.ids(list);
        let wanted = i64::from(slot);
        let (mut low, mut high) = (0, ids.len());
        while low < high {
            let middle = low + (high - low) / 2;
            match ids.get(middle).cmp(&wanted) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Ok((list, middle)),
            }
        }
        Err(VectorStoreError::Corrupted {
            reason: format!(
                "IVF index {}: list {list} does not hold slot {slot}, where its runs table \
                 places it",
                self.layout.path().display()
            ),
        })
    }

    /// `query` prepared to score single slots.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::DimensionMismatch`] for a query not of the index's width.
    pub fn scorer(&self, query: &[f32]) -> Result<SlotScorer<'_>, VectorStoreError> {
        let query = self.index_query(query);
        Ok(SlotScorer {
            vectors: self,
            query: self.layout.scorer(&query)?,
        })
    }

    /// `slot`'s vector as the index decodes its code, into `out`, which must be the
    /// index's width. Its product with a unit query is the score [`SlotScorer::score`]
    /// gives, to within rounding. (An index built under a transform would undo it here.)
    ///
    /// # Errors
    ///
    /// As [`Self::locate`].
    ///
    /// # Panics
    ///
    /// When `out` is not [`IvfLayout::dim`] long.
    pub fn decode(&self, slot: u32, out: &mut [f32]) -> Result<(), VectorStoreError> {
        let (list, offset) = self.locate(slot)?;
        self.layout.decode(list, offset, out);
        Ok(())
    }
}

/// A query prepared against one segment's index, for its slots one at a time.
pub struct SlotScorer<'a> {
    vectors: &'a IvfVectors,
    query: QueryScorer<'a>,
}

impl SlotScorer<'_> {
    /// The query's inner product with `slot`'s code.
    ///
    /// # Errors
    ///
    /// As [`IvfVectors::locate`].
    pub fn score(&self, slot: u32) -> Result<f32, VectorStoreError> {
        let (list, offset) = self.vectors.locate(slot)?;
        Ok(self.query.score_one(list, offset))
    }
}

#[cfg(test)]
#[path = "vectors_tests.rs"]
mod tests;
