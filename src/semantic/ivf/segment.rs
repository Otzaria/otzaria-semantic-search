//! A segment's IVF index, open for searches: FAISS ranks the lists a query probes and
//! scans them, and the file's own bytes give the prefetch ranges and the exact scan of a
//! few books' runs.

use super::faiss::FaissIvf;
use super::layout::IvfLayout;
use super::prefetch;
use super::runs::{Run, Runs};
use crate::errors::VectorStoreError;
use crate::semantic::oxv::reader::Segment;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// The lists every search probes. Fixed, so every machine returns the same hits.
pub const NPROBE: usize = 64;

/// A filter admitting at most this many of a segment's vectors scores every one of them;
/// past it, [`NPROBE`] of the lists it reaches. See [`SegmentIvf::search_books`].
pub const EXACT_FILTER_MAX: usize = 20_000;

/// The index files beside a segment.
pub fn sidecar_paths(segment: &Path) -> (PathBuf, PathBuf) {
    (
        segment.with_extension("ivf.faiss"),
        segment.with_extension("ivf.runs"),
    )
}

pub struct SegmentIvf {
    faiss: FaissIvf,
    layout: IvfLayout,
    runs: Runs,
    /// The centroids, then each list, once asked for ahead: asking again for pages the
    /// cache holds costs a walk over them on every search. A list evicted since is read
    /// as FAISS faults it, slower but alike.
    prefetched: Box<[AtomicBool]>,
}

impl std::fmt::Debug for SegmentIvf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentIvf")
            .field("layout", &self.layout)
            .field("runs", &self.runs.run_count())
            .finish()
    }
}

impl SegmentIvf {
    /// The index beside `segment`, or `None` when it has none.
    ///
    /// # Errors
    ///
    /// When the files are there but unreadable, damaged, or describe another segment.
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
        let runs = Runs::open(&runs, &layout, segment)?;
        let faiss = FaissIvf::open(&index)?;
        let prefetched = (0..=layout.nlist())
            .map(|_| AtomicBool::new(false))
            .collect();
        Ok(Some(Self {
            faiss,
            layout,
            runs,
            prefetched,
        }))
    }

    /// The best `k` slots of the segment for `query`, best first. The centroids and the
    /// probed lists are asked for before FAISS reads them: it maps the file for random
    /// access, which would otherwise fault them in one page at a time.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        self.prefetch_probed(query)?;
        self.faiss.search(query, k, NPROBE, None)
    }

    /// The vectors with a record in `books` (indexes into the segment's books), each with
    /// its score, in no particular order. At most [`EXACT_FILTER_MAX`] of them are all
    /// scored. Past that, the filter is probed as the whole segment is: the [`NPROBE`]
    /// lists nearest the query among those holding any of its vectors, and in them only
    /// its vectors — a filter concentrated in a few lists far from the query still gets
    /// its own nearest lists, which probing the segment's would miss.
    pub fn search_books(
        &self,
        query: &[f32],
        books: &[usize],
    ) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        let runs: Vec<Run> = books
            .iter()
            .flat_map(|&book| self.runs.runs_of(book).iter().copied())
            .collect();
        let mut runs = union(runs);
        let admitted: usize = runs.iter().map(|run| run.count as usize).sum();
        if admitted > EXACT_FILTER_MAX {
            let nlist = self.layout.nlist();
            let mut reached = vec![false; nlist];
            for run in &runs {
                reached[run.list as usize] = true;
            }
            self.prefetch_centroids();
            let mut probed = vec![false; nlist];
            for (list, _) in self
                .faiss
                .coarse(query, nlist)?
                .into_iter()
                .filter(|&(list, _)| reached[list as usize])
                .take(NPROBE)
            {
                probed[list as usize] = true;
            }
            runs.retain(|run| probed[run.list as usize]);
        }
        self.score_runs(query, runs)
    }

    /// `runs` sorted by `(list, offset)`.
    fn score_runs(
        &self,
        query: &[f32],
        runs: Vec<Run>,
    ) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        let cold: Vec<Run> = runs
            .iter()
            .filter(|run| !self.list_prefetched(run.list as usize))
            .copied()
            .collect();
        self.layout
            .willneed(prefetch::runs(&self.layout, &cold, true));
        let mut scores = Vec::with_capacity(runs.iter().map(|run| run.count as usize).sum());
        self.layout.scorer(query)?.score_runs(&runs, &mut scores);
        let mut scores = scores.into_iter();
        let mut out = Vec::with_capacity(scores.len());
        for run in &runs {
            let ids = self.layout.ids(run.list as usize);
            for at in run.offset as usize..(run.offset + run.count) as usize {
                let score = scores.next().expect("a score per vector of the runs");
                out.push((ids.get(at) as u32, score));
            }
        }
        Ok(out)
    }

    fn prefetch_probed(&self, query: &[f32]) -> Result<(), VectorStoreError> {
        self.prefetch_centroids();
        let lists = self.faiss.coarse(query, NPROBE)?;
        let cold = lists
            .iter()
            .map(|&(list, _)| list as usize)
            .filter(|&list| !self.prefetched[list + 1].swap(true, Ordering::Relaxed));
        self.layout
            .willneed(prefetch::lists(&self.layout, cold, true));
        Ok(())
    }

    fn prefetch_centroids(&self) {
        if !self.prefetched[0].swap(true, Ordering::Relaxed) {
            self.layout.willneed([prefetch::centroids(&self.layout)]);
        }
    }

    fn list_prefetched(&self, list: usize) -> bool {
        self.prefetched[list + 1].load(Ordering::Relaxed)
    }
}

/// `runs` sorted by `(list, offset)`, those that overlap or touch merged: a slot two
/// books reach (one's own, the other's extra) is scored, and returned, once.
fn union(mut runs: Vec<Run>) -> Vec<Run> {
    runs.sort_unstable_by_key(|run| (run.list, run.offset));
    let mut out: Vec<Run> = Vec::with_capacity(runs.len());
    for run in runs {
        match out.last_mut() {
            Some(last) if last.list == run.list && run.offset <= last.offset + last.count => {
                last.count = last.count.max(run.offset + run.count - last.offset);
            }
            _ => out.push(run),
        }
    }
    out
}

#[cfg(test)]
#[path = "segment_tests.rs"]
mod tests;
