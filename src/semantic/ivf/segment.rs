//! A segment's IVF index, open for searches: FAISS ranks the lists a query probes and
//! scans them, and the file's own bytes give the prefetch ranges, the exact scan of a
//! few books' runs and the score of a single slot ([`IvfVectors`]).

use super::faiss::FaissIvf;
use super::prefetch;
use super::runs::Run;
use super::vectors::{sidecar_paths, IvfVectors};
use crate::errors::VectorStoreError;
use crate::semantic::oxv::reader::Segment;
use std::sync::atomic::{AtomicBool, Ordering};

/// The lists every search probes. Fixed, so every machine returns the same hits.
pub const NPROBE: usize = 64;

/// A filter admitting at most this many of a segment's vectors scores every one of them;
/// past it, [`NPROBE`] of the lists it reaches. See [`SegmentIvf::search_books`].
pub const EXACT_FILTER_MAX: usize = 20_000;

pub struct SegmentIvf {
    faiss: FaissIvf,
    vectors: IvfVectors,
    /// The centroids, then each list, once asked for ahead: asking again for pages the
    /// cache holds costs a walk over them on every search. A list evicted since is read
    /// as FAISS faults it, slower but alike.
    prefetched: Box<[AtomicBool]>,
}

impl std::fmt::Debug for SegmentIvf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentIvf")
            .field("vectors", &self.vectors)
            .finish()
    }
}

impl SegmentIvf {
    /// The index beside `segment`, or `None` when it has none.
    ///
    /// # Errors
    ///
    /// When the files are there but unreadable, damaged, or describe another segment — or,
    /// for a vectorless segment, another index than the one it names.
    pub fn open_beside(segment: &Segment) -> Result<Option<Self>, VectorStoreError> {
        let Some(vectors) = IvfVectors::open_beside(segment)? else {
            return Ok(None);
        };
        let faiss = FaissIvf::open(&sidecar_paths(segment.path()).0)?;
        let prefetched = (0..=vectors.layout().nlist())
            .map(|_| AtomicBool::new(false))
            .collect();
        Ok(Some(Self {
            faiss,
            vectors,
            prefetched,
        }))
    }

    /// The segment's vectors as the index holds them: what scores its single slots.
    pub fn vectors(&self) -> &IvfVectors {
        &self.vectors
    }

    /// The best `k` slots of the segment for `query`, best first. The centroids and the
    /// probed lists are asked for before FAISS reads them: it maps the file for random
    /// access, which would otherwise fault them in one page at a time.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        let query = self.vectors.index_query(query);
        self.prefetch_probed(&query)?;
        self.faiss.search(&query, k, NPROBE, None)
    }

    /// The vectors with a record in `books` (indexes into the segment's books), each once
    /// with its score, in slot order. At most [`EXACT_FILTER_MAX`] of them are all
    /// scored. Past that, the filter is probed as the whole segment is: the [`NPROBE`]
    /// lists nearest the query among those holding any of its vectors, and in them only
    /// its vectors — a filter concentrated in a few lists far from the query still gets
    /// its own nearest lists, which probing the segment's would miss.
    pub fn search_books(
        &self,
        query: &[f32],
        books: &[usize],
    ) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        let query = self.vectors.index_query(query);
        let query = &*query;
        let mut runs: Vec<Run> = books
            .iter()
            .flat_map(|&book| self.vectors.runs().runs_of(book).iter().copied())
            .collect();
        let admitted: usize = runs.iter().map(|run| run.count as usize).sum();
        if admitted > EXACT_FILTER_MAX {
            let nlist = self.vectors.layout().nlist();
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

    fn score_runs(
        &self,
        query: &[f32],
        mut runs: Vec<Run>,
    ) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        runs.sort_unstable_by_key(|run| (run.list, run.offset));
        let layout = self.vectors.layout();
        let cold: Vec<Run> = runs
            .iter()
            .filter(|run| !self.list_prefetched(run.list as usize))
            .copied()
            .collect();
        layout.willneed(prefetch::runs(layout, &cold, true));
        let mut scores = Vec::with_capacity(runs.iter().map(|run| run.count as usize).sum());
        layout.scorer(query)?.score_runs(&runs, &mut scores);
        let mut scores = scores.into_iter();
        let mut out = Vec::with_capacity(scores.len());
        for run in &runs {
            let ids = layout.ids(run.list as usize);
            for at in run.offset as usize..(run.offset + run.count) as usize {
                let score = scores.next().expect("a score per vector of the runs");
                out.push((ids.get(at) as u32, score));
            }
        }
        // Two books' runs overlap where one's extra is the other's slot.
        out.sort_unstable_by_key(|&(slot, _)| slot);
        out.dedup_by_key(|&mut (slot, _)| slot);
        Ok(out)
    }

    fn prefetch_probed(&self, query: &[f32]) -> Result<(), VectorStoreError> {
        self.prefetch_centroids();
        let lists = self.faiss.coarse(query, NPROBE)?;
        let cold = lists
            .iter()
            .map(|&(list, _)| list as usize)
            .filter(|&list| !self.prefetched[list + 1].swap(true, Ordering::Relaxed));
        let layout = self.vectors.layout();
        layout.willneed(prefetch::lists(layout, cold, true));
        Ok(())
    }

    fn prefetch_centroids(&self) {
        if !self.prefetched[0].swap(true, Ordering::Relaxed) {
            let layout = self.vectors.layout();
            layout.willneed([prefetch::centroids(layout)]);
        }
    }

    fn list_prefetched(&self, list: usize) -> bool {
        self.prefetched[list + 1].load(Ordering::Relaxed)
    }
}

#[cfg(test)]
#[path = "segment_tests.rs"]
mod tests;
