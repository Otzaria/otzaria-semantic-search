//! A segment's IVF index, open for searches: FAISS ranks the lists a query probes and
//! scans them, and the file's own bytes give the prefetch ranges, the exact scan of a
//! few books' runs and the score of a single slot ([`IvfVectors`]), whose
//! [`IvfVectors::index_query`] carries every query into the index's space — rotated, for an
//! index built over rotated vectors (`<id>.ivf.rot`).

use super::faiss::FaissIvf;
use super::layout::CodeKind;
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

    /// Whether the index holds its vectors rotated, and queries are rotated to match.
    pub fn rotated(&self) -> bool {
        self.vectors.rotated()
    }

    /// The best `k` slots of the segment for `query`, best first, by their codes' scores.
    /// The centroids and the probed lists are asked for before they are read: FAISS maps the
    /// file for random access, which would otherwise fault them in one page at a time.
    ///
    /// FAISS scans the [`NPROBE`] lists — except lists of 4-bit codes, scanned here over the
    /// same lists with the same results: FAISS decodes those one component at a time on
    /// ARM. On the real library (Apple M4, warm) its 4-bit search took 14.4 ms where
    /// its 8-bit one takes 4.7, and this scan 3.9.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        let query = self.vectors.index_query(query);
        let lists = self.prefetch_probed(&query)?;
        if self.vectors.kind() == CodeKind::Sq4 {
            return self.best_in_lists(&query, &lists, k);
        }
        self.faiss.search(&query, k, NPROBE, None)
    }

    /// The best `k` codes of `lists` for `query`, best first — ties by slot.
    fn best_in_lists(
        &self,
        query: &[f32],
        lists: &[(u32, f32)],
        k: usize,
    ) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        let layout = self.vectors.layout();
        let scorer = layout.scorer(query)?;
        let total = lists
            .iter()
            .map(|&(list, _)| layout.list_len(list as usize))
            .sum();
        let mut scores = Vec::with_capacity(total);
        let mut slots = Vec::with_capacity(total);
        for &(list, _) in lists {
            let list = list as usize;
            scorer.score_run(list, 0, layout.list_len(list), &mut scores);
            for id in layout.ids(list).iter() {
                slots.push(u32::try_from(id).map_err(|_| VectorStoreError::Corrupted {
                    reason: format!(
                        "IVF index {}: list {list} holds id {id}, not a slot",
                        layout.path().display()
                    ),
                })?);
            }
        }
        let mut found: Vec<(u32, f32)> = slots.into_iter().zip(scores).collect();
        let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if found.len() > k {
            found.select_nth_unstable_by(k, order);
            found.truncate(k);
        }
        found.sort_unstable_by(order);
        Ok(found)
    }

    /// The vectors with a record in `books` (indexes into the segment's books), each once
    /// with its score, in no particular order — of a damaged runs table, those of its runs
    /// that lie inside their lists. At most [`EXACT_FILTER_MAX`] of them are all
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
        let layout = self.vectors.layout();
        let mut runs = union(
            books
                .iter()
                .flat_map(|&book| self.vectors.runs().runs_of(book).iter().copied())
                .filter(|run| run.inside(layout))
                .collect(),
        );
        let admitted: usize = runs.iter().map(|run| run.count as usize).sum();
        if admitted > EXACT_FILTER_MAX {
            let nlist = layout.nlist();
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
        Ok(out)
    }

    /// The [`NPROBE`] lists nearest `query`, asked for ahead where they were not before.
    fn prefetch_probed(&self, query: &[f32]) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        self.prefetch_centroids();
        let lists = self.faiss.coarse(query, NPROBE)?;
        let cold = lists
            .iter()
            .map(|&(list, _)| list as usize)
            .filter(|&list| !self.prefetched[list + 1].swap(true, Ordering::Relaxed));
        let layout = self.vectors.layout();
        layout.willneed(prefetch::lists(layout, cold, true));
        Ok(lists)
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
