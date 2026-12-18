//! Asking the OS to read pages of a mapped file before a search touches them.
//!
//! A filtered search reads many short, scattered stretches — a book's runs across hundreds
//! of lists. Faulted in one by one, a cold read waits on each in turn; announced together,
//! the OS can have them all in flight at once. [`willneed`] rounds the ranges out to
//! [`GRANULE`], merges what then touches, and advises each extent once.
//!
//! On Unix that is `madvise(MADV_WILLNEED)`. Elsewhere — Windows — it does nothing, on
//! purpose: the call that does this there, `PrefetchVirtualMemory`, needs a Windows binding
//! this crate does not link, and the portable stand-in, a thread touching a byte per page,
//! would need shared ownership of the mapping (or block the caller), costs a thread per
//! search and still faults one page at a time. Windows already reads mapped files ahead in
//! clusters on each fault, and the search touches these pages next either way.

use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::runs::Run;
use memmap2::Mmap;
use std::ops::Range;

/// What ranges are rounded out to before merging: 16 KiB, the page of Apple silicon, and
/// four of the 4 KiB pages elsewhere. The advice itself is page-aligned by the mapping.
pub const GRANULE: usize = 16 * 1024;

/// `ranges` clipped to `len`, rounded out to [`GRANULE`], sorted and merged where they
/// overlap or touch.
pub fn coalesce(ranges: impl IntoIterator<Item = Range<usize>>, len: usize) -> Vec<Range<usize>> {
    let mut extents: Vec<Range<usize>> = ranges
        .into_iter()
        .filter_map(|range| {
            let end = range.end.min(len);
            (range.start < end).then(|| {
                let start = range.start / GRANULE * GRANULE;
                start..end.div_ceil(GRANULE).saturating_mul(GRANULE).min(len)
            })
        })
        .collect();
    extents.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(extents.len());
    for extent in extents {
        match merged.last_mut() {
            Some(last) if extent.start <= last.end => last.end = last.end.max(extent.end),
            _ => merged.push(extent),
        }
    }
    merged
}

/// Advise the OS that `ranges` of `map` will be read soon. Best effort: returns how many
/// extents were advised, and 0 where the platform has no such advice.
pub fn willneed(map: &Mmap, ranges: impl IntoIterator<Item = Range<usize>>) -> usize {
    let extents = coalesce(ranges, map.len());
    #[cfg(unix)]
    {
        extents
            .iter()
            .filter(|extent| {
                map.advise_range(memmap2::Advice::WillNeed, extent.start, extent.len())
                    .is_ok()
            })
            .count()
    }
    #[cfg(not(unix))]
    {
        let _ = extents;
        0
    }
}

/// Every centroid, which a search's coarse step reads in full.
pub fn centroids(layout: &IvfLayout) -> Range<usize> {
    layout.centroids_range()
}

/// The codes of `lists`, and their ids when `ids`.
pub fn lists(
    layout: &IvfLayout,
    lists: impl IntoIterator<Item = usize>,
    ids: bool,
) -> Vec<Range<usize>> {
    lists
        .into_iter()
        .map(|list| {
            if ids {
                layout.codes_range(list).start..layout.ids_range(list).end
            } else {
                layout.codes_range(list)
            }
        })
        .collect()
}

/// The codes of `runs`, and their ids when `ids`.
pub fn runs(layout: &IvfLayout, runs: &[Run], ids: bool) -> Vec<Range<usize>> {
    let size = layout.code_size();
    let mut out = Vec::with_capacity(runs.len() * if ids { 2 } else { 1 });
    for run in runs {
        let (list, offset, count) = (run.list as usize, run.offset as usize, run.count as usize);
        let codes = layout.codes_range(list).start + offset * size;
        out.push(codes..codes + count * size);
        if ids {
            let at = layout.ids_range(list).start + offset * 8;
            out.push(at..at + count * 8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_round_out_merge_and_clip() {
        let g = GRANULE;
        assert_eq!(
            coalesce(
                [5..10, 3 * g + 1..3 * g + 2, g - 1..g + 1, 10 * g..20 * g],
                15 * g
            ),
            vec![0..2 * g, 3 * g..4 * g, 10 * g..15 * g]
        );
        assert!(coalesce([7..7, 30 * g..31 * g], 15 * g).is_empty());
        assert_eq!(
            coalesce(std::iter::once(0..1), 100).first(),
            Some(&(0..100))
        );
    }
}
