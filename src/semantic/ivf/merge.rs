//! An index for a segment made of other segments' slots — a compaction's — from their
//! indexes, without FAISS and without training: when every source index is on one
//! quantizer (the same code, centroids and scalar ranges or sub-quantizers, as a delta built
//! with `--base-index` is on its base's — [`IvfLayout::same_quantizer`]), a slot's code is
//! the same in any of them, so each new slot's code is copied from the list it was in, under
//! its new id.
//!
//! The file is what FAISS writes for the index: the sources' bytes up to their inverted
//! lists with the vector count changed, then the lists (sizes `full`), ids ascending in
//! each, as the build tool's are.
//!
//! A retrain ([`write_relisted`]) is the same copy into other lists: non-residual codes
//! are of each vector itself, so a code moved to a new centroid's list is still the code a
//! build on that centroid writes.
//!
//! The copy is an external distribution sort in the output file itself, in a fixed amount
//! of memory (`budget`): every list's size is counted first, so each list's bytes have a
//! known place. Consecutive lists are grouped into ranges that fit the budget. Pass 1 reads
//! the sources in file order and appends each `(new slot, list, code)` record to its range's
//! buffer, flushed when full into the next free bytes of the range's own region — exactly the
//! size of its records. Pass 2 reads each region back, orders its records by list and new
//! slot, and writes it in FAISS's layout in place. Nothing is mapped: all I/O is positioned
//! reads and writes in large blocks, the written pages flushed and dropped as it goes.

use super::fileio::{self, Pacer, ReadBehind, Scratch};
use super::layout::IvfLayout;
use crate::errors::VectorStoreError;
use std::fs::{File, OpenOptions};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Memory a merge or relist holds for its records at once, by default.
pub const DEFAULT_BUDGET: usize = 64 << 20;

/// Entries of a source list read at once.
const CHUNK: usize = 4096;

/// Write to `out` the index of a segment whose slot `n` is source `from[n].0`'s slot
/// `from[n].1`, from the sources' indexes, whose ids must be their segments' slots
/// (`slot_counts`). Returns how many vectors it holds.
///
/// # Errors
///
/// [`VectorStoreError::OpenFailed`] when the sources are not on one quantizer, store a
/// direct map, or their ids are not their slots; [`VectorStoreError::CommitFailed`] when
/// `out` cannot be written.
pub fn write_merged(
    sources: &[&IvfLayout],
    slot_counts: &[u32],
    from: &[(u16, u32)],
    out: &Path,
) -> Result<u64, VectorStoreError> {
    write_merged_within(sources, slot_counts, from, out, DEFAULT_BUDGET)
}

/// [`write_merged`] holding about `budget` bytes of records at once.
pub fn write_merged_within(
    sources: &[&IvfLayout],
    slot_counts: &[u32],
    from: &[(u16, u32)],
    out: &Path,
    budget: usize,
) -> Result<u64, VectorStoreError> {
    let refuse = |reason: String| VectorStoreError::OpenFailed {
        reason: format!("the indexes cannot be merged: {reason}"),
    };
    let Some(first) = sources.first() else {
        return Err(refuse("there are none".to_string()));
    };
    let nlist = first.nlist();
    for source in &sources[1..] {
        if source.nlist() != nlist || !source.same_quantizer(first) {
            return Err(refuse(format!(
                "{} and {} are not on one quantizer",
                first.path().display(),
                source.path().display()
            )));
        }
    }
    let head = first
        .head_bytes(from.len() as u64)
        .ok_or_else(|| refuse(format!("{} stores a direct map", first.path().display())))?;
    // Each source slot's new slot.
    let mut new_slot: Vec<Vec<u32>> = slot_counts
        .iter()
        .map(|&slots| vec![u32::MAX; slots as usize])
        .collect();
    for (new, &(seg, slot)) in from.iter().enumerate() {
        let at = new_slot
            .get_mut(seg as usize)
            .and_then(|slots| slots.get_mut(slot as usize))
            .ok_or_else(|| refuse(format!("segment {seg} has no slot {slot}")))?;
        if *at != u32::MAX {
            return Err(refuse(format!(
                "segment {seg}'s slot {slot} is taken twice"
            )));
        }
        *at = new as u32;
    }
    write_lists(
        sources,
        slot_counts,
        from.len() as u64,
        head,
        |seg, slot, list| {
            let new = new_slot[seg][slot as usize];
            Ok((new != u32::MAX).then_some((new, list)))
        },
        out,
        budget,
    )
}

/// The index of `source`'s segment, every code copied unchanged into the list `list_of(slot,
/// its list in source)` names, under `centroids` (`nlist × dim` little-endian `f32`s) in
/// place of the source's, holding about `budget` bytes of records at once. The source must
/// code non-residually. Returns how many vectors it holds.
///
/// # Errors
///
/// As [`write_merged`]'s, and [`VectorStoreError::OpenFailed`] for residual codes,
/// centroids of another size or a list past the last.
pub fn write_relisted(
    source: &IvfLayout,
    slot_count: u32,
    centroids: &[u8],
    list_of: impl Fn(u32, usize) -> Result<u32, String> + Sync,
    out: &Path,
    budget: usize,
) -> Result<u64, VectorStoreError> {
    let refuse = |reason: String| VectorStoreError::OpenFailed {
        reason: format!("the index cannot be relisted: {reason}"),
    };
    if !source.same_codes(source) {
        return Err(refuse(format!(
            "{} does not code non-residually",
            source.path().display()
        )));
    }
    let nlist = source.nlist();
    let range = source.centroids_range();
    if centroids.len() != range.len() {
        return Err(refuse(format!(
            "{} bytes of centroids, and the index holds {}",
            centroids.len(),
            range.len()
        )));
    }
    let mut head = source
        .head_bytes(u64::from(slot_count))
        .ok_or_else(|| refuse(format!("{} stores a direct map", source.path().display())))?;
    head[range].copy_from_slice(centroids);
    write_lists(
        &[source],
        &[slot_count],
        u64::from(slot_count),
        head,
        |_, slot, own| match list_of(slot, own) {
            Ok(list) if (list as usize) < nlist => Ok(Some((slot, list as usize))),
            Ok(list) => Err(format!(
                "slot {slot}'s list {list} is past the last, {nlist}"
            )),
            Err(reason) => Err(reason),
        },
        out,
        budget,
    )
    .map_err(|error| match error {
        VectorStoreError::OpenFailed { reason } => refuse(reason),
        other => other,
    })
}

/// Consecutive lists whose records are sorted in memory together, and their bytes' place.
struct Range {
    lists: std::ops::Range<usize>,
    start: u64,
    end: u64,
}

/// The file: `head`, then every source slot `place(source, slot, its list)` keeps — as
/// `(new slot, list)` — in its list, ids ascending in each. `total` new slots, each placed
/// once.
fn write_lists(
    sources: &[&IvfLayout],
    slot_counts: &[u32],
    total: u64,
    head: Vec<u8>,
    place: impl Fn(usize, u32, usize) -> Result<Option<(u32, usize)>, String> + Sync,
    out: &Path,
    budget: usize,
) -> Result<u64, VectorStoreError> {
    let refuse = |reason: String| VectorStoreError::OpenFailed {
        reason: format!("the indexes cannot be merged: {reason}"),
    };
    let failed = |error: std::io::Error| VectorStoreError::CommitFailed {
        reason: format!("{}: {error}", out.display()),
    };
    let first = sources[0];
    let nlist = first.nlist();
    let size = first.code_size();
    let record = size + 8;
    if total > u64::from(u32::MAX) + 1 {
        return Err(refuse(format!("{total} vectors do not fit 32-bit ids")));
    }
    let files: Vec<File> = sources
        .iter()
        .map(|source| {
            File::open(source.path())
                .map_err(|error| refuse(format!("{}: {error}", source.path().display())))
        })
        .collect::<Result<_, _>>()?;

    // Pass 0: the ids, checked, and every list's size.
    let mut counts = vec![0u64; nlist];
    let mut placed = vec![0u64; (total as usize).div_ceil(64)];
    let mut ids = vec![0u8; CHUNK * 8];
    let mut kept = 0u64;
    for (seg, (source, &slots)) in sources.iter().zip(slot_counts).enumerate() {
        let what = |reason: String| refuse(format!("{}: {reason}", source.path().display()));
        if source.ntotal() != u64::from(slots) {
            return Err(what(format!(
                "the index holds {} vectors and the segment {slots} slots",
                source.ntotal()
            )));
        }
        let mut seen = vec![0u64; (slots as usize).div_ceil(64)];
        for list in 0..nlist {
            let mut previous = -1i64;
            let at = source.ids_range(list).start as u64;
            let len = source.list_len(list);
            for chunk in (0..len).step_by(CHUNK) {
                let n = CHUNK.min(len - chunk);
                let bytes = &mut ids[..n * 8];
                fileio::read_exact_at(&files[seg], bytes, at + chunk as u64 * 8)
                    .map_err(|error| what(error.to_string()))?;
                for id in bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| i64::from_le_bytes(*b))
                {
                    if !(0..i64::from(slots)).contains(&id) {
                        return Err(what(format!(
                            "list {list} holds id {id}, not a slot of the segment"
                        )));
                    }
                    if id <= previous {
                        return Err(what(format!(
                            "list {list}'s ids do not ascend: {id} follows {previous}; the \
                             index was not built by adding the slots in order"
                        )));
                    }
                    previous = id;
                    if take(&mut seen, id as u64) {
                        return Err(what(format!("slot {id} is in the index twice")));
                    }
                    if let Some((new, to)) = place(seg, id as u32, list).map_err(refuse)? {
                        if to >= nlist || u64::from(new) >= total || take(&mut placed, new.into()) {
                            return Err(refuse(format!(
                                "slot {new} is placed twice, past the last or in list {to}"
                            )));
                        }
                        counts[to] += 1;
                        kept += 1;
                    }
                }
            }
        }
        fileio::drop_cached(&files[seg], 0, 0);
    }
    if kept != total {
        return Err(refuse(format!("{kept} slot(s) placed of {total}")));
    }
    drop(placed);

    // The layout, and the ranges sorted together.
    let mut prefix = head;
    prefix.extend_from_slice(b"ilar");
    prefix.extend_from_slice(&(nlist as u64).to_le_bytes());
    prefix.extend_from_slice(&(size as u64).to_le_bytes());
    prefix.extend_from_slice(b"full");
    prefix.extend_from_slice(&(nlist as u64).to_le_bytes());
    for count in &counts {
        prefix.extend_from_slice(&count.to_le_bytes());
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(2);
    // Pass 2 holds a range twice, and a sort key per record.
    let per_range = (budget / workers / (2 * record + 16)).max(1) as u64;
    let mut ranges: Vec<Range> = Vec::new();
    let mut range_of = vec![0u32; nlist];
    let mut at = prefix.len() as u64;
    for (list, &count) in counts.iter().enumerate() {
        match ranges.last_mut() {
            Some(range) if (range.end - range.start) / record as u64 + count <= per_range => {
                range.lists.end = list + 1;
                range.end += count * record as u64;
            }
            _ => ranges.push(Range {
                lists: list..list + 1,
                start: at,
                end: at + count * record as u64,
            }),
        }
        range_of[list] = ranges.len() as u32 - 1;
        at += count * record as u64;
    }
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(out)
        .map_err(failed)?;
    file.set_len(at).map_err(failed)?;
    fileio::write_all_at(&file, &prefix, 0).map_err(failed)?;
    let pacer = Pacer::new(&file);

    // Pass 1: every record into its range's region, each range's buffer a share of one
    // scratch area.
    let buffer = (budget / ranges.len().max(1) / record).max(1) * record;
    let mut arena = Scratch::new(buffer * ranges.len()).map_err(failed)?;
    let mut filled = vec![0usize; ranges.len()];
    let mut next: Vec<u64> = ranges.iter().map(|range| range.start).collect();
    let mut codes = vec![0u8; CHUNK * size];
    let mut flush = |arena: &[u8], r: usize, filled: &mut [usize]| {
        let bytes = &arena[r * buffer..r * buffer + filled[r]];
        fileio::write_all_at(&file, bytes, next[r])?;
        next[r] += bytes.len() as u64;
        pacer.wrote(bytes.len() as u64)?;
        filled[r] = 0;
        Ok::<_, std::io::Error>(())
    };
    for (seg, source) in sources.iter().enumerate() {
        let input = &files[seg];
        let mut behind = ReadBehind::new(input, 0);
        for list in 0..nlist {
            let len = source.list_len(list);
            let (codes_at, ids_at) = (
                source.codes_range(list).start as u64,
                source.ids_range(list).start as u64,
            );
            for chunk in (0..len).step_by(CHUNK) {
                let n = CHUNK.min(len - chunk);
                let read = |bytes: &mut [u8], at: u64| {
                    fileio::read_exact_at(input, bytes, at)
                        .map_err(|error| refuse(format!("{}: {error}", source.path().display())))
                };
                read(&mut codes[..n * size], codes_at + (chunk * size) as u64)?;
                read(&mut ids[..n * 8], ids_at + chunk as u64 * 8)?;
                for (code, id) in codes[..n * size]
                    .chunks_exact(size)
                    .zip(ids[..n * 8].as_chunks::<8>().0)
                {
                    let slot = i64::from_le_bytes(*id) as u32;
                    let Some((new, to)) = place(seg, slot, list).map_err(refuse)? else {
                        continue;
                    };
                    let r = range_of[to] as usize;
                    let at = r * buffer + filled[r];
                    arena[at..at + 4].copy_from_slice(&new.to_le_bytes());
                    arena[at + 4..at + 8].copy_from_slice(&(to as u32).to_le_bytes());
                    arena[at + 8..at + record].copy_from_slice(code);
                    filled[r] += record;
                    if filled[r] + record > buffer {
                        flush(&arena, r, &mut filled).map_err(failed)?;
                    }
                }
            }
            behind.read_to(source.ids_range(list).end as u64);
        }
        fileio::drop_cached(input, 0, 0);
    }
    for r in 0..ranges.len() {
        flush(&arena, r, &mut filled).map_err(failed)?;
    }
    drop(arena);
    if let Some(r) = (0..ranges.len()).find(|&r| next[r] != ranges[r].end) {
        return Err(refuse(format!("range {r}'s records do not fill its bytes")));
    }

    // Pass 2: each range ordered in place, on `workers` threads.
    let largest = ranges
        .iter()
        .map(|range| (range.end - range.start) as usize)
        .max()
        .unwrap_or(0);
    let taken = AtomicUsize::new(0);
    let fault: Mutex<Option<std::io::Error>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut scratch = match Scratch::new(2 * largest) {
                    Ok(scratch) => scratch,
                    Err(error) => {
                        fault.lock().expect("unpoisoned").get_or_insert(error);
                        return;
                    }
                };
                let mut keys = Vec::new();
                loop {
                    let r = taken.fetch_add(1, Ordering::Relaxed);
                    if r >= ranges.len() || fault.lock().expect("unpoisoned").is_some() {
                        return;
                    }
                    let range = &ranges[r];
                    let (held, sorted) = scratch.split_at_mut(largest);
                    let done = sort_range(&file, range, record, held, sorted, &mut keys)
                        .and_then(|bytes| pacer.wrote(bytes));
                    if let Err(error) = done {
                        fault.lock().expect("unpoisoned").get_or_insert(error);
                        return;
                    }
                }
            });
        }
    });
    if let Some(error) = fault.into_inner().expect("unpoisoned") {
        return Err(failed(error));
    }
    pacer.finish().map_err(failed)?;
    Ok(total)
}

/// Set bit `at`; whether it was set.
fn take(bits: &mut [u64], at: u64) -> bool {
    let (word, bit) = ((at / 64) as usize, 1u64 << (at % 64));
    let was = bits[word] & bit != 0;
    bits[word] |= bit;
    was
}

/// Read `range`'s records, write them back as its lists: each list's codes, then its ids,
/// ascending. The bytes written.
fn sort_range(
    file: &File,
    range: &Range,
    record: usize,
    held: &mut [u8],
    sorted: &mut [u8],
    keys: &mut Vec<(u64, u32)>,
) -> std::io::Result<u64> {
    let len = (range.end - range.start) as usize;
    if len == 0 {
        return Ok(0);
    }
    let (held, sorted) = (&mut held[..len], &mut sorted[..len]);
    fileio::read_exact_at(file, held, range.start)?;
    keys.clear();
    keys.extend(held.chunks_exact(record).enumerate().map(|(index, bytes)| {
        let new = u32::from_le_bytes(bytes[..4].try_into().expect("four bytes"));
        let list = u32::from_le_bytes(bytes[4..8].try_into().expect("four bytes"));
        ((u64::from(list) << 32) | u64::from(new), index as u32)
    }));
    keys.sort_unstable();
    let size = record - 8;
    let (mut start, mut at) = (0, 0);
    while start < keys.len() {
        let list = keys[start].0 >> 32;
        let end = start + keys[start..].partition_point(|key| key.0 >> 32 == list);
        for &(_, index) in &keys[start..end] {
            let from = index as usize * record + 8;
            sorted[at..at + size].copy_from_slice(&held[from..from + size]);
            at += size;
        }
        for &(key, _) in &keys[start..end] {
            sorted[at..at + 8].copy_from_slice(&i64::from(key as u32).to_le_bytes());
            at += 8;
        }
        start = end;
    }
    fileio::write_all_at(file, sorted, range.start)?;
    Ok(len as u64)
}

#[cfg(test)]
#[path = "merge_tests.rs"]
mod tests;
