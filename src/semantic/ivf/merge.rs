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

use super::layout::IvfLayout;
use super::runs::positions;
use crate::errors::VectorStoreError;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::Ordering;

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
    write_lists(
        sources,
        slot_counts,
        from,
        head,
        |_, place| Ok((place >> 32) as usize),
        out,
    )
}

/// [`write_merged`] for a retrain: every code copied unchanged, into the list `list_of(new
/// slot, its list in its source)` names, under `centroids` (`nlist × dim` little-endian `f32`s) in place of the
/// sources'. The sources must code alike ([`IvfLayout::same_codes`], so non-residual);
/// their centroids may differ.
///
/// # Errors
///
/// As [`write_merged`]'s, and [`VectorStoreError::OpenFailed`] for centroids of another
/// size or a list past the last.
pub fn write_relisted(
    sources: &[&IvfLayout],
    slot_counts: &[u32],
    from: &[(u16, u32)],
    centroids: &[u8],
    list_of: impl Fn(usize, usize) -> Result<u32, String>,
    out: &Path,
) -> Result<u64, VectorStoreError> {
    let refuse = |reason: String| VectorStoreError::OpenFailed {
        reason: format!("the indexes cannot be relisted: {reason}"),
    };
    let Some(first) = sources.first() else {
        return Err(refuse("there are none".to_string()));
    };
    let nlist = first.nlist();
    for source in sources {
        if source.nlist() != nlist || !source.same_codes(first) {
            return Err(refuse(format!(
                "{} and {} do not code alike, non-residually",
                first.path().display(),
                source.path().display()
            )));
        }
    }
    let range = first.centroids_range();
    if centroids.len() != range.len() {
        return Err(refuse(format!(
            "{} bytes of centroids, and the index holds {}",
            centroids.len(),
            range.len()
        )));
    }
    let mut head = first
        .head_bytes(from.len() as u64)
        .ok_or_else(|| refuse(format!("{} stores a direct map", first.path().display())))?;
    head[range].copy_from_slice(centroids);
    write_lists(
        sources,
        slot_counts,
        from,
        head,
        |new, place| match list_of(new, (place >> 32) as usize) {
            Ok(list) if (list as usize) < nlist => Ok(list as usize),
            Ok(list) => Err(format!(
                "slot {new}'s list {list} is past the last, {nlist}"
            )),
            Err(reason) => Err(reason),
        },
        out,
    )
    .map_err(|error| match error {
        VectorStoreError::OpenFailed { reason } => refuse(reason),
        other => other,
    })
}

/// The file: `head`, then every new slot's code, from its source, in the list `list(new
/// slot, its place in its source)` returns, ids ascending in each.
fn write_lists(
    sources: &[&IvfLayout],
    slot_counts: &[u32],
    from: &[(u16, u32)],
    head: Vec<u8>,
    list: impl Fn(usize, u64) -> Result<usize, String>,
    out: &Path,
) -> Result<u64, VectorStoreError> {
    let refuse = |reason: String| VectorStoreError::OpenFailed {
        reason: format!("the indexes cannot be merged: {reason}"),
    };
    let first = sources[0];
    let nlist = first.nlist();
    let size = first.code_size();
    let places: Vec<Vec<u64>> = sources
        .iter()
        .zip(slot_counts)
        .map(|(source, &slots)| {
            positions(source, slots)
                .map(|places| {
                    places
                        .into_iter()
                        .map(|place| place.load(Ordering::Relaxed))
                        .collect()
                })
                .map_err(|reason| refuse(format!("{}: {reason}", source.path().display())))
        })
        .collect::<Result<_, _>>()?;

    // Each list's entries, new slots ascending: `(new slot, source, its list, offset in it)`.
    let mut lists: Vec<Vec<(u32, u16, u32, u32)>> = vec![Vec::new(); nlist];
    for (new, &(seg, slot)) in from.iter().enumerate() {
        let place = places
            .get(seg as usize)
            .and_then(|places| places.get(slot as usize))
            .copied()
            .ok_or_else(|| refuse(format!("segment {seg} has no slot {slot}")))?;
        let to = list(new, place).map_err(refuse)?;
        lists[to].push((new as u32, seg, (place >> 32) as u32, place as u32));
    }
    drop(places);

    let failed = |error: std::io::Error| VectorStoreError::CommitFailed {
        reason: format!("{}: {error}", out.display()),
    };
    let mut file = BufWriter::with_capacity(1 << 20, File::create(out).map_err(failed)?);
    let mut write = |bytes: &[u8]| file.write_all(bytes).map_err(failed);
    write(&head)?;
    write(b"ilar")?;
    write(&(nlist as u64).to_le_bytes())?;
    write(&(size as u64).to_le_bytes())?;
    write(b"full")?;
    write(&(nlist as u64).to_le_bytes())?;
    for list in &lists {
        write(&(list.len() as u64).to_le_bytes())?;
    }
    for entries in &lists {
        for &(_, seg, list, offset) in entries {
            let at = offset as usize * size;
            write(&sources[seg as usize].codes(list as usize)[at..at + size])?;
        }
        for &(new, _, _, _) in entries {
            write(&i64::from(new).to_le_bytes())?;
        }
    }
    file.flush().map_err(failed)?;
    file.get_ref().sync_all().map_err(failed)?;
    Ok(from.len() as u64)
}

#[cfg(test)]
#[path = "merge_tests.rs"]
mod tests;
