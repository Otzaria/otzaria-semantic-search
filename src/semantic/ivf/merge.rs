//! An index for a segment made of other segments' slots — a compaction's — from their
//! indexes, without FAISS and without training: when every source index is on one
//! quantizer (the same centroids and scalar-quantizer ranges, as a delta built with
//! `--base-index` is on its base's), a slot's 8-bit code is the same in any of them, so
//! each new slot's code is copied from the list it was in, under its new id.
//!
//! The file is what FAISS writes for the index: the sources' bytes up to their inverted
//! lists with the vector count changed, then the lists (sizes `full`), ids ascending in
//! each, as the build tool's are.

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
    let d = first.dim();
    for source in &sources[1..] {
        let same = source.dim() == d
            && source.nlist() == nlist
            && source.by_residual() == first.by_residual()
            && source.vmin() == first.vmin()
            && source.vdiff() == first.vdiff()
            && (0..nlist).all(|list| source.centroid_bytes(list) == first.centroid_bytes(list));
        if !same {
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

    // Each list's entries, new slots ascending: `(new slot, source, offset in its list)`.
    let mut lists: Vec<Vec<(u32, u16, u32)>> = vec![Vec::new(); nlist];
    for (new, &(seg, slot)) in from.iter().enumerate() {
        let place = places
            .get(seg as usize)
            .and_then(|places| places.get(slot as usize))
            .copied()
            .ok_or_else(|| refuse(format!("segment {seg} has no slot {slot}")))?;
        lists[(place >> 32) as usize].push((new as u32, seg, place as u32));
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
    write(&(d as u64).to_le_bytes())?;
    write(b"full")?;
    write(&(nlist as u64).to_le_bytes())?;
    for list in &lists {
        write(&(list.len() as u64).to_le_bytes())?;
    }
    for (list, entries) in lists.iter().enumerate() {
        for &(_, seg, offset) in entries {
            let at = offset as usize * d;
            write(&sources[seg as usize].codes(list)[at..at + d])?;
        }
        for &(new, _, _) in entries {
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
