//! Installing the IVF index a release publishes beside its segment.
//!
//! The index is derived from the segment, and beside a full segment optional: a set searches
//! exactly without it. A host may install it with the segment, in one install
//! ([`install_package_with_ivf`](super::install_package_with_ivf)), or later with
//! [`install_ivf`], which finds the segment's release manifest — the `<id>.package.json` the
//! install kept — checks the download against it and against the installed segment, builds
//! the runs table from the two, and puts the files beside the segment, where the next open
//! finds them. Both check and place the files alike:
//!
//! ```text
//! segments/<id>.ivf.faiss   the index, as published
//! segments/<id>.ivf.rot     its rotation, when it was built with one
//! segments/<id>.ivf.runs    built here, bound to the segment's bytes and the index
//! ```
//!
//! They go with the segment's other files once no generation uses it.
//!
//! A **vectorless** segment's vectors are its index's codes, so for one the index is not
//! optional: its release must publish the very index (and rotation) its `IVF_BINDING`
//! names, and it installs only with them, in one install, so that no generation without
//! them is ever published. [`install_ivf`] finds the segment from the generation's document,
//! not by opening the set, so it can still repair a set whose runs table a scrub set aside.

use super::files::{io_error, rename_into_place, segment_file, sync_set_dir, write_atomically};
use super::files::{read_generation, read_pointer, SetLock, CURRENT, PREVIOUS};
use super::files::{SEGMENTS_DIR, STAGING_DIR};
use super::install::{copy_hashing, full_or_io, ReleaseIvf, ReleaseManifest, ReleaseSegment};
use super::{recover, retry};
use crate::cancellation::CancellationToken;
use crate::errors::{ArtifactError, SemanticSearchError};
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::runs::{build_runs, Runs};
use crate::semantic::oxv::reader::Segment;
use crate::semantic::versioning::hex;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

/// The files of a release's IVF index, downloaded and uncompressed.
#[derive(Debug, Clone, Copy)]
pub struct IvfSource<'a> {
    /// The installed segment they belong to.
    pub segment_id: &'a str,
    pub index: &'a Path,
    /// For an index built with a rotation, and only for one.
    pub rotation: Option<&'a Path>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IvfInstallReport {
    pub segment_id: String,
    pub index_bytes: u64,
    /// The runs of the table built for it.
    pub runs: u64,
}

/// Check `source` against the release manifest of its installed segment and against the
/// segment, build its runs table, and place all of it beside the segment. The set is locked
/// throughout; a set already open sees the index once it is opened again. Sidecars there
/// before are replaced.
///
/// # Errors
///
/// [`ArtifactError::MetadataUnusable`] when the segment is not in the generation `CURRENT`
/// (or, when that does not read, `PREVIOUS`) names, or its release publishes no index;
/// [`ArtifactError::PayloadChecksumFailed`] and
/// [`ArtifactError::ManifestDisagreesWithPayload`] for files that are not the ones the
/// manifest names, an index that does not describe the segment, or — for a vectorless
/// segment — not the index and rotation it names;
/// [`SemanticSearchError::Cancelled`]; I/O errors, nothing placed.
pub fn install_ivf(
    dir: &Path,
    source: &IvfSource<'_>,
    cancel: &CancellationToken,
) -> Result<IvfInstallReport, SemanticSearchError> {
    let _lock = SetLock::take(dir)?;
    recover(dir)?;
    let id = source.segment_id;
    let unusable = |reason: String| ArtifactError::MetadataUnusable {
        path: dir.display().to_string(),
        reason,
    };
    let entry = [CURRENT, PREVIOUS]
        .into_iter()
        .filter_map(|name| read_pointer(dir, name).ok().flatten())
        .find_map(|pointer| read_generation(dir, &pointer).ok())
        .and_then(|document| document.segments.into_iter().find(|entry| entry.id == id))
        .ok_or_else(|| unusable(format!("segment {id} is not in the set's live generation")))?;
    let segment = &Segment::open(&dir.join(&entry.file))?;
    if hex(&segment.segment_id()) != id || segment.size() != entry.size {
        return Err(unusable(format!(
            "{} is not the segment {id} its generation names",
            entry.file
        ))
        .into());
    }
    let manifest_path = dir.join(SEGMENTS_DIR).join(format!("{id}.package.json"));
    let manifest: ReleaseManifest = fs::read(&manifest_path)
        .map_err(|error| error.to_string())
        .and_then(|bytes| serde_json::from_slice(&bytes).map_err(|error| error.to_string()))
        .map_err(|error| unusable(format!("{}: {error}", manifest_path.display())))?;
    let Some(ivf) = manifest.ivf else {
        return Err(unusable(format!("segment {id}'s release publishes no IVF index")).into());
    };
    check_rotation_given(id, &ivf, source.rotation.is_some())?;

    let staging = dir.join(STAGING_DIR);
    fs::create_dir_all(&staging).map_err(io_error(format!("creating {}", staging.display())))?;
    let staged = |extension: &str| staging.join(format!("{id}.{extension}"));
    let (index, runs, rotation) = (staged("ivf.faiss"), staged("ivf.runs"), staged("ivf.rot"));
    let result = (|| {
        copy_checked(source.index, &index, &ivf.index, cancel)?;
        if let (Some(from), Some(expected)) = (source.rotation, &ivf.rotation) {
            copy_checked(from, &rotation, expected, cancel)?;
        }
        build_checked_runs(
            segment,
            id,
            &ivf,
            &index,
            source.rotation.map(|_| rotation.as_path()),
            &runs,
            cancel,
        )
    })();
    let count = match result {
        Ok(count) => count,
        Err(error) => {
            for path in [&index, &runs, &rotation] {
                let _ = fs::remove_file(path);
            }
            return Err(error);
        }
    };
    let staged = StagedIvf {
        index,
        rotation: source.rotation.map(|_| rotation),
        runs,
        runs_count: count,
    };
    place_sidecars(dir, id, &staged, &mut Vec::new(), cancel)?;
    staged.remove_leftovers();
    log::info!(
        "Installed the IVF index of segment {id} into {}: {} lists, {count} runs",
        dir.display(),
        ivf.nlist
    );
    Ok(IvfInstallReport {
        segment_id: id.to_string(),
        index_bytes: ivf.index.size,
        runs: count,
    })
}

/// A rotation is given exactly when the release publishes one.
pub(super) fn check_rotation_given(
    id: &str,
    ivf: &ReleaseIvf,
    given: bool,
) -> Result<(), ArtifactError> {
    if given == ivf.rotation.is_some() {
        return Ok(());
    }
    Err(ArtifactError::ManifestDisagreesWithPayload {
        reason: format!(
            "segment {id}'s release publishes its IVF index {} a rotation",
            if ivf.rotation.is_some() {
                "with"
            } else {
                "without"
            }
        ),
    })
}

/// Check `index` (and `rotation`), already the bytes `ivf` names, against `segment` — for a
/// vectorless one, that they are the very files its `IVF_BINDING` names — and write the runs
/// table built from the two to `runs`, read back and verified. The runs it holds.
pub(super) fn build_checked_runs(
    segment: &Segment,
    id: &str,
    ivf: &ReleaseIvf,
    index: &Path,
    rotation: Option<&Path>,
    runs: &Path,
    cancel: &CancellationToken,
) -> Result<u64, SemanticSearchError> {
    let disagree = |reason: String| ArtifactError::ManifestDisagreesWithPayload { reason };
    let layout = IvfLayout::open(index)?;
    if let Some(binding) = segment.ivf_binding() {
        let rotation_crc32 = match rotation {
            Some(rotation) => Some(crc32fast::hash(
                &fs::read(rotation).map_err(io_error(format!("reading {}", rotation.display())))?,
            )),
            None => None,
        };
        if hex(&binding.index_sha256) != ivf.index.sha256
            || layout.file_len() != binding.index_len
            || layout.fingerprint() != binding.index_fingerprint
            || rotation_crc32 != binding.rotated().then_some(binding.rotation_crc32)
        {
            return Err(disagree(format!(
                "segment {id} is vectorless, and its release's IVF index or rotation is not the \
                 one it names"
            ))
            .into());
        }
    }
    if layout.nlist() != ivf.nlist as usize
        || layout.ntotal() != u64::from(segment.slot_count())
        || layout.dim() != segment.codec().dim()
    {
        return Err(disagree(format!(
            "the IVF index holds {} vectors of width {} in {} lists, and segment {id} {} of \
             width {} in the {} its manifest names",
            layout.ntotal(),
            layout.dim(),
            layout.nlist(),
            segment.slot_count(),
            segment.codec().dim(),
            ivf.nlist
        ))
        .into());
    }
    if cancel.is_cancelled() {
        return Err(SemanticSearchError::Cancelled);
    }
    let table = build_runs(&layout, segment)?;
    write_atomically(runs, &table.to_bytes()).map_err(|error| full_or_io(error, runs, 0, 0))?;
    let table = Runs::open(runs, &layout, segment)?;
    table.verify(&layout, segment)?;
    Ok(table.run_count() as u64)
}

/// The checked files of one index, ready to go beside their segment.
pub(super) struct StagedIvf {
    pub index: PathBuf,
    pub rotation: Option<PathBuf>,
    pub runs: PathBuf,
    pub runs_count: u64,
}

impl StagedIvf {
    /// Remove what placing left where it was: files kept because the same bytes were in place.
    pub fn remove_leftovers(&self) {
        for path in [Some(&self.index), self.rotation.as_ref(), Some(&self.runs)]
            .into_iter()
            .flatten()
        {
            let _ = retry::remove_file(path);
        }
    }
}

/// Place `staged` beside segment `id` — the index last: a reader that finds it finds the
/// rest, and one that opens between two renames refuses a mismatched pair — keeping a file
/// that already holds the same bytes (mapped by a reader, perhaps) and removing a rotation
/// the index does not have. Each file moved is pushed onto `moved`, `(from, to)`, as it goes.
pub(super) fn place_sidecars(
    dir: &Path,
    id: &str,
    staged: &StagedIvf,
    moved: &mut Vec<(PathBuf, PathBuf)>,
    cancel: &CancellationToken,
) -> Result<(), SemanticSearchError> {
    let segment_path = dir.join(segment_file(id));
    let beside = |extension: &str| -> PathBuf { segment_path.with_extension(extension) };
    let mut place = |from: &Path, to: PathBuf| -> Result<(), SemanticSearchError> {
        if same_bytes(from, &to, cancel)? {
            return Ok(());
        }
        rename_into_place(from, &to).map_err(io_error(format!("placing {}", to.display())))?;
        moved.push((from.to_path_buf(), to));
        Ok(())
    };
    match &staged.rotation {
        Some(rotation) => place(rotation, beside("ivf.rot"))?,
        None if beside("ivf.rot").exists() => {
            let stale = beside("ivf.rot");
            retry::remove_file(&stale)
                .map_err(io_error(format!("removing {}", stale.display())))?;
        }
        None => {}
    }
    place(&staged.runs, beside("ivf.runs"))?;
    place(&staged.index, beside("ivf.faiss"))?;
    let segments = dir.join(SEGMENTS_DIR);
    sync_set_dir(&segments).map_err(io_error(format!("flushing {}", segments.display())))?;
    Ok(())
}

/// Whether `a` and `b` both exist and hold the same bytes.
fn same_bytes(a: &Path, b: &Path, cancel: &CancellationToken) -> Result<bool, SemanticSearchError> {
    let (Ok(left), Ok(right)) = (fs::metadata(a), fs::metadata(b)) else {
        return Ok(false);
    };
    if left.len() != right.len() {
        return Ok(false);
    }
    let open =
        |path: &Path| fs::File::open(path).map_err(io_error(format!("reading {}", path.display())));
    let (mut left, mut right) = (open(a)?, open(b)?);
    let (mut x, mut y) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    loop {
        if cancel.is_cancelled() {
            return Err(SemanticSearchError::Cancelled);
        }
        let read = left
            .read(&mut x)
            .map_err(io_error(format!("reading {}", a.display())))?;
        if read == 0 {
            return Ok(true);
        }
        right
            .read_exact(&mut y[..read])
            .map_err(io_error(format!("reading {}", b.display())))?;
        if x[..read] != y[..read] {
            return Ok(false);
        }
    }
}

/// Copy `from` to `to`, refusing bytes other than `expected`'s.
pub(super) fn copy_checked(
    from: &Path,
    to: &Path,
    expected: &ReleaseSegment,
    cancel: &CancellationToken,
) -> Result<(), SemanticSearchError> {
    let size = fs::metadata(from)
        .map_err(io_error(format!("inspecting {}", from.display())))?
        .len();
    let name = to
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    if size != expected.size {
        return Err(ArtifactError::ManifestDisagreesWithPayload {
            reason: format!(
                "{name} is {size} bytes, and its manifest declares {}",
                expected.size
            ),
        }
        .into());
    }
    let sha256 = copy_hashing(from, to, size, cancel)?;
    if sha256 != expected.sha256 {
        return Err(ArtifactError::PayloadChecksumFailed {
            payload: name,
            expected: expected.sha256.clone(),
            actual: sha256,
        }
        .into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "sidecar_tests.rs"]
mod tests;
