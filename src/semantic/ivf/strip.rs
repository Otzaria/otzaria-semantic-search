//! A vectorless segment made from a full one and its IVF index: the segment written again
//! without VECTORS, naming the index ([`IvfBinding`]), with the index and a runs table of
//! its own beside it.

use super::layout::IvfLayout;
use super::runs::build_runs;
use super::vectors::{read_rotation, rotation_path, sidecar_paths, IvfVectors};
use crate::errors::VectorStoreError;
use crate::semantic::oxv::format::{IvfBinding, BINDING_ROTATED};
use crate::semantic::oxv::reader::Segment;
use crate::semantic::oxv::writer::{strip_vectors, vectorless_segment_id, WrittenSegment};
use crate::semantic::versioning::hex;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

/// What [`strip_beside`] wrote.
#[derive(Debug, Clone)]
pub struct Stripped {
    pub segment: WrittenSegment,
    pub runs: PathBuf,
    pub index: PathBuf,
    /// The rotation, for an index built over rotated vectors.
    pub rotation: Option<PathBuf>,
    /// Whether the index was hard-linked rather than copied.
    pub linked: bool,
}

/// Make the vectorless form of `segment` — whose index must sit beside it — in `out_dir`:
/// `<id>.oxv`, `<id>.ivf.runs`, and `<id>.ivf.faiss` (and `<id>.ivf.rot`, for an index
/// built over rotated vectors, which the segment names too), hard links to the index's
/// files where the file system allows them and copies elsewhere. Every file is read back and checked
/// together before it returns. Nothing in `out_dir` is replaced.
///
/// # Errors
///
/// [`VectorStoreError::OpenFailed`] when the segment has no index beside it, one that
/// does not describe it, or one whose codes only pick candidates
/// ([`CodeKind::scores_alone`](super::layout::CodeKind::scores_alone));
/// [`VectorStoreError::CommitFailed`] when a file cannot be written or `segment` cannot be
/// stripped ([`strip_vectors`]); what opening the result refuses.
pub fn strip_beside(segment: &Segment, out_dir: &Path) -> Result<Stripped, VectorStoreError> {
    let commit = |what: &str, error: std::io::Error| VectorStoreError::CommitFailed {
        reason: format!("{what}: {error}"),
    };
    let (index_path, _) = sidecar_paths(segment.path());
    if !index_path.exists() {
        return Err(VectorStoreError::OpenFailed {
            reason: format!(
                "{} has no IVF index beside it to keep its vectors",
                segment.path().display()
            ),
        });
    }
    let layout = IvfLayout::open(&index_path)?;
    if layout.ntotal() != u64::from(segment.slot_count()) || layout.dim() != segment.codec().dim() {
        return Err(VectorStoreError::OpenFailed {
            reason: format!(
                "{} holds {} vectors of width {}, and {} {} of width {}",
                index_path.display(),
                layout.ntotal(),
                layout.dim(),
                segment.path().display(),
                segment.slot_count(),
                segment.codec().dim()
            ),
        });
    }

    if !layout.kind().scores_alone() {
        return Err(VectorStoreError::OpenFailed {
            reason: format!(
                "{} holds {} codes, which only pick candidates for the vectors {} keeps: they \
                 cannot stand in for them",
                index_path.display(),
                layout.kind(),
                segment.path().display()
            ),
        });
    }

    let source_rotation = rotation_path(segment.path());
    let rotation_crc32 = if source_rotation.exists() {
        Some(read_rotation(&source_rotation, &layout)?.1)
    } else {
        None
    };
    let binding = IvfBinding {
        source_segment_id: segment.segment_id(),
        index_len: layout.file_len(),
        index_sha256: sha256_file(&index_path)
            .map_err(|error| commit(&index_path.display().to_string(), error))?,
        index_fingerprint: layout.fingerprint(),
        nlist: layout.nlist() as u32,
        rotation_crc32: rotation_crc32.unwrap_or(0),
        flags: if rotation_crc32.is_some() {
            BINDING_ROTATED
        } else {
            0
        },
    };
    let id = hex(&vectorless_segment_id(
        &binding.source_segment_id,
        &binding.index_sha256,
    ));
    let out = out_dir.join(format!("{id}.oxv"));
    let (index, runs_path) = sidecar_paths(&out);
    let rotation = rotation_crc32.map(|_| rotation_path(&out));
    if let Some(there) = [
        Some(&out),
        Some(&index),
        Some(&runs_path),
        rotation.as_ref(),
    ]
    .into_iter()
    .flatten()
    .find(|path| path.exists())
    {
        return Err(VectorStoreError::CommitFailed {
            reason: format!("{} is there already", there.display()),
        });
    }
    let written = strip_vectors(segment, binding, &out)
        .map_err(|error| commit(&format!("stripping into {}", out.display()), error))?;
    let vectorless = Segment::open(&out)?;
    // Built before the index is placed: it checks the ids are the slots, ascending in every
    // list, which finding a slot by its list relies on.
    let runs = match build_runs(&layout, &vectorless) {
        Ok(runs) => runs,
        Err(error) => {
            drop(vectorless);
            let _ = std::fs::remove_file(&out);
            return Err(error);
        }
    };

    let linked = place(&index_path, &index)?;
    if let Some(rotation) = &rotation {
        place(&source_rotation, rotation)?;
    }
    runs.write(&runs_path)?;
    IvfVectors::open_beside(&vectorless)?
        .ok_or_else(|| VectorStoreError::OpenFailed {
            reason: format!("{} vanished as it was placed", index.display()),
        })?
        .verify(&vectorless)?;
    Ok(Stripped {
        segment: written,
        runs: runs_path,
        index,
        rotation,
        linked,
    })
}

/// `from` at `to`: a hard link where the file system allows one, `true`, and a copy
/// elsewhere.
fn place(from: &Path, to: &Path) -> Result<bool, VectorStoreError> {
    let commit = |error: std::io::Error| VectorStoreError::CommitFailed {
        reason: format!("placing {} at {}: {error}", from.display(), to.display()),
    };
    let canonical = from.canonicalize().map_err(commit)?;
    match std::fs::hard_link(&canonical, to) {
        Ok(()) => Ok(true),
        Err(_) => std::fs::copy(&canonical, to).map(|_| false).map_err(commit),
    }
}

fn sha256_file(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 8 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(hasher.finalize().into());
        }
        hasher.update(&buffer[..read]);
    }
}
