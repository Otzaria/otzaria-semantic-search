//! A vectorless segment made from a full one and its IVF index: the segment written again
//! without VECTORS, naming the index ([`IvfBinding`]), with the index and a runs table of
//! its own beside it.

use super::layout::IvfLayout;
use super::runs::build_runs;
use super::vectors::{sidecar_paths, IvfVectors};
use crate::errors::VectorStoreError;
use crate::semantic::oxv::format::IvfBinding;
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
    /// Whether the index was hard-linked rather than copied.
    pub linked: bool,
}

/// Make the vectorless form of `segment` — whose index must sit beside it — in `out_dir`:
/// `<id>.oxv`, `<id>.ivf.runs`, and `<id>.ivf.faiss`, a hard link to the index where the
/// file system allows one and a copy elsewhere. Every file is read back and checked
/// together before it returns. Nothing in `out_dir` is replaced.
///
/// # Errors
///
/// [`VectorStoreError::OpenFailed`] when the segment has no index beside it, or one that
/// does not describe it; [`VectorStoreError::CommitFailed`] when a file cannot be written
/// or `segment` cannot be stripped ([`strip_vectors`]); what opening the result refuses.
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

    let binding = IvfBinding {
        source_segment_id: segment.segment_id(),
        index_len: layout.file_len(),
        index_sha256: sha256_file(&index_path)
            .map_err(|error| commit(&index_path.display().to_string(), error))?,
        index_head_crc32: layout.head_crc32(),
        nlist: layout.nlist() as u32,
    };
    let id = hex(&vectorless_segment_id(
        &binding.source_segment_id,
        &binding.index_sha256,
    ));
    let out = out_dir.join(format!("{id}.oxv"));
    let (index, runs_path) = sidecar_paths(&out);
    if let Some(there) = [&out, &index, &runs_path]
        .into_iter()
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

    let canonical = index_path
        .canonicalize()
        .map_err(|error| commit(&index_path.display().to_string(), error))?;
    let linked = match std::fs::hard_link(&canonical, &index) {
        Ok(()) => true,
        Err(_) => {
            std::fs::copy(&canonical, &index)
                .map_err(|error| commit(&format!("copying to {}", index.display()), error))?;
            false
        }
    };
    runs.write(&runs_path)?;
    IvfVectors::open_beside(&vectorless)?.ok_or_else(|| VectorStoreError::OpenFailed {
        reason: format!("{} vanished as it was placed", index.display()),
    })?;
    Ok(Stripped {
        segment: written,
        runs: runs_path,
        index,
        linked,
    })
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
