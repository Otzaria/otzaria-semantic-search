//! Installing a server's retrain release: new coarse centroids for a set's non-residual
//! IVF indexes, and the list of every slot of the segments the server published.
//!
//! A non-residual code is of its vector alone, so moving it to another list changes
//! nothing but which searches read it; the release ships no codes. A device moves its
//! codes segment by segment, each index relisted on its own under the release's centroids
//! ([`write_relisted`]), in bounded memory: no segment is compacted, and no record changes.
//! The new files are published with a new generation in one flip, through a journal, so a
//! crash at any step leaves the live generation serving. Each new index is byte for byte the
//! index a server build of its segment on those centroids would hold.
//!
//! Each segment's slots find their lists by the segment itself, when the release published
//! it (its id, SHA-256, size and slots as the generation names them); by its `.origin`,
//! for a segment an earlier compaction or retrain made of published ones; or by its own
//! lists, for an index already on the release's centroids (a delta built after the retrain).
//! A release that covers a segment none of these ways, an index that codes residuals or
//! other SQ ranges, or files that are not the ones its manifest names, is refused before
//! anything is written. See `docs/ARTIFACT_CONTRACT.md` §3.9.

use super::compact::{carry_sources, next_of, sha256_file};
use super::files::{
    self, hash_file, io_error, next_generation, read_pointer, sha256_hex, SetLock, SetSegment,
    CURRENT, SEGMENTS_DIR, STAGING_DIR,
};
use super::install::{reached, NewGeneration, Step};
use super::origin::{origin_path, Origin};
use super::{recover, retry, space, SegmentSet};
use crate::cancellation::CancellationToken;
use crate::errors::{ArtifactError, SemanticSearchError, VectorStoreError};
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::merge::{write_relisted, DEFAULT_BUDGET};
use crate::semantic::ivf::runs::{build_runs, Runs};
use crate::semantic::ivf::{rotation_path, sidecar_paths};
use crate::semantic::oxv::format::{IvfBinding, BINDING_ROTATED};
use crate::semantic::oxv::reader::Segment;
use crate::semantic::oxv::writer::rebind_vectorless;
use crate::semantic::versioning::hex;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// `format` of a retrain manifest.
pub const RETRAIN_FORMAT: &str = "otzaria-ivf-retrain";
/// `formatVersion` of a retrain manifest.
pub const RETRAIN_FORMAT_VERSION: u32 = 1;

/// What `tools/ivf/retrain_ivf.py release` writes as `<id>.retrain.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetrainManifest {
    pub format: String,
    pub format_version: u32,
    pub retrain_id: String,
    pub identity_digest: String,
    pub library_version: u32,
    pub d: usize,
    pub nlist: usize,
    pub codes: String,
    pub by_residual: bool,
    pub rotated: bool,
    /// SHA-256 of the SQ ranges every index must already hold: `vmin` then `vdiff`.
    pub sq_sha256: String,
    /// `nlist × d` little-endian `f32`s.
    pub centroids: RetrainFile,
    /// A little-endian `u16` list per slot, segment after segment in `segments`' order.
    pub assignment: RetrainFile,
    pub segments: Vec<RetrainSegment>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrainFile {
    pub file: String,
    pub sha256: String,
    pub size: u64,
}

/// A segment the server published, as a generation names it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrainSegment {
    pub id: String,
    pub sha256: String,
    pub size: u64,
    pub slots: u32,
}

/// A retrain release, downloaded and uncompressed.
#[derive(Debug, Clone, Copy)]
pub struct RetrainFiles<'a> {
    pub manifest_json: &'a str,
    pub centroids: &'a Path,
    pub assignment: &'a Path,
}

/// What an install of a retrain release did.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrainReport {
    pub retrain_id: String,
    /// Every index was already on the release's centroids; nothing changed.
    pub already_applied: bool,
    pub generation: u64,
    pub segments_before: u32,
    /// Every slot of the set's indexes, live or not.
    pub slots: u64,
    /// The largest list over the mean, summed over the set's indexes, before and after.
    pub max_over_mean_before: f64,
    pub max_over_mean_after: f64,
    pub elapsed_ms: u64,
}

/// A checked release: its manifest, centroids and mapped assignment.
pub(super) struct Retrain {
    pub manifest: RetrainManifest,
    pub centroids: Vec<u8>,
    assignment: Mmap,
    /// Each published segment's first entry in the assignment, by id.
    offsets: HashMap<String, (u64, usize)>,
}

/// How one source segment's slots find their lists.
pub(super) enum SourceLists {
    /// Published: its slot `s` is the assignment's entry `offset + s`.
    Release { offset: u64 },
    /// Compacted from published segments: its origin, and each origin source's offset.
    Origin { origin: Origin, offsets: Vec<u64> },
    /// Already on the release's centroids: its own lists.
    Own,
}

impl Retrain {
    fn load(
        files: &RetrainFiles<'_>,
        published: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<Self, SemanticSearchError> {
        if let Some(published) = published {
            let actual = sha256_hex(files.manifest_json.as_bytes());
            if actual != published {
                return Err(ArtifactError::UnexpectedArtifactDigest {
                    expected: published.to_string(),
                    actual,
                }
                .into());
            }
        }
        let unusable = |reason: String| ArtifactError::MetadataUnusable {
            path: files.centroids.display().to_string(),
            reason,
        };
        let manifest: RetrainManifest =
            serde_json::from_str(files.manifest_json).map_err(|error| {
                unusable(format!("not a retrain manifest this build reads: {error}"))
            })?;
        if manifest.format != RETRAIN_FORMAT || manifest.format_version != RETRAIN_FORMAT_VERSION {
            return Err(unusable(format!(
                "a {} v{} manifest, not {RETRAIN_FORMAT} v{RETRAIN_FORMAT_VERSION}",
                manifest.format, manifest.format_version
            ))
            .into());
        }
        if manifest.by_residual
            || manifest.codes != "sq8"
            || manifest.nlist == 0
            || manifest.nlist > 1 << 16
        {
            return Err(unusable(format!(
                "a retrain of {} codes, residual {}, in {} lists: only non-residual SQ8 of at most \
                 65536 lists is moved",
                manifest.codes, manifest.by_residual, manifest.nlist
            ))
            .into());
        }
        let disagree = |reason: String| ArtifactError::ManifestDisagreesWithPayload { reason };
        let checked = |path: &Path, expected: &RetrainFile| -> Result<(), SemanticSearchError> {
            let size = std::fs::metadata(path)
                .map_err(|error| unusable(format!("{}: {error}", path.display())))?
                .len();
            if size != expected.size {
                return Err(disagree(format!(
                    "{} is {size} bytes, and the retrain manifest declares {}",
                    expected.file, expected.size
                ))
                .into());
            }
            let sha256 = hash_file(path, cancel)?;
            if sha256 != expected.sha256 {
                return Err(ArtifactError::PayloadChecksumFailed {
                    payload: expected.file.clone(),
                    expected: expected.sha256.clone(),
                    actual: sha256,
                }
                .into());
            }
            Ok(())
        };
        if manifest.centroids.size != (manifest.nlist * manifest.d * 4) as u64 {
            return Err(disagree(format!(
                "{} bytes of centroids for {} lists of width {}",
                manifest.centroids.size, manifest.nlist, manifest.d
            ))
            .into());
        }
        let slots: u64 = manifest.segments.iter().map(|s| u64::from(s.slots)).sum();
        if manifest.assignment.size != 2 * slots {
            return Err(disagree(format!(
                "{} bytes of assignment for {slots} slots",
                manifest.assignment.size
            ))
            .into());
        }
        checked(files.centroids, &manifest.centroids)?;
        checked(files.assignment, &manifest.assignment)?;
        let centroids = std::fs::read(files.centroids)
            .map_err(|error| unusable(format!("{}: {error}", files.centroids.display())))?;
        let file = File::open(files.assignment)
            .map_err(|error| unusable(format!("{}: {error}", files.assignment.display())))?;
        // SAFETY: read only; a file changed under the map at worst yields lists that the
        // written index's checks and runs table refuse.
        let assignment = unsafe { Mmap::map(&file) }
            .map_err(|error| unusable(format!("{}: {error}", files.assignment.display())))?;
        if sha256_hex(&centroids) != manifest.centroids.sha256
            || assignment.len() as u64 != manifest.assignment.size
        {
            return Err(
                disagree("the release's files changed while it was checked".to_string()).into(),
            );
        }
        let mut offsets = HashMap::new();
        let mut next = 0u64;
        for (index, segment) in manifest.segments.iter().enumerate() {
            offsets.insert(segment.id.clone(), (next, index));
            next += u64::from(segment.slots);
        }
        Ok(Self {
            manifest,
            centroids,
            assignment,
            offsets,
        })
    }

    /// Entry `at` of the assignment.
    fn entry(&self, at: u64) -> u32 {
        let at = at as usize * 2;
        u32::from(u16::from_le_bytes([
            self.assignment[at],
            self.assignment[at + 1],
        ]))
    }

    /// How each segment of `set` finds its lists, given each one's index; `None` when every
    /// index is on the release's centroids already.
    pub fn plan(
        &self,
        set: &SegmentSet,
        layouts: &[IvfLayout],
    ) -> Result<Option<Vec<SourceLists>>, String> {
        let manifest = &self.manifest;
        let mut plan = Vec::new();
        for ((segment, entry), layout) in set
            .segments()
            .iter()
            .zip(&set.document().segments)
            .zip(layouts)
        {
            if hex(&segment.identity_digest()) != manifest.identity_digest {
                return Err(format!(
                    "segment {} is of another identity than the release",
                    entry.id
                ));
            }
            if layout.by_residual() {
                return Err(format!("segment {}'s index codes residuals", entry.id));
            }
            if layout.nlist() != manifest.nlist || layout.dim() != manifest.d {
                return Err(format!(
                    "segment {}'s index has {} lists of width {}, the release {} of {}",
                    entry.id,
                    layout.nlist(),
                    layout.dim(),
                    manifest.nlist,
                    manifest.d
                ));
            }
            if sha256_hex(&layout.sq_bytes()) != manifest.sq_sha256 {
                return Err(format!(
                    "segment {}'s index has other SQ ranges than the release's",
                    entry.id
                ));
            }
            if layout.all_centroid_bytes() == &self.centroids[..] {
                plan.push(SourceLists::Own);
                continue;
            }
            if let Some(&(offset, index)) = self.offsets.get(&entry.id) {
                let published = &manifest.segments[index];
                if published.sha256 != entry.sha256
                    || published.size != entry.size
                    || published.slots != segment.slot_count()
                {
                    return Err(format!(
                        "segment {} is not the one the release names under its id",
                        entry.id
                    ));
                }
                plan.push(SourceLists::Release { offset });
                continue;
            }
            let path = origin_path(segment.path());
            if !path.exists() {
                return Err(format!(
                    "the release does not cover segment {}, and no origin names its slots' segments",
                    entry.id
                ));
            }
            let origin = Origin::read(&path, segment.segment_id(), segment.slot_count())?;
            let offsets = origin
                .sources
                .iter()
                .map(|(id, slots)| {
                    let id = hex(id);
                    match self.offsets.get(&id) {
                        Some(&(offset, index)) if manifest.segments[index].slots == *slots => Ok(offset),
                        Some(_) => Err(format!("segment {id} has another slot count in the release")),
                        None => Err(format!(
                            "segment {}'s slots come from segment {id}, which the release does not cover",
                            entry.id
                        )),
                    }
                })
                .collect::<Result<_, _>>()?;
            plan.push(SourceLists::Origin { origin, offsets });
        }
        if plan.iter().all(|lists| matches!(lists, SourceLists::Own)) {
            return Ok(None);
        }
        Ok(Some(plan))
    }

    /// The new list of source `lists`' slot `slot`, whose list in its own index is `own`.
    pub fn list(&self, lists: &SourceLists, slot: u32, own: usize) -> Result<u32, String> {
        match lists {
            SourceLists::Release { offset } => Ok(self.entry(offset + u64::from(slot))),
            SourceLists::Origin { origin, offsets } => {
                let (source, at) = origin
                    .lookup(slot)
                    .ok_or_else(|| format!("slot {slot} is outside its origin"))?;
                Ok(self.entry(offsets[source as usize] + u64::from(at)))
            }
            SourceLists::Own => Ok(own as u32),
        }
    }
}

/// Install a retrain release into the set at `dir`: every index's codes moved into the
/// lists the release names, under its centroids, segment by segment, in about
/// [`DEFAULT_BUDGET`] bytes of records ([`install_ivf_retrain_within`]).
///
/// # Errors
///
/// As [`install_ivf_retrain_within`]'s.
pub fn install_ivf_retrain(
    dir: &Path,
    files: &RetrainFiles<'_>,
    published_manifest_sha256: Option<&str>,
    cancel: &CancellationToken,
) -> Result<RetrainReport, SemanticSearchError> {
    install_ivf_retrain_within(
        dir,
        files,
        published_manifest_sha256,
        DEFAULT_BUDGET,
        cancel,
    )
}

/// [`install_ivf_retrain`], each index relisted holding about `budget` bytes of records.
///
/// No segment is compacted and no record changes: each segment whose index is not on the
/// release's centroids gets a new index of its own slots
/// ([`write_relisted`](crate::semantic::ivf::merge::write_relisted)) and a runs table for
/// it. A full segment keeps its file, its new files staged beside it as `.next`; a vectorless
/// one, whose file names its index, is written again naming the new one, under the id that
/// gives it. Then the journal names the generation and the `.next` files, the generation is
/// committed, and the files are renamed into place: a crash before the flip leaves the old
/// generation and indexes, one after it is finished by the next recovery.
///
/// # Errors
///
/// [`ArtifactError::UnexpectedArtifactDigest`] for a manifest that is not the published one;
/// [`ArtifactError::MetadataUnusable`], [`ArtifactError::ManifestDisagreesWithPayload`] and
/// [`ArtifactError::PayloadChecksumFailed`] for a release that is not one this build reads
/// or files that are not the ones it names; [`ArtifactError::DeltaDoesNotApply`] for a set
/// it does not apply to — a segment it does not cover, without an index, or with one that
/// codes residuals or other SQ ranges; [`ArtifactError::InsufficientSpace`]; I/O errors.
/// Nothing is changed by any.
pub fn install_ivf_retrain_within(
    dir: &Path,
    files: &RetrainFiles<'_>,
    published_manifest_sha256: Option<&str>,
    budget: usize,
    cancel: &CancellationToken,
) -> Result<RetrainReport, SemanticSearchError> {
    let started = Instant::now();
    let retrain = Retrain::load(files, published_manifest_sha256, cancel)?;
    let _lock = SetLock::take(dir)?;
    recover(dir)?;
    let set = SegmentSet::open_unlocked(dir)?;
    let refuse = |reason: String| ArtifactError::DeltaDoesNotApply {
        field: "retrain.segments",
        reason,
    };
    let mut carried = carry_sources(set.segments(), false).map_err(refuse)?;
    let manifest = &retrain.manifest;
    if manifest.rotated != carried.rotation.is_some() {
        return Err(refuse(format!(
            "the release is {}rotated and the set's indexes are {}",
            if manifest.rotated { "" } else { "not " },
            if carried.rotation.is_some() {
                "rotated"
            } else {
                "not"
            }
        ))
        .into());
    }
    let id = manifest.retrain_id.clone();
    let segments_before = set.segments().len() as u32;
    let slots: u64 = set
        .segments()
        .iter()
        .map(|segment| u64::from(segment.slot_count()))
        .sum();
    let before = max_over_mean(&carried.layouts);
    let report = |already_applied: bool, generation: u64, after: f64| RetrainReport {
        retrain_id: id.clone(),
        already_applied,
        generation,
        segments_before,
        slots,
        max_over_mean_before: before,
        max_over_mean_after: after,
        elapsed_ms: started.elapsed().as_millis() as u64,
    };
    let Some(plan) = retrain.plan(&set, &carried.layouts).map_err(refuse)? else {
        log::info!("IVF retrain {id} is applied to {} already", dir.display());
        return Ok(report(true, set.info().generation, before));
    };
    // The rotation stays; its header names the centroids it goes with.
    if let Some(rotation) = carried.rotation.as_mut() {
        let crc = u64::from(crc32fast::hash(&retrain.centroids));
        rotation[16..24].copy_from_slice(&crc.to_le_bytes());
    }
    let moving = || {
        set.segments()
            .iter()
            .zip(&plan)
            .zip(&carried.layouts)
            .filter(|((_, lists), _)| !matches!(lists, SourceLists::Own))
    };
    let estimate: u64 = moving()
        .map(|((segment, _), layout)| {
            layout.file_len()
                + u64::from(segment.slot_count()) * 4
                + if segment.has_vectors() {
                    0
                } else {
                    segment.size()
                }
        })
        .sum();
    let needed = (estimate as f64 * 1.15) as u64 + (1 << 20);
    if let Some(available) = space::available(dir) {
        if available < needed {
            return Err(ArtifactError::InsufficientSpace { needed, available }.into());
        }
    }

    let staging = dir.join(STAGING_DIR);
    fs::create_dir_all(&staging).map_err(io_error(format!("creating {}", staging.display())))?;
    let number = next_generation(dir)?;
    let mut generation = NewGeneration::from_set(&set);
    let mut journal = vec![number.to_string()];
    let staged = (|| -> Result<(), SemanticSearchError> {
        for (at, ((segment, lists), layout)) in set
            .segments()
            .iter()
            .zip(&plan)
            .zip(&carried.layouts)
            .enumerate()
        {
            if matches!(lists, SourceLists::Own) {
                continue;
            }
            cancel.checkpoint()?;
            let list_of = |slot: u32, own: usize| retrain.list(lists, slot, own);
            let slots = segment.slot_count();
            if segment.has_vectors() {
                let (index_at, runs_at) = sidecar_paths(segment.path());
                let rotation_at = rotation_path(segment.path());
                let index = next_of(&index_at);
                write_relisted(layout, slots, &retrain.centroids, list_of, &index, budget)?;
                write_runs(&index, segment, &next_of(&runs_at))?;
                if let Some(rotation) = &carried.rotation {
                    files::write_atomically(&next_of(&rotation_at), rotation)
                        .map_err(io_error(format!("writing {}", rotation_at.display())))?;
                    journal.push(file_name(&rotation_at));
                }
                journal.push(file_name(&runs_at));
                journal.push(file_name(&index_at));
                continue;
            }
            // Vectorless: its file names its index, so it is written again naming the new one.
            let entry = &set.document().segments[at];
            let index = staging.join(format!("{}.ivf.faiss", entry.id));
            write_relisted(layout, slots, &retrain.centroids, list_of, &index, budget)?;
            let binding = {
                let relisted = IvfLayout::open(&index)?;
                IvfBinding {
                    source_segment_id: [0; 16],
                    index_len: relisted.file_len(),
                    index_sha256: sha256_file(&index, cancel)?,
                    index_fingerprint: relisted.fingerprint(),
                    nlist: relisted.nlist() as u32,
                    rotation_crc32: carried.rotation.as_deref().map_or(0, crc32fast::hash),
                    flags: if carried.rotation.is_some() {
                        BINDING_ROTATED
                    } else {
                        0
                    },
                }
            };
            let partial = staging.join("rebound.oxv.partial");
            let written = rebind_vectorless(segment, binding, &partial)
                .map_err(io_error(format!("writing {}", partial.display())))?;
            let new_id = hex(&written.segment_id);
            let sha256 = hex(&written.sha256);
            let placed = files::place_segment(dir, &new_id, &partial, &sha256, cancel, |held| {
                VectorStoreError::Corrupted {
                    reason: format!(
                        "segment {new_id} is served with SHA-256 {held}, and a retrain wrote \
                         other bytes under its name"
                    ),
                }
                .into()
            })?;
            if placed == files::Placed::Kept {
                retry::remove_file(&partial)
                    .map_err(io_error(format!("removing {}", partial.display())))?;
            }
            let target = Segment::open(&dir.join(files::segment_file(&new_id)))?;
            let (index_at, runs_at) = sidecar_paths(target.path());
            if let Some(rotation) = &carried.rotation {
                let path = rotation_path(target.path());
                files::write_atomically(&path, rotation)
                    .map_err(io_error(format!("writing {}", path.display())))?;
            }
            write_runs(&index, &target, &runs_at)?;
            files::rename_into_place(&index, &index_at)
                .map_err(io_error(format!("placing {}", index_at.display())))?;
            let origin = match lists {
                SourceLists::Origin { origin, .. } => origin.renamed(written.segment_id),
                _ => Origin::from_slots(
                    written.segment_id,
                    vec![(segment.segment_id(), slots)],
                    (0..slots).map(|slot| (0, slot)),
                ),
            };
            let path = origin_path(target.path());
            files::write_atomically(&path, &origin.to_bytes())
                .map_err(io_error(format!("writing {}", path.display())))?;
            generation.entries[at] = SetSegment {
                id: new_id.clone(),
                file: files::segment_file(&new_id),
                sha256,
                size: written.size,
                package_digest: None,
                ..entry.clone()
            };
        }
        Ok(())
    })();
    if let Err(error) = staged {
        let segments = dir.join(SEGMENTS_DIR);
        for name in &journal[1..] {
            let _ = fs::remove_file(next_of(&segments.join(name)));
        }
        let _ = retry::remove_dir_all(&staging);
        return Err(error);
    }
    reached(Step::Staged)?;

    let journal = journal.join("\n") + "\n";
    files::write_atomically(&journal_path(dir), journal.as_bytes())
        .map_err(io_error(format!("writing {}", journal_path(dir).display())))?;
    reached(Step::IvfMarked)?;
    let base = set.pointer().clone();
    // Nothing stays mapped while files are renamed over.
    drop(carried);
    drop(set);
    let committed = generation.commit(dir, Some(&base))?;
    match settle(dir, &journal) {
        Ok(()) => {
            reached(Step::RetrainPlaced)?;
            let path = journal_path(dir);
            retry::remove_file(&path).map_err(io_error(format!("removing {}", path.display())))?;
            files::sync_set_dir(dir).map_err(io_error(format!("flushing {}", dir.display())))?;
        }
        Err(reason) => log::warn!(
            "IVF retrain {id} of {}: its indexes are placed at the next open ({reason})",
            dir.display()
        ),
    }
    let _ = retry::remove_dir_all(&staging);
    let layouts = committed
        .segments
        .iter()
        .map(|entry| IvfLayout::open(&sidecar_paths(&dir.join(&entry.file)).0))
        .collect::<Result<Vec<_>, _>>()?;
    let after = max_over_mean(&layouts);
    log::info!(
        "Installed IVF retrain {id} into {}: lists max/mean {before:.2} -> {after:.2}",
        dir.display()
    );
    Ok(report(false, committed.generation, after))
}

/// The runs table of `segment` against the index at `index`, verified, written to `runs`,
/// flushed and read back: its header opened, its CRC checked by reading, nothing mapped.
fn write_runs(index: &Path, segment: &Segment, runs: &Path) -> Result<(), SemanticSearchError> {
    let layout = IvfLayout::open(index)?;
    let table = build_runs(&layout, segment)?;
    table.verify(&layout, segment)?;
    table.write(runs)?;
    drop(table);
    // Windows flushes a file only through a handle that may write it.
    fs::OpenOptions::new()
        .write(true)
        .open(runs)
        .and_then(|file| files::sync_file(&file, runs))
        .map_err(io_error(format!("flushing {}", runs.display())))?;
    Runs::open(runs, &layout, segment)?;
    Runs::check_written(runs)?;
    Ok(())
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string()
}

/// A retrain's journal: the generation it publishes, then the files it renames into place
/// beside the segments it keeps, each from `<name>.next` in `segments/`.
const JOURNAL: &str = "retrain.pending";

pub(super) fn journal_path(dir: &Path) -> PathBuf {
    dir.join(JOURNAL)
}

/// Rename a journal's files into place once its generation is `CURRENT`'s, or a later one's;
/// remove them before that.
fn settle(dir: &Path, journal: &str) -> Result<(), String> {
    let mut lines = journal.lines();
    let generation: u64 = lines
        .next()
        .and_then(|line| line.parse().ok())
        .ok_or_else(|| "it names no generation".to_string())?;
    let forward = read_pointer(dir, CURRENT)
        .ok()
        .flatten()
        .is_some_and(|pointer| pointer.generation >= generation);
    let segments = dir.join(SEGMENTS_DIR);
    // Only names of files beside the segments.
    let plain = |name: &&str| !name.is_empty() && !name.contains(['/', '\\']) && *name != "..";
    for name in lines.filter(plain) {
        let to = segments.join(name);
        let from = next_of(&to);
        if !from.exists() {
            continue;
        }
        let done = if forward {
            files::rename_into_place(&from, &to)
        } else {
            retry::remove_file(&from)
        };
        done.map_err(|error| format!("{}: {error}", from.display()))?;
    }
    files::sync_set_dir(&segments).map_err(|error| format!("{}: {error}", segments.display()))
}

/// Settle the journal of a retrain a crash cut off ([`settle`]), and remove it. Best effort:
/// one that cannot be settled now is left to the next recovery.
pub(super) fn finish_journal(dir: &Path) {
    let path = journal_path(dir);
    let Ok(journal) = fs::read_to_string(&path) else {
        return;
    };
    let settled = settle(dir, &journal).and_then(|()| {
        retry::remove_file(&path)
            .and_then(|()| files::sync_set_dir(dir))
            .map_err(|error| format!("{}: {error}", path.display()))
    });
    if let Err(reason) = settled {
        log::warn!(
            "A retrain of {} stays unfinished for now: {reason}",
            dir.display()
        );
    }
}

/// The largest list over the mean, of the lists summed over `layouts`.
pub(super) fn max_over_mean<'a>(layouts: impl IntoIterator<Item = &'a IvfLayout>) -> f64 {
    let mut sizes: Vec<u64> = Vec::new();
    for layout in layouts {
        sizes.resize(sizes.len().max(layout.nlist()), 0);
        for (list, size) in sizes.iter_mut().enumerate().take(layout.nlist()) {
            *size += layout.list_len(list) as u64;
        }
    }
    let total: u64 = sizes.iter().sum();
    match (sizes.iter().max(), total) {
        (Some(&max), total) if total > 0 => max as f64 * sizes.len() as f64 / total as f64,
        _ => 0.0,
    }
}

/// A server's retrain release, made in tests from FAISS builds on new centroids.
#[cfg(all(test, feature = "faiss-ivf"))]
pub(crate) mod testing {
    use super::*;
    use crate::semantic::ivf::faiss::write_test_index_on;
    use std::path::PathBuf;

    pub(crate) struct TestRelease {
        pub manifest_json: String,
        pub centroids: PathBuf,
        pub assignment: PathBuf,
        /// What the server keeps: no vectors, the new centroids, the old ranges.
        pub quantizer: PathBuf,
    }

    impl TestRelease {
        pub fn files(&self) -> RetrainFiles<'_> {
            RetrainFiles {
                manifest_json: &self.manifest_json,
                centroids: &self.centroids,
                assignment: &self.assignment,
            }
        }
    }

    /// The index FAISS builds of `vectors` on `quantizer` — the server's build — at `out`.
    pub(crate) fn server_build(quantizer: &Path, vectors: &[f32], out: &Path) -> IvfLayout {
        write_test_index_on(out, quantizer, vectors);
        IvfLayout::open(out).unwrap()
    }

    /// Each slot's list in `layout`.
    pub(crate) fn lists_of(layout: &IvfLayout) -> Vec<u16> {
        let mut lists = vec![u16::MAX; layout.ntotal() as usize];
        for list in 0..layout.nlist() {
            for id in layout.ids(list).iter() {
                lists[id as usize] = list as u16;
            }
        }
        assert!(lists.iter().all(|&list| list != u16::MAX));
        lists
    }

    /// The release of new `centroids` for indexes like `like`, each of `segments` — as the
    /// generation names it, with its vectors — assigned as a server build lists it.
    pub(crate) fn release(
        work: &Path,
        like: &Path,
        centroids: &[u8],
        segments: &[(RetrainSegment, Vec<f32>)],
        identity_digest: &str,
    ) -> TestRelease {
        std::fs::create_dir_all(work).unwrap();
        let layout = IvfLayout::open(like).unwrap();
        let quantizer = work.join("quantizer.ivf.faiss");
        let mut empty = layout.head_bytes(0).unwrap();
        empty[layout.centroids_range()].copy_from_slice(centroids);
        empty.extend_from_slice(b"ilar");
        empty.extend_from_slice(&(layout.nlist() as u64).to_le_bytes());
        empty.extend_from_slice(&(layout.code_size() as u64).to_le_bytes());
        empty.extend_from_slice(b"full");
        empty.extend_from_slice(&(layout.nlist() as u64).to_le_bytes());
        empty.resize(empty.len() + 8 * layout.nlist(), 0);
        std::fs::write(&quantizer, empty).unwrap();
        let mut assignment = Vec::new();
        for (index, (_, vectors)) in segments.iter().enumerate() {
            let built = server_build(
                &quantizer,
                vectors,
                &work.join(format!("server-{index}.ivf.faiss")),
            );
            assignment.extend(lists_of(&built).iter().flat_map(|list| list.to_le_bytes()));
        }
        let (centroids_path, assignment_path) = (work.join("c.f32"), work.join("a.u16"));
        std::fs::write(&centroids_path, centroids).unwrap();
        std::fs::write(&assignment_path, &assignment).unwrap();
        let file = |name: &str, bytes: &[u8]| RetrainFile {
            file: name.to_string(),
            sha256: sha256_hex(bytes),
            size: bytes.len() as u64,
        };
        let manifest = RetrainManifest {
            format: RETRAIN_FORMAT.to_string(),
            format_version: RETRAIN_FORMAT_VERSION,
            retrain_id: "0123456789abcdef0123456789abcdef".to_string(),
            identity_digest: identity_digest.to_string(),
            library_version: 2,
            d: layout.dim(),
            nlist: layout.nlist(),
            codes: "sq8".to_string(),
            by_residual: false,
            rotated: like.with_extension("rot").exists(),
            sq_sha256: sha256_hex(&layout.sq_bytes()),
            centroids: file("c.f32", centroids),
            assignment: file("a.u16", &assignment),
            segments: segments.iter().map(|(entry, _)| entry.clone()).collect(),
        };
        TestRelease {
            manifest_json: serde_json::to_string_pretty(&manifest).unwrap(),
            centroids: centroids_path,
            assignment: assignment_path,
            quantizer,
        }
    }
}
