//! Installing a server's retrain release: new coarse centroids for a set's non-residual
//! IVF indexes, and the list of every slot of the segments the server published.
//!
//! A non-residual code is of its vector alone, so moving it to another list changes
//! nothing but which searches read it; the release ships no codes. A device moves its
//! codes by compacting the set, its indexes carried over into the lists the release
//! names, under its centroids ([`write_relisted`](crate::semantic::ivf::merge::write_relisted)):
//! a new segment and index, published as a new generation in one flip, so a crash at any
//! step leaves the live generation serving. The result is byte for byte the index a server
//! build on those centroids would hold.
//!
//! Each segment's slots find their lists by the segment itself, when the release published
//! it (its id, SHA-256, size and slots as the generation names them); by its `.origin`,
//! for a segment an earlier compaction made of published ones; or by its own lists, for an
//! index already on the release's centroids (a delta built after the retrain). A release
//! that covers a segment none of these ways, an index that codes residuals or other SQ
//! ranges, or files that are not the ones its manifest names, is refused before anything
//! is written. See `docs/ARTIFACT_CONTRACT.md` §3.9.

use super::compact::{compact_with, CompactionPolicy, Relist};
use super::files::{hash_file, sha256_hex};
use super::origin::{origin_path, Origin};
use super::SegmentSet;
use crate::cancellation::CancellationToken;
use crate::errors::{ArtifactError, SemanticSearchError};
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::resolve::LiveKeySource;
use crate::semantic::versioning::hex;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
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
/// lists the release names, under its centroids, by a compaction of the set
/// ([`compact`](super::compact())'s steps, its indexes carried over), published as a new
/// generation. `live`, as for a compaction, re-anchors records on the live index.
///
/// # Errors
///
/// [`ArtifactError::UnexpectedArtifactDigest`] for a manifest that is not the published one;
/// [`ArtifactError::MetadataUnusable`], [`ArtifactError::ManifestDisagreesWithPayload`] and
/// [`ArtifactError::PayloadChecksumFailed`] for a release that is not one this build reads
/// or files that are not the ones it names; [`ArtifactError::DeltaDoesNotApply`] for a set
/// it does not apply to — a segment it does not cover, without an index, or with one that
/// codes residuals or other SQ ranges; and those of a compaction. Nothing is changed by any.
pub fn install_ivf_retrain(
    dir: &Path,
    files: &RetrainFiles<'_>,
    published_manifest_sha256: Option<&str>,
    live: Option<&dyn LiveKeySource>,
    cancel: &CancellationToken,
) -> Result<RetrainReport, SemanticSearchError> {
    let started = Instant::now();
    let retrain = Retrain::load(files, published_manifest_sha256, cancel)?;
    let mut relist = Relist::new(&retrain);
    let policy = CompactionPolicy {
        force: true,
        ..CompactionPolicy::default()
    };
    let report = compact_with(dir, &policy, live, Some(&mut relist), cancel)?;
    let id = retrain.manifest.retrain_id.clone();
    let outcome = relist.outcome;
    log::info!(
        "Installed IVF retrain {id} into {}: {}, lists max/mean {:.2} -> {:.2}",
        dir.display(),
        if outcome.already_applied {
            "already applied"
        } else {
            "codes moved"
        },
        outcome.max_over_mean_before,
        outcome.max_over_mean_after
    );
    Ok(RetrainReport {
        retrain_id: id,
        already_applied: outcome.already_applied,
        generation: report.generation,
        segments_before: outcome.segments_before,
        slots: report.slots_after,
        max_over_mean_before: outcome.max_over_mean_before,
        max_over_mean_after: outcome.max_over_mean_after,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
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
    use crate::semantic::ivf::merge::write_relisted;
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
        write_relisted(
            &[&layout],
            &[layout.ntotal() as u32],
            &[],
            centroids,
            |_, _| Ok(0),
            &quantizer,
        )
        .unwrap();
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
