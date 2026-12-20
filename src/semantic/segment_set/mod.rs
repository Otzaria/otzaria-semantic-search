//! A vector set on a device: segments, generations, and the one file that says which
//! generation is live.
//!
//! A set is a base segment — or one compacted on the device — and the deltas applied on top
//! of it, oldest first. What the deltas change is not written into the segments, which never
//! change: each **generation** has its own derived files, a `.del` bitmap per segment (the
//! slots a later delta tombstoned or shipped again) and a `.links` table per delta (the older
//! slot each of its foreign records resolves to). `CURRENT` names the live generation and
//! `PREVIOUS` the one before it; an install or a compaction writes a new generation beside
//! the old ones — numbered past every one on disk, so it never lands on one — and flips
//! `CURRENT` in one rename, so a crash at any point leaves one or the other
//! (`docs/ARTIFACT_CONTRACT.md` has the crash matrix).
//!
//! | operation | what it needs | what it changes |
//! |---|---|---|
//! | [`SegmentSet::open`] | the directory | nothing, unless it can clean up after a crash |
//! | [`install_package`] | a segment and its release manifest | a new generation |
//! | [`install_package_with_ivf`] | the same, and the IVF files the manifest names | a new generation, the index beside its segment |
//! | [`compact()`] | the set, optionally the live index's keys | a new generation of one segment |
//! | [`install_ivf_retrain`] | a server's retrain release for the set's indexes | a compaction, its codes moved to the release's lists |
//! | [`retire_previous`] | the directory | drops `PREVIOUS`, and its garbage with it |
//! | [`info()`] | the directory | nothing |
//! | [`scrub`] | the directory | marks a damaged segment |
//!
//! None of them loads a model: an install checks the identity a release declares against
//! the one an installation declares, and the vectors' bytes against their checksums.
//!
//! **Garbage** — generations neither pointer names, and segments only they used — is
//! removed after every flip and at every open that can take the lock. A file that cannot be
//! removed — mapped by a reader on a filesystem without POSIX delete (FAT/exFAT) — stays until
//! a later open or install finds it free; nothing depends on it being gone.
//!
//! `PREVIOUS` keeps the generation before the live one, and every segment only it uses, as a
//! fallback until the next flip — after a base, a whole second set. A host that has opened
//! `CURRENT`'s generation without falling back may give it up with [`retire_previous`].

mod compact;
mod files;
mod install;
#[cfg(all(test, feature = "faiss-ivf"))]
mod ivf_tests;
mod origin;
mod retrain;
mod retry;
mod sidecar;
mod space;
#[cfg(test)]
mod tests;
#[cfg(all(test, feature = "faiss-ivf"))]
mod vectorless_tests;

pub use compact::{compact, CompactionPolicy, CompactionReport};
pub use install::{
    install_package, install_package_with_ivf, ApplyReport, InstallExpectation, InstallSource,
    IvfFiles, ReleaseFile, ReleaseIvf, ReleaseManifest, ReleaseSegment,
};
pub use retrain::{
    install_ivf_retrain, install_ivf_retrain_within, RetrainFile, RetrainFiles, RetrainManifest,
    RetrainReport, RetrainSegment, RETRAIN_FORMAT, RETRAIN_FORMAT_VERSION,
};
pub use sidecar::{install_ivf, IvfInstallReport, IvfSource};

use crate::cancellation::CancellationToken;
use crate::distribution::package::PackageKind;
use crate::errors::{ArtifactError, SemanticSearchError, VectorStoreError};
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::kernel::PreparedQuery;
use crate::semantic::oxv::reader::Segment;
use crate::semantic::oxv::scan;
use crate::semantic::oxv::scan::{
    DuplicateSlots, Link, ReverseLink, ScanPenalties, ScanRequest, ScanSegment, ScanSet,
};
use crate::semantic::resolve::{SelectedSlot, SlotRef, VectorHit};
use crate::semantic::versioning::{
    hex, IdentityField, IdentityMismatch, IndexVersion, VectorProvenance,
};
use files::{
    corrupted, decode_links, generation_dir, io_error, read_generation, read_pointer, Deleted,
    Pointer, SetDocument, SetLock, CURRENT, INCOMING_DIR, PREVIOUS, SEGMENTS_DIR, STAGING_DIR,
};
/// For tests elsewhere in the crate that play the application beside a reader.
#[cfg(test)]
pub(crate) use files::{SetLock as TestSetLock, STAGING_DIR as TEST_STAGING_DIR};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// The backend id a vector set declares in its store identity.
pub const STORE_BACKEND_ID: &str = "otzaria-oxv";

/// Where a caller leaves a downloaded segment for [`install_package`] to take: inside the
/// set's directory, so taking it is a rename, and outside anything recovery cleans up.
pub fn incoming_dir(dir: &Path) -> PathBuf {
    dir.join(INCOMING_DIR)
}

/// What a set is: its generation, identity and segments, and how much of it is dead.
#[derive(Debug, Clone, PartialEq)]
pub struct SetInfo {
    pub generation: u64,
    pub identity: IndexVersion,
    pub identity_digest: String,
    /// The codec epoch every segment shares.
    pub codec_params_sha256: String,
    /// The library version the newest segment brings the set to.
    pub library_version: u32,
    pub library_release_tag: String,
    pub segments: Vec<SegmentInfo>,
    pub slots_live: u64,
    pub slots_dead: u64,
    /// The segments' sizes, which is what the set occupies beyond a few small files.
    pub bytes_on_disk: u64,
    /// Whether [`CompactionPolicy::default`] would compact it now.
    pub needs_compaction: bool,
    /// `CURRENT`'s generation could not be opened, and this is `PREVIOUS`'s.
    pub recovered_from_previous: bool,
}

/// One segment of a set.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentInfo {
    /// The segment id, as 32 hex digits.
    pub id: String,
    pub kind: PackageKind,
    pub from_library_version: u32,
    pub to_library_version: u32,
    pub slots: u64,
    pub slots_dead: u64,
    pub foreign_unresolved: u64,
    pub size: u64,
    pub sha256: String,
    pub provenance: VectorProvenance,
}

/// What a scrub read, and what it found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrubReport {
    pub generation: u64,
    pub segments: u32,
    pub bytes_checked: u64,
    pub elapsed_ms: u64,
    /// The set changed while the scrub read it: a block failed in bytes that an install has
    /// since replaced. Nothing was condemned, and what the set holds now was not checked —
    /// scrub again. The scrub stops where it found it.
    pub superseded: bool,
}

/// One record of a book and the live slot that holds its key's vector: see
/// [`SegmentSet::book_slots`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredSlot {
    pub slot: SlotRef,
    /// The line's ordinal in the book when the vectors were built, as
    /// [`RecordRef::hint`](crate::semantic::resolve::RecordRef::hint).
    pub hint: u32,
    /// The record's role: the window of its line,
    /// [`ALIAS_WINDOW`](crate::semantic::oxv::occurrence::ALIAS_WINDOW) for a short line that
    /// shares a neighbour's vector.
    pub window: u8,
    /// The first-window key of the record's line, when the producer recorded it.
    pub anchor: Option<crate::semantic::chunk_key::ChunkKey>,
}

/// One generation of a set, open for scans: its segments mapped, their derived files in
/// memory.
pub struct SegmentSet {
    dir: PathBuf,
    /// The pointer it was opened through — `CURRENT`'s, or `PREVIOUS`'s on a fallback.
    pointer: Pointer,
    document: SetDocument,
    segments: Vec<Segment>,
    deleted: Vec<Deleted>,
    links: Vec<Vec<Link>>,
    reverse: Vec<ReverseLink>,
    duplicate_slots: DuplicateSlots,
    info: SetInfo,
    /// Each segment's IVF index, when one sits beside it and opens; always, for a vectorless
    /// segment.
    #[cfg(feature = "faiss-ivf")]
    ivf: Vec<Option<crate::semantic::ivf::SegmentIvf>>,
    /// Off, every segment with vectors of its own is scanned: what a comparison with the
    /// exact scan needs. A vectorless segment is searched through its index regardless.
    #[cfg(feature = "faiss-ivf")]
    use_ivf: bool,
    /// On, the IVF only picks candidates, and the scan's scorer scores them.
    #[cfg(feature = "faiss-ivf")]
    ivf_rerank: bool,
    /// Off, a filtered search scans the filter's slots of every segment that holds its
    /// vectors instead of probing the index.
    #[cfg(feature = "faiss-ivf")]
    ivf_for_filters: bool,
}

impl std::fmt::Debug for SegmentSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SegmentSet")
            .field("dir", &self.dir)
            .field("generation", &self.document.generation)
            .field("segments", &self.segments.len())
            .finish_non_exhaustive()
    }
}

impl SegmentSet {
    /// Open the live generation of the set at `dir`: `CURRENT`'s, or `PREVIOUS`'s when
    /// `CURRENT`'s does not open — which [`SetInfo::recovered_from_previous`] then says.
    ///
    /// Recovery runs first when nothing else holds the set's lock: what a crashed install
    /// left in `staging/` is removed, and so is garbage. A lock that cannot be taken — a
    /// read-only directory, say — or a recovery that fails is logged, and the open goes on.
    /// Opening reads every small section of every segment and every derived file, and checks
    /// each segment against the generation that names it; the vectors are mapped, not read.
    ///
    /// # Errors
    ///
    /// [`ArtifactError::MetadataUnusable`] when no set is installed;
    /// [`ArtifactError::IdentityMismatch`] naming `store.backend_id` for a directory that
    /// holds a v1 artifact; [`VectorStoreError::Corrupted`] when neither generation opens.
    pub fn open(dir: &Path) -> Result<Self, SemanticSearchError> {
        // An open reads nothing recovery removes, and needs no lock to read.
        match SetLock::try_take(dir) {
            Ok(Some(_lock)) => {
                if let Err(error) = recover(dir) {
                    log::warn!(
                        "Recovery of {} failed, and the set opens without it: {error}",
                        dir.display()
                    );
                }
            }
            Ok(None) => {}
            Err(error) => log::warn!(
                "The lock of {} cannot be taken, and the set opens without recovery: {error}",
                dir.display()
            ),
        }
        Self::open_unlocked(dir)
    }

    /// The live generation of the set at `dir`, opened as [`Self::open`] opens it, but
    /// without taking the set's lock and without recovery or garbage collection: for a
    /// reader beside a session that already opened the set, which must never make an
    /// install or a compaction wait, nor clean up on the thread that reads.
    ///
    /// The reader's contract:
    /// - It reads `CURRENT` — or `PREVIOUS`, when `CURRENT`'s generation does not open — as
    ///   one consistent snapshot: a pointer is flipped by an atomic rename, so it names a
    ///   whole generation, never part of one.
    /// - It never writes, recovers or collects anything: not `staging/`, not a half-written
    ///   pointer, not garbage, and not the lock file.
    /// - A generation an install's garbage collection removes while it is being opened —
    ///   which takes two flips during one open, or one when a base of another model replaces
    ///   the generation `CURRENT` named — fails the open, and the caller may simply open again.
    /// - A segment already mapped stays readable after it is unlinked, so a set opened this
    ///   way keeps answering from its generation whatever is collected after.
    ///
    /// # Errors
    ///
    /// As [`Self::open`]'s.
    pub fn open_without_recovery(dir: &Path) -> Result<Self, SemanticSearchError> {
        Self::open_unlocked(dir)
    }

    /// [`Self::open`] without recovery, for a caller already holding the lock.
    pub(crate) fn open_unlocked(dir: &Path) -> Result<Self, SemanticSearchError> {
        let current = read_pointer(dir, CURRENT);
        let previous = read_pointer(dir, PREVIOUS);
        if matches!((&current, &previous), (Ok(None), Ok(None))) {
            refuse_a_v1_artifact(dir)?;
            return Err(nothing_installed(dir));
        }
        let first = match &current {
            Ok(Some(pointer)) => match Self::open_generation(dir, pointer) {
                Ok(set) => return Ok(set),
                Err(error) => error,
            },
            Ok(None) => corrupted(format!(
                "{}: there is a PREVIOUS and no CURRENT",
                dir.display()
            ))
            .into(),
            Err(reason) => corrupted(format!("{}: {reason}", dir.display())).into(),
        };
        let current_pointer = match &current {
            Ok(Some(pointer)) => Some(pointer),
            _ => None,
        };
        match &previous {
            Ok(Some(pointer)) if current_pointer != Some(pointer) => {
                match Self::open_generation(dir, pointer) {
                    Ok(mut set) => {
                        log::warn!(
                            "The vector set at {} fell back to generation {}: CURRENT does \
                             not open ({first})",
                            dir.display(),
                            pointer.generation
                        );
                        set.info.recovered_from_previous = true;
                        Ok(set)
                    }
                    // CURRENT's failure is the one to report: it is the generation that
                    // should have opened.
                    Err(_) => Err(first),
                }
            }
            _ => Err(first),
        }
    }

    fn open_generation(dir: &Path, pointer: &Pointer) -> Result<Self, SemanticSearchError> {
        let document = read_generation(dir, pointer)
            .map_err(|reason| corrupted(format!("{}: {reason}", dir.display())))?;
        let generation = dir.join(generation_dir(pointer.generation));
        let mut segments = Vec::with_capacity(document.segments.len());
        let mut deleted = Vec::with_capacity(document.segments.len());
        let mut links = Vec::with_capacity(document.segments.len());
        if let Some(reason) = condemnation(dir, &document) {
            return Err(corrupted(reason).into());
        }
        for entry in &document.segments {
            let segment = Segment::open(&dir.join(&entry.file))?;
            check_segment(&document, entry, &segment)?;
            let del_path = generation.join(&entry.del.file);
            let bytes = fs::read(&del_path)
                .map_err(|error| corrupted(format!("{}: {error}", del_path.display())))?;
            deleted.push(
                Deleted::decode(&bytes, &entry.del, entry.slots)
                    .map_err(|reason| corrupted(format!("{}: {reason}", del_path.display())))?,
            );
            links.push(match &entry.links {
                Some(file) => {
                    let path = generation.join(&file.file);
                    let bytes = fs::read(&path)
                        .map_err(|error| corrupted(format!("{}: {error}", path.display())))?;
                    decode_links(&bytes, file, u64::from(segment.foreign_count()))
                        .map_err(|reason| corrupted(format!("{}: {reason}", path.display())))?
                }
                None => Vec::new(),
            });
            segments.push(segment);
        }
        let count = segments.len();
        let mut reverse = Vec::new();
        for (from, links) in links.iter().enumerate() {
            for (foreign, link) in links.iter().enumerate() {
                if let Some((seg, slot)) = link.target() {
                    if seg as usize >= from || slot >= segments[seg as usize].slot_count() {
                        return Err(corrupted(format!(
                            "{}: a link of segment {from} points to segment {seg} slot {slot}",
                            dir.display()
                        ))
                        .into());
                    }
                    reverse.push(ReverseLink {
                        target_seg: seg,
                        target_slot: slot,
                        from_seg: from as u16,
                        foreign: foreign as u32,
                    });
                }
            }
        }
        debug_assert_eq!(count, deleted.len());
        reverse.sort_unstable();
        let dead: Vec<u64> = deleted.iter().map(Deleted::count).collect();
        let unresolved: Vec<u64> = links
            .iter()
            .map(|links| links.iter().filter(|link| link.target().is_none()).count() as u64)
            .collect();
        let info = info_of(&document, &dead, &unresolved, false);
        // A damaged or foreign index costs speed, never results: its segment is scanned. A
        // vectorless segment cannot be: without its index the generation does not open.
        #[cfg(feature = "faiss-ivf")]
        let ivf = segments
            .iter()
            .map(
                |segment| match crate::semantic::ivf::SegmentIvf::open_beside(segment) {
                    Ok(Some(ivf)) => Ok(Some(ivf)),
                    Ok(None) if !segment.has_vectors() => {
                        Err(no_index(segment, "none sits beside it".to_string()))
                    }
                    Err(error) if !segment.has_vectors() => {
                        Err(no_index(segment, error.to_string()))
                    }
                    Ok(None) => Ok(None),
                    Err(error) => {
                        log::warn!("{}: IVF index not used: {error}", segment.path().display());
                        Ok(None)
                    }
                },
            )
            .collect::<Result<_, SemanticSearchError>>()?;
        #[cfg(not(feature = "faiss-ivf"))]
        if let Some(segment) = segments.iter().find(|segment| !segment.has_vectors()) {
            return Err(no_index(
                segment,
                "this build searches no IVF index (feature faiss-ivf)".to_string(),
            ));
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            pointer: pointer.clone(),
            document,
            segments,
            deleted,
            links,
            reverse,
            duplicate_slots: DuplicateSlots::default(),
            info,
            #[cfg(feature = "faiss-ivf")]
            ivf,
            #[cfg(feature = "faiss-ivf")]
            use_ivf: true,
            #[cfg(feature = "faiss-ivf")]
            ivf_rerank: false,
            #[cfg(feature = "faiss-ivf")]
            ivf_for_filters: true,
        })
    }

    /// Scan every live vector of the set: the best `request.top_k` for `query`, a unit
    /// vector of the set's width.
    pub fn scan(
        &self,
        query: &[f32],
        request: &ScanRequest<'_>,
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, VectorStoreError> {
        self.scan_with(query, request, &[], cancel)
    }

    /// [`Self::scan`], and the vectors of `also` besides: each that is live in this
    /// generation ([`Self::is_live`]) and holds its key, scored against `query` as the scan
    /// scores. Of those whose key the scan did not return, the best `request.top_k` are
    /// merged into its hits in the scan's order — score, then key, then slot — with their
    /// records ordered as the scan orders a hit's under `request.books`. None of the scan's
    /// hits gives way to them, so the result holds up to twice `request.top_k` hits. A slot
    /// that is not live, or holds another key, is passed over; with `also` empty, this is
    /// [`Self::scan`] exactly.
    ///
    /// What lets a host weigh, under a filter, the vectors of texts that moved into an
    /// admitted book since the set was built — whose records name only the books they were
    /// in, so the filtered scan never reaches them — at their own scores, without widening
    /// the scan by the books that hold them. See
    /// [`CandidateResolver::unreached`](crate::semantic::resolve::CandidateResolver::unreached).
    pub fn scan_with(
        &self,
        query: &[f32],
        request: &ScanRequest<'_>,
        also: &[SlotRef],
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, VectorStoreError> {
        self.scan_with_penalties(
            query,
            request,
            also,
            ScanPenalties {
                window: request.window_penalty,
                alias: request.window_penalty,
            },
            cancel,
        )
    }

    /// [`Self::scan_with`] with an independent alias penalty used during top-k selection.
    pub(crate) fn scan_with_penalties(
        &self,
        query: &[f32],
        request: &ScanRequest<'_>,
        also: &[SlotRef],
        penalties: ScanPenalties,
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, VectorStoreError> {
        let prepared = PreparedQuery::new(query, self.codec())?;
        let views = self.scan_views();
        let set = ScanSet {
            segments: &views,
            reverse_links: &self.reverse,
        };
        #[cfg(feature = "faiss-ivf")]
        if let Some(ivfs) = self.ivf_views(request.books.is_some()) {
            return scan::scan_ivf(
                &set,
                &ivfs,
                query,
                &prepared,
                request,
                also,
                penalties,
                cancel,
                self.ivf_rerank,
            );
        }
        scan::scan_with_penalties(&set, &prepared, request, also, penalties, cancel)
    }

    /// Whether searches go through the segments' IVF indexes where they have one. On by
    /// default; off, every search is the exact scan.
    #[cfg(feature = "faiss-ivf")]
    pub fn set_use_ivf(&mut self, on: bool) {
        self.use_ivf = on;
    }

    /// Whether a segment that holds its vectors, searched through its IVF index, has every
    /// slot scored from them as the exact scan scores it — the candidates the IVF returns,
    /// the slots a filter gathers or a host names, `decode_slot` — so the IVF only decides
    /// which slots are weighed. Off by default: every slot of an indexed segment then
    /// carries the index's 8-bit score, as a vectorless segment's always does — except a
    /// segment whose index holds coarser codes (SQ4, PQ), which only pick candidates and is
    /// always scored from its vectors.
    #[cfg(feature = "faiss-ivf")]
    pub fn set_ivf_rerank(&mut self, on: bool) {
        self.ivf_rerank = on;
    }

    /// Whether a search filtered to some books goes through the IVF indexes of segments
    /// that hold their vectors. On by default; off, those segments scan exactly the
    /// filter's slots — contiguous runs of their VECTORS — and only vectorless segments
    /// are probed. A segment whose index holds coarser codes than SQ8 is scanned so under a
    /// filter regardless: its codes cannot score the filter's slots.
    #[cfg(feature = "faiss-ivf")]
    pub fn set_ivf_for_filters(&mut self, on: bool) {
        self.ivf_for_filters = on;
    }

    /// How many segments have an IVF index open.
    #[cfg(feature = "faiss-ivf")]
    pub fn ivf_segments(&self) -> usize {
        self.ivf.iter().filter(|ivf| ivf.is_some()).count()
    }

    /// Segment `seg`'s index, when searches go through it: always for a vectorless
    /// segment, and for one with its own vectors while IVF searches are on and its codec's
    /// ranks compare with the index's cosines — under a filter, only while filters go
    /// through indexes and its codes score slots alone. How the slots it reaches are then
    /// scored is [`scan::ranks_through_index`]'s to decide.
    #[cfg(feature = "faiss-ivf")]
    fn ivf_in_use(&self, seg: usize, filtered: bool) -> Option<&crate::semantic::ivf::SegmentIvf> {
        let segment = &self.segments[seg];
        self.ivf[seg].as_ref().filter(|ivf| {
            !segment.has_vectors()
                || (self.use_ivf
                    && (!filtered || (self.ivf_for_filters && ivf.vectors().kind().scores_alone()))
                    && segment.codec().ranks_are_cosines())
        })
    }

    #[cfg(feature = "faiss-ivf")]
    fn ivf_views(&self, filtered: bool) -> Option<Vec<Option<&crate::semantic::ivf::SegmentIvf>>> {
        let views: Vec<_> = (0..self.segments.len())
            .map(|seg| self.ivf_in_use(seg, filtered))
            .collect();
        views.iter().any(Option::is_some).then_some(views)
    }

    /// What scores each segment's single slots in place of its VECTORS: its index, where
    /// searches go through it.
    fn slot_indexes(&self, filtered: bool) -> Vec<Option<&crate::semantic::ivf::IvfVectors>> {
        #[cfg(feature = "faiss-ivf")]
        {
            (0..self.segments.len())
                .map(|seg| self.ivf_in_use(seg, filtered).map(|ivf| ivf.vectors()))
                .collect()
        }
        #[cfg(not(feature = "faiss-ivf"))]
        {
            let _ = filtered;
            vec![None; self.segments.len()]
        }
    }

    pub(crate) fn scan_selected(
        &self,
        query: &[f32],
        request: &ScanRequest<'_>,
        selected: &[SelectedSlot],
        penalties: ScanPenalties,
        cancel: &CancellationToken,
    ) -> Result<Vec<VectorHit>, VectorStoreError> {
        let prepared = PreparedQuery::new(query, self.codec())?;
        let views = self.scan_views();
        let set = ScanSet {
            segments: &views,
            reverse_links: &self.reverse,
        };
        let indexes = self.slot_indexes(request.books.is_some());
        scan::scan_selected(
            &set,
            &indexes,
            query,
            &prepared,
            request,
            selected,
            penalties,
            cancel,
            self.ivf_rerank(),
        )
    }

    /// The same ordered hits as [`Self::scan`] for each query. Scanning the vectors
    /// together can save memory traffic when searching several windows of a long passage.
    /// Large batches are split to bound working memory.
    pub fn scan_many(
        &self,
        queries: &[&[f32]],
        request: &ScanRequest<'_>,
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<VectorHit>>, VectorStoreError> {
        self.scan_many_with_penalties(
            queries,
            request,
            ScanPenalties {
                window: request.window_penalty,
                alias: request.window_penalty,
            },
            cancel,
        )
    }

    /// [`Self::scan_many`] with an independent alias penalty used during top-k selection.
    pub(crate) fn scan_many_with_penalties(
        &self,
        queries: &[&[f32]],
        request: &ScanRequest<'_>,
        penalties: ScanPenalties,
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<VectorHit>>, VectorStoreError> {
        #[cfg(feature = "faiss-ivf")]
        if self.ivf_views(request.books.is_some()).is_some() {
            return queries
                .iter()
                .map(|query| self.scan_with_penalties(query, request, &[], penalties, cancel))
                .collect();
        }
        let prepared = scan::prepare_queries(queries, self.codec(), cancel)?;
        let views = self.scan_views();
        let set = ScanSet {
            segments: &views,
            reverse_links: &self.reverse,
        };
        scan::scan_many(&set, &prepared, request, penalties, cancel)
    }

    /// The set's segments as the scan sees them.
    fn scan_views(&self) -> Vec<ScanSegment<'_>> {
        self.segments
            .iter()
            .zip(&self.deleted)
            .zip(&self.links)
            .map(|((segment, deleted), links)| ScanSegment {
                segment,
                deleted: &deleted.words,
                links,
            })
            .collect()
    }

    /// The newest entry for a book is authoritative, including an unknown hash.
    pub fn book_source_hash(&self, name: &str) -> Option<u64> {
        self.segments
            .iter()
            .rev()
            .find(|segment| {
                segment
                    .books()
                    .binary_search_by(|book| book.name.as_ref().cmp(name))
                    .is_ok()
            })
            .and_then(|segment| segment.book_source_hash(name))
    }

    /// Effective complete occurrences in a book, without the search result count cap.
    /// Newest per-key snapshots replace every older location, including removed ones.
    pub fn book_occurrences(
        &self,
        name: &str,
        out: &mut Vec<(
            crate::semantic::chunk_key::ChunkKey,
            crate::semantic::resolve::RecordRef,
        )>,
    ) {
        use crate::semantic::resolve::RecordRef;
        use std::collections::HashMap;
        out.clear();
        let mut records = HashMap::new();
        for (seg, segment) in self.segments.iter().enumerate() {
            let Ok(index) = segment
                .books()
                .binary_search_by(|book| book.name.as_ref().cmp(name))
            else {
                continue;
            };
            let book = &segment.books()[index];
            let mut fresh = HashMap::new();
            let mut add = |key, hint, window| {
                let record = fresh.entry(key).or_insert(RecordRef {
                    book: book.name.clone(),
                    hint,
                    window,
                    anchor: None,
                });
                if hint < record.hint {
                    record.hint = hint;
                    record.window = window;
                }
            };
            for slot in book.slots.clone() {
                if self.is_live(seg as u16, slot) {
                    add(
                        segment.key(slot),
                        segment.hint(slot),
                        segment.slot_window(slot),
                    );
                }
            }
            for extra in book.extras.clone() {
                let (slot, hint) = segment.extra(extra);
                if self.is_live(seg as u16, slot) {
                    add(segment.key(slot), hint, segment.slot_window(slot));
                }
            }
            for foreign in book.foreign.clone() {
                let (key, _, hint) = segment.foreign_record(foreign);
                if let Some((target_seg, target_slot)) = self.links[seg]
                    .get(foreign as usize)
                    .and_then(|link| link.target())
                {
                    if self.is_live(target_seg, target_slot) {
                        add(
                            key,
                            hint,
                            self.segments[target_seg as usize].slot_window(target_slot),
                        );
                    }
                }
            }
            records.extend(fresh);
        }
        for (key, legacy) in records {
            let mut found = false;
            for segment in self.segments.iter().rev() {
                if let Some(snapshot) = segment.key_occurrences(key) {
                    out.extend(
                        snapshot
                            .filter(|record| {
                                segment.books()[record.book as usize].name.as_ref() == name
                            })
                            .map(|record| {
                                (
                                    key,
                                    RecordRef {
                                        book: segment.books()[record.book as usize].name.clone(),
                                        hint: record.hint,
                                        window: record.window,
                                        anchor: Some(record.anchor),
                                    },
                                )
                            }),
                    );
                    found = true;
                    break;
                }
            }
            if !found {
                out.push((key, legacy));
            }
        }
        out.sort_unstable_by(|(ka, a), (kb, b)| {
            a.hint
                .cmp(&b.hint)
                .then(ka.cmp(kb))
                .then(a.window.cmp(&b.window))
                .then(a.anchor.cmp(&b.anchor))
        });
        out.dedup();
    }

    /// Every record of book `name` in this generation, as [`Self::book_occurrences`] lists
    /// them, each with the live slot that holds its key's vector: what a host reads to know
    /// a book's vectors without scanning for them. In the order of `book_occurrences` —
    /// hint, then key, window and anchor.
    ///
    /// A key's slot is the one this book's own entries reach in some segment: a primary
    /// slot, an extra record's slot, or the target of a foreign record's link. A record
    /// whose key none of them reaches live — which a sound generation does not hold — is
    /// left out.
    pub fn book_slots(&self, name: &str) -> Vec<StoredSlot> {
        use crate::semantic::chunk_key::ChunkKey;
        use std::collections::HashMap;
        let mut located: HashMap<ChunkKey, SlotRef> = HashMap::new();
        for (seg, segment) in self.segments.iter().enumerate() {
            let seg = seg as u16;
            let Ok(index) = segment
                .books()
                .binary_search_by(|book| book.name.as_ref().cmp(name))
            else {
                continue;
            };
            let book = &segment.books()[index];
            let mut locate = |key, seg, slot| {
                if self.is_live(seg, slot) {
                    located.insert(key, SlotRef { seg, slot, key });
                }
            };
            for slot in book.slots.clone() {
                locate(segment.key(slot), seg, slot);
            }
            for extra in book.extras.clone() {
                let (slot, _) = segment.extra(extra);
                locate(segment.key(slot), seg, slot);
            }
            for foreign in book.foreign.clone() {
                let (key, _, _) = segment.foreign_record(foreign);
                if let Some((target_seg, target_slot)) = self.links[seg as usize]
                    .get(foreign as usize)
                    .and_then(|link| link.target())
                {
                    locate(key, target_seg, target_slot);
                }
            }
        }
        let mut records = Vec::new();
        self.book_occurrences(name, &mut records);
        records
            .into_iter()
            .filter_map(|(key, record)| {
                located.get(&key).map(|slot| StoredSlot {
                    slot: *slot,
                    hint: record.hint,
                    window: record.window,
                    anchor: record.anchor,
                })
            })
            .collect()
    }

    /// The vector `slot` holds, as its segment's codec decodes it ([`Codec::decode`]) — or,
    /// for a segment searched through its IVF index, as the index decodes its 8-bit code —
    /// into `out`, which must be the set's width; `false`, leaving `out` as it was, for a
    /// slot that is not live in this generation or holds another key, or whose code its
    /// index does not hold where its runs table says.
    ///
    /// The reconstruction the scan scores, not a renormalized vector: its dot product with a
    /// unit query is the score a scan gives the slot before any penalty, to within the
    /// rounding the scan applies to the query.
    pub fn decode_slot(&self, slot: &SlotRef, out: &mut [f32]) -> bool {
        if !self.is_live(slot.seg, slot.slot) {
            return false;
        }
        let segment = &self.segments[slot.seg as usize];
        if !segment.key(slot.slot).same_text(slot.key) {
            return false;
        }
        if let Some(index) = self.slot_indexes(false)[slot.seg as usize]
            .filter(|index| scan::ranks_through_index(segment, index, self.ivf_rerank()))
        {
            return match index.decode(slot.slot, out) {
                Ok(()) => true,
                Err(error) => {
                    log::error!("{error}");
                    false
                }
            };
        }
        segment.codec().decode(
            segment.vector(slot.slot),
            segment.vector_scale(slot.slot),
            out,
        );
        true
    }

    /// The score each of `slots` has for each of `queries`, as a full scan gives it — the
    /// window and alias penalties under `window_penalty` included — in the order given:
    /// one row per query, one entry per slot. `None` for a slot that is not live in this
    /// generation or holds another key. A slot named twice scores the same both times; of
    /// two live slots that hold one key, only the one a scan would return scores.
    ///
    /// Scores the requested vectors and any live copies of their keys. The first call
    /// with a live requested slot indexes duplicate keys for this open generation.
    pub fn score_slots_many(
        &self,
        queries: &[&[f32]],
        slots: &[SlotRef],
        window_penalty: f32,
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<Option<f32>>>, VectorStoreError> {
        let views = self.scan_views();
        let set = ScanSet {
            segments: &views,
            reverse_links: &self.reverse,
        };
        scan::score_slots_many(
            &set,
            &self.slot_indexes(false),
            self.codec(),
            &self.duplicate_slots,
            queries,
            slots,
            window_penalty,
            cancel,
            self.ivf_rerank(),
        )
    }

    /// Score the given physical slots against each query, in the supplied order, without
    /// occurrence penalties. Deleted slots, stale keys and positions outside the set yield
    /// `None`. Every live copy scores independently. Work is limited to the supplied slots.
    pub fn score_selected_slots_many(
        &self,
        queries: &[&[f32]],
        slots: &[SlotRef],
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<Option<f32>>>, VectorStoreError> {
        let views = self.scan_views();
        let set = ScanSet {
            segments: &views,
            reverse_links: &self.reverse,
        };
        scan::score_selected_slots_many(
            &set,
            &self.slot_indexes(false),
            self.codec(),
            queries,
            slots,
            cancel,
            self.ivf_rerank(),
        )
    }

    /// Whether a full indexed segment's slots are scored from its own vectors.
    fn ivf_rerank(&self) -> bool {
        #[cfg(feature = "faiss-ivf")]
        {
            self.ivf_rerank
        }
        #[cfg(not(feature = "faiss-ivf"))]
        {
            false
        }
    }

    pub fn info(&self) -> &SetInfo {
        &self.info
    }

    pub fn generation(&self) -> u64 {
        self.document.generation
    }

    pub(crate) fn opened_generation(&self) -> OpenedGeneration {
        OpenedGeneration(self.pointer.clone())
    }

    pub fn identity(&self) -> &IndexVersion {
        &self.document.identity
    }

    /// The codec every segment of the set shares.
    pub fn codec(&self) -> &Codec {
        self.segments[0].codec()
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn document(&self) -> &SetDocument {
        &self.document
    }

    /// The pointer that names this generation: what `PREVIOUS` takes when a generation is
    /// built on it.
    pub(crate) fn pointer(&self) -> &Pointer {
        &self.pointer
    }

    /// The generation's segments, oldest first: what a [`VectorHit`]'s and a [`SlotRef`]'s
    /// `seg` index. Read-only; which of their slots are live is [`Self::is_live`].
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Whether `slot` of segment `seg` is live in this generation: within the segment, and
    /// neither tombstoned nor shipped again by a later delta — a slot a scan may return.
    pub fn is_live(&self, seg: u16, slot: u32) -> bool {
        self.segments
            .get(seg as usize)
            .is_some_and(|segment| slot < segment.slot_count())
            && !self.deleted[seg as usize].is_set(slot)
    }

    pub(crate) fn deleted(&self) -> &[Deleted] {
        &self.deleted
    }

    pub(crate) fn links(&self) -> &[Vec<Link>] {
        &self.links
    }
}

/// A vectorless segment whose index cannot be used, and `why`.
fn no_index(segment: &Segment, why: String) -> SemanticSearchError {
    VectorStoreError::OpenFailed {
        reason: format!(
            "segment {} keeps its vectors in its IVF index, and it cannot be searched: {why}",
            segment.path().display()
        ),
    }
    .into()
}

fn nothing_installed(dir: &Path) -> SemanticSearchError {
    ArtifactError::MetadataUnusable {
        path: dir.join(CURRENT).display().to_string(),
        reason: "no vector set is installed here".to_string(),
    }
    .into()
}

/// Why a scrub's verdict condemns `document`, if one does: a verdict on any of its segments.
/// `open` and `info` both ask, before reading a segment, so they refuse — and fall back —
/// alike.
fn condemnation(dir: &Path, document: &SetDocument) -> Option<String> {
    document.segments.iter().find_map(|entry| {
        files::verdict_against(dir, &entry.id, &entry.sha256).map(|verdict| {
            format!(
                "segment {} does not hold the bytes this generation names, as a scrub or an \
                 install found ({}); the set has to be installed again",
                entry.id, verdict.reason
            )
        })
    })
}

/// The segment is the one its generation names: id, identity, codec epoch, size, slots,
/// kind and versions.
fn check_segment(
    document: &SetDocument,
    entry: &files::SetSegment,
    segment: &Segment,
) -> Result<(), SemanticSearchError> {
    let disagree = |what: &str| {
        Err(corrupted(format!(
            "segment {} is not the one its set names: its {what} differs",
            entry.id
        ))
        .into())
    };
    if hex(&segment.segment_id()) != entry.id {
        return disagree("id");
    }
    if hex(&segment.identity_digest()) != document.identity_digest {
        return disagree("identity digest");
    }
    if hex(&segment.codec_params_sha256()) != document.codec_params_sha256 {
        return disagree("codec epoch");
    }
    if segment.format_version() != document.identity.store.store_format_version {
        return disagree("segment format");
    }
    if segment.size() != entry.size {
        return disagree("size");
    }
    if u64::from(segment.slot_count()) != entry.slots {
        return disagree("slot count");
    }
    if segment.kind() != entry.kind
        || segment.from_library_version() != entry.from
        || segment.to_library_version() != entry.to
    {
        return disagree("kind or library versions");
    }
    Ok(())
}

fn info_of(
    document: &SetDocument,
    dead: &[u64],
    unresolved: &[u64],
    recovered_from_previous: bool,
) -> SetInfo {
    let segments: Vec<SegmentInfo> = document
        .segments
        .iter()
        .zip(dead.iter().zip(unresolved))
        .map(|(entry, (dead, unresolved))| SegmentInfo {
            id: entry.id.clone(),
            kind: entry.kind,
            from_library_version: entry.from,
            to_library_version: entry.to,
            slots: entry.slots,
            slots_dead: *dead,
            foreign_unresolved: *unresolved,
            size: entry.size,
            sha256: entry.sha256.clone(),
            provenance: entry.provenance.clone(),
        })
        .collect();
    let slots: u64 = segments.iter().map(|segment| segment.slots).sum();
    let dead: u64 = segments.iter().map(|segment| segment.slots_dead).sum();
    let mut info = SetInfo {
        generation: document.generation,
        identity: document.identity.clone(),
        identity_digest: document.identity_digest.clone(),
        codec_params_sha256: document.codec_params_sha256.clone(),
        library_version: document.library_version,
        library_release_tag: document.library_release_tag.clone(),
        bytes_on_disk: segments.iter().map(|segment| segment.size).sum(),
        segments,
        slots_live: slots.saturating_sub(dead),
        slots_dead: dead,
        needs_compaction: false,
        recovered_from_previous,
    };
    info.needs_compaction = CompactionPolicy::default().wants(&info).is_some();
    info
}

/// What is installed at `dir`, without opening a segment: `None` when nothing is.
///
/// Reads the pointers and the generation they name, and the derived files' counts as the
/// generation declares them; nothing is cleaned up, and nothing is mapped. A generation a
/// scrub's verdict condemns is passed over for `PREVIOUS`'s, as [`SegmentSet::open`] passes
/// it over.
pub fn info(dir: &Path) -> Result<Option<SetInfo>, SemanticSearchError> {
    let current = read_pointer(dir, CURRENT);
    let previous = read_pointer(dir, PREVIOUS);
    if matches!((&current, &previous), (Ok(None), Ok(None))) {
        refuse_a_v1_artifact(dir)?;
        return Ok(None);
    }
    let declared = |document: &SetDocument, recovered| {
        let dead: Vec<u64> = document
            .segments
            .iter()
            .map(|entry| entry.del.count)
            .collect();
        let unresolved: Vec<u64> = document
            .segments
            .iter()
            .map(|entry| entry.links.as_ref().map_or(0, |links| links.count))
            .collect();
        info_of(document, &dead, &unresolved, recovered)
    };
    let usable = |pointer: &Result<Option<Pointer>, String>| -> Result<SetDocument, String> {
        let pointer = match pointer {
            Ok(Some(pointer)) => pointer,
            Ok(None) => return Err("there is none".to_string()),
            Err(reason) => return Err(reason.clone()),
        };
        let document = read_generation(dir, pointer)?;
        match condemnation(dir, &document) {
            Some(reason) => Err(reason),
            None => Ok(document),
        }
    };
    let first = match usable(&current) {
        Ok(document) => return Ok(Some(declared(&document, false))),
        Err(reason) => reason,
    };
    if let Ok(document) = usable(&previous) {
        return Ok(Some(declared(&document, true)));
    }
    Err(corrupted(format!(
        "{}: neither CURRENT nor PREVIOUS names a generation that can be read: {first}",
        dir.display()
    ))
    .into())
}

/// Read every block of every segment of the live generation and check its CRC, and every
/// occurrence row, then the whole runs table of every index that opens beside a segment —
/// the checks opening leaves out, run on demand. A segment that fails is condemned by a verdict
/// (`segments/<id>.corrupt`) naming the SHA-256 of the bytes that failed, so every later open
/// and [`info()`] pass its generation over rather than serve it, until an install writes or
/// verifies the segment again; and the scrub returns [`VectorStoreError::Corrupted`].
///
/// A runs table that fails ([`IvfVectors::verify`](crate::semantic::ivf::IvfVectors::verify))
/// is set aside as `segments/<id>.ivf.runs.corrupt`, under the set's lock, and the scrub
/// returns [`VectorStoreError::Corrupted`]: the index no longer opens, so the segment is
/// scanned, or — a vectorless segment, which has nothing else — its generation does not open
/// and the set falls back to `PREVIOUS`, until [`install_ivf`] builds the table again. With
/// the lock held elsewhere the table stays where it is, and the error says so.
///
/// When the bytes that failed are no longer the file's — an install replaced it while the
/// scrub read it — nothing is condemned or set aside, and the scrub returns a report marked
/// [`ScrubReport::superseded`]: scrub again to check what the set holds now.
pub fn scrub(dir: &Path, cancel: &CancellationToken) -> Result<ScrubReport, SemanticSearchError> {
    let started = std::time::Instant::now();
    let set = SegmentSet::open(dir)?;
    let mut bytes = 0u64;
    let (generation, segments) = (set.generation(), set.segments.len() as u32);
    let report = |bytes, superseded| ScrubReport {
        generation,
        segments,
        bytes_checked: bytes,
        elapsed_ms: started.elapsed().as_millis() as u64,
        superseded,
    };
    for (segment, entry) in set.segments.iter().zip(&set.document.segments) {
        if let Err(error) = segment.verify_blocks(cancel, |block| bytes += block) {
            if let VectorStoreError::Corrupted { reason } = &error {
                files::damage_found();
                // The bytes that failed are the ones mapped, whatever the path holds now. A
                // cancel before they are named records nothing.
                let failed = files::sha256_cancellable(segment.file_bytes(), cancel)?;
                if !files::condemn(dir, &entry.id, &failed, reason, cancel)? {
                    log::warn!(
                        "Scrub of {}: {reason} — in bytes segment {} no longer holds, so \
                         nothing is condemned",
                        dir.display(),
                        entry.id
                    );
                    return Ok(report(bytes, true));
                }
                log::error!("Scrub of {}: {reason}", dir.display());
            }
            return Err(error.into());
        }
    }
    let mut damaged = None;
    for (segment, entry) in set.segments.iter().zip(&set.document.segments) {
        cancel.checkpoint()?;
        // An index that does not open is not used already, or its generation did not open.
        let Ok(Some(index)) = crate::semantic::ivf::IvfVectors::open_beside(segment) else {
            continue;
        };
        match index.verify(segment) {
            Ok(()) => bytes += index.runs().file_len(),
            Err(VectorStoreError::Corrupted { reason }) => {
                damaged = Some((entry.id.clone(), segment.path().to_path_buf(), reason));
                break;
            }
            Err(error) => return Err(error.into()),
        }
    }
    let Some((id, segment_path, reason)) = damaged else {
        return Ok(report(bytes, false));
    };
    files::damage_found();
    drop(set);
    if set_runs_aside(dir, &segment_path, &reason)? {
        log::error!("Scrub of {}: {reason}", dir.display());
        return Err(corrupted(reason).into());
    }
    log::warn!(
        "Scrub of {}: {reason} — in a runs table segment {id} no longer has, so nothing is set \
         aside",
        dir.display()
    );
    Ok(report(bytes, true))
}

/// Set the damaged runs table beside `segment` aside, as `<id>.ivf.runs.corrupt`, so its
/// index no longer opens: whether it was there to set aside. Under the set's lock, the table
/// is opened and verified again first — one an install replaced since passes, stays, and is
/// `false`. A lock held elsewhere refuses.
fn set_runs_aside(dir: &Path, segment: &Path, reason: &str) -> Result<bool, SemanticSearchError> {
    let Some(_lock) = SetLock::try_take(dir)? else {
        return Err(corrupted(format!(
            "{reason}; the set is locked, so the table is still in use: scrub again"
        ))
        .into());
    };
    let reopened = Segment::open(segment)?;
    let still_damaged = match crate::semantic::ivf::IvfVectors::open_beside(&reopened) {
        Ok(Some(index)) => index.verify(&reopened).is_err(),
        Ok(None) => return Ok(false),
        Err(_) => true,
    };
    if !still_damaged {
        return Ok(false);
    }
    let runs = crate::semantic::ivf::sidecar_paths(segment).1;
    let aside = segment.with_extension("ivf.runs.corrupt");
    files::rename_into_place(&runs, &aside)
        .map_err(io_error(format!("setting {} aside", runs.display())))?;
    Ok(true)
}

/// What [`retire_previous`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetireReport {
    /// The generation `CURRENT` names.
    pub generation: u64,
    /// Whether `PREVIOUS` was removed. `false` when there was none: nothing changed.
    pub retired: bool,
    /// The generation `PREVIOUS` named; `None` when there was none, or it did not read.
    pub retired_generation: Option<u64>,
    /// What the collection after it removed from the set's segments and generations. A file
    /// left for later — mapped by a reader on FAT/exFAT — is not counted.
    pub bytes_freed: u64,
}

/// Give up the fallback: remove `PREVIOUS` once the generation `CURRENT` names opens, and
/// collect what only it kept — after a base, the whole set before it.
///
/// For a host that has opened the set without falling back
/// ([`SetInfo::recovered_from_previous`] `false`). Under the set's lock: `CURRENT`'s
/// generation is opened without falling back and all its block checksums are verified before
/// removing `PREVIOUS`. On Unix, the removal is flushed; then garbage is collected. A crash at any point
/// leaves `CURRENT` as it was, so the set opens: before the removal is durable `PREVIOUS`
/// may still be there, and after it whatever was not yet collected goes at the next open or
/// flip. `PREVIOUS` that does not read is no fallback and is removed alike. Without
/// `PREVIOUS` nothing is written or collected.
///
/// A reader that opened `PREVIOUS`'s generation keeps answering from what it mapped, as
/// after any flip; one opening without recovery while it goes fails, and opens again.
///
/// # Errors
///
/// The lock held by an install, a compaction or another retirement:
/// [`ArtifactError::Io`] of kind [`std::io::ErrorKind::WouldBlock`], and nothing is read.
/// [`ArtifactError::MetadataUnusable`] when no set is installed, and
/// [`ArtifactError::IdentityMismatch`] for a v1 artifact, as [`SegmentSet::open`].
/// `CURRENT`'s generation not opening — the set serves `PREVIOUS`, its only fallback —
/// refuses with the reason, [`VectorStoreError::Corrupted`] as a rule, and changes nothing.
/// [`ArtifactError::Io`] when `PREVIOUS` cannot be removed, or its removal flushed; nothing
/// is collected then, and `CURRENT` is as it was.
pub fn retire_previous(dir: &Path) -> Result<RetireReport, SemanticSearchError> {
    retire_previous_impl(dir, None, &CancellationToken::default())
}

/// Identifies an opened generation even when an installation reuses generation numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenedGeneration(Pointer);

/// Retire the fallback only if `CURRENT` still names the generation opened by the caller.
/// A different generation or a cancelled verification leaves `PREVIOUS` intact.
pub fn retire_previous_for_open_generation(
    dir: &Path,
    opened_generation: &OpenedGeneration,
    cancel: &CancellationToken,
) -> Result<RetireReport, SemanticSearchError> {
    retire_previous_impl(dir, Some(opened_generation), cancel)
}

fn retire_previous_impl(
    dir: &Path,
    opened_generation: Option<&OpenedGeneration>,
    cancel: &CancellationToken,
) -> Result<RetireReport, SemanticSearchError> {
    cancel.checkpoint()?;
    if !dir.is_dir() {
        // The lock would create the directory.
        return Err(nothing_installed(dir));
    }
    let _lock = SetLock::take(dir)?;
    let current = read_pointer(dir, CURRENT);
    let previous = read_pointer(dir, PREVIOUS);
    let current = match (current, &previous) {
        (Ok(Some(pointer)), _) => pointer,
        (Ok(None), Ok(None)) => {
            refuse_a_v1_artifact(dir)?;
            return Err(nothing_installed(dir));
        }
        (Ok(None), _) => {
            return Err(corrupted(format!(
                "{}: there is a PREVIOUS and no CURRENT, which is kept as the fallback",
                dir.display()
            ))
            .into())
        }
        (Err(reason), _) => return Err(corrupted(format!("{}: {reason}", dir.display())).into()),
    };
    let report = |retired, retired_generation, bytes_freed| RetireReport {
        generation: current.generation,
        retired,
        retired_generation,
        bytes_freed,
    };
    if opened_generation.is_some_and(|opened| opened.0 != current || matches!(&previous, Ok(None)))
    {
        return Ok(report(false, None, 0));
    }
    let live = SegmentSet::open_generation(dir, &current)?;
    let retired_generation = match previous {
        Ok(None) => return Ok(report(false, None, 0)),
        Ok(pointer) => pointer.map(|pointer| pointer.generation),
        Err(_) => None,
    };
    for segment in live.segments() {
        segment.verify_blocks(cancel, |_| {})?;
    }
    drop(live);
    cancel.checkpoint()?;
    files::remove_previous(dir).map_err(io_error(format!(
        "removing {}",
        dir.join(PREVIOUS).display()
    )))?;
    install::reached(install::Step::PreviousRetired)?;
    let freed = collect_garbage_with_sizes(dir, garbage_bytes);
    log::info!(
        "Retired the previous generation of {} ({retired_generation:?}): {freed} byte(s) freed",
        dir.display()
    );
    Ok(report(true, retired_generation, freed))
}

/// Only collection candidates are measured; live files need no metadata lookup.
fn garbage_bytes(path: &Path) -> u64 {
    let Ok(metadata) = fs::metadata(path) else {
        return 0;
    };
    if metadata.is_file() {
        return metadata.len();
    }
    fs::read_dir(path)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| entry.metadata().ok())
        .filter(|metadata| metadata.is_file())
        .map(|metadata| metadata.len())
        .sum()
}

/// A directory holding a v1 artifact is a store this build does not read, and says so by
/// the identity field that names the store.
fn refuse_a_v1_artifact(dir: &Path) -> Result<(), ArtifactError> {
    let manifest = dir.join(crate::distribution::package::MANIFEST_FILENAME);
    let Ok(bytes) = fs::read(&manifest) else {
        return Ok(());
    };
    let backend = serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|value| {
            value["identity"]["store"]["backend_id"]
                .as_str()
                .map(str::to_string)
        })
        .unwrap_or_else(|| "unknown".to_string());
    Err(ArtifactError::IdentityMismatch {
        mismatches: vec![IdentityMismatch {
            field: IdentityField::StoreBackendId,
            artifact: backend,
            expected: STORE_BACKEND_ID.to_string(),
        }],
    })
}

#[cfg(test)]
thread_local! {
    /// Fail the next recovery on this thread, as a file held past every retry would.
    pub(crate) static RECOVERY_FAILS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Clean up after a crash: `staging/`, half-written pointers, and garbage. Called with the
/// lock held.
pub(crate) fn recover(dir: &Path) -> Result<(), ArtifactError> {
    #[cfg(test)]
    if RECOVERY_FAILS.with(|fails| fails.replace(false)) {
        return Err(ArtifactError::Io {
            context: format!("recovering {} (injected)", dir.display()),
            source: std::io::Error::other("injected recovery failure"),
        });
    }
    let staging = dir.join(STAGING_DIR);
    if staging.exists() {
        retry::remove_dir_all(&staging)
            .map_err(io_error(format!("removing {}", staging.display())))?;
    }
    // Pointers are written under the lock only, so a temporary file of one is a crash's or a
    // failed flip's.
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if [CURRENT, PREVIOUS]
            .into_iter()
            .any(|pointer| files::is_temporary_of(&name, pointer))
        {
            let path = entry.path();
            retry::remove_file(&path).map_err(io_error(format!("removing {}", path.display())))?;
        }
    }
    retrain::finish_journal(dir);
    compact::finish_placements(dir);
    collect_garbage(dir);
    Ok(())
}

/// Remove files neither readable pointer keeps; unreadable pointers stop collection.
/// Best effort: files held by readers remain for a later collection.
pub(crate) fn collect_garbage(dir: &Path) {
    collect_garbage_with_sizes(dir, |_| 0);
}

fn collect_garbage_with_sizes(dir: &Path, bytes: impl Fn(&Path) -> u64) -> u64 {
    let pointers = [read_pointer(dir, CURRENT), read_pointer(dir, PREVIOUS)];
    if matches!(pointers, [Ok(None), Ok(Some(_))]) {
        return 0;
    }
    let mut live_generations = BTreeSet::new();
    let mut live_segments = BTreeSet::new();
    for pointer in pointers {
        match pointer {
            Ok(Some(pointer)) => match read_generation(dir, &pointer) {
                Ok(document) => {
                    live_generations.insert(generation_dir(pointer.generation));
                    live_segments.extend(document.segments.iter().map(|entry| entry.id.clone()));
                }
                // A generation that does not read names nothing that can be kept or
                // removed with certainty.
                Err(_) => return 0,
            },
            Ok(None) => {}
            Err(_) => return 0,
        }
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut freed = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with("gen-") && !live_generations.contains(&name) {
            let path = entry.path();
            let before = bytes(&path);
            match fs::remove_dir_all(&path) {
                Ok(()) => freed += before,
                Err(error) => {
                    freed += before.saturating_sub(bytes(&path));
                    log::debug!("Garbage {} stays for now: {error}", path.display());
                }
            }
        }
    }
    let Ok(entries) = fs::read_dir(dir.join(SEGMENTS_DIR)) else {
        return freed;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let id = name.split('.').next().unwrap_or_default();
        if !live_segments.contains(id) {
            let path = entry.path();
            let size = bytes(&path);
            match fs::remove_file(&path) {
                Ok(()) => freed += size,
                Err(error) => log::debug!("Garbage {} stays for now: {error}", path.display()),
            }
        }
    }
    freed
}
