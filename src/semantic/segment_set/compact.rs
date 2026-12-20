//! Compaction: a set's segments merged into one, on the device, by file operations alone.
//!
//! Every delta adds about 6% to a set and leaves the vectors it superseded in place, so a
//! set grows; compaction writes the live part of it again as one segment and drops the
//! rest. Nothing is embedded: vectors are copied byte for byte, which is why every segment
//! of a set shares one codec epoch — and every block is verified before it is copied, since
//! the copy is checksummed afresh.
//!
//! Records are gathered book by book from the newest complete snapshot of each key;
//! distinct parent anchors within a book survive. On a live index of the same version,
//! the host can verify and refresh each occurrence, including inner windows. Legacy
//! sources expose only the anchor column and conservatively keep unverified windows.
//! Vectors remain deduplicated: the first appearance takes a slot, later books an extra.

use super::files::{self, io_error, Durable, SetLock, SetSegment, SEGMENTS_DIR, STAGING_DIR};
use super::install::{full_or_io, reached, NewGeneration, Step};
use super::origin::{origin_path, Origin};
use super::retrain::{max_over_mean, Retrain, SourceLists};
use super::{recover, retry, space, SegmentSet, SetInfo};
use crate::cancellation::CancellationToken;
use crate::distribution::package::PackageKind;
use crate::errors::{ArtifactError, SemanticSearchError, VectorStoreError};
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::oxv::occurrence::ALIAS_WINDOW;
use crate::semantic::oxv::reader::Segment;
use crate::semantic::oxv::writer::{SegmentBuilder, SegmentSpec};
use crate::semantic::resolve::LiveKeySource;
use crate::semantic::versioning::hex;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// When to compact, and how.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionPolicy {
    /// Compact once the deltas together are this fraction of the base or more.
    pub max_delta_ratio: f64,
    /// Compact once the set has more segments than this.
    pub max_segments: u32,
    /// Compact once this fraction of the slots is dead.
    pub max_dead_ratio: f64,
    /// Refuse to start without this many times the output's size free.
    pub min_free_space_factor: f64,
    /// Re-anchor every record on the live index, when it holds the set's library version.
    pub refresh_hints: bool,
    /// Compact whatever the thresholds say.
    pub force: bool,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self {
            max_delta_ratio: 0.20,
            max_segments: 4,
            max_dead_ratio: 0.05,
            min_free_space_factor: 1.15,
            refresh_hints: true,
            force: false,
        }
    }
}

impl CompactionPolicy {
    /// Why this policy would compact a set described by `info`, or `None`.
    pub fn wants(&self, info: &SetInfo) -> Option<String> {
        if self.force {
            return Some("forced".to_string());
        }
        if info.segments.len() > self.max_segments as usize {
            return Some(format!(
                "{} segments, more than {}",
                info.segments.len(),
                self.max_segments
            ));
        }
        let base = info.segments.first().map_or(0, |segment| segment.size);
        let deltas: u64 = info
            .segments
            .iter()
            .skip(1)
            .map(|segment| segment.size)
            .sum();
        if base > 0 && deltas as f64 > self.max_delta_ratio * base as f64 {
            return Some(format!(
                "the deltas hold {deltas} bytes, more than {} of the base's {base}",
                self.max_delta_ratio
            ));
        }
        let slots = info.slots_live + info.slots_dead;
        if slots > 0 && info.slots_dead as f64 > self.max_dead_ratio * slots as f64 {
            return Some(format!(
                "{} of {slots} slots are dead, more than {}",
                info.slots_dead, self.max_dead_ratio
            ));
        }
        None
    }
}

/// What a compaction did.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionReport {
    pub compacted: bool,
    /// Why it compacted, or why not.
    pub reason: String,
    /// The set's generation afterwards.
    pub generation: u64,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub slots_before: u64,
    pub slots_after: u64,
    /// Records dropped because their book no longer holds their key.
    pub records_pruned: u64,
    /// Records re-anchored on another live line.
    pub hints_refreshed: u64,
    pub elapsed_ms: u64,
}

/// The slot assigned to a live key, while slots are being assigned.
const UNASSIGNED: u32 = u32::MAX;

/// Merge the set at `dir` into one segment when `policy` asks for it.
///
/// `live`, when given and when it holds the set's library version, re-anchors the records
/// on the lines that hold their keys today. The set is locked throughout; the new
/// generation replaces the old in one flip, and the old segments go with the garbage.
///
/// Every block of every segment is read and checked against its CRC first: the bytes are
/// copied, and their CRCs computed again, so a damaged source would otherwise pass its
/// damage on where no scrub can find it. A source that fails is condemned, as
/// [`scrub`](super::scrub) condemns it, and the compaction returns
/// [`VectorStoreError::Corrupted`].
///
/// Cancellable at every block read, between books and at every 1 MiB written; a cancelled
/// or failed compaction leaves the set as it was and its partial output is removed.
pub fn compact(
    dir: &Path,
    policy: &CompactionPolicy,
    live: Option<&dyn LiveKeySource>,
    cancel: &CancellationToken,
) -> Result<CompactionReport, SemanticSearchError> {
    compact_with(dir, policy, live, None, cancel)
}

/// A retrain release a compaction moves the set's codes by, and what it found.
pub(super) struct Relist<'a> {
    pub retrain: &'a Retrain,
    pub outcome: RelistOutcome,
}

#[derive(Debug, Default)]
pub(super) struct RelistOutcome {
    pub already_applied: bool,
    pub segments_before: u32,
    pub max_over_mean_before: f64,
    pub max_over_mean_after: f64,
}

impl<'a> Relist<'a> {
    pub fn new(retrain: &'a Retrain) -> Self {
        Self {
            retrain,
            outcome: RelistOutcome::default(),
        }
    }
}

/// [`compact`], and — given `relist` — every index carried over into the lists a retrain
/// release names, under its centroids, or nothing done if every index is on them already.
pub(super) fn compact_with(
    dir: &Path,
    policy: &CompactionPolicy,
    live: Option<&dyn LiveKeySource>,
    mut relist: Option<&mut Relist<'_>>,
    cancel: &CancellationToken,
) -> Result<CompactionReport, SemanticSearchError> {
    let started = Instant::now();
    let _lock = SetLock::take(dir)?;
    recover(dir)?;
    // Held as an option so its mappings can go before a file they map is replaced.
    let mut open = Some(SegmentSet::open_unlocked(dir)?);
    let set = open.as_ref().expect("just opened");
    let info = set.info().clone();
    let slots_before = info.slots_live + info.slots_dead;
    let unchanged = |reason: &str| CompactionReport {
        compacted: false,
        reason: reason.to_string(),
        generation: info.generation,
        bytes_before: info.bytes_on_disk,
        bytes_after: info.bytes_on_disk,
        slots_before,
        slots_after: slots_before,
        records_pruned: 0,
        hints_refreshed: 0,
        elapsed_ms: started.elapsed().as_millis() as u64,
    };

    // A retrain: every segment's index, carried over whatever its centroids, and each
    // segment's way to its slots' new lists — or nothing to do.
    let relisted = match relist.as_deref_mut() {
        None => None,
        Some(job) => {
            let refuse = |reason: String| ArtifactError::DeltaDoesNotApply {
                field: "retrain.segments",
                reason,
            };
            let mut carried = carry_sources(set.segments(), false).map_err(refuse)?;
            let manifest = &job.retrain.manifest;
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
            job.outcome.segments_before = set.segments().len() as u32;
            job.outcome.max_over_mean_before = max_over_mean(&carried.layouts);
            match job.retrain.plan(set, &carried.layouts).map_err(refuse)? {
                None => {
                    job.outcome.already_applied = true;
                    job.outcome.max_over_mean_after = job.outcome.max_over_mean_before;
                    return Ok(unchanged(
                        "every index is on the retrain's centroids already",
                    ));
                }
                Some(plan) => {
                    // The rotation stays; its header names the centroids it goes with.
                    if let Some(rotation) = carried.rotation.as_mut() {
                        let crc = u64::from(crc32fast::hash(&job.retrain.centroids));
                        rotation[16..24].copy_from_slice(&crc.to_le_bytes());
                    }
                    Some((carried, plan))
                }
            }
        }
    };

    let Some(reason) = policy.wants(&info) else {
        return Ok(CompactionReport {
            compacted: false,
            reason: "no threshold of the policy is reached".to_string(),
            generation: info.generation,
            bytes_before: info.bytes_on_disk,
            bytes_after: info.bytes_on_disk,
            slots_before,
            slots_after: slots_before,
            records_pruned: 0,
            hints_refreshed: 0,
            elapsed_ms: started.elapsed().as_millis() as u64,
        });
    };

    // A set holding a vectorless segment compacts into a vectorless segment, its index
    // carried over: each slot's 8-bit code copied as it is. Where the sources' indexes are
    // not on one quantizer and rotation that cannot be done, and re-encoding those codes
    // into a full segment would be worse than either, as large as the full one, with no
    // index to search it by — so the compaction is refused.
    let vectorless = set.segments().iter().any(|segment| !segment.has_vectors());
    let (mut carried, lists) = match relisted {
        Some((carried, plan)) => (Some(carried), Some(plan)),
        None => (None, None),
    };
    if carried.is_none() {
        carried = match set.segments().iter().find(|segment| !segment.has_vectors()) {
            None => None,
            Some(vectorless) => Some(
                carry_sources(set.segments(), true)
                    .and_then(|carried| {
                        let kind = carried.layouts[0].kind();
                        if kind.scores_alone() {
                            Ok(carried)
                        } else {
                            Err(format!("{kind} codes cannot keep a segment's vectors"))
                        }
                    })
                    .map_err(|reason| VectorStoreError::CommitFailed {
                        reason: format!(
                        "{} cannot be compacted: segment {} keeps its vectors in its IVF index, \
                         and the indexes cannot be carried over to the compacted segment: \
                         {reason}",
                        dir.display(),
                        vectorless.path().display()
                    ),
                    })?,
            ),
        };
    }

    let codec = set.codec().clone();
    let width = codec.bytes_per_vector() as u64 + if codec.has_vector_scales() { 4 } else { 0 };
    let index_width = carried
        .as_ref()
        .map_or(0, |carried| carried.layouts[0].code_size() as u64 + 8);
    // A vectorless segment stores no vectors: its index holds them.
    let stored = if vectorless { 0 } else { width };
    let estimate = info.slots_live * (stored + index_width + 20) + (64 << 10);
    let needed = (estimate as f64 * policy.min_free_space_factor) as u64;
    if let Some(available) = space::available(dir) {
        if available < needed {
            return Err(ArtifactError::InsufficientSpace { needed, available }.into());
        }
    }

    // 0. Every block of every source. What is copied lands under CRCs computed afresh, so
    // damage copied from a block no scrub has read would be past every scrub after it; a
    // source that fails is condemned as a scrub condemns it, and nothing is written.
    for (segment, entry) in set.segments().iter().zip(&set.document().segments) {
        if let Err(error) = segment.verify_blocks(cancel, |_| {}) {
            if let VectorStoreError::Corrupted { reason } = &error {
                files::damage_found();
                let failed = files::sha256_cancellable(segment.file_bytes(), cancel)?;
                files::condemn(dir, &entry.id, &failed, reason, cancel)?;
                log::error!("Compaction of {}: {reason}", dir.display());
            }
            return Err(error.into());
        }
    }

    // 1. Every live slot, by key, the newest segment's copy first.
    let segments = set.segments();
    let deleted = set.deleted();
    let mut live_slots: Vec<(ChunkKey, u16, u32)> = Vec::with_capacity(info.slots_live as usize);
    for (seg, segment) in segments.iter().enumerate() {
        for (slot, key) in segment.keys().enumerate() {
            if !deleted[seg].is_set(slot as u32) {
                live_slots.push((key, seg as u16, slot as u32));
            }
        }
    }
    // Total: a key a segment holds live twice — the format allows it — keeps its first slot.
    live_slots.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
    live_slots.dedup_by(|later, earlier| later.0 == earlier.0);
    let mut new_slot = vec![UNASSIGNED; live_slots.len()];

    // 2. and 3. Records book by book, slots assigned as a build assigns them.
    let mut books: Vec<(&str, u16, usize)> = segments
        .iter()
        .enumerate()
        .flat_map(|(seg, segment)| {
            segment
                .books()
                .iter()
                .enumerate()
                .map(move |(index, book)| (&*book.name, seg as u16, index))
        })
        .collect();
    books.sort_unstable_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));

    let document = set.document();
    let refresh = policy.refresh_hints
        && live.is_some_and(|live| live.library_version() == document.library_version);
    let mut builder = SegmentBuilder::new(
        SegmentSpec {
            kind: PackageKind::Compacted,
            identity_digest: segments[0].identity_digest(),
            from_library_version: 0,
            to_library_version: document.library_version,
            library_release_tag: document.library_release_tag.clone(),
        },
        codec.clone(),
    );
    // The set's own key width: a compaction never changes what its keys are.
    builder
        .set_format_version(segments[0].format_version())
        .map_err(io_error("the segment format".to_string()))?;
    let mut order: Vec<(u16, u32)> = Vec::with_capacity(live_slots.len());
    let (mut pruned, mut refreshed) = (0u64, 0u64);
    let mut live_lines: Vec<(u32, u64)> = Vec::new();
    let mut start = 0;
    while start < books.len() {
        if cancel.is_cancelled() {
            return Err(SemanticSearchError::Cancelled);
        }
        let name = books[start].0;
        let end = start
            + books[start..]
                .iter()
                .take_while(|book| book.0 == name)
                .count();
        // Resolve effective snapshots before merging: a newer key's locations replace
        // all older ones, and distinct parents in the same book remain distinct.
        let mut records = Vec::new();
        set.book_occurrences(name, &mut records);
        start = end;
        if refresh {
            let source = live.expect("refresh implies a source");
            let mut resolved = Vec::new();
            live_lines.clear();
            let has_keys = source.book_keys(name, &mut live_lines)?;
            let mut by_key: HashMap<u64, Vec<u32>> = HashMap::new();
            if has_keys {
                for &(ordinal, value) in &live_lines {
                    if value != 0 {
                        by_key.entry(value).or_default().push(ordinal);
                    }
                }
            }
            for (key, mut record) in records {
                if let Some(verified) = source.resolve_record(key, &record, cancel)? {
                    if verified.is_empty() {
                        pruned += 1;
                    }
                    for mut fresh in verified {
                        // A legacy key may also occur in a book the live index cannot
                        // inspect. Keep the entire key legacy instead of publishing a
                        // partial snapshot that would hide those unknown occurrences.
                        if record.anchor.is_none() {
                            fresh.anchor = None;
                        }
                        if fresh.hint != record.hint {
                            refreshed += 1;
                        }
                        resolved.push((key, fresh));
                    }
                    continue;
                }
                // Legacy hosts only expose the parent's column. It can refresh a
                // recorded parent, but cannot prove an inner window was removed.
                let lookup = record.anchor.unwrap_or(key).column_value();
                match by_key.get(&lookup) {
                    Some(ordinals) => {
                        let closest = *ordinals
                            .iter()
                            .min_by_key(|ordinal| (ordinal.abs_diff(record.hint), **ordinal))
                            .expect("nonempty");
                        if closest != record.hint {
                            refreshed += 1;
                            record.hint = closest;
                        }
                        resolved.push((key, record));
                    }
                    None if has_keys && (record.window == 0 || record.window == ALIAS_WINDOW) => {
                        pruned += 1;
                    }
                    None => resolved.push((key, record)),
                }
            }
            records = resolved;
        }
        records.sort_unstable_by(|(ka, a), (kb, b)| {
            a.hint
                .cmp(&b.hint)
                .then(ka.cmp(kb))
                .then(a.window.cmp(&b.window))
                .then(a.anchor.cmp(&b.anchor))
        });
        records.dedup();
        let mut primary = Vec::new();
        let mut windows = Vec::new();
        let mut extras = Vec::new();
        let mut occurrences = Vec::new();
        let mut least = HashMap::<ChunkKey, u8>::new();
        // An alias still needs its backing vector when the neighbour's own occurrence
        // has gone stale. Keep a slot/extra for every surviving key; the complete
        // occurrence snapshot supplies its actual roles, without inventing a normal
        // occurrence at the alias's hint. An alias-only slot keeps the penalized role.
        for (key, record) in &records {
            least
                .entry(*key)
                .and_modify(|window| *window = (*window).min(record.window))
                .or_insert(record.window);
        }
        let mut recorded = std::collections::HashSet::new();
        let mut placed = std::collections::HashSet::new();
        for (key, record) in records {
            if let Some(anchor) = record.anchor {
                occurrences.push(crate::semantic::oxv::occurrence::Occurrence {
                    key,
                    book: 0,
                    hint: record.hint,
                    anchor,
                    window: record.window,
                });
            }
            if !recorded.insert(key) {
                continue;
            }
            let Ok(position) = live_slots.binary_search_by(|probe| probe.0.cmp(&key)) else {
                continue;
            };
            if new_slot[position] == UNASSIGNED {
                new_slot[position] = order.len() as u32;
                let (_, seg, slot) = live_slots[position];
                order.push((seg, slot));
                primary.push((key, record.hint));
                windows.push(least[&key]);
            } else {
                builder.minimize_slot_window(new_slot[position], least[&key]);
                extras.push((record.hint, new_slot[position]));
            }
            placed.insert(key);
        }
        occurrences.retain(|row| !row.is_alias() || placed.contains(&row.key));
        builder
            .add_book_windowed_hashed(
                name,
                &primary,
                &windows,
                &extras,
                &[],
                set.book_source_hash(name),
            )
            .map_err(io_error(format!("assembling book {name:?}")))?;
        builder
            .add_occurrences(name, &occurrences)
            .map_err(io_error(format!("assembling occurrences of {name:?}")))?;
    }
    drop(new_slot);
    drop(live_slots);
    if order.is_empty() {
        return Err(VectorStoreError::Corrupted {
            reason: format!(
                "{}: compacting would leave no record, which no set describes",
                dir.display()
            ),
        }
        .into());
    }

    // 4. The segment, vectors copied in the new slot order — or, vectorless, its index
    // written first from the sources' codes, and the segment naming it.
    let staging = dir.join(STAGING_DIR);
    fs::create_dir_all(&staging).map_err(io_error(format!("creating {}", staging.display())))?;
    let partial = staging.join("compacted.oxv.partial");
    let carried_index = match &carried {
        None => None,
        Some(carried) => {
            let relisted = match (&relist, &lists) {
                (Some(job), Some(lists)) => Some((job.retrain, lists.as_slice())),
                _ => None,
            };
            let (index, binding) =
                carried.write_index(&staging, segments, &order, vectorless, relisted, cancel)?;
            if vectorless {
                builder
                    .set_vectorless(binding.expect("asked for"))
                    .map_err(io_error("the vectorless segment".to_string()))?;
            }
            Some(index)
        }
    };
    let written = (|| {
        let mut sink = builder
            .write(&partial)
            .map_err(|error| full_or_io(error, &partial, needed, 0))?;
        for (index, (seg, slot)) in order.iter().enumerate() {
            if vectorless {
                break;
            }
            if index % 4096 == 0 && cancel.is_cancelled() {
                return Err(SemanticSearchError::Cancelled);
            }
            let source = &segments[*seg as usize];
            sink.push_encoded(source.vector(*slot), source.vector_scale(*slot))
                .map_err(|error| full_or_io(error, &partial, needed, index as u64 * width))?;
        }
        sink.finish()
            .map_err(|error| full_or_io(error, &partial, needed, order.len() as u64 * width))
    })();
    let written = match written {
        Ok(written) => written,
        Err(error) => {
            let _ = retry::remove_file(&partial);
            if let Some(index) = &carried_index {
                let _ = fs::remove_file(index);
            }
            return Err(error);
        }
    };
    // `VectorSink::finish` flushed it.
    files::note(|| Durable::File(partial.clone()));

    // 5. Re-open it and compare a sample with its sources.
    {
        let output = Segment::open(&partial)?;
        if output.slot_count() as usize != order.len() {
            return Err(VectorStoreError::Corrupted {
                reason: "the compacted segment does not hold the slots it was given".into(),
            }
            .into());
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ document.generation;
        for _ in 0..1000.min(order.len()) {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let slot = (state >> 33) as usize % order.len();
            let (seg, source) = order[slot];
            let original = &segments[seg as usize];
            let vectors_differ = output.has_vectors()
                && (output.vector(slot as u32) != original.vector(source)
                    || output.vector_scale(slot as u32) != original.vector_scale(source));
            if vectors_differ || output.key(slot as u32) != original.key(source) {
                return Err(VectorStoreError::Corrupted {
                    reason: format!(
                        "slot {slot} of the compacted segment is not segment {seg}'s slot {source}"
                    ),
                }
                .into());
            }
        }
    }

    if carried_index.is_some() {
        reached(Step::Staged)?;
    }

    // 6. Publish it as a generation of its own. Its id names its content: a file of that name
    // already there holds these bytes — the same compaction, done before — or is damage.
    let origin = origin_of(set, &order, written.segment_id);
    let id = hex(&written.segment_id);
    let file = files::segment_file(&id);
    let target = dir.join(&file);
    let placed = files::place_segment(dir, &id, &partial, &hex(&written.sha256), cancel, |held| {
        VectorStoreError::Corrupted {
            reason: format!(
                "segment {id} is served with SHA-256 {held}, and a compaction wrote other bytes \
                 under its name"
            ),
        }
        .into()
    })?;
    if placed == files::Placed::Kept {
        retry::remove_file(&partial)
            .map_err(io_error(format!("removing {}", partial.display())))?;
    }
    let segment = Segment::open(&target)?;
    if let Some(origin) = &origin {
        let path = origin_path(&target);
        files::write_atomically(&path, &origin.to_bytes())
            .map_err(io_error(format!("writing {}", path.display())))?;
    }
    let document = document.clone();
    let base = set.pointer().clone();
    match (&mut carried, &carried_index) {
        (Some(carried), Some(index)) => {
            // Nothing of the sources stays mapped: the index may replace one of theirs, when
            // the compaction rewrote a segment to its own bytes.
            carried.layouts.clear();
            open = None;
            carried.place(dir, index, &segment)?;
            reached(Step::IvfPlaced)?;
            if let Some(job) = relist {
                let (index_at, _) = crate::semantic::ivf::sidecar_paths(segment.path());
                let layout = crate::semantic::ivf::layout::IvfLayout::open(&index_at)?;
                job.outcome.max_over_mean_after = max_over_mean([&layout]);
            }
        }
        _ => carry_ivf(dir, segments, &order, &segment, cancel),
    }
    let mut generation = NewGeneration::empty(&document.identity, &document.codec_params_sha256);
    generation.library_release_tag = document.library_release_tag.clone();
    generation.push(
        SetSegment {
            id,
            file,
            kind: PackageKind::Compacted,
            from: 0,
            to: document.library_version,
            sha256: hex(&written.sha256),
            size: written.size,
            slots: written.counts.slots,
            package_digest: None,
            // A merge of segments that share a family and, in practice, a passage package:
            // the base's stands for them all.
            provenance: document.segments[0].provenance.clone(),
            del: Default::default(),
            links: None,
        },
        &segment,
        &[],
        cancel,
    )?;
    drop(segment);
    drop(open);
    let committed = generation.commit(dir, Some(&base))?;
    log::info!(
        "Compacted {} ({reason}): {} segment(s) and {slots_before} slot(s) into one of {}, \
         {pruned} record(s) pruned, {refreshed} re-anchored",
        dir.display(),
        info.segments.len(),
        written.counts.slots
    );
    Ok(CompactionReport {
        compacted: true,
        reason,
        generation: committed.generation,
        bytes_before: info.bytes_on_disk,
        bytes_after: written.size,
        slots_before,
        slots_after: written.counts.slots,
        records_pruned: pruned,
        hints_refreshed: refreshed,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

/// The sources' indexes, checked to be carried over: each beside its segment and bound to
/// it, all on one quantizer — a base's and the deltas built on it — and one rotation.
struct Carried {
    layouts: Vec<crate::semantic::ivf::layout::IvfLayout>,
    rotation: Option<Vec<u8>>,
}

/// `one_quantizer`: the same centroids too, as a merge needs; a retrain only needs the
/// codes alike, which the relisting checks.
fn carry_sources(sources: &[Segment], one_quantizer: bool) -> Result<Carried, String> {
    use crate::semantic::ivf::layout::IvfLayout;
    use crate::semantic::ivf::runs::Runs;
    use crate::semantic::ivf::{rotation_path, sidecar_paths};
    let layouts = sources
        .iter()
        .map(|source| {
            let (index, runs) = sidecar_paths(source.path());
            if !index.exists() {
                return Err(format!("{} has no IVF index", source.path().display()));
            }
            let layout = IvfLayout::open(&index).map_err(|error| error.to_string())?;
            // Its header binds it to the segment and the index; its runs are not carried, the
            // compacted segment's are built afresh.
            Runs::open(&runs, &layout, source).map_err(|error| error.to_string())?;
            Ok(layout)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let first = &layouts[0];
    let nlist = first.nlist();
    if let Some(other) = layouts
        .iter()
        .find(|layout| layout.nlist() != nlist || (one_quantizer && !layout.same_quantizer(first)))
    {
        return Err(format!(
            "{} and {} are not on one quantizer",
            first.path().display(),
            other.path().display()
        ));
    }
    let rotations: Vec<Option<Vec<u8>>> = sources
        .iter()
        .map(|source| fs::read(rotation_path(source.path())).ok())
        .collect();
    if rotations.iter().any(|rotation| rotation != &rotations[0]) {
        return Err("the sources' indexes are not under one rotation".to_string());
    }
    Ok(Carried {
        layouts,
        rotation: rotations.into_iter().next().flatten(),
    })
}

impl Carried {
    /// The index of the segment whose slot `n` is `order[n]`, at
    /// `staging/compacted.ivf.faiss.partial`, and — `bind`, for a vectorless segment, at the
    /// cost of reading it once more — the binding that segment names it by.
    fn write_index(
        &self,
        staging: &Path,
        sources: &[Segment],
        order: &[(u16, u32)],
        bind: bool,
        relisted: Option<(&Retrain, &[SourceLists])>,
        cancel: &CancellationToken,
    ) -> Result<
        (
            std::path::PathBuf,
            Option<crate::semantic::oxv::format::IvfBinding>,
        ),
        SemanticSearchError,
    > {
        use crate::semantic::ivf::layout::IvfLayout;
        use crate::semantic::ivf::merge::{write_merged, write_relisted};
        use crate::semantic::oxv::format::{IvfBinding, BINDING_ROTATED};
        let index = staging.join("compacted.ivf.faiss.partial");
        let result = (|| {
            let layouts: Vec<&IvfLayout> = self.layouts.iter().collect();
            let slots: Vec<u32> = sources.iter().map(Segment::slot_count).collect();
            match relisted {
                None => write_merged(&layouts, &slots, order, &index)?,
                Some((retrain, lists)) => write_relisted(
                    &layouts,
                    &slots,
                    order,
                    &retrain.centroids,
                    |new, own| {
                        let (seg, slot) = order[new];
                        retrain.list(&lists[seg as usize], slot, own)
                    },
                    &index,
                )?,
            };
            if !bind {
                return Ok(None);
            }
            let layout = IvfLayout::open(&index)?;
            let index_sha256 = sha256_file(&index, cancel)?;
            Ok::<_, SemanticSearchError>(Some(IvfBinding {
                source_segment_id: [0; 16],
                index_len: layout.file_len(),
                index_sha256,
                index_fingerprint: layout.fingerprint(),
                nlist: layout.nlist() as u32,
                rotation_crc32: self.rotation.as_deref().map_or(0, crc32fast::hash),
                flags: if self.rotation.is_some() {
                    BINDING_ROTATED
                } else {
                    0
                },
            }))
        })();
        match result {
            Ok(binding) => Ok((index, binding)),
            Err(error) => {
                let _ = fs::remove_file(&index);
                Err(error)
            }
        }
    }

    /// `index`, its rotation and a runs table built for `target`, beside it. Each is first
    /// written beside it as `.next`, then a marker naming them, then each renamed into place
    /// — the index last, so a reader that finds it finds the rest. Should that be cut off,
    /// the next [`recover`] finishes it: the files are right for `target` whichever
    /// generation serves it.
    fn place(&self, dir: &Path, index: &Path, target: &Segment) -> Result<(), SemanticSearchError> {
        use crate::semantic::ivf::layout::IvfLayout;
        use crate::semantic::ivf::runs::{build_runs, Runs};
        use crate::semantic::ivf::{rotation_path, sidecar_paths};
        let failed = |reason: String| VectorStoreError::CommitFailed {
            reason: format!(
                "{}: the compacted segment's index could not be placed: {reason}",
                dir.display()
            ),
        };
        let (index_at, runs_at) = sidecar_paths(target.path());
        let rotation_at = rotation_path(target.path());
        let mut finals = vec![];
        let staged = (|| -> Result<(), String> {
            let runs = next_of(&runs_at);
            let layout = IvfLayout::open(index).map_err(|error| error.to_string())?;
            build_runs(&layout, target)
                .and_then(|table| table.write(&runs))
                .map_err(|error| error.to_string())?;
            Runs::open(&runs, &layout, target)
                .and_then(|table| table.verify(&layout, target))
                .map_err(|error| error.to_string())?;
            drop(layout);
            // Windows flushes a file only through a handle that may write it.
            fs::OpenOptions::new()
                .write(true)
                .open(&runs)
                .and_then(|file| files::sync_file(&file, &runs))
                .map_err(|error| error.to_string())?;
            if let Some(rotation) = &self.rotation {
                files::write_atomically(&next_of(&rotation_at), rotation)
                    .map_err(|error| error.to_string())?;
                finals.push(rotation_at.clone());
            }
            finals.push(runs_at.clone());
            files::rename_into_place(index, &next_of(&index_at))
                .map_err(|error| error.to_string())?;
            finals.push(index_at.clone());
            Ok(())
        })();
        if let Err(reason) = staged {
            let _ = fs::remove_file(index);
            for path in [&index_at, &runs_at, &rotation_at] {
                let _ = fs::remove_file(next_of(path));
            }
            return Err(failed(reason).into());
        }
        let names: Vec<String> = finals
            .iter()
            .map(|path| {
                path.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string()
            })
            .collect();
        let marker = target.path().with_extension(PENDING);
        files::write_atomically(&marker, (names.join("\n") + "\n").as_bytes())
            .map_err(|error| failed(error.to_string()))?;
        reached(Step::IvfMarked)?;
        finish_pending(&marker).map_err(failed)?;
        Ok(())
    }
}

/// The extension of the marker that lists a placement's `.next` files, beside the segment.
const PENDING: &str = "ivf.pending";

/// `path`.next.
fn next_of(path: &Path) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".next");
    name.into()
}

/// Rename every `.next` file `marker` names into place, then remove it. A file already
/// renamed is skipped, so it can run again after a crash.
fn finish_pending(marker: &Path) -> Result<(), String> {
    let segments = marker.parent().unwrap_or(Path::new("."));
    let names =
        fs::read_to_string(marker).map_err(|error| format!("{}: {error}", marker.display()))?;
    // Only names of files beside the marker.
    let plain = |name: &&str| !name.is_empty() && !name.contains(['/', '\\']) && *name != "..";
    for name in names.lines().filter(plain) {
        let to = segments.join(name);
        let from = next_of(&to);
        if from.exists() {
            files::rename_into_place(&from, &to)
                .map_err(|error| format!("{}: {error}", to.display()))?;
        }
    }
    retry::remove_file(marker).map_err(|error| format!("{}: {error}", marker.display()))?;
    files::sync_set_dir(segments).map_err(|error| format!("{}: {error}", segments.display()))
}

/// Finish every placement a crash cut off after its marker, and remove `.next` files no
/// marker names. Best effort: one that cannot finish now is left to the next open.
pub(super) fn finish_placements(dir: &Path) {
    let segments = dir.join(SEGMENTS_DIR);
    let Ok(entries) = fs::read_dir(&segments) else {
        return;
    };
    let (mut strays, mut unfinished) = (Vec::new(), false);
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.ends_with(&format!(".{PENDING}")) {
            if let Err(reason) = finish_pending(&path) {
                unfinished = true;
                log::warn!(
                    "An IVF placement in {} stays unfinished for now: {reason}",
                    dir.display()
                );
            }
        } else if name.ends_with(".next") {
            strays.push(path);
        }
    }
    // With every marker done, a `.next` left is a placement cut off before its marker.
    if !unfinished {
        for path in strays {
            if path.exists() {
                let _ = retry::remove_file(&path);
            }
        }
    }
}

/// Where each slot of a compaction of `set` in `order` came from, in published segments —
/// a source installed from a release names itself, a compacted one its own origin — or
/// `None` when a source is neither, as a compaction from before origins were written.
fn origin_of(set: &SegmentSet, order: &[(u16, u32)], segment_id: [u8; 16]) -> Option<Origin> {
    let mut table: Vec<([u8; 16], u32)> = Vec::new();
    let mut index_of = |id: [u8; 16], slots: u32| -> u32 {
        match table.iter().position(|entry| entry.0 == id) {
            Some(at) => at as u32,
            None => {
                table.push((id, slots));
                table.len() as u32 - 1
            }
        }
    };
    enum Source {
        Published(u32),
        Compacted(Origin, Vec<u32>),
    }
    let mut sources = Vec::new();
    for (segment, entry) in set.segments().iter().zip(&set.document().segments) {
        if entry.package_digest.is_some() {
            sources.push(Source::Published(index_of(
                segment.segment_id(),
                segment.slot_count(),
            )));
            continue;
        }
        match Origin::read(
            &origin_path(segment.path()),
            segment.segment_id(),
            segment.slot_count(),
        ) {
            Ok(origin) => {
                let map = origin
                    .sources
                    .iter()
                    .map(|&(id, slots)| index_of(id, slots))
                    .collect();
                sources.push(Source::Compacted(origin, map));
            }
            Err(reason) => {
                log::info!(
                    "Segment {} has no origin ({reason}); the compacted one has none",
                    entry.id
                );
                return None;
            }
        }
    }
    let from = order
        .iter()
        .map_while(|&(seg, slot)| match &sources[seg as usize] {
            Source::Published(at) => Some((*at, slot)),
            Source::Compacted(origin, map) => {
                let (source, at) = origin.lookup(slot)?;
                Some((map[source as usize], at))
            }
        });
    let origin = Origin::from_slots(segment_id, table, from);
    (origin.slots as usize == order.len()).then_some(origin)
}

/// The compacted segment's IVF index, carried over from its sources' when each has one,
/// bound to it, all on one quantizer — a base's and the deltas built on it: a slot's code is
/// the same in any of them, so the new index takes each slot's code from its source, with no
/// training and no vectors. Beside the new segment before its generation is committed, and
/// with the segment's garbage should the commit not happen. Best effort: without it the
/// segment is scanned, as one a compaction left unindexed always was.
fn carry_ivf(
    dir: &Path,
    sources: &[Segment],
    order: &[(u16, u32)],
    target: &Segment,
    cancel: &CancellationToken,
) {
    let beside = |segment: &Segment| crate::semantic::ivf::sidecar_paths(segment.path()).0;
    if sources.iter().any(|source| !beside(source).exists()) {
        return;
    }
    let started = Instant::now();
    let carried = (|| -> Result<(), String> {
        let carried = carry_sources(sources, true)?;
        let width = carried.layouts[0].code_size() as u64 + 8;
        let needed = order.len() as u64 * width + (64 << 20);
        if space::available(dir).is_some_and(|available| available < needed) {
            return Err(format!("{needed} bytes are not free"));
        }
        if cancel.is_cancelled() {
            return Err("cancelled".to_string());
        }
        let staging = dir.join(STAGING_DIR);
        let (index, _) = carried
            .write_index(&staging, sources, order, false, None, cancel)
            .map_err(|error| error.to_string())?;
        carried
            .place(dir, &index, target)
            .map_err(|error| error.to_string())
    })();
    match carried {
        Ok(()) => log::info!(
            "Compaction of {}: the IVF index carried over, {} vectors in {:.1?}",
            dir.display(),
            order.len(),
            started.elapsed()
        ),
        Err(reason) => log::warn!(
            "Compaction of {}: the IVF index is not carried over ({reason}); the new segment \
             is scanned",
            dir.display()
        ),
    }
}

/// SHA-256 of the file at `path`, read in 1 MiB blocks, cancellable between them.
fn sha256_file(path: &Path, cancel: &CancellationToken) -> Result<[u8; 32], SemanticSearchError> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = fs::File::open(path).map_err(io_error(format!("reading {}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        if cancel.is_cancelled() {
            return Err(SemanticSearchError::Cancelled);
        }
        let read = file
            .read(&mut buffer)
            .map_err(io_error(format!("reading {}", path.display())))?;
        if read == 0 {
            return Ok(hasher.finalize().into());
        }
        hasher.update(&buffer[..read]);
    }
}
