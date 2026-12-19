//! Segment sets end to end: install, apply, crash, recover, collect, compact, scrub.

use super::install::{Step, CRASH_AT};
use super::*;
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::scan::ScanRequest;
use crate::semantic::oxv::testing::{key, spec, write_segment, Random, TempDir, TestBook};
use crate::semantic::resolve::{BookSet, LiveKeySource, ResolveError, SlotRef};
use crate::semantic::versioning::{
    hex, test_identity, test_provenance, ModelPackage, StoreIdentity,
};
use std::collections::{BTreeMap, BTreeSet};

const DIM: usize = 32;

/// A library version, as a set's records describe it: book → (hint → key).
#[derive(Clone, Default)]
struct Library {
    version: u32,
    books: BTreeMap<String, BTreeMap<u32, u64>>,
}

impl Library {
    fn with(version: u32, books: &[(&str, &[(u32, u64)])]) -> Self {
        Self {
            version,
            books: books
                .iter()
                .map(|(name, lines)| (name.to_string(), lines.iter().copied().collect()))
                .collect(),
        }
    }

    fn keys(&self) -> BTreeSet<u64> {
        self.books
            .values()
            .flat_map(|lines| lines.values().copied())
            .collect()
    }

    /// One record per book and key, at the lowest hint the key has in the book.
    fn pairs(&self) -> BTreeMap<(String, u64), u32> {
        let mut pairs = BTreeMap::new();
        for (book, lines) in &self.books {
            for (hint, key) in lines {
                pairs.entry((book.clone(), *key)).or_insert(*hint);
            }
        }
        pairs
    }
}

/// The vector a key embeds as: the same in every segment, as content addressing promises.
fn vector_of(key: u64) -> Vec<f32> {
    vector_in(key, 0)
}

/// The vector a key embeds as under `embedding`: 0 is [`vector_of`]'s; another stands for a
/// worker or a passage package that embeds the same texts a little differently.
fn vector_in(key: u64, embedding: u64) -> Vec<f32> {
    Random(key.wrapping_mul(0x9E37_79B9) ^ 0xABCD ^ embedding.wrapping_mul(0x5851_F42D)).unit(DIM)
}

fn codec() -> Codec {
    Codec::i8_sym_vec(DIM).unwrap()
}

fn identity() -> IndexVersion {
    let mut identity = test_identity();
    identity.model.embedding_dim = DIM as u32;
    identity.store = StoreIdentity {
        backend_id: STORE_BACKEND_ID.to_string(),
        store_format_version: 2,
        vector_precision: "i8-sym-vec".to_string(),
        vector_normalization: None,
    };
    identity
}

fn expectation() -> InstallExpectation {
    InstallExpectation {
        identity: identity(),
        published_manifest_sha256: None,
        update_from_identity_digest: None,
    }
}

/// Books for a segment of `kind`, assigning slots as §1.4 does: books in name order,
/// records in hint order, a key's first appearance a slot and every later one an extra.
/// `shipped` decides which keys this segment ships; `foreign` which records it carries for
/// keys an older segment ships.
fn books_for(
    records: &BTreeMap<(String, u64), u32>,
    shipped: &BTreeSet<u64>,
    embedding: u64,
) -> Vec<TestBook> {
    let mut by_book: BTreeMap<&str, Vec<(u32, u64)>> = BTreeMap::new();
    for ((book, key), hint) in records {
        by_book.entry(book).or_default().push((*hint, *key));
    }
    let mut slot_of: BTreeMap<u64, u32> = BTreeMap::new();
    let mut books = Vec::new();
    for (name, mut lines) in by_book {
        lines.sort();
        let mut book = TestBook::named(name);
        for (hint, key) in lines {
            if shipped.contains(&key) {
                match slot_of.get(&key) {
                    Some(slot) => book.extras.push((hint, *slot)),
                    None => {
                        let slot = slot_of.len() as u32;
                        slot_of.insert(key, slot);
                        book.primary
                            .push((self::key(key), hint, vector_in(key, embedding)));
                    }
                }
            } else {
                book.foreign.push((self::key(key), hint));
            }
        }
        books.push(book);
    }
    books
}

/// Write a release of `library` — a base, or a delta from `previous` — and its manifest.
fn release(dir: &TempDir, library: &Library, previous: Option<&Library>) -> (PathBuf, String) {
    release_embedded(dir, library, previous, 0)
}

/// [`release`], its vectors embedded under `embedding` ([`vector_in`]): another embedding of
/// the same release is the same keys in the same slots — the same segment id — and other
/// bytes, as a version published again would be.
fn release_embedded(
    dir: &TempDir,
    library: &Library,
    previous: Option<&Library>,
    embedding: u64,
) -> (PathBuf, String) {
    let pairs = library.pairs();
    let (kind, from, books, tombstones) = match previous {
        None => (
            PackageKind::Base,
            0,
            books_for(&pairs, &library.keys(), embedding),
            Vec::new(),
        ),
        Some(previous) => {
            let old_keys = previous.keys();
            let old_pairs = previous.pairs();
            let new_keys: BTreeSet<u64> = library.keys().difference(&old_keys).copied().collect();
            // Every record of a new key, and the new records of old keys.
            let records: BTreeMap<(String, u64), u32> = pairs
                .iter()
                .filter(|((book, key), _)| {
                    new_keys.contains(key) || !old_pairs.contains_key(&(book.clone(), *key))
                })
                .map(|(pair, hint)| (pair.clone(), *hint))
                .collect();
            let gone: Vec<ChunkKey> = old_keys
                .difference(&library.keys())
                .map(|k| key(*k))
                .collect();
            (
                PackageKind::Delta,
                previous.version,
                books_for(&records, &new_keys, embedding),
                gone,
            )
        }
    };
    let mut spec = spec(kind, from, library.version);
    spec.identity_digest = identity().identity_digest();
    let path = match embedding {
        0 => dir.join(&format!("{kind}-{}.oxv", library.version)),
        _ => dir.join(&format!(
            "{kind}-{}-embedding-{embedding}.oxv",
            library.version
        )),
    };
    let _ = std::fs::remove_file(&path);
    let written = write_segment(&path, spec, codec(), &books, &tombstones);
    let manifest = ReleaseManifest::for_segment(
        &written,
        &identity(),
        codec().params_sha256(),
        test_provenance(),
        "2026-10-02T00:00:00Z".to_string(),
    );
    (path, manifest.to_json())
}

fn install(dir: &Path, release: &(PathBuf, String)) -> Result<ApplyReport, SemanticSearchError> {
    install_package(
        dir,
        &InstallSource {
            segment: &release.0,
            manifest_json: &release.1,
        },
        &expectation(),
        &CancellationToken::new(),
    )
}

/// Every hit of a full scan, as `key → (score, {(book, hint)})`.
fn everything(
    set: &SegmentSet,
    query_seed: u64,
) -> BTreeMap<ChunkKey, (f32, BTreeSet<(String, u32)>)> {
    let query = Random(query_seed).unit(DIM);
    set.scan(
        &query,
        &ScanRequest {
            top_k: 100_000,
            books: None,
            threads: 2,
            window_penalty: 0.0,
        },
        &CancellationToken::new(),
    )
    .unwrap()
    .into_iter()
    .map(|hit| {
        let records = hit
            .records
            .iter()
            .map(|record| (record.book.to_string(), record.hint))
            .collect();
        (hit.key, (hit.score, records))
    })
    .collect()
}

fn v29() -> Library {
    Library::with(
        29,
        &[
            ("id:1", &[(0, 1), (1, 2), (2, 3), (5, 1)]),
            ("id:2", &[(0, 4), (1, 2), (3, 5)]),
            ("id:3", &[(0, 6), (1, 7)]),
        ],
    )
}

/// v29 → v30: key 3 is gone (a tombstone); key 8 is new, in an old book and a new one; key
/// 6 appears in a new book (a foreign record); key 4 moves within its book.
fn v30() -> Library {
    Library::with(
        30,
        &[
            ("id:1", &[(0, 1), (1, 2), (2, 8)]),
            ("id:2", &[(0, 5), (1, 2), (4, 4)]),
            ("id:3", &[(0, 6), (1, 7)]),
            ("id:4", &[(0, 6), (1, 8)]),
        ],
    )
}

#[test]
fn a_base_installs_opens_and_scans() {
    let work = TempDir::new("set_base");
    let dir = work.join("vectors");
    let base = release(&work, &v29(), None);
    let report = install(&dir, &base).unwrap();
    assert_eq!(report.kind, PackageKind::Base);
    assert_eq!(
        (report.library_version, report.generation, report.segments),
        (29, 1, 1)
    );
    assert_eq!(report.slots_added, 7);
    assert!(!report.already_applied);
    assert!(
        base.0.exists(),
        "a segment outside incoming/ is copied, not taken"
    );

    let set = SegmentSet::open(&dir).unwrap();
    let info = set.info();
    assert_eq!((info.generation, info.library_version), (1, 29));
    assert_eq!((info.slots_live, info.slots_dead), (7, 0));
    assert!(!info.recovered_from_previous);
    assert_eq!(info.identity_digest, identity().identity_digest_hex());
    assert!(dir.join("CURRENT").exists() && !dir.join("PREVIOUS").exists());
    let id = &info.segments[0].id;
    assert!(dir.join(format!("segments/{id}.package.json")).exists());

    let hits = everything(&set, 1);
    assert_eq!(hits.len(), 7);
    let records = &hits[&key(2)].1;
    assert_eq!(
        records,
        &BTreeSet::from([("id:1".to_string(), 1), ("id:2".to_string(), 1)])
    );
    assert_eq!(info, &self::info(&dir).unwrap().unwrap());
}

#[test]
fn a_delta_tombstones_ships_and_links_against_the_base() {
    let work = TempDir::new("set_delta");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let report = install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    assert_eq!(report.kind, PackageKind::Delta);
    assert_eq!(
        (report.library_version, report.generation, report.segments),
        (30, 2, 2)
    );
    assert_eq!(report.slots_added, 1, "key 8 alone is new");
    assert_eq!(report.tombstones_applied, 1, "key 3 is gone");
    assert_eq!(report.foreign_unresolved, 0);

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.info().slots_dead, 1);
    let hits = everything(&set, 2);
    assert!(
        !hits.contains_key(&key(3)),
        "a tombstoned key is never returned"
    );
    // Key 6: its base record, and the delta's record in the new book.
    assert_eq!(
        hits[&key(6)].1,
        BTreeSet::from([("id:3".to_string(), 0), ("id:4".to_string(), 0)])
    );
    // Key 8, shipped by the delta, in both books.
    assert_eq!(
        hits[&key(8)].1,
        BTreeSet::from([("id:1".to_string(), 2), ("id:4".to_string(), 1)])
    );
    // Key 4 moved within id:2. The pair is not new, so the delta carries nothing for it:
    // the base's record keeps its old hint, which resolution re-anchors and compaction
    // refreshes.
    assert_eq!(hits[&key(4)].1, BTreeSet::from([("id:2".to_string(), 0)]));
    let previous = files::read_pointer(&dir, PREVIOUS).unwrap().unwrap();
    assert_eq!(previous.generation, 1);
}

#[test]
fn a_delta_applied_twice_or_out_of_date_changes_nothing() {
    let work = TempDir::new("set_twice");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let delta = release(&work, &v30(), Some(&v29()));
    install(&dir, &delta).unwrap();
    let again = install(&dir, &delta).unwrap();
    assert!(again.already_applied);
    assert_eq!((again.generation, again.library_version), (2, 30));

    let mut v28 = v29();
    v28.version = 28;
    let stale = release(&work, &v29(), Some(&v28));
    assert!(install(&dir, &stale).unwrap().already_applied);
    assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 2);
}

#[test]
fn update_only_base_checks_the_set_under_the_install_lock() {
    let work = TempDir::new("set_update_only");
    let dir = work.join("vectors");
    let v30 = v30();
    let mut v31 = v30.clone();
    v31.version = 31;
    let base29 = release(&work, &v29(), None);
    let base31 = release(&work, &v31, None);

    // The prepared local input may only be taken from incoming/ on success.
    let incoming = dir.join(INCOMING_DIR);
    std::fs::create_dir_all(&incoming).unwrap();
    let base30 = release(&work, &v30, None);
    let incoming30 = incoming.join("base30.oxv");
    std::fs::copy(&base30.0, &incoming30).unwrap();
    let source = InstallSource {
        segment: &incoming30,
        manifest_json: &base30.1,
    };
    let cancel = CancellationToken::new();
    let mut expected = expectation();
    expected.update_from_identity_digest = Some(expected.identity.identity_digest_hex());

    let refused = |expected: &InstallExpectation| {
        assert!(matches!(
            install_package(&dir, &source, expected, &cancel),
            Err(SemanticSearchError::Artifact(
                ArtifactError::UpdatePreconditionFailed { .. }
            ))
        ));
        assert!(source.segment.is_file());
    };
    refused(&expected);
    assert!(!dir.join(CURRENT).exists());
    install(&dir, &base29).unwrap();
    let preflight = SegmentSet::open_without_recovery(&dir).unwrap();
    assert_eq!(preflight.info().library_version, 29);
    assert_eq!(
        expected.update_from_identity_digest.as_deref(),
        Some(preflight.info().identity_digest.as_str())
    );
    drop(preflight);

    // A second writer published a newer base after the host's check.
    install(&dir, &base31).unwrap();
    let current = std::fs::read(dir.join(CURRENT)).unwrap();
    let previous = std::fs::read(dir.join(PREVIOUS)).unwrap();
    refused(&expected);
    assert_eq!(std::fs::read(dir.join(CURRENT)).unwrap(), current);
    assert_eq!(std::fs::read(dir.join(PREVIOUS)).unwrap(), previous);

    // A valid fallback is insufficient for an update-only install.
    std::fs::write(dir.join(CURRENT), b"unreadable").unwrap();
    assert!(
        SegmentSet::open_without_recovery(&dir)
            .unwrap()
            .info()
            .recovered_from_previous
    );
    refused(&expected);
    assert_eq!(std::fs::read(dir.join(CURRENT)).unwrap(), b"unreadable");
    assert_eq!(std::fs::read(dir.join(PREVIOUS)).unwrap(), previous);
    std::fs::write(dir.join(CURRENT), current).unwrap();

    // The unguarded Base contract still lets the host replace 31 with 29.
    install(&dir, &base29).unwrap();
    refused(&InstallExpectation {
        update_from_identity_digest: Some("ff".repeat(32)),
        ..expected.clone()
    });
    let abandoned = dir.join(STAGING_DIR).join("crashed.oxv");
    std::fs::create_dir_all(abandoned.parent().unwrap()).unwrap();
    std::fs::write(&abandoned, b"an interrupted install").unwrap();
    let report = install_package(&dir, &source, &expected, &cancel).unwrap();
    assert_eq!(report.library_version, 30);
    assert!(!abandoned.exists());

    let current = std::fs::read(dir.join(CURRENT)).unwrap();
    std::fs::copy(&base30.0, &incoming30).unwrap();
    refused(&expected);
    assert_eq!(std::fs::read(dir.join(CURRENT)).unwrap(), current);
}

#[test]
fn update_only_install_accepts_a_newer_eligible_base_and_then_a_delta() {
    let work = TempDir::new("set_update_only_advances");
    let dir = work.join("vectors");
    let base29 = release(&work, &v29(), None);
    let base30 = release(&work, &v30(), None);
    install(&dir, &base29).unwrap();
    let mut expected = expectation();
    expected.update_from_identity_digest = Some(
        SegmentSet::open_without_recovery(&dir)
            .unwrap()
            .info()
            .identity_digest
            .clone(),
    );

    // The host observed 29; another writer has advanced to 30, still below 31.
    install(&dir, &base30).unwrap();
    let mut v31 = v30();
    v31.version = 31;
    let base31 = release(&work, &v31, None);
    let report = install_package(
        &dir,
        &InstallSource {
            segment: &base31.0,
            manifest_json: &base31.1,
        },
        &expected,
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(report.library_version, 31);
    assert!(!report.already_applied);

    let mut v32 = v31.clone();
    v32.version = 32;
    let delta32 = release(&work, &v32, Some(&v31));
    let report = install_package(
        &dir,
        &InstallSource {
            segment: &delta32.0,
            manifest_json: &delta32.1,
        },
        &expected,
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(report.library_version, 32);
    assert_eq!(report.segments, 2);
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.info().library_version, 32);
    assert_eq!(
        everything(&set, 1).keys().copied().collect::<BTreeSet<_>>(),
        v32.keys().into_iter().map(key).collect()
    );
}

#[test]
fn a_delta_with_a_gap_another_epoch_or_no_base_is_refused() {
    let work = TempDir::new("set_gap");
    let dir = work.join("vectors");
    let delta = release(&work, &v30(), Some(&v29()));
    match install(&dir, &delta) {
        Err(SemanticSearchError::Artifact(ArtifactError::DeltaDoesNotApply { field, .. })) => {
            assert_eq!(field, "delta.from_library_version")
        }
        other => panic!("a delta with no base must be refused, got {other:?}"),
    }

    install(&dir, &release(&work, &v29(), None)).unwrap();
    let mut v31 = v30();
    v31.version = 31;
    let mut v32 = v30();
    v32.version = 32;
    match install(&dir, &release(&work, &v32, Some(&v31))) {
        Err(SemanticSearchError::Artifact(ArtifactError::DeltaDoesNotApply { field, .. })) => {
            assert_eq!(field, "delta.from_library_version")
        }
        other => panic!("a gap must be refused, got {other:?}"),
    }

    // The same delta quantized in another epoch.
    let (path, json) = delta;
    let mut manifest: ReleaseManifest = serde_json::from_str(&json).unwrap();
    manifest.codec_params_sha256 = "e".repeat(64);
    manifest.package_digest = manifest.package().digest();
    match install(&dir, &(path, manifest.to_json())) {
        Err(SemanticSearchError::Artifact(ArtifactError::DeltaDoesNotApply { field, .. })) => {
            assert_eq!(field, "delta.codec_params")
        }
        other => panic!("another codec epoch must be refused, got {other:?}"),
    }
    assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 1);
}

#[test]
fn a_release_that_is_not_the_published_one_or_not_its_segment_is_refused() {
    let work = TempDir::new("set_refusals");
    let dir = work.join("vectors");
    let (path, json) = release(&work, &v29(), None);

    let mut published = expectation();
    published.published_manifest_sha256 = Some("0".repeat(64));
    let refused = install_package(
        &dir,
        &InstallSource {
            segment: &path,
            manifest_json: &json,
        },
        &published,
        &CancellationToken::new(),
    );
    assert!(matches!(
        refused,
        Err(SemanticSearchError::Artifact(
            ArtifactError::UnexpectedArtifactDigest { .. }
        ))
    ));
    published.published_manifest_sha256 = Some(files::sha256_hex(json.as_bytes()));
    let mut wrong = published.clone();
    wrong.identity.text.line_text_version = 2;
    assert!(matches!(
        install_package(
            &dir,
            &InstallSource {
                segment: &path,
                manifest_json: &json
            },
            &wrong,
            &CancellationToken::new()
        ),
        Err(SemanticSearchError::Artifact(
            ArtifactError::IdentityMismatch { .. }
        ))
    ));

    // A manifest whose counts were edited no longer has its own package digest.
    let mut edited: ReleaseManifest = serde_json::from_str(&json).unwrap();
    edited.counts.extras += 1;
    assert!(matches!(
        install(&dir, &(path.clone(), edited.to_json())),
        Err(SemanticSearchError::Artifact(
            ArtifactError::ManifestDisagreesWithPayload { .. }
        ))
    ));

    // A segment damaged after its manifest was written.
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    let damaged = work.join("damaged.oxv");
    std::fs::write(&damaged, bytes).unwrap();
    assert!(matches!(
        install(&dir, &(damaged, json.clone())),
        Err(SemanticSearchError::Artifact(
            ArtifactError::PayloadChecksumFailed { .. }
        ))
    ));

    // Nothing was installed by any of it, and the real one still installs.
    assert!(!dir.join("CURRENT").exists());
    install(&dir, &(path, json)).unwrap();
}

#[test]
fn a_crash_at_any_step_leaves_the_old_generation_or_the_new() {
    for step in [
        Step::Staged,
        Step::Moved,
        Step::GenerationWritten,
        Step::PreviousWritten,
        Step::CurrentFlipped,
    ] {
        let work = TempDir::new("set_crash");
        let dir = work.join("vectors");
        install(&dir, &release(&work, &v29(), None)).unwrap();
        let delta = release(&work, &v30(), Some(&v29()));

        CRASH_AT.with(|crash| crash.set(Some(step)));
        let crashed = install(&dir, &delta);
        CRASH_AT.with(|crash| crash.set(None));
        assert!(
            matches!(
                crashed,
                Err(SemanticSearchError::Artifact(
                    ArtifactError::InterruptedInstall { .. }
                ))
            ),
            "{step:?}: {crashed:?}"
        );

        // The next open sees one of the two generations, never a broken one.
        let set = SegmentSet::open(&dir).unwrap();
        let expected = if step == Step::CurrentFlipped { 2 } else { 1 };
        assert_eq!(set.generation(), expected, "{step:?}");
        assert!(!set.info().recovered_from_previous, "{step:?}");
        drop(set);
        assert!(
            !dir.join("staging").exists(),
            "{step:?}: recovery removes staging/"
        );

        // And the install, repeated, lands.
        let report = install(&dir, &delta).unwrap();
        assert_eq!(
            report.already_applied,
            step == Step::CurrentFlipped,
            "{step:?}"
        );
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(
            (set.generation(), set.info().library_version),
            (2, 30),
            "{step:?}"
        );
        drop(set);
        let generations: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .filter(|name| name.starts_with("gen-"))
            .collect();
        assert_eq!(generations.len(), 2, "{step:?}: {generations:?}");
    }
}

#[test]
fn a_generation_that_does_not_open_falls_back_to_the_previous_one() {
    let work = TempDir::new("set_fallback");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();

    // A derived file of the live generation, damaged.
    let current = files::read_pointer(&dir, CURRENT).unwrap().unwrap();
    let generation = dir.join(files::generation_dir(current.generation));
    let del = std::fs::read_dir(&generation)
        .unwrap()
        .flatten()
        .find(|entry| entry.file_name().to_string_lossy().ends_with(".del"))
        .unwrap()
        .path();
    let mut bytes = std::fs::read(&del).unwrap();
    bytes[20] ^= 1;
    std::fs::write(&del, bytes).unwrap();

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 1);
    assert!(set.info().recovered_from_previous);
    assert_eq!(
        info(&dir).unwrap().unwrap().generation,
        2,
        "info reads, it does not check bitmaps"
    );
    drop(set);

    // Both broken: corrupt, not missing.
    std::fs::write(dir.join(files::generation_dir(1)).join("set.json"), b"{}").unwrap();
    assert!(matches!(
        SegmentSet::open(&dir),
        Err(SemanticSearchError::VectorStore(
            VectorStoreError::Corrupted { .. }
        ))
    ));
}

#[test]
fn garbage_goes_after_a_flip_and_an_open_reader_keeps_its_generation() {
    let work = TempDir::new("set_garbage");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let reader = SegmentSet::open(&dir).unwrap();
    let before = everything(&reader, 3);
    let base_id = reader.info().segments[0].id.clone();

    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    // A new base replaces the set; the old base stays while PREVIOUS names it.
    let mut v40 = v30();
    v40.version = 40;
    install(&dir, &release(&work, &v40, None)).unwrap();
    assert!(dir.join(format!("segments/{base_id}.oxv")).exists());
    let mut v41 = v40.clone();
    v41.version = 41;
    v41.books.get_mut("id:3").unwrap().insert(9, 99);
    install(&dir, &release(&work, &v41, Some(&v40))).unwrap();

    let generations: BTreeSet<String> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .filter(|name| name.starts_with("gen-"))
        .collect();
    assert_eq!(
        generations,
        BTreeSet::from(["gen-000003".to_string(), "gen-000004".to_string()])
    );
    // Collected though the reader maps it.
    assert!(!dir.join(format!("segments/{base_id}.oxv")).exists());
    // The reader opened before all of it still answers from its own generation.
    assert_eq!(everything(&reader, 3), before);
    drop(reader);
    // And the next open, with nothing mapped, collects what was left.
    SegmentSet::open(&dir).unwrap();
    assert!(!dir.join(format!("segments/{base_id}.oxv")).exists());
}

#[test]
fn a_segment_left_in_incoming_is_taken_and_one_elsewhere_copied() {
    let work = TempDir::new("set_incoming");
    let dir = work.join("vectors");
    let (path, json) = release(&work, &v29(), None);
    std::fs::create_dir_all(incoming_dir(&dir)).unwrap();
    let incoming = incoming_dir(&dir).join("download.oxv");
    std::fs::copy(&path, &incoming).unwrap();
    install(&dir, &(incoming.clone(), json)).unwrap();
    assert!(!incoming.exists(), "taken into the set");
    assert!(path.exists());
}

#[test]
fn an_install_never_waits_behind_another_and_a_reader_never_waits_at_all() {
    let work = TempDir::new("set_lock");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let held = files::SetLock::take(&dir).unwrap();
    match install(&dir, &release(&work, &v30(), Some(&v29()))) {
        Err(SemanticSearchError::Artifact(ArtifactError::Io { source, .. })) => {
            assert_eq!(source.kind(), std::io::ErrorKind::WouldBlock)
        }
        other => panic!("a locked set must refuse an install, got {other:?}"),
    }
    assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 1);
    drop(held);
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
}

/// A reader beside an open session opens the set without its lock and cleans nothing: not
/// under another holder's lock, and not with the lock free, where [`SegmentSet::open`]
/// would remove a crashed install's `staging/` and a garbage generation.
#[test]
fn a_set_opens_without_recovery_under_another_holders_lock_and_cleans_nothing() {
    let work = TempDir::new("set_without_recovery");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let debris = |dir: &Path| {
        std::fs::create_dir_all(dir.join(STAGING_DIR)).unwrap();
        std::fs::write(dir.join(STAGING_DIR).join("left.oxv"), b"half").unwrap();
        std::fs::create_dir_all(dir.join(generation_dir(999))).unwrap();
    };
    let left = |dir: &Path| {
        dir.join(STAGING_DIR).join("left.oxv").exists() && dir.join(generation_dir(999)).exists()
    };
    debris(&dir);

    let held = files::SetLock::take(&dir).unwrap();
    let opened = SegmentSet::open_without_recovery(&dir).unwrap();
    assert_eq!(opened.generation(), 2);
    assert!(left(&dir), "nothing is cleaned under another holder's lock");
    assert!(
        files::SetLock::try_take(&dir).unwrap().is_none(),
        "the lock stays the holder's"
    );
    drop(held);

    // With the lock free, still nothing: it never takes the lock, and never recovers.
    let opened = SegmentSet::open_without_recovery(&dir).unwrap();
    assert_eq!(opened.generation(), 2);
    assert!(left(&dir));
    // What open does with the lock free, for contrast.
    SegmentSet::open(&dir).unwrap();
    assert!(!left(&dir));
}

/// Installs beside a reader that opens the set over and over without recovery are never
/// refused: it takes no lock for them to meet. Each of its opens is a generation an install
/// flipped to, or — when two flips during one open collected the generation it read — an
/// error that opening again resolves.
#[test]
fn an_install_beside_a_reader_without_recovery_is_never_refused() {
    let work = TempDir::new("set_reader_beside_installs");
    let dir = work.join("vectors");
    let bases: Vec<(PathBuf, String)> = [29u32, 30, 31, 32]
        .into_iter()
        .map(|version| {
            let mut library = v30();
            library.version = version;
            library
                .books
                .get_mut("id:3")
                .unwrap()
                .insert(9, 100 + u64::from(version));
            release(&work, &library, None)
        })
        .collect();
    install(&dir, &bases[0]).unwrap();
    let installing = std::sync::atomic::AtomicBool::new(true);
    let (installed, opened) = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut opened: Vec<Result<u64, String>> = Vec::new();
            while installing.load(std::sync::atomic::Ordering::Acquire) {
                opened.push(
                    SegmentSet::open_without_recovery(&dir)
                        .map(|set| set.generation())
                        .map_err(|error| error.to_string()),
                );
            }
            opened
        });
        // Collected, not unwrapped: a refused install must not leave the reader spinning.
        let outcomes: Vec<Result<u64, String>> = (0..12)
            .map(|round| {
                install(&dir, &bases[1 + round % 3])
                    .map(|report| report.generation)
                    .map_err(|error| error.to_string())
            })
            .collect();
        installing.store(false, std::sync::atomic::Ordering::Release);
        (outcomes, reader.join().unwrap())
    });
    let refused: Vec<&String> = installed
        .iter()
        .filter_map(|outcome| outcome.as_ref().err())
        .collect();
    assert!(
        refused.is_empty(),
        "every install went through: {refused:?}"
    );
    let installed: Vec<u64> = std::iter::once(1)
        .chain(installed.into_iter().flatten())
        .collect();
    assert!(!opened.is_empty());
    // Each open is a generation an install made; one that failed — two flips collected the
    // generation it read — is resolved by opening again, below.
    for generation in opened.iter().flatten() {
        assert!(
            installed.contains(generation),
            "generation {generation} is none an install made: {installed:?}"
        );
    }
    let last = SegmentSet::open_without_recovery(&dir).unwrap();
    assert_eq!(last.generation(), *installed.last().unwrap());
}

#[test]
fn a_cancelled_install_leaves_the_set_as_it_was() {
    let work = TempDir::new("set_cancel");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let (path, json) = release(&work, &v30(), Some(&v29()));
    let cancel = CancellationToken::new();
    cancel.cancel();
    let cancelled = install_package(
        &dir,
        &InstallSource {
            segment: &path,
            manifest_json: &json,
        },
        &expectation(),
        &cancel,
    );
    assert!(matches!(cancelled, Err(SemanticSearchError::Cancelled)));
    assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 1);
}

#[test]
fn a_scrub_marks_a_damaged_segment_and_every_open_after_refuses_it() {
    let work = TempDir::new("set_scrub");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let report = scrub(&dir, &CancellationToken::new()).unwrap();
    assert_eq!((report.generation, report.segments), (1, 1));
    assert!(report.bytes_checked > 0);

    let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
    let segment = dir.join(format!("segments/{id}.oxv"));
    let mut bytes = std::fs::read(&segment).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(&segment, bytes).unwrap();

    assert!(matches!(
        scrub(&dir, &CancellationToken::new()),
        Err(SemanticSearchError::VectorStore(
            VectorStoreError::Corrupted { .. }
        ))
    ));
    assert!(dir.join(format!("segments/{id}.corrupt")).exists());
    match SegmentSet::open(&dir) {
        Err(SemanticSearchError::VectorStore(VectorStoreError::Corrupted { reason })) => {
            assert!(reason.contains("scrub"), "{reason}")
        }
        other => panic!("a scrubbed-out segment must not open, got {other:?}"),
    }
}

#[test]
fn nothing_installed_is_missing_and_a_v1_artifact_is_another_store() {
    let work = TempDir::new("set_missing");
    let dir = work.join("vectors");
    std::fs::create_dir_all(&dir).unwrap();
    assert_eq!(info(&dir).unwrap(), None);
    assert!(matches!(
        SegmentSet::open(&dir),
        Err(SemanticSearchError::Artifact(
            ArtifactError::MetadataUnusable { .. }
        ))
    ));

    std::fs::write(
        dir.join("manifest.json"),
        r#"{"metadata_version":2,"identity":{"store":{"backend_id":"zevc-persistent-v1"}}}"#,
    )
    .unwrap();
    for result in [SegmentSet::open(&dir).map(|_| ()), info(&dir).map(|_| ())] {
        match result {
            Err(SemanticSearchError::Artifact(ArtifactError::IdentityMismatch { mismatches })) => {
                assert_eq!(mismatches[0].field, IdentityField::StoreBackendId);
                assert_eq!(mismatches[0].artifact, "zevc-persistent-v1");
            }
            other => panic!("a v1 artifact must be refused by its store, got {other:?}"),
        }
    }
}

/// What compaction must preserve: every live key with its score, and every live record.
#[test]
fn compaction_merges_a_set_into_one_segment_that_answers_alike() {
    let work = TempDir::new("set_compact");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let before = {
        let set = SegmentSet::open(&dir).unwrap();
        (everything(&set, 4), everything(&set, 5), set.info().clone())
    };

    let not_needed = compact(
        &dir,
        &CompactionPolicy {
            max_dead_ratio: 0.5,
            max_delta_ratio: 10.0,
            ..CompactionPolicy::default()
        },
        None,
        &CancellationToken::new(),
    )
    .unwrap();
    assert!(!not_needed.compacted);

    let report = compact(
        &dir,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        None,
        &CancellationToken::new(),
    )
    .unwrap();
    assert!(report.compacted);
    assert_eq!(
        report.slots_before,
        before.2.slots_live + before.2.slots_dead
    );
    assert_eq!(report.slots_after, before.2.slots_live);
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.info().segments.len(), 1);
    assert_eq!(set.info().segments[0].kind, PackageKind::Compacted);
    assert_eq!((set.info().library_version, set.info().slots_dead), (30, 0));
    assert_eq!(everything(&set, 4), before.0);
    assert_eq!(everything(&set, 5), before.1);
}

/// Compacting a base and its delta writes the segment a base of the newer library would
/// be: the same slots, keys, hints, records and vector bytes.
#[test]
fn compacting_base_and_delta_gives_the_base_of_the_newer_library() {
    let work = TempDir::new("set_equivalence");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    // The delta keeps key 4's base record at hint 3 as well as its new one at 4: one record
    // per book and key keeps the newest segment's, which is the newer library's own.
    let live = Fixed {
        version: 30,
        books: v30()
            .books
            .iter()
            .map(|(book, lines)| {
                (
                    book.clone(),
                    lines
                        .iter()
                        .map(|(hint, k)| (*hint, key(*k).column_value()))
                        .collect(),
                )
            })
            .collect(),
    };
    compact(
        &dir,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&live),
        &CancellationToken::new(),
    )
    .unwrap();
    let compacted = SegmentSet::open(&dir).unwrap();

    let direct_dir = work.join("direct");
    install(&direct_dir, &release(&work, &v30(), None)).unwrap();
    let direct = SegmentSet::open(&direct_dir).unwrap();

    let (a, b) = (&compacted.segments()[0], &direct.segments()[0]);
    assert_eq!(a.slot_count(), b.slot_count());
    assert_eq!(a.counts(), b.counts());
    for slot in 0..a.slot_count() {
        assert_eq!(a.key(slot), b.key(slot), "slot {slot}");
        assert_eq!(a.hint(slot), b.hint(slot), "slot {slot}");
        assert_eq!(a.vector(slot), b.vector(slot), "slot {slot}");
    }
    for extra in 0..a.extra_count() {
        assert_eq!(a.extra(extra), b.extra(extra));
    }
    let names = |set: &SegmentSet| -> Vec<String> {
        set.segments()[0]
            .books()
            .iter()
            .map(|book| book.name.to_string())
            .collect()
    };
    assert_eq!(names(&compacted), names(&direct));
}

/// A key index of a fixed library, for compaction to re-anchor against.
struct Fixed {
    version: u32,
    books: BTreeMap<String, Vec<(u32, u64)>>,
}

impl LiveKeySource for Fixed {
    fn library_version(&self) -> u32 {
        self.version
    }

    fn book_keys(&self, book: &str, out: &mut Vec<(u32, u64)>) -> Result<bool, ResolveError> {
        match self.books.get(book) {
            Some(lines) => {
                out.extend_from_slice(lines);
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

#[test]
fn compaction_re_anchors_records_on_the_live_index() {
    let work = TempDir::new("set_refresh");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    // The live index at the set's version: in id:1 key 2 moved from line 1 to line 6 and key
    // 3 is gone; id:2 is not in the index at all; id:3 is as it was.
    let live = Fixed {
        version: 29,
        books: BTreeMap::from([
            (
                "id:1".to_string(),
                vec![
                    (0, key(1).column_value()),
                    (6, key(2).column_value()),
                    (7, 0),
                ],
            ),
            (
                "id:3".to_string(),
                vec![(0, key(6).column_value()), (1, key(7).column_value())],
            ),
        ]),
    };
    let report = compact(
        &dir,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&live),
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!((report.records_pruned, report.hints_refreshed), (1, 1));
    let set = SegmentSet::open(&dir).unwrap();
    let hits = everything(&set, 6);
    assert!(
        !hits.contains_key(&key(3)),
        "its only record was pruned, so its vector went"
    );
    assert_eq!(
        hits[&key(2)].1,
        BTreeSet::from([("id:1".to_string(), 6), ("id:2".to_string(), 1)]),
        "re-anchored in id:1, kept as it was in id:2, which the index does not hold"
    );
    drop(set);

    // Against an index of another version, nothing is re-anchored.
    let other = Fixed {
        version: 30,
        books: BTreeMap::new(),
    };
    let report = compact(
        &dir,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&other),
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!((report.records_pruned, report.hints_refreshed), (0, 0));
}

#[test]
fn the_policy_names_its_reason() {
    let work = TempDir::new("set_policy");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let info = info(&dir).unwrap().unwrap();
    let policy = CompactionPolicy::default();
    assert!(
        policy.wants(&info).unwrap().contains("deltas"),
        "a large delta against a tiny base"
    );
    let lenient = CompactionPolicy {
        max_delta_ratio: 100.0,
        max_dead_ratio: 0.5,
        ..policy.clone()
    };
    assert_eq!(lenient.wants(&info), None);
    let few = CompactionPolicy {
        max_segments: 1,
        ..lenient.clone()
    };
    assert!(few.wants(&info).unwrap().contains("segments"));
    let dead = CompactionPolicy {
        max_dead_ratio: 0.01,
        ..lenient
    };
    assert!(dead.wants(&info).unwrap().contains("dead"));
}

#[test]
fn a_filtered_scan_of_a_set_reaches_foreign_records() {
    let work = TempDir::new("set_filtered");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let set = SegmentSet::open(&dir).unwrap();
    let books: BookSet = ["id:4"].into_iter().collect();
    let hits = set
        .scan(
            &Random(7).unit(DIM),
            &ScanRequest {
                top_k: 100,
                books: Some(&books),
                threads: 1,
                window_penalty: 0.0,
            },
            &CancellationToken::new(),
        )
        .unwrap();
    let keys: BTreeSet<ChunkKey> = hits.iter().map(|hit| hit.key).collect();
    // id:4 holds key 6 through a foreign record into the base, and key 8 as a slot.
    assert_eq!(keys, BTreeSet::from([key(6), key(8)]));
    assert!(hits.iter().all(|hit| &*hit.records[0].book == "id:4"));
}

/// A set scanned for several queries at once gives each query the hits a scan of its own
/// gives it — across a base and a delta, foreign records and tombstones, with and without a
/// filter.
#[test]
fn a_set_scans_several_queries_in_one_pass_as_one_by_one() {
    let work = TempDir::new("set_scan_many");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let set = SegmentSet::open(&dir).unwrap();
    let queries: Vec<Vec<f32>> = (0..5).map(|seed| Random(40 + seed).unit(DIM)).collect();
    let views: Vec<&[f32]> = queries.iter().map(Vec::as_slice).collect();
    let books: BookSet = ["id:4", "id:1"].into_iter().collect();
    for books in [None, Some(&books)] {
        for (top_k, threads) in [(3, 1), (100, 2)] {
            let request = ScanRequest {
                top_k,
                books,
                threads,
                window_penalty: 0.0,
            };
            let many = set
                .scan_many(&views, &request, &CancellationToken::new())
                .unwrap();
            assert_eq!(many.len(), queries.len());
            for (query, hits) in views.iter().zip(&many) {
                assert_eq!(
                    hits,
                    &set.scan(query, &request, &CancellationToken::new())
                        .unwrap(),
                    "{books:?}, k {top_k}"
                );
            }
        }
    }
}

/// Which slots of a generation are live is the set's to say: a tombstoned one is not, nor
/// one past a segment's end or in no segment. A scan weighs, besides the books it admits,
/// the live slots it is handed — at the score a full scan gives them — and passes over the
/// dead ones.
#[test]
fn a_set_weighs_the_live_slots_it_is_handed_besides_the_books_it_admits() {
    let work = TempDir::new("set_scan_with");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.segments().len(), 2);
    let slot_of = |seg: u16, wanted: u64| -> SlotRef {
        let segment = &set.segments()[seg as usize];
        let slot = (0..segment.slot_count())
            .find(|slot| segment.key(*slot) == key(wanted))
            .expect("the segment holds the key");
        SlotRef {
            seg,
            slot,
            key: key(wanted),
        }
    };
    // Key 3 was tombstoned by the delta; key 1 is live in the base, key 8 in the delta.
    let (gone, one, eight) = (slot_of(0, 3), slot_of(0, 1), slot_of(1, 8));
    assert!(!set.is_live(gone.seg, gone.slot));
    assert!(set.is_live(one.seg, one.slot) && set.is_live(eight.seg, eight.slot));
    assert!(!set.is_live(0, set.segments()[0].slot_count()));
    assert!(!set.is_live(2, 0));

    let query = Random(11).unit(DIM);
    let scan = |books: Option<&BookSet>, also: &[SlotRef]| {
        set.scan_with(
            &query,
            &ScanRequest {
                top_k: 100,
                books,
                threads: 1,
                window_penalty: 0.0,
            },
            also,
            &CancellationToken::new(),
        )
        .unwrap()
    };
    let everything = scan(None, &[]);
    let books: BookSet = ["id:3"].into_iter().collect();
    let filtered = scan(Some(&books), &[]);
    let merged = scan(Some(&books), &[gone, one]);
    assert_eq!(
        merged
            .iter()
            .filter(|hit| hit.key != key(1))
            .cloned()
            .collect::<Vec<_>>(),
        filtered,
        "the admitted books' hits are as the filtered scan's, and the tombstoned key is not one"
    );
    let weighed = merged.iter().find(|hit| hit.key == key(1)).unwrap();
    let full = everything.iter().find(|hit| hit.key == key(1)).unwrap();
    assert_eq!(weighed.score.to_bits(), full.score.to_bits());
    assert_eq!(weighed.records, full.records);
    assert_eq!(
        scan(Some(&books), &[]),
        set.scan(
            &query,
            &ScanRequest {
                top_k: 100,
                books: Some(&books),
                threads: 1,
                window_penalty: 0.0
            },
            &CancellationToken::new()
        )
        .unwrap()
    );
}

/// A book's slots are its records as `book_occurrences` lists them, each with a live slot
/// that holds its key — in the base, in a delta, or through a foreign record's link — and
/// a key the delta tombstoned is in none of them.
#[test]
fn a_book_s_slots_are_its_records_each_on_a_live_slot_of_its_key() {
    let work = TempDir::new("set_book_slots");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let set = SegmentSet::open(&dir).unwrap();

    for name in ["id:1", "id:2", "id:3", "id:4", "id:none"] {
        let slots = set.book_slots(name);
        let mut records = Vec::new();
        set.book_occurrences(name, &mut records);
        assert_eq!(slots.len(), records.len(), "{name}");
        for (stored, (key, record)) in slots.iter().zip(&records) {
            assert_eq!(
                (stored.slot.key, stored.hint, stored.window, stored.anchor),
                (*key, record.hint, record.window, record.anchor),
                "{name}"
            );
            assert!(set.is_live(stored.slot.seg, stored.slot.slot), "{name}");
            let segment = &set.segments()[stored.slot.seg as usize];
            assert!(segment.key(stored.slot.slot).same_text(*key), "{name}");
        }
        let keys: BTreeSet<u64> = v30()
            .books
            .get(name)
            .map(|lines| lines.values().copied().collect())
            .unwrap_or_default();
        let held: BTreeSet<ChunkKey> = slots.iter().map(|stored| stored.slot.key).collect();
        assert_eq!(
            held,
            keys.into_iter().map(key).collect::<BTreeSet<_>>(),
            "{name} holds the keys v30 gives it"
        );
    }

    // id:4 is new in the delta: key 6 through a foreign record linked into the base, key 8
    // on a slot the delta ships.
    let four: Vec<(ChunkKey, u16, u32)> = set
        .book_slots("id:4")
        .iter()
        .map(|stored| (stored.slot.key, stored.slot.seg, stored.hint))
        .collect();
    assert_eq!(four, vec![(key(6), 0, 0), (key(8), 1, 1)]);
}

/// A live slot decodes to the vector its key was built from, within the codec's rounding;
/// a tombstoned slot, a slot holding another key and a slot past a segment's end decode to
/// nothing and leave the output as it was.
#[test]
fn a_live_slot_decodes_to_its_key_s_vector_and_a_dead_one_to_nothing() {
    let work = TempDir::new("set_decode");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let set = SegmentSet::open(&dir).unwrap();

    let mut out = vec![0.0f32; DIM];
    for name in ["id:1", "id:2", "id:3", "id:4"] {
        for stored in set.book_slots(name) {
            assert!(set.decode_slot(&stored.slot, &mut out));
            let expected = (0..)
                .map(key)
                .take(64)
                .position(|candidate| candidate == stored.slot.key)
                .map(|n| vector_of(n as u64))
                .expect("a key of the fixture");
            let cosine: f32 = out.iter().zip(&expected).map(|(a, b)| a * b).sum::<f32>()
                / out.iter().map(|a| a * a).sum::<f32>().sqrt();
            assert!(cosine > 0.999, "{name}: cosine {cosine}");
        }
    }

    let segment = &set.segments()[0];
    let gone = (0..segment.slot_count())
        .find(|slot| segment.key(*slot) == key(3))
        .unwrap();
    let live = (0..segment.slot_count())
        .find(|slot| segment.key(*slot) == key(1))
        .unwrap();
    let marker = vec![7.0f32; DIM];
    for slot in [
        SlotRef {
            seg: 0,
            slot: gone,
            key: key(3),
        },
        SlotRef {
            seg: 0,
            slot: live,
            key: key(2),
        },
        SlotRef {
            seg: 0,
            slot: segment.slot_count(),
            key: key(1),
        },
        SlotRef {
            seg: 9,
            slot: 0,
            key: key(1),
        },
    ] {
        out.clone_from(&marker);
        assert!(!set.decode_slot(&slot, &mut out), "{slot:?}");
        assert_eq!(out, marker, "{slot:?}");
    }
}

/// Scoring given slots gives each the score a full scan gives it, bit for bit, for every
/// query, in the order the slots were given; a dead, mislabelled or missing slot scores
/// nothing, and a slot given twice scores the same both times.
#[test]
fn scored_slots_are_scored_as_a_full_scan_scores_them() {
    let work = TempDir::new("set_score_slots");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let set = SegmentSet::open(&dir).unwrap();

    let queries: Vec<Vec<f32>> = (0..3).map(|seed| Random(60 + seed).unit(DIM)).collect();
    let views: Vec<&[f32]> = queries.iter().map(Vec::as_slice).collect();
    let mut slots: Vec<SlotRef> = ["id:2", "id:4", "id:1", "id:3"]
        .iter()
        .flat_map(|name| set.book_slots(name))
        .map(|stored| stored.slot)
        .collect();
    // Keys several books hold come once per book; a key is scored once.
    let mut seen = BTreeSet::new();
    slots.retain(|slot| seen.insert(slot.key));
    let live = slots.len();
    let base = &set.segments()[0];
    let gone = (0..base.slot_count())
        .find(|slot| base.key(*slot) == key(3))
        .unwrap();
    slots.extend([
        SlotRef {
            seg: 0,
            slot: gone,
            key: key(3),
        },
        SlotRef {
            seg: slots[0].seg,
            slot: slots[0].slot,
            key: key(999),
        },
        SlotRef {
            seg: 5,
            slot: 0,
            key: key(1),
        },
        slots[1],
    ]);

    for window_penalty in [0.0, 0.04] {
        let rows = set
            .score_slots_many(&views, &slots, window_penalty, &CancellationToken::new())
            .unwrap();
        assert_eq!(rows.len(), queries.len());
        for (query, row) in views.iter().zip(&rows) {
            assert_eq!(row.len(), slots.len());
            let full: BTreeMap<(u16, u32), u32> = set
                .scan(
                    query,
                    &ScanRequest {
                        top_k: 100_000,
                        books: None,
                        threads: 2,
                        window_penalty,
                    },
                    &CancellationToken::new(),
                )
                .unwrap()
                .into_iter()
                .map(|hit| ((hit.seg, hit.slot), hit.score.to_bits()))
                .collect();
            for (slot, score) in slots[..live].iter().zip(row) {
                assert_eq!(
                    score.map(f32::to_bits),
                    full.get(&(slot.seg, slot.slot)).copied(),
                    "{slot:?}"
                );
                assert!(score.is_some());
            }
            assert_eq!(&row[live..live + 3], &[None, None, None]);
            assert_eq!(row[live + 3].map(f32::to_bits), row[1].map(f32::to_bits));
            assert!(row[1].is_some());
        }
    }

    let cancelled = CancellationToken::new();
    cancelled.cancel();
    assert!(matches!(
        set.score_slots_many(&views, &slots, 0.0, &cancelled),
        Err(VectorStoreError::Cancelled)
    ));
}

#[test]
fn only_the_full_scan_s_winning_copy_of_a_key_scores() {
    let work = TempDir::new("set_score_duplicate_slots");
    let dir = work.join("vectors");
    let path = work.join("base.oxv");
    let key = key(1);
    let positive = vector_of(1);
    let negative: Vec<f32> = positive.iter().map(|value| -*value).collect();
    let books = [
        TestBook {
            name: "a".into(),
            primary: vec![(key, 0, positive.clone())],
            windows: vec![1],
            ..TestBook::default()
        },
        TestBook {
            name: "b".into(),
            primary: vec![(key, 0, negative.clone())],
            ..TestBook::default()
        },
        TestBook {
            name: "c".into(),
            primary: vec![(key, 0, positive.clone())],
            ..TestBook::default()
        },
    ];
    let mut base = spec(PackageKind::Base, 0, 29);
    base.identity_digest = identity().identity_digest();
    let written = write_segment(&path, base, codec(), &books, &[]);
    let manifest = ReleaseManifest::for_segment(
        &written,
        &identity(),
        codec().params_sha256(),
        test_provenance(),
        "2026-10-02T00:00:00Z".into(),
    );
    install(&dir, &(path, manifest.to_json())).unwrap();
    let set = SegmentSet::open(&dir).unwrap();
    let slots = ["a", "b", "c"].map(|name| set.book_slots(name)[0].slot);
    let queries = [positive.as_slice(), negative.as_slice()];
    let cancel = CancellationToken::new();

    let missing = SlotRef {
        slot: u32::MAX,
        ..slots[0]
    };
    let requested = [slots[0], slots[1], slots[2], missing, slots[0]];
    let selected = set
        .score_selected_slots_many(&queries, &requested, &cancel)
        .unwrap();
    for (query, row) in queries.into_iter().zip(selected) {
        for (position, book) in ["a", "b", "c"].into_iter().enumerate() {
            let books = [book.to_owned()].into_iter().collect();
            let hits = set
                .scan(
                    query,
                    &ScanRequest {
                        top_k: 1,
                        books: Some(&books),
                        threads: 1,
                        window_penalty: 0.0,
                    },
                    &cancel,
                )
                .unwrap();
            assert_eq!(
                row[position].map(f32::to_bits),
                Some(hits[0].score.to_bits())
            );
        }
        assert_eq!(row[3], None);
        assert_eq!(row[4].map(f32::to_bits), row[0].map(f32::to_bits));
    }

    for (window_penalty, winners) in [(0.0, [0, 1]), (0.04, [2, 1])] {
        let full = queries.map(|query| {
            let hits = set
                .scan(
                    query,
                    &ScanRequest {
                        top_k: slots.len(),
                        books: None,
                        threads: 1,
                        window_penalty,
                    },
                    &cancel,
                )
                .unwrap();
            assert_eq!(hits.len(), 1);
            (hits[0].slot, hits[0].score.to_bits())
        });
        assert_eq!(full.map(|hit| hit.0), winners);
        for requested in [
            &[slots[2]][..],
            &[slots[0]][..],
            &[slots[1]][..],
            &[slots[2], slots[1], slots[0], slots[2]][..],
        ] {
            let rows = set
                .score_slots_many(&queries, requested, window_penalty, &cancel)
                .unwrap();
            for ((winner, expected), row) in full.into_iter().zip(rows) {
                assert_eq!(
                    row.into_iter()
                        .map(|score| score.map(f32::to_bits))
                        .collect::<Vec<_>>(),
                    requested
                        .iter()
                        .map(|slot| (slot.slot == winner).then_some(expected))
                        .collect::<Vec<_>>(),
                    "penalty {window_penalty}, winner {winner}, requested {requested:?}"
                );
            }
        }
    }
}

/// v30 and one more line, a new key: what installs after v30 in the tests below.
fn v31() -> Library {
    let mut v31 = v30();
    v31.version = 31;
    v31.books.get_mut("id:3").unwrap().insert(5, 31);
    v31
}

/// How a pointer file can stop reading: bytes that are no pointer, and — as the review
/// broke it — a directory where the file should be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Broken {
    Garbage,
    Directory,
}

fn break_current(dir: &Path, how: Broken) {
    let current = dir.join(CURRENT);
    match std::fs::symlink_metadata(&current) {
        Ok(metadata) if metadata.is_dir() => std::fs::remove_dir_all(&current).unwrap(),
        Ok(_) => std::fs::remove_file(&current).unwrap(),
        Err(_) => {}
    }
    match how {
        Broken::Garbage => std::fs::write(&current, b"damaged").unwrap(),
        Broken::Directory => std::fs::create_dir(&current).unwrap(),
    }
}

/// `PREVIOUS` and every file of every generation, by path: what "as it was" holds a set to.
fn on_disk(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name == PREVIOUS {
            files.insert(name, std::fs::read(entry.path()).unwrap());
        } else if name.starts_with("gen-") {
            for file in std::fs::read_dir(entry.path()).unwrap().flatten() {
                let path = format!("{name}/{}", file.file_name().to_string_lossy());
                files.insert(path, std::fs::read(file.path()).unwrap());
            }
        }
    }
    files
}

fn previous_generation(dir: &Path) -> u64 {
    files::read_pointer(dir, PREVIOUS)
        .unwrap()
        .expect("a PREVIOUS")
        .generation
}

/// The review's sequence: two generations, `CURRENT` broken, the set answering from
/// `PREVIOUS` — and then an install. Numbered from an unreadable `CURRENT` as from nothing,
/// it removed the generation `PREVIOUS` names to write its own there, and copied the broken
/// `CURRENT` over `PREVIOUS` (or failed on the directory); the fallback was gone either way.
#[test]
fn an_install_over_a_broken_current_keeps_the_generation_previous_names() {
    for how in [Broken::Garbage, Broken::Directory] {
        let work = TempDir::new("set_broken_install");
        let dir = work.join("vectors");
        install(&dir, &release(&work, &v29(), None)).unwrap();
        install(&dir, &release(&work, &v30(), None)).unwrap();
        break_current(&dir, how);
        let fallback = SegmentSet::open(&dir).unwrap();
        assert_eq!(
            (fallback.generation(), fallback.info().library_version),
            (1, 29),
            "{how:?}"
        );
        assert!(fallback.info().recovered_from_previous, "{how:?}");
        let answers = everything(&fallback, 8);
        drop(fallback);

        let report = install(&dir, &release(&work, &v31(), None)).unwrap();
        assert_eq!(
            report.generation, 3,
            "{how:?}: past both generations on disk"
        );
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(
            (set.generation(), set.info().library_version),
            (3, 31),
            "{how:?}"
        );
        assert!(!set.info().recovered_from_previous, "{how:?}");
        drop(set);
        assert_eq!(
            previous_generation(&dir),
            1,
            "{how:?}: PREVIOUS names the generation that opened"
        );

        // And that generation is the fallback it was.
        break_current(&dir, how);
        let fallback = SegmentSet::open(&dir).unwrap();
        assert_eq!(fallback.generation(), 1, "{how:?}");
        assert_eq!(everything(&fallback, 8), answers, "{how:?}");
    }
}

/// Every way an install can fail — refused, cancelled, cut off at any step — over a
/// `CURRENT` that does not read leaves the set as it found it: the same fallback with the
/// same answers, and `PREVIOUS` and every generation's files byte for byte.
#[test]
fn a_failed_install_over_a_broken_current_leaves_the_set_as_it_was() {
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Failure {
        Refused,
        Cancelled,
        Crash(Step),
    }
    let failures = [
        Failure::Refused,
        Failure::Cancelled,
        Failure::Crash(Step::Staged),
        Failure::Crash(Step::Moved),
        Failure::Crash(Step::GenerationWritten),
        Failure::Crash(Step::PreviousWritten),
        Failure::Crash(Step::CurrentFlipped),
    ];
    for how in [Broken::Garbage, Broken::Directory] {
        for failure in failures {
            let work = TempDir::new("set_broken_failure");
            let dir = work.join("vectors");
            install(&dir, &release(&work, &v29(), None)).unwrap();
            install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
            break_current(&dir, how);
            let answers = everything(&SegmentSet::open(&dir).unwrap(), 9);
            let before = on_disk(&dir);

            let (path, json) = release(&work, &v31(), None);
            let mut expect = expectation();
            let cancel = CancellationToken::new();
            match failure {
                Failure::Refused => expect.published_manifest_sha256 = Some("0".repeat(64)),
                Failure::Cancelled => cancel.cancel(),
                Failure::Crash(step) => CRASH_AT.with(|crash| crash.set(Some(step))),
            }
            let result = install_package(
                &dir,
                &InstallSource {
                    segment: &path,
                    manifest_json: &json,
                },
                &expect,
                &cancel,
            );
            CRASH_AT.with(|crash| crash.set(None));
            assert!(result.is_err(), "{how:?} {failure:?}: {result:?}");

            let set = SegmentSet::open(&dir)
                .unwrap_or_else(|error| panic!("{how:?} {failure:?}: the set must open: {error}"));
            if failure == Failure::Crash(Step::CurrentFlipped) {
                // The flip is the install: the new generation, with the old fallback behind.
                assert_eq!((set.generation(), set.info().library_version), (3, 31));
                drop(set);
                assert_eq!(previous_generation(&dir), 1, "{how:?}");
                break_current(&dir, how);
                let set = SegmentSet::open(&dir).unwrap();
                assert_eq!(set.generation(), 1, "{how:?}");
                assert_eq!(everything(&set, 9), answers, "{how:?}");
                continue;
            }
            assert_eq!(set.generation(), 1, "{how:?} {failure:?}");
            assert!(set.info().recovered_from_previous, "{how:?} {failure:?}");
            assert_eq!(everything(&set, 9), answers, "{how:?} {failure:?}");
            drop(set);
            let after = on_disk(&dir);
            for (file, bytes) in &before {
                assert_eq!(
                    after.get(file),
                    Some(bytes),
                    "{how:?} {failure:?}: {file} changed"
                );
            }
        }
    }
}

/// A generation only an unreadable pointer could name — or one a crash left where no
/// collection could prove it dead — is never written into: the next is numbered past them
/// all.
#[test]
fn a_new_generation_is_numbered_past_every_generation_on_disk() {
    let work = TempDir::new("set_numbering");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let stray = dir.join(files::generation_dir(9));
    std::fs::create_dir(&stray).unwrap();
    std::fs::write(stray.join("set.json"), b"what a crash left").unwrap();
    break_current(&dir, Broken::Garbage);

    let report = install(&dir, &release(&work, &v31(), None)).unwrap();
    assert_eq!(report.generation, 10);
    assert_eq!(previous_generation(&dir), 1);
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!((set.generation(), set.info().library_version), (10, 31));
}

/// `CURRENT` names a generation that does not open, and the set answers from `PREVIOUS`'s.
/// An install or a compaction builds on that one; it must neither take the number of the one
/// `CURRENT` names — removing it while it is named — nor move `PREVIOUS` off the one that
/// opens.
#[test]
fn work_on_a_fallback_never_reuses_the_generation_current_names() {
    for compaction in [false, true] {
        let work = TempDir::new("set_fallback_work");
        let dir = work.join("vectors");
        install(&dir, &release(&work, &v29(), None)).unwrap();
        let delta = release(&work, &v30(), Some(&v29()));
        install(&dir, &delta).unwrap();
        let named = dir.join(files::generation_dir(2));
        let del = std::fs::read_dir(&named)
            .unwrap()
            .flatten()
            .find(|entry| entry.file_name().to_string_lossy().ends_with(".del"))
            .unwrap()
            .path();
        let mut bytes = std::fs::read(&del).unwrap();
        bytes[20] ^= 1;
        std::fs::write(&del, bytes).unwrap();
        let fallback = SegmentSet::open(&dir).unwrap();
        assert!(fallback.info().recovered_from_previous);
        assert_eq!(fallback.generation(), 1);
        drop(fallback);
        let current_names: BTreeMap<String, Vec<u8>> = on_disk(&dir)
            .into_iter()
            .filter(|(file, _)| file.starts_with("gen-000002/"))
            .collect();

        let work_once = || {
            if compaction {
                compact(
                    &dir,
                    &CompactionPolicy {
                        force: true,
                        ..CompactionPolicy::default()
                    },
                    None,
                    &CancellationToken::new(),
                )
                .map(|report| report.generation)
            } else {
                install(&dir, &delta).map(|report| report.generation)
            }
        };

        // Cut off once its generation is written: what CURRENT names is untouched.
        CRASH_AT.with(|crash| crash.set(Some(Step::GenerationWritten)));
        let crashed = work_once();
        CRASH_AT.with(|crash| crash.set(None));
        assert!(crashed.is_err(), "compaction {compaction}: {crashed:?}");
        let after = on_disk(&dir);
        for (file, bytes) in &current_names {
            assert_eq!(
                after.get(file),
                Some(bytes),
                "compaction {compaction}: {file}"
            );
        }
        assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 1);

        // And done: past it, with PREVIOUS still on the generation it was built from — v29,
        // which a compaction merges as it is and the delta takes to v30.
        assert_eq!(work_once().unwrap(), 3, "compaction {compaction}");
        assert_eq!(previous_generation(&dir), 1, "compaction {compaction}");
        let set = SegmentSet::open(&dir).unwrap();
        let version = if compaction { 29 } else { 30 };
        assert_eq!((set.generation(), set.info().library_version), (3, version));
        assert!(!set.info().recovered_from_previous);
    }
}

/// With `CURRENT` unreadable the set is `PREVIOUS`'s generation, to `open` and to `info`
/// alike; a delta from that generation's version applies to it.
#[test]
fn a_delta_over_an_unreadable_current_applies_to_the_generation_that_opens() {
    let work = TempDir::new("set_broken_delta");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let delta = release(&work, &v30(), Some(&v29()));
    install(&dir, &delta).unwrap();
    break_current(&dir, Broken::Garbage);
    assert_eq!(info(&dir).unwrap().unwrap().library_version, 29);

    let report = install(&dir, &delta).unwrap();
    assert!(!report.already_applied);
    assert_eq!((report.generation, report.library_version), (3, 30));
    assert_eq!(previous_generation(&dir), 1);
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!((set.generation(), set.info().library_version), (3, 30));
}

/// What `work` did to make its writes durable, in order.
fn journal_of(work: impl FnOnce()) -> Vec<files::Durable> {
    files::JOURNAL.with(|journal| journal.borrow_mut().clear());
    work();
    files::JOURNAL.with(|journal| journal.borrow_mut().drain(..).collect())
}

/// The order one publish into `dir` must show: the segment's bytes flushed where they are,
/// then renamed into `segments/`; the new generation's `set.json` renamed in; `CURRENT`
/// renamed last. And on Unix, where a directory can be flushed, `segments/` flushed after the
/// segment lands, the set's directory — the generation's own entry — after the generation is
/// written, and again after the flip, all before what follows; on Windows, which flushes no
/// directory and keeps a rename's order itself, no directory flush is claimed at all.
fn assert_published_in_order(steps: &[files::Durable], dir: &Path, what: &str) {
    use files::Durable;
    let renamed_to = |to: &Path| {
        steps
            .iter()
            .position(|step| matches!(step, Durable::Renamed(_, path) if path == to))
    };
    let flip =
        renamed_to(&dir.join(CURRENT)).unwrap_or_else(|| panic!("{what}: no flip in {steps:#?}"));
    let segments = dir.join(SEGMENTS_DIR);
    let placed = steps
        .iter()
        .position(|step| {
            matches!(step, Durable::Renamed(_, path)
                if path.parent() == Some(segments.as_path())
                    && path.extension().is_some_and(|extension| extension == "oxv"))
        })
        .unwrap_or_else(|| panic!("{what}: no segment placed in {steps:#?}"));
    let Durable::Renamed(source, _) = &steps[placed] else {
        unreachable!("a placement is a rename")
    };
    assert!(
        steps[..placed].contains(&Durable::File(source.clone())),
        "{what}: the segment's bytes are flushed where they are before they are renamed into \
         place: {steps:#?}"
    );
    let generation = steps[..flip]
        .iter()
        .rposition(|step| {
            matches!(step, Durable::Renamed(_, path)
                if path.file_name().is_some_and(|name| name == files::SET_FILE))
        })
        .unwrap_or_else(|| panic!("{what}: no generation written in {steps:#?}"));
    assert!(placed < generation, "{what}: {steps:#?}");
    if cfg!(unix) {
        assert!(
            steps[placed..flip].contains(&Durable::Dir(segments.clone())),
            "{what}: segments/ is flushed after the segment lands and before the flip: {steps:#?}"
        );
        assert!(
            steps[generation..flip].contains(&Durable::Dir(dir.to_path_buf())),
            "{what}: the set's directory — the new generation's entry — is flushed before the \
             flip: {steps:#?}"
        );
        assert_eq!(
            steps.get(flip + 1),
            Some(&Durable::Dir(dir.to_path_buf())),
            "{what}: and so is the flip"
        );
    } else {
        assert!(
            !steps.iter().any(|step| matches!(step, Durable::Dir(_))),
            "{what}: no directory flush is claimed where none happens: {steps:#?}"
        );
    }
}

/// Every publish writes, flushes the file, renames it into place and flushes the directory,
/// and only then flips the pointer that names it: a base copied in, a delta taken from
/// `incoming/` — a file the set did not write, so not yet flushed — and a compaction.
#[test]
fn every_publish_is_flushed_before_the_flip_that_names_it() {
    let work = TempDir::new("set_durable");
    let dir = work.join("vectors");
    let steps = journal_of(|| {
        install(&dir, &release(&work, &v29(), None)).unwrap();
    });
    assert_published_in_order(&steps, &dir, "a base, copied");
    let flushed = journal_of(|| files::sync_set_dir(&dir).unwrap());
    match cfg!(unix) {
        true => assert_eq!(flushed, [files::Durable::Dir(dir.clone())]),
        false => assert_eq!(flushed, []),
    }

    let (path, json) = release(&work, &v30(), Some(&v29()));
    std::fs::create_dir_all(incoming_dir(&dir)).unwrap();
    let incoming = incoming_dir(&dir).join("download.oxv");
    std::fs::copy(&path, &incoming).unwrap();
    let steps = journal_of(|| {
        install(&dir, &(incoming, json)).unwrap();
    });
    assert_published_in_order(&steps, &dir, "a delta, taken from incoming/");

    let steps = journal_of(|| {
        compact(
            &dir,
            &CompactionPolicy {
                force: true,
                ..CompactionPolicy::default()
            },
            None,
            &CancellationToken::new(),
        )
        .unwrap();
    });
    assert_published_in_order(&steps, &dir, "a compaction");
}

fn damage_last_byte(path: &Path) -> Vec<u8> {
    let mut bytes = std::fs::read(path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(path, &bytes).unwrap();
    bytes
}

fn is_corrupt<T>(result: Result<T, SemanticSearchError>) -> bool {
    matches!(
        result,
        Err(SemanticSearchError::VectorStore(
            VectorStoreError::Corrupted { .. }
        ))
    )
}

/// The review's sequence: a scrub condemns a damaged segment, and installing the release
/// again — the repair the verdict asks for — succeeded while the verdict, written for the old
/// bytes, stayed and refused the new ones. Open, info and scrub agree before the repair and
/// after it.
#[test]
fn a_reinstall_clears_the_verdict_on_the_bytes_it_replaced() {
    let work = TempDir::new("set_verdict");
    let dir = work.join("vectors");
    let base = release(&work, &v29(), None);
    install(&dir, &base).unwrap();
    let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
    let segment = dir.join(format!("segments/{id}.oxv"));
    let damaged = damage_last_byte(&segment);
    assert!(is_corrupt(scrub(&dir, &CancellationToken::new())));

    // The verdict names the bytes it condemned.
    let marker = dir.join(format!("segments/{id}.corrupt"));
    let verdict: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&marker).unwrap()).expect("a verdict is JSON");
    assert_eq!(verdict["sha256"], files::sha256_hex(&damaged));

    // Nothing opens, and open, info and scrub all say so.
    assert!(is_corrupt(SegmentSet::open(&dir)));
    assert!(is_corrupt(info(&dir)));
    assert!(is_corrupt(scrub(&dir, &CancellationToken::new())));

    // The repair: the same release again.
    install(&dir, &base).unwrap();
    assert!(
        !marker.exists(),
        "the verdict was on bytes the file no longer holds"
    );
    let manifest: ReleaseManifest = serde_json::from_str(&base.1).unwrap();
    assert_eq!(
        files::sha256_hex(&std::fs::read(&segment).unwrap()),
        manifest.segment.sha256
    );
    let generation = SegmentSet::open(&dir).unwrap().generation();
    let described = info(&dir).unwrap().unwrap();
    assert_eq!(described.generation, generation);
    assert!(!described.recovered_from_previous);
    assert_eq!(
        scrub(&dir, &CancellationToken::new()).unwrap().generation,
        generation
    );
}

/// A verdict on a delta condemns the generation that holds it, and every reader falls back
/// alike: open and info to `PREVIOUS`'s generation, and a scrub checks that one. The delta
/// installed again clears it.
#[test]
fn a_condemned_generation_falls_back_alike_for_open_info_and_scrub() {
    let work = TempDir::new("set_verdict_fallback");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let delta = release(&work, &v30(), Some(&v29()));
    install(&dir, &delta).unwrap();
    let id = info(&dir).unwrap().unwrap().segments[1].id.clone();
    damage_last_byte(&dir.join(format!("segments/{id}.oxv")));
    assert!(is_corrupt(scrub(&dir, &CancellationToken::new())));
    assert!(dir.join(format!("segments/{id}.corrupt")).exists());

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 1);
    assert!(set.info().recovered_from_previous);
    drop(set);
    let described = info(&dir).unwrap().unwrap();
    assert_eq!(
        (described.generation, described.recovered_from_previous),
        (1, true)
    );
    assert_eq!(
        scrub(&dir, &CancellationToken::new()).unwrap().generation,
        1
    );

    // The set stands at v29 for every reader, and the delta applies there again.
    let report = install(&dir, &delta).unwrap();
    assert_eq!((report.generation, report.library_version), (3, 30));
    assert!(!dir.join(format!("segments/{id}.corrupt")).exists());
    assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 3);
    assert_eq!(info(&dir).unwrap().unwrap().generation, 3);
    assert_eq!(
        scrub(&dir, &CancellationToken::new()).unwrap().generation,
        3
    );
}

/// A scrub that read a damaged file while an install replaced it would leave a verdict on
/// bytes the file no longer holds; it withdraws it, so the install's bytes are never
/// condemned. One on the bytes the file holds stands — damaged bytes, which no generation
/// names — and so does a marker that names no bytes, as every marker before verdicts did. One
/// on exactly the bytes the generation names condemns nothing: those are the bytes it serves.
#[test]
fn a_verdict_stands_only_on_the_bytes_the_file_holds() {
    let work = TempDir::new("set_verdict_race");
    let dir = work.join("vectors");
    let base = release(&work, &v29(), None);
    install(&dir, &base).unwrap();
    let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
    let file = dir.join(format!("segments/{id}.oxv"));
    let marker = dir.join(format!("segments/{id}.corrupt"));

    assert!(!files::condemn(
        &dir,
        &id,
        &"0".repeat(64),
        "a block failed",
        &CancellationToken::new()
    )
    .unwrap());
    assert!(!marker.exists());
    SegmentSet::open(&dir).unwrap();

    let sound = std::fs::read(&file).unwrap();
    let damaged = damage_last_byte(&file);
    assert!(files::condemn(
        &dir,
        &id,
        &files::sha256_hex(&damaged),
        "a block failed",
        &CancellationToken::new()
    )
    .unwrap());
    assert!(is_corrupt(SegmentSet::open(&dir)));
    assert!(is_corrupt(info(&dir)));

    std::fs::write(&file, &sound).unwrap();
    assert!(files::condemn(
        &dir,
        &id,
        &files::sha256_hex(&sound),
        "a block failed",
        &CancellationToken::new()
    )
    .unwrap());
    SegmentSet::open(&dir).unwrap();

    std::fs::write(&marker, b"a block failed").unwrap();
    assert!(is_corrupt(SegmentSet::open(&dir)));
    assert!(is_corrupt(info(&dir)));
    install(&dir, &base).unwrap();
    assert!(!marker.exists());
    SegmentSet::open(&dir).unwrap();
}

/// v29's live index with key 2 of id:1 at `line` instead of line 1.
fn v29_with_key_2_at(line: u32) -> Fixed {
    let mut books: BTreeMap<String, Vec<(u32, u64)>> = v29()
        .books
        .iter()
        .map(|(book, lines)| {
            (
                book.clone(),
                lines
                    .iter()
                    .map(|(hint, k)| (*hint, key(*k).column_value()))
                    .collect(),
            )
        })
        .collect();
    for (ordinal, value) in books.get_mut("id:1").unwrap() {
        if *value == key(2).column_value() {
            *ordinal = line;
        }
    }
    Fixed { version: 29, books }
}

/// The review's sequence: two compactions that re-anchor key 2 differently are two
/// different segments. With an id over the keys alone they shared one file name, the second
/// replaced the first's file, and falling back to `PREVIOUS` served the second's records.
#[test]
fn two_compactions_that_differ_are_two_segments_and_previous_keeps_its_own() {
    let work = TempDir::new("set_compaction_ids");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let force = CompactionPolicy {
        force: true,
        ..CompactionPolicy::default()
    };
    compact(
        &dir,
        &force,
        Some(&v29_with_key_2_at(6)),
        &CancellationToken::new(),
    )
    .unwrap();
    let first = info(&dir).unwrap().unwrap().segments[0].clone();
    compact(
        &dir,
        &force,
        Some(&v29_with_key_2_at(8)),
        &CancellationToken::new(),
    )
    .unwrap();
    let second = info(&dir).unwrap().unwrap().segments[0].clone();
    assert_ne!(first.sha256, second.sha256);
    assert_ne!(first.id, second.id, "a segment id names its whole content");

    // PREVIOUS's segment is still the file it names, byte for byte, and answers as it did.
    let held = std::fs::read(dir.join(format!("segments/{}.oxv", first.id))).unwrap();
    assert_eq!(files::sha256_hex(&held), first.sha256);
    break_current(&dir, Broken::Garbage);
    let fallback = SegmentSet::open(&dir).unwrap();
    assert_eq!(fallback.generation(), 2);
    let records = &everything(&fallback, 4)[&key(2)].1;
    assert!(
        records.contains(&("id:1".to_string(), 6)),
        "the first compaction's records: {records:?}"
    );
}

/// The release `library` is, published again: embedded anew, so the same keys in the same
/// slots — the same segment id — and other bytes.
fn republished(dir: &TempDir, library: &Library, previous: Option<&Library>) -> (PathBuf, String) {
    release_embedded(dir, library, previous, 1)
}

fn manifest_of(release: &(PathBuf, String)) -> ReleaseManifest {
    serde_json::from_str(&release.1).unwrap()
}

/// A version that is installed, published again — embedded anew, or its hints anchored
/// anew — is the installed segment's id with other bytes. While a generation that opens
/// stands on the installed bytes it is refused as what it is, `SegmentIdTaken`, naming both,
/// and nothing changes. Once no generation that opens names them — two other bases later,
/// `PREVIOUS` included — it installs.
#[test]
fn a_republished_version_is_refused_while_its_installed_bytes_are_served() {
    let work = TempDir::new("set_republished");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let installed = info(&dir).unwrap().unwrap().segments[0].clone();
    let file = dir.join(format!("segments/{}.oxv", installed.id));
    let answers = everything(&SegmentSet::open(&dir).unwrap(), 13);
    let again = republished(&work, &v29(), None);
    let offered = manifest_of(&again);
    assert_eq!(offered.segment_id, installed.id, "one release, so one id");
    assert_ne!(offered.segment.sha256, installed.sha256);

    let refused = |result: Result<ApplyReport, SemanticSearchError>| match result {
        Err(SemanticSearchError::Artifact(ArtifactError::SegmentIdTaken {
            id,
            installed_sha256,
            offered_sha256,
        })) => assert_eq!(
            (id, installed_sha256, offered_sha256),
            (
                installed.id.clone(),
                installed.sha256.clone(),
                offered.segment.sha256.clone()
            )
        ),
        other => panic!("a version published again must be refused as one, got {other:?}"),
    };
    refused(install(&dir, &again));
    assert_eq!(
        files::sha256_hex(&std::fs::read(&file).unwrap()),
        installed.sha256
    );
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 1);
    assert_eq!(everything(&set, 13), answers);
    drop(set);

    // Another base: v29 is PREVIOUS's, which opens, so still refused.
    let mut v40 = v30();
    v40.version = 40;
    install(&dir, &release(&work, &v40, None)).unwrap();
    refused(install(&dir, &again));
    // One more, and nothing that opens names v29's bytes.
    let mut v41 = v40.clone();
    v41.version = 41;
    install(&dir, &release(&work, &v41, None)).unwrap();
    assert_eq!(install(&dir, &again).unwrap().library_version, 29);
    assert_eq!(
        files::sha256_hex(&std::fs::read(&file).unwrap()),
        offered.segment.sha256
    );
}

/// The review's scenario: a base damaged under a delta — scrubbed, so both generations are
/// condemned, or not yet, so both open on damaged bytes — and its version published again.
/// No generation that opens stands on the bytes the file holds, so the release installs as a
/// repair and the set opens on it. The generations that name the old bytes stay shut: those
/// bytes are gone, and they never open on the new ones.
#[test]
fn a_damaged_base_is_repaired_by_its_version_published_again() {
    for scrubbed in [true, false] {
        let work = TempDir::new("set_republished_repair");
        let dir = work.join("vectors");
        install(&dir, &release(&work, &v29(), None)).unwrap();
        install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
        let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
        let file = dir.join(format!("segments/{id}.oxv"));
        damage_last_byte(&file);
        if scrubbed {
            assert!(is_corrupt(scrub(&dir, &CancellationToken::new())));
            assert!(is_corrupt(SegmentSet::open(&dir)));
        }

        let again = republished(&work, &v29(), None);
        let report = install(&dir, &again).unwrap_or_else(|error| {
            panic!("scrubbed {scrubbed}: the repair must install: {error}")
        });
        assert_eq!((report.generation, report.library_version), (3, 29));
        assert_eq!(
            files::sha256_hex(&std::fs::read(&file).unwrap()),
            manifest_of(&again).segment.sha256
        );
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.generation(), 3, "scrubbed {scrubbed}");
        assert!(!set.info().recovered_from_previous);
        drop(set);
        assert_eq!(info(&dir).unwrap().unwrap().generation, 3);
        assert_eq!(
            scrub(&dir, &CancellationToken::new()).unwrap().generation,
            3
        );

        // PREVIOUS names the base's old bytes: it does not open on the new ones.
        assert_eq!(previous_generation(&dir), 2, "scrubbed {scrubbed}");
        break_current(&dir, Broken::Garbage);
        assert!(is_corrupt(SegmentSet::open(&dir)), "scrubbed {scrubbed}");
        assert!(is_corrupt(info(&dir)), "scrubbed {scrubbed}");
    }
}

/// A delta published again, offered to a set on a fallback: `CURRENT` names the generation
/// with the delta, which does not open, and `PREVIOUS` the base's, which does. Nothing that
/// opens stands on the delta's installed bytes, so the release applies to the generation
/// that opens, as any delta from its version would.
#[test]
fn a_republished_delta_applies_to_a_fallback() {
    let work = TempDir::new("set_republished_delta");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let delta = info(&dir).unwrap().unwrap().segments[1].clone();
    let del = std::fs::read_dir(dir.join(files::generation_dir(2)))
        .unwrap()
        .flatten()
        .find(|entry| entry.file_name().to_string_lossy().ends_with(".del"))
        .unwrap()
        .path();
    let mut bytes = std::fs::read(&del).unwrap();
    bytes[20] ^= 1;
    std::fs::write(&del, bytes).unwrap();
    assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 1);

    let again = republished(&work, &v30(), Some(&v29()));
    assert_eq!(manifest_of(&again).segment_id, delta.id);
    let report = install(&dir, &again).unwrap();
    assert_eq!((report.generation, report.library_version), (3, 30));
    assert_eq!(previous_generation(&dir), 1);
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!((set.generation(), set.info().library_version), (3, 30));
    assert_eq!(
        set.info().segments[1].sha256,
        manifest_of(&again).segment.sha256
    );
    drop(set);
    assert_eq!(
        files::sha256_hex(&std::fs::read(dir.join(format!("segments/{}.oxv", delta.id))).unwrap()),
        manifest_of(&again).segment.sha256
    );
}

/// Compacting a set that is one compacted segment already writes that segment again: the
/// same bytes, so the same id — and the file in place, mapped by a reader, is kept rather
/// than replaced.
#[test]
fn compacting_again_keeps_the_segment_file_in_place() {
    let work = TempDir::new("set_compact_again");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let force = CompactionPolicy {
        force: true,
        ..CompactionPolicy::default()
    };
    compact(&dir, &force, None, &CancellationToken::new()).unwrap();
    let compacted = info(&dir).unwrap().unwrap().segments[0].clone();
    let file = dir.join(format!("segments/{}.oxv", compacted.id));
    let reader = SegmentSet::open(&dir).unwrap();
    let before = everything(&reader, 11);
    #[cfg(unix)]
    let inode = std::os::unix::fs::MetadataExt::ino(&std::fs::metadata(&file).unwrap());

    let report = compact(&dir, &force, None, &CancellationToken::new()).unwrap();
    assert_eq!(report.generation, 3);
    let again = info(&dir).unwrap().unwrap().segments[0].clone();
    assert_eq!(
        (again.id.as_str(), again.sha256.as_str()),
        (compacted.id.as_str(), compacted.sha256.as_str())
    );
    assert_eq!(
        files::sha256_hex(&std::fs::read(&file).unwrap()),
        compacted.sha256
    );
    #[cfg(unix)]
    assert_eq!(
        std::os::unix::fs::MetadataExt::ino(&std::fs::metadata(&file).unwrap()),
        inode,
        "the file was kept, not replaced"
    );
    assert_eq!(everything(&reader, 11), before);
    drop(reader);
    assert_eq!(everything(&SegmentSet::open(&dir).unwrap(), 11), before);
}

/// A release manifest comes with a download, and its segment id names files — in staging/
/// and segments/ — before anything compares it with the segment's own. One that is not 32
/// lowercase hex digits is refused before it names any: `../../escape` wrote the segment's
/// copy outside the set.
#[test]
fn a_segment_id_that_is_not_one_names_no_file() {
    let work = TempDir::new("set_unsafe_id");
    let dir = work.join("vectors");
    let (path, json) = release(&work, &v29(), None);
    for id in [
        "../../escape",
        "../escape",
        "ABCDEF0123456789ABCDEF0123456789",
        "",
    ] {
        let mut manifest: ReleaseManifest = serde_json::from_str(&json).unwrap();
        manifest.segment_id = id.to_string();
        match install(&dir, &(path.clone(), manifest.to_json())) {
            Err(SemanticSearchError::Artifact(ArtifactError::UnsafePayloadName {
                name, ..
            })) => assert_eq!(name, id),
            other => panic!("{id:?} must be refused as a name, got {other:?}"),
        }
        assert!(!work.join("escape.oxv").exists(), "{id:?}");
        assert!(!dir.join("escape.oxv").exists(), "{id:?}");
    }
    install(&dir, &(path, json)).unwrap();
}

/// A generation's derived files are named by its segments' ids, in one directory: an id
/// twice would be two segments over one `.del`, and a file named for another segment — or
/// for no segment, outside the directory — another segment's bitmap. A generation that says
/// so is refused, and one being assembled takes no segment twice.
#[test]
fn a_generation_names_each_segment_once_and_each_file_by_its_segment() {
    let work = TempDir::new("set_names");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let pointer = files::read_pointer(&dir, CURRENT).unwrap().unwrap();
    let document = files::read_generation(&dir, &pointer).unwrap();
    assert_eq!(document.check(2), Ok(()));

    let mut twice = document.clone();
    twice.segments.push(twice.segments[1].clone());
    assert!(twice.check(2).unwrap_err().contains("twice"));
    let mut misnamed = document.clone();
    misnamed.segments[0].del.file = format!("{}.del", misnamed.segments[1].id);
    assert!(misnamed.check(2).is_err());
    let mut escaping = document.clone();
    escaping.segments[1].links.as_mut().unwrap().file = "../gen-000001/x.links".to_string();
    assert!(escaping.check(2).is_err());
    let mut not_an_id = document;
    not_an_id.segments[1].id = "../x".to_string();
    not_an_id.segments[1].file = files::segment_file("../x");
    assert!(not_an_id.check(2).is_err());

    let set = SegmentSet::open(&dir).unwrap();
    let mut generation = install::NewGeneration::from_set(&set);
    let entry = set.document().segments[1].clone();
    let segment = crate::semantic::oxv::reader::Segment::open(&dir.join(&entry.file)).unwrap();
    assert!(is_corrupt(generation.push(
        entry,
        &segment,
        set.segments(),
        &CancellationToken::new()
    )));
}

/// Compaction copies vectors byte for byte into a segment it checksums afresh: damage in a
/// source it never read whole would be written under CRCs that agree with it, past any scrub.
/// It reads every block of every source first, and one that fails is condemned as a scrub
/// condemns it; nothing is written.
#[test]
fn compaction_verifies_what_it_copies() {
    let work = TempDir::new("set_compact_damage");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
    let damaged = damage_last_byte(&dir.join(format!("segments/{id}.oxv")));
    SegmentSet::open(&dir).expect("opening reads no vector block");

    let result = compact(
        &dir,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        None,
        &CancellationToken::new(),
    );
    assert!(is_corrupt(result));
    let verdict: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(format!("segments/{id}.corrupt"))).unwrap())
            .unwrap();
    assert_eq!(verdict["sha256"], files::sha256_hex(&damaged));
    assert!(!dir.join(files::generation_dir(3)).exists());
    assert!(is_corrupt(SegmentSet::open(&dir)));
    assert!(is_corrupt(info(&dir)));
}

/// "A record is a book and a key", and its hint the first line that holds the key: a book
/// that holds one key twice in one segment — the format allows it — keeps the lower hint
/// when it is compacted, whatever order its records came in.
#[test]
fn compaction_keeps_the_first_line_of_a_key_a_book_holds_twice() {
    let work = TempDir::new("set_compact_twice");
    let dir = work.join("vectors");
    let mut book = TestBook::named("id:1");
    book.primary = vec![(key(1), 5, vector_of(1)), (key(2), 6, vector_of(2))];
    // Key 1 again, at a lower line of the same book.
    book.extras = vec![(2, 0)];
    let mut spec = spec(PackageKind::Base, 0, 29);
    spec.identity_digest = identity().identity_digest();
    let path = work.join("twice.oxv");
    let written = write_segment(&path, spec, codec(), &[book], &[]);
    let manifest = ReleaseManifest::for_segment(
        &written,
        &identity(),
        codec().params_sha256(),
        test_provenance(),
        "2026-10-02T00:00:00Z".to_string(),
    );
    install(&dir, &(path, manifest.to_json())).unwrap();

    compact(
        &dir,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        None,
        &CancellationToken::new(),
    )
    .unwrap();
    let hits = everything(&SegmentSet::open(&dir).unwrap(), 12);
    assert_eq!(hits[&key(1)].1, BTreeSet::from([("id:1".to_string(), 2)]));
}

/// `PREVIOUS` without `CURRENT` is no state a flip leaves — a crash between removing a
/// directory where `CURRENT` should be and writing the pointer is one way there — and what
/// `CURRENT` named cannot be known: no collection runs until a `CURRENT` is written again,
/// and then the generations neither pointer names go.
#[test]
fn garbage_waits_while_current_is_missing() {
    let work = TempDir::new("set_no_current");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let delta = info(&dir).unwrap().unwrap().segments[1].id.clone();
    std::fs::remove_file(dir.join(CURRENT)).unwrap();

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 1);
    assert!(set.info().recovered_from_previous);
    drop(set);
    assert!(dir.join(files::generation_dir(2)).exists());
    assert!(dir.join(format!("segments/{delta}.oxv")).exists());

    install(&dir, &release(&work, &v31(), None)).unwrap();
    assert_eq!(previous_generation(&dir), 1);
    assert!(!dir.join(files::generation_dir(2)).exists());
}

/// `release` left in `incoming/` as `name`, as a host's download is.
fn downloaded(dir: &Path, release: &(PathBuf, String), name: &str) -> (PathBuf, String) {
    std::fs::create_dir_all(incoming_dir(dir)).unwrap();
    let download = incoming_dir(dir).join(name);
    std::fs::copy(&release.0, &download).unwrap();
    (download, release.1.clone())
}

/// A download the host left in `incoming/` read-only installs. The set flushes it where it
/// lies before it takes it: on Unix a read-only handle flushes a file; Windows flushes only
/// through a handle that writes, so there a read-only download is copied instead, and left
/// where it was.
#[test]
fn a_read_only_download_in_incoming_installs() {
    let work = TempDir::new("set_read_only_download");
    let dir = work.join("vectors");
    let (download, json) = downloaded(&dir, &release(&work, &v29(), None), "download.oxv");
    let mut permissions = std::fs::metadata(&download).unwrap().permissions();
    permissions.set_readonly(true);
    std::fs::set_permissions(&download, permissions).unwrap();

    let report = install(&dir, &(download.clone(), json))
        .unwrap_or_else(|error| panic!("a read-only download must install: {error}"));
    assert_eq!(report.generation, 1);
    assert_eq!(SegmentSet::open(&dir).unwrap().info().slots_live, 7);
    assert_eq!(
        download.exists(),
        cfg!(windows),
        "taken, unless it had to be copied"
    );
    #[cfg(windows)]
    {
        // So that the test's directory can be removed.
        let mut permissions = std::fs::metadata(&download).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        std::fs::set_permissions(&download, permissions).unwrap();
    }
}

/// A download in `incoming/` is the host's until it is installed: an install that does not
/// happen — refused, cancelled, a segment that does not verify, a failure after the segment
/// was placed — leaves it where it was, byte for byte, for the host to retry or remove.
#[test]
fn a_download_that_does_not_install_stays_in_incoming() {
    let work = TempDir::new("set_download_kept");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let still_there = |download: &Path, bytes: &[u8], what: &str| {
        assert_eq!(
            std::fs::read(download).ok().as_deref(),
            Some(bytes),
            "{what}: the download is lost"
        );
    };

    // Refused: the installed version, published again.
    let (download, json) = downloaded(&dir, &republished(&work, &v29(), None), "again.oxv");
    let bytes = std::fs::read(&download).unwrap();
    assert!(matches!(
        install(&dir, &(download.clone(), json)),
        Err(SemanticSearchError::Artifact(
            ArtifactError::SegmentIdTaken { .. }
        ))
    ));
    still_there(&download, &bytes, "refused");

    // Cancelled.
    let (download, json) = downloaded(&dir, &release(&work, &v30(), Some(&v29())), "delta.oxv");
    let bytes = std::fs::read(&download).unwrap();
    let cancel = CancellationToken::new();
    cancel.cancel();
    let cancelled = install_package(
        &dir,
        &InstallSource {
            segment: &download,
            manifest_json: &json,
        },
        &expectation(),
        &cancel,
    );
    assert!(matches!(cancelled, Err(SemanticSearchError::Cancelled)));
    still_there(&download, &bytes, "cancelled");

    // A segment that is not the manifest's.
    let mut damaged = bytes.clone();
    let last = damaged.len() - 1;
    damaged[last] ^= 1;
    std::fs::write(&download, &damaged).unwrap();
    assert!(install(&dir, &(download.clone(), json.clone())).is_err());
    still_there(&download, &damaged, "damaged");
    std::fs::remove_file(&download).unwrap();

    // Placed, and then the generation cannot be published: CURRENT is a directory with a
    // file in it, which no pointer can be written over.
    let current = dir.join(CURRENT);
    std::fs::remove_file(&current).unwrap();
    std::fs::create_dir(&current).unwrap();
    std::fs::write(current.join("left here"), b"by someone").unwrap();
    let (download, json) = downloaded(&dir, &release(&work, &v31(), None), "v31.oxv");
    let bytes = std::fs::read(&download).unwrap();
    assert!(install(&dir, &(download.clone(), json)).is_err());
    still_there(&download, &bytes, "failed after it was placed");
}

/// A pointer that reads and names the last generation number, which no install writes and no
/// directory holds, blocked every install with "no generation number is left" — and, copied
/// into `PREVIOUS`, every collection after. A number only a pointer names, whose generation
/// does not read, is passed over when nothing is left past it, and the next install heals the
/// set: with a fallback to build on, and without one.
#[test]
fn a_pointer_naming_the_last_generation_number_blocks_no_install() {
    let last = files::Pointer {
        generation: u64::MAX,
        set: format!("{}/{}", files::generation_dir(u64::MAX), files::SET_FILE),
        set_sha256: "0".repeat(64),
    };
    let point_current_at_the_last =
        |dir: &Path| std::fs::write(dir.join(CURRENT), serde_json::to_vec(&last).unwrap()).unwrap();

    let work = TempDir::new("set_last_number");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    point_current_at_the_last(&dir);
    assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 1);
    let report = install(&dir, &release(&work, &v31(), None))
        .unwrap_or_else(|error| panic!("with a fallback: {error}"));
    assert_eq!(report.generation, 3);
    assert_eq!(previous_generation(&dir), 1);
    assert!(
        !dir.join(files::generation_dir(2)).exists(),
        "both pointers read again, and garbage is collected"
    );

    let alone = work.join("alone");
    install(&alone, &release(&work, &v29(), None)).unwrap();
    point_current_at_the_last(&alone);
    assert!(is_corrupt(SegmentSet::open(&alone)));
    let report = install(&alone, &release(&work, &v31(), None))
        .unwrap_or_else(|error| panic!("without a fallback: {error}"));
    assert_eq!(report.generation, 2);
    assert!(
        !alone.join(PREVIOUS).exists(),
        "a pointer whose generation does not read is no fallback"
    );
    assert_eq!(SegmentSet::open(&alone).unwrap().generation(), 2);
}

/// Run `work` with `hook` as what happens the moment a block is found to fail.
fn on_damage<T>(hook: impl FnMut() + 'static, work: impl FnOnce() -> T) -> T {
    files::ON_DAMAGE.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    let result = work();
    files::ON_DAMAGE.with(|slot| *slot.borrow_mut() = None);
    result
}

/// A scrub or a compaction cancelled as it finds a block that fails returns at once and
/// records nothing. Naming the bytes that failed reads the whole segment, twice, and the
/// cancel stops it there — before a verdict exists, so nothing changes, as a cancel promises;
/// the next scrub finds the damage again.
#[test]
fn a_scrub_or_a_compaction_cancelled_on_damage_records_nothing() {
    for compaction in [false, true] {
        let work = TempDir::new("set_cancel_on_damage");
        let dir = work.join("vectors");
        install(&dir, &release(&work, &v29(), None)).unwrap();
        install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
        let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
        damage_last_byte(&dir.join(format!("segments/{id}.oxv")));

        let cancel = CancellationToken::new();
        let cancelling = cancel.clone();
        let result = on_damage(
            move || cancelling.cancel(),
            || match compaction {
                true => compact(
                    &dir,
                    &CompactionPolicy {
                        force: true,
                        ..CompactionPolicy::default()
                    },
                    None,
                    &cancel,
                )
                .map(|_| ()),
                false => scrub(&dir, &cancel).map(|_| ()),
            },
        );
        assert!(
            matches!(result, Err(SemanticSearchError::Cancelled)),
            "compaction {compaction}: {result:?}"
        );
        assert!(
            !dir.join(format!("segments/{id}.corrupt")).exists(),
            "compaction {compaction}"
        );
        assert!(is_corrupt(scrub(&dir, &CancellationToken::new())));
    }
}

/// An install replaces a segment while a scrub reads it: the scrub finds a block that fails
/// in bytes the file no longer holds. It condemns nothing, and says so — a report marked
/// `superseded` rather than a `Corrupted` that would send a host downloading for nothing.
#[test]
fn a_scrub_of_bytes_an_install_replaced_reports_it_superseded() {
    let work = TempDir::new("set_scrub_superseded");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
    let file = dir.join(format!("segments/{id}.oxv"));
    let sound = std::fs::read(&file).unwrap();
    damage_last_byte(&file);
    // Sound bytes, put back as an install puts a segment: renamed over the file.
    let fresh = work.join("fresh.oxv");
    std::fs::write(&fresh, &sound).unwrap();
    let replaced = file.clone();

    let report = on_damage(
        move || std::fs::rename(&fresh, &replaced).unwrap(),
        || scrub(&dir, &CancellationToken::new()),
    )
    .unwrap_or_else(|error| panic!("the scrub read bytes no longer installed: {error}"));
    assert!(report.superseded);
    assert!(!dir.join(format!("segments/{id}.corrupt")).exists());
    let again = scrub(&dir, &CancellationToken::new()).unwrap();
    assert!(!again.superseded);
    assert!(again.bytes_checked > 0);
}

#[test]
fn a_full_disk_is_insufficient_space() {
    let full = std::io::Error::from(std::io::ErrorKind::StorageFull);
    match install::full_or_io(full, Path::new("x"), 100, 40) {
        SemanticSearchError::Artifact(ArtifactError::InsufficientSpace { needed, available }) => {
            assert_eq!((needed, available), (100, 40))
        }
        other => panic!("{other:?}"),
    }
    let other = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
    assert!(matches!(
        install::full_or_io(other, Path::new("x"), 1, 0),
        SemanticSearchError::Artifact(ArtifactError::Io { .. })
    ));
}

#[cfg(windows)]
const FILE_SHARE_READ: u32 = 0x1;
#[cfg(windows)]
const FILE_SHARE_WRITE: u32 = 0x2;

/// `path` opened as a scanner or an indexer opens it: shared for reading, or reading and
/// writing, and never for deletion.
#[cfg(windows)]
fn held_without_delete_sharing(path: &Path, share: u32) -> std::fs::File {
    use std::os::windows::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .share_mode(share)
        .open(path)
        .unwrap_or_else(|error| panic!("holding {}: {error}", path.display()))
}

/// `file`, closed on another thread after 300 ms.
#[cfg(windows)]
fn released_soon(file: std::fs::File) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(300));
        drop(file);
    })
}

/// Run `work` with `hook` called at every step an install reaches; the threads the hook
/// started are joined after.
#[cfg(windows)]
fn at_step<T>(
    mut hook: impl FnMut(Step) -> Option<std::thread::JoinHandle<()>> + 'static,
    work: impl FnOnce() -> T,
) -> T {
    let started = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let threads = started.clone();
    install::AT_STEP.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move |step| {
            threads.borrow_mut().extend(hook(step));
        }))
    });
    let result = work();
    install::AT_STEP.with(|slot| *slot.borrow_mut() = None);
    for thread in started.take() {
        thread.join().unwrap();
    }
    result
}

#[cfg(windows)]
fn forget_refusals() {
    retry::REFUSED.with(|refused| refused.borrow_mut().clear());
}

/// How often an operation on `path` was refused on this thread: the one under test only, so
/// a scanner's refusals elsewhere do not count.
#[cfg(windows)]
fn refusals_on(path: &Path) -> usize {
    retry::REFUSED.with(|refused| refused.borrow().iter().filter(|p| *p == path).count())
}

/// Windows refuses to replace `CURRENT` while another process holds it without delete
/// sharing, whether it shares reading and writing or reading alone. The flip waits until the
/// handle is closed, and the install lands.
#[cfg(windows)]
#[test]
fn windows_current_held_open_briefly_is_flipped_once_released() {
    for share in [FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_SHARE_READ] {
        let work = TempDir::new("set_current_held");
        let dir = work.join("vectors");
        install(&dir, &release(&work, &v29(), None)).unwrap();
        let delta = release(&work, &v30(), Some(&v29()));
        let current = dir.join(CURRENT);
        let held = current.clone();
        forget_refusals();
        let report = at_step(
            move |step| {
                (step == Step::PreviousWritten)
                    .then(|| released_soon(held_without_delete_sharing(&held, share)))
            },
            || install(&dir, &delta),
        )
        .unwrap_or_else(|error| panic!("share {share}: {error}"));
        assert!(
            refusals_on(&current) > 0,
            "share {share}: the flip never met the handle"
        );
        assert_eq!((report.generation, report.library_version), (2, 30));
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!((set.generation(), set.info().library_version), (2, 30));
        assert!(!set.info().recovered_from_previous);
    }
}

/// Windows refuses to move a file another process holds without delete sharing: a scan of a
/// fresh download, or of the copy an install just wrote to `staging/`. Placing the segment
/// waits until the handle is closed, and the install lands.
#[cfg(windows)]
#[test]
fn windows_a_segment_held_open_briefly_is_placed_once_released() {
    for in_incoming in [true, false] {
        let work = TempDir::new("set_segment_held");
        let dir = work.join("vectors");
        install(&dir, &release(&work, &v29(), None)).unwrap();
        let delta = release(&work, &v30(), Some(&v29()));
        let (source, held) = match in_incoming {
            true => {
                let download = downloaded(&dir, &delta, "delta.oxv");
                (download.clone(), download.0)
            }
            false => {
                let id = manifest_of(&delta).segment_id;
                (delta, dir.join(STAGING_DIR).join(format!("{id}.oxv")))
            }
        };
        let moved = held.clone();
        forget_refusals();
        let report = at_step(
            move |step| {
                (step == Step::Staged).then(|| {
                    released_soon(held_without_delete_sharing(
                        &held,
                        FILE_SHARE_READ | FILE_SHARE_WRITE,
                    ))
                })
            },
            || install(&dir, &source),
        )
        .unwrap_or_else(|error| panic!("in incoming/ {in_incoming}: {error}"));
        assert!(
            refusals_on(&moved) > 0,
            "in incoming/ {in_incoming}: never met the handle"
        );
        assert_eq!((report.generation, report.library_version), (2, 30));
        assert!(
            !moved.exists(),
            "in incoming/ {in_incoming}: moved into the set"
        );
        assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 2);
    }
}

/// The temporary files of `CURRENT` and `PREVIOUS` in `dir`.
fn pointer_temporaries(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .filter(|name| {
            files::is_temporary_of(name, CURRENT) || files::is_temporary_of(name, PREVIOUS)
        })
        .collect()
}

/// The install's own error, and Windows' code in it.
#[cfg(windows)]
fn os_error_of(result: Result<ApplyReport, SemanticSearchError>) -> Option<i32> {
    match result {
        Err(SemanticSearchError::Artifact(ArtifactError::Io { source, .. })) => {
            source.raw_os_error()
        }
        other => panic!("not an I/O error: {other:?}"),
    }
}

/// `CURRENT` held past every retry: the install fails with Windows' refusal after the whole
/// backoff, `CURRENT` names the generation it named, and that generation still serves — while
/// the handle is open and after. The install, repeated, lands.
#[cfg(windows)]
#[test]
fn windows_current_held_past_the_retries_fails_and_the_old_generation_serves() {
    let work = TempDir::new("set_current_held_long");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let before = everything(&SegmentSet::open(&dir).unwrap(), 4);
    let pointer = std::fs::read(dir.join(CURRENT)).unwrap();
    let delta = release(&work, &v30(), Some(&v29()));

    let held = held_without_delete_sharing(&dir.join(CURRENT), FILE_SHARE_READ | FILE_SHARE_WRITE);
    forget_refusals();
    let started = std::time::Instant::now();
    assert_eq!(os_error_of(install(&dir, &delta)), Some(5));
    assert!(started.elapsed() >= std::time::Duration::from_millis(1_888));
    assert_eq!(refusals_on(&dir.join(CURRENT)), retry::DELAYS.len() + 1);
    assert_eq!(std::fs::read(dir.join(CURRENT)).unwrap(), pointer);
    let reader = SegmentSet::open_without_recovery(&dir).unwrap();
    assert_eq!(reader.generation(), 1);
    assert_eq!(everything(&reader, 4), before);
    drop(reader);
    drop(held);

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 1);
    assert!(!set.info().recovered_from_previous);
    assert_eq!(everything(&set, 4), before);
    drop(set);
    assert!(
        pointer_temporaries(&dir).is_empty(),
        "recovery removes the pointer that was never flipped"
    );
    let report = install(&dir, &delta).unwrap();
    assert_eq!(report.library_version, 30);
    assert_eq!(SegmentSet::open(&dir).unwrap().info().library_version, 30);
}

/// A download held past every retry: the install fails with Windows' refusal, the download is
/// left where the host put it, byte for byte, and the set serves what it served. Once the
/// handle is closed, the same download installs.
#[cfg(windows)]
#[test]
fn windows_a_download_held_past_the_retries_stays_and_the_old_generation_serves() {
    let work = TempDir::new("set_download_held_long");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let before = everything(&SegmentSet::open(&dir).unwrap(), 4);
    let (download, json) = downloaded(&dir, &release(&work, &v30(), Some(&v29())), "delta.oxv");
    let bytes = std::fs::read(&download).unwrap();

    let held = held_without_delete_sharing(&download, FILE_SHARE_READ | FILE_SHARE_WRITE);
    forget_refusals();
    let refused = os_error_of(install(&dir, &(download.clone(), json.clone())));
    assert!(matches!(refused, Some(5 | 32)), "{refused:?}");
    assert_eq!(refusals_on(&download), retry::DELAYS.len() + 1);
    drop(held);
    assert_eq!(
        std::fs::read(&download).unwrap(),
        bytes,
        "the download is lost"
    );

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 1);
    assert_eq!(everything(&set, 4), before);
    drop(set);
    let report = install(&dir, &(download.clone(), json)).unwrap();
    assert_eq!((report.generation, report.library_version), (2, 30));
    assert!(!download.exists(), "taken into the set");
}

/// A reader still maps a segment an install replaces: the damaged base of a condemned set,
/// mapped before the scrub. On NTFS `std::fs::rename` falls back to POSIX semantics when
/// `MoveFileExW` refuses, so the file is replaced as on Unix: the reader keeps the bytes it
/// mapped, and the set opens on the repair.
#[cfg(windows)]
#[test]
fn windows_a_segment_a_reader_maps_is_replaced_and_the_reader_keeps_its_bytes() {
    let work = TempDir::new("set_mapped_segment");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
    let file = dir.join(format!("segments/{id}.oxv"));
    let damaged = damage_last_byte(&file);
    assert!(is_corrupt(scrub(&dir, &CancellationToken::new())));
    let mapped = unsafe { memmap2::Mmap::map(&std::fs::File::open(&file).unwrap()) }.unwrap();
    let again = republished(&work, &v29(), None);
    let (download, json) = downloaded(&dir, &again, "repair.oxv");

    let report = install(&dir, &(download.clone(), json))
        .unwrap_or_else(|error| panic!("the repair must install: {error}"));
    assert_eq!((report.generation, report.library_version), (2, 29));
    assert_eq!(
        &mapped[..],
        &damaged[..],
        "the reader keeps the bytes it mapped"
    );
    assert_eq!(
        files::sha256_hex(&std::fs::read(&file).unwrap()),
        manifest_of(&again).segment.sha256
    );
    assert!(!download.exists(), "taken into the set");
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 2);
    assert!(!set.info().recovered_from_previous);
    drop(set);
    drop(mapped);
}

/// Nothing recovery removes — `staging/`, a pointer's temporary file — is read by an open, so a
/// recovery that fails is logged and the open goes on; the next open that recovers cleans up.
/// An install needs it, and refuses.
#[test]
fn an_open_goes_on_when_recovery_fails() {
    let work = TempDir::new("set_recovery_fails");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let left = dir.join(STAGING_DIR).join("left.oxv");
    std::fs::create_dir_all(left.parent().unwrap()).unwrap();
    std::fs::write(&left, b"half").unwrap();
    for name in ["CURRENT.tmp", "PREVIOUS.7-3.tmp"] {
        std::fs::write(dir.join(name), b"{").unwrap();
    }

    RECOVERY_FAILS.with(|fails| fails.set(true));
    let set = SegmentSet::open(&dir).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(set.generation(), 1);
    drop(set);
    assert!(left.exists());
    assert_eq!(pointer_temporaries(&dir).len(), 2);

    RECOVERY_FAILS.with(|fails| fails.set(true));
    assert!(matches!(
        install(&dir, &release(&work, &v30(), Some(&v29()))),
        Err(SemanticSearchError::Artifact(ArtifactError::Io { .. }))
    ));

    SegmentSet::open(&dir).unwrap();
    assert!(!dir.join(STAGING_DIR).exists());
    assert_eq!(pointer_temporaries(&dir), Vec::<String>::new());
}

/// An open needs no lock to read. Under another holder's lock it opens and recovers nothing,
/// as it always did; where no lock can be taken at all — a read-only directory — it opens
/// without recovery rather than failing.
#[test]
fn an_open_goes_on_without_the_lock() {
    let work = TempDir::new("set_open_without_lock");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let left = dir.join(STAGING_DIR).join("left.oxv");
    std::fs::create_dir_all(left.parent().unwrap()).unwrap();
    std::fs::write(&left, b"half").unwrap();

    let held = files::SetLock::take(&dir).unwrap();
    assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 1);
    assert!(
        left.exists(),
        "nothing is recovered under another holder's lock"
    );
    drop(held);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::remove_file(dir.join(files::LOCK_FILE)).unwrap();
        let mode = |mode| std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode));
        mode(0o555).unwrap();
        // Root writes anywhere, so there the lock is taken and there is nothing to test.
        let refused = files::SetLock::try_take(&dir).is_err();
        let opened = SegmentSet::open(&dir).map(|set| set.generation());
        mode(0o755).unwrap();
        if refused {
            assert_eq!(opened.unwrap_or_else(|error| panic!("{error}")), 1);
            assert!(left.exists(), "nothing is recovered without the lock");
        }
    }
}

/// `staging/` as a crash left it, a file in it held by a scanner for a moment: recovery waits
/// until the handle is closed, and removes it.
#[cfg(windows)]
#[test]
fn windows_staging_held_open_briefly_is_recovered_once_released() {
    let work = TempDir::new("set_staging_held");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let staging = dir.join(STAGING_DIR);
    std::fs::create_dir_all(&staging).unwrap();
    std::fs::write(staging.join("left.oxv"), b"half").unwrap();

    forget_refusals();
    let released = released_soon(held_without_delete_sharing(
        &staging.join("left.oxv"),
        FILE_SHARE_READ | FILE_SHARE_WRITE,
    ));
    let set = SegmentSet::open(&dir).unwrap();
    released.join().unwrap();
    assert!(refusals_on(&staging) > 0, "recovery never met the handle");
    assert!(!staging.exists());
    assert_eq!(set.generation(), 1);
}

/// Held past every retry, `staging/` stays, and the open goes on with the generation it
/// serves; the next open recovers.
#[cfg(windows)]
#[test]
fn windows_staging_held_past_the_retries_does_not_stop_an_open() {
    let work = TempDir::new("set_staging_held_long");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let staging = dir.join(STAGING_DIR);
    let left = staging.join("left.oxv");
    std::fs::create_dir_all(&staging).unwrap();
    std::fs::write(&left, b"half").unwrap();

    let held = held_without_delete_sharing(&left, FILE_SHARE_READ | FILE_SHARE_WRITE);
    forget_refusals();
    let set = SegmentSet::open(&dir).unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(refusals_on(&staging), retry::DELAYS.len() + 1);
    assert_eq!(set.generation(), 1);
    assert!(left.exists());
    drop(set);
    drop(held);
    SegmentSet::open(&dir).unwrap();
    assert!(!staging.exists());
}

/// A verdict a scanner holds for a moment: the install that verifies the segment again waits
/// until the handle is closed, and withdraws it.
#[cfg(windows)]
#[test]
fn windows_a_verdict_held_open_briefly_is_withdrawn_once_released() {
    let work = TempDir::new("set_verdict_held");
    let dir = work.join("vectors");
    let base = release(&work, &v29(), None);
    install(&dir, &base).unwrap();
    let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
    let verdict = files::verdict_path(&dir, &id);
    std::fs::write(&verdict, b"condemned by hand").unwrap();
    assert!(is_corrupt(SegmentSet::open(&dir)));

    let held = verdict.clone();
    forget_refusals();
    let report = at_step(
        move |step| {
            (step == Step::Staged).then(|| {
                released_soon(held_without_delete_sharing(
                    &held,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                ))
            })
        },
        || install(&dir, &base),
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert!(refusals_on(&verdict) > 0, "never met the handle");
    assert!(!verdict.exists());
    assert_eq!(report.generation, 2);
    assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 2);
}

/// The live index holds first windows only, so a record of a slot past one is kept as it
/// is when compaction re-anchors, and the compacted segment keeps every slot's window.
#[test]
fn compaction_keeps_the_records_of_windows() {
    let work = TempDir::new("set_windows");
    let dir = work.join("vectors");
    let book = |name: &str, lines: &[(u64, u32, u8)]| TestBook {
        primary: lines
            .iter()
            .map(|(k, hint, _)| (key(*k), *hint, vector_of(*k)))
            .collect(),
        windows: lines.iter().map(|(_, _, window)| *window).collect(),
        ..TestBook::named(name)
    };
    let books = [
        book("id:1", &[(1, 0, 0), (2, 0, 1), (3, 2, 0), (9, 2, 3)]),
        book("id:2", &[(4, 0, 0), (5, 0, 2)]),
    ];
    let mut spec = spec(PackageKind::Base, 0, 29);
    spec.identity_digest = identity().identity_digest();
    let path = work.join("base-windows.oxv");
    let written = write_segment(&path, spec, codec(), &books, &[]);
    let manifest = ReleaseManifest::for_segment(
        &written,
        &identity(),
        codec().params_sha256(),
        test_provenance(),
        "2026-10-02T00:00:00Z".to_string(),
    );
    install(&dir, &(path, manifest.to_json())).unwrap();

    // Line 2 of id:1 moved to line 4, and key 9 — its window — stays with its hint.
    let live = Fixed {
        version: 29,
        books: BTreeMap::from([
            (
                "id:1".to_string(),
                vec![(0, key(1).column_value()), (4, key(3).column_value())],
            ),
            ("id:2".to_string(), vec![(0, key(4).column_value())]),
        ]),
    };
    let report = compact(
        &dir,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&live),
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!((report.records_pruned, report.hints_refreshed), (0, 1));
    let set = SegmentSet::open(&dir).unwrap();
    let hits = everything(&set, 7);
    for (k, records) in [
        (1, ("id:1", 0)),
        (2, ("id:1", 0)),
        (3, ("id:1", 4)),
        (9, ("id:1", 2)),
        (4, ("id:2", 0)),
        (5, ("id:2", 0)),
    ] {
        assert_eq!(
            hits[&key(k)].1,
            BTreeSet::from([(records.0.to_string(), records.1)]),
            "key {k}"
        );
    }
    let segment = &set.segments()[0];
    let windows: BTreeMap<ChunkKey, u8> = (0..segment.slot_count())
        .map(|slot| (segment.key(slot), segment.slot_window(slot)))
        .collect();
    assert_eq!(
        windows,
        BTreeMap::from([
            (key(1), 0),
            (key(2), 1),
            (key(3), 0),
            (key(9), 3),
            (key(4), 0),
            (key(5), 2),
        ])
    );
}

#[test]
fn compaction_never_upgrades_a_legacy_key_to_a_partial_occurrence_snapshot() {
    use crate::semantic::resolve::RecordRef;
    let work = TempDir::new("partial_legacy_snapshot");
    let dir = work.join("vectors");
    let library = Library::with(29, &[("a", &[(0, 1)]), ("b", &[(0, 1)])]);
    install(&dir, &release(&work, &library, None)).unwrap();
    struct Partial;
    impl LiveKeySource for Partial {
        fn library_version(&self) -> u32 {
            29
        }
        fn book_keys(&self, book: &str, out: &mut Vec<(u32, u64)>) -> Result<bool, ResolveError> {
            if book == "b" {
                out.push((9, key(1).column_value()));
                Ok(true)
            } else {
                Ok(false)
            }
        }
        fn resolve_record(
            &self,
            key: ChunkKey,
            record: &RecordRef,
            _cancel: &CancellationToken,
        ) -> Result<Option<Vec<RecordRef>>, ResolveError> {
            if record.book.as_ref() == "a" {
                return Ok(None);
            }
            let mut fresh = record.clone();
            fresh.hint = 9;
            fresh.anchor = Some(key);
            Ok(Some(vec![fresh]))
        }
    }
    compact(
        &dir,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&Partial),
        &CancellationToken::new(),
    )
    .unwrap();
    let set = SegmentSet::open(&dir).unwrap();
    assert!(set.segments()[0].key_occurrences(key(1)).is_none());
    let mut records = Vec::new();
    set.book_occurrences("a", &mut records);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].1.hint, 0);
    set.book_occurrences("b", &mut records);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].1.hint, 9);
    // The snapshot's re-anchored record and the legacy one each reach their key's slot.
    let hints = |name| -> Vec<u32> { set.book_slots(name).iter().map(|s| s.hint).collect() };
    assert_eq!((hints("a"), hints("b")), (vec![0], vec![9]));
}

/// A live short line still needs its shared vector after the neighbour's own text
/// disappears. Slots and cross-book extras must survive without fabricating normal
/// occurrences, and a later normal occurrence must still give the slot its best role.
#[test]
fn compaction_keeps_alias_backing_slots_without_a_live_neighbour() {
    use crate::semantic::oxv::occurrence::{Occurrence, ALIAS_WINDOW};
    use crate::semantic::oxv::writer::SegmentBuilder;
    for normal_survives in [false, true] {
        let work = TempDir::new("alias_only_compaction");
        let dir = work.join("vectors");
        let mut identity = identity();
        identity.store.store_format_version = 3;
        let mut spec = spec(PackageKind::Base, 0, 29);
        spec.identity_digest = identity.identity_digest();
        let mut builder = SegmentBuilder::new(spec, codec());
        builder.set_format_version(3).unwrap();
        for (name, anchor, window) in [
            ("a", key(7), ALIAS_WINDOW),
            ("b", key(8), ALIAS_WINDOW),
            ("c", key(1), 0),
        ] {
            if name == "a" {
                builder.add_book(name, &[(key(1), 0)], &[], &[]).unwrap();
            } else {
                builder.add_book(name, &[], &[(0, 0)], &[]).unwrap();
            }
            let mut rows = vec![Occurrence {
                key: key(1),
                book: 0,
                hint: 1,
                anchor,
                window,
            }];
            if name == "a" {
                rows.push(Occurrence {
                    key: key(1),
                    book: 0,
                    hint: 0,
                    anchor: key(1),
                    window: 0,
                });
            }
            builder.add_occurrences(name, &rows).unwrap();
        }
        let path = work.join("base.oxv");
        let mut sink = builder.write(&path).unwrap();
        sink.push_f32(&vector_of(1)).unwrap();
        let written = sink.finish().unwrap();
        let manifest = ReleaseManifest::for_segment(
            &written,
            &identity,
            codec().params_sha256(),
            test_provenance(),
            "2026-10-18T00:00:00Z".to_string(),
        );
        install_package(
            &dir,
            &InstallSource {
                segment: &path,
                manifest_json: &manifest.to_json(),
            },
            &InstallExpectation {
                identity,
                published_manifest_sha256: None,
                update_from_identity_digest: None,
            },
            &CancellationToken::new(),
        )
        .unwrap();
        let live = Fixed {
            version: 29,
            books: BTreeMap::from([
                ("a".to_string(), vec![(4, key(7).column_value())]),
                ("b".to_string(), vec![(5, key(8).column_value())]),
                (
                    "c".to_string(),
                    if normal_survives {
                        vec![(6, key(1).column_value())]
                    } else {
                        vec![]
                    },
                ),
            ]),
        };
        for _ in 0..2 {
            let report = compact(
                &dir,
                &CompactionPolicy {
                    force: true,
                    ..CompactionPolicy::default()
                },
                Some(&live),
                &CancellationToken::new(),
            )
            .unwrap();
            assert_eq!(report.slots_after, 1);
            let set = SegmentSet::open(&dir).unwrap();
            assert_eq!(
                set.segments()[0].slot_window(0),
                if normal_survives { 0 } else { ALIAS_WINDOW }
            );
            for (name, hint, anchor) in [("a", 4, key(7)), ("b", 5, key(8))] {
                let mut records = Vec::new();
                set.book_occurrences(name, &mut records);
                assert_eq!(records.len(), 1);
                assert_eq!(records[0].0, key(1).narrowed());
                assert_eq!(
                    (records[0].1.hint, records[0].1.window, records[0].1.anchor),
                    (hint, ALIAS_WINDOW, Some(anchor.narrowed()))
                );
                // The alias records reach the one slot that backs them.
                let slots = set.book_slots(name);
                assert_eq!(slots.len(), 1);
                assert_eq!(
                    (slots[0].slot.seg, slots[0].slot.slot, slots[0].window),
                    (0, 0, ALIAS_WINDOW)
                );
                assert_eq!(
                    (slots[0].hint, slots[0].anchor),
                    (hint, Some(anchor.narrowed()))
                );
            }
            let mut records = Vec::new();
            set.book_occurrences("c", &mut records);
            assert_eq!(records.len(), usize::from(normal_survives));
            assert_eq!(set.book_slots("c").len(), usize::from(normal_survives));
        }
    }
}

/// [`identity`] of another model family, as a model upgrade publishes it.
fn another_model() -> IndexVersion {
    let mut identity = identity();
    identity.model.family_id = "another/model@0".to_string();
    identity
}

/// A base of `library` released for `identity`.
fn base_release_for(
    dir: &TempDir,
    library: &Library,
    identity: &IndexVersion,
) -> (PathBuf, String) {
    let mut spec = spec(PackageKind::Base, 0, library.version);
    spec.identity_digest = identity.identity_digest();
    let path = dir.join(&format!(
        "base-{}-{}.oxv",
        library.version,
        hex(&identity.identity_digest())
    ));
    let books = books_for(&library.pairs(), &library.keys(), 0);
    let written = write_segment(&path, spec, codec(), &books, &[]);
    let manifest = ReleaseManifest::for_segment(
        &written,
        identity,
        codec().params_sha256(),
        test_provenance(),
        "2026-11-01T00:00:00Z".to_string(),
    );
    (path, manifest.to_json())
}

fn install_for(
    dir: &Path,
    release: &(PathBuf, String),
    identity: &IndexVersion,
) -> Result<ApplyReport, SemanticSearchError> {
    install_package(
        dir,
        &InstallSource {
            segment: &release.0,
            manifest_json: &release.1,
        },
        &InstallExpectation {
            identity: identity.clone(),
            published_manifest_sha256: None,
            update_from_identity_digest: None,
        },
        &CancellationToken::new(),
    )
}

/// The generation directories and segment ids on disk.
fn generations_and_segments(dir: &Path) -> (BTreeSet<String>, BTreeSet<String>) {
    let generations = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .filter(|name| name.starts_with("gen-"))
        .collect();
    let segments = std::fs::read_dir(dir.join(SEGMENTS_DIR))
        .unwrap()
        .flatten()
        .map(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            name.split('.').next().unwrap_or_default().to_string()
        })
        .collect();
    (generations, segments)
}

/// A host refuses a generation of another model, so it is no fallback: a base of a new model
/// leaves no `PREVIOUS`, and the old model's set goes at once rather than at the next install.
#[test]
fn a_base_of_another_model_leaves_no_previous_and_the_old_set_goes() {
    let work = TempDir::new("set_another_model");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    assert_eq!(previous_generation(&dir), 1);

    let report = install_for(
        &dir,
        &base_release_for(&work, &v31(), &another_model()),
        &another_model(),
    )
    .unwrap();
    assert_eq!(report.generation, 3);
    assert_eq!(files::read_pointer(&dir, PREVIOUS).unwrap(), None);
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!((set.generation(), set.info().library_version), (3, 31));
    assert!(!set.info().recovered_from_previous);
    assert_eq!(set.identity(), &another_model());
    let live = set.info().segments[0].id.clone();
    drop(set);
    assert_eq!(
        generations_and_segments(&dir),
        (
            BTreeSet::from(["gen-000003".to_string()]),
            BTreeSet::from([live])
        )
    );
}

/// Over a fallback — `CURRENT` broken, the set answering from `PREVIOUS` — a base of another
/// model removes the `PREVIOUS` it was built on, and every generation of the old model goes.
#[test]
fn a_base_of_another_model_over_a_fallback_leaves_no_previous() {
    let work = TempDir::new("set_another_model_fallback");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), None)).unwrap();
    break_current(&dir, Broken::Garbage);
    assert!(
        SegmentSet::open(&dir)
            .unwrap()
            .info()
            .recovered_from_previous
    );

    install_for(
        &dir,
        &base_release_for(&work, &v31(), &another_model()),
        &another_model(),
    )
    .unwrap();
    assert_eq!(files::read_pointer(&dir, PREVIOUS).unwrap(), None);
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 3);
    assert!(!set.info().recovered_from_previous);
    drop(set);
    assert_eq!(
        generations_and_segments(&dir).0,
        BTreeSet::from(["gen-000003".to_string()])
    );
}

/// A base of the same model keeps the generation it replaced as `PREVIOUS`, segments and all.
#[test]
fn a_base_of_the_same_model_keeps_previous() {
    let work = TempDir::new("set_same_model");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let old = info(&dir).unwrap().unwrap().segments[0].id.clone();

    install(&dir, &release(&work, &v31(), None)).unwrap();
    assert_eq!(previous_generation(&dir), 1);
    let (generations, segments) = generations_and_segments(&dir);
    assert_eq!(
        generations,
        BTreeSet::from(["gen-000001".to_string(), "gen-000002".to_string()])
    );
    assert!(segments.contains(&old));
}

/// What a host of the newer generation accepts of the older: the same text and model, every
/// query package — and any store, which a host reads as the set declares it.
#[test]
fn a_fallback_is_a_generation_a_host_of_the_new_one_accepts() {
    use super::install::falls_back_to;
    let newer = identity();
    assert!(falls_back_to(&newer, &identity()));
    assert!(!falls_back_to(&newer, &another_model()));
    let mut older = identity();
    older.store.store_format_version = 3;
    assert!(falls_back_to(&newer, &older), "another store");
    // A host expects only the package it loaded: one both accept is enough.
    let mut older = identity();
    older.model.query_packages.pop();
    assert!(falls_back_to(&newer, &older), "a package of the newer's");
    let mut older = identity();
    for package in &mut older.model.query_packages {
        package.checksum = "0".repeat(64);
    }
    assert!(!falls_back_to(&newer, &older), "no package in common");

    // A role-capped host also needs its one FP32 passage package among the set's: a
    // fallback needs one both accept.
    let newer = role_capped(&["a", "f", "e"]);
    assert!(
        falls_back_to(&newer, &role_capped(&["a", "f"])),
        "a host of a and f opens both"
    );
    assert!(
        !falls_back_to(&newer, &role_capped(&["a"])),
        "no FP32 package in common"
    );
    assert!(
        !falls_back_to(&newer, &role_capped(&["a", "d"])),
        "an FP32 package the newer does not accept"
    );
    assert!(
        !falls_back_to(&role_capped(&["a"]), &role_capped(&["a", "b"])),
        "no role-capped host opens a set without an FP32 package"
    );
}

/// [`identity`] with a query cap, accepting the packages named by one hex digit: `d`, `e` and
/// `f` are FP32 — `f` the one [`test_identity`] names — and the others int8.
fn role_capped(packages: &[&str]) -> IndexVersion {
    let mut identity = identity();
    identity.model.query_max_tokens = Some(128);
    identity.model.query_packages = packages
        .iter()
        .map(|digit| ModelPackage {
            checksum: digit.repeat(64),
            quantization: if ["d", "e", "f"].contains(digit) {
                "fp32"
            } else {
                "int8"
            }
            .to_string(),
        })
        .collect();
    identity
}

/// A role-capped base keeps the one it replaced as `PREVIOUS` when some host opens both — a
/// query package and an FP32 passage package both accept — and collects it otherwise.
#[test]
fn a_role_capped_base_keeps_previous_only_when_a_host_opens_both() {
    for (older, newer, kept) in [
        (role_capped(&["a"]), role_capped(&["a", "f"]), false),
        (
            role_capped(&["a", "d"]),
            role_capped(&["a", "f", "e"]),
            false,
        ),
        (
            role_capped(&["a", "f", "b"]),
            role_capped(&["a", "f"]),
            true,
        ),
        (
            role_capped(&["a", "f"]),
            role_capped(&["a", "f", "e"]),
            true,
        ),
    ] {
        let work = TempDir::new("set_role_capped_previous");
        let dir = work.join("vectors");
        install_for(&dir, &base_release_for(&work, &v29(), &older), &older).unwrap();
        let old = info(&dir).unwrap().unwrap().segments[0].id.clone();

        install_for(&dir, &base_release_for(&work, &v31(), &newer), &newer).unwrap();
        let previous = files::read_pointer(&dir, PREVIOUS).unwrap();
        assert_eq!(
            previous.map(|pointer| pointer.generation),
            kept.then_some(1)
        );
        let (generations, segments) = generations_and_segments(&dir);
        assert_eq!(segments.contains(&old), kept);
        assert_eq!(generations.contains("gen-000001"), kept);
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.identity(), &newer);
    }
}

/// The generation an install was built on is not written to `PREVIOUS` when it is of another
/// model: an install cut off after the flip leaves nothing to keep the old set, and the next
/// open collects it.
#[test]
fn a_base_of_another_model_never_writes_previous() {
    let work = TempDir::new("set_another_model_no_previous");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let old = info(&dir).unwrap().unwrap().segments[0].id.clone();

    CRASH_AT.with(|crash| crash.set(Some(Step::CurrentFlipped)));
    let crashed = install_for(
        &dir,
        &base_release_for(&work, &v31(), &another_model()),
        &another_model(),
    );
    CRASH_AT.with(|crash| crash.set(None));
    assert!(crashed.is_err());
    assert_eq!(files::read_pointer(&dir, PREVIOUS).unwrap(), None);

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 2);
    drop(set);
    let (generations, segments) = generations_and_segments(&dir);
    assert_eq!(generations, BTreeSet::from(["gen-000002".to_string()]));
    assert!(!segments.contains(&old));
}

/// A base of another model cut off at any step leaves the old model's set or the new one; the
/// install repeated lands, and then nothing of the old model is left.
#[test]
fn a_crash_installing_another_model_leaves_the_old_set_or_the_new() {
    for step in [
        Step::Staged,
        Step::Moved,
        Step::GenerationWritten,
        Step::PreviousWritten,
        Step::CurrentFlipped,
    ] {
        let work = TempDir::new("set_crash_another_model");
        let dir = work.join("vectors");
        install(&dir, &release(&work, &v29(), None)).unwrap();
        install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
        let old: BTreeSet<String> = info(&dir)
            .unwrap()
            .unwrap()
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect();
        let base = base_release_for(&work, &v31(), &another_model());

        CRASH_AT.with(|crash| crash.set(Some(step)));
        let crashed = install_for(&dir, &base, &another_model());
        CRASH_AT.with(|crash| crash.set(None));
        assert!(crashed.is_err(), "{step:?}");

        let set = SegmentSet::open(&dir).unwrap();
        let expected = if step == Step::CurrentFlipped { 3 } else { 2 };
        assert_eq!(set.generation(), expected, "{step:?}");
        assert!(!set.info().recovered_from_previous, "{step:?}");
        drop(set);

        install_for(&dir, &base, &another_model()).unwrap();
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.identity(), &another_model(), "{step:?}");
        assert_eq!(set.info().library_version, 31, "{step:?}");
        drop(set);
        let (_, segments) = generations_and_segments(&dir);
        assert!(segments.is_disjoint(&old), "{step:?}: {segments:?}");
    }
}

/// An unusable PREVIOUS must not prevent a cross-model base from collecting the old set.
/// Until CURRENT flips, even a damaged pointer is left as it was.
#[test]
fn a_cross_model_base_cleans_an_unreadable_previous_only_after_the_flip() {
    for damage in [
        "pointer",
        "missing-generation",
        "generation-digest",
        "directory",
    ] {
        for crash_at in [
            None,
            Some(Step::PreviousWritten),
            Some(Step::CurrentFlipped),
        ] {
            let work = TempDir::new("set_unreadable_previous");
            let dir = work.join("vectors");
            install(&dir, &release(&work, &v29(), None)).unwrap();
            install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
            let old = generations_and_segments(&dir).1;
            let previous = files::read_pointer(&dir, PREVIOUS).unwrap().unwrap();
            match damage {
                "pointer" => std::fs::write(dir.join(PREVIOUS), b"damaged").unwrap(),
                "missing-generation" => {
                    std::fs::remove_dir_all(dir.join(files::generation_dir(previous.generation)))
                        .unwrap()
                }
                "generation-digest" => std::fs::write(dir.join(&previous.set), b"damaged").unwrap(),
                "directory" => {
                    std::fs::remove_file(dir.join(PREVIOUS)).unwrap();
                    std::fs::create_dir(dir.join(PREVIOUS)).unwrap();
                }
                _ => unreachable!(),
            }
            let before = std::fs::read(dir.join(PREVIOUS)).ok();
            let identity = another_model();
            let base = base_release_for(&work, &v31(), &identity);
            CRASH_AT.with(|crash| crash.set(crash_at));
            let result = install_for(&dir, &base, &identity);
            CRASH_AT.with(|crash| crash.set(None));
            if let Some(step) = crash_at {
                assert!(result.is_err(), "{damage}: {step:?}");
                assert!(dir.join(PREVIOUS).exists());
                assert_eq!(std::fs::read(dir.join(PREVIOUS)).ok(), before);
                let set = SegmentSet::open(&dir).unwrap();
                let expected = if step == Step::CurrentFlipped { 3 } else { 2 };
                assert_eq!(set.generation(), expected, "{damage}: {step:?}");
                drop(set);
                install_for(&dir, &base, &identity).unwrap();
            } else {
                result.unwrap();
            }
            let kept_new_generation = crash_at == Some(Step::CurrentFlipped);
            let previous = files::read_pointer(&dir, PREVIOUS).unwrap();
            assert_eq!(
                previous.as_ref().map(|p| p.generation),
                kept_new_generation.then_some(3)
            );
            let set = SegmentSet::open(&dir).unwrap();
            assert_eq!(set.identity(), &identity);
            let live = set.info().segments[0].id.clone();
            let generation = files::generation_dir(set.generation());
            drop(set);
            let (generations, segments) = generations_and_segments(&dir);
            assert!(segments.is_disjoint(&old), "{damage}: {crash_at:?}");
            let mut expected = BTreeSet::from([generation]);
            if kept_new_generation {
                expected.insert(files::generation_dir(3));
            }
            assert_eq!(generations, expected);
            assert_eq!(segments, BTreeSet::from([live]));
        }
    }
}

/// Cleanup cannot remove user contents or turn a completed install into a failure.
#[test]
fn a_cross_model_base_survives_a_previous_that_cannot_be_removed() {
    let work = TempDir::new("set_previous_cleanup_failure");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    std::fs::create_dir(dir.join(PREVIOUS)).unwrap();
    let held = dir.join(PREVIOUS).join("keep");
    std::fs::write(&held, b"untouched").unwrap();
    let identity = another_model();
    let base = base_release_for(&work, &v31(), &identity);
    let report = install_for(&dir, &base, &identity).unwrap();
    assert_eq!(report.generation, 2);
    assert_eq!(SegmentSet::open(&dir).unwrap().identity(), &identity);
    assert_eq!(std::fs::read(&held).unwrap(), b"untouched");
    assert_eq!(generations_and_segments(&dir).0.len(), 2);
}

/// Two bases, `PREVIOUS` naming the first: the second set on disk a retirement frees.
fn two_bases(work: &TempDir) -> PathBuf {
    let dir = work.join("vectors");
    install(&dir, &release(work, &v29(), None)).unwrap();
    install(&dir, &release(work, &v31(), None)).unwrap();
    assert_eq!(previous_generation(&dir), 1);
    dir
}

#[test]
fn retiring_previous_after_a_base_frees_the_old_set_and_the_live_one_still_opens() {
    let work = TempDir::new("set_retire_base");
    let dir = two_bases(&work);
    let set = SegmentSet::open(&dir).unwrap();
    let answers = everything(&set, 5);
    let live = set.info().segments[0].id.clone();
    drop(set);
    let (_, segments) = generations_and_segments(&dir);
    assert_eq!(segments.len(), 2, "both bases are kept before retiring");

    let report = retire_previous(&dir).unwrap();
    assert_eq!(
        (report.generation, report.retired, report.retired_generation),
        (2, true, Some(1))
    );
    assert!(report.bytes_freed > 0);
    assert!(!dir.join(PREVIOUS).exists());
    let (generations, segments) = generations_and_segments(&dir);
    assert_eq!(generations, BTreeSet::from([files::generation_dir(2)]));
    assert_eq!(segments, BTreeSet::from([live]));

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 2);
    assert!(!set.info().recovered_from_previous);
    assert_eq!(everything(&set, 5), answers);
    drop(set);
    // Retired already: nothing is left to do.
    let again = retire_previous(&dir).unwrap();
    assert_eq!(
        (
            again.generation,
            again.retired,
            again.retired_generation,
            again.bytes_freed
        ),
        (2, false, None, 0)
    );
}

/// After a delta, `PREVIOUS`'s generation shares the base with `CURRENT`'s: its own files go,
/// the base stays.
#[test]
fn retiring_previous_after_a_delta_keeps_the_segments_current_uses() {
    let work = TempDir::new("set_retire_delta");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    install(&dir, &release(&work, &v30(), Some(&v29()))).unwrap();
    let (_, before) = generations_and_segments(&dir);

    let report = retire_previous(&dir).unwrap();
    assert_eq!((report.retired, report.retired_generation), (true, Some(1)));
    let (generations, segments) = generations_and_segments(&dir);
    assert_eq!(generations, BTreeSet::from([files::generation_dir(2)]));
    assert_eq!(segments, before);
    assert_eq!(SegmentSet::open(&dir).unwrap().info().library_version, 30);
}

#[test]
fn retiring_without_previous_changes_nothing() {
    let work = TempDir::new("set_retire_none");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let before = (on_disk(&dir), generations_and_segments(&dir));
    let report = retire_previous(&dir).unwrap();
    assert_eq!(
        (
            report.generation,
            report.retired,
            report.retired_generation,
            report.bytes_freed
        ),
        (1, false, None, 0)
    );
    assert_eq!((on_disk(&dir), generations_and_segments(&dir)), before);
}

#[test]
fn garbage_accounting_skips_live_files_and_failed_deletions() {
    let work = TempDir::new("set_gc_accounting");
    let dir = two_bases(&work);
    let previous = files::read_pointer(&dir, PREVIOUS).unwrap().unwrap();
    let old = files::read_generation(&dir, &previous).unwrap();
    let old_generation = dir.join(files::generation_dir(previous.generation));
    let old_files = std::fs::read_dir(&old_generation)
        .unwrap()
        .chain(std::fs::read_dir(dir.join(SEGMENTS_DIR)).unwrap())
        .flatten()
        .filter(|entry| {
            entry.path().parent() == Some(old_generation.as_path())
                || entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(&old.segments[0].id)
        });
    let expected: u64 = old_files
        .map(|entry| std::fs::read(entry.path()).unwrap().len() as u64)
        .sum();
    let blocked = dir.join(SEGMENTS_DIR).join("blocked.oxv");
    std::fs::create_dir(&blocked).unwrap();
    std::fs::write(blocked.join("keep"), b"not a removable segment file").unwrap();
    let _lock = SetLock::take(&dir).unwrap();
    files::remove_previous(&dir).unwrap();
    let measured = std::cell::RefCell::new(Vec::new());
    let freed = collect_garbage_with_sizes(&dir, |path| {
        measured.borrow_mut().push(path.to_path_buf());
        garbage_bytes(path)
    });
    assert_eq!(freed, expected);
    assert!(blocked.join("keep").exists());
    assert!(measured.into_inner().iter().all(|path| {
        path == &old_generation
            || path == &blocked
            || path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(&old.segments[0].id)
    }));
}

#[test]
fn opened_retirement_without_a_fallback_does_not_reopen_the_generation() {
    let work = TempDir::new("set_retire_no_reopen");
    let dir = work.join("vectors");
    install(&dir, &release(&work, &v29(), None)).unwrap();
    let set = SegmentSet::open(&dir).unwrap();
    let opened = set.opened_generation();
    let segment = set.segments()[0].path().to_path_buf();
    drop(set);
    std::fs::remove_file(segment).unwrap();
    let report =
        retire_previous_for_open_generation(&dir, &opened, &CancellationToken::new()).unwrap();
    assert_eq!(
        (report.generation, report.retired, report.bytes_freed),
        (1, false, 0)
    );
    assert!(retire_previous(&dir).is_err());
}

#[test]
fn retiring_from_an_older_session_keeps_the_fallback() {
    let work = TempDir::new("set_retire_stale_session");
    let dir = two_bases(&work);
    let before = generations_and_segments(&dir);
    let cancel = CancellationToken::new();

    let opened = OpenedGeneration(files::read_pointer(&dir, PREVIOUS).unwrap().unwrap());
    let stale = retire_previous_for_open_generation(&dir, &opened, &cancel).unwrap();
    assert_eq!((stale.generation, stale.retired), (2, false));
    assert_eq!(previous_generation(&dir), 1);
    assert_eq!(generations_and_segments(&dir), before);

    let opened = SegmentSet::open(&dir).unwrap().opened_generation();
    let mut different_set = opened.clone();
    different_set.0.set_sha256 = "0".repeat(64);
    let stale = retire_previous_for_open_generation(&dir, &different_set, &cancel).unwrap();
    assert!(!stale.retired);
    assert_eq!(previous_generation(&dir), 1);

    let live = retire_previous_for_open_generation(&dir, &opened, &cancel).unwrap();
    assert!(live.retired);
}

#[test]
fn retiring_checks_vector_blocks_even_if_current_opens() {
    let work = TempDir::new("set_retire_damaged_payload");
    let dir = two_bases(&work);
    let id = info(&dir).unwrap().unwrap().segments[0].id.clone();
    damage_last_byte(&dir.join(format!("segments/{id}.oxv")));
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 2);
    let opened = set.opened_generation();
    drop(set);
    let before = generations_and_segments(&dir);

    let result = retire_previous_for_open_generation(&dir, &opened, &CancellationToken::new());
    assert!(is_corrupt(result));
    assert_eq!(previous_generation(&dir), 1);
    assert_eq!(generations_and_segments(&dir), before);
}

#[test]
fn cancelled_retirement_keeps_the_fallback() {
    let work = TempDir::new("set_retire_cancelled");
    let dir = two_bases(&work);
    let opened = SegmentSet::open(&dir).unwrap().opened_generation();
    let cancel = CancellationToken::new();
    cancel.cancel();

    let result = retire_previous_for_open_generation(&dir, &opened, &cancel);
    assert!(matches!(result, Err(SemanticSearchError::Cancelled)));
    assert_eq!(previous_generation(&dir), 1);
}

/// `PREVIOUS` is the only generation that opens: retiring it is refused, and the set keeps
/// serving it.
#[test]
fn retiring_is_refused_while_current_does_not_open() {
    fn damage_a_bitmap(dir: &Path) {
        let current = files::read_pointer(dir, CURRENT).unwrap().unwrap();
        let generation = dir.join(files::generation_dir(current.generation));
        let del = std::fs::read_dir(&generation)
            .unwrap()
            .flatten()
            .find(|entry| entry.file_name().to_string_lossy().ends_with(".del"))
            .unwrap()
            .path();
        let mut bytes = std::fs::read(&del).unwrap();
        bytes[20] ^= 1;
        std::fs::write(&del, bytes).unwrap();
    }
    type Damage = fn(&Path);
    let damages: [(&str, Damage); 4] = [
        ("bitmap", damage_a_bitmap),
        ("garbage", |dir| break_current(dir, Broken::Garbage)),
        ("directory", |dir| break_current(dir, Broken::Directory)),
        ("missing", |dir| {
            std::fs::remove_file(dir.join(CURRENT)).unwrap()
        }),
    ];
    for (name, damage) in damages {
        let work = TempDir::new("set_retire_refused");
        let dir = two_bases(&work);
        damage(&dir);
        let before = (on_disk(&dir), generations_and_segments(&dir));
        let refused = retire_previous(&dir);
        assert!(
            matches!(
                refused,
                Err(SemanticSearchError::VectorStore(
                    VectorStoreError::Corrupted { .. }
                ))
            ),
            "{name}: {refused:?}"
        );
        assert_eq!(
            (on_disk(&dir), generations_and_segments(&dir)),
            before,
            "{name}"
        );
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.generation(), 1, "{name}");
        assert!(set.info().recovered_from_previous, "{name}");
    }
}

#[test]
fn retiring_where_nothing_is_installed_is_refused_and_creates_nothing() {
    let work = TempDir::new("set_retire_missing");
    let dir = work.join("vectors");
    let nothing_installed = |dir: &Path| {
        matches!(
            retire_previous(dir),
            Err(SemanticSearchError::Artifact(
                ArtifactError::MetadataUnusable { .. }
            ))
        )
    };
    assert!(nothing_installed(&dir));
    assert!(!dir.exists(), "the lock would have created it");
    std::fs::create_dir(&dir).unwrap();
    assert!(nothing_installed(&dir));
}

/// While an install or a compaction holds the lock, a retirement is refused as they refuse
/// one another, and changes nothing.
#[test]
fn retiring_never_waits_behind_an_install() {
    let work = TempDir::new("set_retire_busy");
    let dir = two_bases(&work);
    let before = (on_disk(&dir), generations_and_segments(&dir));
    let held = files::SetLock::take(&dir).unwrap();
    match retire_previous(&dir) {
        Err(SemanticSearchError::Artifact(ArtifactError::Io { source, .. })) => {
            assert_eq!(source.kind(), std::io::ErrorKind::WouldBlock)
        }
        other => panic!("a locked set must refuse a retirement, got {other:?}"),
    }
    assert_eq!((on_disk(&dir), generations_and_segments(&dir)), before);
    drop(held);
    assert!(retire_previous(&dir).unwrap().retired);
}

/// A crash after `PREVIOUS` is gone and before anything is collected leaves `CURRENT` as it
/// was: the next open serves it and collects what the retirement did not.
#[test]
fn a_crash_while_retiring_leaves_a_set_that_opens() {
    let work = TempDir::new("set_retire_crash");
    let dir = two_bases(&work);
    let answers = everything(&SegmentSet::open(&dir).unwrap(), 9);

    CRASH_AT.with(|crash| crash.set(Some(Step::PreviousRetired)));
    let crashed = retire_previous(&dir);
    CRASH_AT.with(|crash| crash.set(None));
    assert!(
        matches!(
            crashed,
            Err(SemanticSearchError::Artifact(
                ArtifactError::InterruptedInstall { .. }
            ))
        ),
        "{crashed:?}"
    );
    assert!(!dir.join(PREVIOUS).exists());
    assert!(dir.join(files::generation_dir(1)).exists(), "not collected");

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 2);
    assert!(!set.info().recovered_from_previous);
    assert_eq!(everything(&set, 9), answers);
    drop(set);
    let (generations, segments) = generations_and_segments(&dir);
    assert_eq!(generations, BTreeSet::from([files::generation_dir(2)]));
    assert_eq!(segments.len(), 1);
}

/// A `PREVIOUS` that does not read is no fallback: it goes like one that does.
#[test]
fn an_unreadable_previous_is_retired_too() {
    for how in [Broken::Garbage, Broken::Directory] {
        let work = TempDir::new("set_retire_unreadable");
        let dir = two_bases(&work);
        let previous = dir.join(PREVIOUS);
        std::fs::remove_file(&previous).unwrap();
        match how {
            Broken::Garbage => std::fs::write(&previous, b"damaged").unwrap(),
            Broken::Directory => std::fs::create_dir(&previous).unwrap(),
        }
        let report = retire_previous(&dir).unwrap();
        assert_eq!(
            (report.retired, report.retired_generation),
            (true, None),
            "{how:?}"
        );
        assert!(!previous.exists(), "{how:?}");
        assert_eq!(
            generations_and_segments(&dir).0,
            BTreeSet::from([files::generation_dir(2)]),
            "{how:?}"
        );
    }
}

/// A reader of the generation `PREVIOUS` named keeps answering from what it mapped.
#[test]
fn a_reader_of_the_retired_generation_keeps_answering() {
    let work = TempDir::new("set_retire_reader");
    let dir = two_bases(&work);
    let current = std::fs::read(dir.join(CURRENT)).unwrap();
    std::fs::remove_file(dir.join(CURRENT)).unwrap();
    let reader = SegmentSet::open_without_recovery(&dir).unwrap();
    assert_eq!(reader.generation(), 1);
    let answers = everything(&reader, 4);
    files::write_pointer(&dir, CURRENT, &current).unwrap();

    assert!(retire_previous(&dir).unwrap().retired);
    assert_eq!(everything(&reader, 4), answers);
}
