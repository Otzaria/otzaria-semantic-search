//! A set whose base is vectorless answers as the same set with the full base searched
//! through the same IVF index: every scan, filter, delete, named slot, score and decode.

use super::files::{sha256_hex, write_pointer};
use super::*;
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::ivf::faiss::{
    write_test_index, write_test_index_non_residual, write_test_index_trained_on,
};
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::runs::build_runs;
use crate::semantic::ivf::sidecar_paths;
use crate::semantic::ivf::strip::strip_beside;
use crate::semantic::oxv::testing::{key, spec, write_segment, Random, TempDir, TestBook};
use crate::semantic::resolve::BookSet;
use crate::semantic::versioning::{test_identity, test_provenance, StoreIdentity};

const DIM: usize = 16;
const NLIST: usize = 8;
const BOOKS: u64 = 12;
const PER_BOOK: u64 = 150;

fn identity() -> IndexVersion {
    let mut identity = test_identity();
    identity.model.embedding_dim = DIM as u32;
    identity.store = StoreIdentity {
        backend_id: STORE_BACKEND_ID.to_string(),
        store_format_version: 2,
        vector_precision: "f32".to_string(),
        vector_normalization: None,
    };
    identity
}

fn codec() -> Codec {
    Codec::f32(DIM).unwrap()
}

fn vector_of(key: u64) -> Vec<f32> {
    Random(key.wrapping_mul(0x9E37_79B9) ^ 0x7777).unit(DIM)
}

fn book(index: u64) -> String {
    format!("id:{index:03}")
}

/// Base: twelve books of 150 keys, every third book's lines in windows, a few keys shared
/// across books (extras). Delta: keys 0..30 of book 0 gone, ten new keys in a new book, and
/// that book quoting a key of each base book (foreign records).
fn releases(work: &TempDir) -> [(PathBuf, String); 2] {
    let mut base = Vec::new();
    for b in 0..BOOKS {
        let mut entry = TestBook::named(&book(b));
        for line in 0..PER_BOOK {
            let k = b * PER_BOOK + line;
            entry.primary.push((key(k), line as u32, vector_of(k)));
        }
        if b % 3 == 1 {
            entry.windows = (0..PER_BOOK).map(|line| (line % 3) as u8).collect();
        }
        if b > 0 {
            // The first key of the previous book, again further down.
            entry
                .extras
                .push((PER_BOOK as u32 + 1, ((b - 1) * PER_BOOK) as u32));
        }
        base.push(entry);
    }
    let mut quoting = TestBook::named("id:new");
    for (line, k) in (10_000..10_010u64).enumerate() {
        quoting.primary.push((key(k), line as u32, vector_of(k)));
    }
    for b in 0..BOOKS {
        quoting
            .foreign
            .push((key(b * PER_BOOK + 40), 100 + b as u32));
    }
    let gone: Vec<ChunkKey> = (0..30).map(key).collect();

    let mut out = Vec::new();
    for (kind, from, to, books, tombstones) in [
        (PackageKind::Base, 0, 1, base, Vec::new()),
        (PackageKind::Delta, 1, 2, vec![quoting], gone),
    ] {
        let mut spec = spec(kind, from, to);
        spec.identity_digest = identity().identity_digest();
        let path = work.join(&format!("{kind}.oxv"));
        let written = write_segment(&path, spec, codec(), &books, &tombstones);
        let manifest = ReleaseManifest::for_segment(
            &written,
            &identity(),
            codec().params_sha256(),
            test_provenance(),
            "2026-12-18T00:00:00Z".to_string(),
        );
        out.push((path, manifest.to_json()));
    }
    out.try_into().unwrap()
}

/// The base and delta installed at `dir`, an IVF index and runs table beside the base —
/// and, `delta_indexed`, beside the delta, on the base's quantizer — coding residuals or,
/// not `residual`, the vectors themselves.
fn full_set(work: &TempDir, dir: &Path, delta_indexed: bool, residual: bool) {
    for (segment, manifest) in releases(work) {
        install_package(
            dir,
            &InstallSource {
                segment: &segment,
                manifest_json: &manifest,
            },
            &InstallExpectation {
                identity: identity(),
                published_manifest_sha256: None,
            },
            &CancellationToken::new(),
        )
        .unwrap();
    }
    let set = SegmentSet::open(dir).unwrap();
    let base = &set.segments()[0];
    let vectors = decoded(base);
    let (index, runs) = sidecar_paths(base.path());
    let write = if residual {
        write_test_index_trained_on
    } else {
        write_test_index_non_residual
    };
    write(&index, DIM, NLIST, &vectors, &vectors);
    let layout = IvfLayout::open(&index).unwrap();
    assert_eq!(layout.by_residual(), residual);
    build_runs(&layout, base).unwrap().write(&runs).unwrap();
    if delta_indexed {
        let delta = &set.segments()[1];
        let (index, runs) = sidecar_paths(delta.path());
        write(&index, DIM, NLIST, &vectors, &decoded(delta));
        let layout = IvfLayout::open(&index).unwrap();
        build_runs(&layout, delta).unwrap().write(&runs).unwrap();
    }
}

/// A copy of the set at `from` in `to`, its base replaced by its vectorless form, and no
/// PREVIOUS to fall back to.
fn vectorless_copy(from: &Path, to: &Path) {
    copy_dir(from, to);
    fs::remove_file(to.join(PREVIOUS)).unwrap();
    let pointer = read_pointer(to, CURRENT).unwrap().unwrap();
    let mut document = read_generation(to, &pointer).unwrap();
    let base = Segment::open(&to.join(&document.segments[0].file)).unwrap();
    let stripped = strip_beside(&base, &to.join(SEGMENTS_DIR)).unwrap();
    let id = hex(&stripped.segment.segment_id);
    let entry = &mut document.segments[0];
    let generation = to.join(generation_dir(pointer.generation));
    let del = format!("{id}.del");
    fs::rename(generation.join(&entry.del.file), generation.join(&del)).unwrap();
    entry.del.file = del;
    entry.id = id.clone();
    entry.file = format!("{SEGMENTS_DIR}/{id}.oxv");
    entry.sha256 = hex(&stripped.segment.sha256);
    entry.size = stripped.segment.size;
    document.stats.bytes = document.segments.iter().map(|entry| entry.size).sum();
    let bytes = serde_json::to_vec_pretty(&document).unwrap();
    fs::write(to.join(&pointer.set), &bytes).unwrap();
    let pointer = Pointer {
        set_sha256: sha256_hex(&bytes),
        ..pointer
    };
    write_pointer(to, CURRENT, &serde_json::to_vec(&pointer).unwrap()).unwrap();
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

struct Pair {
    _work: TempDir,
    full: SegmentSet,
    vectorless: SegmentSet,
    full_dir: PathBuf,
    vectorless_dir: PathBuf,
}

fn pair(name: &str) -> Pair {
    pair_with(name, false, true)
}

fn pair_with(name: &str, delta_indexed: bool, residual: bool) -> Pair {
    let work = TempDir::new(name);
    let (full_dir, vectorless_dir) = (work.join("full"), work.join("vectorless"));
    full_set(&work, &full_dir, delta_indexed, residual);
    vectorless_copy(&full_dir, &vectorless_dir);
    let full = SegmentSet::open(&full_dir).unwrap();
    let vectorless = SegmentSet::open(&vectorless_dir).unwrap();
    assert!(full.segments()[0].has_vectors());
    assert!(!vectorless.segments()[0].has_vectors());
    let indexed = 1 + usize::from(delta_indexed);
    assert_eq!(
        (full.ivf_segments(), vectorless.ivf_segments()),
        (indexed, indexed)
    );
    assert_eq!(full.info().slots_dead, 30);
    Pair {
        _work: work,
        full,
        vectorless,
        full_dir,
        vectorless_dir,
    }
}

fn request(top_k: usize, books: Option<&BookSet>) -> ScanRequest<'_> {
    ScanRequest {
        top_k,
        books,
        threads: 2,
        window_penalty: 0.03,
    }
}

fn scans(
    set: &SegmentSet,
    query: &[f32],
    request: &ScanRequest<'_>,
    also: &[SlotRef],
) -> Vec<VectorHit> {
    set.scan_with(query, request, also, &CancellationToken::new())
        .unwrap()
}

#[test]
fn every_search_of_a_vectorless_base_answers_as_the_full_one() {
    every_search_answers_as_the_full_one(pair("vectorless_searches"));
}

/// [`every_search_of_a_vectorless_base_answers_as_the_full_one`], its codes of the vectors
/// themselves.
#[test]
fn every_search_of_a_non_residual_vectorless_base_answers_as_the_full_one() {
    every_search_answers_as_the_full_one(pair_with("vectorless_searches_nr", false, false));
}

fn every_search_answers_as_the_full_one(pair: Pair) {
    let cancel = CancellationToken::new();
    let quoting: BookSet = ["id:new"].into_iter().collect();
    let filters: Vec<Option<BookSet>> = vec![
        None,
        Some([book(0)].into_iter().collect()),
        Some([book(2), book(7)].into_iter().collect()),
        Some(quoting.clone()),
        Some((0..BOOKS).map(book).collect()),
    ];
    let mut random = Random(77);
    let mut gathered = 0;
    for _ in 0..6 {
        let query = random.unit(DIM);
        for books in &filters {
            for top_k in [5, 40, 5_000] {
                let request = request(top_k, books.as_ref());
                let full = scans(&pair.full, &query, &request, &[]);
                let vectorless = scans(&pair.vectorless, &query, &request, &[]);
                assert_eq!(full, vectorless, "top {top_k} under {:?}", books.is_some());
                assert!(full.iter().all(|hit| !(0..30).any(|k| hit.key == key(k))));
                if books.as_ref() == Some(&quoting) {
                    // The base slots the new book quotes, gathered one by one.
                    gathered += full.iter().filter(|hit| hit.seg == 0).count();
                }
            }
        }
        // Slots named besides a filter: the scan's own best, and slots of other books.
        let named: Vec<SlotRef> = scans(&pair.full, &query, &request(60, None), &[])
            .iter()
            .map(|hit| SlotRef {
                seg: hit.seg,
                slot: hit.slot,
                key: hit.key,
            })
            .chain((0..5).map(|slot| SlotRef {
                seg: 0,
                slot,
                key: pair.full.segments()[0].key(slot),
            }))
            .collect();
        let filter: BookSet = [book(4)].into_iter().collect();
        let request = request(20, Some(&filter));
        let full = scans(&pair.full, &query, &request, &named);
        assert!(full.len() > 20, "named slots are merged in");
        assert_eq!(full, scans(&pair.vectorless, &query, &request, &named));

        let queries = [query.as_slice(), &random.unit(DIM)];
        assert_eq!(
            pair.full
                .score_slots_many(&queries, &named, 0.03, &cancel)
                .unwrap(),
            pair.vectorless
                .score_slots_many(&queries, &named, 0.03, &cancel)
                .unwrap()
        );
        assert_eq!(
            pair.full
                .score_selected_slots_many(&queries, &named, &cancel)
                .unwrap(),
            pair.vectorless
                .score_selected_slots_many(&queries, &named, &cancel)
                .unwrap()
        );
        let (mut a, mut b) = (vec![0f32; DIM], vec![0f32; DIM]);
        for slot in &named {
            assert_eq!(
                pair.full.decode_slot(slot, &mut a),
                pair.vectorless.decode_slot(slot, &mut b)
            );
            assert_eq!(a, b);
        }
    }
    assert!(gathered > 0, "foreign records gathered base slots");
}

#[test]
fn a_vectorless_base_is_searched_through_its_index_with_ivf_searches_off() {
    let mut pair = pair("vectorless_ivf_off");
    let query = Random(5).unit(DIM);
    let filter: BookSet = ["id:new", &book(3)].into_iter().collect();
    for books in [None, Some(&filter)] {
        let request = request(50, books);
        let on = scans(&pair.vectorless, &query, &request, &[]);
        pair.vectorless.set_use_ivf(false);
        assert_eq!(on, scans(&pair.vectorless, &query, &request, &[]));
        pair.vectorless.set_use_ivf(true);
    }
    pair.full.set_use_ivf(false);
    assert_ne!(
        scans(&pair.full, &query, &request(50, None), &[]),
        scans(&pair.vectorless, &query, &request(50, None), &[]),
        "the full base is scanned exactly, on its own scale"
    );
}

#[test]
fn a_vectorless_base_without_its_index_does_not_open() {
    let pair = pair("vectorless_no_index");
    let base = pair.vectorless.segments()[0].path().to_path_buf();
    let dir = pair.vectorless_dir.clone();
    drop(pair.vectorless);
    let (index, runs) = sidecar_paths(&base);
    let refusal = |what: &str| match SegmentSet::open(&dir) {
        Err(SemanticSearchError::VectorStore(VectorStoreError::OpenFailed { reason }))
        | Err(SemanticSearchError::VectorStore(VectorStoreError::Corrupted { reason })) => {
            assert!(
                reason.contains("keeps its vectors in its IVF index"),
                "{what}: {reason}"
            );
        }
        Err(other) => panic!("{what}: {other}"),
        Ok(_) => panic!("{what}: it opened"),
    };

    let held = runs.with_extension("held");
    fs::rename(&runs, &held).unwrap();
    refusal("no runs table");
    fs::rename(&held, &runs).unwrap();
    fs::rename(&index, index.with_extension("held")).unwrap();
    refusal("no index");
}

/// With a delta that has no index — or none on its base's quantizer — the codes cannot be
/// carried over, and a set holding a vectorless segment is not compacted.
#[test]
fn a_vectorless_set_whose_indexes_cannot_be_carried_over_is_not_compacted() {
    let pair = pair("vectorless_compact_refused");
    let dir = pair.vectorless_dir.clone();
    drop(pair.vectorless);
    let policy = CompactionPolicy {
        force: true,
        ..CompactionPolicy::default()
    };
    match compact(&dir, &policy, None, &CancellationToken::new()) {
        Err(SemanticSearchError::VectorStore(VectorStoreError::CommitFailed { reason })) => {
            assert!(reason.contains("cannot be carried over"), "{reason}");
            assert!(reason.contains("has no IVF index"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    assert!(SegmentSet::open(&dir).is_ok(), "the set is left as it was");
}

/// A vectorless base and a delta indexed on its quantizer compact into one vectorless
/// segment, its index carried over code for code: it answers as the full set compacted
/// alike, whose index is carried over too.
#[test]
fn a_vectorless_set_compacts_into_a_vectorless_segment_with_its_codes_carried_over() {
    compacts_with_codes_carried_over(pair_with("vectorless_compact", true, true));
}

/// [`a_vectorless_set_compacts_into_a_vectorless_segment_with_its_codes_carried_over`], its
/// codes of the vectors themselves.
#[test]
fn a_non_residual_vectorless_set_compacts_with_its_codes_carried_over() {
    compacts_with_codes_carried_over(pair_with("vectorless_compact_nr", true, false));
}

fn compacts_with_codes_carried_over(pair: Pair) {
    let by_residual = |set: &SegmentSet| {
        IvfLayout::open(&sidecar_paths(set.segments()[0].path()).0)
            .unwrap()
            .by_residual()
    };
    let residual = by_residual(&pair.full);
    let (full_dir, vectorless_dir) = (pair.full_dir.clone(), pair.vectorless_dir.clone());
    drop(pair.full);
    drop(pair.vectorless);
    let policy = CompactionPolicy {
        force: true,
        ..CompactionPolicy::default()
    };
    let cancel = CancellationToken::new();
    for dir in [&full_dir, &vectorless_dir] {
        let report = compact(dir, &policy, None, &cancel).unwrap();
        assert!(report.compacted);
        assert_eq!(report.slots_after, BOOKS * PER_BOOK + 10 - 30);
    }
    let full = SegmentSet::open(&full_dir).unwrap();
    let vectorless = SegmentSet::open(&vectorless_dir).unwrap();
    assert_eq!((full.segments().len(), vectorless.segments().len()), (1, 1));
    assert!(full.segments()[0].has_vectors());
    assert!(!vectorless.segments()[0].has_vectors());
    assert_eq!((full.ivf_segments(), vectorless.ivf_segments()), (1, 1));
    assert_eq!(
        (by_residual(&full), by_residual(&vectorless)),
        (residual, residual)
    );
    assert_ne!(
        full.segments()[0].segment_id(),
        vectorless.segments()[0].segment_id()
    );
    let binding = vectorless.segments()[0].ivf_binding().unwrap();
    assert_eq!(binding.source_segment_id, [0; 16]);
    vectorless.segments()[0]
        .verify_blocks(&cancel, |_| {})
        .unwrap();

    let filter: BookSet = ["id:new", &book(6)].into_iter().collect();
    let mut random = Random(17);
    for _ in 0..4 {
        let query = random.unit(DIM);
        for books in [None, Some(&filter)] {
            for top_k in [10, 5_000] {
                let request = request(top_k, books);
                assert_eq!(
                    scans(&full, &query, &request, &[]),
                    scans(&vectorless, &query, &request, &[])
                );
            }
        }
    }
}

/// Reranked, a full indexed base scores every slot from its own vectors: its hits, under
/// every filter here (all lists probed), the scores of named slots and their decodes are the
/// exact scan's. A vectorless base has nothing to rescore from: its set — vectorless base,
/// full delta — answers reranked as it does without.
#[test]
fn reranked_a_full_base_scores_as_the_exact_scan_and_a_vectorless_one_as_before() {
    let mut pair = pair("vectorless_rerank");
    let work = TempDir::new("vectorless_rerank_exact");
    let exact_dir = work.join("exact");
    copy_dir(&pair.full_dir, &exact_dir);
    let mut exact = SegmentSet::open(&exact_dir).unwrap();
    exact.set_use_ivf(false);
    pair.full.set_ivf_rerank(true);
    let cancel = CancellationToken::new();
    let filters: Vec<Option<BookSet>> = vec![
        None,
        Some([book(2), book(7)].into_iter().collect()),
        Some(["id:new"].into_iter().collect()),
    ];
    let mut random = Random(91);
    for _ in 0..4 {
        let query = random.unit(DIM);
        let named: Vec<SlotRef> = scans(&exact, &query, &request(60, None), &[])
            .iter()
            .map(|hit| SlotRef {
                seg: hit.seg,
                slot: hit.slot,
                key: hit.key,
            })
            .collect();
        for books in &filters {
            for top_k in [5, 40, 5_000] {
                let request = request(top_k, books.as_ref());
                assert_eq!(
                    scans(&pair.full, &query, &request, &named),
                    scans(&exact, &query, &request, &named)
                );
                let plain = scans(&pair.vectorless, &query, &request, &named);
                pair.vectorless.set_ivf_rerank(true);
                assert_eq!(scans(&pair.vectorless, &query, &request, &named), plain);
                pair.vectorless.set_ivf_rerank(false);
            }
        }
        let queries = [query.as_slice()];
        assert_eq!(
            pair.full
                .score_slots_many(&queries, &named, 0.03, &cancel)
                .unwrap(),
            exact
                .score_slots_many(&queries, &named, 0.03, &cancel)
                .unwrap()
        );
        assert_eq!(
            pair.full
                .score_selected_slots_many(&queries, &named, &cancel)
                .unwrap(),
            exact
                .score_selected_slots_many(&queries, &named, &cancel)
                .unwrap()
        );
        let (mut a, mut b) = (vec![0f32; DIM], vec![0f32; DIM]);
        for slot in &named {
            assert!(pair.full.decode_slot(slot, &mut a) && exact.decode_slot(slot, &mut b));
            assert_eq!(a, b);
        }
    }
}

/// A release as published, and the index its manifest names.
struct Published {
    segment: PathBuf,
    json: String,
    index: PathBuf,
    id: String,
}

impl Published {
    fn source(&self) -> InstallSource<'_> {
        InstallSource {
            segment: &self.segment,
            manifest_json: &self.json,
        }
    }

    fn files(&self) -> IvfFiles<'_> {
        IvfFiles {
            index: &self.index,
            rotation: None,
        }
    }
}

fn expectation() -> InstallExpectation {
    InstallExpectation {
        identity: identity(),
        published_manifest_sha256: None,
    }
}

/// The release of the segment at `path` — the full segment, or, `vectorless`, its stripped
/// form — with an index beside it, written on first use: trained on its own vectors, or on
/// `train`, as a delta's on its base's quantizer — named through `release_with_ivf`.
fn publish(work: &TempDir, path: &Path, vectorless: bool, train: Option<&[f32]>) -> Published {
    use crate::distribution::assemble::{release_with_ivf, RELEASE_FILE, SEGMENT_FILE};
    let full = Segment::open(path).unwrap();
    let (index, _) = sidecar_paths(path);
    if !index.exists() {
        let vectors = decoded(&full);
        write_test_index_trained_on(&index, DIM, NLIST, train.unwrap_or(&vectors), &vectors);
    }
    let name = format!(
        "release-{}-{}",
        full.kind(),
        if vectorless { "vectorless" } else { "full" }
    );
    let release_dir = work.join(&name);
    fs::create_dir_all(&release_dir).unwrap();
    let (written, index) = if vectorless {
        let stripped = strip_beside(&full, &release_dir).unwrap();
        (stripped.segment, stripped.index)
    } else {
        let mut spec = spec(
            full.kind(),
            full.from_library_version(),
            full.to_library_version(),
        );
        spec.identity_digest = identity().identity_digest();
        let path = release_dir.join("full.oxv");
        fs::copy(full.path(), &path).unwrap();
        let segment = Segment::open(&path).unwrap();
        let written = crate::semantic::oxv::writer::WrittenSegment {
            path: path.clone(),
            size: segment.size(),
            sha256: sha256_bytes(&fs::read(&path).unwrap()),
            segment_id: segment.segment_id(),
            spec,
            counts: segment.counts(),
            clipped_components: 0,
        };
        (written, index)
    };
    let segment = release_dir.join(SEGMENT_FILE);
    fs::copy(&written.path, &segment).unwrap();
    let manifest = ReleaseManifest::for_segment(
        &written,
        &identity(),
        codec().params_sha256(),
        test_provenance(),
        "2026-12-18T00:00:00Z".to_string(),
    );
    let release = release_dir.join(RELEASE_FILE);
    fs::write(&release, manifest.to_json()).unwrap();
    let (manifest, _) = release_with_ivf(&release, &index, None, &release).unwrap();
    Published {
        segment,
        json: fs::read_to_string(&release).unwrap(),
        index,
        id: manifest.segment_id,
    }
}

/// A base release, its index beside it, installed at `dir` with its index: the full base
/// itself, through `install_package` and then `install_ivf`, or, `vectorless`, its stripped
/// form, refused without its index and installed with it in one install. Returns the
/// installed segment's id.
fn install_release(work: &TempDir, base: &Path, dir: &Path, vectorless: bool) -> String {
    use crate::semantic::segment_set::{install_ivf, IvfSource};
    let release = publish(work, base, vectorless, None);
    let cancel = CancellationToken::new();
    if vectorless {
        let refused = install_package(dir, &release.source(), &expectation(), &cancel);
        assert!(
            matches!(
                refused,
                Err(SemanticSearchError::Artifact(
                    ArtifactError::PayloadMissing { .. }
                ))
            ),
            "{refused:?}"
        );
        assert!(!dir.join(CURRENT).exists(), "nothing published");
        let report = install_package_with_ivf(
            dir,
            &release.source(),
            &release.files(),
            &expectation(),
            &cancel,
        )
        .unwrap();
        assert!(report.ivf.unwrap().runs > 0);
        return release.id;
    }
    install_package(dir, &release.source(), &expectation(), &cancel).unwrap();
    install_ivf(
        dir,
        &IvfSource {
            segment_id: &release.id,
            index: &release.index,
            rotation: None,
        },
        &cancel,
    )
    .unwrap();
    release.id
}

fn decoded(segment: &Segment) -> Vec<f32> {
    (0..segment.slot_count())
        .flat_map(|slot| {
            segment
                .vector(slot)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).into()
}

/// A vectorless base is released with the index it names, installed, refused until its
/// index is, and then answers as the full base released and installed with the same index.
#[test]
fn a_vectorless_release_installs_with_its_index_and_answers_as_the_full_one() {
    let work = TempDir::new("vectorless_release");
    let (full_dir, vectorless_dir) = (work.join("full"), work.join("vectorless"));
    let [(base, _), _] = releases(&work);
    install_release(&work, &base, &full_dir, false);
    let id = install_release(&work, &base, &vectorless_dir, true);
    let full = SegmentSet::open(&full_dir).unwrap();
    let vectorless = SegmentSet::open(&vectorless_dir).unwrap();
    assert!(!vectorless.segments()[0].has_vectors());
    assert_eq!(hex(&vectorless.segments()[0].segment_id()), id);
    let filter: BookSet = [book(1), book(5)].into_iter().collect();
    let mut random = Random(13);
    for books in [None, Some(&filter)] {
        let query = random.unit(DIM);
        assert_eq!(
            scans(&full, &query, &request(50, books), &[]),
            scans(&vectorless, &query, &request(50, books), &[])
        );
    }
}

/// A vectorless base's runs table that a scrub finds damaged is set aside: with nothing
/// else to hold its vectors, the generation no longer opens, until `install_ivf` builds the
/// table again.
#[test]
fn a_scrub_sets_a_vectorless_segments_damaged_runs_table_aside_until_its_index_is_installed() {
    use crate::semantic::segment_set::{install_ivf, IvfSource};
    let work = TempDir::new("vectorless_scrub_runs");
    let dir = work.join("vectorless");
    let [(base, _), _] = releases(&work);
    let id = install_release(&work, &base, &dir, true);
    let cancel = CancellationToken::new();
    scrub(&dir, &cancel).unwrap();
    let segment = dir.join(SEGMENTS_DIR).join(format!("{id}.oxv"));
    let runs = sidecar_paths(&segment).1;
    crate::semantic::ivf::runs::tests::scramble(&runs, 6);
    {
        let set = SegmentSet::open(&dir).unwrap();
        let query = Random(14).unit(DIM);
        let filter: BookSet = [book(2)].into_iter().collect();
        for books in [None, Some(&filter)] {
            match set.scan(&query, &request(20, books), &cancel) {
                Ok(_) | Err(VectorStoreError::Corrupted { .. }) => {}
                Err(other) => panic!("{other}"),
            }
        }
    }

    match scrub(&dir, &cancel) {
        Err(SemanticSearchError::VectorStore(VectorStoreError::Corrupted { reason })) => {
            assert!(reason.contains("runs table"), "{reason}")
        }
        other => panic!("{other:?}"),
    }
    assert!(!runs.exists());
    match SegmentSet::open(&dir) {
        Err(SemanticSearchError::VectorStore(
            VectorStoreError::OpenFailed { reason } | VectorStoreError::Corrupted { reason },
        )) => assert!(
            reason.contains("keeps its vectors in its IVF index"),
            "{reason}"
        ),
        other => panic!("opened without its runs table: {other:?}"),
    }

    let index = work
        .join("release-base-vectorless")
        .join(format!("{id}.ivf.faiss"));
    install_ivf(
        &dir,
        &IvfSource {
            segment_id: &id,
            index: &index,
            rotation: None,
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(SegmentSet::open(&dir).unwrap().ivf_segments(), 1);
    scrub(&dir, &cancel).unwrap();
}

/// Neither `release-ivf` nor the install takes for a vectorless segment an index other
/// than the one it names.
#[test]
fn a_vectorless_segment_takes_no_other_index() {
    use crate::distribution::assemble::{release_with_ivf, RELEASE_FILE, SEGMENT_FILE};
    use crate::semantic::segment_set::{ReleaseIvf, ReleaseSegment};
    let work = TempDir::new("vectorless_other_index");
    let [(base, _), _] = releases(&work);
    let full = Segment::open(&base).unwrap();
    let (index, _) = sidecar_paths(&base);
    write_test_index(&index, DIM, NLIST, &decoded(&full));
    let release_dir = work.join("release");
    fs::create_dir_all(&release_dir).unwrap();
    let stripped = strip_beside(&full, &release_dir).unwrap();
    let other = work.join("other.ivf.faiss");
    write_test_index(&other, DIM, NLIST / 2, &decoded(&full));

    let segment_path = release_dir.join(SEGMENT_FILE);
    fs::copy(&stripped.segment.path, &segment_path).unwrap();
    let mut manifest = ReleaseManifest::for_segment(
        &stripped.segment,
        &identity(),
        codec().params_sha256(),
        test_provenance(),
        "2026-12-18T00:00:00Z".to_string(),
    );
    let release = release_dir.join(RELEASE_FILE);
    fs::write(&release, manifest.to_json()).unwrap();
    let error = release_with_ivf(&release, &other, None, &release)
        .unwrap_err()
        .to_string();
    assert!(error.contains("vectorless"), "{error}");

    // A manifest written by hand for the other index.
    let bytes = fs::read(&other).unwrap();
    manifest.ivf = Some(ReleaseIvf {
        index: ReleaseSegment {
            sha256: sha256_hex(&bytes),
            size: bytes.len() as u64,
        },
        nlist: (NLIST / 2) as u32,
        rotation: None,
        base_segment_id: None,
    });
    let dir = work.join("vectors");
    let json = manifest.to_json();
    let error = install_package_with_ivf(
        &dir,
        &InstallSource {
            segment: &segment_path,
            manifest_json: &json,
        },
        &IvfFiles {
            index: &other,
            rotation: None,
        },
        &expectation(),
        &CancellationToken::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("vectorless"), "{error}");
    assert!(!dir.join(CURRENT).exists(), "nothing published");
    assert!(
        SegmentSet::open(&dir).is_err(),
        "still nothing to search it by"
    );
}

/// Every point an install with an index can be cut off at.
const STEPS: [install::Step; 6] = [
    install::Step::Staged,
    install::Step::IvfPlaced,
    install::Step::Moved,
    install::Step::GenerationWritten,
    install::Step::PreviousWritten,
    install::Step::CurrentFlipped,
];

/// `release` installed with its index at `dir`, cut off at `step` as a crash would cut it.
fn install_cut_off(step: install::Step, dir: &Path, release: &Published) {
    install::CRASH_AT.with(|crash| crash.set(Some(step)));
    let cut = install_package_with_ivf(
        dir,
        &release.source(),
        &release.files(),
        &expectation(),
        &CancellationToken::new(),
    );
    install::CRASH_AT.with(|crash| crash.set(None));
    assert!(
        matches!(
            cut,
            Err(SemanticSearchError::Artifact(
                ArtifactError::InterruptedInstall { .. }
            ))
        ),
        "{step:?}: {cut:?}"
    );
}

/// The files of segment `id` in the set at `dir`.
fn files_of(dir: &Path, id: &str) -> Vec<String> {
    fs::read_dir(dir.join(SEGMENTS_DIR))
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .filter(|name| name.starts_with(id))
        .collect()
}

/// Over a live generation, a vectorless release is refused without its index, with one
/// damaged, cut short or not the one it names, with a rotation it was not built with, or by
/// a release that names no index — and the set stays as it was: the same generation opens,
/// and nothing of the release is left in it. Then the release, whole, installs.
#[test]
fn a_vectorless_release_without_its_own_whole_index_is_refused_and_nothing_is_published() {
    use crate::semantic::segment_set::{ReleaseIvf, ReleaseSegment};
    let work = TempDir::new("vectorless_install_refusals");
    let dir = work.join("vectors");
    let [(base, _), _] = releases(&work);
    install_release(&work, &base, &dir, false);
    let release = publish(&work, &base, true, None);
    let cancel = CancellationToken::new();
    let unchanged = |what: &str| {
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.generation(), 1, "{what}");
        assert!(set.segments()[0].has_vectors(), "{what}");
        assert_eq!(set.ivf_segments(), 1, "{what}");
        drop(set);
        assert_eq!(files_of(&dir, &release.id), Vec::<String>::new(), "{what}");
        assert!(!dir.join(STAGING_DIR).exists(), "{what}");
    };
    let with = |json: &str, index: &Path, rotation: Option<&Path>| {
        install_package_with_ivf(
            &dir,
            &InstallSource {
                segment: &release.segment,
                manifest_json: json,
            },
            &IvfFiles { index, rotation },
            &expectation(),
            &cancel,
        )
        .map(|_| ())
    };
    let artifact_error = |result: Result<(), SemanticSearchError>| match result {
        Err(SemanticSearchError::Artifact(error)) => error,
        other => panic!("{other:?}"),
    };

    let error = artifact_error(
        install_package(&dir, &release.source(), &expectation(), &cancel).map(|_| ()),
    );
    assert!(
        matches!(&error, ArtifactError::PayloadMissing { payload } if payload.contains(&release.id)),
        "{error}"
    );
    unchanged("no index");

    let mut bytes = fs::read(&release.index).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    let damaged = work.join("damaged.ivf.faiss");
    fs::write(&damaged, &bytes).unwrap();
    let error = artifact_error(with(&release.json, &damaged, None));
    assert!(
        matches!(error, ArtifactError::PayloadChecksumFailed { .. }),
        "{error}"
    );
    unchanged("a damaged index");

    let short = work.join("short.ivf.faiss");
    fs::write(&short, &bytes[..last]).unwrap();
    let error = artifact_error(with(&release.json, &short, None));
    assert!(
        matches!(error, ArtifactError::ManifestDisagreesWithPayload { .. }),
        "{error}"
    );
    unchanged("an index cut short");

    // A manifest that names another index, as one written by hand could.
    let full = Segment::open(&base).unwrap();
    let other = work.join("other.ivf.faiss");
    write_test_index(&other, DIM, NLIST / 2, &decoded(&full));
    let mut foreign: ReleaseManifest = serde_json::from_str(&release.json).unwrap();
    let other_bytes = fs::read(&other).unwrap();
    foreign.ivf = Some(ReleaseIvf {
        index: ReleaseSegment {
            sha256: sha256_hex(&other_bytes),
            size: other_bytes.len() as u64,
        },
        nlist: (NLIST / 2) as u32,
        rotation: None,
        base_segment_id: None,
    });
    let error = artifact_error(with(&foreign.to_json(), &other, None));
    assert!(error.to_string().contains("vectorless"), "{error}");
    unchanged("another index");

    let error = artifact_error(with(&release.json, &release.index, Some(&release.index)));
    assert!(error.to_string().contains("without a rotation"), "{error}");
    unchanged("a rotation it has none of");

    let mut unnamed: ReleaseManifest = serde_json::from_str(&release.json).unwrap();
    unnamed.ivf = None;
    let error = artifact_error(with(&unnamed.to_json(), &release.index, None));
    assert!(
        matches!(error, ArtifactError::MetadataUnusable { .. }),
        "{error}"
    );
    unchanged("a release that names no index");

    with(&release.json, &release.index, None).unwrap();
    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.generation(), 2);
    assert!(!set.segments()[0].has_vectors());
    assert_eq!(set.ivf_segments(), 1);
    assert!(fs::read(&release.index).is_ok(), "a copy was taken");
}

/// A vectorless base installed with its index over a full one, cut off at any step, leaves
/// the full generation or the vectorless one — each opening with its index — and nothing of
/// the release when it is the full one; the install, repeated, lands.
#[test]
fn a_vectorless_base_cut_off_at_any_step_leaves_the_old_generation_or_the_new() {
    for step in STEPS {
        let work = TempDir::new("vectorless_install_crash");
        let dir = work.join("vectors");
        let [(base, _), _] = releases(&work);
        install_release(&work, &base, &dir, false);
        let release = publish(&work, &base, true, None);
        install_cut_off(step, &dir, &release);

        let flipped = step == install::Step::CurrentFlipped;
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.generation(), if flipped { 2 } else { 1 }, "{step:?}");
        assert_eq!(set.segments()[0].has_vectors(), !flipped, "{step:?}");
        assert_eq!(set.ivf_segments(), 1, "{step:?}");
        assert!(!set.info().recovered_from_previous, "{step:?}");
        drop(set);
        if !flipped {
            assert_eq!(
                files_of(&dir, &release.id),
                Vec::<String>::new(),
                "{step:?}"
            );
        }

        install_package_with_ivf(
            &dir,
            &release.source(),
            &release.files(),
            &expectation(),
            &CancellationToken::new(),
        )
        .unwrap();
        let set = SegmentSet::open(&dir).unwrap();
        assert!(!set.segments()[0].has_vectors(), "{step:?}");
        assert_eq!(set.ivf_segments(), 1, "{step:?}");
    }
}

/// A vectorless delta on a vectorless base: refused without its index, and installed with
/// it in one install — cut off at any step, the base's generation still opens, with its
/// index, or the delta's does, with both.
#[test]
fn a_vectorless_delta_on_a_vectorless_base_installs_with_its_index_or_not_at_all() {
    for step in STEPS {
        let work = TempDir::new("vectorless_delta_install");
        let dir = work.join("vectors");
        let [(base, _), (delta, _)] = releases(&work);
        install_release(&work, &base, &dir, true);
        let train = decoded(&Segment::open(&base).unwrap());
        let release = publish(&work, &delta, true, Some(&train));
        let cancel = CancellationToken::new();
        let stands = |what: String, generation: u64, segments: usize| {
            let set = SegmentSet::open(&dir).unwrap();
            assert_eq!(
                (
                    set.generation(),
                    set.segments().len(),
                    set.ivf_segments(),
                    set.info().library_version
                ),
                (generation, segments, segments, segments as u32),
                "{what}"
            );
            assert!(set.segments().iter().all(|segment| !segment.has_vectors()));
            assert!(!set.info().recovered_from_previous, "{what}");
        };

        let refused = install_package(&dir, &release.source(), &expectation(), &cancel);
        assert!(
            matches!(
                refused,
                Err(SemanticSearchError::Artifact(
                    ArtifactError::PayloadMissing { .. }
                ))
            ),
            "{refused:?}"
        );
        stands(format!("{step:?}: without its index"), 1, 1);

        install_cut_off(step, &dir, &release);
        let flipped = step == install::Step::CurrentFlipped;
        if flipped {
            stands(format!("{step:?}"), 2, 2);
        } else {
            stands(format!("{step:?}"), 1, 1);
            assert_eq!(
                files_of(&dir, &release.id),
                Vec::<String>::new(),
                "{step:?}"
            );
        }

        let report = install_package_with_ivf(
            &dir,
            &release.source(),
            &release.files(),
            &expectation(),
            &cancel,
        )
        .unwrap();
        assert_eq!(report.already_applied, flipped, "{step:?}");
        assert_eq!(report.ivf.is_some(), !flipped, "{step:?}");
        stands(format!("{step:?}: repeated"), 2, 2);
    }
}

/// A vectorless base and delta, each installed with its index, answer as the full base and
/// delta installed with the same indexes in one install each.
#[test]
fn a_vectorless_base_and_delta_answer_as_the_full_ones_installed_with_the_same_indexes() {
    let work = TempDir::new("vectorless_delta_answers");
    let [(base, _), (delta, _)] = releases(&work);
    let train = decoded(&Segment::open(&base).unwrap());
    let cancel = CancellationToken::new();
    let mut sets = Vec::new();
    for vectorless in [false, true] {
        let dir = work.join(if vectorless { "vectorless" } else { "full" });
        for release in [
            publish(&work, &base, vectorless, None),
            publish(&work, &delta, vectorless, Some(&train)),
        ] {
            let report = install_package_with_ivf(
                &dir,
                &release.source(),
                &release.files(),
                &expectation(),
                &cancel,
            )
            .unwrap();
            assert!(report.ivf.unwrap().runs > 0);
        }
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.ivf_segments(), 2);
        assert!(set
            .segments()
            .iter()
            .all(|segment| segment.has_vectors() != vectorless));
        sets.push(set);
    }
    let filter: BookSet = [book(0), book(4)].into_iter().collect();
    let mut random = Random(21);
    for books in [None, Some(&filter)] {
        let query = random.unit(DIM);
        assert_eq!(
            scans(&sets[0], &query, &request(40, books), &[]),
            scans(&sets[1], &query, &request(40, books), &[])
        );
    }
}

/// A segment and an index the host left in `incoming/` are verified where they lie and
/// taken as they are placed; an install that fails after that gives both back.
#[test]
fn downloads_in_incoming_are_taken_with_the_segment_and_given_back_when_the_install_fails() {
    let work = TempDir::new("vectorless_incoming");
    let dir = work.join("vectors");
    let [(base, _), _] = releases(&work);
    install_release(&work, &base, &dir, false);
    let release = publish(&work, &base, true, None);
    let incoming = incoming_dir(&dir);
    fs::create_dir_all(&incoming).unwrap();
    let (segment, index) = (incoming.join("base.oxv"), incoming.join("base.ivf.faiss"));
    fs::copy(&release.segment, &segment).unwrap();
    fs::copy(&release.index, &index).unwrap();
    let source = InstallSource {
        segment: &segment,
        manifest_json: &release.json,
    };
    let files = IvfFiles {
        index: &index,
        rotation: None,
    };
    let cancel = CancellationToken::new();

    for step in [install::Step::IvfPlaced, install::Step::GenerationWritten] {
        install::CRASH_AT.with(|crash| crash.set(Some(step)));
        let failed = install_package_with_ivf(&dir, &source, &files, &expectation(), &cancel);
        install::CRASH_AT.with(|crash| crash.set(None));
        assert!(failed.is_err(), "{step:?}");
        assert!(segment.exists() && index.exists(), "{step:?}: given back");
        assert_eq!(SegmentSet::open(&dir).unwrap().generation(), 1, "{step:?}");
        assert_eq!(
            files_of(&dir, &release.id),
            Vec::<String>::new(),
            "{step:?}"
        );
    }

    let report = install_package_with_ivf(&dir, &source, &files, &expectation(), &cancel).unwrap();
    assert!(report.ivf.is_some());
    assert!(!segment.exists() && !index.exists(), "taken");
    let set = SegmentSet::open(&dir).unwrap();
    assert!(!set.segments()[0].has_vectors());
    assert_eq!(set.ivf_segments(), 1);
}

/// A retrain of a set whose base is vectorless — its vectors are its index's codes — moves
/// those codes into the release's lists as it moves the full set's: the base is written
/// again naming the relisted index, which is the full set's byte for byte, and is the very
/// segment a strip of the full base with that index makes; both sets answer alike, compact
/// alike after it, and a crash at any step leaves the old generation or the new.
#[test]
fn a_vectorless_set_takes_a_retrain_as_the_full_one_does() {
    use super::retrain::testing::release;
    use super::{install_ivf_retrain, RetrainSegment};
    let pair = pair_with("vectorless_retrain", true, false);
    let (full_dir, vectorless_dir) = (pair.full_dir.clone(), pair.vectorless_dir.clone());
    let vectors: Vec<Vec<f32>> = pair.full.segments().iter().map(decoded).collect();
    let like = sidecar_paths(pair.full.segments()[0].path()).0;
    let digest = hex(&pair.full.segments()[0].identity_digest());
    let mut random = Random(99);
    let train: Vec<f32> = (0..2000).flat_map(|_| random.unit(DIM)).collect();
    let other = pair_work(&full_dir).join("other.ivf.faiss");
    write_test_index_non_residual(&other, DIM, NLIST, &train, &train[..DIM * NLIST]);
    let centroids = IvfLayout::open(&other)
        .unwrap()
        .all_centroid_bytes()
        .to_vec();
    let entries = |set: &SegmentSet| -> Vec<(RetrainSegment, Vec<f32>)> {
        set.segments()
            .iter()
            .zip(&set.document().segments)
            .zip(&vectors)
            .map(|((segment, entry), vectors)| {
                (
                    RetrainSegment {
                        id: entry.id.clone(),
                        sha256: entry.sha256.clone(),
                        size: entry.size,
                        slots: segment.slot_count(),
                    },
                    vectors.clone(),
                )
            })
            .collect()
    };
    let releases = [
        release(
            &pair_work(&full_dir).join("rf"),
            &like,
            &centroids,
            &entries(&pair.full),
            &digest,
        ),
        release(
            &pair_work(&full_dir).join("rv"),
            &like,
            &centroids,
            &entries(&pair.vectorless),
            &digest,
        ),
    ];
    drop(pair.full);
    drop(pair.vectorless);
    let cancel = CancellationToken::new();
    let old_base = SegmentSet::open(&vectorless_dir)
        .unwrap()
        .document()
        .segments[0]
        .clone();
    for step in [
        install::Step::Staged,
        install::Step::IvfMarked,
        install::Step::GenerationWritten,
        install::Step::CurrentFlipped,
        install::Step::RetrainPlaced,
    ] {
        let copy = pair_work(&full_dir).join(format!("crash-{step:?}"));
        copy_dir(&vectorless_dir, &copy);
        install::CRASH_AT.with(|crash| crash.set(Some(step)));
        let crashed = install_ivf_retrain(&copy, &releases[1].files(), None, &cancel);
        install::CRASH_AT.with(|crash| crash.set(None));
        assert!(crashed.is_err(), "{step:?}");
        let set = SegmentSet::open(&copy).unwrap();
        assert_eq!(set.ivf_segments(), 2, "{step:?}");
        let moved = set.document().segments[0].id != old_base.id;
        let flipped = matches!(
            step,
            install::Step::CurrentFlipped | install::Step::RetrainPlaced
        );
        assert_eq!(moved, flipped, "{step:?}");
        for segment in set.segments() {
            let layout = IvfLayout::open(&sidecar_paths(segment.path()).0).unwrap();
            assert_eq!(
                layout.all_centroid_bytes() == &centroids[..],
                flipped,
                "{step:?}"
            );
        }
        drop(set);
        let again = install_ivf_retrain(&copy, &releases[1].files(), None, &cancel).unwrap();
        assert_eq!(again.already_applied, flipped, "{step:?}");
    }
    for (dir, release) in [&full_dir, &vectorless_dir].into_iter().zip(&releases) {
        let report = install_ivf_retrain(dir, &release.files(), None, &cancel).unwrap();
        assert!(!report.already_applied);
    }
    let full = SegmentSet::open(&full_dir).unwrap();
    let vectorless = SegmentSet::open(&vectorless_dir).unwrap();
    assert!(!vectorless.segments()[0].has_vectors());
    assert_eq!((full.ivf_segments(), vectorless.ivf_segments()), (2, 2));
    for at in 0..2 {
        let index =
            |set: &SegmentSet| fs::read(sidecar_paths(set.segments()[at].path()).0).unwrap();
        assert_eq!(index(&full), index(&vectorless));
        let layout = IvfLayout::open(&sidecar_paths(full.segments()[at].path()).0).unwrap();
        assert_eq!(layout.all_centroid_bytes(), &centroids[..]);
    }
    // The rebound base is what a strip of the full base with the relisted index writes.
    let strip = pair_work(&full_dir).join("strip");
    fs::create_dir_all(&strip).unwrap();
    let stripped = strip_beside(&full.segments()[0], &strip).unwrap();
    let rebound = &vectorless.document().segments[0];
    assert_ne!(rebound.id, old_base.id);
    assert_eq!(rebound.id, hex(&stripped.segment.segment_id));
    assert_eq!(rebound.sha256, hex(&stripped.segment.sha256));
    assert_eq!(
        (rebound.del.count, rebound.del.crc32),
        (old_base.del.count, old_base.del.crc32)
    );
    let mut random = Random(23);
    for _ in 0..3 {
        let query = random.unit(DIM);
        for top_k in [10, 5_000] {
            let request = request(top_k, None);
            assert_eq!(
                scans(&full, &query, &request, &[]),
                scans(&vectorless, &query, &request, &[])
            );
        }
    }
    drop((full, vectorless));
    // Both compact after it, their indexes carried over alike.
    let policy = CompactionPolicy {
        force: true,
        ..CompactionPolicy::default()
    };
    for dir in [&full_dir, &vectorless_dir] {
        assert!(compact(dir, &policy, None, &cancel).unwrap().compacted);
    }
    let index = |dir: &Path| {
        let set = SegmentSet::open(dir).unwrap();
        assert_eq!((set.segments().len(), set.ivf_segments()), (1, 1));
        fs::read(sidecar_paths(set.segments()[0].path()).0).unwrap()
    };
    assert_eq!(index(&full_dir), index(&vectorless_dir));
}

/// The work directory a pair's set lies in.
fn pair_work(set_dir: &Path) -> PathBuf {
    set_dir.parent().unwrap().to_path_buf()
}
