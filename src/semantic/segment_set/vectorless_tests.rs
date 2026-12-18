//! A set whose base is vectorless answers as the same set with the full base searched
//! through the same IVF index: every scan, filter, delete, named slot, score and decode.

use super::files::{sha256_hex, write_pointer};
use super::*;
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::ivf::faiss::write_test_index;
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

/// The base and delta installed at `dir`, an IVF index and runs table beside the base.
fn full_set(work: &TempDir, dir: &Path) {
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
    let vectors: Vec<f32> = (0..base.slot_count())
        .flat_map(|slot| {
            base.vector(slot)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect::<Vec<_>>()
        })
        .collect();
    let (index, runs) = sidecar_paths(base.path());
    write_test_index(&index, DIM, NLIST, &vectors);
    let layout = IvfLayout::open(&index).unwrap();
    build_runs(&layout, base).unwrap().write(&runs).unwrap();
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
    let work = TempDir::new(name);
    let (full_dir, vectorless_dir) = (work.join("full"), work.join("vectorless"));
    full_set(&work, &full_dir);
    vectorless_copy(&full_dir, &vectorless_dir);
    let full = SegmentSet::open(&full_dir).unwrap();
    let vectorless = SegmentSet::open(&vectorless_dir).unwrap();
    assert!(full.segments()[0].has_vectors());
    assert!(!vectorless.segments()[0].has_vectors());
    assert_eq!((full.ivf_segments(), vectorless.ivf_segments()), (1, 1));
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
    let pair = pair("vectorless_searches");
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

#[test]
fn a_set_with_a_vectorless_segment_is_not_compacted() {
    let pair = pair("vectorless_compact");
    let dir = pair.vectorless_dir.clone();
    drop(pair.vectorless);
    let policy = CompactionPolicy {
        force: true,
        ..CompactionPolicy::default()
    };
    match compact(&dir, &policy, None, &CancellationToken::new()) {
        Err(SemanticSearchError::VectorStore(VectorStoreError::CommitFailed { reason })) => {
            assert!(
                reason.contains("keeps its vectors in its IVF index"),
                "{reason}"
            )
        }
        other => panic!("{other:?}"),
    }
    assert!(SegmentSet::open(&dir).is_ok(), "the set is left as it was");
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
