//! A base and a delta installed as a release installs them, each with or without the IVF
//! index beside it, searched through the indexes and checked against the exact scan of the
//! same set: tombstoned slots never come back, a key the delta ships again comes from the
//! delta, a delta's foreign records reach the base's slots, and a compaction carries
//! indexes on one quantizer over to its new segment, which is otherwise scanned until an
//! index is built for its own bytes.

use super::*;
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::ivf::faiss::{
    write_test_index, write_test_index_non_residual, write_test_index_of, write_test_index_on,
};
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::runs::build_runs;
use crate::semantic::ivf::sidecar_paths;
use crate::semantic::oxv::testing::{key, spec, write_segment_in, Random, TempDir, TestBook};
use crate::semantic::resolve::{BookSet, SlotRef};
use crate::semantic::versioning::{test_identity, test_provenance, StoreIdentity};
use std::collections::{BTreeMap, BTreeSet};

const DIM: usize = 16;
/// Eight-byte keys, as the published sets have.
const FORMAT: u32 = 3;
const BOOKS: u64 = 8;
const PER_BOOK: u64 = 500;
/// Below [`crate::semantic::ivf::NPROBE`]: every list is probed, so the indexes return
/// what the scan does, up to their 8-bit codes.
const NLIST: usize = 16;
const PENALTY: f32 = 0.04;

/// Keys the delta tombstones: base slots that must never come back.
const GONE: std::ops::Range<u64> = 10..60;
/// Keys of book 6 the delta ships again: their base slots die, the delta's serve them.
const AGAIN: std::ops::Range<u64> = 3_000..3_020;
/// Keys of book 4 a new book of the delta names: foreign records on base slots.
const NAMED: std::ops::Range<u64> = 2_000..2_050;
/// Keys new in the delta: in old book 2, and in new book 8.
const NEW_IN_OLD: std::ops::Range<u64> = 100_000..100_300;
const NEW_IN_NEW: std::ops::Range<u64> = 100_300..100_500;

/// Key `n` as a hit of the set names it: its first eight bytes.
fn stored(n: u64) -> ChunkKey {
    key(n).narrowed()
}

/// The vector a key embeds as, in every segment.
fn vector_of(key: u64) -> Vec<f32> {
    Random(key.wrapping_mul(0x9E37_79B9) ^ 0x1D3A).unit(DIM)
}

fn codec() -> Codec {
    Codec::f32(DIM).unwrap()
}

fn identity() -> IndexVersion {
    let mut identity = test_identity();
    identity.model.embedding_dim = DIM as u32;
    identity.store = StoreIdentity {
        backend_id: STORE_BACKEND_ID.to_string(),
        store_format_version: FORMAT,
        vector_precision: codec().name().to_string(),
        vector_normalization: None,
    };
    identity
}

fn book_name(book: u64) -> String {
    format!("id:{book:02}")
}

fn primary(keys: impl IntoIterator<Item = (u64, u32)>) -> Vec<(ChunkKey, u32, Vec<f32>)> {
    keys.into_iter()
        .map(|(n, hint)| (key(n), hint, vector_of(n)))
        .collect()
}

/// v1: eight books of 500 lines, key `b · 500 + i` at hint `i`; book 1 also holds key 5
/// (book 0's slot 5) and book 3 key 2,600 (book 5's slot 2,600), as extras.
fn base_books() -> Vec<TestBook> {
    (0..BOOKS)
        .map(|b| {
            let mut book = TestBook::named(&book_name(b));
            book.primary = primary((0..PER_BOOK).map(|i| (b * PER_BOOK + i, i as u32)));
            match b {
                1 => book.extras = vec![(900, 5)],
                3 => book.extras = vec![(901, 2_600)],
                _ => {}
            }
            book
        })
        .collect()
}

/// v1 → v2: [`GONE`] tombstoned, [`AGAIN`] shipped again in book 6, [`NEW_IN_OLD`] in
/// book 2, and a new book 8 of [`NEW_IN_NEW`] that also names [`NAMED`].
fn delta_books() -> (Vec<TestBook>, Vec<ChunkKey>) {
    let mut two = TestBook::named(&book_name(2));
    two.primary = primary(NEW_IN_OLD.map(|n| (n, (1_000 + n - NEW_IN_OLD.start) as u32)));
    let mut six = TestBook::named(&book_name(6));
    six.primary = primary(AGAIN.map(|n| (n, (n - 6 * PER_BOOK) as u32)));
    let mut eight = TestBook::named(&book_name(8));
    eight.primary = primary(NEW_IN_NEW.map(|n| (n, (n - NEW_IN_NEW.start) as u32)));
    eight.foreign = NAMED
        .map(|n| (key(n), (1_000 + n - NAMED.start) as u32))
        .collect();
    (vec![two, six, eight], GONE.map(key).collect())
}

/// A release at `path`: the segment and its manifest.
fn release(path: &Path, kind: PackageKind, books: &[TestBook], gone: &[ChunkKey]) -> String {
    let (from, to) = match kind {
        PackageKind::Base => (0, 1),
        _ => (1, 2),
    };
    let mut spec = spec(kind, from, to);
    spec.identity_digest = identity().identity_digest();
    let written = write_segment_in(path, spec, codec(), books, gone, Some(FORMAT));
    ReleaseManifest::for_segment(
        &written,
        &identity(),
        codec().params_sha256(),
        test_provenance(),
        "2026-12-18T00:00:00Z".to_string(),
    )
    .to_json()
}

fn install(dir: &Path, segment: &Path, manifest_json: &str) {
    install_package(
        dir,
        &InstallSource {
            segment,
            manifest_json,
        },
        &InstallExpectation {
            identity: identity(),
            published_manifest_sha256: None,
        },
        &CancellationToken::new(),
    )
    .unwrap();
}

/// Every vector of `segment`, slot by slot.
fn vectors(segment: &Segment) -> Vec<f32> {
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

/// How a segment's index is made.
enum Index<'a> {
    /// Trained on the segment's own vectors, `nlist` lists.
    Trained(usize),
    /// Trained on the segment's own vectors, of the factory's description — `IVF16,PQ8`.
    Described(&'a str),
    /// Trained on the segment's own vectors, `nlist` lists, coding the vectors themselves.
    NonResidual(usize),
    /// On the quantizer of the index at this path: a delta's `--base-index`.
    On(&'a Path),
}

/// The index and runs table beside `segment`, as the build tool and `ivf-runs` make them.
fn index_beside(segment: &Segment, how: Index<'_>) {
    let (index, runs) = sidecar_paths(segment.path());
    match how {
        Index::Trained(nlist) => write_test_index(&index, DIM, nlist, &vectors(segment)),
        Index::Described(description) => {
            let vectors = vectors(segment);
            write_test_index_of(&index, DIM, description, &vectors, &vectors);
        }
        Index::NonResidual(nlist) => {
            let vectors = vectors(segment);
            write_test_index_non_residual(&index, DIM, nlist, &vectors, &vectors);
        }
        Index::On(base) => write_test_index_on(&index, base, &vectors(segment)),
    }
    let layout = IvfLayout::open(&index).unwrap();
    build_runs(&layout, segment).unwrap().write(&runs).unwrap();
}

fn remove_index(segment: &Path) {
    let (index, runs) = sidecar_paths(segment);
    std::fs::remove_file(index).unwrap();
    std::fs::remove_file(runs).unwrap();
}

/// A set at `work/vectors` of the base and the delta, and the paths of its two segments.
fn installed(work: &TempDir) -> (PathBuf, PathBuf, PathBuf) {
    let dir = work.join("vectors");
    let base = work.join("base.oxv");
    let manifest = release(&base, PackageKind::Base, &base_books(), &[]);
    install(&dir, &base, &manifest);
    let delta = work.join("delta.oxv");
    let (books, gone) = delta_books();
    let manifest = release(&delta, PackageKind::Delta, &books, &gone);
    install(&dir, &delta, &manifest);
    let set = SegmentSet::open(&dir).unwrap();
    let paths: Vec<PathBuf> = set.segments().iter().map(|s| s.path().into()).collect();
    assert_eq!(set.segments()[1].kind(), PackageKind::Delta);
    (dir, paths[0].clone(), paths[1].clone())
}

fn request(books: Option<&BookSet>, top_k: usize) -> ScanRequest<'_> {
    ScanRequest {
        top_k,
        books,
        threads: 2,
        window_penalty: PENALTY,
    }
}

/// The exact scan's hits and the indexes', for one query.
fn both(
    set: &mut SegmentSet,
    query: &[f32],
    books: Option<&BookSet>,
    top_k: usize,
) -> (Vec<VectorHit>, Vec<VectorHit>) {
    let cancel = CancellationToken::new();
    set.set_use_ivf(false);
    let exact = set.scan(query, &request(books, top_k), &cancel).unwrap();
    set.set_use_ivf(true);
    let via_ivf = set.scan(query, &request(books, top_k), &cancel).unwrap();
    (exact, via_ivf)
}

/// A hit's segment, slot, window and records: everything but its score.
type Placed = (u16, u32, u8, Vec<(String, u32, u8)>);

fn by_key(hits: &[VectorHit]) -> BTreeMap<ChunkKey, Placed> {
    hits.iter()
        .map(|hit| {
            let records = hit
                .records
                .iter()
                .map(|r| (r.book.to_string(), r.hint, r.window))
                .collect();
            (hit.key, (hit.seg, hit.slot, hit.window, records))
        })
        .collect()
}

/// Indexes trained on their own vectors score within this of the scan at 16 dimensions.
const OWN: f32 = 0.02;
/// A delta coded with ranges fitted to its base's residuals clips what falls outside them.
const ON_BASE: f32 = 0.05;

/// The same hits, scores within the 8-bit codes' rounding — `tolerance` for the delta's
/// index, [`OWN`] for the base's — in order.
fn assert_alike(exact: &[VectorHit], via_ivf: &[VectorHit], tolerance: f32) {
    assert_alike_within(exact, via_ivf, [OWN, tolerance]);
}

/// [`assert_alike`], scores within `tolerance[seg]`.
fn assert_alike_within(exact: &[VectorHit], via_ivf: &[VectorHit], tolerance: [f32; 2]) {
    assert_eq!(exact.len(), via_ivf.len());
    assert_eq!(by_key(exact), by_key(via_ivf));
    let scores: BTreeMap<_, _> = exact.iter().map(|hit| (hit.key, hit.score)).collect();
    for hit in via_ivf {
        let off = (scores[&hit.key] - hit.score).abs();
        let allowed = tolerance[hit.seg as usize];
        assert!(off < allowed, "{} vs {}", scores[&hit.key], hit.score);
    }
    assert!(via_ivf
        .windows(2)
        .all(|pair| pair[0].score >= pair[1].score));
}

fn books(names: impl IntoIterator<Item = u64>) -> BookSet {
    names.into_iter().map(book_name).collect()
}

/// Every live vector of the set and every book filter below, exact against the indexes;
/// and what the delta changed, as the hits show it.
fn check_set(set: &mut SegmentSet, seed: u64, tolerance: f32) {
    let live = set.info().slots_live as usize;
    let mut random = Random(seed);
    for _ in 0..3 {
        let query = random.unit(DIM);
        let (exact, via_ivf) = both(set, &query, None, live + 10);
        assert_eq!(exact.len(), live);
        assert_alike(&exact, &via_ivf, tolerance);
        for hit in &via_ivf {
            assert!(set.is_live(hit.seg, hit.slot), "{}:{}", hit.seg, hit.slot);
        }
        let found: BTreeMap<ChunkKey, &VectorHit> =
            via_ivf.iter().map(|hit| (hit.key, hit)).collect();
        assert!(GONE.map(stored).all(|gone| !found.contains_key(&gone)));
        for again in AGAIN.map(stored) {
            assert_eq!(found[&again].seg, 1, "a key shipped again is the delta's");
        }
        for named in NAMED.map(stored) {
            let hit = found[&named];
            assert_eq!(hit.seg, 0);
            assert!(hit.records.iter().any(|r| r.book.as_ref() == "id:08"));
        }
        for new in NEW_IN_OLD.chain(NEW_IN_NEW).map(stored) {
            assert_eq!(found[&new].seg, 1);
        }

        // The best few: the indexes reorder near ties only.
        let (exact, via_ivf) = both(set, &query, None, 10);
        let wanted: BTreeSet<_> = exact.iter().map(|hit| hit.key).collect();
        let shared = via_ivf.iter().filter(|h| wanted.contains(&h.key)).count();
        assert!(shared >= 8, "{shared} of 10");

        // Book 0 lost slots to tombstones; book 8 is the delta's alone, with records on
        // base slots; book 6 has keys in both segments; books 1 and 3 have extras.
        for filter in [
            books([0]),
            books([8]),
            books([6]),
            books([2, 4]),
            books([1, 3]),
            books([0, 1, 5, 8]),
        ] {
            let (all, _) = both(set, &query, Some(&filter), live);
            let (exact, via_ivf) = both(set, &query, Some(&filter), all.len());
            assert_alike(&exact, &via_ivf, tolerance);
            // Fewer than all: still exactly `k`, every one distinct.
            let k = all.len() / 3;
            let (exact, via_ivf) = both(set, &query, Some(&filter), k);
            assert_eq!((exact.len(), via_ivf.len()), (k, k));
            let distinct: BTreeSet<_> = via_ivf.iter().map(|hit| hit.key).collect();
            assert_eq!(distinct.len(), k);
        }
    }
}

#[test]
fn a_delta_indexed_on_its_base_s_quantizer_answers_as_the_scan() {
    let work = TempDir::new("ivf_set_delta");
    let (dir, base, delta) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::Trained(NLIST));
        index_beside(&set.segments()[1], Index::On(&sidecar_paths(&base).0));
    }
    let mut set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 2);
    assert!(set.info().slots_dead >= (GONE.end - GONE.start) + (AGAIN.end - AGAIN.start));
    check_set(&mut set, 1, ON_BASE);
    assert!(delta.exists());
}

/// A base coding its vectors themselves, not their offsets from their lists' centroids, and
/// a delta on its quantizer and ranges: FAISS's searches and the runs' filtered ones score
/// both as the scan does.
#[test]
fn a_non_residual_base_and_a_delta_on_its_quantizer_answer_as_the_scan() {
    let work = TempDir::new("ivf_set_non_residual");
    let (dir, base, _) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::NonResidual(NLIST));
        index_beside(&set.segments()[1], Index::On(&sidecar_paths(&base).0));
        for segment in set.segments() {
            let layout = IvfLayout::open(&sidecar_paths(segment.path()).0).unwrap();
            assert!(!layout.by_residual());
        }
    }
    let mut set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 2);
    check_set(&mut set, 5, ON_BASE);
}

#[test]
fn a_delta_without_an_index_is_scanned_beside_its_indexed_base() {
    let work = TempDir::new("ivf_set_bare_delta");
    let (dir, _, _) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::Trained(NLIST));
    }
    let mut set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 1);
    check_set(&mut set, 2, OWN);
}

#[test]
fn a_delta_indexed_on_its_own_vectors_answers_as_the_scan() {
    let work = TempDir::new("ivf_set_alone");
    let (dir, _, _) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::Trained(NLIST));
        index_beside(&set.segments()[1], Index::Trained(4));
    }
    let mut set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 2);
    check_set(&mut set, 3, OWN);
}

#[test]
fn an_indexed_delta_beside_an_unindexed_base_answers_as_the_scan() {
    let work = TempDir::new("ivf_set_bare_base");
    let (dir, _, _) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[1], Index::Trained(4));
    }
    let mut set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 1);
    check_set(&mut set, 4, OWN);
}

fn compact_now(dir: &Path) {
    let report = compact(
        dir,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        None,
        &CancellationToken::new(),
    )
    .unwrap();
    assert!(report.compacted);
}

/// A hit's key and exact score.
fn scored(hits: &[VectorHit]) -> Vec<(ChunkKey, u32)> {
    hits.iter()
        .map(|hit| (hit.key, hit.score.to_bits()))
        .collect()
}

/// A base and a delta indexed on one quantizer: the compacted segment's index is theirs,
/// each slot's code copied under its new id, so its searches score every vector exactly as
/// theirs did. The old indexes go with their generation.
#[test]
fn a_compaction_carries_indexes_on_one_quantizer_over_to_its_segment() {
    carries_over("ivf_set_carry", Index::Trained(NLIST));
}

/// [`a_compaction_carries_indexes_on_one_quantizer_over_to_its_segment`] for codes of the
/// vectors themselves: the carried index codes them so too.
#[test]
fn a_compaction_carries_non_residual_indexes_over_to_its_segment() {
    carries_over("ivf_set_carry_non_residual", Index::NonResidual(NLIST));
}

fn carries_over(name: &str, base_index: Index<'_>) {
    let residual = !matches!(base_index, Index::NonResidual(_));
    let work = TempDir::new(name);
    let (dir, base, delta) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], base_index);
        index_beside(&set.segments()[1], Index::On(&sidecar_paths(&base).0));
    }
    let queries: Vec<Vec<f32>> = (0..4).map(|seed| Random(40 + seed).unit(DIM)).collect();
    let filter = books([0, 6, 8]);
    let search = |set: &SegmentSet| -> Vec<Vec<(ChunkKey, u32)>> {
        let cancel = CancellationToken::new();
        queries
            .iter()
            .flat_map(|query| {
                [None, Some(&filter)]
                    .map(|books| scored(&set.scan(query, &request(books, 300), &cancel).unwrap()))
            })
            .collect()
    };
    let before = search(&SegmentSet::open(&dir).unwrap());

    compact_now(&dir);
    let mut set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.segments().len(), 1);
    assert_eq!(set.ivf_segments(), 1, "the index is carried over");
    let carried = IvfLayout::open(&sidecar_paths(set.segments()[0].path()).0).unwrap();
    assert_eq!(carried.by_residual(), residual);
    assert_eq!(search(&set), before);
    let live = set.info().slots_live as usize;
    let (exact, via_ivf) = both(&mut set, &queries[0], None, live);
    // The delta's codes, carried over, are on the base's ranges still.
    assert_alike_within(&exact, &via_ivf, [ON_BASE; 2]);

    drop(set);
    retire_previous(&dir).unwrap();
    for old in [&base, &delta] {
        let (old_index, old_runs) = sidecar_paths(old);
        assert!(!old.exists() && !old_index.exists() && !old_runs.exists());
    }
}

/// Indexes on two quantizers — a delta trained alone — or a segment without one are not
/// carried over: the compacted segment is scanned, the old segments' sidecars and any
/// index not built from its bytes are refused beside it, and its own is used.
#[test]
fn a_compacted_segment_is_scanned_until_an_index_of_its_own_is_built() {
    let work = TempDir::new("ivf_set_compact");
    let (dir, base, delta) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::Trained(NLIST));
        index_beside(&set.segments()[1], Index::Trained(4));
    }
    let before = {
        let mut set = SegmentSet::open(&dir).unwrap();
        let query = Random(5).unit(DIM);
        set.set_use_ivf(false);
        set.scan(&query, &request(None, 50), &CancellationToken::new())
            .unwrap()
    };
    compact_now(&dir);
    let compacted = {
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.segments().len(), 1);
        assert_eq!(
            set.ivf_segments(),
            0,
            "two quantizers: nothing carried over"
        );
        set.segments()[0].path().to_path_buf()
    };
    let same = |set: &SegmentSet| {
        let query = Random(5).unit(DIM);
        let hits = set
            .scan(&query, &request(None, 50), &CancellationToken::new())
            .unwrap();
        assert_eq!(scored(&hits), scored(&before));
    };
    same(&SegmentSet::open(&dir).unwrap());

    // The old segments' sidecars under the new segment's name: refused, and scanned.
    let (index, runs) = sidecar_paths(&compacted);
    for old in [&base, &delta] {
        let (old_index, old_runs) = sidecar_paths(old);
        std::fs::copy(&old_index, &index).unwrap();
        std::fs::copy(&old_runs, &runs).unwrap();
        let set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.ivf_segments(), 0);
        same(&set);
    }
    // The old base's index with a runs table built for the new segment against it: the
    // index holds another slot count, and is refused before the runs are read.
    std::fs::copy(sidecar_paths(&base).0, &index).unwrap();
    {
        let set = SegmentSet::open(&dir).unwrap();
        assert!(build_runs(&IvfLayout::open(&index).unwrap(), &set.segments()[0]).is_err());
        assert_eq!(set.ivf_segments(), 0);
    }

    // Its own index is used, and answers as the scan.
    remove_index(&compacted);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::Trained(NLIST));
    }
    let mut set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 1);
    let live = set.info().slots_live as usize;
    let query = Random(6).unit(DIM);
    let (exact, via_ivf) = both(&mut set, &query, None, live);
    assert_alike(&exact, &via_ivf, OWN);
}

/// A runs table damaged past its header opens and is searched without a panic, wrong as its
/// answers may be; a scrub sets it aside, and the segment is scanned after.
#[test]
fn a_scrub_sets_a_damaged_runs_table_aside_and_its_segment_is_scanned() {
    let work = TempDir::new("ivf_set_scrub_runs");
    let (dir, base, _) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::Trained(NLIST));
        index_beside(&set.segments()[1], Index::Trained(4));
    }
    let cancel = CancellationToken::new();
    let sound = scrub(&dir, &cancel).unwrap();
    let runs = sidecar_paths(&base).1;
    crate::semantic::ivf::runs::tests::scramble(&runs, 3);

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 2);
    let live = set.info().slots_live as usize;
    let query = Random(8).unit(DIM);
    let filter = books([0, 1, 5, 8]);
    for filter in [None, Some(&books([1])), Some(&filter)] {
        for k in [10, live] {
            match set.scan(&query, &request(filter, k), &cancel) {
                Ok(_) | Err(VectorStoreError::Corrupted { .. }) => {}
                Err(other) => panic!("{other}"),
            }
        }
    }
    drop(set);

    match scrub(&dir, &cancel) {
        Err(SemanticSearchError::VectorStore(VectorStoreError::Corrupted { reason })) => {
            assert!(reason.contains("runs table"), "{reason}")
        }
        other => panic!("{other:?}"),
    }
    assert!(!runs.exists());
    assert!(base.with_extension("ivf.runs.corrupt").exists());
    let mut set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 1);
    check_set(&mut set, 4, OWN);
    drop(set);
    let again = scrub(&dir, &cancel).unwrap();
    assert!(!again.superseded);
    assert!(again.bytes_checked < sound.bytes_checked);
}

/// A delta without an index: nothing to carry over.
#[test]
fn a_compaction_of_a_partly_indexed_set_carries_nothing_over() {
    let work = TempDir::new("ivf_set_partly");
    let (dir, _, _) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::Trained(NLIST));
    }
    compact_now(&dir);
    assert_eq!(SegmentSet::open(&dir).unwrap().ivf_segments(), 0);
}

/// A release published again under the same id — the same keys in the same slots, other
/// vectors — finds the first one's sidecars still beside its file name: they are refused.
#[test]
fn sidecars_of_other_bytes_under_the_same_id_are_not_used() {
    let work = TempDir::new("ivf_set_republished");
    let first = work.join("first.oxv");
    let books = base_books();
    release(&first, PackageKind::Base, &books, &[]);
    let first = Segment::open(&first).unwrap();
    index_beside(&first, Index::Trained(NLIST));

    let dir = work.join("vectors");
    let again = work.join("again.oxv");
    let mut other = books.clone();
    for (b, book) in other.iter_mut().enumerate() {
        for (i, (_, _, vector)) in book.primary.iter_mut().enumerate() {
            *vector = Random(b as u64 * 7_919 + i as u64).unit(DIM);
        }
    }
    let manifest = release(&again, PackageKind::Base, &other, &[]);
    install(&dir, &again, &manifest);
    let mut set = SegmentSet::open(&dir).unwrap();
    let installed = set.segments()[0].path().to_path_buf();
    assert_eq!(set.segments()[0].segment_id(), first.segment_id());
    assert_eq!(set.segments()[0].slot_count(), first.slot_count());
    let (index, runs) = sidecar_paths(&installed);
    let (first_index, first_runs) = sidecar_paths(first.path());
    std::fs::copy(first_index, &index).unwrap();
    std::fs::copy(first_runs, &runs).unwrap();
    set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 0);

    // Built from these bytes, they are used.
    remove_index(&installed);
    index_beside(&set.segments()[0], Index::Trained(NLIST));
    set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.ivf_segments(), 1);
    let query = Random(7).unit(DIM);
    let (exact, via_ivf) = both(&mut set, &query, None, 4_000);
    assert_alike(&exact, &via_ivf, OWN);
}

#[test]
fn filters_scan_exactly_when_the_index_is_kept_to_unfiltered_searches() {
    let work = TempDir::new("ivf_set_filters_exact");
    let (dir, base, _) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::Trained(NLIST));
        index_beside(&set.segments()[1], Index::On(&sidecar_paths(&base).0));
    }
    let mut set = SegmentSet::open(&dir).unwrap();
    set.set_ivf_for_filters(false);
    let cancel = CancellationToken::new();
    for seed in 0..6u64 {
        let query = vector_of(1_000 + seed);
        for filter in [books([1]), books([0, 2, 3]), books(0..40)] {
            let (exact, ivf) = both(&mut set, &query, Some(&filter), 25);
            assert_eq!(exact, ivf, "seed {seed}");
        }
    }
    // Unfiltered searches still go through the indexes.
    set.set_ivf_for_filters(true);
    let query = vector_of(7);
    let filtered = set
        .scan(&query, &request(Some(&books(0..40)), 25), &cancel)
        .unwrap();
    set.set_ivf_for_filters(false);
    let unfiltered_ivf = set.scan(&query, &request(None, 25), &cancel).unwrap();
    set.set_use_ivf(false);
    let unfiltered_exact = set.scan(&query, &request(None, 25), &cancel).unwrap();
    assert_alike(&unfiltered_exact, &unfiltered_ivf, ON_BASE);
    assert!(!filtered.is_empty());
}

/// A base and a delta indexed on one quantizer of codes coarser than SQ8 — what
/// `--codes sq4|pq64` builds for segments that keep their vectors. Under the default
/// switches (rerank off, filters through the indexes) the codes only pick candidates: every
/// hit, `decode_slot` and `score_slots_many` carry the exact scan's scores, and a filter
/// scans exactly. A compaction carries the codes over.
#[test]
fn compact_codes_beside_full_segments_answer_as_the_scan() {
    use crate::semantic::ivf::layout::CodeKind;
    for (description, kind) in [
        (format!("IVF{NLIST},SQ4"), CodeKind::Sq4),
        (format!("IVF{NLIST},PQ8"), CodeKind::Pq { m: 8 }),
    ] {
        let work = TempDir::new("ivf_set_compact");
        let (dir, base, _) = installed(&work);
        {
            let set = SegmentSet::open(&dir).unwrap();
            index_beside(&set.segments()[0], Index::Described(&description));
            index_beside(&set.segments()[1], Index::On(&sidecar_paths(&base).0));
        }
        let mut set = SegmentSet::open(&dir).unwrap();
        assert_eq!(set.ivf_segments(), 2);
        let live = set.info().slots_live as usize;
        let cancel = CancellationToken::new();
        let mut random = Random(77);
        for _ in 0..3 {
            let query = random.unit(DIM);
            let (exact, via_ivf) = both(&mut set, &query, None, live + 10);
            assert_eq!(exact, via_ivf, "{description}");
            let (exact, via_ivf) = both(&mut set, &query, None, 10);
            let scores: BTreeMap<_, _> = exact.iter().map(|hit| (hit.key, hit.score)).collect();
            let shared: Vec<_> = via_ivf
                .iter()
                .filter(|hit| scores.contains_key(&hit.key))
                .collect();
            assert!(shared.len() >= 9, "{description}: {} of 10", shared.len());
            assert!(shared.iter().all(|hit| hit.score == scores[&hit.key]));
            for filter in [books([0]), books([8]), books([1, 3]), books([0, 1, 5, 8])] {
                for k in [25, live] {
                    let (exact, via_ivf) = both(&mut set, &query, Some(&filter), k);
                    assert_eq!(exact, via_ivf, "{description}");
                }
            }

            let named: Vec<SlotRef> = exact
                .iter()
                .map(|hit| SlotRef {
                    seg: hit.seg,
                    slot: hit.slot,
                    key: hit.key,
                })
                .collect();
            let queries = [query.as_slice()];
            set.set_use_ivf(true);
            let through = set.score_slots_many(&queries, &named, PENALTY, &cancel);
            let mut decoded = Vec::new();
            for slot in &named {
                let mut out = vec![0f32; DIM];
                assert!(set.decode_slot(slot, &mut out));
                decoded.push(out);
            }
            set.set_use_ivf(false);
            let scanned = set.score_slots_many(&queries, &named, PENALTY, &cancel);
            assert_eq!(through.unwrap(), scanned.unwrap());
            for (slot, through) in named.iter().zip(&decoded) {
                let mut out = vec![0f32; DIM];
                assert!(set.decode_slot(slot, &mut out));
                assert_eq!(&out, through);
            }
            set.set_use_ivf(true);
        }

        drop(set);
        compact_now(&dir);
        let mut set = SegmentSet::open(&dir).unwrap();
        assert_eq!(
            set.ivf_segments(),
            1,
            "the {description} index is carried over"
        );
        let carried = IvfLayout::open(&sidecar_paths(set.segments()[0].path()).0).unwrap();
        assert_eq!(carried.kind(), kind);
        let live = set.info().slots_live as usize;
        let (exact, via_ivf) = both(&mut set, &random.unit(DIM), None, live);
        assert_eq!(exact, via_ivf, "{description}");
    }
}

#[path = "retrain_tests.rs"]
mod retrain_tests;
