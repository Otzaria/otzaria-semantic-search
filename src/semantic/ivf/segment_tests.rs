use super::*;
use crate::cancellation::CancellationToken;
use crate::distribution::package::PackageKind;
use crate::semantic::ivf::faiss::{
    write_test_index, write_test_index_of, write_test_index_trained_on,
};
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::runs::build_runs;
use crate::semantic::ivf::vectors::{rotation_path, sidecar_paths};
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::kernel::PreparedQuery;
use crate::semantic::oxv::scan::{
    scan_ivf, scan_with_penalties, ScanPenalties, ScanRequest, ScanSegment, ScanSet,
};
use crate::semantic::oxv::testing::{random_books, spec, write_segment, Random, TempDir, TestBook};
use crate::semantic::resolve::{BookSet, VectorHit};
use std::collections::BTreeMap;
use std::path::Path;

const DIM: usize = 16;
const NLIST: usize = 8;
const BOOKS: usize = 24;
const PER_BOOK: usize = 1_000;
const PENALTY: f32 = 0.05;

/// 24,000 slots in 24 books, some with extras and long-line windows, and the index and
/// runs table beside them. Every list is probed: `NLIST` is below [`NPROBE`].
fn fixture(dir: &TempDir) -> (Segment, SegmentIvf) {
    fixture_in(dir, None)
}

/// [`fixture`] with its index holding `R·x` for every vector `x`, and `R` beside it.
fn rotated_fixture(dir: &TempDir) -> (Segment, SegmentIvf) {
    fixture_in(dir, Some(&rotation(DIM, 3)))
}

/// [`fixture`] with an index of the factory's `description` — `IVF8,SQ4`, `IVF8,PQ8`.
fn compact_fixture(dir: &TempDir, description: &str) -> (Segment, SegmentIvf) {
    let (segment, _) = fixture(dir);
    let (index, runs) = sidecar_paths(segment.path());
    std::fs::remove_file(&index).unwrap();
    let vectors = vectors_of(&segment);
    write_test_index_of(&index, DIM, description, &vectors, &vectors);
    let layout = IvfLayout::open(&index).unwrap();
    build_runs(&layout, &segment).unwrap().write(&runs).unwrap();
    let ivf = SegmentIvf::open_beside(&segment).unwrap().unwrap();
    (segment, ivf)
}

fn compact_descriptions() -> [String; 2] {
    [format!("IVF{NLIST},SQ4"), format!("IVF{NLIST},PQ8")]
}

fn fixture_in(dir: &TempDir, rotation: Option<&[f32]>) -> (Segment, SegmentIvf) {
    let mut random = Random(11);
    let mut books = random_books(&mut random, BOOKS, PER_BOOK, DIM, 0);
    books[1].extras = vec![(5, 7), (2_500, 3), (23_999, 9)];
    books[3].extras = vec![(17, 1)];
    books[2].windows = (0..PER_BOOK).map(|i| (i % 3) as u8).collect();
    let path = dir.join("seg.oxv");
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 1),
        Codec::f32(DIM).unwrap(),
        &books,
        &[],
    );
    let segment = Segment::open(&path).unwrap();
    let vectors = vectors_of(&segment);
    let (index, runs) = sidecar_paths(&path);
    match rotation {
        None => write_test_index(&index, DIM, NLIST, &vectors),
        Some(matrix) => {
            write_test_index(&index, DIM, NLIST, &rotate_all(matrix, &vectors));
            write_rotation(&path, matrix);
        }
    }
    let layout = IvfLayout::open(&index).unwrap();
    build_runs(&layout, &segment).unwrap().write(&runs).unwrap();
    let ivf = SegmentIvf::open_beside(&segment).unwrap().unwrap();
    (segment, ivf)
}

/// Every vector of an `f32` segment, slot by slot.
fn vectors_of(segment: &Segment) -> Vec<f32> {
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

/// A random orthogonal `d × d` matrix, row-major: Gram–Schmidt over random rows.
fn rotation(d: usize, seed: u64) -> Vec<f32> {
    let mut random = Random(seed);
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(d);
    while rows.len() < d {
        let mut row: Vec<f64> = (0..d).map(|_| f64::from(random.signed())).collect();
        for done in &rows {
            let along: f64 = row.iter().zip(done).map(|(a, b)| a * b).sum();
            row.iter_mut().zip(done).for_each(|(a, b)| *a -= along * b);
        }
        let norm = row.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1e-3 {
            rows.push(row.into_iter().map(|a| a / norm).collect());
        }
    }
    rows.into_iter().flatten().map(|a| a as f32).collect()
}

/// `R·x` for each `x` of `vectors`.
fn rotate_all(matrix: &[f32], vectors: &[f32]) -> Vec<f32> {
    let d = (matrix.len() as f64).sqrt() as usize;
    vectors
        .chunks_exact(d)
        .flat_map(|x| {
            matrix
                .chunks_exact(d)
                .map(move |row| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>())
        })
        .collect()
}

/// The `.ivf.rot` the build tool writes beside `segment` for `matrix`, naming the CRC-32
/// of the centroids of the index already there.
fn write_rotation(segment: &Path, matrix: &[f32]) {
    let layout = IvfLayout::open(&sidecar_paths(segment).0).unwrap();
    let mut hasher = crc32fast::Hasher::new();
    for list in 0..layout.nlist() {
        hasher.update(layout.centroid_bytes(list));
    }
    std::fs::write(
        rotation_path(segment),
        rotation_bytes(
            layout.dim() as u32,
            layout.nlist() as u32,
            u64::from(hasher.finalize()),
            matrix,
        ),
    )
    .unwrap();
}

fn rotation_bytes(d: u32, nlist: u32, crc: u64, matrix: &[f32]) -> Vec<u8> {
    let mut bytes = b"OXVROT01".to_vec();
    bytes.extend(d.to_le_bytes());
    bytes.extend(nlist.to_le_bytes());
    bytes.extend(crc.to_le_bytes());
    bytes.extend(matrix.iter().flat_map(|x| x.to_le_bytes()));
    bytes
}

/// The exact scan's hits and the IVF's, for one query.
fn both(
    segment: &Segment,
    ivf: &SegmentIvf,
    deleted: &[u64],
    query: &[f32],
    books: Option<&BookSet>,
    top_k: usize,
) -> (Vec<VectorHit>, Vec<VectorHit>) {
    let views = [ScanSegment {
        segment,
        deleted,
        links: &[],
    }];
    compare(&views, &[Some(ivf)], query, books, top_k, false)
}

/// The exact scan's hits over `views` and those through `ivfs`, reranked or not.
fn compare(
    views: &[ScanSegment<'_>],
    ivfs: &[Option<&SegmentIvf>],
    query: &[f32],
    books: Option<&BookSet>,
    top_k: usize,
    rerank: bool,
) -> (Vec<VectorHit>, Vec<VectorHit>) {
    let set = ScanSet {
        segments: views,
        reverse_links: &[],
    };
    let prepared = PreparedQuery::new(query, views[0].segment.codec()).unwrap();
    let request = ScanRequest {
        top_k,
        books,
        threads: 2,
        window_penalty: PENALTY,
    };
    let penalties = ScanPenalties {
        window: PENALTY,
        alias: PENALTY,
    };
    let cancel = CancellationToken::new();
    let exact = scan_with_penalties(&set, &prepared, &request, &[], penalties, &cancel).unwrap();
    (exact, ivf_hits(views, ivfs, query, books, top_k, rerank))
}

/// The hits through `ivfs` alone, reranked or not.
fn ivf_hits(
    views: &[ScanSegment<'_>],
    ivfs: &[Option<&SegmentIvf>],
    query: &[f32],
    books: Option<&BookSet>,
    top_k: usize,
    rerank: bool,
) -> Vec<VectorHit> {
    let set = ScanSet {
        segments: views,
        reverse_links: &[],
    };
    let prepared = PreparedQuery::new(query, views[0].segment.codec()).unwrap();
    let request = ScanRequest {
        top_k,
        books,
        threads: 2,
        window_penalty: PENALTY,
    };
    let penalties = ScanPenalties {
        window: PENALTY,
        alias: PENALTY,
    };
    scan_ivf(
        &set,
        ivfs,
        query,
        &prepared,
        &request,
        &[],
        penalties,
        &CancellationToken::new(),
        rerank,
    )
    .unwrap()
}

/// A hit's slot, window and records: everything but its score.
type Placed = (u32, u8, Vec<(String, u32, u8)>);

/// Each hit by key: everything but its score, which the IVF takes from its 8-bit codes.
fn by_key(hits: &[VectorHit]) -> BTreeMap<[u8; 16], Placed> {
    hits.iter()
        .map(|hit| {
            let records = hit
                .records
                .iter()
                .map(|r| (r.book.to_string(), r.hint, r.window))
                .collect();
            (hit.key.0, (hit.slot, hit.window, records))
        })
        .collect()
}

fn assert_alike(exact: &[VectorHit], via_ivf: &[VectorHit]) {
    assert_eq!(by_key(exact), by_key(via_ivf));
    let scores: BTreeMap<_, _> = exact.iter().map(|hit| (hit.key.0, hit.score)).collect();
    for hit in via_ivf {
        assert!(
            (scores[&hit.key.0] - hit.score).abs() < 0.02,
            "{} vs {}",
            scores[&hit.key.0],
            hit.score
        );
    }
    assert!(via_ivf
        .windows(2)
        .all(|pair| pair[0].score >= pair[1].score));
}

fn books(names: impl IntoIterator<Item = usize>) -> BookSet {
    names.into_iter().map(|b| format!("id:{b:05}")).collect()
}

#[test]
fn asked_for_every_vector_the_ivf_returns_what_the_scan_does() {
    let dir = TempDir::new("ivf_segment_all");
    let (segment, ivf) = fixture(&dir);
    let query = Random(5).unit(DIM);
    let (exact, via_ivf) = both(&segment, &ivf, &[], &query, None, 30_000);
    assert_eq!(exact.len(), BOOKS * PER_BOOK);
    assert_alike(&exact, &via_ivf);
}

#[test]
fn a_few_books_are_scored_exactly_and_answer_as_the_scan() {
    let dir = TempDir::new("ivf_segment_few");
    let (segment, ivf) = fixture(&dir);
    let filter = books([1, 2, 3]);
    let query = Random(6).unit(DIM);
    let (exact, via_ivf) = both(&segment, &ivf, &[], &query, Some(&filter), 30_000);
    // Three books' slots, and the extras of books 1 and 3 that lie outside them.
    assert!(exact.len() > 3 * PER_BOOK);
    assert_alike(&exact, &via_ivf);
}

#[test]
fn a_broad_filter_is_probed_among_its_own_lists_and_answers_as_the_scan() {
    let dir = TempDir::new("ivf_segment_broad");
    let (segment, ivf) = fixture(&dir);
    const BROAD: usize = 21;
    const _: () = assert!(BROAD * PER_BOOK > EXACT_FILTER_MAX);
    let filter = books(0..BROAD);
    let query = Random(7).unit(DIM);
    let (exact, via_ivf) = both(&segment, &ivf, &[], &query, Some(&filter), 30_000);
    assert!(exact.len() >= BROAD * PER_BOOK);
    assert_alike(&exact, &via_ivf);
}

#[test]
fn the_best_hits_agree_with_the_scan() {
    let dir = TempDir::new("ivf_segment_top");
    let (segment, ivf) = fixture(&dir);
    let mut random = Random(8);
    let (mut shared, mut total) = (0, 0);
    for _ in 0..20 {
        let query = random.unit(DIM);
        let (exact, via_ivf) = both(&segment, &ivf, &[], &query, None, 10);
        assert_eq!(via_ivf.len(), 10);
        let wanted: Vec<_> = exact.iter().map(|hit| hit.key).collect();
        shared += via_ivf
            .iter()
            .filter(|hit| wanted.contains(&hit.key))
            .count();
        total += 10;
    }
    // 8-bit codes reorder near ties only.
    assert!(shared * 10 >= total * 9, "{shared} of {total}");
}

#[test]
fn a_deleted_slot_is_never_returned() {
    let dir = TempDir::new("ivf_segment_deleted");
    let (segment, ivf) = fixture(&dir);
    let query = Random(9).unit(DIM);
    let (_, first) = both(&segment, &ivf, &[], &query, None, 5);
    let gone = first[0].slot;
    let mut deleted = vec![0u64; (BOOKS * PER_BOOK).div_ceil(64)];
    deleted[gone as usize / 64] |= 1 << (gone % 64);
    let (exact, via_ivf) = both(&segment, &ivf, &deleted, &query, None, 5);
    assert!(via_ivf.iter().all(|hit| hit.slot != gone));
    assert!(exact.iter().all(|hit| hit.slot != gone));
}

#[test]
fn a_segment_with_no_index_has_none_and_a_broken_one_is_refused() {
    let dir = TempDir::new("ivf_segment_open");
    let (segment, _) = fixture(&dir);
    let (index, runs) = sidecar_paths(segment.path());
    std::fs::remove_file(&runs).unwrap();
    assert!(SegmentIvf::open_beside(&segment).is_err());
    std::fs::remove_file(&index).unwrap();
    assert!(SegmentIvf::open_beside(&segment).unwrap().is_none());
}

#[test]
fn a_damaged_runs_table_is_searched_without_a_panic() {
    let dir = TempDir::new("ivf_segment_scrambled");
    let (segment, ivf) = fixture(&dir);
    let query = Random(21).unit(DIM);
    let sound: Vec<(u32, f32)> = ivf.search(&query, 50).unwrap();
    drop(ivf);
    crate::semantic::ivf::runs::tests::scramble(&sidecar_paths(segment.path()).1, 4);
    let ivf = SegmentIvf::open_beside(&segment).unwrap().unwrap();
    assert!(ivf.vectors().verify(&segment).is_err());
    // FAISS does not read the runs table.
    assert_eq!(ivf.search(&query, 50).unwrap(), sound);
    // A few books are scored exactly, all of them probed.
    for books in [vec![0], vec![1, 3], (0..BOOKS).collect()] {
        let found = ivf.search_books(&query, &books).unwrap();
        let mut slots: Vec<u32> = found.iter().map(|&(slot, _)| slot).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), found.len());
        assert!(slots.iter().all(|&slot| slot < segment.slot_count()));
    }
    let scorer = ivf.vectors().scorer(&query).unwrap();
    for slot in 0..segment.slot_count() {
        let _ = scorer.score(slot);
    }
}

/// How many of the exact top `k` the IVF returns over `queries` random queries, of all.
fn shared_best(
    views: &[ScanSegment<'_>],
    ivfs: &[Option<&SegmentIvf>],
    rerank: bool,
    queries: usize,
    k: usize,
) -> (usize, usize) {
    let mut random = Random(8);
    let (mut shared, mut total) = (0, 0);
    for _ in 0..queries {
        let query = random.unit(DIM);
        let (exact, via_ivf) = compare(views, ivfs, &query, None, k, rerank);
        assert_eq!(via_ivf.len(), k);
        if rerank {
            let scores: BTreeMap<_, _> = exact.iter().map(|hit| (hit.key.0, hit.score)).collect();
            for hit in via_ivf.iter().filter(|hit| scores.contains_key(&hit.key.0)) {
                assert_eq!(hit.score, scores[&hit.key.0]);
            }
        }
        shared += via_ivf
            .iter()
            .filter(|hit| exact.iter().any(|wanted| wanted.key == hit.key))
            .count();
        total += k;
    }
    (shared, total)
}

fn view<'a>(segment: &'a Segment) -> ScanSegment<'a> {
    ScanSegment {
        segment,
        deleted: &[],
        links: &[],
    }
}

#[test]
fn reranked_the_ivf_returns_the_scans_hits_and_scores() {
    let dir = TempDir::new("ivf_segment_rerank");
    let (segment, ivf) = fixture(&dir);
    let views = [view(&segment)];
    let few = books([1, 2, 3]);
    let broad = books(0..21);
    for (seed, filter) in [(5, None), (6, Some(&few)), (7, Some(&broad))] {
        let query = Random(seed).unit(DIM);
        let (exact, via_ivf) = compare(&views, &[Some(&ivf)], &query, filter, 30_000, true);
        assert_eq!(exact, via_ivf);
    }
}

#[test]
fn reranked_best_hits_carry_the_scans_scores_and_agree_at_least_as_well() {
    let dir = TempDir::new("ivf_segment_rerank_top");
    let (segment, ivf) = fixture(&dir);
    let views = [view(&segment)];
    let (plain, total) = shared_best(&views, &[Some(&ivf)], false, 20, 10);
    let (reranked, _) = shared_best(&views, &[Some(&ivf)], true, 20, 10);
    assert!(reranked >= plain, "{reranked} vs {plain} of {total}");
    assert!(reranked * 10 >= total * 9, "{reranked} of {total}");
}

#[test]
fn a_rotated_index_answers_as_the_scan_as_the_plain_one_does() {
    let dir = TempDir::new("ivf_segment_rotated");
    let (segment, ivf) = rotated_fixture(&dir);
    assert!(ivf.rotated());
    let few = books([1, 2, 3]);
    let broad = books(0..21);
    for (seed, filter) in [(5, None), (6, Some(&few)), (7, Some(&broad))] {
        let query = Random(seed).unit(DIM);
        let (exact, via_ivf) = both(&segment, &ivf, &[], &query, filter, 30_000);
        assert_alike(&exact, &via_ivf);
    }
    let views = [view(&segment)];
    let (shared, total) = shared_best(&views, &[Some(&ivf)], false, 20, 10);
    assert!(shared * 10 >= total * 9, "{shared} of {total}");
}

#[test]
fn a_rotation_preserves_the_plain_index_scores() {
    let plain_dir = TempDir::new("ivf_segment_rot_plain");
    let rotated_dir = TempDir::new("ivf_segment_rot_rotated");
    let (_, plain) = fixture(&plain_dir);
    let (_, rotated) = rotated_fixture(&rotated_dir);
    assert!(!plain.rotated());
    let query = Random(12).unit(DIM);
    let a: BTreeMap<u32, f32> = plain.search(&query, 50).unwrap().into_iter().collect();
    let b: BTreeMap<u32, f32> = rotated.search(&query, 50).unwrap().into_iter().collect();
    let shared: Vec<u32> = a
        .keys()
        .filter(|slot| b.contains_key(slot))
        .copied()
        .collect();
    assert!(shared.len() >= 40, "{} shared", shared.len());
    for slot in shared {
        assert!(
            (a[&slot] - b[&slot]).abs() < 0.02,
            "{} vs {}",
            a[&slot],
            b[&slot]
        );
    }
}

#[test]
fn a_stale_or_damaged_rotation_is_refused() {
    let dir = TempDir::new("ivf_segment_rot_refused");
    let (segment, _) = rotated_fixture(&dir);
    let path = rotation_path(segment.path());
    let good = std::fs::read(&path).unwrap();
    let crc = u64::from_le_bytes(good[16..24].try_into().unwrap());
    let matrix: Vec<f32> = good[24..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let d = DIM as u32;
    let nlist = NLIST as u32;
    let doubled: Vec<f32> = matrix.iter().map(|x| x * 2.0).collect();
    let mut magic = good.clone();
    magic[0] ^= 1;
    let mut nan = matrix.clone();
    nan[5] = f32::NAN;
    for bad in [
        rotation_bytes(d, nlist, crc ^ 1, &matrix),
        rotation_bytes(d, nlist + 1, crc, &matrix),
        rotation_bytes(d + 1, nlist, crc, &matrix),
        rotation_bytes(d, nlist, crc, &doubled),
        rotation_bytes(d, nlist, crc, &nan),
        good[..good.len() - 4].to_vec(),
        magic,
    ] {
        std::fs::write(&path, &bad).unwrap();
        assert!(SegmentIvf::open_beside(&segment).is_err());
    }
    std::fs::write(&path, &good).unwrap();
    assert!(SegmentIvf::open_beside(&segment)
        .unwrap()
        .unwrap()
        .rotated());

    // Beside an index of other centroids, the same file is stale.
    let other = TempDir::new("ivf_segment_rot_stale");
    let (plain, _) = fixture(&other);
    std::fs::write(rotation_path(plain.path()), &good).unwrap();
    assert!(SegmentIvf::open_beside(&plain).is_err());
    std::fs::remove_file(rotation_path(plain.path())).unwrap();
    assert!(!SegmentIvf::open_beside(&plain).unwrap().unwrap().rotated());
}

#[test]
fn a_delta_shares_its_base_rotation() {
    let dir = TempDir::new("ivf_segment_rot_delta");
    let matrix = rotation(DIM, 3);
    let (base, base_ivf) = rotated_fixture(&dir);
    let base_rotated = rotate_all(&matrix, &vectors_of(&base));

    let mut random = Random(21);
    let mut book = TestBook::named("id:99999");
    book.primary = (0..2_000)
        .map(|i| {
            (
                crate::semantic::oxv::testing::key(1_000_000 + i),
                i as u32,
                random.unit(DIM),
            )
        })
        .collect();
    let path = dir.join("delta.oxv");
    write_segment(
        &path,
        spec(PackageKind::Delta, 1, 2),
        Codec::f32(DIM).unwrap(),
        &[book],
        &[],
    );
    let delta = Segment::open(&path).unwrap();
    let (index, runs) = sidecar_paths(&path);
    // Built from the base's quantizer: the base's centroids, so the base's very file.
    write_test_index_trained_on(
        &index,
        DIM,
        NLIST,
        &base_rotated,
        &rotate_all(&matrix, &vectors_of(&delta)),
    );
    std::fs::copy(rotation_path(base.path()), rotation_path(&path)).unwrap();
    let layout = IvfLayout::open(&index).unwrap();
    build_runs(&layout, &delta).unwrap().write(&runs).unwrap();
    let delta_ivf = SegmentIvf::open_beside(&delta).unwrap().unwrap();
    assert!(delta_ivf.rotated());

    let views = [view(&base), view(&delta)];
    let ivfs = [Some(&base_ivf), Some(&delta_ivf)];
    let filter: BookSet = ["id:00002", "id:99999"]
        .into_iter()
        .map(String::from)
        .collect();
    for (seed, filter) in [(5, None), (6, Some(&filter))] {
        let query = Random(seed).unit(DIM);
        let (exact, via_ivf) = compare(&views, &ivfs, &query, filter, 30_000, false);
        assert!(via_ivf.iter().any(|hit| hit.seg == 1));
        assert_alike(&exact, &via_ivf);
        let (exact, reranked) = compare(&views, &ivfs, &query, filter, 30_000, true);
        assert_eq!(exact, reranked);
    }
    let (shared, total) = shared_best(&views, &ivfs, false, 20, 10);
    assert!(shared * 10 >= total * 9, "{shared} of {total}");
}

#[test]
fn a_slot_two_ways_admitted_fills_one_place() {
    let dir = TempDir::new("ivf_segment_twice");
    let (segment, ivf) = fixture(&dir);
    let views = [view(&segment)];
    // Book 1's extras, and slot 17: book 0's, and an extra of book 3.
    for filter in [books([1]), books([0, 3]), books([0, 1, 3])] {
        let query = Random(13).unit(DIM);
        let (all, _) = compare(&views, &[Some(&ivf)], &query, Some(&filter), 30_000, false);
        for rerank in [false, true] {
            let (exact, via_ivf) = compare(
                &views,
                &[Some(&ivf)],
                &query,
                Some(&filter),
                all.len(),
                rerank,
            );
            assert_eq!(via_ivf.len(), exact.len());
            if rerank {
                assert_eq!(exact, via_ivf);
            } else {
                assert_alike(&exact, &via_ivf);
            }
        }
    }
}

/// A segment stripped of its vectors over a rotated index keeps the rotation beside it,
/// names it, answers as the full segment through the same index, and decodes each slot
/// back into the model's space through `Rᵀ`.
#[test]
fn a_rotated_index_holds_a_vectorless_segments_vectors() {
    use crate::semantic::ivf::strip::strip_beside;
    let dir = TempDir::new("ivf_segment_rotated_vectorless");
    let (segment, ivf) = rotated_fixture(&dir);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let stripped = strip_beside(&segment, &out).unwrap();
    let vectorless = Segment::open(&stripped.segment.path).unwrap();
    let binding = vectorless.ivf_binding().unwrap();
    assert!(binding.rotated());
    assert_eq!(
        stripped.rotation,
        Some(rotation_path(&stripped.segment.path))
    );
    let stripped_ivf = SegmentIvf::open_beside(&vectorless).unwrap().unwrap();
    assert!(stripped_ivf.rotated());

    let few = books([1, 2, 3]);
    for (seed, filter) in [(5, None), (6, Some(&few))] {
        let query = Random(seed).unit(DIM);
        let full = ivf_hits(
            &[view(&segment)],
            &[Some(&ivf)],
            &query,
            filter,
            3_000,
            false,
        );
        let alone = ivf_hits(
            &[view(&vectorless)],
            &[Some(&stripped_ivf)],
            &query,
            filter,
            3_000,
            false,
        );
        assert_eq!(full, alone);
        // Rerank has nothing to rescore a vectorless segment from, and leaves it as it is.
        let reranked = ivf_hits(
            &[view(&vectorless)],
            &[Some(&stripped_ivf)],
            &query,
            filter,
            3_000,
            true,
        );
        assert_eq!(reranked, alone);
    }
    let vectors = vectors_of(&segment);
    let mut decoded = vec![0f32; DIM];
    for slot in (0..segment.slot_count()).step_by(997) {
        stripped_ivf.vectors().decode(slot, &mut decoded).unwrap();
        let original = &vectors[slot as usize * DIM..(slot as usize + 1) * DIM];
        let cosine: f32 = decoded.iter().zip(original).map(|(a, b)| a * b).sum();
        assert!(cosine > 0.98, "slot {slot}: {cosine}");
    }

    // Without the rotation it names, or beside another, it does not open.
    let rot = stripped.rotation.unwrap();
    let held = rot.with_extension("held");
    drop(stripped_ivf);
    std::fs::rename(&rot, &held).unwrap();
    let error = SegmentIvf::open_beside(&vectorless)
        .unwrap_err()
        .to_string();
    assert!(error.contains("names one"), "{error}");
    let mut other = std::fs::read(&held).unwrap();
    let last = other.len() - 1;
    other[last] ^= 1;
    std::fs::write(&rot, other).unwrap();
    assert!(SegmentIvf::open_beside(&vectorless).is_err());
}

/// An index of coarser codes than SQ8 only picks candidates: every slot it reaches, filtered
/// or not, is scored from the segment's vectors, rerank asked for or not.
#[test]
fn compact_codes_are_rescored_from_the_vectors_whatever_rerank_says() {
    for description in compact_descriptions() {
        let dir = TempDir::new("ivf_segment_compact");
        let (segment, ivf) = compact_fixture(&dir, &description);
        assert!(!ivf.vectors().kind().scores_alone(), "{description}");
        let views = [view(&segment)];
        let few = books([1, 2, 3]);
        let broad = books(0..21);
        for (seed, filter) in [(5, None), (6, Some(&few)), (7, Some(&broad))] {
            let query = Random(seed).unit(DIM);
            for rerank in [false, true] {
                let (exact, via_ivf) =
                    compare(&views, &[Some(&ivf)], &query, filter, 30_000, rerank);
                assert_eq!(exact, via_ivf, "{description}");
            }
        }
        // The best few: picked by the codes, scored as the scan scores them.
        let (shared, total) = shared_best(&views, &[Some(&ivf)], true, 20, 10);
        assert!(
            shared * 10 >= total * 9,
            "{description}: {shared} of {total}"
        );
        let (unasked, _) = shared_best(&views, &[Some(&ivf)], false, 20, 10);
        assert_eq!(unasked, shared, "{description}");
    }
}

/// A vectorless segment's index scores every slot alone: coarser codes cannot, so a segment
/// is not stripped to them, and one whose index was swapped for them does not open.
#[test]
fn compact_codes_never_hold_a_vectorless_segments_vectors() {
    use crate::semantic::ivf::strip::strip_beside;
    let dir = TempDir::new("ivf_segment_compact_vectorless");
    let (segment, ivf) = compact_fixture(&dir, &format!("IVF{NLIST},SQ4"));
    drop(ivf);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let error = strip_beside(&segment, &out).unwrap_err().to_string();
    assert!(
        error.contains("SQ4 codes, which only pick candidates"),
        "{error}"
    );
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 0);

    let plain = TempDir::new("ivf_segment_compact_vectorless_plain");
    let (segment, ivf) = fixture(&plain);
    drop(ivf);
    let stripped = strip_beside(&segment, &out).unwrap();
    let vectorless = Segment::open(&stripped.segment.path).unwrap();
    // The stripped index may be a hard link to the full segment's: replaced, not rewritten.
    std::fs::remove_file(&stripped.index).unwrap();
    let vectors = vectors_of(&segment);
    write_test_index_of(
        &stripped.index,
        DIM,
        &format!("IVF{NLIST},PQ8"),
        &vectors,
        &vectors,
    );
    let error = SegmentIvf::open_beside(&vectorless)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("PQ8 codes, which only pick candidates"),
        "{error}"
    );
}

/// Coarser codes are searched as FAISS searches them — 4-bit ones scanned in Rust over the
/// lists FAISS would probe: the same best codes, at the scores FAISS gives them.
#[test]
fn compact_codes_are_searched_as_faiss_searches_them() {
    for description in compact_descriptions() {
        let dir = TempDir::new("ivf_segment_compact_search");
        let (_segment, ivf) = compact_fixture(&dir, &description);
        let mut random = Random(31);
        for _ in 0..10 {
            let query = random.unit(DIM);
            let ours = ivf.search(&query, 40).unwrap();
            let theirs = ivf.faiss.search(&query, 40, NPROBE, None).unwrap();
            assert_eq!(ours.len(), 40);
            assert!(ours.windows(2).all(|pair| pair[0].1 >= pair[1].1));
            for (a, b) in ours.iter().zip(&theirs) {
                assert!((a.1 - b.1).abs() < 1e-4, "{description}: {a:?} vs {b:?}");
            }
            let wanted: std::collections::HashSet<u32> = theirs.iter().map(|h| h.0).collect();
            let shared = ours.iter().filter(|h| wanted.contains(&h.0)).count();
            assert!(shared >= 38, "{description}: {shared} of 40");
        }
    }
}
