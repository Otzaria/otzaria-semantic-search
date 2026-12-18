use super::*;
use crate::cancellation::CancellationToken;
use crate::distribution::package::PackageKind;
use crate::semantic::ivf::faiss::write_test_index;
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::runs::build_runs;
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::kernel::PreparedQuery;
use crate::semantic::oxv::scan::{
    scan_ivf, scan_with_penalties, ScanPenalties, ScanRequest, ScanSegment, ScanSet,
};
use crate::semantic::oxv::testing::{random_books, spec, write_segment, Random, TempDir};
use crate::semantic::resolve::{BookSet, VectorHit};
use std::collections::BTreeMap;

const DIM: usize = 16;
const NLIST: usize = 8;
const BOOKS: usize = 24;
const PER_BOOK: usize = 1_000;
const PENALTY: f32 = 0.05;

/// 24,000 slots in 24 books, some with extras and long-line windows, and the index and
/// runs table beside them. Every list is probed: `NLIST` is below [`NPROBE`].
fn fixture(dir: &TempDir) -> (Segment, SegmentIvf) {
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
    let vectors: Vec<f32> = (0..segment.slot_count())
        .flat_map(|slot| {
            segment
                .vector(slot)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect::<Vec<_>>()
        })
        .collect();
    let (index, runs) = sidecar_paths(&path);
    write_test_index(&index, DIM, NLIST, &vectors);
    let layout = IvfLayout::open(&index).unwrap();
    build_runs(&layout, &segment).unwrap().write(&runs).unwrap();
    let ivf = SegmentIvf::open_beside(&segment).unwrap().unwrap();
    (segment, ivf)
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
    let set = ScanSet {
        segments: &views,
        reverse_links: &[],
    };
    let prepared = PreparedQuery::new(query, segment.codec()).unwrap();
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
    let via_ivf = scan_ivf(
        &set,
        &[Some(ivf)],
        query,
        &prepared,
        &request,
        &[],
        penalties,
        &cancel,
    )
    .unwrap();
    (exact, via_ivf)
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
