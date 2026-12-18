use super::*;
use crate::distribution::package::PackageKind;
use crate::semantic::ivf::layout::tests::Spec;
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::testing::{random_books, spec, write_segment, Random, TempDir};
use std::collections::BTreeSet;
use std::path::PathBuf;

const DIM: usize = 8;
const NLIST: usize = 5;

/// A segment of six books, some with extras (one naming a slot of its own book), and an
/// index whose ids are its slots, dealt across the lists at random in ascending order.
fn fixture(dir: &TempDir, seed: u64) -> (PathBuf, PathBuf, Segment, IvfLayout) {
    let mut random = Random(seed);
    let mut books = random_books(&mut random, 6, 9, DIM, 0);
    books[0].extras = vec![(100, 20), (101, 40)];
    books[2].extras = vec![(102, 3), (103, 19), (104, 52)];
    books[4].extras = vec![(105, 36)];
    let segment_path = dir.join("seg.oxv");
    write_segment(
        &segment_path,
        spec(PackageKind::Base, 0, 1),
        Codec::f32(DIM).unwrap(),
        &books,
        &[],
    );
    let segment = Segment::open(&segment_path).unwrap();
    let mut index = Spec::random(&mut random, DIM, &[0; NLIST]);
    for slot in 0..segment.slot_count() {
        let list = (random.next() % NLIST as u64) as usize;
        let code = (0..DIM).map(|_| (random.next() >> 56) as u8).collect();
        index.lists[list].push((code, i64::from(slot)));
    }
    index.sparse = false;
    let index_path = index.write(dir, "seg.ivf.faiss");
    let layout = IvfLayout::open(&index_path).unwrap();
    (segment_path, index_path, segment, layout)
}

/// Every slot a book reaches, from its runs, against the segment.
fn check_coverage(runs: &Runs, layout: &IvfLayout, segment: &Segment) {
    assert_eq!(runs.book_count(), segment.books().len());
    for (index, book) in segment.books().iter().enumerate() {
        let mut want: BTreeSet<i64> = book.slots.clone().map(i64::from).collect();
        want.extend(book.extras.clone().map(|e| i64::from(segment.extra(e).0)));
        let mut got = Vec::new();
        let book_runs = runs.runs_of(index);
        for (i, run) in book_runs.iter().enumerate() {
            let ids = layout.ids(run.list as usize);
            got.extend((run.offset..run.offset + run.count).map(|o| ids.get(o as usize)));
            if i > 0 {
                let p = book_runs[i - 1];
                assert!(
                    (p.list, p.offset + p.count) < (run.list, run.offset),
                    "{p:?} {run:?}"
                );
            }
        }
        let distinct: BTreeSet<i64> = got.iter().copied().collect();
        assert_eq!(
            distinct.len(),
            got.len(),
            "book {index} reaches a slot twice"
        );
        assert_eq!(distinct, want, "book {index}");
    }
}

#[test]
fn runs_cover_each_books_slots_and_extras_once() {
    let dir = TempDir::new("ivf_runs_build");
    let (_, _, segment, layout) = fixture(&dir, 1);
    let runs = build_runs(&layout, &segment).unwrap();
    check_coverage(&runs, &layout, &segment);
    // Book 2's extra naming slot 19, one of its own, is not counted twice.
    let covered: u32 = runs.runs_of(2).iter().map(|r| r.count).sum();
    assert_eq!(covered, 9 + 2);
    assert_eq!(runs.segment_id(), segment.segment_id());
}

#[test]
fn a_written_table_opens_mapped_and_equal() {
    let dir = TempDir::new("ivf_runs_roundtrip");
    let (_, _, segment, layout) = fixture(&dir, 2);
    let built = build_runs(&layout, &segment).unwrap();
    let path = dir.join("seg.ivf.runs");
    built.write(&path).unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().len() as usize,
        64 + 8 * (segment.books().len() + 1)
            + 12 * built.run_count()
            + 2 * segment.slot_count() as usize
            + 4
    );
    let opened = Runs::open(&path, &layout, &segment).unwrap();
    assert_eq!(opened.all(), built.all());
    assert_eq!(opened.to_bytes(), built.to_bytes());
    assert_eq!(opened.index_crc(), layout.fingerprint());
    check_coverage(&opened, &layout, &segment);
}

#[test]
fn each_slot_names_the_list_that_holds_it() {
    let dir = TempDir::new("ivf_runs_slot_lists");
    let (_, _, segment, layout) = fixture(&dir, 5);
    let path = dir.join("seg.ivf.runs");
    build_runs(&layout, &segment).unwrap().write(&path).unwrap();
    let runs = Runs::open(&path, &layout, &segment).unwrap();
    assert_eq!(runs.slot_count(), segment.slot_count());
    for slot in 0..segment.slot_count() {
        let ids = layout.ids(runs.slot_list(slot));
        assert!(ids.iter().any(|id| id == i64::from(slot)), "slot {slot}");
    }
}

fn refusal(path: &Path, bytes: &[u8], layout: &IvfLayout, segment: &Segment) -> String {
    std::fs::write(path, bytes).unwrap();
    match Runs::open(path, layout, segment) {
        Ok(_) => panic!("opened a bad runs table"),
        Err(VectorStoreError::OpenFailed { reason } | VectorStoreError::Corrupted { reason }) => {
            reason
        }
        Err(other) => panic!("unexpected error {other}"),
    }
}

/// `bytes` with its CRC made good again.
fn resealed(mut bytes: Vec<u8>) -> Vec<u8> {
    let at = bytes.len() - 4;
    let crc = crc32fast::hash(&bytes[..at]);
    bytes[at..].copy_from_slice(&crc.to_le_bytes());
    bytes
}

#[test]
fn a_damaged_or_foreign_table_is_refused() {
    let dir = TempDir::new("ivf_runs_bad");
    let (_, _, segment, layout) = fixture(&dir, 3);
    let good = build_runs(&layout, &segment).unwrap().to_bytes();
    let path = dir.join("bad.ivf.runs");
    let runs_at = 64 + 8 * (segment.books().len() + 1);
    let lists_at = good.len() - 4 - 2 * segment.slot_count() as usize;

    let mut flipped = good.clone();
    flipped[runs_at] ^= 1;
    assert!(refusal(&path, &flipped, &layout, &segment).contains("CRC"));

    let mut other_segment = good.clone();
    other_segment[24] ^= 1;
    let reason = refusal(&path, &resealed(other_segment), &layout, &segment);
    assert!(reason.contains("another id"), "{reason}");

    // The first run pushed past its list's end.
    let mut past = good.clone();
    let list = u32::from_le_bytes(past[runs_at..runs_at + 4].try_into().unwrap());
    let len = layout.list_len(list as usize) as u32;
    past[runs_at + 4..runs_at + 8].copy_from_slice(&len.to_le_bytes());
    let reason = refusal(&path, &resealed(past), &layout, &segment);
    assert!(reason.contains("outside its list"), "{reason}");

    // A book start that falls back.
    let mut falling = good.clone();
    falling[72..80].copy_from_slice(&u64::MAX.to_le_bytes());
    let reason = refusal(&path, &resealed(falling), &layout, &segment);
    assert!(reason.contains("do not rise"), "{reason}");

    // One run fewer than the header declares.
    let mut short = good.clone();
    short.drain(runs_at..runs_at + 12);
    let reason = refusal(&path, &resealed(short), &layout, &segment);
    assert!(reason.contains("do not fill"), "{reason}");

    // A table of the first version: no bindings, no slots' lists.
    let mut v1 = good.clone();
    v1[8..12].copy_from_slice(&1u32.to_le_bytes());
    let reason = refusal(&path, &resealed(v1), &layout, &segment);
    assert!(reason.contains("version 1"), "{reason}");

    // Built from other bytes under the segment's id, or against another index; a slot count
    // that is not the segment's.
    for (at, says) in [
        (44, "other bytes"),
        (48, "another index"),
        (56, "another id"),
    ] {
        let mut other = good.clone();
        other[at] ^= 1;
        let reason = refusal(&path, &resealed(other), &layout, &segment);
        assert!(reason.contains(says), "{reason}");
    }

    // A slot naming a list past the last, and one naming another list than its own.
    let mut past_last = good.clone();
    past_last[lists_at..lists_at + 2].copy_from_slice(&(NLIST as u16).to_le_bytes());
    let reason = refusal(&path, &resealed(past_last), &layout, &segment);
    assert!(reason.contains("past"), "{reason}");
    let mut moved = good.clone();
    let list = u16::from_le_bytes([moved[lists_at], moved[lists_at + 1]]);
    moved[lists_at..lists_at + 2].copy_from_slice(&((list + 1) % NLIST as u16).to_le_bytes());
    let reason = refusal(&path, &resealed(moved), &layout, &segment);
    assert!(reason.contains("which holds"), "{reason}");
}

#[test]
fn an_index_whose_ids_are_not_the_slots_is_refused() {
    let dir = TempDir::new("ivf_runs_ids");
    let (_, index_path, segment, _) = fixture(&dir, 4);
    let bytes = std::fs::read(&index_path).unwrap();
    let layout = IvfLayout::open(&index_path).unwrap();
    // The first id of a list made a copy of its second: out of order.
    let list = (0..NLIST).find(|&l| layout.list_len(l) >= 2).unwrap();
    let at = layout.ids_range(list).start;
    let mut unordered = bytes.clone();
    unordered.copy_within(at + 8..at + 16, at);
    std::fs::write(&index_path, &unordered).unwrap();
    let error = build_runs(&IvfLayout::open(&index_path).unwrap(), &segment)
        .unwrap_err()
        .to_string();
    assert!(error.contains("ascend"), "{error}");

    // The first id of a list made one of another list's, still below its second.
    let second = layout.ids(list).get(1);
    let copied = (0..NLIST)
        .filter(|&other| other != list)
        .flat_map(|other| layout.ids(other).iter())
        .find(|&id| id < second)
        .unwrap();
    let mut twice = bytes.clone();
    twice[at..at + 8].copy_from_slice(&copied.to_le_bytes());
    std::fs::write(&index_path, &twice).unwrap();
    let layout = IvfLayout::open(&index_path).unwrap();
    let error = build_runs(&layout, &segment).unwrap_err().to_string();
    assert!(error.contains("twice"), "{error}");

    let mut outside = bytes;
    outside[at..at + 8].copy_from_slice(&999i64.to_le_bytes());
    std::fs::write(&index_path, &outside).unwrap();
    let layout = IvfLayout::open(&index_path).unwrap();
    let error = build_runs(&layout, &segment).unwrap_err().to_string();
    assert!(error.contains("not a slot"), "{error}");
}

#[test]
fn a_table_opens_only_beside_the_bytes_and_the_index_it_was_built_from() {
    let (dir_a, dir_b) = (
        TempDir::new("ivf_runs_bound_a"),
        TempDir::new("ivf_runs_bound_b"),
    );
    // The same keys in the same slots, other vectors: one segment id, other bytes — a
    // release published again — and another index.
    let (_, _, segment_a, layout_a) = fixture(&dir_a, 5);
    let (_, _, segment_b, layout_b) = fixture(&dir_b, 6);
    assert_eq!(segment_a.segment_id(), segment_b.segment_id());
    assert_ne!(segment_a.header_crc32(), segment_b.header_crc32());
    assert_eq!(layout_a.nlist(), layout_b.nlist());
    let path = dir_a.join("seg.ivf.runs");
    build_runs(&layout_a, &segment_a)
        .unwrap()
        .write(&path)
        .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert!(Runs::open(&path, &layout_a, &segment_a).is_ok());
    let reason = refusal(&path, &bytes, &layout_a, &segment_b);
    assert!(reason.contains("other bytes"), "{reason}");
    let reason = refusal(&path, &bytes, &layout_b, &segment_a);
    assert!(reason.contains("another index"), "{reason}");
}
