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

/// Every run of the table at `path` and every slot's list made garbage, in place, its CRC
/// left as it was: runs past their lists' ends, in lists past the last, empty, or whose ends
/// overflow `u32`; lists past the last for slots. Its header and book starts stay sound, so
/// it opens.
pub(crate) fn scramble(path: &Path, seed: u64) {
    let mut bytes = std::fs::read(path).unwrap();
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as u64;
    let (books, nlist) = (u32_at(12) as usize, u32_at(40));
    let runs = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
    let slots = u64::from_le_bytes(bytes[56..64].try_into().unwrap()) as usize;
    let runs_at = HEADER_LEN + (books + 1) * 8;
    let lists_at = runs_at + runs * RUN_LEN;
    let mut random = Random(seed);
    for run in 0..runs {
        let r = random.next();
        let (offset, count) = match r >> 61 {
            0 => (u32::MAX, u32::MAX),
            1 => (7, 0),
            2 => (u32::MAX - 1, 5),
            _ => ((r >> 8) as u32 % 4000, (r >> 32) as u32 % 4000),
        };
        let at = runs_at + run * RUN_LEN;
        bytes[at..at + 4].copy_from_slice(&((r % (nlist + 3)) as u32).to_le_bytes());
        bytes[at + 4..at + 8].copy_from_slice(&offset.to_le_bytes());
        bytes[at + 8..at + 12].copy_from_slice(&count.to_le_bytes());
    }
    for slot in 0..slots {
        let r = random.next();
        let list = if r >> 63 == 0 {
            u16::MAX
        } else {
            (r % (nlist + 3)) as u16
        };
        bytes[lists_at + slot * 2..lists_at + slot * 2 + 2].copy_from_slice(&list.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

fn refusal(path: &Path, bytes: &[u8], layout: &IvfLayout, segment: &Segment) -> String {
    std::fs::write(path, bytes).unwrap();
    match Runs::open(path, layout, segment).and_then(|runs| runs.verify(layout, segment)) {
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
fn a_table_damaged_past_its_header_opens_and_fails_verification() {
    let dir = TempDir::new("ivf_runs_lazy");
    let (_, _, segment, layout) = fixture(&dir, 7);
    let path = dir.join("seg.ivf.runs");
    build_runs(&layout, &segment).unwrap().write(&path).unwrap();
    let good = std::fs::read(&path).unwrap();
    let runs_at = 64 + 8 * (segment.books().len() + 1);
    let lists_at = good.len() - 4 - 2 * segment.slot_count() as usize;
    let verified = |bytes: &[u8]| {
        std::fs::write(&path, bytes).unwrap();
        let runs = Runs::open(&path, &layout, &segment).unwrap();
        match runs.verify(&layout, &segment) {
            Err(VectorStoreError::Corrupted { reason }) => (runs, reason),
            other => panic!("{other:?}"),
        }
    };

    let mut flipped = good.clone();
    flipped[runs_at + 4] ^= 1;
    let (_, reason) = verified(&flipped);
    assert!(reason.contains("CRC"), "{reason}");

    // The first run moved past the last list: read as it is, and outside.
    let mut past = good.clone();
    past[runs_at..runs_at + 4].copy_from_slice(&(NLIST as u32).to_le_bytes());
    let (runs, reason) = verified(&resealed(past));
    assert!(reason.contains("outside its list"), "{reason}");
    let first = runs.all()[0];
    assert_eq!(first.list, NLIST as u32);
    assert!(!first.inside(&layout));
    // Windows refuses to write a file still mapped.
    drop(runs);

    let mut nowhere = good.clone();
    nowhere[lists_at..lists_at + 2].copy_from_slice(&u16::MAX.to_le_bytes());
    let (runs, reason) = verified(&resealed(nowhere));
    assert!(reason.contains("past"), "{reason}");
    assert_eq!(runs.slot_list(0), usize::from(u16::MAX));
    drop(runs);

    std::fs::write(&path, &good).unwrap();
    scramble(&path, 1);
    let runs = Runs::open(&path, &layout, &segment).unwrap();
    assert!(runs.verify(&layout, &segment).is_err());
    for book in 0..runs.book_count() {
        assert!(runs.runs_of(book).len() <= runs.run_count());
    }
    assert!(runs.all().iter().any(|run| !run.inside(&layout)));
}

#[test]
fn an_index_whose_ids_are_not_the_slots_is_refused() {
    let dir = TempDir::new("ivf_runs_ids");
    let (_, index_path, segment, _) = fixture(&dir, 4);
    let bytes = std::fs::read(&index_path).unwrap();
    // Every layout is dropped before the file is rewritten: Windows refuses to write a
    // file that is still mapped.
    let (at, copied) = {
        let layout = IvfLayout::open(&index_path).unwrap();
        let list = (0..NLIST).find(|&l| layout.list_len(l) >= 2).unwrap();
        let second = layout.ids(list).get(1);
        let copied = (0..NLIST)
            .filter(|&other| other != list)
            .flat_map(|other| layout.ids(other).iter())
            .find(|&id| id < second)
            .unwrap();
        (layout.ids_range(list).start, copied)
    };
    let refusal = |bytes: &[u8]| {
        std::fs::write(&index_path, bytes).unwrap();
        build_runs(&IvfLayout::open(&index_path).unwrap(), &segment)
            .unwrap_err()
            .to_string()
    };

    // The first id of a list made a copy of its second: out of order.
    let mut unordered = bytes.clone();
    unordered.copy_within(at + 8..at + 16, at);
    let error = refusal(&unordered);
    assert!(error.contains("ascend"), "{error}");

    // The first id of a list made one of another list's, still below its second.
    let mut twice = bytes.clone();
    twice[at..at + 8].copy_from_slice(&copied.to_le_bytes());
    let error = refusal(&twice);
    assert!(error.contains("twice"), "{error}");

    let mut outside = bytes;
    outside[at..at + 8].copy_from_slice(&999i64.to_le_bytes());
    let error = refusal(&outside);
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
    let opened = Runs::open(&path, &layout_a, &segment_a).unwrap();
    opened.verify(&layout_a, &segment_a).unwrap();
    drop(opened);
    let reason = refusal(&path, &bytes, &layout_a, &segment_b);
    assert!(reason.contains("other bytes"), "{reason}");
    let reason = refusal(&path, &bytes, &layout_b, &segment_a);
    assert!(reason.contains("another index"), "{reason}");
}

#[test]
fn a_table_written_in_bounded_memory_is_the_built_one_byte_for_byte() {
    for seed in 0..4 {
        let dir = TempDir::new(&format!("ivf_runs_bounded_{seed}"));
        let (_, _, segment, layout) = fixture(&dir, 40 + seed);
        let path = dir.join(&format!("bounded-{seed}.ivf.runs"));
        let count = write_runs_bounded(&layout, &segment, &path).unwrap();
        let built = build_runs(&layout, &segment).unwrap();
        assert_eq!(count, built.run_count() as u64);
        assert_eq!(std::fs::read(&path).unwrap(), built.to_bytes());
        Runs::check_written(&path).unwrap();
        let opened = Runs::open(&path, &layout, &segment).unwrap();
        opened.verify(&layout, &segment).unwrap();
    }
}
