//! The segment format end to end: what the writer writes, the reader reads back, and
//! every kind of damage is refused where the format says it is.

use super::codec::Codec;
use super::format::{
    DirectoryEntry, Header, SectionKind, BLOCK_SIZE, HEADER_LEN, SECTION_BLOCKSUMMED,
    SECTION_CRITICAL,
};
use super::reader::Segment;
use super::testing::{key, random_books, spec, write_segment, Random, TempDir, TestBook};
use super::writer::{segment_id, SegmentBuilder, SegmentSpec};
use crate::cancellation::CancellationToken;
use crate::distribution::package::{PackageCounts, PackageKind};
use crate::errors::VectorStoreError;
use crate::semantic::chunk_key::ChunkKey;
use sha2::{Digest, Sha256};
use std::path::Path;

const DIM: usize = 16;

/// A delta with every kind of record: three books, primaries in all of them, extras of a
/// key within its own book and across books, foreign records, tombstones.
fn delta_books(random: &mut Random) -> Vec<TestBook> {
    let mut a = TestBook::named("id:1");
    a.primary = vec![(key(1), 0, random.unit(DIM)), (key(2), 3, random.unit(DIM))];
    // Key 1 again, further down the same book.
    a.extras = vec![(9, 0)];
    let mut b = TestBook::named("id:10");
    b.primary = vec![(key(3), 1, random.unit(DIM))];
    // Keys 2 and 3 in this book too, out of hint order on purpose: the writer sorts.
    b.extras = vec![(7, 1), (4, 2)];
    b.foreign = vec![(key(100), 5), (key(101), 2)];
    let mut c = TestBook::named("id:2");
    c.foreign = vec![(key(102), 0)];
    vec![a, b, c]
}

fn open(path: &Path) -> Segment {
    Segment::open(path).unwrap()
}

fn corrupted(result: Result<Segment, VectorStoreError>) -> String {
    match result {
        Err(VectorStoreError::Corrupted { reason }) => reason,
        Err(other) => panic!("expected a corrupted segment, got {other}"),
        Ok(_) => panic!("expected a corrupted segment, and it opened"),
    }
}

#[test]
fn a_written_segment_reads_back_record_for_record() {
    let dir = TempDir::new("round_trip");
    let mut random = Random(7);
    let books = delta_books(&mut random);
    let codec = Codec::calibrate_i8_sym_dim(
        &books
            .iter()
            .flat_map(|book| book.primary.iter().map(|(_, _, v)| v.as_slice()))
            .collect::<Vec<_>>(),
        1.0,
    )
    .unwrap();
    let path = dir.join("delta.oxv");
    let written = write_segment(
        &path,
        spec(PackageKind::Delta, 29, 30),
        codec.clone(),
        &books,
        &[key(201), key(200), key(201)],
    );

    assert_eq!(
        written.counts,
        PackageCounts {
            books: 3,
            slots: 3,
            extras: 3,
            foreign: 3,
            tombstones: 2,
        }
    );
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(written.size, bytes.len() as u64);
    assert_eq!(written.sha256, <[u8; 32]>::from(Sha256::digest(&bytes)));
    assert_eq!(written.clipped_components, 0);

    let segment = open(&path);
    assert_eq!(segment.kind(), PackageKind::Delta);
    assert_eq!(segment.counts(), written.counts);
    assert_eq!(segment.segment_id(), written.segment_id);
    assert_eq!(segment.codec(), &codec);
    assert_eq!(segment.codec_params_sha256(), codec.params_sha256());
    assert_eq!(
        (segment.from_library_version(), segment.to_library_version()),
        (29, 30)
    );
    assert_eq!(segment.library_release_tag(), "v30-20260930120000");
    segment
        .verify_blocks(&CancellationToken::new(), |_| {})
        .unwrap();

    let names: Vec<&str> = segment.books().iter().map(|book| &*book.name).collect();
    assert_eq!(names, ["id:1", "id:10", "id:2"]);
    assert_eq!(segment.books()[0].slots, 0..2);
    assert_eq!(segment.books()[1].slots, 2..3);
    assert_eq!(segment.books()[2].slots, 3..3);

    // Primary records: key, hint and the vector the codec made of it.
    let mut expected_bytes = vec![0u8; codec.bytes_per_vector()];
    for (slot, (k, hint, vector)) in books.iter().flat_map(|b| b.primary.iter()).enumerate() {
        let slot = slot as u32;
        assert_eq!(segment.key(slot), *k);
        assert_eq!(segment.hint(slot), *hint);
        codec.encode(vector, &mut expected_bytes);
        assert_eq!(segment.vector(slot), expected_bytes.as_slice());
    }
    assert_eq!(segment.book_of_slot(0), 0);
    assert_eq!(segment.book_of_slot(1), 0);
    assert_eq!(segment.book_of_slot(2), 1);

    // Extras: grouped by book, in hint order, and reachable from their slot.
    let extras: Vec<(u32, u32)> = (0..3).map(|i| segment.extra(i)).collect();
    assert_eq!(extras, [(0, 9), (2, 4), (1, 7)]);
    assert!(segment.has_extras(0) && segment.has_extras(1) && segment.has_extras(2));
    let of = |slot| segment.extras_of_slot(slot).collect::<Vec<_>>();
    assert_eq!(of(0), [0]);
    assert_eq!(of(1), [2]);
    assert_eq!(of(2), [1]);
    assert_eq!(segment.book_of_extra(0), 0);
    assert_eq!(segment.book_of_extra(1), 1);
    assert_eq!(segment.book_of_extra(2), 1);

    // Foreign records, in hint order within their book, and the tombstones sorted once.
    let foreign: Vec<(ChunkKey, u32, u32)> = (0..3).map(|i| segment.foreign_record(i)).collect();
    assert_eq!(
        foreign,
        [(key(101), 1, 2), (key(100), 1, 5), (key(102), 2, 0)]
    );
    let mut tombstones = vec![key(200), key(201)];
    tombstones.sort();
    assert_eq!(
        (0..2).map(|i| segment.tombstone(i)).collect::<Vec<_>>(),
        tombstones
    );
}

#[test]
fn the_f32_codec_stores_the_vector_exactly() {
    let dir = TempDir::new("f32");
    let mut random = Random(8);
    let books = random_books(&mut random, 3, 4, DIM, 0);
    let path = dir.join("base.oxv");
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 30),
        Codec::f32(DIM).unwrap(),
        &books,
        &[],
    );
    let segment = open(&path);
    let mut decoded = vec![0f32; DIM];
    for (slot, (_, _, vector)) in books.iter().flat_map(|b| b.primary.iter()).enumerate() {
        segment.codec().decode(
            segment.vector(slot as u32),
            segment.vector_scale(slot as u32),
            &mut decoded,
        );
        assert_eq!(&decoded, vector);
    }
}

/// Sections past 1 MiB are cut into several blocks, each with its own CRC.
/// `i8-sym-vec`: every slot's scale is the one its vector encoded with, in VECTOR_SCALES
/// after the codes; each vector decodes to within half a step of itself; and a flipped
/// byte among the scales is a block CRC that fails.
#[test]
fn a_scale_per_vector_is_stored_apart_and_checked_by_block() {
    let dir = TempDir::new("per_vector");
    let mut random = Random(9);
    let books = random_books(&mut random, 4, 300, DIM, 0);
    let codec = Codec::i8_sym_vec(DIM).unwrap();
    let path = dir.join("base.oxv");
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 30),
        codec.clone(),
        &books,
        &[],
    );
    let segment = open(&path);
    let scales = section(&segment_header(&path), SectionKind::VectorScales);
    let vectors = section(&segment_header(&path), SectionKind::Vectors);
    assert_eq!(scales.elem_count, 1200);
    assert!(
        scales.offset > vectors.offset,
        "the scales follow the codes"
    );
    let (mut codes, mut decoded) = (vec![0u8; DIM], vec![0f32; DIM]);
    for (slot, (_, _, vector)) in books.iter().flat_map(|b| b.primary.iter()).enumerate() {
        let scale = codec.encode(vector, &mut codes).scale;
        assert_eq!(segment.vector_scale(slot as u32), scale);
        assert_eq!(segment.vector(slot as u32), codes.as_slice());
        segment
            .codec()
            .decode(segment.vector(slot as u32), scale, &mut decoded);
        for (value, original) in decoded.iter().zip(vector) {
            assert!((value - original).abs() <= scale.unwrap() / 2.0 + 1e-7);
        }
    }
    segment
        .verify_blocks(&CancellationToken::new(), |_| {})
        .unwrap();
    drop(segment);

    flip(&path, scales.offset + 17);
    let damaged = open(&path);
    assert!(damaged
        .verify_blocks(&CancellationToken::new(), |_| {})
        .is_err());
}

fn segment_header(path: &Path) -> Header {
    Header::decode(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn a_segment_of_several_blocks_verifies_block_by_block() {
    let dir = TempDir::new("blocks");
    let mut random = Random(9);
    // 5,000 slots × 256 bytes is 1.28 MB of vectors: two blocks, the second partial.
    let books = random_books(&mut random, 50, 100, 256, 0);
    let refs: Vec<&[f32]> = books
        .iter()
        .flat_map(|b| b.primary.iter().map(|(_, _, v)| v.as_slice()))
        .collect();
    let codec = Codec::calibrate_i8_sym_dim(&refs, 0.999).unwrap();
    let path = dir.join("base.oxv");
    let written = write_segment(&path, spec(PackageKind::Base, 0, 30), codec, &books, &[]);
    assert!(
        written.clipped_components > 0,
        "a 0.999 quantile clips something"
    );

    let segment = open(&path);
    let mut checked = 0u64;
    segment
        .verify_blocks(&CancellationToken::new(), |bytes| checked += bytes)
        .unwrap();
    assert_eq!(checked, 5000 * (4 + 16 + 256));
    // Unmapped before the file is touched: Windows refuses to write a mapped file.
    drop(segment);

    // Damage in the second block of VECTORS is named as that block.
    let header = Header::decode(&std::fs::read(&path).unwrap()).unwrap();
    let vectors = section(&header, SectionKind::Vectors);
    flip(&path, vectors.offset + BLOCK_SIZE as u64 + 17);
    let damaged = open(&path);
    match damaged.verify_blocks(&CancellationToken::new(), |_| {}) {
        Err(VectorStoreError::Corrupted { reason }) => {
            assert!(reason.contains("block 1 of VECTORS"), "{reason}")
        }
        other => panic!("a damaged block must be refused, got {other:?}"),
    }

    // And a scrub can be abandoned between blocks.
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(matches!(
        damaged.verify_blocks(&cancel, |_| {}),
        Err(VectorStoreError::Cancelled)
    ));
}

#[test]
fn every_section_is_aligned_and_the_file_ends_where_the_last_one_does() {
    let dir = TempDir::new("aligned");
    let mut random = Random(10);
    let path = dir.join("delta.oxv");
    write_segment(
        &path,
        spec(PackageKind::Delta, 29, 30),
        Codec::i8_sym_dim(vec![0.5; DIM], 1.0).unwrap(),
        &delta_books(&mut random),
        &[key(9)],
    );
    let bytes = std::fs::read(&path).unwrap();
    let header = Header::decode(&bytes).unwrap();
    assert_eq!(header.sections.len(), 11);
    for entry in &header.sections {
        let align = if entry.kind == SectionKind::Vectors.code() {
            4096
        } else {
            64
        };
        assert_eq!(entry.offset % align, 0, "{entry:?}");
        assert!(entry.is_critical());
    }
    let last = header
        .sections
        .iter()
        .map(DirectoryEntry::end)
        .max()
        .unwrap();
    assert_eq!(last, bytes.len() as u64);
    // Small metadata first, the vectors last.
    assert_eq!(
        header.sections.last().unwrap().kind,
        SectionKind::Vectors.code()
    );

    // A directory entry moved off its alignment is refused.
    let mut moved = header.clone();
    let books = moved
        .sections
        .iter_mut()
        .find(|entry| entry.kind == SectionKind::Books.code())
        .unwrap();
    books.offset += 8;
    rewrite_header(&path, &moved);
    assert!(corrupted(Segment::open(&path)).contains("not on 64"));
}

#[test]
fn a_truncated_segment_is_refused_at_open() {
    let dir = TempDir::new("truncated");
    let mut random = Random(11);
    let path = dir.join("base.oxv");
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 30),
        Codec::i8_sym_dim(vec![0.5; DIM], 1.0).unwrap(),
        &random_books(&mut random, 4, 3, DIM, 0),
        &[],
    );
    let full = std::fs::read(&path).unwrap();
    for keep in [
        0,
        100,
        HEADER_LEN - 1,
        HEADER_LEN,
        full.len() / 2,
        full.len() - 1,
    ] {
        std::fs::write(&path, &full[..keep]).unwrap();
        corrupted(Segment::open(&path));
    }
    // And bytes appended past the last section are not ignored either.
    let mut longer = full.clone();
    longer.extend_from_slice(&[0; 64]);
    std::fs::write(&path, &longer).unwrap();
    assert!(corrupted(Segment::open(&path)).contains("sections end at"));
}

/// One flipped byte in each section: a small section's CRC refuses it at open; a
/// block-summed one opens — reading it is what open avoids — and the block check names it.
#[test]
fn a_flipped_byte_in_any_section_is_caught_by_its_own_checksum() {
    let dir = TempDir::new("flipped");
    let mut random = Random(12);
    let source = dir.join("source.oxv");
    write_segment(
        &source,
        spec(PackageKind::Delta, 29, 30),
        Codec::i8_sym_dim(vec![0.5; DIM], 1.0).unwrap(),
        &delta_books(&mut random),
        &[key(9), key(8)],
    );
    let header = Header::decode(&std::fs::read(&source).unwrap()).unwrap();
    assert!(header.sections.iter().all(|entry| entry.length > 0));

    for entry in &header.sections {
        let name = SectionKind::from_code(entry.kind).unwrap().name();
        let path = dir.join(&format!("{name}.oxv"));
        std::fs::copy(&source, &path).unwrap();
        flip(&path, entry.offset + entry.length / 2);
        if entry.flags & SECTION_BLOCKSUMMED == 0 {
            let reason = corrupted(Segment::open(&path));
            assert!(
                reason.contains(name) || reason.contains("CRC"),
                "{name}: {reason}"
            );
        } else {
            let segment = Segment::open(&path).unwrap();
            match segment.verify_blocks(&CancellationToken::new(), |_| {}) {
                Err(VectorStoreError::Corrupted { reason }) => {
                    assert!(reason.contains(name), "{name}: {reason}")
                }
                other => panic!("{name}: a flipped byte must be found, got {other:?}"),
            }
        }
    }

    // And in the header, where its own CRC refuses it.
    let path = dir.join("header.oxv");
    std::fs::copy(&source, &path).unwrap();
    flip(&path, 150);
    assert!(corrupted(Segment::open(&path)).contains("header CRC"));
}

#[test]
fn an_unknown_ancillary_section_is_skipped_and_an_unknown_critical_one_refused() {
    let dir = TempDir::new("unknown");
    let mut random = Random(13);
    let source = dir.join("source.oxv");
    write_segment(
        &source,
        spec(PackageKind::Base, 0, 30),
        Codec::i8_sym_dim(vec![0.5; DIM], 1.0).unwrap(),
        &random_books(&mut random, 2, 2, DIM, 0),
        &[],
    );

    for (kind, flags, opens) in [
        (0x0999, 0, true),
        (SectionKind::Tier0Sign.code(), 0, true),
        (0x0999, SECTION_CRITICAL, false),
    ] {
        let path = dir.join(&format!("with-{kind:x}-{flags}.oxv"));
        std::fs::copy(&source, &path).unwrap();
        append_section(&path, kind, flags, &[0xAB; 100]);
        let opened = Segment::open(&path);
        if opens {
            let segment = opened.unwrap();
            assert_eq!(segment.slot_count(), 4);
        } else {
            assert!(corrupted(opened).contains("critical"));
        }
    }
}

/// A segment whose every slot is a first window has no SLOT_WINDOWS; the digests pin its
/// bytes, computed by a writer with no window support (a9138e0).
#[test]
fn a_segment_without_windows_is_written_as_it_always_was() {
    let dir = TempDir::new("no_windows_bytes");
    let mut random = Random(7);
    let delta = dir.join("delta.oxv");
    write_segment(
        &delta,
        spec(PackageKind::Delta, 29, 30),
        Codec::i8_sym_dim(vec![0.5; DIM], 1.0).unwrap(),
        &delta_books(&mut random),
        &[key(201), key(200)],
    );
    let base = dir.join("base.oxv");
    let mut books = random_books(&mut random, 3, 5, DIM, 0);
    books[1].windows = vec![0; 5];
    write_segment(
        &base,
        spec(PackageKind::Base, 0, 30),
        Codec::i8_sym_vec(DIM).unwrap(),
        &books,
        &[],
    );
    for (path, expected) in [
        (&delta, PRE_WINDOWS_DELTA_SHA256),
        (&base, PRE_WINDOWS_BASE_SHA256),
    ] {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(hex(&Sha256::digest(&bytes)), expected, "{}", path.display());
        let header = Header::decode(&bytes).unwrap();
        assert!(header
            .sections
            .iter()
            .all(|entry| entry.kind != SectionKind::SlotWindows.code()));
        let segment = open(path);
        assert_eq!(segment.slot_window_bytes(), None);
        assert!((0..segment.slot_count()).all(|slot| segment.slot_window(slot) == 0));
    }
}

const PRE_WINDOWS_DELTA_SHA256: &str =
    "5ec412fa20672ec62cd8d9cdb53dc61d2743c9e4dd9a5844bee06f551a0c584f";
const PRE_WINDOWS_BASE_SHA256: &str =
    "7ff4ea97a6e878603326ceed7cc56a64c9f72558bba521534662484106537901";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SLOT_WINDOWS round-trips, is critical and block-summed, and a flipped byte in it is
/// found by the block checksums; a segment with it keeps the id its keys give it.
#[test]
fn slot_windows_round_trip_and_are_checked_by_block() {
    let dir = TempDir::new("slot_windows");
    let mut random = Random(21);
    let mut books = random_books(&mut random, 3, 4, DIM, 0);
    books[0].windows = vec![0, 2, 0, 5];
    books[2].windows = vec![1, 1, 0, 0];
    let path = dir.join("base.oxv");
    let written = write_segment(
        &path,
        spec(PackageKind::Base, 0, 30),
        Codec::i8_sym_vec(DIM).unwrap(),
        &books,
        &[],
    );
    let segment = open(&path);
    let expected = [0, 2, 0, 5, 0, 0, 0, 0, 1, 1, 0, 0];
    assert_eq!(segment.slot_window_bytes(), Some(&expected[..]));
    for (slot, window) in expected.iter().enumerate() {
        assert_eq!(segment.slot_window(slot as u32), *window);
    }
    segment
        .verify_blocks(&CancellationToken::new(), |_| {})
        .unwrap();

    let without = dir.join("without.oxv");
    for book in &mut books {
        book.windows.clear();
    }
    let plain = write_segment(
        &without,
        spec(PackageKind::Base, 0, 30),
        Codec::i8_sym_vec(DIM).unwrap(),
        &books,
        &[],
    );
    assert_eq!(
        written.segment_id, plain.segment_id,
        "the id names the keys"
    );
    assert!(written.size > plain.size);

    let header = Header::decode(&std::fs::read(&path).unwrap()).unwrap();
    let entry = header
        .sections
        .iter()
        .find(|entry| entry.kind == SectionKind::SlotWindows.code())
        .expect("SLOT_WINDOWS is written");
    assert_eq!(entry.flags, SECTION_CRITICAL | SECTION_BLOCKSUMMED);
    assert_eq!((entry.elem_size, entry.elem_count), (1, 12));
    drop(segment);
    flip(&path, entry.offset + 1);
    match open(&path).verify_blocks(&CancellationToken::new(), |_| {}) {
        Err(VectorStoreError::Corrupted { reason }) => {
            assert!(reason.contains("SLOT_WINDOWS"), "{reason}")
        }
        other => panic!("a flipped window must be found, got {other:?}"),
    }
}

#[test]
fn the_writer_refuses_tables_no_reader_could_use() {
    let dir = TempDir::new("writer_refusals");
    let codec = || Codec::i8_sym_dim(vec![0.5; DIM], 1.0).unwrap();
    let mut builder = SegmentBuilder::new(spec(PackageKind::Base, 0, 30), codec());
    builder.add_book("id:2", &[(key(1), 0)], &[], &[]).unwrap();
    // Out of byte order, a repeated name, a hint that would collide with bit 31.
    assert!(builder.add_book("id:10", &[(key(2), 0)], &[], &[]).is_err());
    assert!(builder.add_book("id:2", &[(key(2), 0)], &[], &[]).is_err());
    assert!(builder
        .add_book("id:3", &[(key(2), 1 << 31)], &[], &[])
        .is_err());
    // A book with nothing in it is simply not stored.
    assert_eq!(builder.add_book("id:4", &[], &[], &[]).unwrap(), 1);
    // An extra past the last slot.
    builder.add_book("id:5", &[], &[(0, 7)], &[]).unwrap();
    assert!(builder.write(&dir.join("a.oxv")).is_err());

    // A base cannot carry tombstones.
    let mut builder = SegmentBuilder::new(spec(PackageKind::Base, 0, 30), codec());
    builder.add_book("id:1", &[(key(1), 0)], &[], &[]).unwrap();
    builder.set_tombstones(vec![key(2)]);
    assert!(builder.write(&dir.join("b.oxv")).is_err());

    // Vectors: of the codec's width, as many as there are slots, no more.
    let mut builder = SegmentBuilder::new(spec(PackageKind::Base, 0, 30), codec());
    builder.add_book("id:1", &[(key(1), 0)], &[], &[]).unwrap();
    let mut sink = builder.write(&dir.join("c.oxv")).unwrap();
    assert!(sink.push(&[0; DIM - 1]).is_err());
    assert!(sink.push_f32(&[0.0; DIM + 1]).is_err());
    sink.push(&[0; DIM]).unwrap();
    assert!(sink.push(&[0; DIM]).is_err());
    sink.finish().unwrap();

    let mut builder = SegmentBuilder::new(spec(PackageKind::Base, 0, 30), codec());
    builder
        .add_book("id:1", &[(key(1), 0), (key(2), 1)], &[], &[])
        .unwrap();
    let sink = builder.write(&dir.join("d.oxv")).unwrap();
    assert!(sink.finish().is_err(), "a slot without its vector");

    // And the file is never overwritten.
    let builder = SegmentBuilder::new(spec(PackageKind::Base, 0, 30), codec());
    assert!(builder.write(&dir.join("c.oxv")).is_err());
}

/// The id `docs/ARTIFACT_CONTRACT.md` §3.6 defines for a compacted segment, from the file's
/// bytes alone: SHA-256 over the domain, the header's CRC-covered bytes with the id zeroed,
/// and every section's SHA-256 in directory order, cut to 16 bytes.
fn compacted_id(path: &Path) -> [u8; 16] {
    let bytes = std::fs::read(path).unwrap();
    let header = Header::decode(&bytes).unwrap();
    let mut head = bytes[..4088].to_vec();
    head[32..48].fill(0);
    let mut hasher = Sha256::new();
    hasher.update(b"oxv-compacted-segment-id\n");
    hasher.update(&head);
    for entry in &header.sections {
        let section = &bytes[entry.offset as usize..(entry.offset + entry.length) as usize];
        hasher.update(Sha256::digest(section));
    }
    hasher.finalize()[..16].try_into().unwrap()
}

/// A compacted segment's id is a digest of everything it holds: the same compaction done
/// twice is one file name, and one that differs anywhere — one hint, one vector, its release
/// tag, its library version, its identity — is another. Over the keys alone, as a release's
/// is, two compactions that re-anchored differently had one name, and the second replaced
/// the first's file under a generation that still named it.
#[test]
fn a_compacted_segments_id_is_a_digest_of_everything_it_holds() {
    let dir = TempDir::new("compacted_id");
    let books = random_books(&mut Random(14), 2, 3, DIM, 0);
    let codec = Codec::i8_sym_dim(vec![0.5; DIM], 1.0).unwrap();
    let write = |name: &str, spec: SegmentSpec, books: &[TestBook]| {
        write_segment(&dir.join(name), spec, codec.clone(), books, &[])
    };
    let compacted = |to| spec(PackageKind::Compacted, 0, to);
    let first = write("first.oxv", compacted(30), &books);
    let again = write("again.oxv", compacted(30), &books);
    assert_eq!(
        (first.segment_id, first.sha256),
        (again.segment_id, again.sha256)
    );

    let mut moved = books.clone();
    moved[0].primary[1].1 += 7;
    let mut nudged = books.clone();
    nudged[1].primary[0].2[0] = -nudged[1].primary[0].2[0];
    let mut tagged = compacted(30);
    tagged.library_release_tag = "v30-20261002000000".to_string();
    let mut other_identity = compacted(30);
    other_identity.identity_digest = [7; 32];
    let others = [
        write("moved.oxv", compacted(30), &moved),
        write("nudged.oxv", compacted(30), &nudged),
        write("tagged.oxv", tagged, &books),
        write("later.oxv", compacted(31), &books),
        write("identity.oxv", other_identity, &books),
    ];
    for other in &others {
        assert_ne!(other.sha256, first.sha256, "{}", other.path.display());
        assert_ne!(
            other.segment_id,
            first.segment_id,
            "{}",
            other.path.display()
        );
    }
    for written in std::iter::once(&first).chain(&others) {
        assert_eq!(
            compacted_id(&written.path),
            written.segment_id,
            "{}",
            written.path.display()
        );
        assert_eq!(open(&written.path).segment_id(), written.segment_id);
    }

    // A release keeps the id releases are published under, over its keys and its place in
    // the chain alone — whatever its hints.
    let release = write("release.oxv", spec(PackageKind::Base, 0, 30), &books);
    let moved_release = write("moved-release.oxv", spec(PackageKind::Base, 0, 30), &moved);
    let keys: Vec<u8> = books
        .iter()
        .flat_map(|book| book.primary.iter().flat_map(|(key, _, _)| key.0))
        .collect();
    let published = segment_id(
        &spec(PackageKind::Base, 0, 30).identity_digest,
        PackageKind::Base,
        0,
        30,
        &Sha256::digest(&keys).into(),
    );
    assert_eq!(release.segment_id, published);
    assert_eq!(moved_release.segment_id, published);
}

#[test]
fn a_segment_id_names_the_content_and_the_place_in_the_chain() {
    let keys = <[u8; 32]>::from(Sha256::digest(b"keys"));
    let id = segment_id(&[1; 32], PackageKind::Delta, 29, 30, &keys);
    assert_eq!(id, segment_id(&[1; 32], PackageKind::Delta, 29, 30, &keys));
    for other in [
        segment_id(&[2; 32], PackageKind::Delta, 29, 30, &keys),
        segment_id(&[1; 32], PackageKind::Compacted, 29, 30, &keys),
        segment_id(&[1; 32], PackageKind::Delta, 28, 30, &keys),
        segment_id(&[1; 32], PackageKind::Delta, 29, 31, &keys),
        segment_id(&[1; 32], PackageKind::Delta, 29, 30, &[0; 32]),
    ] {
        assert_ne!(other, id);
    }

    // Two builds of the same segment are one file name.
    let dir = TempDir::new("deterministic");
    let books = random_books(&mut Random(14), 2, 3, DIM, 0);
    let codec = Codec::i8_sym_dim(vec![0.5; DIM], 1.0).unwrap();
    let first = write_segment(
        &dir.join("1.oxv"),
        spec(PackageKind::Base, 0, 30),
        codec.clone(),
        &books,
        &[],
    );
    let second = write_segment(
        &dir.join("2.oxv"),
        spec(PackageKind::Base, 0, 30),
        codec,
        &books,
        &[],
    );
    assert_eq!(first.segment_id, second.segment_id);
    assert_eq!(first.sha256, second.sha256);
}

fn section(header: &Header, kind: SectionKind) -> DirectoryEntry {
    *header
        .sections
        .iter()
        .find(|entry| entry.kind == kind.code())
        .unwrap()
}

fn flip(path: &Path, at: u64) {
    let mut bytes = std::fs::read(path).unwrap();
    bytes[at as usize] ^= 0x01;
    std::fs::write(path, bytes).unwrap();
}

fn rewrite_header(path: &Path, header: &Header) {
    let mut bytes = std::fs::read(path).unwrap();
    bytes[..HEADER_LEN].copy_from_slice(&header.encode());
    std::fs::write(path, bytes).unwrap();
}

/// Append a section the writer never writes, as a newer writer might.
fn append_section(path: &Path, kind: u16, flags: u16, content: &[u8]) {
    let mut bytes = std::fs::read(path).unwrap();
    let mut header = Header::decode(&bytes).unwrap();
    let offset = bytes.len().div_ceil(64) * 64;
    bytes.resize(offset, 0);
    bytes.extend_from_slice(content);
    header.sections.push(DirectoryEntry {
        kind,
        flags,
        elem_size: 1,
        offset: offset as u64,
        length: content.len() as u64,
        elem_count: content.len() as u64,
        crc32: crc32fast::hash(content),
    });
    bytes[..HEADER_LEN].copy_from_slice(&header.encode());
    std::fs::write(path, bytes).unwrap();
}

/// Format 3 holds the records format 2 holds, every key cut to its first eight bytes: read
/// back as [`ChunkKey::narrowed`], in SLOT_KEYS, FOREIGN, TOMBSTONES and OCCURRENCES alike.
#[test]
fn format_3_stores_eight_bytes_of_every_key() {
    use super::format::SEGMENT_FORMAT_V3;
    use super::occurrence::Occurrence;
    use super::testing::write_segment_in;
    let dir = TempDir::new("format3");
    let mut random = Random(8);
    let books = delta_books(&mut random);
    let codec = Codec::i8_sym_vec(DIM).unwrap();
    let tombstones = [key(201), key(200)];
    let (v2, v3) = (dir.join("v2.oxv"), dir.join("v3.oxv"));
    let delta = spec(PackageKind::Delta, 29, 30);
    write_segment_in(&v2, delta.clone(), codec.clone(), &books, &tombstones, None);
    let written = write_segment_in(
        &v3,
        delta,
        codec,
        &books,
        &tombstones,
        Some(SEGMENT_FORMAT_V3),
    );
    let (wide, narrow) = (open(&v2), open(&v3));
    assert_eq!((wide.format_version(), wide.key_len()), (2, 16));
    assert_eq!((narrow.format_version(), narrow.key_len()), (3, 8));
    assert_eq!(narrow.counts(), written.counts);
    narrow
        .verify_blocks(&CancellationToken::new(), |_| {})
        .unwrap();
    for slot in 0..wide.slot_count() {
        assert_eq!(narrow.key(slot), wide.key(slot).narrowed());
        assert!(narrow.key(slot).same_text(wide.key(slot)));
        assert_eq!(narrow.hint(slot), wide.hint(slot));
        assert_eq!(narrow.vector(slot), wide.vector(slot));
        assert_eq!(narrow.vector_scale(slot), wide.vector_scale(slot));
    }
    assert_eq!(
        narrow.keys().collect::<Vec<_>>(),
        wide.keys().map(ChunkKey::narrowed).collect::<Vec<_>>()
    );
    for index in 0..wide.foreign_count() {
        let (key, book, hint) = wide.foreign_record(index);
        assert_eq!(narrow.foreign_record(index), (key.narrowed(), book, hint));
    }
    for index in 0..wide.tombstone_count() {
        assert_eq!(narrow.tombstone(index), wide.tombstone(index).narrowed());
    }
    let header = segment_header(&v3);
    for (kind, size) in [
        (SectionKind::SlotKeys, 8),
        (SectionKind::Foreign, 16),
        (SectionKind::Tombstones, 8),
    ] {
        assert_eq!(section(&header, kind).elem_size, size, "{}", kind.name());
    }
    let keys = |path: &Path| section(&segment_header(path), SectionKind::SlotKeys).length;
    assert_eq!(keys(&v3) * 2, keys(&v2));

    // Occurrences: 28-byte rows, found by a narrow key and by no full one.
    let mut builder = SegmentBuilder::new(
        spec(PackageKind::Base, 0, 30),
        Codec::i8_sym_vec(DIM).unwrap(),
    );
    builder.set_format_version(SEGMENT_FORMAT_V3).unwrap();
    builder
        .add_book("id:1", &[(key(1), 0), (key(2), 1)], &[], &[])
        .unwrap();
    let rows = [
        Occurrence {
            key: key(1),
            book: 0,
            hint: 0,
            anchor: key(1),
            window: 0,
        },
        Occurrence {
            key: key(2),
            book: 0,
            hint: 0,
            anchor: key(1),
            window: 1,
        },
    ];
    builder.add_occurrences("id:1", &rows).unwrap();
    let path = dir.join("occurrences.oxv");
    let mut sink = builder.write(&path).unwrap();
    for _ in 0..2 {
        sink.push_f32(&random.unit(DIM)).unwrap();
    }
    sink.finish().unwrap();
    let segment = open(&path);
    assert_eq!(
        section(&segment_header(&path), SectionKind::Occurrences).elem_size,
        28
    );
    let mut expected: Vec<Occurrence> = rows
        .iter()
        .map(|row| Occurrence {
            key: row.key.narrowed(),
            anchor: row.anchor.narrowed(),
            ..*row
        })
        .collect();
    expected.sort();
    assert_eq!(segment.occurrences().collect::<Vec<_>>(), expected);
    let found: Vec<Occurrence> = segment
        .key_occurrences(key(2).narrowed())
        .unwrap()
        .collect();
    assert_eq!(
        found,
        [expected
            .iter()
            .find(|row| row.window == 1)
            .copied()
            .unwrap()]
    );
    assert!(segment.key_occurrences(key(2)).is_none());
    assert!(segment.key_occurrences(key(3).narrowed()).is_none());
}

/// A `rot192-i8i4` segment is format 3 unless told otherwise, and reads back its codec,
/// its scales and its 4-bit codes.
#[test]
fn a_rotated_segment_is_format_3_and_reads_back() {
    let dir = TempDir::new("rotated");
    let mut random = Random(9);
    let books = random_books(&mut random, 3, 40, DIM, 0);
    let vectors: Vec<&[f32]> = books
        .iter()
        .flat_map(|book| book.primary.iter().map(|(_, _, v)| v.as_slice()))
        .collect();
    let codec = Codec::fit_rot_i8i4(&vectors, 8, 6).unwrap();
    let path = dir.join("rotated.oxv");
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 30),
        codec.clone(),
        &books,
        &[],
    );
    let segment = open(&path);
    assert_eq!(segment.format_version(), 3);
    assert_eq!(segment.codec(), &codec);
    assert_eq!(codec.bytes_per_vector(), 8 + 3);
    segment
        .verify_blocks(&CancellationToken::new(), |_| {})
        .unwrap();
    let mut codes = vec![0u8; codec.bytes_per_vector()];
    for (slot, vector) in vectors.iter().enumerate() {
        let encoded = codec.encode(vector, &mut codes);
        assert_eq!(segment.vector(slot as u32), codes.as_slice());
        assert_eq!(segment.vector_scale(slot as u32), encoded.scale);
    }
}

/// A sound segment of a newer format or codec is unsupported — `OpenFailed`, which nothing
/// condemns — while the same bytes damaged are corrupt.
#[test]
fn a_newer_format_or_codec_is_unsupported_not_corrupt() {
    use super::format::HEADER_CRC_OFFSET;
    let dir = TempDir::new("unsupported");
    let mut random = Random(10);
    let path = dir.join("segment.oxv");
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 30),
        Codec::i8_sym_vec(DIM).unwrap(),
        &random_books(&mut random, 1, 3, DIM, 0),
        &[],
    );
    let original = std::fs::read(&path).unwrap();
    let with = |at: usize, value: &[u8], fix_crc: bool| {
        let mut bytes = original.clone();
        bytes[at..at + value.len()].copy_from_slice(value);
        if fix_crc {
            let crc = crc32fast::hash(&bytes[..HEADER_CRC_OFFSET]);
            bytes[HEADER_CRC_OFFSET..HEADER_CRC_OFFSET + 4].copy_from_slice(&crc.to_le_bytes());
        }
        std::fs::write(&path, bytes).unwrap();
        Segment::open(&path)
    };
    for (at, value, says) in [
        (8, &4u32.to_le_bytes()[..], "segment format 4"),
        (22, &0x0201u16.to_le_bytes()[..], "codec 0x0201"),
    ] {
        match with(at, value, true) {
            Err(VectorStoreError::OpenFailed { reason }) => {
                assert!(reason.contains(says), "{reason}")
            }
            Err(other) => panic!("expected an unsupported segment, got {other}"),
            Ok(_) => panic!("a segment this build cannot read opened"),
        }
        corrupted(with(at, value, false));
    }
}

/// An alias row: in format 3 it is window 0 with the alias role in the first reserved byte,
/// and reads back as `ALIAS_WINDOW`; format 2 cannot write one, and refuses to read one.
#[test]
fn an_alias_row_exists_in_format_3_only() {
    use super::format::{SEGMENT_FORMAT_V3, SEGMENT_FORMAT_VERSION};
    use super::occurrence::{Occurrence, ALIAS_WINDOW, ROLE_ALIAS};
    let dir = TempDir::new("alias_rows");
    let mut random = Random(11);
    let rows = [
        Occurrence {
            key: key(1),
            book: 0,
            hint: 0,
            anchor: key(1),
            window: 0,
        },
        Occurrence {
            key: key(1),
            book: 0,
            hint: 1,
            anchor: key(7),
            window: ALIAS_WINDOW,
        },
    ];
    let write = |format: u32, name: &str, random: &mut Random| {
        let mut builder = SegmentBuilder::new(
            spec(PackageKind::Base, 0, 30),
            Codec::i8_sym_vec(DIM).unwrap(),
        );
        builder.set_format_version(format).unwrap();
        builder.add_book("id:1", &[(key(1), 0)], &[], &[]).unwrap();
        builder.add_occurrences("id:1", &rows).unwrap();
        let path = dir.join(name);
        builder.write(&path).map(|mut sink| {
            sink.push_f32(&random.unit(DIM)).unwrap();
            sink.finish().unwrap();
            path
        })
    };
    let path = write(SEGMENT_FORMAT_V3, "v3.oxv", &mut random).unwrap();
    let segment = open(&path);
    let read: Vec<Occurrence> = segment.occurrences().collect();
    assert_eq!(read[1].window, ALIAS_WINDOW);
    assert!(read[1].is_alias() && !read[0].is_alias());
    assert_eq!(read[1].anchor, key(7).narrowed());
    assert_eq!(
        segment.slot_window(0),
        0,
        "an alias gives its vector no window"
    );
    let mut bytes = Vec::new();
    read[1].encode_with(8, &mut bytes);
    assert_eq!(bytes[24..], [0, ROLE_ALIAS, 0, 0]);
    assert_eq!(Occurrence::decode_with(&bytes, 8), read[1]);

    let refused = write(SEGMENT_FORMAT_VERSION, "v2.oxv", &mut random)
        .err()
        .unwrap();
    assert!(refused.to_string().contains("format 3"), "{refused}");

    // A format-2 row that claims the role, under block CRCs that match it: open reads no
    // occurrence, and verification refuses it.
    let refusal = |path: &Path, bytes: &mut Vec<u8>| {
        super::testing::reseal(bytes);
        std::fs::write(path, &bytes).unwrap();
        let segment = open(path);
        assert!(segment.occurrences().count() <= 2);
        match segment.verify_blocks(&CancellationToken::new(), |_| {}) {
            Err(VectorStoreError::Corrupted { reason }) => reason,
            other => panic!("expected a corrupted occurrence, got {other:?}"),
        }
    };
    let mut builder = SegmentBuilder::new(
        spec(PackageKind::Base, 0, 30),
        Codec::i8_sym_vec(DIM).unwrap(),
    );
    builder.add_book("id:1", &[(key(1), 0)], &[], &[]).unwrap();
    builder.add_occurrences("id:1", &rows[..1]).unwrap();
    let plain = dir.join("plain.oxv");
    let mut sink = builder.write(&plain).unwrap();
    sink.push_f32(&random.unit(DIM)).unwrap();
    sink.finish().unwrap();
    let entry = section(&segment_header(&plain), SectionKind::Occurrences);
    let mut bytes = std::fs::read(&plain).unwrap();
    let row = entry.offset as usize;
    bytes[row + 41] = ROLE_ALIAS;
    assert!(refusal(&plain, &mut bytes).contains("unknown role"));
    // Nor is a window byte of 255 an alias, in either format: it is refused.
    bytes[row + 41] = 0;
    bytes[row + 40] = ALIAS_WINDOW;
    assert!(refusal(&plain, &mut bytes).contains("unknown role"));
    drop(segment);
    let mut bytes = std::fs::read(&path).unwrap();
    let entry = section(&segment_header(&path), SectionKind::Occurrences);
    bytes[entry.offset as usize + 24] = ALIAS_WINDOW;
    assert!(refusal(&path, &mut bytes).contains("unknown role"));
}

fn binding() -> super::format::IvfBinding {
    super::format::IvfBinding {
        source_segment_id: [0; 16],
        index_len: 123_456,
        index_sha256: [7; 32],
        index_fingerprint: 0xC0FF_EE00,
        nlist: 4,
        rotation_crc32: 0,
        flags: 0,
    }
}

/// A delta of every kind of record in `f32`, and a rotated base with scales and windows.
fn strippable(dir: &TempDir) -> Vec<std::path::PathBuf> {
    let mut random = Random(21);
    let delta = dir.join("delta.oxv");
    write_segment(
        &delta,
        spec(PackageKind::Delta, 29, 30),
        Codec::f32(DIM).unwrap(),
        &delta_books(&mut random),
        &[key(200), key(201)],
    );
    let mut books = random_books(&mut random, 3, 40, DIM, 0);
    books[1].windows = (0..40).map(|i| (i % 3) as u8).collect();
    books[2].extras = vec![(90, 3), (91, 45)];
    let vectors: Vec<&[f32]> = books
        .iter()
        .flat_map(|book| book.primary.iter().map(|(_, _, v)| v.as_slice()))
        .collect();
    let base = dir.join("base.oxv");
    write_segment(
        &base,
        spec(PackageKind::Base, 0, 30),
        Codec::fit_rot_i8i4(&vectors, 8, 6).unwrap(),
        &books,
        &[],
    );
    vec![delta, base]
}

/// Stripped, a segment keeps every section but VECTORS and VECTOR_SCALES byte for byte,
/// names its index, verifies, and is installed under an id of its own, the same each time.
#[test]
fn a_stripped_segment_holds_every_record_but_the_vectors() {
    use super::format::FLAG_VECTORLESS;
    use super::writer::{strip_vectors, vectorless_segment_id};
    let dir = TempDir::new("stripped");
    for path in strippable(&dir) {
        let full = open(&path);
        let out = path.with_extension("vectorless.oxv");
        let written = strip_vectors(&full, binding(), &out).unwrap();
        let stripped = open(&out);

        assert!(full.has_vectors() && !stripped.has_vectors());
        assert!(stripped.vector_bytes().is_empty() && stripped.vector_scale_bytes().is_none());
        let expected = super::format::IvfBinding {
            source_segment_id: full.segment_id(),
            ..binding()
        };
        assert_eq!(stripped.ivf_binding(), Some(&expected));
        assert_eq!(
            stripped.segment_id(),
            vectorless_segment_id(&full.segment_id(), &binding().index_sha256)
        );
        assert_ne!(stripped.segment_id(), full.segment_id());
        assert_eq!(written.segment_id, stripped.segment_id());
        let bytes = std::fs::read(&out).unwrap();
        assert_eq!(written.size, bytes.len() as u64);
        assert_eq!(written.sha256, <[u8; 32]>::from(Sha256::digest(&bytes)));
        assert_eq!(written.counts, full.counts());
        stripped
            .verify_blocks(&CancellationToken::new(), |_| {})
            .unwrap();

        let header = segment_header(&out);
        assert_ne!(header.flags & FLAG_VECTORLESS, 0);
        assert!(header.sections.iter().all(|entry| {
            entry.kind != SectionKind::Vectors.code()
                && entry.kind != SectionKind::VectorScales.code()
        }));
        let source = segment_header(&path);
        for entry in &source.sections {
            let kept = header.sections.iter().find(|kept| kept.kind == entry.kind);
            match SectionKind::from_code(entry.kind).unwrap() {
                SectionKind::Vectors | SectionKind::VectorScales => assert!(kept.is_none()),
                SectionKind::BlockCrcs => {}
                _ => {
                    let kept = kept.unwrap();
                    let original = std::fs::read(&path).unwrap();
                    let range = |e: &DirectoryEntry, b: &[u8]| {
                        b[e.offset as usize..(e.offset + e.length) as usize].to_vec()
                    };
                    assert_eq!(range(kept, &bytes), range(entry, &original));
                    assert_eq!(
                        (kept.flags, kept.elem_count),
                        (entry.flags, entry.elem_count)
                    );
                }
            }
        }
        assert_eq!(
            (stripped.kind(), stripped.codec(), stripped.format_version()),
            (full.kind(), full.codec(), full.format_version())
        );
        assert_eq!(
            (stripped.identity_digest(), stripped.library_release_tag()),
            (full.identity_digest(), full.library_release_tag())
        );
        for slot in 0..full.slot_count() {
            assert_eq!(stripped.key(slot), full.key(slot));
            assert_eq!(stripped.hint(slot), full.hint(slot));
            assert_eq!(stripped.slot_window(slot), full.slot_window(slot));
        }
        assert_eq!(
            stripped.occurrences().collect::<Vec<_>>(),
            full.occurrences().collect::<Vec<_>>()
        );

        let again = path.with_extension("again.oxv");
        strip_vectors(&full, binding(), &again).unwrap();
        assert_eq!(
            std::fs::read(&again).unwrap(),
            bytes,
            "stripping is deterministic"
        );
    }
}

/// Only a segment that holds its vectors, in a codec whose ranks are cosines, is stripped.
#[test]
fn only_a_full_segment_of_a_cosine_codec_is_stripped() {
    use super::writer::strip_vectors;
    let dir = TempDir::new("strip_refused");
    let int8 = dir.join("int8.oxv");
    write_segment(
        &int8,
        spec(PackageKind::Base, 0, 30),
        Codec::i8_sym_vec(DIM).unwrap(),
        &random_books(&mut Random(3), 2, 5, DIM, 0),
        &[],
    );
    let error = strip_vectors(&open(&int8), binding(), &dir.join("x.oxv")).unwrap_err();
    assert!(error.to_string().contains("i8-sym-vec"), "{error}");
    assert!(!dir.join("x.oxv").exists());

    let full = strippable(&dir).remove(0);
    let stripped = dir.join("stripped.oxv");
    strip_vectors(&open(&full), binding(), &stripped).unwrap();
    let error = strip_vectors(&open(&stripped), binding(), &dir.join("y.oxv")).unwrap_err();
    assert!(error.to_string().contains("vectorless already"), "{error}");
    let error = strip_vectors(&open(&full), binding(), &stripped).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
}

/// A vectorless segment is refused by a build that predates it, and by this one wherever
/// it contradicts itself: without its flag it is a segment with no VECTORS, and a binding
/// is the vectorless segment's alone.
#[test]
fn a_vectorless_segment_is_refused_where_it_contradicts_itself() {
    use super::format::{FLAG_VECTORLESS, IVF_BINDING_LEN};
    use super::writer::strip_vectors;
    let dir = TempDir::new("vectorless_refused");
    let full = strippable(&dir).remove(0);
    let path = dir.join("stripped.oxv");
    strip_vectors(&open(&full), binding(), &path).unwrap();
    let pristine = std::fs::read(&path).unwrap();
    let header = segment_header(&path);

    // What the build before it knew: flags 0..=4 and no section 0x0015. It reads the flags
    // first, and refuses the file there.
    const KNOWN_BEFORE: u32 = 0x1F;
    assert_ne!(header.flags & !KNOWN_BEFORE, 0);
    let binding_entry = section(&header, SectionKind::IvfBinding);
    assert!(binding_entry.flags & SECTION_CRITICAL != 0);

    let mut unflagged = header.clone();
    unflagged.flags &= !FLAG_VECTORLESS;
    rewrite_header(&path, &unflagged);
    let reason = corrupted(Segment::open(&path));
    assert!(reason.contains("no VECTORS"), "{reason}");

    std::fs::write(&path, &pristine).unwrap();
    let mut ancillary = header.clone();
    ancillary
        .sections
        .iter_mut()
        .find(|entry| entry.kind == SectionKind::IvfBinding.code())
        .unwrap()
        .flags = 0;
    rewrite_header(&path, &ancillary);
    let reason = corrupted(Segment::open(&path));
    assert!(reason.contains("IVF_BINDING must be critical"), "{reason}");

    std::fs::write(&path, &pristine).unwrap();
    flip(&path, binding_entry.offset + 3);
    let reason = corrupted(Segment::open(&path));
    assert!(reason.contains("IVF_BINDING hashes"), "{reason}");

    // A segment with its vectors and a binding besides.
    let mut with_binding = open(&full).header().clone();
    let mut bytes = std::fs::read(&full).unwrap();
    let offset = bytes.len().div_ceil(64) * 64;
    bytes.resize(offset, 0);
    let content = binding().encode();
    bytes.extend_from_slice(&content);
    with_binding.sections.push(DirectoryEntry {
        kind: SectionKind::IvfBinding.code(),
        flags: SECTION_CRITICAL,
        elem_size: IVF_BINDING_LEN as u32,
        offset: offset as u64,
        length: IVF_BINDING_LEN as u64,
        elem_count: 1,
        crc32: crc32fast::hash(&content),
    });
    bytes[..HEADER_LEN].copy_from_slice(&with_binding.encode());
    std::fs::write(&path, bytes).unwrap();
    let reason = corrupted(Segment::open(&path));
    assert!(reason.contains("IVF_BINDING besides"), "{reason}");
}

/// The exact scan has nothing to score a vectorless segment with, and says so.
#[test]
fn the_exact_scan_refuses_a_vectorless_segment() {
    use super::scan::{scan_segments, ScanRequest};
    use super::writer::strip_vectors;
    let dir = TempDir::new("vectorless_scan");
    let full = strippable(&dir).remove(0);
    let path = dir.join("stripped.oxv");
    strip_vectors(&open(&full), binding(), &path).unwrap();
    let stripped = open(&path);
    let request = ScanRequest {
        top_k: 5,
        books: None,
        threads: 1,
        window_penalty: 0.0,
    };
    let error = scan_segments(
        &[&stripped],
        &Random(1).unit(DIM),
        &request,
        &CancellationToken::new(),
    )
    .unwrap_err();
    assert!(
        matches!(&error, VectorStoreError::SearchFailed { reason } if reason.contains("IVF index")),
        "{error}"
    );
}
