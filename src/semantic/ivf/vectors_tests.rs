use super::*;
use crate::distribution::package::PackageKind;
use crate::semantic::ivf::layout::tests::Spec;
use crate::semantic::ivf::runs::build_runs;
use crate::semantic::ivf::strip::strip_beside;
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::kernel::dot_f32;
use crate::semantic::oxv::testing::{random_books, spec, write_segment, Random, TempDir};

const DIM: usize = 8;
const NLIST: usize = 6;

/// A segment of five books, some with extras, its slots dealt across an index's lists in
/// ascending order, and the runs table beside them.
fn fixture(dir: &TempDir, name: &str, seed: u64) -> Segment {
    let mut random = Random(seed);
    let mut books = random_books(&mut random, 5, 12, DIM, 0);
    books[1].extras = vec![(100, 3), (101, 50)];
    books[3].extras = vec![(102, 7)];
    let path = dir.join(&format!("{name}.oxv"));
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 1),
        Codec::f32(DIM).unwrap(),
        &books,
        &[],
    );
    let segment = Segment::open(&path).unwrap();
    let mut index = Spec::random(&mut random, DIM, &[0; NLIST]);
    for slot in 0..segment.slot_count() {
        let list = (random.next() % NLIST as u64) as usize;
        let code = (0..DIM).map(|_| (random.next() >> 56) as u8).collect();
        index.lists[list].push((code, i64::from(slot)));
    }
    index.sparse = false;
    let (index_path, runs_path) = sidecar_paths(&path);
    let written = index.write(dir, index_path.file_name().unwrap().to_str().unwrap());
    assert_eq!(written, index_path);
    let layout = IvfLayout::open(&index_path).unwrap();
    build_runs(&layout, &segment)
        .unwrap()
        .write(&runs_path)
        .unwrap();
    segment
}

#[test]
fn every_slot_is_found_scored_and_decoded_from_its_code() {
    let dir = TempDir::new("ivf_vectors");
    let segment = fixture(&dir, "seg", 1);
    let vectors = IvfVectors::open_beside(&segment).unwrap().unwrap();
    let query = Random(2).unit(DIM);
    let scorer = vectors.scorer(&query).unwrap();
    let mut decoded = vec![0f32; DIM];
    for slot in 0..segment.slot_count() {
        let (list, offset) = vectors.locate(slot).unwrap();
        assert_eq!(vectors.layout().ids(list).get(offset), i64::from(slot));
        let score = scorer.score(slot).unwrap();
        let mut run = Vec::new();
        vectors
            .layout()
            .score_run(&query, list, offset, 1, &mut run)
            .unwrap();
        assert_eq!(score.to_bits(), run[0].to_bits());
        vectors.decode(slot, &mut decoded).unwrap();
        let bytes: Vec<u8> = decoded.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert!(
            (dot_f32(&query, &bytes) - score).abs() < 1e-4,
            "slot {slot}"
        );
    }
    assert!(vectors.scorer(&[0.0; 3]).is_err());
}

#[test]
fn a_slot_its_list_does_not_hold_is_corruption() {
    let dir = TempDir::new("ivf_vectors_missing");
    let segment = fixture(&dir, "seg", 3);
    let (index_path, _) = sidecar_paths(segment.path());
    let vectors = IvfVectors::open_beside(&segment).unwrap().unwrap();
    // The last id of the slot's list renumbered to a slot past the segment's: the list
    // still ascends and no longer holds the slot.
    let list = vectors.runs().slot_list(0);
    let ids = vectors.layout().ids_range(list);
    let mut bytes = std::fs::read(&index_path).unwrap();
    let first = vectors.layout().ids(list).get(0);
    assert_eq!(first, 0, "slot 0 heads its list");
    bytes[ids.start..ids.start + 8].copy_from_slice(&(-1i64).to_le_bytes());
    drop(vectors);
    std::fs::write(&index_path, &bytes).unwrap();
    let vectors = IvfVectors::open_beside(&segment).unwrap().unwrap();
    match vectors.locate(0) {
        Err(VectorStoreError::Corrupted { reason }) => {
            assert!(reason.contains("does not hold slot 0"), "{reason}")
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_damaged_runs_table_opens_finds_no_slot_it_misplaces_and_fails_verification() {
    let dir = TempDir::new("ivf_vectors_scrambled");
    let segment = fixture(&dir, "seg", 4);
    let (_, runs_path) = sidecar_paths(segment.path());
    crate::semantic::ivf::runs::tests::scramble(&runs_path, 9);
    let vectors = IvfVectors::open_beside(&segment).unwrap().unwrap();
    let query = Random(5).unit(DIM);
    let scorer = vectors.scorer(&query).unwrap();
    let mut decoded = vec![0f32; DIM];
    let mut nowhere = 0;
    for slot in 0..segment.slot_count() {
        let located = vectors.locate(slot);
        assert_eq!(located.is_ok(), scorer.score(slot).is_ok());
        assert_eq!(located.is_ok(), vectors.decode(slot, &mut decoded).is_ok());
        match located {
            Ok((list, offset)) => {
                assert_eq!(vectors.layout().ids(list).get(offset), i64::from(slot))
            }
            Err(VectorStoreError::Corrupted { reason }) => {
                nowhere += usize::from(reason.contains("past its"));
            }
            Err(other) => panic!("{other}"),
        }
    }
    assert!(nowhere > 0);
    match vectors.verify(&segment) {
        Err(VectorStoreError::Corrupted { reason }) => assert!(reason.contains("runs table")),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_stripped_segment_opens_against_its_own_index_alone() {
    let dir = TempDir::new("ivf_strip");
    let segment = fixture(&dir, "seg", 5);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let stripped = strip_beside(&segment, &out).unwrap();
    // Android's SELinux policy refuses hard links, so there the index is copied.
    assert_eq!(stripped.linked, !cfg!(target_os = "android"));
    let vectorless = Segment::open(&stripped.segment.path).unwrap();
    assert!(!vectorless.has_vectors());
    assert_eq!(
        sidecar_paths(&stripped.segment.path),
        (stripped.index.clone(), stripped.runs.clone())
    );
    let full = IvfVectors::open_beside(&segment).unwrap().unwrap();
    let opened = IvfVectors::open_beside(&vectorless).unwrap().unwrap();
    for slot in 0..segment.slot_count() {
        assert_eq!(opened.locate(slot).unwrap(), full.locate(slot).unwrap());
    }
    // The runs tables differ in the segment id and header CRC they name, and so in their
    // CRC, alone.
    let (_, runs) = sidecar_paths(segment.path());
    let (a, b) = (
        std::fs::read(&runs).unwrap(),
        std::fs::read(&stripped.runs).unwrap(),
    );
    assert_eq!(a.len(), b.len());
    let differing: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
    assert!(differing
        .iter()
        .all(|&i| (24..40).contains(&i) || (44..48).contains(&i) || i >= a.len() - 4));

    // Stripping again writes nothing over what is there.
    assert!(strip_beside(&segment, &out).is_err());

    // Another index of the same slots — another training — is not the one it names.
    let other = fixture(&dir, "other", 6);
    let (other_index, _) = sidecar_paths(other.path());
    drop(opened);
    std::fs::remove_file(&stripped.index).unwrap();
    std::fs::copy(&other_index, &stripped.index).unwrap();
    match IvfVectors::open_beside(&vectorless) {
        Err(VectorStoreError::OpenFailed { reason }) => {
            assert!(reason.contains("is not the index"), "{reason}")
        }
        other => panic!("{other:?}"),
    }
    std::fs::remove_file(&stripped.index).unwrap();
    assert!(IvfVectors::open_beside(&vectorless).unwrap().is_none());
}

#[test]
fn only_a_segment_with_its_index_beside_it_is_stripped() {
    let dir = TempDir::new("ivf_strip_alone");
    let segment = fixture(&dir, "seg", 7);
    std::fs::remove_file(sidecar_paths(segment.path()).0).unwrap();
    match strip_beside(&segment, dir.path()) {
        Err(VectorStoreError::OpenFailed { reason }) => {
            assert!(reason.contains("no IVF index"), "{reason}")
        }
        other => panic!("{other:?}"),
    }
}
