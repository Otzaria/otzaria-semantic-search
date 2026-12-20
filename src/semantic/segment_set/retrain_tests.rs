//! A retrain release installed into the base and delta of `ivf_tests`, indexed
//! non-residually on one quantizer: each segment is kept, its codes in the lists a FAISS
//! build of it on the new centroids makes, byte for byte, whatever the memory budget; a
//! compacted segment finds its lists through its origin; a release that does not apply
//! changes nothing; and a crash at any step leaves a set that opens, searches through its
//! indexes, all on the old centroids or all on the new, and answers as before.

use super::*;
use crate::errors::{ArtifactError, SemanticSearchError};
use crate::semantic::segment_set::install::{Step, CRASH_AT};
use crate::semantic::segment_set::retrain::testing::{release, server_build, TestRelease};
use crate::semantic::segment_set::{
    install_ivf_retrain, install_ivf_retrain_within, RetrainFiles, RetrainReport, RetrainSegment,
};

/// Centroids of another training: `NLIST` lists over vectors the set does not hold.
fn new_centroids(work: &TempDir) -> Vec<u8> {
    let mut random = Random(4242);
    let train: Vec<f32> = (0..3000).flat_map(|_| random.unit(DIM)).collect();
    let path = work.join("other.ivf.faiss");
    write_test_index_non_residual(&path, DIM, NLIST, &train, &train[..DIM * NLIST]);
    IvfLayout::open(&path)
        .unwrap()
        .all_centroid_bytes()
        .to_vec()
}

/// The set of `installed`, indexed non-residually: the base trained, the delta on its quantizer.
fn indexed(work: &TempDir) -> PathBuf {
    let (dir, base, _) = installed(work);
    let set = SegmentSet::open(&dir).unwrap();
    index_beside(&set.segments()[0], Index::NonResidual(NLIST));
    index_beside(&set.segments()[1], Index::On(&sidecar_paths(&base).0));
    dir
}

/// Each segment of the set as its generation names it, and its vectors.
fn published(dir: &Path) -> Vec<(RetrainSegment, Vec<f32>)> {
    let set = SegmentSet::open(dir).unwrap();
    set.segments()
        .iter()
        .zip(&set.document().segments)
        .map(|(segment, entry)| {
            (
                RetrainSegment {
                    id: entry.id.clone(),
                    sha256: entry.sha256.clone(),
                    size: entry.size,
                    slots: segment.slot_count(),
                },
                vectors(segment),
            )
        })
        .collect()
}

fn release_for(work: &TempDir, dir: &Path, segments: &[(RetrainSegment, Vec<f32>)]) -> TestRelease {
    let set = SegmentSet::open(dir).unwrap();
    let like = sidecar_paths(set.segments()[0].path()).0;
    let digest = hex(&set.segments()[0].identity_digest());
    release(
        &work.join("release"),
        &like,
        &new_centroids(work),
        segments,
        &digest,
    )
}

fn apply(dir: &Path, files: &RetrainFiles<'_>) -> Result<RetrainReport, SemanticSearchError> {
    install_ivf_retrain(dir, files, None, &CancellationToken::new())
}

/// Every hit, key and exact score, of a few queries, unfiltered and filtered.
fn searches(dir: &Path) -> Vec<Vec<(ChunkKey, u32)>> {
    let set = SegmentSet::open(dir).unwrap();
    let cancel = CancellationToken::new();
    let filter = books([0, 6, 8]);
    (0..3)
        .flat_map(|seed| {
            let query = Random(70 + seed).unit(DIM);
            [None, Some(&filter)]
                .map(|books| scored(&set.scan(&query, &request(books, 300), &cancel).unwrap()))
        })
        .collect()
}

/// Every segment's index is the server's build of its vectors on `quantizer`.
fn assert_server_built(dir: &Path, release: &TestRelease, work: &TempDir) {
    let set = SegmentSet::open(dir).unwrap();
    assert_eq!(
        set.ivf_segments(),
        set.segments().len(),
        "the relisted indexes are used"
    );
    for (at, segment) in set.segments().iter().enumerate() {
        let index = sidecar_paths(segment.path()).0;
        let server = work.join(&format!("server-{at}.ivf.faiss"));
        server_build(&release.quantizer, &vectors(segment), &server);
        assert_eq!(
            std::fs::read(&index).unwrap(),
            std::fs::read(&server).unwrap()
        );
    }
}

/// Each segment's index centroids: one set, old or new, never a mix.
fn centroids_of(dir: &Path) -> Vec<Vec<u8>> {
    let set = SegmentSet::open(dir).unwrap();
    set.segments()
        .iter()
        .map(|segment| {
            IvfLayout::open(&sidecar_paths(segment.path()).0)
                .unwrap()
                .all_centroid_bytes()
                .to_vec()
        })
        .collect()
}

#[test]
fn a_retrain_moves_every_code_into_the_lists_a_server_build_makes() {
    let work = TempDir::new("retrain_moves");
    let dir = indexed(&work);
    let before = searches(&dir);
    let release = release_for(&work, &dir, &published(&dir));
    let info = SegmentSet::open(&dir).unwrap().info().clone();
    let segments_before = state(&dir).1;
    let report = apply(&dir, &release.files()).unwrap();
    assert!(!report.already_applied);
    assert_eq!(
        (report.segments_before, report.slots),
        (2, info.slots_live + info.slots_dead)
    );
    assert_eq!(report.generation, info.generation + 1);
    // The segments and their records are kept; only their indexes changed.
    assert_eq!(SegmentSet::open(&dir).unwrap().segments().len(), 2);
    assert_eq!(state(&dir).1, segments_before);
    assert!(!dir.join("retrain.pending").exists());
    assert_server_built(&dir, &release, &work);
    // Every list is probed here, so the same codes answer: the same hits, the same scores.
    assert_eq!(searches(&dir), before);
    let mut set = SegmentSet::open(&dir).unwrap();
    check_set_after_compaction(&mut set);
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn a_retrain_in_a_budget_of_a_few_records_writes_the_same_indexes() {
    let work = TempDir::new("retrain_budget");
    let dir = indexed(&work);
    let segments = published(&dir);
    let release = release_for(&work, &dir, &segments);
    let small = work.join("small");
    copy_dir(&dir, &small);
    apply(&dir, &release.files()).unwrap();
    install_ivf_retrain_within(
        &small,
        &release.files(),
        None,
        200,
        &CancellationToken::new(),
    )
    .unwrap();
    let indexes = |dir: &Path| -> Vec<Vec<u8>> {
        let set = SegmentSet::open(dir).unwrap();
        set.segments()
            .iter()
            .map(|segment| std::fs::read(sidecar_paths(segment.path()).0).unwrap())
            .collect()
    };
    assert_eq!(indexes(&small), indexes(&dir));
    assert_server_built(&small, &release, &work);
}

/// The compacted set's searches still answer as its exact scan.
fn check_set_after_compaction(set: &mut SegmentSet) {
    let live = set.info().slots_live as usize;
    let (exact, via_ivf) = both(set, &Random(5).unit(DIM), None, live);
    assert_alike_within(&exact, &via_ivf, [ON_BASE; 2]);
}

#[test]
fn a_compacted_segment_finds_its_lists_through_its_origin() {
    let work = TempDir::new("retrain_origin");
    let dir = indexed(&work);
    let segments = published(&dir);
    compact_now(&dir);
    let set = SegmentSet::open(&dir).unwrap();
    let compacted = set.segments()[0].path().to_path_buf();
    assert!(crate::semantic::segment_set::origin::origin_path(&compacted).exists());
    drop(set);
    let before = searches(&dir);
    let release = release_for(&work, &dir, &segments);
    let report = apply(&dir, &release.files()).unwrap();
    assert!(!report.already_applied);
    assert_server_built(&dir, &release, &work);
    assert_eq!(searches(&dir), before);
}

#[test]
fn a_retrain_applied_again_changes_nothing() {
    let work = TempDir::new("retrain_twice");
    let dir = indexed(&work);
    let release = release_for(&work, &dir, &published(&dir));
    let first = apply(&dir, &release.files()).unwrap();
    let again = apply(&dir, &release.files()).unwrap();
    assert!(again.already_applied);
    assert_eq!(again.generation, first.generation);
}

/// `dir`'s pointer and segment files, which a refused release must leave as they were.
fn state(dir: &Path) -> (Vec<u8>, BTreeSet<String>) {
    let names = std::fs::read_dir(dir.join(SEGMENTS_DIR))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    (std::fs::read(dir.join(CURRENT)).unwrap(), names)
}

#[test]
fn a_release_that_does_not_apply_changes_nothing() {
    let work = TempDir::new("retrain_refused");
    let dir = indexed(&work);
    let segments = published(&dir);
    let state_before = state(&dir);
    let refused = |error: SemanticSearchError, what: &str| {
        assert!(error.to_string().contains(what), "{what}: {error}");
        assert_eq!(state(&dir), state_before);
    };

    // Another segment under the base's id.
    let mut other = segments.clone();
    other[0].0.sha256 = "00".repeat(32);
    let release = release_for(&work, &dir, &other);
    refused(
        apply(&dir, &release.files()).unwrap_err(),
        "is not the one the release names",
    );

    // A delta the release does not cover.
    let release = release_for(&work, &dir, &segments[..1]);
    refused(apply(&dir, &release.files()).unwrap_err(), "does not cover");

    // Files that are not the ones it names, or a manifest that is not the published one.
    let release = release_for(&work, &dir, &segments);
    let mut lists = std::fs::read(&release.assignment).unwrap();
    lists[0] ^= 1;
    std::fs::write(&release.assignment, &lists).unwrap();
    match apply(&dir, &release.files()) {
        Err(SemanticSearchError::Artifact(ArtifactError::PayloadChecksumFailed { .. })) => {}
        other => panic!("{other:?}"),
    }
    lists[0] ^= 1;
    std::fs::write(&release.assignment, &lists).unwrap();
    let wrong = install_ivf_retrain(
        &dir,
        &release.files(),
        Some(&"11".repeat(32)),
        &CancellationToken::new(),
    );
    assert!(matches!(
        wrong,
        Err(SemanticSearchError::Artifact(
            ArtifactError::UnexpectedArtifactDigest { .. }
        ))
    ));
    assert_eq!(state(&dir), state_before);
}

#[test]
fn a_set_of_residual_codes_is_refused() {
    let work = TempDir::new("retrain_residual");
    let (dir, base, _) = installed(&work);
    {
        let set = SegmentSet::open(&dir).unwrap();
        index_beside(&set.segments()[0], Index::Trained(NLIST));
        index_beside(&set.segments()[1], Index::On(&sidecar_paths(&base).0));
    }
    let state_before = state(&dir);
    let segments = published(&dir);
    // A release made for non-residual codes of the same vectors.
    let set = SegmentSet::open(&dir).unwrap();
    let like = work.join("non-residual.ivf.faiss");
    let base_vectors = vectors(&set.segments()[0]);
    write_test_index_non_residual(&like, DIM, NLIST, &base_vectors, &base_vectors);
    let digest = hex(&set.segments()[0].identity_digest());
    drop(set);
    let release = release(
        &work.join("release"),
        &like,
        &new_centroids(&work),
        &segments,
        &digest,
    );
    let error = apply(&dir, &release.files()).unwrap_err();
    assert!(error.to_string().contains("residuals"), "{error}");
    assert_eq!(state(&dir), state_before);
}

/// A crash at `step`: the set opens, every index serves, all on the old centroids before the
/// flip and all on the new after it, the answers are the ones before; and the release then
/// applies, or is found applied once the flip happened.
fn crash_at(step: Step, compacted_first: bool) {
    let work = TempDir::new(&format!("retrain_crash_{step:?}_{compacted_first}"));
    let dir = indexed(&work);
    let segments = published(&dir);
    if compacted_first {
        compact_now(&dir);
    }
    let before = searches(&dir);
    let old = centroids_of(&dir);
    let release = release_for(&work, &dir, &segments);
    let new = std::fs::read(&release.centroids).unwrap();
    CRASH_AT.with(|crash| crash.set(Some(step)));
    let crashed = apply(&dir, &release.files());
    CRASH_AT.with(|crash| crash.set(None));
    assert!(crashed.is_err(), "{step:?}");

    let set = SegmentSet::open(&dir).unwrap();
    assert_eq!(set.segments().len(), old.len(), "{step:?}");
    assert_eq!(
        set.ivf_segments(),
        set.segments().len(),
        "{step:?}: every index serves"
    );
    drop(set);
    assert!(!dir.join("retrain.pending").exists(), "{step:?}");
    let flipped = matches!(step, Step::CurrentFlipped | Step::RetrainPlaced);
    let now = centroids_of(&dir);
    if flipped {
        assert!(now.iter().all(|centroids| *centroids == new), "{step:?}");
    } else {
        assert_eq!(now, old, "{step:?}");
    }
    assert_eq!(searches(&dir), before, "{step:?}");

    let report = apply(&dir, &release.files()).unwrap();
    assert_eq!(report.already_applied, flipped, "{step:?}");
    assert_server_built(&dir, &release, &work);
    assert_eq!(searches(&dir), before, "{step:?}");
}

const STEPS: [Step; 6] = [
    Step::Staged,
    Step::IvfMarked,
    Step::GenerationWritten,
    Step::PreviousWritten,
    Step::CurrentFlipped,
    Step::RetrainPlaced,
];

#[test]
fn a_crash_at_any_step_of_a_retrain_leaves_a_set_that_serves() {
    for step in STEPS {
        crash_at(step, false);
    }
}

/// [`a_crash_at_any_step_of_a_retrain_leaves_a_set_that_serves`] for a set already compacted
/// into one segment, which finds its slots' lists through its origin.
#[test]
fn a_crash_while_a_compacted_segment_s_index_is_replaced_is_settled_at_the_next_open() {
    for step in STEPS {
        crash_at(step, true);
    }
}
