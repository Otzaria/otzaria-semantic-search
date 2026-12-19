use super::*;
use crate::distribution::assemble::{release_with_ivf, RELEASE_FILE, SEGMENT_FILE};
use crate::distribution::package::PackageKind;
use crate::semantic::ivf::layout::tests::Spec;
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::testing::{random_books, spec, write_segment, Random, TempDir};
use crate::semantic::segment_set::files::sha256_hex;
use crate::semantic::segment_set::{
    install_package, install_package_with_ivf, InstallExpectation, InstallSource, IvfFiles,
    ReleaseIvf, SegmentSet,
};
use crate::semantic::versioning::{test_identity, test_provenance, IndexVersion, StoreIdentity};

const DIM: usize = 8;
const NLIST: usize = 6;

fn identity() -> IndexVersion {
    let mut identity = test_identity();
    identity.model.embedding_dim = DIM as u32;
    identity.store = StoreIdentity {
        backend_id: super::super::STORE_BACKEND_ID.to_string(),
        store_format_version: 2,
        vector_precision: "f32".to_string(),
        vector_normalization: None,
    };
    identity
}

/// An index of `slots` vectors whose ids are the slots, dealt across the lists, at `path`.
fn index(dir: &TempDir, name: &str, slots: u32, seed: u64) -> PathBuf {
    let mut random = Random(seed);
    let mut index = Spec::random(&mut random, DIM, &[0; NLIST]);
    for slot in 0..slots {
        let list = (random.next() % NLIST as u64) as usize;
        let code = (0..DIM).map(|_| (random.next() >> 56) as u8).collect();
        index.lists[list].push((code, i64::from(slot)));
    }
    index.sparse = false;
    index.write(dir, name)
}

fn digest(path: &Path) -> ReleaseSegment {
    let bytes = fs::read(path).unwrap();
    ReleaseSegment {
        sha256: sha256_hex(&bytes),
        size: bytes.len() as u64,
    }
}

/// A base of five books released in `work/release`, its release naming the index at
/// `published` — and the rotation file at `rotation`, if any — as `release-ivf` names it,
/// or, `checked` false, as a manifest written by hand would: the segment, the release
/// manifest and the segment's id.
fn released(
    work: &TempDir,
    published: &Path,
    rotation: Option<&Path>,
    checked: bool,
) -> (PathBuf, PathBuf, String) {
    let mut random = Random(3);
    let mut books = random_books(&mut random, 5, 40, DIM, 0);
    books[1].extras = vec![(100, 3), (101, 150)];
    let release_dir = work.join("release");
    fs::create_dir_all(&release_dir).unwrap();
    let path = release_dir.join(SEGMENT_FILE);
    let mut spec = spec(PackageKind::Base, 0, 1);
    spec.identity_digest = identity().identity_digest();
    let written = write_segment(&path, spec, Codec::f32(DIM).unwrap(), &books, &[]);
    let mut manifest = ReleaseManifest::for_segment(
        &written,
        &identity(),
        Codec::f32(DIM).unwrap().params_sha256(),
        test_provenance(),
        "2026-12-18T00:00:00Z".to_string(),
    );
    let release = release_dir.join(RELEASE_FILE);
    if checked {
        fs::write(&release, manifest.to_json()).unwrap();
        let (named, _) = release_with_ivf(&release, published, rotation, &release).unwrap();
        manifest = named;
    } else {
        manifest.ivf = Some(ReleaseIvf {
            index: digest(published),
            nlist: NLIST as u32,
            rotation: rotation.map(digest),
            base_segment_id: None,
        });
        fs::write(&release, manifest.to_json()).unwrap();
    }
    assert_eq!(
        manifest.ivf.as_ref().map(|ivf| (&ivf.index, ivf.nlist)),
        Some((&digest(published), NLIST as u32))
    );
    (path, release, manifest.segment_id)
}

/// [`released`], installed at `work/vectors` without its index.
fn installed_with(
    work: &TempDir,
    published: &Path,
    rotation: Option<&Path>,
    checked: bool,
) -> (PathBuf, String) {
    let (path, release, id) = released(work, published, rotation, checked);
    let dir = work.join("vectors");
    install_package(
        &dir,
        &InstallSource {
            segment: &path,
            manifest_json: &fs::read_to_string(&release).unwrap(),
        },
        &expectation(),
        &CancellationToken::new(),
    )
    .unwrap();
    (dir, id)
}

fn expectation() -> InstallExpectation {
    InstallExpectation {
        identity: identity(),
        published_manifest_sha256: None,
    }
}

fn installed(work: &TempDir, published: &Path, rotation: Option<&Path>) -> (PathBuf, String) {
    installed_with(work, published, rotation, true)
}

fn beside(dir: &Path, id: &str, extension: &str) -> PathBuf {
    dir.join(SEGMENTS_DIR).join(format!("{id}.{extension}"))
}

fn install(
    dir: &Path,
    id: &str,
    index: &Path,
    rotation: Option<&Path>,
) -> Result<IvfInstallReport, SemanticSearchError> {
    install_ivf(
        dir,
        &IvfSource {
            segment_id: id,
            index,
            rotation,
        },
        &CancellationToken::new(),
    )
}

#[test]
fn a_published_index_installs_beside_its_segment_with_runs_built_for_both() {
    let work = TempDir::new("ivf_install");
    let published = index(&work, "published.ivf.faiss", 200, 1);
    let (dir, id) = installed(&work, &published, None);
    // A rotation left from an index before: it is not this one's.
    fs::write(beside(&dir, &id, "ivf.rot"), b"stale").unwrap();
    let report = install(&dir, &id, &published, None).unwrap();
    assert_eq!(report.segment_id, id);
    assert_eq!(report.index_bytes, fs::metadata(&published).unwrap().len());
    assert_eq!(
        fs::read(beside(&dir, &id, "ivf.faiss")).unwrap(),
        fs::read(&published).unwrap()
    );
    assert!(!beside(&dir, &id, "ivf.rot").exists());
    let set = SegmentSet::open(&dir).unwrap();
    let layout = IvfLayout::open(&beside(&dir, &id, "ivf.faiss")).unwrap();
    let runs = Runs::open(&beside(&dir, &id, "ivf.runs"), &layout, &set.segments()[0]).unwrap();
    assert_eq!(runs.run_count() as u64, report.runs);
    assert!(fs::read_dir(dir.join(STAGING_DIR)).map_or(true, |mut d| d.next().is_none()));
    #[cfg(feature = "faiss-ivf")]
    assert_eq!(
        crate::semantic::ivf::sidecar_paths(set.segments()[0].path()),
        (
            beside(&dir, &id, "ivf.faiss"),
            beside(&dir, &id, "ivf.runs")
        )
    );

    // Installed again, it is replaced alike.
    install(&dir, &id, &published, None).unwrap();
    assert!(Runs::open(&beside(&dir, &id, "ivf.runs"), &layout, &set.segments()[0]).is_ok());
}

#[test]
fn a_rotation_is_placed_when_the_release_names_one() {
    let work = TempDir::new("ivf_install_rot");
    let published = index(&work, "published.ivf.faiss", 200, 2);
    let rotation = work.join("published.ivf.rot");
    fs::write(&rotation, b"OXVROT01 and the rest").unwrap();
    let (dir, id) = installed(&work, &published, Some(&rotation));
    let refused = install(&dir, &id, &published, None).unwrap_err();
    assert!(refused.to_string().contains("with a rotation"), "{refused}");
    install(&dir, &id, &published, Some(&rotation)).unwrap();
    assert_eq!(
        fs::read(beside(&dir, &id, "ivf.rot")).unwrap(),
        fs::read(&rotation).unwrap()
    );
}

#[test]
fn files_the_release_does_not_name_are_refused_and_nothing_is_placed() {
    let work = TempDir::new("ivf_install_refused");
    let published = index(&work, "published.ivf.faiss", 200, 4);
    let (dir, id) = installed(&work, &published, None);
    let nothing_placed = || {
        for extension in ["ivf.faiss", "ivf.runs", "ivf.rot"] {
            assert!(!beside(&dir, &id, extension).exists());
        }
        assert!(fs::read_dir(dir.join(STAGING_DIR)).map_or(true, |mut d| d.next().is_none()));
    };

    // Other bytes of the same length.
    let other = index(&work, "other.ivf.faiss", 200, 5);
    assert_eq!(
        fs::metadata(&other).unwrap().len(),
        fs::metadata(&published).unwrap().len()
    );
    let error = install(&dir, &id, &other, None).unwrap_err();
    assert!(
        matches!(
            error,
            SemanticSearchError::Artifact(ArtifactError::PayloadChecksumFailed { .. })
        ),
        "{error}"
    );
    nothing_placed();

    // Another length.
    let longer = index(&work, "longer.ivf.faiss", 201, 4);
    let error = install(&dir, &id, &longer, None).unwrap_err();
    assert!(error.to_string().contains("bytes"), "{error}");
    nothing_placed();

    // A segment the set does not hold.
    let error = install(&dir, &"0".repeat(32), &published, None).unwrap_err();
    assert!(error.to_string().contains("not in the set"), "{error}");
    nothing_placed();
}

#[test]
fn an_index_of_another_segment_or_a_release_without_one_is_refused() {
    let work = TempDir::new("ivf_install_mismatch");
    // An index of 199 vectors, and the segment holds 200 slots: `release-ivf` refuses to
    // name it, and a client refuses one a manifest names.
    let short = index(&work, "short.ivf.faiss", 199, 6);
    let (dir, id) = installed_with(&work, &short, None, false);
    let release = work.join("release").join(RELEASE_FILE);
    let error = release_with_ivf(&release, &short, None, &work.join("out.json")).unwrap_err();
    assert!(error.to_string().contains("199 vectors"), "{error}");
    let error = install(&dir, &id, &short, None).unwrap_err();
    assert!(error.to_string().contains("199 vectors"), "{error}");
    assert!(!beside(&dir, &id, "ivf.faiss").exists());

    // A release with no index.
    let manifest_path = beside(&dir, &id, "package.json");
    let mut manifest: ReleaseManifest =
        serde_json::from_slice(&fs::read(&manifest_path).unwrap()).unwrap();
    manifest.ivf = None;
    let json = manifest.to_json();
    assert!(!json.contains("\"ivf\""));
    fs::write(&manifest_path, json).unwrap();
    let error = install(&dir, &id, &short, None).unwrap_err();
    assert!(
        error.to_string().contains("publishes no IVF index"),
        "{error}"
    );
}

/// A full segment's release installs with its index in one install: the generation that
/// publishes the segment finds the index and its runs table beside it.
#[test]
fn a_full_release_installs_with_its_index_in_one_install() {
    let work = TempDir::new("ivf_install_with_package");
    let published = index(&work, "published.ivf.faiss", 200, 7);
    let (segment, release, id) = released(&work, &published, None, true);
    let json = fs::read_to_string(&release).unwrap();
    let dir = work.join("vectors");
    let install = |json: &str| {
        install_package_with_ivf(
            &dir,
            &InstallSource {
                segment: &segment,
                manifest_json: json,
            },
            &IvfFiles {
                index: &published,
                rotation: None,
            },
            &expectation(),
            &CancellationToken::new(),
        )
    };

    // A release that names no index is refused, and nothing published.
    let mut unnamed: ReleaseManifest = serde_json::from_str(&json).unwrap();
    unnamed.ivf = None;
    let error = install(&unnamed.to_json()).unwrap_err();
    assert!(
        error.to_string().contains("publishes no IVF index"),
        "{error}"
    );
    assert!(!dir.join("CURRENT").exists());

    let report = install(&json).unwrap();
    let ivf = report.ivf.unwrap();
    assert_eq!(
        (ivf.segment_id.as_str(), ivf.index_bytes),
        (id.as_str(), fs::metadata(&published).unwrap().len())
    );
    assert_eq!(
        fs::read(beside(&dir, &id, "ivf.faiss")).unwrap(),
        fs::read(&published).unwrap()
    );
    let set = SegmentSet::open(&dir).unwrap();
    let layout = IvfLayout::open(&beside(&dir, &id, "ivf.faiss")).unwrap();
    let runs = Runs::open(&beside(&dir, &id, "ivf.runs"), &layout, &set.segments()[0]).unwrap();
    assert_eq!(runs.run_count() as u64, ivf.runs);
    assert!(fs::read_dir(dir.join(STAGING_DIR)).map_or(true, |mut d| d.next().is_none()));
    drop(set);

    // Installed again over itself, the files in place are kept.
    install(&json).unwrap();
    assert!(Runs::open(
        &beside(&dir, &id, "ivf.runs"),
        &layout,
        &SegmentSet::open(&dir).unwrap().segments()[0]
    )
    .is_ok());
}

/// A build that searches no IVF index installs no vectorless segment, with its index or
/// without: the set it would publish could not open.
#[cfg(not(feature = "faiss-ivf"))]
#[test]
fn a_build_without_ivf_search_installs_no_vectorless_segment() {
    use crate::semantic::ivf::strip::strip_beside;
    let work = TempDir::new("ivf_install_vectorless_no_faiss");
    let published = index(&work, "published.ivf.faiss", 200, 8);
    let (segment, _, _) = released(&work, &published, None, true);
    fs::copy(&published, segment.with_extension("ivf.faiss")).unwrap();
    let full = crate::semantic::oxv::reader::Segment::open(&segment).unwrap();
    let out = work.join("stripped");
    fs::create_dir_all(&out).unwrap();
    let stripped = strip_beside(&full, &out).unwrap();
    let manifest = ReleaseManifest::for_segment(
        &stripped.segment,
        &identity(),
        Codec::f32(DIM).unwrap().params_sha256(),
        test_provenance(),
        "2026-12-18T00:00:00Z".to_string(),
    );
    let release = out.join(RELEASE_FILE);
    fs::write(&release, manifest.to_json()).unwrap();
    fs::copy(&stripped.segment.path, out.join(SEGMENT_FILE)).unwrap();
    let (manifest, _) = release_with_ivf(&release, &stripped.index, None, &release).unwrap();
    let dir = work.join("vectors");
    let json = manifest.to_json();
    let source = InstallSource {
        segment: &stripped.segment.path,
        manifest_json: &json,
    };
    let error =
        install_package(&dir, &source, &expectation(), &CancellationToken::new()).unwrap_err();
    assert!(
        matches!(
            error,
            SemanticSearchError::Artifact(ArtifactError::PayloadMissing { .. })
        ),
        "{error}"
    );
    let error = install_package_with_ivf(
        &dir,
        &source,
        &IvfFiles {
            index: &stripped.index,
            rotation: None,
        },
        &expectation(),
        &CancellationToken::new(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("faiss-ivf"), "{error}");
    assert!(!dir.join("CURRENT").exists());
}
