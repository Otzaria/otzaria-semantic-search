//! The IVF indexes of a base and a delta, published and installed as a release's are: the
//! CLI plans, embeds and assembles both under a fitted rotation, `tools/ivf/build_ivf.py`
//! indexes the base from the warehouse and the delta on the base's quantizer, and
//! `release-ivf` names each in its release's manifest; a client installs the segments,
//! then each index with `install_ivf`, which builds its runs table. The set's searches
//! through them answer as its exact scan.
//!
//! Ignored, and a no-op unless `OTZARIA_IVF_PYTHON` names a Python with numpy and
//! faiss-cpu 1.16.1:
//!
//! ```text
//! OTZARIA_IVF_PYTHON=…/bin/python cargo test --features faiss-ivf --test ivf_delta_cli -- --ignored
//! ```
//!
//! The second test indexes the two non-residually, has `tools/ivf/retrain_ivf.py` train
//! new centroids and write a retrain release, installs it, and finds the set's index to be
//! the one `build_ivf.py` builds of its segment on the new centroids, byte for byte.

#![cfg(feature = "faiss-ivf")]

use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::distribution::assemble::{RELEASE_FILE, SEGMENT_FILE};
use otzaria_semantic_search::distribution::corpus::{CorpusIdentity, CorpusLine, CorpusLineRecord};
use otzaria_semantic_search::semantic::chunk_key::ChunkKey;
use otzaria_semantic_search::semantic::chunker::ChunkerConfig;
use otzaria_semantic_search::semantic::oxv::scan::ScanRequest;
use otzaria_semantic_search::semantic::resolve::{BookSet, VectorHit};
use otzaria_semantic_search::semantic::segment_set::{
    install_ivf, install_ivf_retrain, install_package, InstallExpectation, InstallSource,
    IvfSource, ReleaseManifest, RetrainFiles, RetrainManifest, SegmentSet,
};
use otzaria_semantic_search::semantic::versioning::{ModelIdentity, ModelPackage, TextIdentity};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_otzaria-semantic-search");
const DIM: usize = 64;
const AT: &str = "2026-10-02T00:00:00Z";

fn run(args: &[&str]) -> (i32, String) {
    let output = Command::new(BIN).args(args).output().unwrap();
    let text = String::from_utf8_lossy(&output.stdout).to_string()
        + &String::from_utf8_lossy(&output.stderr);
    (output.status.code().unwrap_or(-1), text)
}

fn ok(args: &[&str]) -> String {
    let (code, text) = run(args);
    assert_eq!(code, 0, "{args:?}:\n{text}");
    text
}

/// Text `i`: eight Hebrew words, the first spelling `i`.
fn text(i: usize) -> String {
    let letter = |n: usize| char::from_u32(0x05D0 + (n % 22) as u32).unwrap();
    let mut words = vec![(0..4u32)
        .map(|d| letter(i / 22usize.pow(d) + d as usize))
        .collect()];
    words.extend((1..8).map(|w| (0..5).map(|k| letter(w * 5 + k)).collect::<String>()));
    words.join(" ")
}

fn unit_vector(seed: &[u8]) -> Vec<f32> {
    let mut state = u64::from_le_bytes(seed[..8].try_into().unwrap()) | 1;
    let mut vector: Vec<f32> = (0..DIM)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect();
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    vector.iter_mut().for_each(|x| *x /= norm);
    vector
}

struct Work(PathBuf);

impl Work {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().to_string()
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Library `version`'s corpus: `(book, [text])`.
fn corpus(work: &Work, version: u32, books: &[(&str, &[usize])]) -> (String, String) {
    let identity = work.path(&format!("v{version}-identity.json"));
    std::fs::write(
        &identity,
        serde_json::to_vec(&CorpusIdentity {
            text: TextIdentity::with_line_text_version(1),
            library_version: version,
            library_release_tag: format!("v{version}-20260930120000"),
            document_id_scheme_version: 1,
        })
        .unwrap(),
    )
    .unwrap();
    let mut lines = String::new();
    let mut line_id = 0;
    for (book, texts) in books {
        for i in *texts {
            line_id += 1;
            let line = CorpusLine {
                semantic_text: None,
                semantic_notes: Vec::new(),
                source_book_key: book.to_string(),
                title: String::new(),
                reference: String::new(),
                section_id: 1,
                segment: 0,
                is_pdf: false,
                line_hash: 0,
                content_hash: 1,
                facets: Vec::new(),
                text: text(*i),
            };
            lines += &serde_json::to_string(&CorpusLineRecord { line_id, line }).unwrap();
            lines.push('\n');
        }
    }
    let path = work.path(&format!("v{version}-lines.jsonl"));
    std::fs::write(&path, lines).unwrap();
    (identity, path)
}

/// What an external worker writes for a plan's embed.jsonl: vectors.f32 and keys.bin.
fn worker_output(plan: &str, out: &Path) -> String {
    std::fs::create_dir_all(out).unwrap();
    let (mut vectors, mut keys) = (Vec::new(), Vec::new());
    for line in std::fs::read_to_string(Path::new(plan).join("embed.jsonl"))
        .unwrap()
        .lines()
    {
        let record: serde_json::Value = serde_json::from_str(line).unwrap();
        let sha = Sha256::digest(record["embedding_text"].as_str().unwrap().as_bytes());
        keys.extend_from_slice(&sha);
        for value in unit_vector(&sha) {
            vectors.extend_from_slice(&value.to_le_bytes());
        }
    }
    std::fs::write(out.join("vectors.f32"), vectors).unwrap();
    std::fs::write(out.join("keys.bin"), keys).unwrap();
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(Path::new(plan).join("embed-manifest.json")).unwrap(),
    )
    .unwrap();
    manifest["plan_sha256"].as_str().unwrap().to_string()
}

struct Build {
    work: Work,
    model: String,
    chunking: String,
    warehouse: String,
}

impl Build {
    fn new(name: &str) -> Self {
        let work = Work::new(name);
        let chunking = work.path("chunking.json");
        std::fs::write(
            &chunking,
            serde_json::to_vec(&ChunkerConfig::default()).unwrap(),
        )
        .unwrap();
        let model = work.path("model.json");
        let identity = ModelIdentity {
            family_id: "otzaria-cli-family".to_string(),
            tokenizer_checksum: "b".repeat(64),
            embedding_dim: DIM as u32,
            pooling: "in-graph".to_string(),
            max_tokens: 512,
            query_max_tokens: None,
            embedding_text_version: 1,
            normalization_version: 1,
            chunking_identity: ChunkerConfig::default().identity(),
            query_packages: vec![
                ModelPackage {
                    checksum: "a".repeat(64),
                    quantization: "int8".to_string(),
                },
                ModelPackage {
                    checksum: "c".repeat(64),
                    quantization: "fp32".to_string(),
                },
            ],
        };
        std::fs::write(&model, serde_json::to_vec(&identity).unwrap()).unwrap();
        let warehouse = work.path("warehouse");
        Self {
            work,
            model,
            chunking,
            warehouse,
        }
    }

    /// Plan `version`, then embed and add to the warehouse whatever the plan lists.
    fn step(&self, version: u32, books: &[(&str, &[usize])], previous: Option<&str>) -> String {
        let work = &self.work;
        let (corpus_identity, corpus_lines) = corpus(work, version, books);
        let plan = work.path(&format!("plan-v{version}"));
        let mut args: Vec<&str> = vec![
            "plan",
            "--corpus-identity",
            &corpus_identity,
            "--corpus-lines",
            &corpus_lines,
            "--model",
            &self.model,
            "--chunking",
            &self.chunking,
            "--out",
            &plan,
            "--created-at",
            AT,
        ];
        if let Some(previous) = previous {
            args.extend([
                "--previous-ledger",
                previous,
                "--warehouse",
                self.warehouse.as_str(),
            ]);
        }
        ok(&args);
        if std::fs::metadata(Path::new(&plan).join("embed.jsonl"))
            .unwrap()
            .len()
            == 0
        {
            return plan;
        }
        let shard = work.0.join(format!("shard-v{version}"));
        let plan_sha256 = worker_output(&plan, &shard);
        let shard = shard.to_string_lossy().to_string();
        ok(&[
            "adopt-shard",
            "--dir",
            &shard,
            "--model",
            &self.model,
            "--plan-sha256",
            &plan_sha256,
            "--worker-name",
            "cli-test",
            "--worker-version",
            "1",
            "--device",
            "cpu",
            "--ep",
            "cpu",
            "--mode",
            "mock",
        ]);
        ok(&[
            "warehouse-add",
            "--warehouse",
            &self.warehouse,
            "--create",
            "--model",
            &self.model,
            "--plan",
            &plan,
            "--shards",
            &shard,
            "--allow-non-semantic",
        ]);
        plan
    }
}

fn release(dir: &str) -> (PathBuf, ReleaseManifest) {
    let manifest = std::fs::read_to_string(Path::new(dir).join(RELEASE_FILE)).unwrap();
    (
        Path::new(dir).join(SEGMENT_FILE),
        serde_json::from_str(&manifest).unwrap(),
    )
}

fn install(set: &Path, dir: &str) {
    let (segment, manifest) = release(dir);
    let json = std::fs::read_to_string(Path::new(dir).join(RELEASE_FILE)).unwrap();
    install_package(
        set,
        &InstallSource {
            segment: &segment,
            manifest_json: &json,
        },
        &InstallExpectation {
            identity: manifest.identity.clone(),
            published_manifest_sha256: None,
        },
        &CancellationToken::new(),
    )
    .unwrap();
}

/// What the publisher does after assembling: `build_ivf.py` indexes the release's segment
/// from the warehouse — a delta on its base's quantizer — and `release-ivf` names the index
/// in the release's manifest. The index's path.
fn publish_ivf(python: &str, release: &str, warehouse: &str, base_index: Option<&Path>) -> PathBuf {
    publish_ivf_with(python, release, warehouse, base_index, &[])
}

/// [`publish_ivf`], a base built with `extra` arguments.
fn publish_ivf_with(
    python: &str,
    release: &str,
    warehouse: &str,
    base_index: Option<&Path>,
    extra: &[&str],
) -> PathBuf {
    let segment = Path::new(release).join(SEGMENT_FILE);
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/ivf/build_ivf.py");
    let mut command = Command::new(python);
    command
        .arg("-I")
        .arg(&script)
        .arg("--segment")
        .arg(&segment)
        .arg("--warehouse")
        .arg(warehouse);
    match base_index {
        Some(base) => command.arg("--base-index").arg(base),
        None => command.args(["--nlist", "16"]).args(extra),
    };
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let index = segment.with_extension("ivf.faiss");
    let text = ok(&[
        "release-ivf",
        "--release",
        &Path::new(release).join(RELEASE_FILE).to_string_lossy(),
        "--index",
        &index.to_string_lossy(),
    ]);
    assert!(text.contains("Lists:    16"), "{text}");
    index
}

/// What the client does once a segment is installed: the release's index, beside it.
fn install_index(set: &Path, release: &str) {
    let (_, manifest) = self::release(release);
    let index = Path::new(release)
        .join(SEGMENT_FILE)
        .with_extension("ivf.faiss");
    let report = install_ivf(
        set,
        &IvfSource {
            segment_id: &manifest.segment_id,
            index: &index,
            rotation: None,
        },
        &CancellationToken::new(),
    )
    .unwrap();
    assert!(report.runs > 0);
}

/// v1, a base of three books under a fitted rotation, and v2, a delta: 50 lines of a gone,
/// 200 new in a, a new book of 200 new lines and 50 of c's. Their release directories.
fn base_and_delta(build: &Build) -> (String, String) {
    let (work, warehouse) = (&build.work, &build.warehouse);
    let (a, b, c) = (texts(0..700), texts(700..1_400), texts(1_400..2_000));
    let mut b_with_shared = b.clone();
    b_with_shared.push(5);
    let plan1 = build.step(
        1,
        &[
            ("otzaria/a.txt", &a),
            ("otzaria/b.txt", &b_with_shared),
            ("otzaria/c.txt", &c),
        ],
        None,
    );
    let rotation = work.path("rotation.bin");
    ok(&[
        "fit-rotation",
        "--warehouse",
        warehouse,
        "--head",
        "40",
        "--tail",
        "24",
        "--sample",
        "2000",
        "--out",
        &rotation,
    ]);
    let base = work.path("base-v1");
    ok(&[
        "assemble",
        "--kind",
        "base",
        "--plan",
        &plan1,
        "--warehouse",
        warehouse,
        "--codec",
        "rot192-i8i4",
        "--rotation",
        &rotation,
        "--out",
        &base,
        "--created-at",
        AT,
    ]);
    // v2: 50 lines of a gone, 200 new in a; a new book of 200 new lines and 50 of c's.
    let a2: Vec<usize> = texts(0..650).into_iter().chain(5_000..5_200).collect();
    let d: Vec<usize> = texts(5_200..5_400)
        .into_iter()
        .chain(1_400..1_450)
        .collect();
    let plan2 = build.step(
        2,
        &[
            ("otzaria/a.txt", &a2),
            ("otzaria/b.txt", &b_with_shared),
            ("otzaria/c.txt", &c),
            ("otzaria/d.txt", &d),
        ],
        Some(&base),
    );
    let delta = work.path("delta-v2");
    let text = ok(&[
        "assemble",
        "--kind",
        "delta",
        "--plan",
        &plan2,
        "--warehouse",
        warehouse,
        "--previous",
        &base,
        "--keep-epoch",
        "--out",
        &delta,
        "--created-at",
        AT,
    ]);
    assert!(
        text.contains("400 slot(s), 0 extra(s), 50 foreign, 50 tombstone(s)"),
        "{text}"
    );

    (base, delta)
}

/// A hit's segment, slot and records.
type Placed = (u16, u32, Vec<(String, u32)>);

fn texts(range: std::ops::Range<usize>) -> Vec<usize> {
    range.collect()
}

#[test]
#[ignore = "needs Python with faiss-cpu 1.16.1; set OTZARIA_IVF_PYTHON"]
fn a_base_and_a_delta_indexed_by_the_release_tools_answer_as_the_scan() {
    let Ok(python) = std::env::var("OTZARIA_IVF_PYTHON") else {
        return;
    };
    let build = Build::new("ivf-delta-cli");
    let (work, warehouse) = (&build.work, &build.warehouse);
    let (base, delta) = base_and_delta(&build);

    let base_index = publish_ivf(&python, &base, warehouse, None);
    publish_ivf(&python, &delta, warehouse, Some(&base_index));
    let (_, delta_manifest) = release(&delta);
    let (_, base_manifest) = release(&base);
    let delta_ivf = delta_manifest.ivf.expect("named by release-ivf");
    assert_eq!(
        delta_ivf.base_segment_id,
        Some(base_manifest.segment_id.clone())
    );
    assert_eq!(delta_ivf.nlist, 16);

    let set_dir = work.0.join("vectors");
    install(&set_dir, &base);
    install(&set_dir, &delta);
    assert_eq!(SegmentSet::open(&set_dir).unwrap().ivf_segments(), 0);
    install_index(&set_dir, &base);
    install_index(&set_dir, &delta);
    // The runs table the client built is the one `ivf-runs` writes.
    let installed = set_dir
        .join("segments")
        .join(format!("{}.ivf.runs", base_manifest.segment_id));
    let written = work.path("base.ivf.runs");
    ok(&[
        "ivf-runs",
        "--segment",
        &Path::new(&base).join(SEGMENT_FILE).to_string_lossy(),
        "--index",
        &base_index.to_string_lossy(),
        "--out",
        &written,
    ]);
    assert_eq!(
        std::fs::read(&installed).unwrap(),
        std::fs::read(&written).unwrap()
    );
    {
        let set = SegmentSet::open(&set_dir).unwrap();
        assert_eq!(set.codec().name(), "rot192-i8i4");
    }

    let mut set = SegmentSet::open(&set_dir).unwrap();
    assert_eq!(set.ivf_segments(), 2);
    let live = set.info().slots_live as usize;
    assert_eq!(live, 2_000 - 50 + 400);
    let cancel = CancellationToken::new();
    let both = |set: &mut SegmentSet, query: &[f32], books: Option<&BookSet>, top_k| {
        let request = ScanRequest {
            top_k,
            books,
            threads: 2,
            window_penalty: 0.04,
        };
        set.set_use_ivf(false);
        let exact = set.scan(query, &request, &cancel).unwrap();
        set.set_use_ivf(true);
        let via_ivf = set.scan(query, &request, &cancel).unwrap();
        (exact, via_ivf)
    };
    let placed = |hits: &[VectorHit]| -> BTreeMap<ChunkKey, Placed> {
        hits.iter()
            .map(|hit| {
                let records = hit
                    .records
                    .iter()
                    .map(|r| (r.book.to_string(), r.hint))
                    .collect();
                (hit.key, (hit.seg, hit.slot, records))
            })
            .collect()
    };
    let (mut shared, mut total) = (0, 0);
    for seed in 0..8u8 {
        let query = unit_vector(&[seed + 1; 8]);
        let (exact, via_ivf) = both(&mut set, &query, None, live + 5);
        assert_eq!((exact.len(), via_ivf.len()), (live, live));
        assert_eq!(placed(&exact), placed(&via_ivf));
        let scores: BTreeMap<_, _> = exact.iter().map(|h| (h.key, h.score)).collect();
        for hit in &via_ivf {
            assert!(set.is_live(hit.seg, hit.slot));
            // Two quantizations of one vector: the segment's codes, the index's SQ8.
            assert!((scores[&hit.key] - hit.score).abs() < 0.05);
        }
        let (exact, via_ivf) = both(&mut set, &query, None, 20);
        let wanted: BTreeSet<_> = exact.iter().map(|h| h.key).collect();
        shared += via_ivf.iter().filter(|h| wanted.contains(&h.key)).count();
        total += 20;
        for books in [
            ["otzaria/a.txt"].as_slice(),
            &["otzaria/d.txt"],
            &["otzaria/b.txt", "otzaria/c.txt"],
        ] {
            let filter: BookSet = books.iter().map(|b| b.to_string()).collect();
            let (all, _) = both(&mut set, &query, Some(&filter), live);
            let (exact, via_ivf) = both(&mut set, &query, Some(&filter), all.len());
            assert_eq!(placed(&exact), placed(&via_ivf), "{books:?}");
            let (exact, via_ivf) = both(&mut set, &query, Some(&filter), 30);
            assert_eq!((exact.len(), via_ivf.len()), (30, 30));
        }
    }
    assert!(shared * 10 >= total * 8, "{shared} of {total}");
}

fn python_tool(python: &str, tool: &str, args: &[&str]) -> String {
    let script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tools/ivf")
        .join(tool);
    let output = Command::new(python)
        .arg("-I")
        .arg(script)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{tool} {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).to_string()
}

#[test]
#[ignore = "needs Python with faiss-cpu 1.16.1; set OTZARIA_IVF_PYTHON"]
fn a_retrain_release_from_the_tools_moves_the_codes_as_a_server_build_places_them() {
    let Ok(python) = std::env::var("OTZARIA_IVF_PYTHON") else {
        return;
    };
    let build = Build::new("ivf-retrain-cli");
    let (work, warehouse) = (&build.work, &build.warehouse);
    let (base, delta) = base_and_delta(&build);
    let base_index = publish_ivf_with(&python, &base, warehouse, None, &["--no-residual"]);
    let delta_index = publish_ivf(&python, &delta, warehouse, Some(&base_index));
    let set_dir = work.0.join("vectors");
    install(&set_dir, &base);
    install(&set_dir, &delta);
    install_index(&set_dir, &base);
    install_index(&set_dir, &delta);

    let rule: serde_json::Value = serde_json::from_str(&python_tool(
        &python,
        "retrain_ivf.py",
        &[
            "check",
            &base_index.to_string_lossy(),
            &delta_index.to_string_lossy(),
        ],
    ))
    .unwrap();
    assert_eq!(rule["lists"]["ntotal"], 2_000 + 400);

    let out = work.path("retrain");
    let segment = |dir: &str| {
        Path::new(dir)
            .join(SEGMENT_FILE)
            .to_string_lossy()
            .to_string()
    };
    python_tool(
        &python,
        "retrain_ivf.py",
        &[
            "release",
            "--segments",
            &segment(&base),
            &segment(&delta),
            "--index",
            &base_index.to_string_lossy(),
            "--warehouse",
            warehouse,
            "--out-dir",
            &out,
            "--seed",
            "7",
        ],
    );
    let manifest_path = std::fs::read_dir(&out)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.to_string_lossy().ends_with(".retrain.json"))
        .unwrap();
    let json = std::fs::read_to_string(&manifest_path).unwrap();
    let manifest: RetrainManifest = serde_json::from_str(&json).unwrap();
    assert_eq!((manifest.nlist, manifest.segments.len()), (16, 2));
    let at = |name: &str| Path::new(&out).join(name);
    let report = install_ivf_retrain(
        &set_dir,
        &RetrainFiles {
            manifest_json: &json,
            centroids: &at(&manifest.centroids.file),
            assignment: &at(&manifest.assignment.file),
        },
        None,
        &CancellationToken::new(),
    )
    .unwrap();
    assert!(!report.already_applied);

    // Each segment kept, its index the server's build of it on the new centroids.
    let mut set = SegmentSet::open(&set_dir).unwrap();
    assert_eq!((set.segments().len(), set.ivf_segments()), (2, 2));
    let quantizer = at(&format!("{}.quantizer.ivf.faiss", manifest.retrain_id));
    let server = work.0.join("server");
    for segment in set.segments() {
        let path = segment.path();
        let output = Command::new(&python)
            .arg("-I")
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/ivf/build_ivf.py"))
            .arg("--segment")
            .arg(path)
            .arg("--warehouse")
            .arg(warehouse)
            .arg("--base-index")
            .arg(&quantizer)
            .arg("--out-dir")
            .arg(&server)
            .arg("--force")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stem = path.file_stem().unwrap().to_string_lossy().to_string();
        assert_eq!(
            std::fs::read(path.with_extension("ivf.faiss")).unwrap(),
            std::fs::read(server.join(format!("{stem}.ivf.faiss"))).unwrap()
        );
    }

    let live = set.info().slots_live as usize;
    let cancel = CancellationToken::new();
    for seed in 0..4u8 {
        let query = unit_vector(&[seed + 1; 8]);
        let request = ScanRequest {
            top_k: live,
            books: None,
            threads: 2,
            window_penalty: 0.04,
        };
        set.set_use_ivf(false);
        let exact = set.scan(&query, &request, &cancel).unwrap();
        set.set_use_ivf(true);
        let via_ivf = set.scan(&query, &request, &cancel).unwrap();
        let keys = |hits: &[VectorHit]| hits.iter().map(|h| h.key).collect::<BTreeSet<_>>();
        assert_eq!(keys(&exact), keys(&via_ivf));
    }
}
