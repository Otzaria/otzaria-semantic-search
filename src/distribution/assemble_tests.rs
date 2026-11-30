use super::assemble::*;
use super::gates::*;
use super::ledger::Ledger;
use super::package::PackageKind;
use super::plan::{plan_from_corpus, Plan, PlanRequest};
use super::shard::ShardPolicy;
use super::testing::{corpus, family, heap, passage_package, raw_shard, stub_model, TempDir};
use super::warehouse::{Warehouse, WarehouseIdentity};
use crate::cancellation::CancellationToken;
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::chunker::ChunkerConfig;
use crate::semantic::oxv::codec::{Codec, CodecSpec};
use crate::semantic::oxv::reader::Segment;
use crate::semantic::resolve::{LiveKeySource, ResolveError};
use crate::semantic::segment_set::{compact, CompactionPolicy, SegmentSet};
use crate::semantic::versioning::{ModelIdentity, ModelPackage};
use std::collections::BTreeMap;
use std::path::PathBuf;

const A: &str = "otzaria/a.txt";
const B: &str = "otzaria/b.txt";
const C: &str = "otzaria/c.txt";
const D: &str = "otzaria/d.txt";
const CREATED: &str = "2026-10-02T00:00:00Z";

/// Line `i`'s text: eight Hebrew words, the first spelling `i`, long enough to be embedded
/// as itself.
fn text(i: usize) -> String {
    let letter = |n: usize| char::from_u32(0x05D0 + (n % 22) as u32).unwrap();
    let mut words = vec![(0..4)
        .map(|d| letter(i / 22usize.pow(d) + d as usize))
        .collect()];
    words.extend((1..8).map(|w| (0..5).map(|k| letter(w * 5 + k)).collect::<String>()));
    words.join(" ")
}

/// A build machine's state: the family, its warehouse, and the plans and releases made.
struct Machine {
    dir: TempDir,
    chunking: ChunkerConfig,
    model: ModelIdentity,
    package: ModelPackage,
    warehouse: PathBuf,
}

impl Machine {
    fn new(name: &str) -> Self {
        Self::chunked(name, ChunkerConfig::default())
    }

    /// A machine whose family is built under `chunking`.
    fn chunked(name: &str, chunking: ChunkerConfig) -> Self {
        let dir = TempDir::new(name);
        let model_path = stub_model(dir.path());
        let (mut model, package) = (family(&model_path), passage_package(&model_path));
        model.chunking_identity = chunking.identity();
        let warehouse = dir.join("warehouse");
        Warehouse::create(&warehouse, WarehouseIdentity::of(&model, &package)).unwrap();
        Self {
            dir,
            chunking,
            model,
            package,
            warehouse,
        }
    }

    /// Plan library `version`, `books` of `(book, [text index])`, against `previous`, and
    /// embed what the warehouse lacks.
    fn plan(
        &self,
        name: &str,
        version: u32,
        books: &[(&str, &[usize])],
        previous: Option<&Ledger>,
    ) -> Plan {
        let books: Vec<(&str, Vec<String>)> = books
            .iter()
            .map(|(book, texts)| (*book, texts.iter().map(|i| text(*i)).collect()))
            .collect();
        self.plan_texts(name, version, &books, previous, raw_shard)
    }

    /// [`Self::plan`] of these lines, embedded by `shard`.
    fn plan_texts(
        &self,
        name: &str,
        version: u32,
        books: &[(&str, Vec<String>)],
        previous: Option<&Ledger>,
        shard: fn(&std::path::Path, &std::path::Path) -> PathBuf,
    ) -> Plan {
        let lines: Vec<(u64, String, String)> = books
            .iter()
            .flat_map(|(book, texts)| {
                texts
                    .iter()
                    .map(move |text| (book.to_string(), text.clone()))
            })
            .enumerate()
            .map(|(at, (book, text))| (at as u64 + 1, book, text))
            .collect();
        let lines: Vec<(u64, &str, &str)> = lines
            .iter()
            .map(|(id, book, text)| (*id, book.as_str(), text.as_str()))
            .collect();
        let out = self.dir.join(name);
        {
            let warehouse = Warehouse::open(&self.warehouse).unwrap();
            plan_from_corpus(
                &corpus(self.dir.path(), name, version, &lines),
                PlanRequest {
                    out_dir: out.clone(),
                    model: self.model.clone(),
                    chunking: self.chunking.clone(),
                    passage_package: self.package.clone(),
                    previous,
                    warehouse: Some(&warehouse),
                    created_at: CREATED.to_string(),
                },
            )
            .unwrap();
        }
        let shard = shard(&out, &self.dir.join(&format!("{name}-shard")));
        Warehouse::open_for_append(&self.warehouse)
            .unwrap()
            .add_shards(
                Some(&out),
                &[shard],
                &ShardPolicy {
                    allow_non_semantic: true,
                },
                CREATED.to_string(),
            )
            .unwrap();
        Plan::open(&out).unwrap()
    }

    fn assemble(
        &self,
        plan: &Plan,
        kind: PackageKind,
        previous: Option<&Ledger>,
        epoch: EpochChoice,
        out: &str,
    ) -> AssembleReport {
        let warehouse = Warehouse::open(&self.warehouse).unwrap();
        assemble(&AssembleRequest {
            plan,
            warehouse: &warehouse,
            kind,
            previous,
            epoch,
            out_dir: self.dir.join(out),
            created_at: CREATED.to_string(),
            built_by: Some(serde_json::json!({ "runId": "test" })),
            vector_encoding: None,
            alias_threshold: None,
        })
        .unwrap()
    }

    fn verify(&self, plan: &Plan, release: &str, previous: Option<&Ledger>) -> GateReport {
        let warehouse = Warehouse::open(&self.warehouse).unwrap();
        verify_release(&VerifyRequest {
            release_dir: &self.dir.join(release),
            plan,
            warehouse: &warehouse,
            previous,
            scratch_dir: self.dir.join(&format!("{release}-again")),
            samples: G5_SAMPLES,
        })
        .unwrap()
    }
}

const NEW: EpochChoice = EpochChoice::New(CodecSpec::I8SymVec);

fn v1() -> Vec<(&'static str, &'static [usize])> {
    // Text 2 twice in one book; text 1 in two books.
    vec![(A, &[1, 2, 3, 2, 4]), (B, &[5, 1, 6, 7]), (C, &[8, 11])]
}

fn v2() -> Vec<(&'static str, &'static [usize])> {
    // A: 3 moved, 9 new, 6 in from B, 4 out to the new D, with 10 new. C is gone, and
    // with it texts 8 and 11.
    vec![(A, &[1, 3, 9, 2, 6]), (B, &[5, 1, 7]), (D, &[10, 4])]
}

/// A segment's slots — key, hint, codes, scale bits — its extras and its books.
type Contents = (
    Vec<(ChunkKey, u32, Vec<u8>, Option<u32>)>,
    Vec<(u32, u32)>,
    Vec<String>,
);

fn contents(segment: &Segment) -> Contents {
    let slots = (0..segment.slot_count())
        .map(|slot| {
            (
                segment.key(slot),
                segment.hint(slot),
                segment.vector(slot).to_vec(),
                segment.vector_scale(slot).map(f32::to_bits),
            )
        })
        .collect();
    let extras = (0..segment.extra_count())
        .map(|e| segment.extra(e))
        .collect();
    let books = segment.books().iter().map(|b| b.name.to_string()).collect();
    (slots, extras, books)
}

/// The live index of a plan's library, for compaction to re-anchor on.
struct Live(u32, BTreeMap<String, Vec<(u32, u64)>>);

impl Live {
    fn of(plan: &Plan) -> Self {
        let mut books: BTreeMap<String, Vec<(u32, u64)>> = BTreeMap::new();
        // An index's column holds each line's first window only.
        for record in plan.records.iter().filter(|record| record.window == 0) {
            books
                .entry(plan.books.name(record.book).to_string())
                .or_default()
                .push((record.ordinal, record.key().column_value()));
        }
        Self(plan.manifest.library_version, books)
    }
}

impl LiveKeySource for Live {
    fn library_version(&self) -> u32 {
        self.0
    }

    fn book_keys(&self, book: &str, out: &mut Vec<(u32, u64)>) -> Result<bool, ResolveError> {
        Ok(self.1.get(book).is_some_and(|lines| {
            out.extend_from_slice(lines);
            true
        }))
    }
}

/// A recipe with windows: small enough that every line of [`text`] has some.
fn windows_chunking() -> ChunkerConfig {
    ChunkerConfig {
        max_chunk_chars: 20,
        chunking_version: 2,
        window_chars: 16,
        window_overlap_chars: 4,
        max_windows_per_line: 3,
        ..ChunkerConfig::default()
    }
}

/// A windows plan's first windows are the plan without them; every slot gets its key's least
/// window, the gates pass, and delta + compaction gives the newer base's slots and windows.
#[test]
fn a_release_with_windows_records_each_slots_window() {
    let machine = Machine::chunked("release_windows", windows_chunking());
    let anchor = Machine::chunked("release_windows_anchor", windows_chunking().anchor());
    let p1 = machine.plan("p1", 1, &v1(), None);
    let a1 = anchor.plan("p1", 1, &v1(), None);
    assert!(p1.records.is_windowed() && !a1.records.is_windowed());
    let firsts: Vec<_> = p1.records.iter().filter(|r| r.window == 0).collect();
    assert_eq!(firsts, a1.records.iter().collect::<Vec<_>>());
    assert!(p1.records.iter().any(|record| record.window > 0));

    let base1 = machine.assemble(&p1, PackageKind::Base, None, NEW, "base1");
    let segment = Segment::open(&base1.out_dir.join(SEGMENT_FILE)).unwrap();
    let mut least: BTreeMap<ChunkKey, u8> = BTreeMap::new();
    for record in p1.records.iter() {
        let window = least.entry(record.key()).or_insert(record.window);
        *window = (*window).min(record.window);
    }
    assert_eq!(segment.slot_count() as usize, least.len());
    for slot in 0..segment.slot_count() {
        assert_eq!(segment.slot_window(slot), least[&segment.key(slot)]);
    }
    assert!(least.values().any(|window| *window > 0));
    let ledger1 = Ledger::open(&base1.out_dir, Some(1)).unwrap();

    let p2 = machine.plan("p2", 2, &v2(), Some(&ledger1));
    let delta = machine.assemble(&p2, PackageKind::Delta, Some(&ledger1), NEW, "delta2");
    let base2 = machine.assemble(&p2, PackageKind::Base, None, NEW, "base2");
    let work = &machine.dir;
    let chain = simulate_device(&work.join("device"), &[&base1.out_dir, &delta.out_dir]).unwrap();
    assert!(coverage(&chain, &p2).complete());
    drop(chain);
    compact(
        &work.join("device"),
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&Live::of(&p2)),
        &CancellationToken::new(),
    )
    .unwrap();
    let compacted = SegmentSet::open(&work.join("device")).unwrap();
    let direct = simulate_device(&work.join("direct"), &[&base2.out_dir]).unwrap();
    let windows = |segment: &Segment| -> Vec<u8> {
        (0..segment.slot_count())
            .map(|slot| segment.slot_window(slot))
            .collect()
    };
    let (slots, extras, books) = contents(&compacted.segments()[0]);
    let (direct_slots, direct_extras, direct_books) = contents(&direct.segments()[0]);
    assert_eq!(slots, direct_slots);
    assert_eq!(
        windows(&compacted.segments()[0]),
        windows(&direct.segments()[0])
    );
    // The delta snapshot removes C even when its shared vectors remain live elsewhere.
    assert_eq!(books, direct_books);
    assert_eq!(books, [A, B, D]);
    assert_eq!(extras, direct_extras);

    for (release, plan, previous) in [
        ("base1", &p1, None),
        ("base2", &p2, None),
        ("delta2", &p2, Some(&ledger1)),
    ] {
        let report = machine.verify(plan, release, previous);
        for gate in &report.gates {
            let sized = release == "delta2" && gate.gate == "G7";
            assert!(
                gate.passed() || sized,
                "{release} {}: {}",
                gate.gate,
                gate.detail
            );
        }
    }
}

/// A base of v1, a delta to v2 installed on it and compacted on the live v2 index, is the
/// base of v2: slot for slot, the same keys, hints, codes and scales, the same extras and
/// books. And each passes the sidecar's gates.
#[test]
fn delta_equals_rebuild() {
    let machine = Machine::new("delta_equals_rebuild");
    let p1 = machine.plan("p1", 1, &v1(), None);
    let base1 = machine.assemble(&p1, PackageKind::Base, None, NEW, "base1");
    assert_eq!(base1.manifest.counts.slots, 9);
    let ledger1 = Ledger::open(&base1.out_dir, Some(1)).unwrap();

    let p2 = machine.plan("p2", 2, &v2(), Some(&ledger1));
    assert_eq!(
        p2.manifest.counts.to_embed, 2,
        "only texts 9 and 10 are new"
    );
    let delta = machine.assemble(&p2, PackageKind::Delta, Some(&ledger1), NEW, "delta2");
    let counts = delta.manifest.counts;
    assert_eq!((counts.slots, counts.foreign, counts.tombstones), (2, 2, 2));
    assert_eq!(delta.ledger.deltas_since_base, delta.manifest.segment.size);
    let base2 = machine.assemble(&p2, PackageKind::Base, None, NEW, "base2");

    let work = &machine.dir;
    let chain = simulate_device(&work.join("device"), &[&base1.out_dir, &delta.out_dir]).unwrap();
    assert!(coverage(&chain, &p2).complete());
    let only_base = simulate_device(&work.join("old-device"), &[&base1.out_dir]).unwrap();
    let partial = coverage(&only_base, &p2);
    assert!(!partial.complete());
    assert_eq!(partial.records, 10);
    drop(chain);
    compact(
        &work.join("device"),
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&Live::of(&p2)),
        &CancellationToken::new(),
    )
    .unwrap();
    let compacted = SegmentSet::open(&work.join("device")).unwrap();
    let direct = simulate_device(&work.join("direct"), &[&base2.out_dir]).unwrap();
    assert_eq!(compacted.segments().len(), 1);
    assert_eq!(
        contents(&compacted.segments()[0]),
        contents(&direct.segments()[0])
    );
    assert_eq!(
        compacted.segments()[0].counts(),
        direct.segments()[0].counts()
    );

    for (release, previous) in [("base1", None), ("base2", None), ("delta2", Some(&ledger1))] {
        let plan = if release == "base1" { &p1 } else { &p2 };
        let report = machine.verify(plan, release, previous);
        for gate in &report.gates {
            let sized = release == "delta2" && gate.gate == "G7";
            assert!(
                gate.passed() || sized,
                "{release} {}: {}",
                gate.gate,
                gate.detail
            );
        }
        assert_eq!(report.gates.len(), 6);
    }
}

/// Assembling twice gives the same bytes: the segment, the package, the manifest, the
/// ledger.
#[test]
fn assembly_is_deterministic() {
    let machine = Machine::new("assemble_twice");
    let p1 = machine.plan("p1", 1, &v1(), None);
    let one = machine.assemble(&p1, PackageKind::Base, None, NEW, "one");
    let two = machine.assemble(&p1, PackageKind::Base, None, NEW, "two");
    assert_eq!(one.manifest, two.manifest);
    assert_eq!(one.manifest_sha256, two.manifest_sha256);
    for name in std::fs::read_dir(&one.out_dir).unwrap() {
        let name = name.unwrap().file_name();
        assert_eq!(
            std::fs::read(one.out_dir.join(&name)).unwrap(),
            std::fs::read(two.out_dir.join(&name)).unwrap(),
            "{name:?}"
        );
    }
}

/// A release's segment id, and every file assembly writes for it with its SHA-256.
type Assembled = (&'static str, [(&'static str, &'static str); 7]);

/// What bc4c854 assembled from [`v1`] as a base, and from [`v2`] as a delta on it.
const BC4C854_BASE: Assembled = (
    "7b771ad67ebad7eb17cc7b56b4caa32d",
    [
        (
            "ledger-v1.keys",
            "b027fcfc70d4bc88593ed5ba42c4c94fee4c87eb907ff19b73c4b21900a322cb",
        ),
        (
            "ledger-v1.manifest.json",
            "f0a2eca82de1fadb5daba2425b323af70f1edce71b5ded9794b6d8a962645071",
        ),
        (
            "manifest.json",
            "ed8e7cec23717a78ac7b89fd26f8197f89a97f589ce60750e8600f3a5a89bc2f",
        ),
        (
            "pairs-v1.bin",
            "059dfa5b51b0d2d89aaf2d0e3d0f0be41a4fbddf549f779f8e4d4b2f34e3c199",
        ),
        (
            "payloads.json",
            "8270a9cc329904ac3f6a294bbc9cdfed35eb07bc481581931679c02ee69573b5",
        ),
        (
            "release.json",
            "6c6ee9007b4cc1a60bcdd313ac72d8b834c59676e1fec1c6b73ce39ff1b04a22",
        ),
        (
            "segment.oxv",
            "52cc9ed4cbbd2604c7c363e2917a97d8846561b35d93694c9ff20abfdb59999c",
        ),
    ],
);
const BC4C854_DELTA: Assembled = (
    "d6f92436ce0d73e54cd11882f857072b",
    [
        (
            "ledger-v2.keys",
            "30f923e6e514e09d0867bd59968ec877624607a289ada06978c63a057b01da2d",
        ),
        (
            "ledger-v2.manifest.json",
            "4d90e5a4a5d201bd67ee5a2a9d521179e2f17b35ebfc5de0762789f826fe55ae",
        ),
        (
            "manifest.json",
            "493e77609c85cebd9e529d29e7db9db585d94b2bcb3b055f7567d5cf1ec3b5b1",
        ),
        (
            "pairs-v2.bin",
            "885c640eb222b3e2de481c09cf8caa3c7921df9e8960caf29798809557aac8f7",
        ),
        (
            "payloads.json",
            "0217cefa78a539abbb819d5daf41e92b92b3c50aed7286b54cf51b747cd6dc9a",
        ),
        (
            "release.json",
            "30a6709b6bfabd69578396c3c7bb41f929fb3e72afda8518f8504090e53935d5",
        ),
        (
            "segment.oxv",
            "1a6eae0b0b557526a35d9afafa7c03be3983f4c5a7646650ee380a38810feea2",
        ),
    ],
);

/// What assembly writes is what it wrote at bc4c854, which assembled the published v30 and
/// which the library's build still runs: every file of a base and of a delta, byte for byte,
/// and the segment ids they install under. And this revision's installer takes them and
/// opens the set they make.
#[test]
fn a_release_is_assembled_into_the_bytes_bc4c854_assembled() {
    use sha2::{Digest, Sha256};
    let machine = Machine::new("assemble_bc4c854");
    let p1 = machine.plan("p1", 1, &v1(), None);
    let base = machine.assemble(&p1, PackageKind::Base, None, NEW, "base1");
    let ledger1 = Ledger::open(&base.out_dir, Some(1)).unwrap();
    let p2 = machine.plan("p2", 2, &v2(), Some(&ledger1));
    let delta = machine.assemble(&p2, PackageKind::Delta, Some(&ledger1), NEW, "delta2");

    // File by file, the bytes bc4c854 wrote.
    for (report, (id, files)) in [(&base, BC4C854_BASE), (&delta, BC4C854_DELTA)] {
        let kind = report.manifest.kind;
        assert_eq!(report.manifest.segment_id, id, "{kind}");
        let mut written: Vec<String> = std::fs::read_dir(&report.out_dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        written.sort();
        assert_eq!(written, files.map(|(name, _)| name), "{kind}");
        for (name, sha256) in files {
            let bytes = std::fs::read(report.out_dir.join(name)).unwrap();
            assert_eq!(
                format!("{:x}", Sha256::digest(&bytes)),
                sha256,
                "{kind} {name}"
            );
        }
    }

    let set = simulate_device(
        &machine.dir.join("device"),
        &[&base.out_dir, &delta.out_dir],
    )
    .unwrap();
    assert_eq!(set.generation(), 2);
    let ids: Vec<&str> = set
        .info()
        .segments
        .iter()
        .map(|segment| segment.id.as_str())
        .collect();
    assert_eq!(ids, [BC4C854_BASE.0, BC4C854_DELTA.0]);
    assert!(coverage(&set, &p2).complete());
}

/// A delta that ships no vector — a version that only dropped texts, or only copied texts it
/// held into another book — names no worker, since none embedded anything, and installs like
/// any delta: the set opens on it at its version, it reaches every record of the version, and
/// a dropped text is gone. A segment that ships vectors and names no worker is still
/// refused.
#[test]
fn a_delta_that_ships_no_vector_installs() {
    use crate::semantic::oxv::scan::ScanRequest;
    use crate::semantic::segment_set::{install_package, InstallExpectation, InstallSource};
    use crate::semantic::versioning::EmbeddingWorker;
    use std::collections::BTreeSet;

    // Book C dropped, so texts 8 and 11 leave the library; or texts 5 and 3 copied into D.
    let dropped: Vec<(&str, &[usize])> = vec![(A, &[1, 2, 3, 2, 4]), (B, &[5, 1, 6, 7])];
    let copied: Vec<(&str, &[usize])> = vec![
        (A, &[1, 2, 3, 2, 4]),
        (B, &[5, 1, 6, 7]),
        (C, &[8, 11]),
        (D, &[5, 3]),
    ];
    for (what, next, tombstones, foreign) in [("dropped", dropped, 2, 0), ("copied", copied, 0, 2)]
    {
        let machine = Machine::new(&format!("no_vector_{what}"));
        let p1 = machine.plan("p1", 1, &v1(), None);
        let base = machine.assemble(&p1, PackageKind::Base, None, NEW, "base1");
        let ledger1 = Ledger::open(&base.out_dir, Some(1)).unwrap();
        let p2 = machine.plan("p2", 2, &next, Some(&ledger1));
        assert_eq!(p2.manifest.counts.to_embed, 0, "{what}");
        let delta = machine.assemble(&p2, PackageKind::Delta, Some(&ledger1), NEW, "delta2");
        let counts = delta.manifest.counts;
        assert_eq!(
            (counts.slots, counts.tombstones, counts.foreign),
            (0, tombstones, foreign),
            "{what}"
        );
        let no_worker = EmbeddingWorker {
            backend: String::new(),
            device: String::new(),
        };
        assert_eq!(delta.manifest.provenance.worker, no_worker, "{what}");

        let device = machine.dir.join("device");
        let set = simulate_device(&device, &[&base.out_dir, &delta.out_dir])
            .unwrap_or_else(|error| panic!("{what}: a delta with no vector must install: {error}"));
        assert_eq!(
            (set.generation(), set.info().library_version),
            (2, 2),
            "{what}"
        );
        assert!(coverage(&set, &p2).complete(), "{what}");
        let mut query = vec![0f32; set.codec().dim()];
        query[0] = 1.0;
        let reached: BTreeSet<ChunkKey> = set
            .scan(
                &query,
                &ScanRequest {
                    top_k: 1000,
                    books: None,
                    threads: 1,
                    window_penalty: 0.0,
                },
                &CancellationToken::new(),
            )
            .unwrap()
            .into_iter()
            .map(|hit| hit.key)
            .collect();
        let held: BTreeSet<ChunkKey> = p2.records.iter().map(|record| record.key()).collect();
        assert_eq!(
            reached, held,
            "{what}: the version's texts, and no dropped one"
        );
        drop(set);

        // The base ships vectors: without a worker, it is refused.
        let json = std::fs::read_to_string(base.out_dir.join(RELEASE_FILE)).unwrap();
        let mut manifest: crate::semantic::segment_set::ReleaseManifest =
            serde_json::from_str(&json).unwrap();
        manifest.provenance.worker = no_worker.clone();
        manifest.package_digest = manifest.package().digest();
        let refused = install_package(
            &machine.dir.join("refused"),
            &InstallSource {
                segment: &base.out_dir.join(SEGMENT_FILE),
                manifest_json: &manifest.to_json(),
            },
            &InstallExpectation {
                identity: manifest.identity.clone(),
                published_manifest_sha256: None,
            },
            &CancellationToken::new(),
        );
        match refused {
            Err(crate::errors::SemanticSearchError::Artifact(
                crate::errors::ArtifactError::ManifestDisagreesWithPayload { reason },
            )) => assert!(reason.contains("worker"), "{what}: {reason}"),
            other => panic!("{what}: a segment with vectors and no worker, got {other:?}"),
        }
    }
}

/// `books` books of `lines` consecutive texts from text 0, then `more`.
fn library(books: usize, lines: usize, more: &[(&str, &[usize])]) -> Vec<(String, Vec<usize>)> {
    (0..books)
        .map(|book| {
            (
                format!("otzaria/{book:02}.txt"),
                (book * lines..(book + 1) * lines).collect(),
            )
        })
        .chain(
            more.iter()
                .map(|(book, texts)| (book.to_string(), texts.to_vec())),
        )
        .collect()
}

fn borrowed(library: &[(String, Vec<usize>)]) -> Vec<(&str, &[usize])> {
    library
        .iter()
        .map(|(book, texts)| (book.as_str(), texts.as_slice()))
        .collect()
}

fn g5_of(report: &GateReport) -> &Gate {
    report.gates.iter().find(|gate| gate.gate == "G5").unwrap()
}

/// A delta of deletions and/or reuse passes every gate, G5 as not applicable; a delta with
/// a new vector and the base are measured as before.
#[test]
fn a_delta_that_ships_no_vector_passes_the_gates() {
    // The base is large enough for G7 to pass a small delta.
    let c: &[usize] = &[600, 601, 602, 603];
    let d: &[usize] = &[5, 305];
    let v1 = library(2, 300, &[(C, c)]);
    let deletions = library(2, 300, &[]);
    let reuse = library(2, 300, &[(C, c), (D, d)]);
    let both = library(2, 300, &[(D, d)]);
    let new = library(2, 300, &[(D, &[5, 305, 700])]);
    let dim = EpochChoice::New(CodecSpec::I8SymDim { clip_q: 1.0 });
    for (name, epoch) in [("vec", NEW), ("dim", dim)] {
        let machine = Machine::new(&format!("no_vector_gates_{name}"));
        let p1 = machine.plan("p1", 1, &borrowed(&v1), None);
        let base = machine.assemble(&p1, PackageKind::Base, None, epoch, "base1");
        let ledger1 = Ledger::open(&base.out_dir, Some(1)).unwrap();

        let report = machine.verify(&p1, "base1", None);
        assert!(report.passed(), "{name} base: {:?}", report.gates);
        assert!(
            report
                .gates
                .iter()
                .all(|gate| gate.status == GateStatus::Passed),
            "{name} base: {:?}",
            report.gates
        );
        let g5 = g5_of(&report);
        assert!(
            g5.detail
                .starts_with("604 slot(s) encode their vectors; on 604 sampled, cosine mean 0.99"),
            "{name} base: {}",
            g5.detail
        );
        let json = serde_json::to_value(&report).unwrap();
        for gate in json["gates"].as_array().unwrap() {
            let mut fields: Vec<&str> = gate
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            fields.sort_unstable();
            assert_eq!(
                fields,
                ["detail", "gate", "passed", "status"],
                "{name} base"
            );
            assert_eq!(
                (&gate["passed"], &gate["status"]),
                (&true.into(), &"passed".into())
            );
        }

        for (what, next, slots, tombstones, foreign) in [
            ("deletions", &deletions, 0, 4, 0),
            ("reuse", &reuse, 0, 0, 2),
            ("deletions and reuse", &both, 0, 4, 2),
            ("a new text", &new, 1, 4, 2),
        ] {
            let out = format!("delta-{}", what.replace(' ', "-"));
            let p2 = machine.plan(&format!("p2-{out}"), 2, &borrowed(next), Some(&ledger1));
            assert_eq!(p2.manifest.counts.to_embed, slots, "{name} {what}");
            let delta = machine.assemble(&p2, PackageKind::Delta, Some(&ledger1), NEW, &out);
            let counts = delta.manifest.counts;
            assert_eq!(
                (counts.slots, counts.tombstones, counts.foreign),
                (slots, tombstones, foreign),
                "{name} {what}"
            );
            let report = machine.verify(&p2, &out, Some(&ledger1));
            assert_eq!(report.gates.len(), 6);
            for gate in &report.gates {
                assert!(
                    gate.passed(),
                    "{name} {what}: {} failed: {}",
                    gate.gate,
                    gate.detail
                );
            }
            assert!(report.passed(), "{name} {what}");
            let g5 = g5_of(&report);
            if slots == 0 {
                assert_eq!(g5.status, GateStatus::NotApplicable, "{name} {what}");
                assert_eq!(
                    g5.detail,
                    format!(
                        "not applicable: the delta ships no vector, only {tombstones} \
                         tombstone(s) and {foreign} foreign record(s), so there is no new \
                         vector to compare with its original"
                    ),
                    "{name} {what}"
                );
                let json = serde_json::to_value(g5).unwrap();
                assert_eq!(
                    (&json["passed"], &json["status"]),
                    (&true.into(), &"notApplicable".into())
                );
                for gate in report.gates.iter().filter(|gate| gate.gate != "G5") {
                    assert_eq!(gate.status, GateStatus::Passed, "{name} {what}");
                }
                if name == "dim" {
                    let g1 = &report.gates[0];
                    assert!(
                        g1.detail
                            .ends_with("no component to clip: the segment ships no vector"),
                        "{}",
                        g1.detail
                    );
                }
            } else {
                assert_eq!(g5.status, GateStatus::Passed, "{name} {what}");
                assert!(
                    g5.detail.starts_with(
                        "1 slot(s) encode their vectors; on 1 sampled, cosine mean 0.99"
                    ),
                    "{name} {what}: {}",
                    g5.detail
                );
            }
        }
    }
}

/// Nothing to measure where something should be fails, with no number made up.
#[test]
fn a_gate_with_nothing_to_measure_fails_unless_it_does_not_apply() {
    let machine = Machine::new("nothing_to_measure");
    let p1 = machine.plan("p1", 1, &v1(), None);
    let base = machine.assemble(&p1, PackageKind::Base, None, NEW, "base1");
    let ledger1 = Ledger::open(&base.out_dir, Some(1)).unwrap();
    let p2 = machine.plan("p2", 2, &v2(), Some(&ledger1));
    machine.assemble(&p2, PackageKind::Delta, Some(&ledger1), NEW, "delta2");

    // A warehouse without the delta's two new vectors: no cosine is sampled.
    let empty = machine.dir.join("empty-warehouse");
    Warehouse::create(
        &empty,
        WarehouseIdentity::of(&machine.model, &machine.package),
    )
    .unwrap();
    let report = verify_release(&VerifyRequest {
        release_dir: &machine.dir.join("delta2"),
        plan: &p2,
        warehouse: &Warehouse::open(&empty).unwrap(),
        previous: Some(&ledger1),
        scratch_dir: machine.dir.join("delta2-empty"),
        samples: G5_SAMPLES,
    })
    .unwrap();
    let g5 = g5_of(&report);
    assert_eq!((g5.passed(), g5.status), (false, GateStatus::Failed));
    assert_eq!(
        g5.detail,
        "2 slot(s) have no vector in the warehouse; no vector of the 2 slot(s) was sampled: \
         the cosines could not be measured"
    );
    assert!(!report.passed());

    let zero = machine.dir.join("zero-base");
    std::fs::create_dir(&zero).unwrap();
    for name in ["ledger-v1.keys", "pairs-v1.bin"] {
        std::fs::copy(base.out_dir.join(name), zero.join(name)).unwrap();
    }
    let manifest = base.out_dir.join("ledger-v1.manifest.json");
    let mut json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(manifest).unwrap()).unwrap();
    json["base"]["size"] = 0.into();
    std::fs::write(
        zero.join("ledger-v1.manifest.json"),
        serde_json::to_vec(&json).unwrap(),
    )
    .unwrap();
    let zero = Ledger::open(&zero, Some(1)).unwrap();
    assert_eq!(zero.manifest.base.size, 0);
    let report = machine.verify(&p2, "delta2", Some(&zero));
    let (g7, g10) = (&report.gates[2], &report.gates[5]);
    assert_eq!((g7.gate, g7.status), ("G7", GateStatus::Failed));
    assert_eq!(
        g7.detail,
        "the ledger records the v1 base as 0 bytes: the delta's size could not be checked \
         against it"
    );
    assert_eq!((g10.gate, g10.status), ("G10", GateStatus::Passed));
    assert_eq!(
        g10.detail,
        "the ledger records a base of 0 bytes: growth unknown"
    );
    assert!(!report.passed());
}

/// `i8-sym-dim` is calibrated on the slots' vectors exactly as the in-memory calibration
/// takes it, and G1 holds its clip rate to 1e-4.
#[test]
fn i8_sym_dim_calibration_is_exact_and_its_clip_rate_is_gated() {
    let machine = Machine::new("assemble_calibrate");
    let p1 = machine.plan("p1", 1, &v1(), None);
    let warehouse = Warehouse::open(&machine.warehouse).unwrap();
    let records: Vec<u64> = (0..warehouse.len()).collect();
    let mut vectors = Vec::new();
    for record in &records {
        let mut vector = vec![0f32; warehouse.dim()];
        warehouse.vector(*record, &mut vector);
        vectors.push(vector);
    }
    let refs: Vec<&[f32]> = vectors.iter().map(Vec::as_slice).collect();
    for clip_q in [0.5, 0.9, 1.0] {
        assert_eq!(
            super::assemble::calibrate_i8_sym_dim(&warehouse, &records, clip_q).unwrap(),
            Codec::calibrate_i8_sym_dim(&refs, clip_q).unwrap()
        );
    }

    for (clip_q, passes) in [(1.0, true), (0.5, false)] {
        let out = format!("dim-{clip_q}");
        let epoch = EpochChoice::New(CodecSpec::I8SymDim { clip_q });
        let report = machine.assemble(&p1, PackageKind::Base, None, epoch, &out);
        assert_eq!(
            report.manifest.identity.store.vector_precision,
            "i8-sym-dim"
        );
        assert_eq!(report.clipped_components == 0, passes);
        let g1 = machine.verify(&p1, &out, None).gates.remove(0);
        assert_eq!((g1.gate, g1.passed()), ("G1", passes), "{}", g1.detail);
    }
}

/// A delta needs the ledger it was planned against, in its epoch, with every vector it
/// ships in the warehouse.
#[test]
fn a_delta_is_refused_off_its_chain() {
    let machine = Machine::new("assemble_refused");
    let p1 = machine.plan("p1", 1, &v1(), None);
    let base1 = machine.assemble(&p1, PackageKind::Base, None, NEW, "base1");
    let ledger1 = Ledger::open(&base1.out_dir, Some(1)).unwrap();
    let p2 = machine.plan("p2", 2, &v2(), Some(&ledger1));
    let warehouse = Warehouse::open(&machine.warehouse).unwrap();
    let request = |plan, kind, previous| AssembleRequest {
        plan,
        warehouse: &warehouse,
        kind,
        previous,
        epoch: NEW,
        out_dir: machine.dir.join("refused"),
        created_at: CREATED.to_string(),
        built_by: None,
        vector_encoding: None,
        alias_threshold: None,
    };
    // No ledger; a ledger the plan was not split against; a compacted segment.
    assert!(assemble(&request(&p2, PackageKind::Delta, None)).is_err());
    assert!(assemble(&request(&p1, PackageKind::Delta, Some(&ledger1))).is_err());
    assert!(assemble(&request(&p2, PackageKind::Compacted, None)).is_err());
    // A delta keeps its chain's epoch, whatever it is asked for.
    let f32_base = machine.assemble(
        &p1,
        PackageKind::Base,
        None,
        EpochChoice::New(CodecSpec::F32),
        "f32",
    );
    let f32_ledger = Ledger::open(&f32_base.out_dir, Some(1)).unwrap();
    let f32_delta = assemble(&request(&p2, PackageKind::Delta, Some(&f32_ledger))).unwrap();
    assert_eq!(f32_delta.manifest.identity.store.vector_precision, "f32");
    assert_eq!(
        f32_delta.manifest.codec_params_sha256,
        f32_base.manifest.codec_params_sha256
    );
    // A vector the warehouse lacks.
    let empty = machine.dir.join("empty-warehouse");
    Warehouse::create(
        &empty,
        WarehouseIdentity::of(&machine.model, &machine.package),
    )
    .unwrap();
    let empty = Warehouse::open(&empty).unwrap();
    let error = assemble(&AssembleRequest {
        warehouse: &empty,
        ..request(&p1, PackageKind::Base, None)
    })
    .unwrap_err()
    .to_string();
    assert!(error.contains("no vector for 9 key(s)"), "{error}");
}

/// A release whose segment changed after assembly fails G9 and G8 — and the files a
/// client downloads are listed in the patch-entry shape.
#[test]
fn a_changed_release_fails_its_gates_and_files_are_listed() {
    let machine = Machine::new("assemble_tampered");
    let p1 = machine.plan("p1", 1, &v1(), None);
    let base = machine.assemble(&p1, PackageKind::Base, None, NEW, "base1");
    assert!(machine.verify(&p1, "base1", None).passed());

    let part = machine.dir.join("x.oxv.zst");
    std::fs::write(&part, b"compressed").unwrap();
    let (manifest, digest) = release_with_files(
        &base.out_dir.join(RELEASE_FILE),
        &[part],
        "zstd",
        &machine.dir.join("x.manifest.json"),
    )
    .unwrap();
    assert_eq!(manifest.files.len(), 1);
    assert_eq!(
        manifest.files[0].uncompressed_sha256,
        manifest.segment.sha256
    );
    assert_eq!(manifest.files[0].size, 10);
    assert_eq!(manifest.package_digest, base.manifest.package_digest);
    assert_ne!(digest, base.manifest_sha256);
    assert!(asset_stem(&manifest).ends_with("-v1-base"));

    let segment = base.out_dir.join(SEGMENT_FILE);
    let codes = Segment::open(&segment).unwrap().vector(3).to_vec();
    let mut bytes = std::fs::read(&segment).unwrap();
    let at = bytes.windows(codes.len()).position(|w| w == codes).unwrap();
    bytes[at] ^= 1;
    std::fs::write(&segment, bytes).unwrap();
    let report = machine.verify(&p1, "base1", None);
    let failed: Vec<&str> = report
        .gates
        .iter()
        .filter(|gate| !gate.passed())
        .map(|gate| gate.gate)
        .collect();
    assert_eq!(failed, ["G5", "G8", "G9"]);
}

/// The exact reference ranks a key's own vector first.
#[test]
fn the_exact_reference_finds_a_vector_itself() {
    let machine = Machine::new("assemble_exact");
    let p1 = machine.plan("p1", 1, &v1(), None);
    let base = machine.assemble(&p1, PackageKind::Base, None, NEW, "base1");
    let set = simulate_device(&machine.dir.join("device"), &[&base.out_dir]).unwrap();
    let warehouse = Warehouse::open(&machine.warehouse).unwrap();
    let exact = ExactReference::new(&set, &warehouse).unwrap();
    assert_eq!(exact.len(), 9);
    let sha = super::files::sha256(text(6).as_bytes());
    let mut query = vec![0f32; warehouse.dim()];
    warehouse.vector(warehouse.find(&sha).unwrap(), &mut query);
    let top = exact.top_k(&query, 3, 2);
    for threads in [0, 1, 2, 16] {
        for k in [0, 1, 3, 50] {
            let reverse: Vec<f32> = query.iter().map(|x| -*x).collect();
            let zero = vec![0.0; query.len()];
            let qs = [query.as_slice(), reverse.as_slice(), zero.as_slice()];
            let batch = exact.top_k_many(&qs, k, threads);
            for (q, result) in qs.iter().zip(batch) {
                assert_eq!(result, exact.top_k(q, k, threads));
            }
        }
    }
    assert!(exact.top_k_many(&[], 3, 2).is_empty());
    assert_eq!(top.len(), 3);
    assert_eq!(top[0].0 .0[..], sha[..16]);
    assert!((top[0].1 - 1.0).abs() < 1e-5 && top[1].1 <= top[0].1);
    let keys: Vec<ChunkKey> = top.iter().map(|(key, _)| *key).collect();
    assert_eq!(recall(&keys[..1], &keys), 1.0 / 3.0);
}

/// A vector bit flipped after a base was assembled: assembly, the gates and G6's exact
/// reference refuse the warehouse, naming the batch.
#[test]
fn a_corrupt_warehouse_fails_assembly_the_gates_and_the_exact_reference() {
    let machine = Machine::new("assemble_corrupt_warehouse");
    let p1 = machine.plan("p1", 1, &v1(), None);
    let base = machine.assemble(&p1, PackageKind::Base, None, NEW, "base1");
    let set = simulate_device(&machine.dir.join("device"), &[&base.out_dir]).unwrap();
    let vectors = machine.warehouse.join("vectors.f32");
    let mut bytes = std::fs::read(&vectors).unwrap();
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x40;
    std::fs::write(&vectors, bytes).unwrap();

    let warehouse = Warehouse::open(&machine.warehouse).unwrap();
    let assembled = assemble(&AssembleRequest {
        plan: &p1,
        warehouse: &warehouse,
        kind: PackageKind::Base,
        previous: None,
        epoch: NEW,
        out_dir: machine.dir.join("again"),
        created_at: CREATED.to_string(),
        built_by: None,
        vector_encoding: None,
        alias_threshold: None,
    })
    .err()
    .unwrap();
    let verified = verify_release(&VerifyRequest {
        release_dir: &base.out_dir,
        plan: &p1,
        warehouse: &warehouse,
        previous: None,
        scratch_dir: machine.dir.join("base1-again"),
        samples: G5_SAMPLES,
    })
    .err()
    .unwrap();
    let exact = ExactReference::new(&set, &warehouse).err().unwrap();
    for error in [assembled, verified, exact] {
        let error = error.to_string();
        assert!(
            error.contains("batch 0 (records 0..9") && error.contains("vectors.f32 hashes to"),
            "{error}"
        );
    }
    assert!(!machine.dir.join("again").exists());
}

/// Package metadata can change without changing any vector or batch digest. Consumers
/// must compare it with the plan and installed release, including an allowed alternative
/// export of the same family: that export is suitable for queries, not this reference.
#[test]
fn warehouse_metadata_is_checked_against_independent_plan_and_set_identities() {
    let machine = Machine::new("assemble_warehouse_metadata");
    let alternative = machine.model.query_packages[0].clone();
    let plan = machine.plan("p1", 1, &v1(), None);
    let base = machine.assemble(&plan, PackageKind::Base, None, NEW, "base1");
    let set = simulate_device(&machine.dir.join("device"), &[&base.out_dir]).unwrap();
    let path = machine.warehouse.join("warehouse.json");
    let original: super::warehouse::WarehouseManifest = super::files::read_json(&path).unwrap();
    for change in [
        "checksum",
        "quantization",
        "allowed export",
        "family",
        "tokenizer",
    ] {
        let mut manifest = original.clone();
        let expected_error = match change {
            "checksum" => {
                let first = manifest.identity.passage_package.checksum.as_bytes()[0];
                manifest
                    .identity
                    .passage_package
                    .checksum
                    .replace_range(..1, if first == b'0' { "1" } else { "0" });
                "not one of the family's"
            }
            "quantization" => {
                manifest.identity.passage_package.quantization = "gp32".to_string();
                "not one of the family's"
            }
            "allowed export" => {
                manifest.identity.passage_package = alternative.clone();
                "passage package does not match"
            }
            "family" => {
                manifest.identity.family_id.push_str("-other");
                "vector identity does not match"
            }
            "tokenizer" => {
                manifest.identity.tokenizer_checksum = "b".repeat(64);
                "vector identity does not match"
            }
            _ => unreachable!(),
        };
        super::files::write_json(&path, &manifest).unwrap();
        let warehouse = Warehouse::open(&machine.warehouse).unwrap();
        // Standalone byte integrity cannot establish which export produced the vectors.
        warehouse.verify().unwrap();
        let assembled = assemble(&AssembleRequest {
            plan: &plan,
            warehouse: &warehouse,
            kind: PackageKind::Base,
            previous: None,
            epoch: NEW,
            out_dir: machine.dir.join("refused"),
            created_at: CREATED.to_string(),
            built_by: None,
            vector_encoding: None,
            alias_threshold: None,
        })
        .err()
        .unwrap();
        let verified = verify_release(&VerifyRequest {
            release_dir: &base.out_dir,
            plan: &plan,
            warehouse: &warehouse,
            previous: None,
            scratch_dir: machine.dir.join("base1-again"),
            samples: G5_SAMPLES,
        })
        .err()
        .unwrap();
        let exact = ExactReference::new(&set, &warehouse).err().unwrap();
        for error in [assembled, verified, exact] {
            assert!(
                error.to_string().contains(expected_error),
                "{change}: {error}"
            );
        }
        assert!(!machine.dir.join("refused").exists());
    }
    super::files::write_json(&path, &original).unwrap();
    let warehouse = Warehouse::open(&machine.warehouse).unwrap();
    ExactReference::new(&set, &warehouse).unwrap();
    assert!(machine.verify(&plan, "base1", None).passed());
}

/// The pipeline package declaration must still be the file hashed by the plan, even
/// when its edited package is another member of the same family.
#[test]
fn assembly_checks_the_embed_manifest_digest_before_using_its_package() {
    let machine = Machine::new("assemble_embed_manifest_digest");
    let alternative = machine.model.query_packages[0].clone();
    let plan = machine.plan("p1", 1, &v1(), None);
    let mut embed = super::plan::EmbedManifest::read(&plan.dir).unwrap();
    embed.passage_package = alternative;
    super::files::write_json(&plan.dir.join(super::plan::EMBED_MANIFEST_FILE), &embed).unwrap();
    let warehouse = Warehouse::open(&machine.warehouse).unwrap();
    let error = assemble(&AssembleRequest {
        plan: &plan,
        warehouse: &warehouse,
        kind: PackageKind::Base,
        previous: None,
        epoch: NEW,
        out_dir: machine.dir.join("refused"),
        created_at: CREATED.to_string(),
        built_by: None,
        vector_encoding: None,
        alias_threshold: None,
    })
    .err()
    .unwrap();
    assert!(error.to_string().contains("embed-manifest.json"), "{error}");
    assert!(!machine.dir.join("refused").exists());
}

/// Assembly's heap grows with the slots it ships, by much less than a vector each: the
/// vectors stream from the mapped warehouse.
#[test]
fn assembly_memory_is_bounded() {
    let machine = Machine::new("assemble_memory");
    let library = |lines: usize| -> Vec<(String, Vec<usize>)> {
        (0..lines / 500)
            .map(|book| {
                (
                    format!("otzaria/{book:04}.txt"),
                    (book * 500..(book + 1) * 500).collect(),
                )
            })
            .collect()
    };
    let mut peaks = Vec::new();
    for (version, lines) in [(1, 10_000), (2, 30_000)] {
        let books = library(lines);
        let books: Vec<(&str, &[usize])> = books
            .iter()
            .map(|(name, texts)| (name.as_str(), texts.as_slice()))
            .collect();
        let plan = machine.plan(&format!("p{version}"), version, &books, None);
        let held = heap::start();
        let report = machine.assemble(&plan, PackageKind::Base, None, NEW, &format!("b{version}"));
        peaks.push((heap::peak() - held) as f64);
        assert_eq!(report.manifest.counts.slots as usize, lines);
    }
    let per_slot = (peaks[1] - peaks[0]) / 20_000.0;
    let vector = (Warehouse::open(&machine.warehouse).unwrap().dim() * 4) as f64;
    assert!(
        per_slot < 200.0 && per_slot < vector,
        "{per_slot:.0} bytes a slot, peaks {peaks:?}"
    );
}

impl Machine {
    fn custom_plan(
        &self,
        name: &str,
        version: u32,
        lines: &[(u64, &str, &str)],
        previous: Option<&Ledger>,
    ) -> Plan {
        let out = self.dir.join(name);
        {
            let warehouse = Warehouse::open(&self.warehouse).unwrap();
            plan_from_corpus(
                &corpus(self.dir.path(), name, version, lines),
                PlanRequest {
                    out_dir: out.clone(),
                    model: self.model.clone(),
                    chunking: self.chunking.clone(),
                    passage_package: self.package.clone(),
                    previous,
                    warehouse: Some(&warehouse),
                    created_at: CREATED.to_string(),
                },
            )
            .unwrap();
        }
        let shard = raw_shard(&out, &self.dir.join(&format!("{name}-shard")));
        Warehouse::open_for_append(&self.warehouse)
            .unwrap()
            .add_shards(
                Some(&out),
                &[shard],
                &ShardPolicy {
                    allow_non_semantic: true,
                },
                CREATED.to_string(),
            )
            .unwrap();
        Plan::open(&out).unwrap()
    }
}

#[test]
fn mixed_anchor_and_inner_window_survive_compaction_with_their_own_roles() {
    let cfg: ChunkerConfig = serde_json::from_str(include_str!(
        "../../config/models/meivin-round2-windows-onnx/chunking.json"
    ))
    .unwrap();
    let mut machine = Machine::chunked("mixed_occurrences", cfg);
    machine.model.embedding_text_version = 2;
    std::fs::remove_dir_all(&machine.warehouse).unwrap();
    Warehouse::create(
        &machine.warehouse,
        WarehouseIdentity::of(&machine.model, &machine.package),
    )
    .unwrap();
    let long = (0..800)
        .map(|n| format!("מילה{n:04}"))
        .collect::<Vec<_>>()
        .join(" ");
    let windows = crate::semantic::chunker::Chunker::new(machine.chunking.clone())
        .unwrap()
        .embedded_windows(
            &[crate::semantic::chunk_key::LineRef {
                text: &long,
                section: 1,
            }],
            0,
        );
    let tail = windows[1].text.strip_prefix("[PASSAGE] ").unwrap();
    let key = ChunkKey::of(&windows[1].text);
    let plan = machine.custom_plan("p1", 1, &[(1, A, &long), (2, B, tail)], None);
    let base = machine.assemble(&plan, PackageKind::Base, None, NEW, "base");
    let device = machine.dir.join("device");
    let set = simulate_device(&device, &[&base.out_dir]).unwrap();
    let mut records = Vec::new();
    set.book_occurrences(A, &mut records);
    let inner = records
        .iter()
        .find(|(candidate, _)| *candidate == key)
        .unwrap()
        .1
        .clone();
    assert_eq!(inner.window, 1);
    assert_ne!(inner.anchor, Some(key));
    set.book_occurrences(B, &mut records);
    assert!(records.iter().any(|(candidate, record)| *candidate == key
        && record.window == 0
        && record.anchor == Some(key)));
    assert!(coverage(&set, &plan).complete());
    drop(set);
    compact(
        &device,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&Live::of(&plan)),
        &CancellationToken::new(),
    )
    .unwrap();
    let set = SegmentSet::open(&device).unwrap();
    assert!(coverage(&set, &plan).complete());
    set.book_occurrences(A, &mut records);
    assert!(records
        .iter()
        .any(|(candidate, record)| *candidate == key && *record == inner));
}

#[test]
fn delta_snapshots_replace_roles_hints_and_removed_books_without_reembedding() {
    let machine = Machine::chunked(
        "occurrence_transition",
        ChunkerConfig {
            min_meaningful_chars: 1,
            ..windows_chunking()
        },
    );
    let long = "abcdefghijklmnopqrst uvwxyz ABCDEFGHIJKLMNOP QRSTUVWXYZ";
    let windows = crate::semantic::chunker::Chunker::new(machine.chunking.clone())
        .unwrap()
        .embedded_windows(
            &[crate::semantic::chunk_key::LineRef {
                text: long,
                section: 1,
            }],
            0,
        );
    let tail = windows[1].text.as_str();
    let key = ChunkKey::of(tail);
    let p1 = machine.custom_plan("p1", 1, &[(1, B, tail)], None);
    let base = machine.assemble(&p1, PackageKind::Base, None, NEW, "base");
    let ledger = Ledger::open(&base.out_dir, Some(1)).unwrap();
    assert!(ledger.manifest.occurrences.is_some());
    let p2 = machine.custom_plan(
        "p2",
        2,
        &[(1, A, "new preface"), (2, A, long)],
        Some(&ledger),
    );
    let delta = machine.assemble(&p2, PackageKind::Delta, Some(&ledger), NEW, "delta");
    let direct = machine.assemble(&p2, PackageKind::Base, None, NEW, "direct");
    let chain = simulate_device(
        &machine.dir.join("device"),
        &[&base.out_dir, &delta.out_dir],
    )
    .unwrap();
    let fresh = simulate_device(&machine.dir.join("fresh"), &[&direct.out_dir]).unwrap();
    let mut chained = Vec::new();
    let mut rebuilt = Vec::new();
    for book in [A, B] {
        chain.book_occurrences(book, &mut chained);
        fresh.book_occurrences(book, &mut rebuilt);
        assert_eq!(chained, rebuilt, "book {book}");
    }
    chain.book_occurrences(A, &mut chained);
    assert!(chained
        .iter()
        .any(|(candidate, record)| *candidate == key && record.window == 1 && record.hint == 1));
    chain.book_occurrences(B, &mut chained);
    assert!(chained.is_empty());
    assert!(coverage(&chain, &p2).complete());
    let b: crate::semantic::resolve::BookSet = [B].into_iter().collect();
    let hits = chain
        .scan_with(
            &vec![1.0; chain.codec().dim()],
            &crate::semantic::oxv::scan::ScanRequest {
                top_k: 100,
                books: Some(&b),
                threads: 1,
                window_penalty: 0.04,
            },
            &[],
            &CancellationToken::new(),
        )
        .unwrap();
    assert!(
        hits.iter().all(|hit| hit.key != key),
        "removed book must not admit an old anchor occurrence"
    );
    let score_of = |set: &SegmentSet| {
        let hits = set
            .scan_with(
                &vec![1.0; set.codec().dim()],
                &crate::semantic::oxv::scan::ScanRequest {
                    top_k: 100,
                    books: None,
                    threads: 1,
                    window_penalty: 0.04,
                },
                &[],
                &CancellationToken::new(),
            )
            .unwrap();
        let hit = hits.iter().find(|hit| hit.key == key).unwrap();
        (hit.window, hit.score.to_bits())
    };
    let before_compaction = score_of(&chain);
    assert_eq!(before_compaction.0, 1);
    compact(
        &machine.dir.join("device"),
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        None,
        &CancellationToken::new(),
    )
    .unwrap();
    let compacted = SegmentSet::open(&machine.dir.join("device")).unwrap();
    assert_eq!(
        score_of(&compacted),
        before_compaction,
        "compaction must refresh a reused vector's own role for the unfiltered fast path"
    );
    let ledger2 = Ledger::open(&delta.out_dir, Some(2)).unwrap();
    let p3 = machine.custom_plan(
        "p3",
        3,
        &[(1, A, "new preface"), (2, A, long)],
        Some(&ledger2),
    );
    let unchanged = machine.assemble(&p3, PackageKind::Delta, Some(&ledger2), NEW, "unchanged");
    assert_eq!(
        Segment::open(&unchanged.out_dir.join(SEGMENT_FILE))
            .unwrap()
            .occurrences()
            .count(),
        0,
        "unchanged metadata must not inflate deltas"
    );
}

#[test]
fn distinct_parents_in_one_book_are_retained_and_reanchored_by_compaction() {
    let machine = Machine::chunked(
        "distinct_parents",
        ChunkerConfig {
            min_meaningful_chars: 1,
            ..windows_chunking()
        },
    );
    let long_a = "abcdefghijklmnopqrst uvwxyz ABCDEFGHIJKLMNOP QRSTUVWXYZ";
    let long_b = "ABCDEFGHIJKLMNOPQRST uvwxyz ABCDEFGHIJKLMNOP QRSTUVWXYZ";
    let plan = machine.custom_plan("p1", 1, &[(1, A, long_a), (2, A, long_b)], None);
    let base = machine.assemble(&plan, PackageKind::Base, None, NEW, "base");
    let device = machine.dir.join("device");
    let set = simulate_device(&device, &[&base.out_dir]).unwrap();
    let mut before = Vec::new();
    set.book_occurrences(A, &mut before);
    let shared = before
        .iter()
        .find(|(key, record)| {
            record.window > 0
                && before
                    .iter()
                    .any(|(other, r)| other == key && r.anchor != record.anchor)
        })
        .expect("fixture needs a shared window under different anchors")
        .0;
    assert_eq!(before.iter().filter(|(key, _)| *key == shared).count(), 2);
    struct Moved(Live);
    impl LiveKeySource for Moved {
        fn library_version(&self) -> u32 {
            self.0.library_version()
        }
        fn book_keys(&self, book: &str, out: &mut Vec<(u32, u64)>) -> Result<bool, ResolveError> {
            let found = self.0.book_keys(book, out)?;
            for (ordinal, _) in out {
                *ordinal += 40;
            }
            Ok(found)
        }
    }
    drop(set);
    compact(
        &device,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&Moved(Live::of(&plan))),
        &CancellationToken::new(),
    )
    .unwrap();
    let set = SegmentSet::open(&device).unwrap();
    let mut after = Vec::new();
    set.book_occurrences(A, &mut after);
    assert_eq!(after.len(), before.len());
    for ((before_key, old), (after_key, new)) in before.iter().zip(&after) {
        assert_eq!(before_key, after_key);
        assert_eq!(new.hint, old.hint + 40);
        assert_eq!(new.window, old.window);
        assert_eq!(new.anchor, old.anchor);
    }
}

fn with_source_hashes(plan: Plan, hashes: &[(&str, u64)]) -> Plan {
    use super::plan::{PlanManifest, BOOK_HASHES_FILE};
    super::files::write_json(
        &plan.dir.join(BOOK_HASHES_FILE),
        &hashes
            .iter()
            .map(|(book, hash)| (book.to_string(), *hash))
            .collect::<BTreeMap<_, _>>(),
    )
    .unwrap();
    let original = &plan.manifest;
    PlanManifest::write(
        &plan.dir,
        original.identity.clone(),
        original.library_version,
        original.library_release_tag.clone(),
        original.previous.clone(),
        original.counts,
        original.parity,
        original.created_at.clone(),
    )
    .unwrap();
    Plan::open(&plan.dir).unwrap()
}

#[test]
fn source_hash_deltas_refresh_unchanged_and_metadata_only_books_and_survive_compaction() {
    let machine = Machine::chunked("book_hash_delta", windows_chunking());
    let long = "abcdefghijklmnopqrst uvwxyz ABCDEFGHIJKLMNOP QRSTUVWXYZ";
    // A has no embedded record and lies before B in the book table.
    let p1 = with_source_hashes(
        machine.custom_plan("p1", 1, &[(1, A, "!"), (2, B, long)], None),
        &[(A, 11), (B, 22)],
    );
    let base = machine.assemble(&p1, PackageKind::Base, None, NEW, "base");
    let ledger = Ledger::open(&base.out_dir, Some(1)).unwrap();
    let p2 = with_source_hashes(
        machine.custom_plan("p2", 2, &[(1, A, "!"), (2, B, long)], Some(&ledger)),
        &[(A, 33), (B, 44)],
    );
    let delta = machine.assemble(&p2, PackageKind::Delta, Some(&ledger), NEW, "delta");
    let segment = Segment::open(&delta.out_dir.join(SEGMENT_FILE)).unwrap();
    assert_eq!(segment.slot_count(), 0);
    assert_eq!(segment.foreign_count(), 0);
    assert_eq!(segment.book_source_hash(A), Some(33));
    assert_eq!(segment.book_source_hash(B), Some(44));
    let device = machine.dir.join("device");
    let set = simulate_device(&device, &[&base.out_dir, &delta.out_dir]).unwrap();
    assert_eq!(set.book_source_hash(A), Some(33));
    assert_eq!(set.book_source_hash(B), Some(44));
    drop(set);
    compact(
        &device,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        None,
        &CancellationToken::new(),
    )
    .unwrap();
    let set = SegmentSet::open(&device).unwrap();
    assert_eq!(set.book_source_hash(A), Some(33));
    assert_eq!(set.book_source_hash(B), Some(44));
    assert!(coverage(&set, &p2).complete());
    // Hash snapshots are part of the plan's digest-bound inputs.
    std::fs::write(p2.dir.join(super::plan::BOOK_HASHES_FILE), b"{}").unwrap();
    assert!(p2.book_source_hashes().is_err());
}

#[test]
fn a_legacy_plan_ignores_a_stale_windowed_book_hash_file() {
    let machine = Machine::new("legacy_hash_ignored");
    let plan = with_source_hashes(
        machine.plan("p1", 1, &v1(), None),
        &[(A, 11), (B, 22), (C, 33)],
    );
    assert!(!plan
        .manifest
        .files
        .contains_key(super::plan::BOOK_HASHES_FILE));
    assert_eq!(plan.book_source_hashes().unwrap(), None);
}

/// `rot192-i8i4` end to end, at the stub's width: the fitted epoch is the same bytes twice
/// and round-trips through its file; the base is format 3 and passes every gate, G8 too; a
/// delta keeps the epoch from the ledger; the device set reaches the whole plan, its hits
/// carry eight-byte keys, and compacting it gives the direct base's slots, still format 3.
#[test]
fn a_rotated_release_is_format_3_end_to_end() {
    let machine = Machine::new("rotated_release");
    // Enough vectors for the rotation to span the stub's 64 dimensions.
    let v1 = library(2, 300, &[(C, &[600, 601])]);
    let v2 = library(2, 300, &[(D, &[5, 305, 700])]);
    let p1 = machine.plan("p1", 1, &borrowed(&v1), None);
    let codec = {
        let warehouse = Warehouse::open(&machine.warehouse).unwrap();
        let codec = fit_rot_i8i4(&warehouse, 1000, 48, 16).unwrap();
        let again = fit_rot_i8i4(&warehouse, 1000, 48, 16).unwrap();
        assert_eq!(codec.params(), again.params());
        codec
    };
    let file = machine.dir.join("rotation.bin");
    std::fs::write(&file, codec.params()).unwrap();
    assert_eq!(read_rotation(&file).unwrap(), codec);
    let given = EpochChoice::Given(codec.clone());

    let base1 = machine.assemble(&p1, PackageKind::Base, None, given.clone(), "base1");
    let store = &base1.manifest.identity.store;
    assert_eq!(
        (store.store_format_version, store.vector_precision.as_str()),
        (3, "rot192-i8i4")
    );
    let segment = Segment::open(&base1.out_dir.join(SEGMENT_FILE)).unwrap();
    assert_eq!((segment.format_version(), segment.key_len()), (3, 8));
    let report = machine.verify(&p1, "base1", None);
    assert!(report.passed(), "{:?}", report.gates);
    let ledger1 = Ledger::open(&base1.out_dir, Some(1)).unwrap();
    assert_eq!(ledger1.codec().unwrap(), codec);

    let p2 = machine.plan("p2", 2, &borrowed(&v2), Some(&ledger1));
    let delta = machine.assemble(
        &p2,
        PackageKind::Delta,
        Some(&ledger1),
        EpochChoice::Previous,
        "delta2",
    );
    assert_eq!(delta.manifest.identity.store.store_format_version, 3);
    let report = machine.verify(&p2, "delta2", Some(&ledger1));
    for gate in &report.gates {
        assert!(
            gate.passed() || gate.gate == "G7",
            "{}: {}",
            gate.gate,
            gate.detail
        );
    }
    let base2 = machine.assemble(&p2, PackageKind::Base, None, given, "base2");

    let work = &machine.dir;
    let device = simulate_device(&work.join("device"), &[&base1.out_dir, &delta.out_dir]).unwrap();
    assert!(coverage(&device, &p2).complete());
    let warehouse = Warehouse::open(&machine.warehouse).unwrap();
    let mut query = vec![0f32; warehouse.dim()];
    warehouse.vector(0, &mut query);
    let hits = device
        .scan(
            &query,
            &crate::semantic::oxv::scan::ScanRequest {
                top_k: 5,
                books: None,
                threads: 1,
                window_penalty: 0.0,
            },
            &CancellationToken::new(),
        )
        .unwrap();
    assert!(!hits.is_empty() && hits.iter().all(|hit| hit.key.is_narrow()));
    let reference = ExactReference::new(&device, &warehouse).unwrap();
    assert_eq!(reference.len() as u64, device.info().slots_live);
    drop(device);
    compact(
        &work.join("device"),
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&Live::of(&p2)),
        &CancellationToken::new(),
    )
    .unwrap();
    let compacted = SegmentSet::open(&work.join("device")).unwrap();
    let direct = simulate_device(&work.join("direct"), &[&base2.out_dir]).unwrap();
    assert_eq!(compacted.segments()[0].format_version(), 3);
    assert_eq!(
        contents(&compacted.segments()[0]),
        contents(&direct.segments()[0])
    );
}

/// Format 3 keeps eight bytes of a key, so two keys that share them are found, and the
/// same key twice is not a pair.
#[test]
fn keys_sharing_their_first_eight_bytes_are_found() {
    let key = |first: u8, last: u8| {
        let mut key = [0u8; 16];
        key[0] = first;
        key[15] = last;
        key
    };
    assert_eq!(
        shared_prefix(vec![key(1, 0), key(2, 0), key(1, 0)], 8),
        None
    );
    assert_eq!(
        shared_prefix(vec![key(3, 0), key(1, 9), key(2, 0), key(1, 4)], 8),
        Some((key(1, 4), key(1, 9)))
    );
    assert_eq!(shared_prefix(vec![key(1, 9), key(1, 4)], 16), None);
}

/// A recipe with windows whose cap is past every test line, so a short line's context is
/// never a prefix of its neighbour's own text.
fn alias_chunking() -> ChunkerConfig {
    ChunkerConfig {
        max_chunk_chars: 200,
        ..windows_chunking()
    }
}

/// A shard in which each short line right after a line that is not short embeds almost as
/// that line does — what sharing a vector finds — and every other text as `raw_shard`.
fn alias_shard(plan_dir: &std::path::Path, out: &std::path::Path) -> PathBuf {
    use super::plan::{PlanRecord, PlanRecords, RECORDS_FILE};
    use super::testing::{raw_shard_with, unit_vector};
    let records = PlanRecords::open(&plan_dir.join(RECORDS_FILE)).unwrap();
    let first: Vec<PlanRecord> = records.iter().filter(|record| record.window == 0).collect();
    let near: std::collections::HashMap<[u8; 32], [u8; 32]> = first
        .windows(2)
        .filter(|pair| {
            pair[1].short
                && !pair[0].short
                && pair[0].book == pair[1].book
                && pair[1].ordinal == pair[0].ordinal + 1
        })
        .map(|pair| (pair[1].sha256, pair[0].sha256))
        .collect();
    raw_shard_with(plan_dir, out, &|sha, dim| match near.get(sha) {
        Some(neighbour) => {
            let mut vector = unit_vector(neighbour, dim);
            for (value, noise) in vector.iter_mut().zip(unit_vector(sha, dim)) {
                *value += 0.002 * noise;
            }
            let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
            vector.iter().map(|x| x / norm).collect()
        }
        None => unit_vector(sha, dim),
    })
}

/// The library of the alias tests: enough lines for a rotation, and two books of short
/// lines — two that follow a line they embed almost as, one first in its book.
fn alias_library(more: &[(&'static str, Vec<String>)]) -> Vec<(&'static str, Vec<String>)> {
    let mut books: Vec<(&'static str, Vec<String>)> = vec![
        ("otzaria/00.txt", (0..300).map(text).collect()),
        ("otzaria/01.txt", (300..600).map(text).collect()),
        (
            "otzaria/a.txt",
            vec![
                text(600),
                "שורה קצרה א".to_string(),
                text(601),
                text(602),
                "שורה קצרה ב".to_string(),
            ],
        ),
        (
            "otzaria/b.txt",
            vec!["שורה קצרה ג".to_string(), text(603), text(604)],
        ),
    ];
    books.extend(more.iter().cloned());
    books
}

/// Short lines share a neighbour's vector in a format-3 release: they get no slot, an
/// alias occurrence carries them, every gate passes and reports them, a scan of the
/// neighbour's vector returns their place, a delta keeps them at its chain's threshold and
/// refuses another, compaction keeps them, and a format-2 release refuses to alias.
#[test]
fn short_lines_share_a_neighbours_vector_end_to_end() {
    use crate::semantic::oxv::occurrence::ALIAS_WINDOW;
    let machine = Machine::chunked("aliases", alias_chunking());
    let p1 = machine.plan_texts("p1", 1, &alias_library(&[]), None, alias_shard);
    let codec = {
        let warehouse = Warehouse::open(&machine.warehouse).unwrap();
        fit_rot_i8i4(&warehouse, 10_000, 48, 16).unwrap()
    };
    let request = |plan: &Plan, kind, previous, epoch, out: &str, threshold| {
        let warehouse = Warehouse::open(&machine.warehouse).unwrap();
        assemble(&AssembleRequest {
            plan,
            warehouse: &warehouse,
            kind,
            previous,
            epoch,
            out_dir: machine.dir.join(out),
            created_at: CREATED.to_string(),
            built_by: None,
            vector_encoding: None,
            alias_threshold: threshold,
        })
    };
    let given = EpochChoice::Given(codec.clone());
    let base = request(&p1, PackageKind::Base, None, given, "base1", Some(0.99)).unwrap();
    assert_eq!((base.alias_records, base.alias_keys), (2, 2));
    assert!(base.alias_min_cosine.unwrap() > 0.99);
    assert_eq!(base.ledger.alias_threshold, Some(0.99));
    let shorts: Vec<ChunkKey> = p1
        .records
        .iter()
        .filter(|record| record.short)
        .map(|record| record.key().narrowed())
        .collect();
    assert_eq!(shorts.len(), 3);

    let segment = Segment::open(&base.out_dir.join(SEGMENT_FILE)).unwrap();
    let slots: Vec<ChunkKey> = segment.keys().collect();
    let aliased: Vec<_> = segment.occurrences().filter(|row| row.is_alias()).collect();
    assert_eq!(aliased.len(), 2);
    for row in &aliased {
        assert!(
            !slots.contains(&row.anchor),
            "an alias ships no vector of its own"
        );
        assert!(slots.contains(&row.key), "it names its neighbour's");
        assert!(shorts.contains(&row.anchor));
        assert_eq!(row.window, ALIAS_WINDOW);
    }
    assert!(
        slots.contains(&shorts[2]),
        "the short line first in its book keeps its own"
    );
    drop(segment);
    let report = machine.verify(&p1, "base1", None);
    assert!(report.passed(), "{:?}", report.gates);
    let g5 = g5_of(&report);
    assert!(
        g5.detail.contains("; 2 alias(es), least cosine 0.99"),
        "{}",
        g5.detail
    );

    let device = simulate_device(&machine.dir.join("device"), &[&base.out_dir]).unwrap();
    assert!(coverage(&device, &p1).complete());
    let warehouse = Warehouse::open(&machine.warehouse).unwrap();
    let neighbour = p1
        .records
        .iter()
        .find(|record| record.key().narrowed() == aliased[0].key)
        .unwrap();
    let mut query = vec![0f32; warehouse.dim()];
    warehouse.vector(warehouse.find(&neighbour.sha256).unwrap(), &mut query);
    drop(warehouse);
    let hits = device
        .scan(
            &query,
            &crate::semantic::oxv::scan::ScanRequest {
                top_k: 1,
                books: None,
                threads: 1,
                window_penalty: 0.04,
            },
            &CancellationToken::new(),
        )
        .unwrap();
    assert_eq!(hits[0].key, aliased[0].key);
    assert_eq!(hits[0].window, 0, "the hit ranks by its own line");
    let places: Vec<(u32, u8)> = hits[0]
        .records
        .iter()
        .map(|record| (record.hint, record.window))
        .collect();
    assert_eq!(places.last(), Some(&(aliased[0].hint, ALIAS_WINDOW)));
    drop(device);

    // A delta: a new book, the aliases unchanged, at the chain's threshold.
    let ledger1 = Ledger::open(&base.out_dir, Some(1)).unwrap();
    let more = [("otzaria/c.txt", vec![text(605), "שורה קצרה ד".to_string()])];
    let p2 = machine.plan_texts("p2", 2, &alias_library(&more), Some(&ledger1), alias_shard);
    let refused = request(
        &p2,
        PackageKind::Delta,
        Some(&ledger1),
        EpochChoice::Previous,
        "refused",
        Some(0.5),
    )
    .unwrap_err();
    assert!(refused.to_string().contains("new threshold"), "{refused}");
    let delta = request(
        &p2,
        PackageKind::Delta,
        Some(&ledger1),
        EpochChoice::Previous,
        "delta2",
        None,
    )
    .unwrap();
    assert_eq!(
        (delta.alias_records, delta.ledger.alias_threshold),
        (3, Some(0.99))
    );
    let report = machine.verify(&p2, "delta2", Some(&ledger1));
    for gate in &report.gates {
        assert!(
            gate.passed() || gate.gate == "G7",
            "{}: {}",
            gate.gate,
            gate.detail
        );
    }
    let device = machine.dir.join("device2");
    let chain = simulate_device(&device, &[&base.out_dir, &delta.out_dir]).unwrap();
    assert!(coverage(&chain, &p2).complete());
    drop(chain);
    compact(
        &device,
        &CompactionPolicy {
            force: true,
            ..CompactionPolicy::default()
        },
        Some(&Live::of(&p2)),
        &CancellationToken::new(),
    )
    .unwrap();
    let compacted = SegmentSet::open(&device).unwrap();
    let rows = compacted.segments()[0]
        .occurrences()
        .filter(|row| row.is_alias())
        .count();
    assert_eq!(rows, 3);
    assert!(coverage(&compacted, &p2).complete());

    // A threshold that is not one, and a ledger rebuilt without the warehouse.
    for bad in [f32::NAN, -0.1, 1.5] {
        let given = EpochChoice::Given(codec.clone());
        let refused = request(&p1, PackageKind::Base, None, given, "bad", Some(bad)).unwrap_err();
        assert!(refused.to_string().contains("[0, 1]"), "{bad}: {refused}");
    }
    let rebuilt = super::ledger::write_plan_ledger(
        &p2,
        Some(&ledger1),
        &codec,
        base.ledger.base,
        0,
        &machine.dir.join("rebuilt"),
    )
    .unwrap_err();
    assert!(
        rebuilt.to_string().contains("assemble the release"),
        "{rebuilt}"
    );

    // Format 2 cannot carry one.
    let refused = request(&p1, PackageKind::Base, None, NEW, "refused-v2", Some(0.99)).unwrap_err();
    assert!(
        refused.to_string().contains("segment format 3"),
        "{refused}"
    );
}

/// What a device set answers, independent of how its segments are laid out: every live key,
/// every book's effective records, and the hits of a few scans with their scores and
/// records.
type SetView = (
    Vec<ChunkKey>,
    Vec<Vec<(ChunkKey, u32, u8, Option<ChunkKey>)>>,
    Vec<Vec<(ChunkKey, u32, Vec<(String, u32, u8, Option<ChunkKey>)>)>>,
);

fn set_view(set: &SegmentSet, books: &[&str], queries: &[Vec<f32>]) -> SetView {
    let mut live: Vec<ChunkKey> = set
        .segments()
        .iter()
        .enumerate()
        .flat_map(|(seg, segment)| {
            (0..segment.slot_count())
                .filter(move |slot| set.is_live(seg as u16, *slot))
                .map(move |slot| segment.key(slot))
        })
        .collect();
    live.sort();
    let mut records = Vec::new();
    let mut out = Vec::new();
    for book in books {
        set.book_occurrences(book, &mut out);
        let mut rows: Vec<_> = out
            .iter()
            .map(|(key, record)| (*key, record.hint, record.window, record.anchor))
            .collect();
        rows.sort();
        records.push(rows);
    }
    let scans = queries
        .iter()
        .map(|query| {
            set.scan(
                query,
                &crate::semantic::oxv::scan::ScanRequest {
                    top_k: 20,
                    books: None,
                    threads: 1,
                    window_penalty: 0.04,
                },
                &CancellationToken::new(),
            )
            .unwrap()
            .into_iter()
            .map(|hit| {
                let mut places: Vec<_> = hit
                    .records
                    .iter()
                    .map(|record| {
                        (
                            record.book.to_string(),
                            record.hint,
                            record.window,
                            record.anchor,
                        )
                    })
                    .collect();
                places.sort();
                (hit.key, hit.score.to_bits(), places)
            })
            .collect()
        })
        .collect();
    (live, records, scans)
}

/// The libraries of the chain test: v2 drops the line a short line shared, so that line
/// embeds anew under its own slot, and adds a book with a new alias; v3 drops the line
/// before another alias's short line, which then shares a new neighbour.
fn chain_library(version: u32) -> Vec<(&'static str, Vec<String>)> {
    let short = |name: &str| format!("שורה קצרה {name}");
    let mut books: Vec<(&'static str, Vec<String>)> = vec![
        ("otzaria/00.txt", (0..300).map(text).collect()),
        ("otzaria/01.txt", (300..600).map(text).collect()),
    ];
    let a = match version {
        1 => vec![text(600), short("א"), text(601), text(602), short("ב")],
        2 => vec![short("א"), text(601), text(602), short("ב")],
        _ => vec![short("א"), text(601), short("ב")],
    };
    books.push(("otzaria/a.txt", a));
    books.push(("otzaria/b.txt", vec![short("ג"), text(603), text(604)]));
    if version >= 2 {
        books.push(("otzaria/c.txt", vec![text(605), short("ד")]));
    }
    books
}

/// How CI publishes: each release a delta against the last base's ledger and a base in the
/// same epoch from that ledger. A device that applied base(1), delta(2) and delta(3) — the
/// last assembled against base(2)'s ledger — answers exactly as base(3) and as
/// base(2) + delta(3): the same live keys, records, alias occurrences and scans, before
/// and after compaction. In `rot192-i8i4` with short lines sharing vectors, and in
/// `i8-sym-vec`.
#[test]
fn a_device_on_the_delta_chain_answers_as_each_base_does() {
    for rotated in [true, false] {
        let machine = Machine::chunked(
            if rotated { "chain_rot" } else { "chain_i8" },
            alias_chunking(),
        );
        let p1 = machine.plan_texts("p1", 1, &chain_library(1), None, alias_shard);
        let (first, threshold) = if rotated {
            let warehouse = Warehouse::open(&machine.warehouse).unwrap();
            let codec = fit_rot_i8i4(&warehouse, 10_000, 48, 16).unwrap();
            (EpochChoice::Given(codec), Some(0.99))
        } else {
            (NEW, None)
        };
        let request = |plan: &Plan, kind, previous, epoch, out: &str| {
            let warehouse = Warehouse::open(&machine.warehouse).unwrap();
            assemble(&AssembleRequest {
                plan,
                warehouse: &warehouse,
                kind,
                previous,
                epoch,
                out_dir: machine.dir.join(out),
                created_at: CREATED.to_string(),
                built_by: None,
                vector_encoding: None,
                alias_threshold: threshold,
            })
            .unwrap()
        };
        let base1 = request(&p1, PackageKind::Base, None, first, "base1");
        let ledger1 = Ledger::open(&base1.out_dir, Some(1)).unwrap();
        let p2 = machine.plan_texts("p2", 2, &chain_library(2), Some(&ledger1), alias_shard);
        let delta2 = request(
            &p2,
            PackageKind::Delta,
            Some(&ledger1),
            EpochChoice::Previous,
            "delta2",
        );
        let base2 = request(
            &p2,
            PackageKind::Base,
            Some(&ledger1),
            EpochChoice::Previous,
            "base2",
        );
        let ledger2 = Ledger::open(&base2.out_dir, Some(2)).unwrap();
        let p3 = machine.plan_texts("p3", 3, &chain_library(3), Some(&ledger2), alias_shard);
        let delta3 = request(
            &p3,
            PackageKind::Delta,
            Some(&ledger2),
            EpochChoice::Previous,
            "delta3",
        );
        let base3 = request(
            &p3,
            PackageKind::Base,
            Some(&ledger2),
            EpochChoice::Previous,
            "base3",
        );
        if rotated {
            assert_eq!(base1.alias_records, 2);
            assert_eq!(
                base2.alias_records, 2,
                "ב and the new ד; א lost its neighbour"
            );
            // In v3 א and ב embed one context, so one key at two places shares 601.
            assert_eq!(
                (base3.alias_records, base3.alias_keys),
                (3, 2),
                "א and ב share 601 now, and ד its line"
            );
        } else {
            assert_eq!(base1.alias_records + base3.alias_records, 0);
        }

        let books: Vec<&str> = chain_library(3).iter().map(|(book, _)| *book).collect();
        let warehouse = Warehouse::open(&machine.warehouse).unwrap();
        let queries: Vec<Vec<f32>> = p3
            .records
            .iter()
            .filter(|record| record.book >= 2)
            .map(|record| {
                let mut query = vec![0f32; warehouse.dim()];
                warehouse.vector(warehouse.find(&record.sha256).unwrap(), &mut query);
                query
            })
            .collect();
        drop(warehouse);
        let dir = |name: &str| machine.dir.join(name);
        let views = |name: &str| {
            let set = SegmentSet::open(&dir(name)).unwrap();
            assert!(coverage(&set, &p3).complete(), "{name}");
            set_view(&set, &books, &queries)
        };
        drop(
            simulate_device(
                &dir("long"),
                &[&base1.out_dir, &delta2.out_dir, &delta3.out_dir],
            )
            .unwrap(),
        );
        drop(simulate_device(&dir("short"), &[&base2.out_dir, &delta3.out_dir]).unwrap());
        drop(simulate_device(&dir("fresh"), &[&base3.out_dir]).unwrap());
        let fresh = views("fresh");
        let aliases = fresh
            .1
            .iter()
            .flatten()
            .filter(|row| row.2 == crate::semantic::oxv::occurrence::ALIAS_WINDOW)
            .count();
        // One row for א and ב: a key's places under one anchor keep their first hint.
        assert_eq!(aliases, if rotated { 2 } else { 0 });
        assert_eq!(views("long"), fresh, "base(1) + delta(2) + delta(3)");
        assert_eq!(views("short"), fresh, "base(2) + delta(3)");
        for name in ["long", "short"] {
            compact(
                &dir(name),
                &CompactionPolicy {
                    force: true,
                    ..CompactionPolicy::default()
                },
                Some(&Live::of(&p3)),
                &CancellationToken::new(),
            )
            .unwrap();
            assert_eq!(views(name), fresh, "{name}, compacted");
        }
    }
}

#[test]
fn optional_vector_encoders_replay_g8_and_keep_the_existing_decoder() {
    use super::vector_encoding::VectorEncoding;
    for encoding in [
        VectorEncoding::I8NormV1 {},
        VectorEncoding::I8AngularNormV1 {},
    ] {
        let machine = Machine::new("scale_fit_replay");
        let plan = machine.plan("p1", 1, &v1(), None);
        let warehouse = Warehouse::open(&machine.warehouse).unwrap();
        let report = assemble(&AssembleRequest {
            plan: &plan,
            warehouse: &warehouse,
            kind: PackageKind::Base,
            previous: None,
            epoch: NEW,
            out_dir: machine.dir.join("fitted"),
            created_at: CREATED.to_string(),
            built_by: None,
            vector_encoding: Some(encoding),
            alias_threshold: None,
        })
        .unwrap();
        assert_eq!(
            report.manifest.vector_encoding,
            Some(serde_json::to_value(encoding).unwrap())
        );
        let segment = Segment::open(&report.out_dir.join("segment.oxv")).unwrap();
        assert_eq!(segment.codec().name(), "i8-sym-vec");
        let gates = machine.verify(&plan, "fitted", None);
        assert!(gates.passed(), "{gates:?}");
        assert!(gates
            .gates
            .iter()
            .any(|g| g.gate == "G8" && g.status == GateStatus::Passed));
        let refused = assemble(&AssembleRequest {
            plan: &plan,
            warehouse: &warehouse,
            kind: PackageKind::Base,
            previous: None,
            epoch: EpochChoice::New(CodecSpec::F32),
            out_dir: machine.dir.join("invalid"),
            created_at: CREATED.to_string(),
            built_by: None,
            vector_encoding: Some(encoding),
            alias_threshold: None,
        })
        .unwrap_err();
        assert!(refused.to_string().contains("require i8-sym-vec"));
    }
}

#[test]
fn rotated_source_norm_binds_identity_replays_and_preserves_clips_into_g1() {
    use super::vector_encoding::{VectorEncoding, ROT_HEAD_SOURCE_NORM_V1};
    let machine = Machine::new("rot_source_policy_replay");
    let mut plan = machine.plan("p1", 1, &v1(), None);
    let warehouse = Warehouse::open(&machine.warehouse).unwrap();
    let dim = warehouse.dim();
    let head = dim - 16;
    let mut rotation = vec![0.; dim * dim];
    for d in 0..dim {
        rotation[d * dim + d] = 1.;
    }
    // Deliberately tight tail bounds: this fixture must actually clip, not report a
    // vacuous zero counter. Norm correction leaves the codes unchanged.
    let codec = Codec::rot_i8i4(
        dim,
        head,
        16,
        vec![1.; head],
        vec![-0.001; 16],
        vec![0.001; 16],
        rotation,
    )
    .unwrap();
    let run = |plan: &Plan, kind, previous, epoch, out: &str, encoding| {
        let warehouse = Warehouse::open(&machine.warehouse).unwrap();
        assemble(&AssembleRequest {
            plan,
            warehouse: &warehouse,
            kind,
            previous,
            epoch,
            out_dir: machine.dir.join(out),
            created_at: CREATED.to_string(),
            built_by: None,
            vector_encoding: encoding,
            alias_threshold: None,
        })
    };
    let source = run(
        &plan,
        PackageKind::Base,
        None,
        EpochChoice::Given(codec.clone()),
        "source",
        Some(VectorEncoding::RotHeadSourceNormV1 {}),
    )
    .unwrap();
    assert_eq!(
        source
            .manifest
            .identity
            .store
            .vector_normalization
            .as_deref(),
        Some(ROT_HEAD_SOURCE_NORM_V1)
    );
    assert_ne!(
        source.manifest.identity.identity_digest(),
        release_identity(&plan.manifest.identity, &codec).identity_digest()
    );
    assert!(source.clipped_components > 0);
    let checked = machine.verify(&plan, "source", None);
    assert_eq!(
        checked
            .gates
            .iter()
            .find(|x| x.gate == "G8")
            .unwrap()
            .status,
        GateStatus::Passed
    );
    let g1 = checked.gates.iter().find(|x| x.gate == "G1").unwrap();
    assert_eq!(g1.status, GateStatus::Failed);
    assert!(g1.detail.contains("clipped"), "{g1:?}");
    // Exact same vector codes and codec epoch, but legacy scale policy.
    let legacy = run(
        &plan,
        PackageKind::Base,
        None,
        EpochChoice::Given(codec.clone()),
        "legacy",
        None,
    )
    .unwrap();
    let a = Segment::open(&source.out_dir.join(SEGMENT_FILE)).unwrap();
    let b = Segment::open(&legacy.out_dir.join(SEGMENT_FILE)).unwrap();
    assert_eq!(a.codec().params(), b.codec().params());
    for slot in 0..a.slot_count() {
        assert_eq!(a.vector(slot), b.vector(slot));
    }
    let previous = Ledger::open(&source.out_dir, Some(1)).unwrap();
    let p2 = machine.plan("p2", 2, &v2(), Some(&previous));
    assert!(run(
        &p2,
        PackageKind::Delta,
        Some(&previous),
        EpochChoice::Previous,
        "mixed_delta",
        None
    )
    .unwrap_err()
    .to_string()
    .contains("identity"));
    let delta = run(
        &p2,
        PackageKind::Delta,
        Some(&previous),
        EpochChoice::Previous,
        "source_delta",
        Some(VectorEncoding::RotHeadSourceNormV1 {}),
    )
    .unwrap();
    assert_eq!(
        delta.manifest.identity.identity_digest(),
        source.manifest.identity.identity_digest()
    );
    assert_eq!(
        machine
            .verify(&p2, "source_delta", Some(&previous))
            .gates
            .iter()
            .find(|x| x.gate == "G8")
            .unwrap()
            .status,
        GateStatus::Passed
    );
    // A contradictory explicit planning identity is refused before making output.
    plan.manifest.identity.store.vector_normalization = Some(ROT_HEAD_SOURCE_NORM_V1.to_string());
    assert!(run(
        &plan,
        PackageKind::Base,
        None,
        EpochChoice::Given(codec),
        "contradiction",
        None
    )
    .unwrap_err()
    .to_string()
    .contains("store.vector_normalization"));
    assert!(!machine.dir.join("contradiction").exists());
}
