//! The official read-only runtime as the application sees it.
//!
//! `otzaria_search_engine` is the consumer: it opens the Tantivy index, opens the vector
//! set installed beside it, and serves queries from both. These tests run that path
//! through the public API only — a base package built from a tiny corpus by the
//! deterministic stand-in, installed with [`install_package`], opened through
//! [`OfficialSemanticIndex`], and queried through [`HybridCoordinator`] with a
//! [`FakeResolver`] standing in for the application's live index.
//!
//! What is asserted here and not in the crate's own tests is the *product* surface: that
//! a semantic query over an installed set reaches fusion with the ids and books the live
//! index gives its lines — not the ones the vectors were built with — that a line whose
//! text changed since is never shown for a vector of the old text, that the query cache
//! follows the live index, and that every build-side operation the seam still exposes
//! refuses by name instead of quietly doing nothing.
//!
//! Driving a query end to end needs an embedding backend, and needs the deterministic
//! stand-in to be the one actually selected — the fixture's model is a weightless stub
//! that real inference rightly refuses — hence `mock-embedding` without `onnx-backend`,
//! as in `tests/hybrid_integration_test.rs`.

#![cfg(all(feature = "mock-embedding", not(feature = "onnx-backend")))]

use otzaria_semantic_search::api::hybrid_search::OtzariaHybridEngine;
use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::config::profiles::{FusionStrategy, RankingProfile, SearchProfile};
use otzaria_semantic_search::distribution::builder::{
    build, BuildRequest, RELEASE_MANIFEST_FILENAME, SEGMENT_FILENAME,
};
use otzaria_semantic_search::distribution::corpus::{
    CorpusIdentity, CorpusLine, CorpusLineRecord, JsonlCorpus,
};
use otzaria_semantic_search::errors::SemanticSearchError;
use otzaria_semantic_search::hybrid::coordinator::{HybridCoordinator, HybridSearchParams};
use otzaria_semantic_search::semantic::chunk_key::ChunkKey;
use otzaria_semantic_search::semantic::chunker::ChunkerConfig;
use otzaria_semantic_search::semantic::embedding::{mock, EmbeddingDeployment};
use otzaria_semantic_search::semantic::model_package::validate_model;
use otzaria_semantic_search::semantic::official_index::{
    LocalModel, OfficialIndexConfig, OfficialSemanticIndex, ReloadOutcome,
};
use otzaria_semantic_search::semantic::resolve::{
    BookSet, CandidateResolver, ResolveError, ResolvedLine, SelectedSlot, SlotRef, VectorHit,
};
use otzaria_semantic_search::semantic::segment_set::{
    install_package, InstallExpectation, InstallSource, SegmentSet,
};
use otzaria_semantic_search::semantic::types::{
    is_foundational, ContentFingerprint, LexicalCandidate, SearchFilters, SearchMode,
};
use otzaria_semantic_search::semantic::versioning::{ModelIdentity, ModelPackage};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const DIM: u32 = 64;
const GENESIS: &str = "otzaria/tanach/genesis.txt";
const BERACHOT: &str = "otzaria/mishna/berachot.txt";

/// `(line_id, book, text)`, every one long enough to be embedded as itself.
const LINES: [(u64, &str, &str); 4] = [
    (4_294_967_297, GENESIS, "בראשית ברא אלהים את השמים ואת הארץ"),
    (
        4_294_967_298,
        GENESIS,
        "והארץ היתה תהו ובהו וחשך על פני תהום",
    ),
    (4_294_967_299, GENESIS, "ויאמר אלהים יהי אור ויהי אור"),
    (
        8_589_934_593,
        BERACHOT,
        "מאימתי קורין את שמע בערבית משעה שהכהנים נכנסין לאכול בתרומתן",
    ),
];

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        // The clock alone collided: macOS ticks coarser than a test takes to start.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "otzaria_official_runtime_{name}_{}_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn facets_of(book: &str) -> Vec<String> {
    if book == GENESIS {
        vec!["/מקרא/תורה".to_string()]
    } else {
        vec!["/משנה".to_string()]
    }
}

fn title_of(book: &str) -> String {
    if book == GENESIS {
        "בראשית"
    } else {
        "ברכות"
    }
    .to_string()
}

/// The application's index, as far as a search asks it: each book's lines by position,
/// with the ids and the text the index holds for them now.
struct FakeResolver {
    generation: AtomicU64,
    generation_reads: AtomicU64,
    lines: Mutex<HashMap<(String, u32), (u64, String)>>,
}

impl FakeResolver {
    /// The index the vectors were built from: every line where it was, with its id.
    fn of_the_corpus() -> Self {
        let mut ordinals: HashMap<&str, u32> = HashMap::new();
        let lines = LINES
            .iter()
            .map(|(line_id, book, text)| {
                let ordinal = ordinals.entry(book).or_default();
                let at = (book.to_string(), *ordinal);
                *ordinal += 1;
                (at, (*line_id, text.to_string()))
            })
            .collect();
        Self {
            generation: AtomicU64::new(1),
            generation_reads: AtomicU64::new(0),
            lines: Mutex::new(lines),
        }
    }

    /// An index commit: the line at `(book, ordinal)` now has `line_id` and `text`.
    fn commit(&self, book: &str, ordinal: u32, line_id: u64, text: &str) {
        self.lines
            .lock()
            .unwrap()
            .insert((book.to_string(), ordinal), (line_id, text.to_string()));
        self.generation.fetch_add(1, Ordering::SeqCst);
    }
}

impl CandidateResolver for FakeResolver {
    fn generation(&self) -> u64 {
        self.generation_reads.fetch_add(1, Ordering::Relaxed);
        self.generation.load(Ordering::SeqCst)
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        let Some(compiled) = filters.and_then(SearchFilters::compile) else {
            return Ok(None);
        };
        Ok(Some(
            [GENESIS, BERACHOT]
                .into_iter()
                .filter(|book| compiled.matches_book(book, &facets_of(book), false))
                .collect(),
        ))
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        if cancel.is_cancelled() {
            return Err(ResolveError::Cancelled);
        }
        let compiled = filters.and_then(SearchFilters::compile);
        let lines = self.lines.lock().unwrap();
        let mut resolved = Vec::new();
        for (index, hit) in hits.iter().enumerate() {
            for record in &hit.records {
                let Some((line_id, text)) = lines.get(&(record.book.to_string(), record.hint))
                else {
                    continue;
                };
                // The live line has to hold the text the vector was built from: a line
                // edited since is not what the vector describes.
                if ChunkKey::of(text) != hit.key {
                    continue;
                }
                let facets = facets_of(&record.book);
                if compiled
                    .as_ref()
                    .is_some_and(|compiled| !compiled.matches_book(&record.book, &facets, false))
                {
                    continue;
                }
                resolved.push(ResolvedLine {
                    window: 0,
                    hit: index as u32,
                    line_id: *line_id,
                    file_path: record.book.to_string(),
                    section_id: 1,
                    line_hash: line_id ^ 0xABCD,
                    segment: u64::from(record.hint),
                    is_pdf: false,
                    facets: facets.into(),
                    title: title_of(&record.book),
                    reference: String::new(),
                });
            }
        }
        Ok(resolved)
    }
}

fn corpus_identity(library_version: u32) -> CorpusIdentity {
    CorpusIdentity {
        text: otzaria_semantic_search::semantic::versioning::TextIdentity::with_line_text_version(
            1,
        ),
        library_version,
        library_release_tag: format!("v{library_version}-20260930120000"),
        document_id_scheme_version: 1,
    }
}

fn model_identity(model_path: &Path) -> ModelIdentity {
    ModelIdentity {
        family_id: "otzaria-test-family".to_string(),
        tokenizer_checksum: mock::stub_tokenizer_checksum(),
        query_packages: vec![ModelPackage {
            checksum: validate_model(model_path).unwrap().checksum().to_string(),
            quantization: "int8".to_string(),
        }],
        embedding_dim: DIM,
        pooling: "in-graph".to_string(),
        max_tokens: 512,
        query_max_tokens: None,
        embedding_text_version: 1,
        normalization_version: 1,
        chunking_identity: ChunkerConfig::default().identity(),
    }
}

/// Build a base package of `lines` for `library_version` and install it into `vectors`.
fn build_and_install(
    dir: &TempDir,
    name: &str,
    model_path: &Path,
    library_version: u32,
    lines: &[(u64, &str, &str)],
    vectors: &Path,
) {
    let identity_path = dir.path().join(format!("{name}-corpus-identity.json"));
    let lines_path = dir.path().join(format!("{name}-corpus-lines.jsonl"));
    std::fs::write(
        &identity_path,
        serde_json::to_vec(&corpus_identity(library_version)).unwrap(),
    )
    .unwrap();
    let body: String = lines
        .iter()
        .map(|(line_id, book, text)| {
            serde_json::to_string(&CorpusLineRecord {
                line_id: *line_id,
                line: CorpusLine {
                    semantic_text: None,
                    semantic_notes: Vec::new(),
                    source_book_key: book.to_string(),
                    title: title_of(book),
                    reference: String::new(),
                    section_id: 1,
                    segment: 0,
                    is_pdf: false,
                    line_hash: 0,
                    content_hash: 7,
                    facets: facets_of(book),
                    text: text.to_string(),
                },
            })
            .unwrap()
                + "\n"
        })
        .collect();
    std::fs::write(&lines_path, body).unwrap();

    let out = dir.path().join(name);
    let report = build(
        BuildRequest {
            output_path: out.clone(),
            model_path: model_path.to_path_buf(),
            model: model_identity(model_path),
            chunking: ChunkerConfig::default(),
            created_at: "2026-10-01T00:00:00Z".to_string(),
            batch_size: 2,
            codec: otzaria_semantic_search::semantic::oxv::codec::CodecSpec::default(),
            allow_non_semantic_backend: true,
        },
        &JsonlCorpus::load(&identity_path, &lines_path).unwrap(),
    )
    .unwrap();
    install_package(
        vectors,
        &InstallSource {
            segment: &out.join(SEGMENT_FILENAME),
            manifest_json: &std::fs::read_to_string(out.join(RELEASE_MANIFEST_FILENAME)).unwrap(),
        },
        &InstallExpectation {
            identity: report.manifest.identity.clone(),
            published_manifest_sha256: Some(report.manifest_sha256),
            update_from_identity_digest: None,
        },
        &CancellationToken::new(),
    )
    .unwrap();
}

/// The stub model and an installed set of [`LINES`].
fn install(dir: &TempDir) -> (PathBuf, PathBuf) {
    let model_path = mock::write_stub_onnx_package(&dir.path().join("model"));
    let vectors = dir.path().join("vectors");
    build_and_install(dir, "v30", &model_path, 30, &LINES, &vectors);
    (model_path, vectors)
}

fn open_official(vectors: &Path, model_path: &Path) -> OfficialSemanticIndex {
    OfficialSemanticIndex::open(OfficialIndexConfig {
        vectors_dir: vectors.to_path_buf(),
        text: corpus_identity(30).text,
        model: LocalModel::of_family(
            model_path.to_path_buf(),
            &model_identity(model_path),
            "int8",
        ),
        deployment: EmbeddingDeployment::default(),
        scan_threads: None,
    })
    .unwrap()
}

fn lexical(line_id: u64, book: &str, text: &str, score: f32) -> LexicalCandidate {
    LexicalCandidate {
        title: title_of(book),
        reference: format!("{book} :: {line_id}"),
        text: text.to_string(),
        line_id,
        section_id: 1,
        line_hash: line_id ^ 0xABCD,
        segment: 0,
        is_pdf: false,
        file_path: book.to_string(),
        bm25_score: score,
        facets: facets_of(book),
    }
}

fn mode(mode: SearchMode) -> HybridSearchParams {
    HybridSearchParams {
        force_mode: Some(mode),
        ..Default::default()
    }
}

struct RangeSelection {
    index: FakeResolver,
    slot: Option<SelectedSlot>,
    asked: Mutex<Vec<u64>>,
}

impl CandidateResolver for RangeSelection {
    fn generation(&self) -> u64 {
        if self.slot.is_some() {
            101
        } else {
            102
        }
    }

    fn selected_slots(
        &self,
        _filters: Option<&SearchFilters>,
        set_generation: u64,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<SelectedSlot>>, ResolveError> {
        if cancel.is_cancelled() {
            return Err(ResolveError::Cancelled);
        }
        self.asked.lock().unwrap().push(set_generation);
        Ok(Some(self.slot.into_iter().collect()))
    }

    fn admissible_books(
        &self,
        _filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        panic!("an exclusive range selection must not widen to a book scan")
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        assert!(hits
            .iter()
            .all(|hit| Some(hit.key) == self.slot.map(|selected| selected.slot.key)));
        self.index.resolve(hits, filters, cancel)
    }
}

#[test]
fn official_line_ranges_use_the_exclusive_live_selection_and_its_generation() {
    let dir = TempDir::new("line_range_selection");
    let (model_path, vectors) = install(&dir);
    let set = SegmentSet::open(&vectors).unwrap();
    let segment = &set.segments()[0];
    let slot = SlotRef {
        seg: 0,
        slot: 0,
        key: segment.key(0),
    };
    let mut query = vec![0.0; DIM as usize];
    assert!(set.decode_slot(&slot, &mut query));
    let mut resolver = RangeSelection {
        index: FakeResolver::of_the_corpus(),
        slot: Some(SelectedSlot { slot, window: 0 }),
        asked: Mutex::new(Vec::new()),
    };
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let params = HybridSearchParams {
        query_vector: Some(query),
        force_mode: Some(SearchMode::SemanticOnly),
        ranking: Some(RankingProfile {
            foundational_candidate_share: 0.0,
            semantic_threshold: 0.0,
            ..RankingProfile::default()
        }),
        ..Default::default()
    };
    let first = coordinator
        .search_cancellable(
            "טווח נבחר",
            vec![],
            &params,
            &resolver,
            &CancellationToken::new(),
        )
        .unwrap();
    assert!(!first.results.is_empty());
    assert!(first.fallback_reason.is_none());
    assert_eq!(*resolver.asked.lock().unwrap(), vec![set.generation()]);
    resolver.slot = None;
    let empty = coordinator
        .search_cancellable(
            "טווח נבחר",
            vec![],
            &params,
            &resolver,
            &CancellationToken::new(),
        )
        .unwrap();
    assert!(empty.results.is_empty());
    assert!(empty.fallback_reason.is_none());
}

#[test]
fn official_line_ranges_are_not_silently_ignored_by_an_older_resolver() {
    let dir = TempDir::new("line_range_unsupported");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let filters = serde_json::from_value(serde_json::json!({
        "line_ranges": [{"file_path": GENESIS, "start": 1, "end": 2}]
    }))
    .unwrap();
    let result = coordinator
        .search_cancellable(
            LINES[0].2,
            vec![lexical(LINES[0].0, GENESIS, LINES[0].2, 100.0)],
            &HybridSearchParams {
                filters: Some(filters),
                ..mode(SearchMode::SemanticOnly)
            },
            &FakeResolver::of_the_corpus(),
            &CancellationToken::new(),
        )
        .unwrap();
    assert!(result.results.is_empty());
    assert!(!result.semantic_available);
    assert!(result
        .fallback_reason
        .unwrap()
        .contains("does not support line ranges"));
}

/// Every file of the set with its size and content digest: what "opening it did not write
/// to it" is checked against.
fn fingerprint(dir: &Path) -> Vec<(String, u64, String)> {
    fn walk(dir: &Path, root: &Path, out: &mut Vec<(String, u64, String)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, root, out);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                out.push((
                    path.strip_prefix(root).unwrap().display().to_string(),
                    bytes.len() as u64,
                    format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&bytes)),
                ));
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

/// The shortest complete path: a semantic query over an installed set comes back with the
/// live line the resolver tied its hit to, in both modes that consult the semantic path.
#[test]
fn a_query_over_an_installed_set_returns_the_live_line_it_resolves_to() {
    let dir = TempDir::new("query");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let resolver = FakeResolver::of_the_corpus();
    let cancel = CancellationToken::new();

    let status = coordinator.status();
    assert!(status.available);
    assert!(status.vectors_persisted);
    assert_eq!(status.vector_count, LINES.len() as u32);
    assert_eq!(status.indexed_book_count, 2);
    assert_eq!(status.vector_backend, "otzaria-oxv");

    let (line_id, book, text) = LINES[3];
    let semantic = coordinator
        .search_cancellable(
            text,
            // Deliberately supplied and deliberately discarded: a semantic-only request
            // must not be answered with BM25 wearing a semantic label.
            vec![lexical(999, GENESIS, "שורה לקסיקלית בלבד", 99.0)],
            &mode(SearchMode::SemanticOnly),
            &resolver,
            &cancel,
        )
        .unwrap();
    assert_eq!(semantic.search_mode, SearchMode::SemanticOnly);
    assert!(semantic.semantic_available);
    assert!(semantic.fallback_reason.is_none());
    assert_eq!(
        (
            semantic.results[0].id,
            semantic.results[0].file_path.as_str()
        ),
        (line_id, book)
    );
    assert!(semantic.results.iter().all(|item| item.id != 999));

    // Hybrid: both sources reach fusion over the same lines.
    let hybrid = coordinator
        .search_cancellable(
            text,
            vec![lexical(line_id, book, text, 18.0)],
            &mode(SearchMode::Hybrid),
            &resolver,
            &cancel,
        )
        .unwrap();
    assert_eq!(hybrid.search_mode, SearchMode::Hybrid);
    assert!(hybrid.fallback_reason.is_none());
    let fused = &hybrid.results[0];
    assert_eq!((fused.id, fused.file_path.as_str()), (line_id, book));
    assert!(fused.lexical_score.is_some());
    assert!(fused.semantic_score.is_some());

    // A filter reaches the scan as the books it admits.
    let filtered = coordinator
        .search_cancellable(
            LINES[0].2,
            vec![],
            &HybridSearchParams {
                force_mode: Some(SearchMode::SemanticOnly),
                filters: Some(SearchFilters {
                    facets: Some(vec!["/משנה".to_string()]),
                    ..Default::default()
                }),
                ..Default::default()
            },
            &resolver,
            &cancel,
        )
        .unwrap();
    assert!(!filtered.results.is_empty());
    assert!(filtered
        .results
        .iter()
        .all(|item| item.file_path == BERACHOT));
}

/// The application's index after a text moved: genesis's last line is in berachot now, a
/// line the set records nowhere in berachot. Under a filter that admits berachot alone, the
/// scan of berachot's vectors never reaches that text's vector, so this resolver names it
/// as unreached, and resolves it to the line in berachot that holds it now.
struct MovedIntoBerachot {
    index: FakeResolver,
    moved: SlotRef,
    /// The set generation each `unreached` was asked for.
    asked: Mutex<Vec<u64>>,
}

/// The id the moved line has in berachot.
const MOVED_LINE: u64 = 8_589_934_594;

impl CandidateResolver for MovedIntoBerachot {
    fn generation(&self) -> u64 {
        self.index.generation()
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        self.index.admissible_books(filters)
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        let mut lines = self.index.resolve(hits, filters, cancel)?;
        let admitted = filters
            .and_then(SearchFilters::compile)
            .is_none_or(|compiled| compiled.matches_book(BERACHOT, &facets_of(BERACHOT), false));
        for (index, hit) in hits.iter().enumerate() {
            if hit.key == self.moved.key && admitted {
                lines.push(ResolvedLine {
                    window: 0,
                    hit: index as u32,
                    line_id: MOVED_LINE,
                    file_path: BERACHOT.to_string(),
                    section_id: 1,
                    line_hash: MOVED_LINE ^ 0xABCD,
                    segment: 1,
                    is_pdf: false,
                    facets: facets_of(BERACHOT).into(),
                    title: title_of(BERACHOT),
                    reference: String::new(),
                });
            }
        }
        Ok(lines)
    }

    fn unreached(
        &self,
        _filters: Option<&SearchFilters>,
        set_generation: u64,
        _cancel: &CancellationToken,
    ) -> Result<Vec<SlotRef>, ResolveError> {
        self.asked.lock().unwrap().push(set_generation);
        Ok(vec![self.moved])
    }
}

/// A filtered search weighs the vectors the resolver names as unreached, at the scores an
/// unfiltered search gives them, beside the admitted books' own hits, which stay as they
/// were; a resolver that names none — the default — searches as before. Only a filtered
/// search asks.
#[test]
fn a_filtered_search_weighs_the_vectors_its_resolver_names_as_unreached() {
    let dir = TempDir::new("unreached");
    let (model_path, vectors) = install(&dir);
    let (_, _, moved_text) = LINES[2];
    let (own_line, _, _) = LINES[3];
    let set = SegmentSet::open(&vectors).unwrap();
    let segment = &set.segments()[0];
    let moved = (0..segment.slot_count())
        .map(|slot| SlotRef {
            seg: 0,
            slot,
            key: segment.key(slot),
        })
        .find(|slot| slot.key == ChunkKey::of(moved_text))
        .expect("the set holds genesis's last line");
    let generation = set.generation();
    drop(set);

    let filtered = HybridSearchParams {
        force_mode: Some(SearchMode::SemanticOnly),
        filters: Some(SearchFilters {
            facets: Some(vec!["/משנה".to_string()]),
            ..Default::default()
        }),
        ..Default::default()
    };
    let cancel = CancellationToken::new();
    // Each its own coordinator, so that none answers from another's query cache.
    let search = |resolver: &dyn CandidateResolver, params: &HybridSearchParams| {
        HybridCoordinator::with_official_index(open_official(&vectors, &model_path))
            .search_cancellable(moved_text, vec![], params, resolver, &cancel)
            .unwrap()
    };
    let scores = |result: &otzaria_semantic_search::semantic::types::HybridSearchResult| {
        result
            .results
            .iter()
            .map(|item| ((item.id, item.file_path.clone()), item.semantic_score))
            .collect::<HashMap<_, _>>()
    };

    let before = search(&FakeResolver::of_the_corpus(), &filtered);
    assert!(before.results.iter().all(|item| item.id != MOVED_LINE));
    let resolver = MovedIntoBerachot {
        index: FakeResolver::of_the_corpus(),
        moved,
        asked: Mutex::new(Vec::new()),
    };
    let after = search(&resolver, &filtered);
    assert_eq!(*resolver.asked.lock().unwrap(), [generation]);
    let (before, after) = (scores(&before), scores(&after));
    let own = (own_line, BERACHOT.to_string());
    assert_eq!(
        after[&own], before[&own],
        "the admitted book's own hit stays"
    );
    let unfiltered = scores(&search(&resolver, &mode(SearchMode::SemanticOnly)));
    assert_eq!(
        *resolver.asked.lock().unwrap(),
        [generation],
        "an unfiltered search reaches every vector, and asks nothing"
    );
    let moved_line = (MOVED_LINE, BERACHOT.to_string());
    assert!(after[&moved_line].is_some());
    assert_eq!(
        after[&moved_line], unfiltered[&moved_line],
        "the moved text at the score a full scan gives its vector"
    );
}

/// The application's index where berachot's line is in many places: once in each of
/// [`COPIES`], and [`REPEATS`] times more in berachot itself. Its hit resolves as the
/// application's resolver orders a text's lines — the line the vector names first, a line of
/// each other book, then the repeats within a book — and every other hit as the corpus's
/// index would.
struct RepeatedText {
    index: FakeResolver,
}

/// The books besides berachot that hold its line, once each. Of the mishna as it is, so the
/// metadata bonus — which favours a primary source by its path — is the same for all.
const COPIES: [&str; 4] = [
    "otzaria/mishna/peah.txt",
    "otzaria/mishna/demai.txt",
    "otzaria/mishna/kilayim.txt",
    "otzaria/mishna/sheviit.txt",
];
/// How many times more berachot holds its own line.
const REPEATS: u64 = 25;

impl RepeatedText {
    /// The lines the repeated text resolves to, `(book, id)`, in the resolver's order. The
    /// repeats have the lowest ids of all.
    fn placed() -> Vec<(String, u64)> {
        let (own, book, _) = LINES[3];
        std::iter::once((book.to_string(), own))
            .chain(
                COPIES
                    .iter()
                    .enumerate()
                    .map(|(n, book)| (book.to_string(), 9_000_000_000 + n as u64)),
            )
            .chain((1..=REPEATS).map(|id| (BERACHOT.to_string(), id)))
            .collect()
    }
}

impl CandidateResolver for RepeatedText {
    fn generation(&self) -> u64 {
        self.index.generation()
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        self.index.admissible_books(filters)
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        let mut lines = self.index.resolve(hits, filters, cancel)?;
        let (own, _, text) = LINES[3];
        if let Some(hit) = hits.iter().position(|hit| hit.key == ChunkKey::of(text)) {
            for (book, line_id) in Self::placed().into_iter().skip(1) {
                lines.push(ResolvedLine {
                    window: 0,
                    hit: hit as u32,
                    line_id,
                    // Each in a section of its own, so no bonus sets one above another.
                    section_id: 1_000 + line_id,
                    // The same text.
                    line_hash: own ^ 0xABCD,
                    segment: line_id,
                    is_pdf: false,
                    facets: facets_of(&book).into(),
                    title: title_of(&book),
                    reference: String::new(),
                    file_path: book,
                });
            }
        }
        Ok(lines)
    }
}

/// A text in many places is one vector, and every line it resolves to scores alike. A page
/// shows them as the resolver placed them — a line of each book before any book's second —
/// though the repeats have the lowest ids, which ordered them first and filled the page with
/// one book. In every preset, in both modes that consult the semantic path; the same page on
/// every call; and the pages of one search neither repeat nor skip a line.
#[test]
fn a_repeated_text_shows_a_line_of_each_book_first_on_every_page() {
    let dir = TempDir::new("repeated");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let resolver = RepeatedText {
        index: FakeResolver::of_the_corpus(),
    };
    let cancel = CancellationToken::new();
    let (_, _, text) = LINES[3];
    let placed = RepeatedText::placed();

    for preset in [
        SearchProfile::Fast,
        SearchProfile::Balanced,
        SearchProfile::Best,
    ] {
        for search_mode in [SearchMode::SemanticOnly, SearchMode::Hybrid] {
            let page = |offset: usize, limit: usize| {
                // Every call fuses anew.
                coordinator.clear_query_cache();
                coordinator
                    .search_cancellable(
                        text,
                        vec![],
                        &HybridSearchParams {
                            limit,
                            offset,
                            force_mode: Some(search_mode),
                            profile: Some(preset),
                            ..Default::default()
                        },
                        &resolver,
                        &cancel,
                    )
                    .unwrap()
                    .results
                    .into_iter()
                    .map(|item| (item.file_path, item.id))
                    .collect::<Vec<_>>()
            };
            let first = page(0, 20);
            assert_eq!(first, placed[..20], "{preset} {search_mode}");
            for _ in 0..5 {
                assert_eq!(page(0, 20), first, "{preset} {search_mode}");
            }

            let whole = page(0, 100);
            assert_eq!(whole[..placed.len()], placed[..], "{preset} {search_mode}");
            let paged: Vec<(String, u64)> = (0..=whole.len())
                .step_by(7)
                .flat_map(|offset| page(offset, 7))
                .collect();
            assert_eq!(paged, whole, "{preset} {search_mode}");
        }
    }
}

/// The ids a result carries are the live index's. A commit that renumbered a book — or
/// gave two books one id range — changes nothing about the vectors, and the results follow
/// the index without a rebuild.
#[test]
fn the_ids_are_the_live_index_s_and_two_books_sharing_one_stay_apart() {
    let dir = TempDir::new("live_ids");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let resolver = FakeResolver::of_the_corpus();
    let cancel = CancellationToken::new();

    // Berachot's line now has the id genesis's first line has: two books, one id.
    let (shared, genesis_text) = (LINES[0].0, LINES[0].2);
    resolver.commit(BERACHOT, 0, shared, LINES[3].2);

    let result = coordinator
        .search_cancellable(
            genesis_text,
            vec![lexical(shared, GENESIS, genesis_text, 18.0)],
            &HybridSearchParams {
                force_mode: Some(SearchMode::Hybrid),
                limit: 10,
                ..Default::default()
            },
            &resolver,
            &cancel,
        )
        .unwrap();
    let of = |book: &str| {
        result
            .results
            .iter()
            .find(|item| item.id == shared && item.file_path == book)
            .unwrap_or_else(|| panic!("line {shared} of {book} is a result of its own"))
    };
    assert!(of(GENESIS).lexical_score.is_some() && of(GENESIS).semantic_score.is_some());
    assert!(
        of(BERACHOT).lexical_score.is_none() && of(BERACHOT).semantic_score.is_some(),
        "the lexical hit is genesis's, and must not be fused into berachot's line"
    );
}

/// A line whose text changed since the vectors were built is not shown for them: its hit
/// resolves to nothing, and the telemetry counts it.
#[test]
fn a_line_whose_text_changed_is_not_shown_for_the_old_vector() {
    let dir = TempDir::new("changed_text");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let resolver = FakeResolver::of_the_corpus();

    let (line_id, book, text) = LINES[3];
    resolver.commit(book, 0, line_id, "שורה שנערכה מאז שנבנו הווקטורים");
    let result = coordinator
        .search_cancellable(
            text,
            vec![],
            &mode(SearchMode::SemanticOnly),
            &resolver,
            &CancellationToken::new(),
        )
        .unwrap();
    assert!(result.results.iter().all(|item| item.id != line_id));
    let telemetry = coordinator.get_telemetry_snapshot();
    assert_eq!(telemetry.semantic_hits, LINES.len() as u64);
    assert_eq!(telemetry.semantic_unresolved, 1);
}

/// A semantic-only query has no lexical input to change when the index commits, so the
/// query cache has to key on the resolver's generation: without it, a cached result would
/// carry the ids from before the commit. And a reloaded vector set is a new generation of
/// its own.
#[test]
fn the_query_cache_follows_the_index_and_the_vector_set() {
    let dir = TempDir::new("cache");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let resolver = FakeResolver::of_the_corpus();
    let cancel = CancellationToken::new();
    let (line_id, book, text) = LINES[3];
    let search = || {
        coordinator
            .search_cancellable(
                text,
                vec![],
                &mode(SearchMode::SemanticOnly),
                &resolver,
                &cancel,
            )
            .unwrap()
    };

    assert_eq!(search().results[0].id, line_id);
    assert_eq!(search().results[0].id, line_id);
    assert_eq!(coordinator.get_telemetry_snapshot().cache_hits, 1);

    // A commit renumbers the line; the next search is answered from the index, not the cache.
    resolver.commit(book, 0, line_id + 1000, text);
    assert_eq!(search().results[0].id, line_id + 1000);
    assert_eq!(coordinator.get_telemetry_snapshot().cache_hits, 1);

    // A new library version installed beside the open set: nothing changes until the
    // coordinator reloads, and then the new generation answers.
    let mut changed = LINES;
    changed[3].2 = "תנו רבנן מאימתי מתחילין לקרות את שמע בשחרית משיכיר בין תכלת ללבן";
    build_and_install(&dir, "v31", &model_path, 31, &changed, &vectors);
    let before = coordinator.vector_set_info().unwrap();
    assert_eq!(before.library_version, 30);
    match coordinator.reload_semantic_vectors().unwrap() {
        Some(ReloadOutcome::Reloaded {
            from_generation,
            to_generation,
        }) => assert!(to_generation > from_generation),
        other => panic!("the new generation must be opened, got {other:?}"),
    }
    assert_eq!(coordinator.vector_set_info().unwrap().library_version, 31);
    assert_eq!(
        coordinator.reload_semantic_vectors().unwrap(),
        Some(ReloadOutcome::Unchanged {
            generation: coordinator.vector_set_info().unwrap().generation
        })
    );
    // The old text has no vector any more, so its line is found by its neighbours' at best.
    assert!(search()
        .results
        .iter()
        .all(|item| item.id != line_id + 1000 || item.semantic_score.unwrap_or(0.0) < 0.99));
}

#[test]
fn supplied_vectors_preserve_cosine_ranking_and_bypass_warm_caches() {
    let dir = TempDir::new("supplied_query_vector");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let resolver = FakeResolver::of_the_corpus();
    let cancel = CancellationToken::new();
    let (text_id, book, text) = LINES[0];
    let (vector_id, _, passage) = LINES[3];
    let vector = coordinator
        .embed_passages(&[passage], &cancel)
        .unwrap()
        .remove(0);
    let mut ranking = RankingProfile::from_profile(SearchProfile::Balanced);
    ranking.fusion_strategy = FusionStrategy::RRF { k: 60 };
    ranking.semantic_threshold = 0.65;
    ranking.alpha_override = Some(0.5);
    let text_params = HybridSearchParams {
        ranking: Some(ranking),
        ..mode(SearchMode::Hybrid)
    };
    let lexical_candidates = || vec![lexical(text_id, book, text, 8.0)];
    let direct = |params: &HybridSearchParams| {
        coordinator
            .search_cancellable(text, lexical_candidates(), params, &resolver, &cancel)
            .unwrap()
    };

    let plain = direct(&text_params);
    assert!(plain.results[0].semantic_score.is_some());
    assert_eq!(plain.results[0].id, text_id);
    assert!(direct(&text_params).telemetry.unwrap().cache_hit);
    let generations_before = resolver.generation_reads.load(Ordering::Relaxed);
    let embeddings_before = coordinator.embedding_cache_stats();
    assert_eq!(embeddings_before.size, 1);

    // The smaller vector would fall below the RRF threshold if its norm scaled the score.
    // The larger vector would overflow an f32 sum of squares.
    for scale in [1.0, 0.25, 1e30] {
        let params = HybridSearchParams {
            query_vector: Some(vector.iter().map(|component| component * scale).collect()),
            ..text_params.clone()
        };
        let prepared = coordinator
            .prepare_semantic(text, &params, &resolver, &cancel)
            .unwrap();
        let split = coordinator
            .fuse_prepared(lexical_candidates(), prepared, &params, &cancel)
            .unwrap();
        for result in [direct(&params), split] {
            assert_eq!(result.search_mode, SearchMode::Hybrid);
            assert!(result.semantic_available);
            assert!(result
                .results
                .iter()
                .any(|item| item.id == text_id && item.lexical_score.is_some()));
            let score = result
                .results
                .iter()
                .find(|item| item.id == vector_id)
                .and_then(|item| item.semantic_score)
                .unwrap_or_else(|| panic!("missing match for scale {scale}"));
            assert!((score - 1.0).abs() < 0.01, "scale {scale}: {score}");
            let telemetry = result.telemetry.unwrap();
            assert!(!telemetry.cache_lookup && !telemetry.cache_hit);
            assert_eq!(telemetry.embedding_latency_ms, None);
        }
    }
    assert_eq!(
        resolver.generation_reads.load(Ordering::Relaxed),
        generations_before
    );
    let embeddings_after = coordinator.embedding_cache_stats();
    assert_eq!(embeddings_before.hits, embeddings_after.hits);
    assert_eq!(embeddings_before.misses, embeddings_after.misses);
    assert_eq!(embeddings_before.size, embeddings_after.size);
    let plain_again = direct(&text_params);
    assert_eq!(plain_again.results[0].id, text_id);
    assert!(plain_again.telemetry.unwrap().cache_hit);
}

#[test]
fn invalid_supplied_vectors_follow_the_semantic_failure_path() {
    let dir = TempDir::new("invalid_query_vector");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let resolver = FakeResolver::of_the_corpus();
    let cancel = CancellationToken::new();
    let (line_id, book, text) = LINES[0];
    let mut ranking = RankingProfile::from_profile(SearchProfile::Balanced);
    ranking.alpha_override = Some(0.5);

    for (vector, reason) in [
        (vec![1.0; DIM as usize - 1], "Dimension mismatch"),
        (vec![0.0; DIM as usize], "no usable direction"),
        (vec![1e-20; DIM as usize], "no usable direction"),
        (vec![f32::NAN; DIM as usize], "not finite"),
        (vec![f32::INFINITY; DIM as usize], "not finite"),
    ] {
        let mut params = HybridSearchParams {
            query_vector: Some(vector),
            ranking: Some(ranking.clone()),
            ..mode(SearchMode::Hybrid)
        };
        let lexical_candidates = || vec![lexical(line_id, book, text, 8.0)];
        let hybrid = coordinator
            .search_cancellable(text, lexical_candidates(), &params, &resolver, &cancel)
            .unwrap();
        assert_eq!(hybrid.search_mode, SearchMode::LexicalOnly);
        assert_eq!(hybrid.results.len(), 1);
        assert_eq!(hybrid.results[0].id, line_id);
        assert!(!hybrid.semantic_available);
        assert!(hybrid.fallback_reason.unwrap().contains(reason));

        params.force_mode = Some(SearchMode::SemanticOnly);
        let prepared = coordinator
            .prepare_semantic(text, &params, &resolver, &cancel)
            .unwrap();
        let semantic = coordinator
            .fuse_prepared(lexical_candidates(), prepared, &params, &cancel)
            .unwrap();
        assert_eq!(semantic.search_mode, SearchMode::SemanticOnly);
        assert!(semantic.results.is_empty());
        assert!(!semantic.semantic_available);
        assert!(semantic.fallback_reason.unwrap().contains(reason));
    }
}

/// The path the application takes on every keystroke: a search over the installed set,
/// abandoned because the next keystroke superseded it. It must come back as `Cancelled` in
/// both modes that scan the set — not as a lexical fallback the host would display — and
/// the set must serve the next query as if nothing had happened.
#[test]
fn a_cancelled_query_over_an_installed_set_is_dropped_and_the_next_one_served() {
    let dir = TempDir::new("cancelled");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let resolver = FakeResolver::of_the_corpus();
    let (line_id, book, text) = LINES[0];

    for search_mode in [SearchMode::SemanticOnly, SearchMode::Hybrid] {
        let superseded = CancellationToken::new();
        let next_keystroke = superseded.clone();
        std::thread::spawn(move || next_keystroke.cancel())
            .join()
            .unwrap();
        match coordinator.search_cancellable(
            text,
            vec![lexical(line_id, book, text, 18.0)],
            &mode(search_mode),
            &resolver,
            &superseded,
        ) {
            Err(SemanticSearchError::Cancelled) => {}
            other => panic!("{search_mode}: a superseded search must be cancelled, got {other:?}"),
        }

        let served = coordinator
            .search_cancellable(
                text,
                vec![lexical(line_id, book, text, 18.0)],
                &mode(search_mode),
                &resolver,
                &CancellationToken::new(),
            )
            .unwrap();
        assert_eq!(served.search_mode, search_mode);
        assert!(served.fallback_reason.is_none());
        assert_eq!(served.results[0].id, line_id);
    }
    assert_eq!(coordinator.get_telemetry_snapshot().total_searches, 2);
}

/// A vector set is not something this device indexes into, and the seam has to say so
/// rather than report a no-op: a caller that read the refusal as "no semantic index" would
/// offer indexing the library as the fix, which is what the product contract rules out.
#[test]
fn every_build_side_operation_is_refused_on_an_installed_set() {
    let dir = TempDir::new("refusals");
    let (model_path, vectors) = install(&dir);
    let api = OtzariaHybridEngine::new(HybridCoordinator::with_official_index(open_official(
        &vectors,
        &model_path,
    )));

    let before = fingerprint(&vectors);
    let refusals: Vec<(&str, String)> = vec![
        (
            "index_books",
            api.index_books(&[]).expect_err("indexing must be refused"),
        ),
        (
            "remove_semantic_books",
            api.remove_semantic_books(&[GENESIS.to_string()])
                .expect_err("removal must be refused"),
        ),
        (
            "reset_semantic_index",
            api.reset_semantic_index()
                .expect_err("a reset must be refused"),
        ),
        (
            "semantic_index_diff",
            api.get_semantic_index_diff(&HashMap::from([(
                GENESIS.to_string(),
                ContentFingerprint::from_lexical_hash(7),
            )]))
            .expect_err("a diff must be refused"),
        ),
        (
            "semantic_index_diff",
            api.get_semantic_index_diff_from_lexical_hashes(&HashMap::from([(
                GENESIS.to_string(),
                7u64,
            )]))
            .expect_err("a diff must be refused"),
        ),
    ];

    for (operation, message) in refusals {
        assert!(
            message.contains(operation) && message.contains("read-only"),
            "{operation}: unhelpful refusal {message:?}"
        );
    }
    // Nothing was half-done: a refusal is not a failure state the caller has to recover
    // from.
    assert_eq!(fingerprint(&vectors), before);
}

/// Restart: the same directory opens again and answers the same query, with nothing
/// rebuilt and nothing written. This is what `vectors_persisted` is a claim about.
#[test]
fn a_restart_opens_the_same_set_without_writing_to_it() {
    let dir = TempDir::new("restart");
    let (model_path, vectors) = install(&dir);

    let before = fingerprint(&vectors);
    let (_, book, text) = LINES[1];
    let mut generations = Vec::new();
    for _ in 0..2 {
        let index = open_official(&vectors, &model_path);
        assert_eq!(index.set_info().slots_live, LINES.len() as u64);
        assert_eq!(index.book_count(), 2);
        generations.push(index.generation());
        let hit = &index
            .search(text, 2, None, &CancellationToken::new())
            .unwrap()[0];
        assert_eq!(hit.key, ChunkKey::of(text));
        assert_eq!((&*hit.records[0].book, hit.records[0].hint), (book, 1));
        assert_eq!(
            fingerprint(&vectors),
            before,
            "opening a set must not write to it"
        );
    }
    assert_eq!(generations[0], generations[1]);
}

/// What [`Foundational`] does when a search asks it for the foundational books alone.
#[derive(Clone, Copy)]
enum OnBase {
    Serve,
    Fail,
    Cancel,
}

/// The corpus's index with berachot among the foundational books.
struct Foundational {
    index: FakeResolver,
    on_base: OnBase,
}

fn foundational_facets(book: &str) -> Vec<String> {
    let mut facets = facets_of(book);
    if book == BERACHOT {
        facets.push("/base/משנה".to_string());
    }
    facets
}

impl CandidateResolver for Foundational {
    fn generation(&self) -> u64 {
        self.index.generation()
    }

    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        let Some(compiled) = filters.and_then(SearchFilters::compile) else {
            return Ok(None);
        };
        Ok(Some(
            [GENESIS, BERACHOT]
                .into_iter()
                .filter(|book| compiled.matches_book(book, &foundational_facets(book), false))
                .collect(),
        ))
    }

    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        if filters
            .and_then(|filters| filters.facets.as_deref())
            .is_some_and(is_foundational)
        {
            match self.on_base {
                OnBase::Serve => {}
                OnBase::Fail => {
                    return Err(ResolveError::Index {
                        reason: "the foundational books are unreadable".to_string(),
                    })
                }
                OnBase::Cancel => cancel.cancel(),
            }
        }
        let compiled = filters.and_then(SearchFilters::compile);
        let mut lines = self.index.resolve(hits, None, cancel)?;
        lines.retain(|line| {
            !compiled.as_ref().is_some_and(|compiled| {
                !compiled.matches_book(
                    &line.file_path,
                    &foundational_facets(&line.file_path),
                    false,
                )
            })
        });
        for line in &mut lines {
            line.facets = foundational_facets(&line.file_path).into();
        }
        Ok(lines)
    }
}

/// Over an installed set, the foundational query appends the foundational line the main
/// query did not reach and the bonus lifts it; if that query fails the main query's
/// candidates are served, and if it is cancelled the search is.
#[test]
fn the_foundational_query_appends_its_lines_and_only_a_cancellation_stops_the_search() {
    let dir = TempDir::new("foundational");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let (genesis_line, _, text) = LINES[0];
    let (berachot_line, _, _) = LINES[3];
    let params = HybridSearchParams {
        limit: 1,
        force_mode: Some(SearchMode::SemanticOnly),
        ranking: Some(RankingProfile {
            fusion_strategy: FusionStrategy::RRF { k: 60 },
            candidate_window_multiplier: 1.0,
            foundational_bonus: 0.002,
            foundational_candidate_share: 1.0,
            ..RankingProfile::default()
        }),
        ..Default::default()
    };
    let resolver = |on_base| Foundational {
        index: FakeResolver::of_the_corpus(),
        on_base,
    };
    let cancel = CancellationToken::new();

    let prepared = coordinator
        .prepare_semantic(text, &params, &resolver(OnBase::Serve), &cancel)
        .unwrap();
    assert!(prepared.healthy());
    assert_eq!(
        (
            prepared.top_k(),
            prepared.semantic_hits(),
            prepared.foundational_hits()
        ),
        (1, 1, 1)
    );
    let result = coordinator
        .fuse_prepared(vec![], prepared, &params, &cancel)
        .unwrap();
    assert_eq!(result.total_count, 2);
    let top = &result.results[0];
    assert_eq!((top.id, top.file_path.as_str()), (berachot_line, BERACHOT));
    assert_eq!(top.fused_score, 1.0 / 62.0 + 0.002);
    assert!(top.provenance.as_ref().unwrap().foundational);
    assert_eq!(result.telemetry.unwrap().foundational_candidates, 1);

    let prepared = coordinator
        .prepare_semantic(text, &params, &resolver(OnBase::Fail), &cancel)
        .unwrap();
    assert!(prepared.healthy());
    assert_eq!(prepared.foundational_hits(), 0);
    let result = coordinator
        .fuse_prepared(vec![], prepared, &params, &cancel)
        .unwrap();
    assert_eq!(result.total_count, 1);
    assert_eq!(result.results[0].id, genesis_line);
    assert_eq!(result.fallback_reason, None);

    let cancelled = CancellationToken::new();
    assert!(matches!(
        coordinator.prepare_semantic(text, &params, &resolver(OnBase::Cancel), &cancelled),
        Err(SemanticSearchError::Cancelled)
    ));
    let cancelled = CancellationToken::new();
    assert!(matches!(
        coordinator.search_cancellable(
            text,
            vec![],
            &params,
            &resolver(OnBase::Cancel),
            &cancelled
        ),
        Err(SemanticSearchError::Cancelled)
    ));
}

/// A passage embedded by an installed set's runtime lands on the vector built for its text.
#[test]
fn an_embedded_passage_lands_on_the_vector_built_for_its_text() {
    let dir = TempDir::new("embed_passages");
    let (model_path, vectors) = install(&dir);
    let index = open_official(&vectors, &model_path);
    let cancel = CancellationToken::new();
    let texts: Vec<&str> = LINES.iter().map(|(_, _, text)| *text).collect();
    let embedded = index.embed_passages(&texts, &cancel).unwrap();
    assert_eq!(embedded.len(), texts.len());
    for (vector, text) in embedded.iter().zip(&texts) {
        let hit = &index.search_hits(vector, 1, None, &cancel).unwrap()[0];
        assert_eq!(hit.key, ChunkKey::of(text));
        assert!(hit.score > 0.99, "{text}: {}", hit.score);
    }

    let coordinator = HybridCoordinator::with_official_index(index);
    assert_eq!(
        coordinator.embed_passages(&texts[..1], &cancel).unwrap(),
        embedded[..1]
    );
}

/// Several queries embedded together are each embedded as alone, bit for bit, whether the
/// embedding cache holds them or not.
#[test]
fn queries_embedded_together_are_each_embedded_alone() {
    let dir = TempDir::new("embed_queries");
    let (model_path, vectors) = install(&dir);
    let cancel = CancellationToken::new();
    let queries = [LINES[0].2, LINES[3].2, LINES[0].2, "שמע"];

    let cold = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let together = cold.embed_queries(&queries, &cancel).unwrap();
    let alone = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    for (vector, query) in together.iter().zip(queries) {
        assert_eq!(vector, &alone.embed_query_cached(query, &cancel).unwrap());
    }
    // Warm: every vector now comes from the cache, and is the same.
    assert_eq!(cold.embed_queries(&queries, &cancel).unwrap(), together);
    assert_eq!(alone.embed_queries(&queries, &cancel).unwrap(), together);
}

/// A coordinator scans several vectors in one pass as the set does, under the window
/// penalty it is given, and says which generation the hits' slots belong to.
#[test]
fn many_vector_hits_are_the_set_s_hits_for_each_vector() {
    use otzaria_semantic_search::config::profiles::DEFAULT_WINDOW_PENALTY;
    use otzaria_semantic_search::semantic::oxv::scan::ScanRequest;
    let dir = TempDir::new("vector_hits_many");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let cancel = CancellationToken::new();
    let queries: Vec<&str> = LINES.iter().map(|(_, _, text)| *text).collect();
    let embedded = coordinator.embed_queries(&queries, &cancel).unwrap();
    let views: Vec<&[f32]> = embedded.iter().map(Vec::as_slice).collect();

    let set = SegmentSet::open(&vectors).unwrap();
    let genesis: BookSet = [GENESIS].into_iter().collect();
    for books in [None, Some(&genesis)] {
        for top_k in [1, 3, 10] {
            let many = coordinator
                .vector_hits_many(&views, top_k, books, DEFAULT_WINDOW_PENALTY, &cancel)
                .unwrap();
            assert_eq!(many.generation, set.generation());
            let expected = set
                .scan_many(
                    &views,
                    &ScanRequest {
                        top_k,
                        books,
                        threads: 1,
                        window_penalty: DEFAULT_WINDOW_PENALTY,
                    },
                    &cancel,
                )
                .unwrap();
            assert_eq!(many.per_query, expected, "{books:?}, k {top_k}");
        }
    }
    // Each line's own text finds its own vector first.
    let many = coordinator
        .vector_hits_many(&views, 1, None, DEFAULT_WINDOW_PENALTY, &cancel)
        .unwrap();
    for (hits, text) in many.per_query.iter().zip(&queries) {
        assert_eq!(hits[0].key, ChunkKey::of(text));
    }
}

/// A host reads a book's slots, decodes them and scores them through the coordinator: the
/// decoded vectors rank as the scan does, the scores are the scan's, and slots of a
/// generation that is no longer open read as nothing rather than as other vectors.
#[test]
fn a_book_s_slots_decode_and_score_as_the_scan_reads_them() {
    use otzaria_semantic_search::config::profiles::DEFAULT_WINDOW_PENALTY;
    let dir = TempDir::new("book_slots");
    let (model_path, vectors) = install(&dir);
    let coordinator = HybridCoordinator::with_official_index(open_official(&vectors, &model_path));
    let cancel = CancellationToken::new();

    let book = coordinator.book_slots(GENESIS).unwrap();
    let genesis: Vec<&str> = LINES
        .iter()
        .filter(|(_, book, _)| *book == GENESIS)
        .map(|(_, _, text)| *text)
        .collect();
    assert_eq!(
        book.slots
            .iter()
            .map(|stored| stored.slot.key)
            .collect::<Vec<_>>(),
        genesis
            .iter()
            .map(|text| ChunkKey::of(text))
            .collect::<Vec<_>>(),
        "in the book's order"
    );
    assert_eq!(
        book.slots.iter().map(|s| s.hint).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert!(coordinator
        .book_slots("no/such/book.txt")
        .unwrap()
        .slots
        .is_empty());

    let slots: Vec<SlotRef> = book.slots.iter().map(|stored| stored.slot).collect();
    let query = coordinator.embed_queries(&[LINES[1].2], &cancel).unwrap();
    let query: Vec<&[f32]> = query.iter().map(Vec::as_slice).collect();
    let hits = coordinator
        .vector_hits_many(&query, 100, None, DEFAULT_WINDOW_PENALTY, &cancel)
        .unwrap();
    let scan_score = |slot: &SlotRef| {
        hits.per_query[0]
            .iter()
            .find(|hit| (hit.seg, hit.slot) == (slot.seg, slot.slot))
            .map(|hit| hit.score)
            .unwrap()
    };

    let decoded = coordinator.decode_slots(&slots, book.generation).unwrap();
    for (vector, slot) in decoded.iter().zip(&slots) {
        let vector = vector.as_ref().expect("a live slot decodes");
        let dot: f32 = vector.iter().zip(query[0]).map(|(a, b)| a * b).sum();
        assert!((dot - scan_score(slot)).abs() < 1e-4, "{slot:?}");
    }

    let scored = coordinator
        .score_slots_many(
            &query,
            &slots,
            book.generation,
            DEFAULT_WINDOW_PENALTY,
            &cancel,
        )
        .unwrap();
    for (score, slot) in scored[0].iter().zip(&slots) {
        assert_eq!(score.map(f32::to_bits), Some(scan_score(slot).to_bits()));
    }

    let stale = book.generation + 1;
    assert!(coordinator
        .decode_slots(&slots, stale)
        .unwrap()
        .iter()
        .all(Option::is_none));
    assert_eq!(
        coordinator
            .score_slots_many(&query, &slots, stale, DEFAULT_WINDOW_PENALTY, &cancel)
            .unwrap(),
        vec![vec![None; slots.len()]]
    );

    // Without a vector set there is nothing to read.
    let none = HybridCoordinator::new(None);
    assert!(matches!(
        none.book_slots(GENESIS),
        Err(SemanticSearchError::Config(_))
    ));
    assert!(matches!(
        none.vector_hits_many(&query, 1, None, DEFAULT_WINDOW_PENALTY, &cancel),
        Err(SemanticSearchError::Config(_))
    ));
}
