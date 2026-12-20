//! The ONNX backend on a device: Android through `adb`, the iOS simulator through
//! `xcrun simctl spawn`, or the desktop it was built on, as a baseline. Self-contained, so
//! it runs where `cargo test` cannot reach the repository's paths.
//!
//! ```text
//! onnx_device_smoke fixture <dir>        # tests/data/onnx_fixture copied to <dir>:
//!                                        # ids exactly, vectors against the Python
//!                                        # reference, then index and search a book
//! onnx_device_smoke model <graph> <out.json> [threads] [runs] [no-kleidiai]
//!                                        # a real graph (tokenizer.json beside it):
//!                                        # load time, query latency by length, peak
//!                                        # RSS, and every vector written to <out.json>
//! onnx_device_smoke compare <a.json> <b.json>
//!                                        # ids equal; cosine per vector, worst first
//! ```
//!
//! The runtime comes from where the backend always looks: `OTZARIA_ONNX_RUNTIME`, else on
//! desktop beside the graph and on Android the soname `libonnxruntime.so` (with
//! `LD_LIBRARY_PATH` under `adb shell`); iOS links it.

#[cfg(all(
    feature = "onnx-backend",
    any(
        all(
            target_os = "macos",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "linux",
            target_env = "gnu",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "windows",
            target_env = "msvc",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "android",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "x86_64",
                target_arch = "x86"
            )
        ),
        all(target_os = "ios", target_arch = "aarch64")
    )
))]
mod smoke {
    use otzaria_semantic_search::semantic::backend::{EmbeddingBackend, Pooling};
    use otzaria_semantic_search::semantic::embedding::cpu_description;
    use otzaria_semantic_search::semantic::engine::{SemanticConfig, SemanticEngine};
    use otzaria_semantic_search::semantic::onnx_backend::{OnnxBackend, OnnxBackendConfig};
    use otzaria_semantic_search::semantic::store::VectorStoreConfig;
    use otzaria_semantic_search::semantic::types::{BookForIndexing, BookLine};
    use serde_json::{json, Value};
    use std::path::Path;
    use std::time::Instant;

    type Outcome = Result<(), String>;

    pub fn main() -> Outcome {
        let args: Vec<String> = std::env::args().skip(1).collect();
        match args
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .as_slice()
        {
            ["fixture", dir] => fixture(Path::new(dir)),
            ["model", graph, out, rest @ ..] => {
                let threads = rest.first().map_or(Ok(1), |v| v.parse()).map_err(err)?;
                let runs = rest.get(1).map_or(Ok(20), |v| v.parse()).map_err(err)?;
                let no_kleidiai = rest.get(2) == Some(&"no-kleidiai");
                model(Path::new(graph), Path::new(out), threads, runs, no_kleidiai)
            }
            ["compare", a, b] => compare(Path::new(a), Path::new(b)),
            _ => Err(
                "usage: fixture <dir> | model <graph> <out.json> [threads] [runs] [no-kleidiai] | \
                      compare <a.json> <b.json>"
                    .into(),
            ),
        }
    }

    fn err(e: impl std::fmt::Display) -> String {
        e.to_string()
    }

    fn read_json(path: &Path) -> Result<Value, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_slice(&bytes).map_err(err)
    }

    fn open(
        graph: &Path,
        max_tokens: usize,
        threads: usize,
        no_kleidiai: bool,
    ) -> Result<OnnxBackend, String> {
        let tokenizer = graph.with_file_name("tokenizer.json");
        OnnxBackend::open_with_kernel_policy(
            graph,
            &tokenizer,
            max_tokens,
            Pooling::InGraph,
            &OnnxBackendConfig {
                intra_threads: threads,
                sessions: 1,
            },
            None,
            no_kleidiai,
        )
        .map_err(err)
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let dot: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        dot / (norm(a) * norm(b))
    }

    fn floats(value: &Value) -> Vec<f32> {
        value
            .as_array()
            .map(|v| {
                v.iter()
                    .filter_map(Value::as_f64)
                    .map(|x| x as f32)
                    .collect()
            })
            .unwrap_or_default()
    }

    fn ids(value: &Value) -> Vec<u32> {
        value
            .as_array()
            .map(|v| {
                v.iter()
                    .filter_map(Value::as_u64)
                    .map(|x| x as u32)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Peak resident memory, in MiB.
    fn peak_rss_mib() -> Option<f64> {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let status = std::fs::read_to_string("/proc/self/status").ok()?;
            let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
            let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
            Some(kib / 1024.0)
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            // `struct rusage`: two `timeval`s, then `ru_maxrss` (bytes on Apple).
            extern "C" {
                fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
            }
            let mut usage = [0i64; 18];
            // SAFETY: RUSAGE_SELF into a buffer the size of `struct rusage` on 64-bit Apple.
            (unsafe { getrusage(0, &mut usage) } == 0).then(|| usage[4] as f64 / 1048576.0)
        }
        #[cfg(target_os = "windows")]
        {
            None
        }
    }

    fn fixture(dir: &Path) -> Outcome {
        let expected = read_json(&dir.join("expected.json"))?;
        let graph = dir.join("dynamic.onnx");
        let mut worst = 1.0f64;
        let cases = expected["cases"]
            .as_array()
            .ok_or("expected.json has no cases")?;
        for case in cases {
            let name = case["name"].as_str().unwrap_or("?");
            let text = case["text"].as_str().ok_or("a case without text")?;
            let cap = case["max_tokens"]
                .as_u64()
                .ok_or("a case without max_tokens")? as usize;
            let backend = open(&graph, cap, 1, false)?;
            let produced = backend.tokenize(text).map_err(err)?;
            if produced != ids(&case["token_ids"]) {
                return Err(format!(
                    "{name}: token ids {produced:?} differ from the reference"
                ));
            }
            let vector = backend.embed_batch_raw(&[text]).map_err(err)?.remove(0);
            worst = worst.min(cosine(&vector, &floats(&case["vector"])));
        }
        println!(
            "fixture: {} cases, ids identical, worst cosine {worst:.7}",
            cases.len()
        );
        if worst < 0.99999 {
            return Err(format!("worst cosine {worst} is below 0.99999"));
        }
        search(dir)
    }

    /// The engine's own path: index a book through the backend, then search it.
    fn search(dir: &Path) -> Outcome {
        let root = std::env::temp_dir().join(format!("onnx_device_smoke_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let model_dir = root.join("model");
        std::fs::create_dir_all(&model_dir).map_err(err)?;
        for file in ["dynamic.onnx", "tokenizer.json"] {
            std::fs::copy(dir.join(file), model_dir.join(file)).map_err(err)?;
        }
        let semantic = root.join("semantic");
        let config = SemanticConfig {
            root_dir: semantic.clone(),
            model_path: model_dir.join("dynamic.onnx"),
            embedding_model_id: "onnx-fixture".to_string(),
            embedding_dim: 4,
            pooling: "in-graph".to_string(),
            embedding_max_tokens: 32,
            model_quantization: "fp32".to_string(),
            store: VectorStoreConfig {
                db_path: semantic.join("vectors"),
                embedding_dim: 4,
                collection_name: "chunks".to_string(),
            },
            ..Default::default()
        };
        let mut engine = SemanticEngine::open(config).map_err(err)?;
        engine.load_model().map_err(err)?;
        let texts = [
            "the quick brown fox",
            "jumps over the lazy dog",
            "hello world",
        ];
        let book = BookForIndexing {
            source_book_key: "smoke".to_string(),
            title: "smoke".to_string(),
            content_fingerprint: 1,
            is_pdf: false,
            topics: "/smoke".to_string(),
            extra_facets: Vec::new(),
            lines: texts
                .iter()
                .enumerate()
                .map(|(i, text)| BookLine {
                    line_id: i as u64,
                    section_id: 0,
                    text: (*text).to_string(),
                    semantic_text: None,
                    semantic_notes: Vec::new(),
                    line_hash: i as u64 + 1,
                    reference: format!("smoke {i}"),
                    segment: i as u64,
                })
                .collect(),
        };
        engine.index_book(&book).map_err(err)?;
        let hits = engine.search("brown fox", 3, None).map_err(err)?;
        let _ = std::fs::remove_dir_all(&root);
        if hits.is_empty() {
            return Err("the search found nothing".into());
        }
        let scores: Vec<f32> = hits.iter().map(|h| h.similarity_score).collect();
        if scores.windows(2).any(|w| w[0] < w[1]) || scores.iter().any(|s| !s.is_finite()) {
            return Err(format!("scores out of order or not finite: {scores:?}"));
        }
        println!("search: {} hit(s), scores {scores:?}", hits.len());
        Ok(())
    }

    /// Query-shaped inputs at the lengths that matter, plus every fixture text.
    fn model_inputs() -> Vec<String> {
        let mut inputs: Vec<String> = [
            "[QUERY] בראשית ברא אלהים",
            "[QUERY] מה הדין במי ששכח לומר יעלה ויבוא בברכת המזון",
            "[QUERY] who wrote the commentary on the Torah",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let words = "ויאמר אלהים יהי אור ויהי אור וירא את האור כי טוב ויבדל בין האור ובין החשך";
        for repeat in [1usize, 2, 4, 8, 16] {
            inputs.push(format!("[QUERY] {}", vec![words; repeat].join(" ")));
        }
        inputs
    }

    fn model(graph: &Path, out: &Path, threads: usize, runs: usize, no_kleidiai: bool) -> Outcome {
        let started = Instant::now();
        let backend = open(graph, 256, threads, no_kleidiai)?;
        let load_ms = started.elapsed().as_secs_f64() * 1e3;
        let rss_after_load = peak_rss_mib();
        let mut cases = Vec::new();
        for text in model_inputs() {
            let ids = backend.tokenize(&text).map_err(err)?;
            let vector = backend
                .embed_batch_raw(&[text.as_str()])
                .map_err(err)?
                .remove(0);
            let mut times: Vec<f64> = (0..runs)
                .map(|_| {
                    let t = Instant::now();
                    backend
                        .embed_batch_raw(&[text.as_str()])
                        .map(|_| t.elapsed())
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(err)?
                .into_iter()
                .map(|d| d.as_secs_f64() * 1e3)
                .collect();
            times.sort_by(f64::total_cmp);
            let p50 = times[times.len() / 2];
            let p90 = times[(times.len() * 9 / 10).min(times.len() - 1)];
            println!(
                "{:>4} tokens: p50 {p50:8.2} ms  p90 {p90:8.2} ms",
                ids.len()
            );
            cases.push(json!({ "text": text, "ids": ids, "vector": vector, "p50_ms": p50 }));
        }
        let report = json!({
            "target": std::env::consts::ARCH.to_string() + "-" + std::env::consts::OS,
            "cpu": cpu_description(),
            "threads": threads,
            "no_kleidiai": no_kleidiai,
            "load_ms": load_ms,
            "peak_rss_mib_after_load": rss_after_load,
            "peak_rss_mib": peak_rss_mib(),
            "cases": cases,
        });
        println!(
            "load {load_ms:.0} ms, peak RSS {:.1} MiB after load, {:.1} MiB at the end, {} \
             thread(s), {}",
            rss_after_load.unwrap_or(f64::NAN),
            peak_rss_mib().unwrap_or(f64::NAN),
            threads,
            cpu_description()
        );
        std::fs::write(out, serde_json::to_vec_pretty(&report).map_err(err)?).map_err(err)
    }

    fn compare(a: &Path, b: &Path) -> Outcome {
        let (a, b) = (read_json(a)?, read_json(b)?);
        let empty = Vec::new();
        let (ca, cb) = (
            a["cases"].as_array().unwrap_or(&empty),
            b["cases"].as_array().unwrap_or(&empty),
        );
        if ca.len() != cb.len() || ca.is_empty() {
            return Err(format!("{} cases against {}", ca.len(), cb.len()));
        }
        let mut rows = Vec::new();
        for (x, y) in ca.iter().zip(cb) {
            if ids(&x["ids"]) != ids(&y["ids"]) {
                return Err(format!("token ids differ for {:?}", x["text"]));
            }
            let (vx, vy) = (floats(&x["vector"]), floats(&y["vector"]));
            let max_abs = vx
                .iter()
                .zip(&vy)
                .map(|(p, q)| (p - q).abs())
                .fold(0f32, f32::max);
            rows.push((cosine(&vx, &vy), max_abs, ids(&x["ids"]).len()));
        }
        rows.sort_by(|p, q| p.0.total_cmp(&q.0));
        println!(
            "{} ({}) against {} ({})",
            a["target"], a["cpu"], b["target"], b["cpu"]
        );
        for (cos, max_abs, tokens) in &rows {
            println!("{tokens:>4} tokens: cosine {cos:.7}, max |d| {max_abs:.2e}");
        }
        Ok(())
    }
}

#[cfg(all(
    feature = "onnx-backend",
    any(
        all(
            target_os = "macos",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "linux",
            target_env = "gnu",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "windows",
            target_env = "msvc",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "android",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "x86_64",
                target_arch = "x86"
            )
        ),
        all(target_os = "ios", target_arch = "aarch64")
    )
))]
fn main() {
    env_logger_free_init();
    if let Err(e) = smoke::main() {
        eprintln!("FAILED: {e}");
        std::process::exit(1);
    }
}

/// Warnings from the runtime go to stderr: there is no logger crate in this build.
#[allow(dead_code)]
fn env_logger_free_init() {
    struct Stderr;
    impl log::Log for Stderr {
        fn enabled(&self, metadata: &log::Metadata) -> bool {
            metadata.level() <= log::Level::Warn
        }
        fn log(&self, record: &log::Record) {
            if self.enabled(record.metadata()) {
                eprintln!("[{}] {}", record.level(), record.args());
            }
        }
        fn flush(&self) {}
    }
    let _ = log::set_logger(&Stderr).map(|()| log::set_max_level(log::LevelFilter::Warn));
}

#[cfg(not(all(
    feature = "onnx-backend",
    any(
        all(
            target_os = "macos",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "linux",
            target_env = "gnu",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "windows",
            target_env = "msvc",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(
            target_os = "android",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "x86_64",
                target_arch = "x86"
            )
        ),
        all(target_os = "ios", target_arch = "aarch64")
    )
)))]
fn main() {
    eprintln!("onnx_device_smoke needs --features onnx-backend on a target with the backend");
    std::process::exit(2);
}
