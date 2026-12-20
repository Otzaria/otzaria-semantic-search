//! A synthetic set at the real library's scale, and the retrain installed into it with its
//! peak memory measured (requirement 9, docs/REQUIREMENTS.md). Peak memory depends on the
//! set's scale — slots, lists, code size — not on what the vectors say, so the codes are
//! random bytes of the library's codec.
//!
//! ```text
//! retrain-memory gen <dir> [slots] [delta slots]   base.oxv/.json and delta.oxv/.json
//! retrain-memory vlbase <set> <base.oxv> <base.json> <scratch>
//!                                                  the base stripped and installed vectorless
//! retrain-memory delta <set> <delta.oxv> <delta.json> <index>
//! retrain-memory retrain <set> <id.retrain.json> [budget]
//!                                                  one JSON line of what it took
//! ```

use otzaria_semantic_search::cancellation::CancellationToken;
use otzaria_semantic_search::distribution::package::PackageKind;
use otzaria_semantic_search::semantic::chunk_key::ChunkKey;
use otzaria_semantic_search::semantic::ivf::layout::IvfLayout;
use otzaria_semantic_search::semantic::ivf::strip::strip_beside;
use otzaria_semantic_search::semantic::oxv::codec::Codec;
use otzaria_semantic_search::semantic::oxv::reader::Segment;
use otzaria_semantic_search::semantic::oxv::writer::{SegmentBuilder, SegmentSpec};
use otzaria_semantic_search::semantic::segment_set::{
    install_package_with_ivf, InstallExpectation, InstallSource, IvfFiles, ReleaseIvf,
    ReleaseManifest, ReleaseSegment, RetrainFiles, RetrainManifest,
};
use otzaria_semantic_search::semantic::versioning::{IndexVersion, VectorProvenance};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

const DIM: usize = 256;
const SLOTS: u32 = 11_532_847;
const DELTA: u32 = 337_665;
const PER_BOOK: u32 = 600;

fn identity() -> IndexVersion {
    serde_json::from_value(serde_json::json!({
        "text": {"line_text_version": 1, "key_version": 1},
        "model": {
            "family_id": "synthetic/retrain-memory",
            "tokenizer_checksum": "1".repeat(64),
            "embedding_dim": DIM,
            "pooling": "in-graph",
            "max_tokens": 512,
            "query_max_tokens": 128,
            "embedding_text_version": 1,
            "normalization_version": 1,
            "chunking_identity": 1,
            "query_packages": [
                {"checksum": "2".repeat(64), "quantization": "int8"},
                {"checksum": "3".repeat(64), "quantization": "fp32"}
            ]
        },
        "store": {
            "backend_id": "otzaria-oxv",
            "store_format_version": 3,
            "vector_precision": "rot192-i8i4",
            "vector_normalization": "rot-head-source-norm-v1"
        }
    }))
    .expect("an identity")
}

fn provenance() -> VectorProvenance {
    serde_json::from_value(serde_json::json!({
        "passage_package": {"checksum": "3".repeat(64), "quantization": "fp32"},
        "worker": {"backend": "synthetic", "device": "cpu"}
    }))
    .expect("a provenance")
}

/// xorshift64*: the same bytes on every run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn fill(&mut self, out: &mut [u8]) {
        for chunk in out.chunks_mut(8) {
            let bytes = self.next().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }

    fn unit(&mut self) -> Vec<f32> {
        let v: Vec<f32> = (0..DIM)
            .map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5)
            .collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.into_iter().map(|x| x / norm).collect()
    }
}

fn key(n: u64) -> ChunkKey {
    ChunkKey::of(&format!("synthetic line {n}"))
}

/// A segment of `slots` slots in books of [`PER_BOOK`], slot `s` key `first + s`; every
/// tenth book also names five slots of the book before it, as extras.
fn write(path: &Path, kind: PackageKind, codec: &Codec, first: u64, slots: u32, seed: u64) -> String {
    let (from, to) = match kind {
        PackageKind::Base => (0, 1),
        _ => (1, 2),
    };
    let spec = SegmentSpec {
        kind,
        identity_digest: identity().identity_digest(),
        from_library_version: from,
        to_library_version: to,
        library_release_tag: format!("v{to}-20261220000000"),
    };
    let mut builder = SegmentBuilder::new(spec, codec.clone());
    builder.set_format_version(3).expect("format 3");
    let mut start = 0u32;
    let mut book = 0u32;
    while start < slots {
        let end = (start + PER_BOOK).min(slots);
        let primary: Vec<(ChunkKey, u32)> = (start..end)
            .map(|s| (key(first + u64::from(s)), s - start))
            .collect();
        let extras: Vec<(u32, u32)> = if book % 10 == 9 {
            (0..5).map(|i| (PER_BOOK + i, start - PER_BOOK + i)).collect()
        } else {
            Vec::new()
        };
        builder
            .add_book_windowed(&format!("book:{book:06}"), &primary, &[], &extras, &[])
            .expect("a book");
        start = end;
        book += 1;
    }
    let mut sink = builder.write(path).expect("a segment file");
    let mut random = Random(seed);
    let mut code = vec![0u8; codec.bytes_per_vector()];
    for _ in 0..slots {
        random.fill(&mut code);
        let scale = codec.has_vector_scales().then_some(1.0);
        sink.push_encoded(&code, scale).expect("a vector");
    }
    let written = sink.finish().expect("a finished segment");
    ReleaseManifest::for_segment(
        &written,
        &identity(),
        codec.params_sha256(),
        provenance(),
        "2026-12-20T00:00:00Z".to_string(),
    )
    .to_json()
}

fn gen(args: &[String]) {
    let dir = Path::new(&args[2]);
    let slots: u32 = args.get(3).map_or(SLOTS, |s| s.parse().unwrap());
    let delta: u32 = args.get(4).map_or(DELTA, |s| s.parse().unwrap());
    std::fs::create_dir_all(dir).unwrap();
    let mut random = Random(7);
    let sample: Vec<Vec<f32>> = (0..20_000).map(|_| random.unit()).collect();
    let rows: Vec<&[f32]> = sample.iter().map(Vec::as_slice).collect();
    let codec = Codec::fit_rot_i8i4(&rows, 192, 64).unwrap();
    let started = Instant::now();
    let base = write(&dir.join("base.oxv"), PackageKind::Base, &codec, 0, slots, 11);
    std::fs::write(dir.join("base.json"), base).unwrap();
    // The delta ships most of its keys again, as the real one does, and some new ones.
    let again = delta - delta / 10;
    let first = u64::from(slots - again);
    let json = write(&dir.join("delta.oxv"), PackageKind::Delta, &codec, first, delta, 13);
    std::fs::write(dir.join("delta.json"), json).unwrap();
    println!(
        "generated {slots} + {delta} slots in {:.1}s",
        started.elapsed().as_secs_f64()
    );
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha_size(path: &Path) -> (String, u64) {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path).unwrap();
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut size = 0u64;
    loop {
        let read = file.read(&mut buffer).unwrap();
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        size += read as u64;
    }
    (hex(&hasher.finalize()), size)
}

fn with_ivf(manifest: &mut ReleaseManifest, index: &Path) {
    let (sha256, size) = sha_size(index);
    let nlist = IvfLayout::open(index).unwrap().nlist() as u32;
    manifest.ivf = Some(ReleaseIvf {
        index: ReleaseSegment { sha256, size },
        nlist,
        rotation: None,
        base_segment_id: None,
    });
}

fn install(set: &Path, segment: &Path, mut manifest: ReleaseManifest, index: &Path) {
    with_ivf(&mut manifest, index);
    let json = manifest.to_json();
    install_package_with_ivf(
        set,
        &InstallSource {
            segment,
            manifest_json: &json,
        },
        &IvfFiles {
            index,
            rotation: None,
        },
        &InstallExpectation {
            identity: manifest.identity.clone(),
            published_manifest_sha256: None,
        },
        &CancellationToken::new(),
    )
    .unwrap();
}

fn vlbase(args: &[String]) {
    let (set, segment, json, scratch) = (
        Path::new(&args[2]),
        Path::new(&args[3]),
        &args[4],
        Path::new(&args[5]),
    );
    let mut manifest: ReleaseManifest =
        serde_json::from_str(&std::fs::read_to_string(json).unwrap()).unwrap();
    std::fs::create_dir_all(scratch).unwrap();
    let stripped = strip_beside(&Segment::open(segment).unwrap(), scratch).unwrap();
    manifest.segment_id = hex(&stripped.segment.segment_id);
    manifest.segment = ReleaseSegment {
        sha256: hex(&stripped.segment.sha256),
        size: stripped.segment.size,
    };
    manifest.package_digest = manifest.package().digest();
    install(set, &stripped.segment.path, manifest, &stripped.index);
    println!("{}", stripped.segment.path.display());
}

fn delta(args: &[String]) {
    let manifest: ReleaseManifest =
        serde_json::from_str(&std::fs::read_to_string(&args[4]).unwrap()).unwrap();
    install(
        Path::new(&args[2]),
        Path::new(&args[3]),
        manifest,
        Path::new(&args[5]),
    );
}

/// The process's peak resident set: mapped file pages counted.
fn peak_rss() -> u64 {
    #[cfg(target_os = "linux")]
    {
        status_kb("VmHWM") * 1024
    }
    #[cfg(target_os = "macos")]
    {
        // SAFETY: a plain query of this process.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        usage.ru_maxrss as u64
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::ProcessStatus::{
            GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a plain query of this process into a struct of its size.
        unsafe {
            let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
            let size = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size);
            counters.PeakWorkingSetSize as u64
        }
    }
}

#[cfg(target_os = "linux")]
fn status_kb(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{field}:")))
        .and_then(|rest| rest.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

/// This process's cgroup (v2) file `name`, when it is in one.
#[cfg(target_os = "linux")]
fn cgroup(name: &str) -> Option<String> {
    let line = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = line.lines().find_map(|line| line.strip_prefix("0::"))?;
    std::fs::read_to_string(format!("/sys/fs/cgroup{path}/{name}")).ok()
}

fn retrain(args: &[String]) {
    let (set, manifest_path) = (Path::new(&args[2]), Path::new(&args[3]));
    let budget: usize = args.get(4).map_or(64 << 20, |b| b.parse().unwrap());
    let json = std::fs::read_to_string(manifest_path).unwrap();
    let manifest: RetrainManifest = serde_json::from_str(&json).unwrap();
    let at = |name: &str| manifest_path.parent().unwrap().join(name);
    let (centroids, assignment) = (at(&manifest.centroids.file), at(&manifest.assignment.file));
    let files = RetrainFiles {
        manifest_json: &json,
        centroids: &centroids,
        assignment: &assignment,
    };
    // RssAnon and RssFile sampled every 100 ms (Linux).
    let (anon, file, done) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
    let started = Instant::now();
    let report = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                #[cfg(target_os = "linux")]
                {
                    anon.fetch_max(status_kb("RssAnon") * 1024, Ordering::Relaxed);
                    file.fetch_max(status_kb("RssFile") * 1024, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        });
        let cancel = CancellationToken::new();
        #[cfg(not(feature = "baseline"))]
        let report =
            otzaria_semantic_search::semantic::segment_set::install_ivf_retrain_within(
                set, &files, None, budget, &cancel,
            );
        #[cfg(feature = "baseline")]
        let report = {
            let _ = budget;
            otzaria_semantic_search::semantic::segment_set::install_ivf_retrain(
                set, &files, None, None, &cancel,
            )
        };
        done.store(true, Ordering::Relaxed);
        report.unwrap()
    });
    let elapsed = started.elapsed().as_secs_f64();
    #[cfg(target_os = "linux")]
    let (cgroup_peak, events) = (
        cgroup("memory.peak").and_then(|s| s.trim().parse::<u64>().ok()),
        cgroup("memory.events").map(|s| s.split_whitespace().collect::<Vec<_>>().join(" ")),
    );
    #[cfg(not(target_os = "linux"))]
    let (cgroup_peak, events): (Option<u64>, Option<String>) = (None, None);
    println!(
        "{}",
        serde_json::json!({
            "elapsed_s": (elapsed * 10.0).round() / 10.0,
            "peak_rss_mb": peak_rss() as f64 / 1048576.0,
            "rss_anon_peak_mb": anon.load(Ordering::Relaxed) as f64 / 1048576.0,
            "rss_file_peak_mb": file.load(Ordering::Relaxed) as f64 / 1048576.0,
            "cgroup_peak_mb": cgroup_peak.map(|b| b as f64 / 1048576.0),
            "cgroup_events": events,
            "budget_mb": budget >> 20,
            "segments": report.segments_before,
            "slots": report.slots,
            "generation": report.generation,
            "max_over_mean": [report.max_over_mean_before, report.max_over_mean_after],
        })
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("gen") => gen(&args),
        Some("vlbase") => vlbase(&args),
        Some("delta") => delta(&args),
        Some("retrain") => retrain(&args),
        _ => {
            eprintln!("usage: retrain-memory gen|vlbase|delta|retrain …");
            std::process::exit(2);
        }
    }
}
