//! `semantic::ivf` against a real index, segment and queries, checked against Python FAISS.
//!
//! Ignored, and a no-op unless `OTZARIA_IVF_REAL=1`. Run it optimized:
//!
//! ```text
//! OTZARIA_IVF_REAL=1 OTZARIA_IVF_INDEX=…/X.ivf.faiss OTZARIA_IVF_SEGMENT=…/X.oxv \
//! OTZARIA_IVF_QUERIES=…/queries.f32 OTZARIA_IVF_REFERENCE=…/ref \
//! OTZARIA_IVF_OUT=…/scratch cargo test --release --test ivf_real_data -- --ignored --nocapture
//! ```
//!
//! `OTZARIA_IVF_REFERENCE` holds what Python FAISS 1.16.1 reports for the index: `sizes.u64`
//! (`invlists.list_size` of each list), `ids.i64` (`get_ids` of each list, concatenated),
//! and for the queries at `nprobe = 64`, `k = 80`: `labels.i64` and `distances.f32`.

use otzaria_semantic_search::semantic::ivf::layout::IvfLayout;
use otzaria_semantic_search::semantic::ivf::runs::{build_runs, Run, Runs};
use otzaria_semantic_search::semantic::oxv::reader::Segment;
use std::path::PathBuf;
use std::time::Instant;

const NPROBE: usize = 64;
const K: usize = 80;

fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set")))
}

fn read_le<const N: usize, T>(path: &PathBuf, decode: fn([u8; N]) -> T) -> Vec<T> {
    std::fs::read(path)
        .unwrap()
        .as_chunks::<N>()
        .0
        .iter()
        .map(|b| decode(*b))
        .collect()
}

#[test]
#[ignore = "needs a real index, segment and FAISS reference; set OTZARIA_IVF_REAL=1"]
fn a_real_index_reads_scores_and_maps_as_faiss_does() {
    if std::env::var("OTZARIA_IVF_REAL").as_deref() != Ok("1") {
        return;
    }
    let reference = env_path("OTZARIA_IVF_REFERENCE");
    let out = env_path("OTZARIA_IVF_OUT");

    let started = Instant::now();
    let layout = IvfLayout::open(&env_path("OTZARIA_IVF_INDEX")).unwrap();
    println!(
        "open: {:?} — d {}, {} vectors, {} lists, by_residual {}",
        started.elapsed(),
        layout.dim(),
        layout.ntotal(),
        layout.nlist(),
        layout.by_residual()
    );
    let d = layout.dim();

    // Lists and ids, as FAISS reports them.
    let sizes = read_le(&reference.join("sizes.u64"), u64::from_le_bytes);
    assert_eq!(sizes.len(), layout.nlist());
    let ids = std::fs::read(reference.join("ids.i64")).unwrap();
    let mut at = 0;
    for (list, size) in sizes.iter().enumerate() {
        assert_eq!(layout.list_len(list) as u64, *size, "list {list}");
        let len = layout.ids_range(list).len();
        assert!(
            ids[at..at + len] == ids_bytes(&layout, list)[..],
            "list {list}'s ids"
        );
        at += len;
    }
    assert_eq!(at, ids.len());
    println!(
        "sizes and ids of all {} lists equal FAISS's",
        layout.nlist()
    );

    // Each slot's place, to find FAISS's labels in the lists.
    let mut place = vec![(u32::MAX, u32::MAX); layout.ntotal() as usize];
    for list in 0..layout.nlist() {
        for (offset, id) in layout.ids(list).iter().enumerate() {
            place[id as usize] = (list as u32, offset as u32);
        }
    }

    // FAISS's top 80 at nprobe 64, scored one by one.
    let queries = read_le(&env_path("OTZARIA_IVF_QUERIES"), f32::from_le_bytes);
    let labels = read_le(&reference.join("labels.i64"), i64::from_le_bytes);
    let distances = read_le(&reference.join("distances.f32"), f32::from_le_bytes);
    let mut worst = 0f32;
    let (mut overlap, mut total) = (0usize, 0usize);
    let mut scan_time = std::time::Duration::ZERO;
    let mut scanned = 0usize;
    for (q, query) in queries.chunks_exact(d).enumerate() {
        let scorer = layout.scorer(query).unwrap();
        for (label, distance) in labels[q * K..(q + 1) * K]
            .iter()
            .zip(&distances[q * K..(q + 1) * K])
        {
            if *label < 0 {
                continue;
            }
            let (list, offset) = place[*label as usize];
            let mut score = Vec::new();
            scorer.score_run(list as usize, offset as usize, 1, &mut score);
            worst = worst.max((score[0] - distance).abs());
        }
        // The same search, done here: the 64 nearest centroids, every code in their lists.
        let mut coarse: Vec<(f32, usize)> = (0..layout.nlist())
            .map(|list| {
                let c = layout.centroid(list);
                (query.iter().zip(&c).map(|(a, b)| a * b).sum::<f32>(), list)
            })
            .collect();
        coarse.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut scored: Vec<(f32, i64)> = Vec::new();
        let mut scores = Vec::new();
        for &(_, list) in &coarse[..NPROBE] {
            scores.clear();
            let started = Instant::now();
            scorer.score_run(list, 0, layout.list_len(list), &mut scores);
            scan_time += started.elapsed();
            scanned += scores.len();
            scored.extend(scores.iter().copied().zip(layout.ids(list).iter()));
        }
        scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let ours: std::collections::HashSet<i64> = scored[..K].iter().map(|s| s.1).collect();
        overlap += labels[q * K..(q + 1) * K]
            .iter()
            .filter(|label| ours.contains(label))
            .count();
        total += K;
    }
    println!(
        "{} queries: FAISS's top {K} rescored, worst |difference| {worst:e}; our own nprobe \
         {NPROBE} search agrees on {overlap}/{total} of its top {K}; its lists scored in {:?} a \
         query, {:.1} ns a vector, one thread",
        queries.len() / d,
        scan_time / (queries.len() / d) as u32,
        scan_time.as_nanos() as f64 / scanned as f64
    );
    assert!(worst < 1e-5, "worst difference {worst}");
    assert!(overlap as f64 >= 0.999 * total as f64);

    // The runs table.
    let segment = Segment::open(&env_path("OTZARIA_IVF_SEGMENT")).unwrap();
    let started = Instant::now();
    let runs = build_runs(&layout, &segment).unwrap();
    let build = started.elapsed();
    let path = out.join("real.ivf.runs");
    runs.write(&path).unwrap();
    let started = Instant::now();
    let opened = Runs::open(&path, &layout, &segment).unwrap();
    let open = started.elapsed();
    let started = Instant::now();
    opened.verify(&layout, &segment).unwrap();
    let verify = started.elapsed();
    assert_eq!(opened.all(), runs.all());
    let covered: u64 = runs.all().iter().map(|r| u64::from(r.count)).sum();
    let records = u64::from(segment.slot_count()) + u64::from(segment.extra_count());
    // Each book's distinct slots: its primary range, and extras outside it, once each.
    let mut distinct = 0u64;
    for book in segment.books() {
        let mut outside: Vec<u32> = book
            .extras
            .clone()
            .map(|e| segment.extra(e).0)
            .filter(|slot| !book.slots.contains(slot))
            .collect();
        outside.sort_unstable();
        outside.dedup();
        distinct += u64::from(book.slots.end - book.slots.start) + outside.len() as u64;
    }
    println!(
        "runs: {} books, {} runs, {} bytes, built in {build:?}, opened in {open:?}, \
         verified in {verify:?}; they cover {covered} slots for {records} records ({} slots a book reaches \
         twice)",
        runs.book_count(),
        runs.run_count(),
        std::fs::metadata(&path).unwrap().len(),
        records - covered
    );
    assert_eq!(covered, distinct);

    // Narrow-filter exact scans, warm, at a few book sizes.
    let query = &queries[..d];
    let scorer = layout.scorer(query).unwrap();
    let reach = |b: usize| {
        runs.runs_of(b)
            .iter()
            .map(|r| r.count as usize)
            .sum::<usize>()
    };
    for target in [100usize, 2_000, 50_000] {
        let book = (0..runs.book_count())
            .min_by_key(|&b| reach(b).abs_diff(target))
            .unwrap();
        let book_runs: &[Run] = runs.runs_of(book);
        let vectors = reach(book);
        let mut scores = Vec::with_capacity(vectors);
        scorer.score_runs(book_runs, &mut scores);
        let rounds = (2_000_000 / vectors.max(1)).clamp(3, 2_000);
        let started = Instant::now();
        for _ in 0..rounds {
            scores.clear();
            scorer.score_runs(book_runs, &mut scores);
            std::hint::black_box(&scores);
        }
        let each = started.elapsed() / rounds as u32;
        println!(
            "book {book}: {vectors} vectors in {} runs over {} lists — {each:?} a scan, {:.1} \
             ns a vector",
            book_runs.len(),
            {
                let mut lists: Vec<u32> = book_runs.iter().map(|r| r.list).collect();
                lists.dedup();
                lists.len()
            },
            each.as_nanos() as f64 / vectors as f64
        );
    }
}

fn ids_bytes(layout: &IvfLayout, list: usize) -> Vec<u8> {
    layout.ids(list).iter().flat_map(i64::to_le_bytes).collect()
}
