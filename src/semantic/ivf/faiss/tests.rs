use super::*;
use crate::semantic::oxv::testing::TempDir;

const DIM: usize = 16;
const NLIST: usize = 16;
const N: usize = 2_000;

/// Unit vectors from a fixed LCG, so every run builds the same index.
fn vectors(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n * DIM);
    for _ in 0..n {
        let row: Vec<f32> = (0..DIM)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect();
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        out.extend(row.iter().map(|x| x / norm));
    }
    out
}

/// An in-memory index built through the C API, freed on drop.
struct Built(NonNull<sys::FaissIndex>);

impl Built {
    /// `description` over [`vectors`], ids = slots (offset by `id_base`).
    fn new(description: &str, metric: c_int, id_base: i64) -> Self {
        let description = CString::new(description).unwrap();
        let mut raw = ptr::null_mut();
        unsafe {
            check(sys::faiss_index_factory(
                &mut raw,
                DIM as c_int,
                description.as_ptr(),
                metric,
            ))
            .unwrap();
            Self::filled(raw, id_base)
        }
    }

    /// `IVF{NLIST},SQ8` over [`vectors`], coding the vectors themselves.
    fn non_residual() -> Self {
        unsafe { Self::filled(new_test_index_non_residual(DIM, NLIST), 0) }
    }

    /// `raw` trained on and holding [`vectors`], ids = slots (offset by `id_base`).
    unsafe fn filled(raw: *mut sys::FaissIndex, id_base: i64) -> Self {
        let data = vectors(N, 7);
        let ids: Vec<i64> = (0..N as i64).map(|i| i + id_base).collect();
        unsafe {
            let built = Self(NonNull::new(raw).unwrap());
            check(sys::faiss_Index_train(raw, N as i64, data.as_ptr())).unwrap();
            check(sys::faiss_Index_add_with_ids(
                raw,
                N as i64,
                data.as_ptr(),
                ids.as_ptr(),
            ))
            .unwrap();
            built
        }
    }

    fn ivf() -> Self {
        Self::new(&format!("IVF{NLIST},SQ8"), sys::METRIC_INNER_PRODUCT, 0)
    }

    fn write(&self, path: &Path) {
        let fname = path_cstring(path).unwrap();
        check(unsafe { sys::faiss_write_index_fname(self.0.as_ptr(), fname.as_ptr()) }).unwrap();
    }

    fn search(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        selector: Option<&Selector>,
    ) -> Vec<(u32, f32)> {
        unsafe { search_ivf(self.0, query, k, nprobe, selector) }.unwrap()
    }
}

impl Drop for Built {
    fn drop(&mut self) {
        unsafe { sys::faiss_Index_free(self.0.as_ptr()) }
    }
}

fn written(name: &str, built: &Built) -> (TempDir, FaissIvf) {
    let dir = TempDir::new(name);
    let path = dir.join("segment.ivf");
    built.write(&path);
    let ivf = FaissIvf::open(&path).unwrap();
    (dir, ivf)
}

#[test]
fn the_mapped_index_answers_as_the_one_in_memory() {
    let built = Built::ivf();
    let (_dir, ivf) = written("mapped", &built);
    assert_eq!(
        (ivf.nlist(), ivf.dim(), ivf.ntotal()),
        (NLIST, DIM, N as u64)
    );
    for query in vectors(20, 99).chunks(DIM) {
        for nprobe in [1, 4, NLIST] {
            let mapped = ivf.search(query, 10, nprobe, None).unwrap();
            assert_eq!(mapped.len(), 10);
            assert_eq!(mapped, built.search(query, 10, nprobe, None));
        }
    }
}

/// Coarser codes than SQ8 — what `--codes sq4|pq64` builds — open over the mapping and
/// answer as in memory, with the scores the file's own bytes give
/// ([`crate::semantic::ivf::layout::IvfLayout`]), filtered or not.
#[test]
fn compact_codes_mapped_answer_as_in_memory_and_as_their_bytes_score() {
    use crate::semantic::ivf::layout::{CodeKind, IvfLayout};
    for (description, kind) in [
        (format!("IVF{NLIST},SQ4"), CodeKind::Sq4),
        (format!("IVF{NLIST},PQ8"), CodeKind::Pq { m: 8 }),
    ] {
        let built = Built::new(&description, sys::METRIC_INNER_PRODUCT, 0);
        let dir = TempDir::new("compact_codes");
        let path = dir.join("segment.ivf");
        built.write(&path);
        let ivf = FaissIvf::open(&path).unwrap();
        let layout = IvfLayout::open(&path).unwrap();
        assert_eq!(layout.kind(), kind);
        let mut place = std::collections::HashMap::new();
        for list in 0..layout.nlist() {
            for (offset, id) in layout.ids(list).iter().enumerate() {
                place.insert(id as u32, (list, offset));
            }
        }
        assert_eq!(place.len(), N);
        let odd = Selector::slots((0..N as u32).filter(|slot| slot % 2 == 1)).unwrap();
        for query in vectors(10, 41).chunks(DIM) {
            let mapped = ivf.search(query, 20, NLIST, None).unwrap();
            assert_eq!(
                mapped,
                built.search(query, 20, NLIST, None),
                "{description}"
            );
            let scorer = layout.scorer(query).unwrap();
            for &(slot, score) in &mapped {
                let (list, offset) = place[&slot];
                let ours = scorer.score_one(list, offset);
                assert!(
                    (ours - score).abs() < 1e-4,
                    "{description}: {ours} vs {score}"
                );
            }
            let filtered = ivf.search(query, 20, NLIST, Some(&odd)).unwrap();
            assert_eq!(filtered, built.search(query, 20, NLIST, Some(&odd)));
            assert!(filtered.iter().all(|&(slot, _)| slot % 2 == 1));
        }
    }
}

/// An index coding the vectors themselves (`by_residual` false) opens over the mapping,
/// answers as in memory, and its codes score and decode from the file's bytes without the
/// list's centroid, filtered or not.
#[test]
fn a_non_residual_index_answers_as_in_memory_and_as_its_bytes_score() {
    use crate::semantic::ivf::layout::{CodeKind, IvfLayout};
    let built = Built::non_residual();
    let dir = TempDir::new("non_residual");
    let path = dir.join("segment.ivf");
    built.write(&path);
    let ivf = FaissIvf::open(&path).unwrap();
    let layout = IvfLayout::open(&path).unwrap();
    assert_eq!(layout.kind(), CodeKind::Sq8);
    assert!(!layout.by_residual());
    let data = vectors(N, 7);
    let mut place = std::collections::HashMap::new();
    let mut decoded = vec![0f32; DIM];
    for list in 0..layout.nlist() {
        for (offset, id) in layout.ids(list).iter().enumerate() {
            place.insert(id as u32, (list, offset));
            layout.decode(list, offset, &mut decoded);
            let original = &data[id as usize * DIM..][..DIM];
            let off = decoded
                .iter()
                .zip(original)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(off < 0.01, "slot {id} decodes {off} away");
        }
    }
    assert_eq!(place.len(), N);
    let odd = Selector::slots((0..N as u32).filter(|slot| slot % 2 == 1)).unwrap();
    for query in vectors(10, 43).chunks(DIM) {
        for nprobe in [1, 4, NLIST] {
            let mapped = ivf.search(query, 20, nprobe, None).unwrap();
            assert_eq!(mapped, built.search(query, 20, nprobe, None));
            let scorer = layout.scorer(query).unwrap();
            for &(slot, score) in &mapped {
                let (list, offset) = place[&slot];
                let ours = scorer.score_one(list, offset);
                assert!((ours - score).abs() < 1e-4, "{ours} vs {score}");
            }
            let filtered = ivf.search(query, 20, nprobe, Some(&odd)).unwrap();
            assert_eq!(filtered, built.search(query, 20, nprobe, Some(&odd)));
            assert!(filtered.iter().all(|&(slot, _)| slot % 2 == 1));
        }
    }
}

/// A library under a Hebrew folder name: FAISS opens files through narrow-character
/// APIs, which on Windows read the path in the ANSI code page, not UTF-8.
#[test]
fn an_index_under_a_hebrew_path_opens() {
    let built = Built::ivf();
    let dir = TempDir::new("hebrew_path");
    let written = dir.join("segment.ivf");
    built.write(&written);
    let hebrew = dir.join("\u{05e1}\u{05e4}\u{05e8}\u{05d9}\u{05dd}");
    std::fs::create_dir(&hebrew).unwrap();
    let path = hebrew.join("segment.ivf");
    std::fs::rename(&written, &path).unwrap();
    let ivf = FaissIvf::open(&path).unwrap();
    let query = &vectors(1, 5)[..];
    assert_eq!(
        ivf.search(query, 10, 4, None).unwrap(),
        built.search(query, 10, 4, None)
    );
}

#[test]
fn every_list_probed_finds_the_best_codes() {
    let built = Built::ivf();
    let (_dir, ivf) = written("exhaustive", &built);
    let query = &vectors(1, 3)[..];
    let all = ivf.search(query, N, NLIST, None).unwrap();
    assert_eq!(all.len(), N, "every slot once");
    assert!(all.windows(2).all(|w| w[0].1 >= w[1].1));
    let mut slots: Vec<u32> = all.iter().map(|&(slot, _)| slot).collect();
    slots.sort_unstable();
    assert!(slots.iter().copied().eq(0..N as u32));
    assert_eq!(ivf.search(query, 10, NLIST, None).unwrap(), all[..10]);
}

#[test]
fn a_selector_admits_only_its_slots_and_keeps_their_order() {
    let built = Built::ivf();
    let (_dir, ivf) = written("selector", &built);
    let allowed: Vec<u32> = (0..N as u32).filter(|slot| slot % 37 == 5).collect();
    let bitmap = Selector::slots(allowed.iter().copied()).unwrap();
    let range = Selector::range(500, 540).unwrap();
    for query in vectors(10, 11).chunks(DIM) {
        let ranked = ivf.search(query, N, NLIST, None).unwrap();
        let expect = |admit: &dyn Fn(u32) -> bool| -> Vec<(u32, f32)> {
            ranked
                .iter()
                .copied()
                .filter(|&(slot, _)| admit(slot))
                .take(10)
                .collect()
        };
        let filtered = ivf.search(query, 10, NLIST, Some(&bitmap)).unwrap();
        assert_eq!(filtered, expect(&|slot| allowed.contains(&slot)));
        let filtered = ivf.search(query, 10, NLIST, Some(&range)).unwrap();
        assert_eq!(filtered, expect(&|slot| (500..540).contains(&slot)));
        // Fewer allowed than asked for: what there is, no padding.
        let few = Selector::slots([3, 1999]).unwrap();
        assert_eq!(ivf.search(query, 10, NLIST, Some(&few)).unwrap().len(), 2);
    }
}

#[test]
fn the_bitmap_is_in_faiss_bit_order() {
    // Slot 10 is bit 2 of byte 1.
    let built = Built::ivf();
    let (_dir, ivf) = written("bit_order", &built);
    let selector = Selector::bitmap(vec![0, 0b100].into_boxed_slice()).unwrap();
    let query = &vectors(1, 5)[..];
    let found = ivf.search(query, 5, NLIST, Some(&selector)).unwrap();
    assert_eq!(found.iter().map(|&(s, _)| s).collect::<Vec<_>>(), [10]);
}

#[test]
fn coarse_returns_distinct_lists_best_first() {
    let built = Built::ivf();
    let (_dir, ivf) = written("coarse", &built);
    for query in vectors(10, 13).chunks(DIM) {
        let lists = ivf.coarse(query, 5).unwrap();
        assert_eq!(lists.len(), 5);
        assert!(lists.windows(2).all(|w| w[0].1 >= w[1].1));
        let mut ids: Vec<u32> = lists.iter().map(|&(l, _)| l).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 5);
        assert!(ids.iter().all(|&l| (l as usize) < NLIST));
        let all = ivf.coarse(query, NLIST + 10).unwrap();
        assert_eq!(all.len(), NLIST, "nprobe is clamped to nlist");
        assert_eq!(all[..5], lists[..]);
    }
}

#[test]
fn queries_of_the_wrong_width_are_refused() {
    let built = Built::ivf();
    let (_dir, ivf) = written("width", &built);
    let short = vec![0f32; DIM - 1];
    assert!(matches!(
        ivf.search(&short, 5, 4, None),
        Err(VectorStoreError::DimensionMismatch {
            store_dim: 16,
            vector_dim: 15
        })
    ));
    assert!(matches!(
        ivf.coarse(&short, 4),
        Err(VectorStoreError::DimensionMismatch { .. })
    ));
    assert!(ivf.search(&vectors(1, 1), 0, 4, None).unwrap().is_empty());
}

#[test]
fn what_is_not_an_inner_product_ivf_index_is_refused() {
    let dir = TempDir::new("refused");
    let missing = FaissIvf::open(&dir.join("absent.ivf"));
    assert!(
        matches!(missing, Err(VectorStoreError::OpenFailed { .. })),
        "{:?}",
        missing.err()
    );

    let garbage = dir.join("garbage.ivf");
    std::fs::write(&garbage, b"not an index at all").unwrap();
    assert!(matches!(
        FaissIvf::open(&garbage),
        Err(VectorStoreError::OpenFailed { .. })
    ));

    let flat = dir.join("flat.ivf");
    Built::new("IDMap,Flat", sys::METRIC_INNER_PRODUCT, 0).write(&flat);
    let error = FaissIvf::open(&flat).err().unwrap();
    assert!(
        matches!(&error, VectorStoreError::Corrupted { reason } if reason.contains("not an IVF"))
    );

    let l2 = dir.join("l2.ivf");
    Built::new(&format!("IVF{NLIST},SQ8"), sys::METRIC_L2, 0).write(&l2);
    let error = FaissIvf::open(&l2).err().unwrap();
    assert!(
        matches!(&error, VectorStoreError::Corrupted { reason } if reason.contains("inner product"))
    );
}

#[test]
fn labels_beyond_a_slot_are_errors_not_truncations() {
    let built = Built::new(
        &format!("IVF{NLIST},SQ8"),
        sys::METRIC_INNER_PRODUCT,
        1 << 33,
    );
    let (_dir, ivf) = written("wide_ids", &built);
    assert!(matches!(
        ivf.search(&vectors(1, 2), 3, NLIST, None),
        Err(VectorStoreError::SearchFailed { .. })
    ));
}

#[test]
fn searches_share_one_index_across_threads() {
    let built = Built::ivf();
    let (_dir, ivf) = written("threads", &built);
    let queries = vectors(32, 17);
    let serial: Vec<_> = queries
        .chunks(DIM)
        .map(|q| ivf.search(q, 10, 4, None).unwrap())
        .collect();
    let parallel: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = queries
            .chunks(DIM)
            .map(|q| scope.spawn(|| ivf.search(q, 10, 4, None).unwrap()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(serial, parallel);
}

/// The production index against Python FAISS. `OTZARIA_IVF_REAL=1` with
/// `OTZARIA_IVF_REAL_INDEX` (an IVF SQ8 inner-product index, ids = slots),
/// `OTZARIA_IVF_REAL_QUERIES` (raw little-endian f32) and `OTZARIA_IVF_REAL_REFERENCE`
/// (`tools/faiss/ivf_reference.py`'s output for them). Prints the warm latency per query.
#[test]
#[ignore = "needs the real index; see the doc comment"]
fn the_real_index_answers_as_python_faiss() {
    if std::env::var("OTZARIA_IVF_REAL").as_deref() != Ok("1") {
        eprintln!("skipped: OTZARIA_IVF_REAL is not 1");
        return;
    }
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let started = std::time::Instant::now();
    let ivf = FaissIvf::open(Path::new(&var("OTZARIA_IVF_REAL_INDEX"))).unwrap();
    eprintln!(
        "opened in {:?}: nlist {}, d {}, {} vectors",
        started.elapsed(),
        ivf.nlist(),
        ivf.dim(),
        ivf.ntotal()
    );
    let raw = std::fs::read(var("OTZARIA_IVF_REAL_QUERIES")).unwrap();
    let queries: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(var("OTZARIA_IVF_REAL_REFERENCE")).unwrap()).unwrap();
    if let Some(expected) = reference["list_sizes_sha256"].as_str() {
        use sha2::{Digest, Sha256};
        let layout = crate::semantic::ivf::layout::IvfLayout::open(Path::new(&var(
            "OTZARIA_IVF_REAL_INDEX",
        )))
        .unwrap();
        let mut sizes = Sha256::new();
        for list in 0..layout.nlist() {
            sizes.update((layout.list_len(list) as u64).to_le_bytes());
        }
        assert_eq!(
            crate::semantic::versioning::hex(&sizes.finalize()),
            expected,
            "the reference was written for another index (its list sizes differ)"
        );
    }
    let k = reference["k"].as_u64().unwrap() as usize;
    let mut failures = Vec::new();
    for (nprobe, expected) in reference["nprobe"].as_object().unwrap() {
        let nprobe: usize = nprobe.parse().unwrap();
        // Scores within `TOLERANCE` per rank; ids equal, except that near-ties (scores
        // within `TOLERANCE`) may trade places: the two builds' kernels may round apart.
        const TOLERANCE: f64 = 1e-5;
        let (mut swapped, mut mismatched, mut max_delta) = (0usize, 0usize, 0f64);
        for (q, query) in queries.chunks(ivf.dim()).enumerate() {
            let found = ivf.search(query, k, nprobe, None).unwrap();
            let want: Vec<(i64, f64)> = expected["ids"][q]
                .as_array()
                .unwrap()
                .iter()
                .zip(expected["scores"][q].as_array().unwrap())
                .map(|(id, score)| (id.as_i64().unwrap(), score.as_f64().unwrap()))
                .filter(|&(id, _)| id >= 0)
                .collect();
            assert_eq!(found.len(), want.len(), "query {q}");
            let mut tie_swap = false;
            for (rank, (&(slot, score), &(id, wanted))) in found.iter().zip(&want).enumerate() {
                max_delta = max_delta.max((f64::from(score) - wanted).abs());
                if i64::from(slot) == id {
                    continue;
                }
                let near_tie = match want.iter().position(|&(i, _)| i == i64::from(slot)) {
                    Some(at) => (want[at].1 - wanted).abs() <= TOLERANCE,
                    None => (f64::from(score) - want[want.len() - 1].1).abs() <= TOLERANCE,
                };
                eprintln!(
                    "  query {q} rank {rank}: {slot} ({score}) here, {id} ({wanted}) in Python{}",
                    if near_tie { ", a near-tie" } else { "" }
                );
                if near_tie {
                    tie_swap = true;
                } else {
                    mismatched += 1;
                }
            }
            swapped += usize::from(tie_swap);
        }
        // Untimed passes first, so the timed ones read lists already in the page cache.
        let mut times = Vec::new();
        for pass in 0..5 {
            for query in queries.chunks(ivf.dim()) {
                let t = std::time::Instant::now();
                std::hint::black_box(ivf.search(query, k, nprobe, None).unwrap());
                if pass >= 2 {
                    times.push(t.elapsed());
                }
            }
        }
        times.sort_unstable();
        let pick = |p: f64| times[((times.len() - 1) as f64 * p) as usize];
        eprintln!(
            "nprobe {nprobe}: {mismatched} ranks with other ids, {swapped}/{} queries with near-ties \
             reordered, max |score delta| {max_delta:.3e}; warm latency p50 {:?}, p90 {:?}, max {:?}",
            queries.len() / ivf.dim(),
            pick(0.5),
            pick(0.9),
            pick(1.0)
        );
        if mismatched > 0 || max_delta > TOLERANCE {
            failures.push(nprobe);
        }
    }
    assert!(
        failures.is_empty(),
        "differs from Python FAISS at nprobe {failures:?}"
    );
}
