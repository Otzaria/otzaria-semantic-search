use super::*;
use crate::semantic::oxv::testing::{Random, TempDir};

/// An index to write in FAISS 1.16.1's format, field by field as `index_write.cpp` does.
#[derive(Clone)]
pub(crate) struct Spec {
    pub kind: [u8; 4],
    pub quantizer: [u8; 4],
    pub metric: i32,
    pub qtype: i32,
    pub d: usize,
    pub centroids: Vec<f32>,
    pub vmin: Vec<f32>,
    pub vdiff: Vec<f32>,
    pub by_residual: bool,
    /// Each list's `(code, id)`s.
    pub lists: Vec<Vec<(Vec<u8>, i64)>>,
    /// Write the sizes as `sprs` rather than `full`; FAISS picks by how many lists are
    /// non-empty.
    pub sparse: bool,
    pub direct_map: u8,
    /// Written as the header's ntotal instead of the lists' total.
    pub ntotal: Option<i64>,
    /// An `IwPQ` index's product quantizer in place of the scalar one.
    pub pq: Option<Pq>,
}

#[derive(Clone)]
pub(crate) struct Pq {
    pub m: usize,
    pub nbits: u64,
    /// `m × 2^nbits` sub-centroids of `d / m` floats.
    pub centroids: Vec<f32>,
}

impl Spec {
    /// `nlist` lists of `d` dimensions, `per_list[l]` random vectors in list `l`, ids
    /// numbered list by list.
    pub(crate) fn random(random: &mut Random, d: usize, per_list: &[usize]) -> Self {
        let mut id = 0;
        let lists = per_list
            .iter()
            .map(|&n| {
                (0..n)
                    .map(|_| {
                        let code = (0..d).map(|_| (random.next() >> 56) as u8).collect();
                        id += 1;
                        (code, id - 1)
                    })
                    .collect()
            })
            .collect();
        Self {
            kind: *b"IwSq",
            quantizer: *b"IxFI",
            metric: 0,
            qtype: 0,
            d,
            centroids: (0..per_list.len() * d)
                .map(|_| random.signed() * 0.3)
                .collect(),
            vmin: (0..d).map(|_| -0.2 + random.signed() * 0.05).collect(),
            vdiff: (0..d).map(|_| 0.4 + random.signed() * 0.1).collect(),
            by_residual: true,
            lists,
            sparse: per_list.iter().filter(|&&n| n > 0).count() <= per_list.len() / 2,
            direct_map: 0,
            ntotal: None,
            pq: None,
        }
    }

    /// [`Self::random`] with 4-bit codes.
    pub(crate) fn random_sq4(random: &mut Random, d: usize, per_list: &[usize]) -> Self {
        let mut spec = Self::random(random, d, per_list);
        spec.qtype = QT_4BIT;
        spec.recode(random, d.div_ceil(2));
        spec
    }

    /// [`Self::random`] as an `IndexIVFPQ` of `m` 8-bit sub-quantizers.
    pub(crate) fn random_pq(random: &mut Random, d: usize, m: usize, per_list: &[usize]) -> Self {
        let mut spec = Self::random(random, d, per_list);
        spec.kind = *b"IwPQ";
        spec.pq = Some(Pq {
            m,
            nbits: 8,
            centroids: (0..d * 256).map(|_| random.signed() * 0.1).collect(),
        });
        spec.recode(random, m);
        spec
    }

    fn recode(&mut self, random: &mut Random, code_size: usize) {
        for list in &mut self.lists {
            for (code, _) in list.iter_mut() {
                *code = (0..code_size)
                    .map(|_| (random.next() >> 56) as u8)
                    .collect();
            }
        }
    }

    fn code_size(&self) -> usize {
        match (&self.pq, self.qtype) {
            (Some(pq), _) => pq.m,
            (None, QT_4BIT) => self.d.div_ceil(2),
            _ => self.d,
        }
    }

    pub(crate) fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        let total: usize = self.lists.iter().map(Vec::len).sum();
        let nlist = self.lists.len();
        let header = |b: &mut Vec<u8>, ntotal: i64| {
            b.extend((self.d as i32).to_le_bytes());
            b.extend(ntotal.to_le_bytes());
            b.extend((1i64 << 20).to_le_bytes());
            b.extend((1i64 << 20).to_le_bytes());
            b.push(1);
            b.extend(self.metric.to_le_bytes());
        };
        b.extend(self.kind);
        header(&mut b, self.ntotal.unwrap_or(total as i64));
        b.extend((nlist as u64).to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(self.quantizer);
        header(&mut b, nlist as i64);
        b.extend((self.centroids.len() as u64).to_le_bytes());
        self.centroids
            .iter()
            .for_each(|x| b.extend(x.to_le_bytes()));
        b.push(self.direct_map);
        b.extend(0u64.to_le_bytes());
        if self.direct_map == 2 {
            b.extend(0u64.to_le_bytes());
        }
        let code_size = self.code_size() as u64;
        if let Some(pq) = &self.pq {
            b.push(u8::from(self.by_residual));
            b.extend(code_size.to_le_bytes());
            b.extend((self.d as u64).to_le_bytes());
            b.extend((pq.m as u64).to_le_bytes());
            b.extend(pq.nbits.to_le_bytes());
            b.extend((pq.centroids.len() as u64).to_le_bytes());
            pq.centroids.iter().for_each(|x| b.extend(x.to_le_bytes()));
        } else {
            b.extend(self.qtype.to_le_bytes());
            b.extend(0i32.to_le_bytes());
            b.extend(0f32.to_le_bytes());
            b.extend((self.d as u64).to_le_bytes());
            b.extend(code_size.to_le_bytes());
            b.extend(((self.vmin.len() + self.vdiff.len()) as u64).to_le_bytes());
            self.vmin
                .iter()
                .chain(&self.vdiff)
                .for_each(|x| b.extend(x.to_le_bytes()));
            b.extend(code_size.to_le_bytes());
            b.push(u8::from(self.by_residual));
        }
        b.extend(*b"ilar");
        b.extend((nlist as u64).to_le_bytes());
        b.extend(code_size.to_le_bytes());
        if self.sparse {
            b.extend(*b"sprs");
            let non_empty: Vec<usize> = (0..nlist).filter(|&l| !self.lists[l].is_empty()).collect();
            b.extend((2 * non_empty.len() as u64).to_le_bytes());
            for l in non_empty {
                b.extend((l as u64).to_le_bytes());
                b.extend((self.lists[l].len() as u64).to_le_bytes());
            }
        } else {
            b.extend(*b"full");
            b.extend((nlist as u64).to_le_bytes());
            self.lists
                .iter()
                .for_each(|l| b.extend((l.len() as u64).to_le_bytes()));
        }
        for list in &self.lists {
            list.iter().for_each(|(code, _)| b.extend(code));
            list.iter().for_each(|(_, id)| b.extend(id.to_le_bytes()));
        }
        b
    }

    pub(crate) fn write(&self, dir: &TempDir, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, self.bytes()).unwrap();
        path
    }

    /// The vector `code` decodes to in list `list`, as FAISS decodes it, in `f64`.
    fn decoded(&self, list: usize, code: &[u8]) -> Vec<f64> {
        (0..self.d)
            .map(|i| {
                let mut x = match &self.pq {
                    Some(pq) => {
                        let dsub = self.d / pq.m;
                        let (j, at) = (i / dsub, i % dsub);
                        f64::from(pq.centroids[(j * 256 + usize::from(code[j])) * dsub + at])
                    }
                    None => {
                        let (c, levels) = if self.qtype == QT_4BIT {
                            ((code[i / 2] >> ((i & 1) * 4)) & 0xf, 15.0)
                        } else {
                            (code[i], 255.0)
                        };
                        f64::from(self.vmin[i])
                            + (f64::from(c) + 0.5) / levels * f64::from(self.vdiff[i])
                    }
                };
                if self.by_residual {
                    x += f64::from(self.centroids[list * self.d + i]);
                }
                x
            })
            .collect()
    }

    /// The inner product, decoded as FAISS decodes, in `f64`.
    fn reference(&self, query: &[f32], list: usize, code: &[u8]) -> f64 {
        self.decoded(list, code)
            .iter()
            .zip(query)
            .map(|(x, q)| f64::from(*q) * x)
            .sum()
    }
}

fn check_against(spec: &Spec, layout: &IvfLayout, random: &mut Random) {
    assert_eq!(layout.dim(), spec.d);
    assert_eq!(layout.nlist(), spec.lists.len());
    assert_eq!(
        layout.ntotal() as usize,
        spec.lists.iter().map(Vec::len).sum::<usize>()
    );
    assert_eq!(layout.by_residual(), spec.by_residual);
    assert_eq!(layout.code_size(), spec.code_size());
    if spec.pq.is_none() {
        assert_eq!(layout.vmin(), &spec.vmin[..]);
        assert_eq!(layout.vdiff(), &spec.vdiff[..]);
    }
    for (l, list) in spec.lists.iter().enumerate() {
        assert_eq!(
            layout.centroid(l),
            spec.centroids[l * spec.d..(l + 1) * spec.d]
        );
        assert_eq!(layout.list_len(l), list.len());
        let ids: Vec<i64> = layout.ids(l).iter().collect();
        assert_eq!(ids, list.iter().map(|(_, id)| *id).collect::<Vec<_>>());
        let codes: Vec<u8> = list.iter().flat_map(|(code, _)| code.clone()).collect();
        assert_eq!(layout.codes(l), &codes[..]);
    }
    let query = random.unit(spec.d);
    let scorer = layout.scorer(&query).unwrap();
    for (l, list) in spec.lists.iter().enumerate() {
        for start in 0..list.len() {
            let count = list.len() - start;
            let mut out = Vec::new();
            scorer.score_run(l, start, count, &mut out);
            assert_eq!(out.len(), count);
            for (score, (code, _)) in out.iter().zip(&list[start..]) {
                let expected = spec.reference(&query, l, code);
                assert!(
                    (f64::from(*score) - expected).abs() < 1e-5,
                    "{score} vs {expected}"
                );
            }
        }
        for (offset, (code, _)) in list.iter().enumerate() {
            let mut out = vec![0f32; spec.d];
            layout.decode(l, offset, &mut out);
            for (x, want) in out.iter().zip(spec.decoded(l, code)) {
                assert!((f64::from(*x) - want).abs() < 1e-6, "{x} vs {want}");
            }
            let one = scorer.score_one(l, offset);
            assert!((f64::from(one) - spec.reference(&query, l, code)).abs() < 1e-5);
        }
    }
}

#[test]
fn a_hand_written_index_reads_back_field_for_field() {
    let dir = TempDir::new("ivf_layout_full");
    let mut random = Random(11);
    // 37 dimensions: two sixteen-lane chunks and a tail.
    let spec = Spec::random(&mut random, 37, &[3, 0, 5, 1, 7, 2]);
    assert!(!spec.sparse);
    let layout = IvfLayout::open(&spec.write(&dir, "full.faiss")).unwrap();
    check_against(&spec, &layout, &mut random);
}

#[test]
fn sparse_sizes_a_hashtable_direct_map_and_plain_codes_read_too() {
    let dir = TempDir::new("ivf_layout_sparse");
    let mut random = Random(12);
    let mut spec = Spec::random(&mut random, 8, &[0, 4, 0, 0, 0, 2, 0, 0]);
    assert!(spec.sparse);
    spec.by_residual = false;
    spec.direct_map = 2;
    let layout = IvfLayout::open(&spec.write(&dir, "sparse.faiss")).unwrap();
    check_against(&spec, &layout, &mut random);
}

#[test]
fn four_bit_codes_read_back_and_score_as_faiss_decodes_them() {
    let dir = TempDir::new("ivf_layout_sq4");
    let mut random = Random(21);
    // An odd width: the last byte's high half is unused.
    let spec = Spec::random_sq4(&mut random, 37, &[3, 0, 5, 1, 7, 2]);
    let layout = IvfLayout::open(&spec.write(&dir, "sq4.faiss")).unwrap();
    assert_eq!(layout.kind(), CodeKind::Sq4);
    assert_eq!(layout.code_size(), 19);
    check_against(&spec, &layout, &mut random);
    let mut sparse = Spec::random_sq4(&mut random, 8, &[0, 4, 0, 0, 0, 2, 0, 0]);
    sparse.by_residual = false;
    let layout = IvfLayout::open(&sparse.write(&dir, "sq4s.faiss")).unwrap();
    check_against(&sparse, &layout, &mut random);
}

#[test]
fn product_codes_read_back_and_score_as_faiss_decodes_them() {
    let dir = TempDir::new("ivf_layout_pq");
    let mut random = Random(22);
    let spec = Spec::random_pq(&mut random, 24, 6, &[3, 0, 5, 1, 7, 2]);
    let layout = IvfLayout::open(&spec.write(&dir, "pq.faiss")).unwrap();
    assert_eq!(layout.kind(), CodeKind::Pq { m: 6 });
    assert_eq!(layout.code_size(), 6);
    assert!(layout.vmin().is_empty());
    assert_eq!(layout.pq_centroid_bytes().len(), 24 * 256 * 4);
    check_against(&spec, &layout, &mut random);
    let mut plain = Spec::random_pq(&mut random, 8, 4, &[0, 4, 0, 0, 0, 2, 0, 0]);
    plain.by_residual = false;
    plain.direct_map = 2;
    let layout = IvfLayout::open(&plain.write(&dir, "pqs.faiss")).unwrap();
    check_against(&plain, &layout, &mut random);
}

#[test]
fn only_eight_bit_codes_score_alone_and_candidates_grow_with_coarser_codes() {
    assert!(CodeKind::Sq8.scores_alone());
    assert!(!CodeKind::Sq4.scores_alone());
    assert!(!CodeKind::Pq { m: 64 }.scores_alone());
    assert_eq!(CodeKind::Sq8.candidates(10), 74);
    assert_eq!(CodeKind::Sq8.candidates(80), 320);
    assert_eq!(CodeKind::Sq4.candidates(10), 320);
    assert_eq!(CodeKind::Sq4.candidates(100), 400);
    assert_eq!(CodeKind::Pq { m: 64 }.candidates(80), 1000);
    assert_eq!(CodeKind::Pq { m: 64 }.candidates(100), 1200);
    assert_eq!(CodeKind::Sq8.candidates(usize::MAX), usize::MAX);
    assert_eq!(CodeKind::Pq { m: 64 }.to_string(), "PQ64");
}

#[test]
fn indexes_on_one_quantizer_are_told_apart_from_others() {
    let dir = TempDir::new("ivf_layout_same");
    let mut random = Random(23);
    let base = Spec::random_pq(&mut random, 8, 4, &[2, 3, 1]);
    let mut delta = base.clone();
    delta.lists = vec![vec![], vec![(vec![1, 2, 3, 4], 0)], vec![]];
    let open = |spec: &Spec, name: &str| IvfLayout::open(&spec.write(&dir, name)).unwrap();
    let (a, b) = (open(&base, "a.faiss"), open(&delta, "b.faiss"));
    assert!(a.same_quantizer(&b) && b.same_quantizer(&a));
    assert_ne!(a.fingerprint(), b.fingerprint());
    let mut other = base.clone();
    other.pq.as_mut().unwrap().centroids[5] += 0.5;
    assert!(!a.same_quantizer(&open(&other, "c.faiss")));
    let sq = Spec::random(&mut random, 8, &[2, 3, 1]);
    let mut sq4 = sq.clone();
    sq4.qtype = QT_4BIT;
    sq4.recode(&mut random, 4);
    let (sq, sq4) = (open(&sq, "d.faiss"), open(&sq4, "e.faiss"));
    assert!(!sq.same_quantizer(&sq4) && !a.same_quantizer(&sq));
    assert_ne!(sq.fingerprint(), sq4.fingerprint());
}

#[test]
fn score_runs_matches_score_run_run_by_run() {
    let dir = TempDir::new("ivf_layout_runs");
    let mut random = Random(13);
    let spec = Spec::random(&mut random, 20, &[6, 6, 6]);
    let layout = IvfLayout::open(&spec.write(&dir, "runs.faiss")).unwrap();
    let query = random.unit(20);
    let scorer = layout.scorer(&query).unwrap();
    let runs = [
        Run {
            list: 0,
            offset: 1,
            count: 2,
        },
        Run {
            list: 0,
            offset: 4,
            count: 2,
        },
        Run {
            list: 2,
            offset: 0,
            count: 6,
        },
    ];
    let mut together = Vec::new();
    scorer.score_runs(&runs, &mut together);
    let mut apart = Vec::new();
    for run in &runs {
        layout
            .score_run(
                &query,
                run.list as usize,
                run.offset as usize,
                run.count as usize,
                &mut apart,
            )
            .unwrap();
    }
    assert_eq!(together, apart);
    assert!(matches!(
        layout.scorer(&query[..19]),
        Err(VectorStoreError::DimensionMismatch {
            store_dim: 20,
            vector_dim: 19
        })
    ));
}

#[test]
#[should_panic(expected = "outside list")]
fn a_run_past_its_list_panics() {
    let dir = TempDir::new("ivf_layout_panic");
    let mut random = Random(14);
    let spec = Spec::random(&mut random, 4, &[2, 2]);
    let layout = IvfLayout::open(&spec.write(&dir, "p.faiss")).unwrap();
    layout
        .score_run(&[0.5; 4], 1, 1, 2, &mut Vec::new())
        .unwrap();
}

/// Open `bytes` and return the refusal, as `(unsupported, message)`.
fn refusal(dir: &TempDir, bytes: &[u8]) -> (bool, String) {
    let path = dir.join("bad.faiss");
    std::fs::write(&path, bytes).unwrap();
    match IvfLayout::open(&path) {
        Ok(_) => panic!("opened a bad index"),
        Err(VectorStoreError::OpenFailed { reason }) => (true, reason),
        Err(VectorStoreError::Corrupted { reason }) => (false, reason),
        Err(other) => panic!("unexpected error {other}"),
    }
}

#[test]
fn every_other_index_and_every_damage_is_refused() {
    let dir = TempDir::new("ivf_layout_bad");
    let mut random = Random(15);
    let good = Spec::random(&mut random, 8, &[2, 3, 1, 4]);
    let unsupported: Vec<(Spec, &str)> = vec![
        (
            Spec {
                kind: *b"IwFl",
                ..good.clone()
            },
            "not an IndexIVFScalarQuantizer",
        ),
        (
            {
                let mut spec = Spec::random_pq(&mut random, 8, 4, &[2, 3]);
                spec.pq.as_mut().unwrap().nbits = 4;
                spec
            },
            "only 8-bit ones",
        ),
        (
            Spec::random_pq(&mut random, 8, 1, &[2, 3]),
            "under the two bits a dimension",
        ),
        (
            Spec {
                quantizer: *b"IxF2",
                ..good.clone()
            },
            "not a flat inner-product index",
        ),
        (
            Spec {
                qtype: 2,
                ..good.clone()
            },
            "only QT_8bit (0) and QT_4bit (1)",
        ),
        (
            Spec {
                metric: 1,
                ..good.clone()
            },
            "only inner product",
        ),
    ];
    for (spec, words) in unsupported {
        let (is_unsupported, reason) = refusal(&dir, &spec.bytes());
        assert!(is_unsupported && reason.contains(words), "{reason}");
    }
    let corrupt: Vec<(Vec<u8>, &str)> = vec![
        (
            Spec {
                ntotal: Some(11),
                ..good.clone()
            }
            .bytes(),
            "its lists hold 10 vectors",
        ),
        (
            Spec {
                direct_map: 3,
                ..good.clone()
            }
            .bytes(),
            "direct map's type",
        ),
        (
            Spec {
                vdiff: vec![0.1; 7],
                ..good.clone()
            }
            .bytes(),
            "trained values",
        ),
        (
            {
                let mut b = good.bytes();
                b.push(0);
                b
            },
            "the file holds",
        ),
        (
            {
                let mut b = good.bytes();
                b.truncate(b.len() - 1);
                b
            },
            "runs past",
        ),
        (good.bytes()[..40].to_vec(), "runs past"),
        (
            {
                let mut spec = Spec::random_pq(&mut random, 8, 4, &[2, 3]);
                spec.pq.as_mut().unwrap().centroids.pop();
                spec.bytes()
            },
            "the product quantizer holds",
        ),
        (
            {
                let mut spec = Spec::random_pq(&mut random, 8, 3, &[2, 3]);
                spec.pq.as_mut().unwrap().m = 3;
                spec.bytes()
            },
            "splits dimension 8 into 3",
        ),
    ];
    for (bytes, words) in corrupt {
        let (is_unsupported, reason) = refusal(&dir, &bytes);
        assert!(!is_unsupported && reason.contains(words), "{reason}");
        assert!(reason.contains("bad.faiss"), "{reason}");
    }
    // A sparse list named twice.
    let mut sparse = Spec::random(&mut random, 4, &[0, 2, 0, 0, 0, 0]);
    sparse.sparse = true;
    let mut bytes = sparse.bytes();
    let at = bytes.windows(4).position(|w| w == b"sprs").unwrap() + 4;
    bytes[at..at + 8].copy_from_slice(&4u64.to_le_bytes());
    bytes.splice(
        at + 8..at + 8,
        [1u64, 0u64].iter().flat_map(|v| v.to_le_bytes()),
    );
    let (_, reason) = refusal(&dir, &bytes);
    assert!(reason.contains("out of order"), "{reason}");
}

fn floats(value: &serde_json::Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

/// The indexes Python FAISS 1.16.1 wrote (`tools/make_ivf_fixture.py`) — 8-bit, 4-bit and
/// product codes — read as it reads them, and score as it scores.
#[test]
fn files_faiss_wrote_read_and_score_as_faiss_does() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ivf_fixture");
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("expected.json")).unwrap())
            .unwrap();
    let queries = floats(&expected["queries"]);
    for (name, kind) in [
        ("dense", CodeKind::Sq8),
        ("sparse", CodeKind::Sq8),
        ("sq4", CodeKind::Sq4),
        ("pq", CodeKind::Pq { m: 6 }),
    ] {
        let e = &expected[name];
        let layout = IvfLayout::open(&root.join(format!("{name}.faiss"))).unwrap();
        let d = layout.dim();
        assert_eq!(layout.kind(), kind);
        assert_eq!(d as u64, e["d"].as_u64().unwrap());
        assert_eq!(layout.nlist() as u64, e["nlist"].as_u64().unwrap());
        assert_eq!(layout.ntotal(), e["ntotal"].as_u64().unwrap());
        assert!(layout.by_residual());
        if let CodeKind::Pq { m } = kind {
            assert_eq!(e["pq"]["M"].as_u64(), Some(m as u64));
        } else {
            let trained = floats(&e["trained"]);
            assert_eq!(layout.vmin(), &trained[..d]);
            assert_eq!(layout.vdiff(), &trained[d..]);
        }
        let centroids = floats(&e["centroids"]);
        let mut place = std::collections::HashMap::new();
        for list in 0..layout.nlist() {
            assert_eq!(layout.centroid(list), centroids[list * d..(list + 1) * d]);
            assert_eq!(
                layout.list_len(list) as u64,
                e["sizes"][list].as_u64().unwrap()
            );
            let ids: Vec<i64> = layout.ids(list).iter().collect();
            let want: Vec<i64> = e["ids"][list]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            assert_eq!(ids, want);
            for (offset, id) in ids.into_iter().enumerate() {
                place.insert(id, (list, offset));
            }
        }
        for (q, query) in queries.chunks_exact(d).enumerate() {
            let scorer = layout.scorer(query).unwrap();
            let labels = e["labels"][q].as_array().unwrap();
            let distances = floats(&e["distances"][q]);
            for (label, distance) in labels.iter().zip(distances) {
                let (list, offset) = place[&label.as_i64().unwrap()];
                let mut out = Vec::new();
                scorer.score_run(list, offset, 1, &mut out);
                assert!(
                    (out[0] - distance).abs() < 1e-5,
                    "{name} query {q}: {} vs FAISS {distance}",
                    out[0]
                );
            }
        }
    }
}
