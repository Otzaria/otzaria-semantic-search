use super::*;
use crate::semantic::ivf::layout::tests::Spec;
use crate::semantic::oxv::testing::{Random, TempDir};

const DIM: usize = 6;
const NLIST: usize = 4;

/// `slots` vectors on `quantizer`, ids their slots, dealt across the lists.
fn index(dir: &TempDir, name: &str, quantizer: &Spec, slots: u32, seed: u64) -> IvfLayout {
    let mut random = Random(seed);
    let mut index = quantizer.clone();
    index.lists = vec![Vec::new(); NLIST];
    for slot in 0..slots {
        let list = (random.next() % NLIST as u64) as usize;
        let code = (0..DIM).map(|_| (random.next() >> 56) as u8).collect();
        index.lists[list].push((code, i64::from(slot)));
    }
    index.sparse = false;
    IvfLayout::open(&index.write(dir, name)).unwrap()
}

/// Where slot `slot` is in `layout`, and its code.
fn code_of(layout: &IvfLayout, slot: u32) -> (usize, Vec<u8>) {
    (0..layout.nlist())
        .find_map(|list| {
            let at = layout
                .ids(list)
                .iter()
                .position(|id| id == i64::from(slot))?;
            Some((list, layout.codes(list)[at * DIM..(at + 1) * DIM].to_vec()))
        })
        .unwrap()
}

#[test]
fn each_new_slot_takes_its_source_s_code_and_list_ids_ascending() {
    let dir = TempDir::new("ivf_merge");
    let quantizer = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    let base = index(&dir, "base.ivf.faiss", &quantizer, 50, 2);
    let delta = index(&dir, "delta.ivf.faiss", &quantizer, 12, 3);
    // Some of the base's slots, some of the delta's, interleaved as a compaction orders them.
    let from: Vec<(u16, u32)> = (0..50u32)
        .filter(|slot| slot % 3 != 0)
        .map(|slot| (0, slot))
        .chain((0..12).map(|slot| (1, slot)))
        .rev()
        .collect();
    let out = dir.join("merged.ivf.faiss");
    let count = write_merged(&[&base, &delta], &[50, 12], &from, &out).unwrap();
    assert_eq!(count, from.len() as u64);
    let merged = IvfLayout::open(&out).unwrap();
    assert_eq!(merged.ntotal(), from.len() as u64);
    assert_ne!(merged.fingerprint(), base.fingerprint());
    for (new, &(seg, slot)) in from.iter().enumerate() {
        let source = if seg == 0 { &base } else { &delta };
        assert_eq!(code_of(&merged, new as u32), code_of(source, slot));
    }
    for list in 0..NLIST {
        let ids: Vec<i64> = merged.ids(list).iter().collect();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
    }
}

#[test]
fn indexes_on_two_quantizers_are_not_merged() {
    let dir = TempDir::new("ivf_merge_two");
    let base = index(
        &dir,
        "base.ivf.faiss",
        &Spec::random(&mut Random(1), DIM, &[0; NLIST]),
        20,
        2,
    );
    let other = index(
        &dir,
        "other.ivf.faiss",
        &Spec::random(&mut Random(9), DIM, &[0; NLIST]),
        5,
        3,
    );
    let error = write_merged(
        &[&base, &other],
        &[20, 5],
        &[(0, 1), (1, 2)],
        &dir.join("x"),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("one quantizer"), "{error}");
}

/// `quantizer` with other centroids, as a retrain leaves it.
fn retrained(quantizer: &Spec) -> Spec {
    let mut other = quantizer.clone();
    other
        .centroids
        .iter_mut()
        .for_each(|value| *value = -*value);
    other
}

fn non_residual(quantizer: &Spec) -> Spec {
    let mut spec = quantizer.clone();
    spec.by_residual = false;
    spec
}

#[test]
fn a_retrain_moves_every_code_unchanged_into_its_new_list() {
    let dir = TempDir::new("ivf_relist");
    let quantizer = non_residual(&Spec::random(&mut Random(1), DIM, &[0; NLIST]));
    let base = index(&dir, "base.ivf.faiss", &quantizer, 50, 2);
    // A delta already on the new centroids keeps its own lists.
    let new = retrained(&quantizer);
    let delta = index(&dir, "delta.ivf.faiss", &new, 12, 3);
    let from: Vec<(u16, u32)> = (0..50u32)
        .map(|slot| (0, slot))
        .chain((0..12).map(|slot| (1, slot)))
        .collect();
    let centroids: Vec<u8> = new.centroids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = dir.join("relisted.ivf.faiss");
    let list_of = |new: usize, own: usize| -> Result<u32, String> {
        Ok(if new < 50 {
            (new * 7 % NLIST) as u32
        } else {
            own as u32
        })
    };
    write_relisted(
        &[&base, &delta],
        &[50, 12],
        &from,
        &centroids,
        list_of,
        &out,
    )
    .unwrap();
    let relisted = IvfLayout::open(&out).unwrap();
    assert_eq!(relisted.all_centroid_bytes(), &centroids[..]);
    assert!(relisted.same_codes(&base) && !relisted.same_quantizer(&base));
    assert_eq!(relisted.sq_bytes(), base.sq_bytes());
    for (n, &(seg, slot)) in from.iter().enumerate() {
        let (list, code) = code_of(&relisted, n as u32);
        let (own, source_code) = code_of(if seg == 0 { &base } else { &delta }, slot);
        assert_eq!(code, source_code);
        assert_eq!(list, if n < 50 { n * 7 % NLIST } else { own });
    }
}

#[test]
fn a_retrain_refuses_residual_codes_other_ranges_and_lists_past_the_last() {
    let dir = TempDir::new("ivf_relist_refused");
    let residual = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    let quantizer = non_residual(&residual);
    let base = index(&dir, "base.ivf.faiss", &quantizer, 10, 2);
    let centroids = vec![0u8; DIM * NLIST * 4];
    let from: Vec<(u16, u32)> = (0..10).map(|slot| (0, slot)).collect();
    let out = dir.join("out.ivf.faiss");
    let zero = |_: usize, _: usize| Ok(0);

    let old = index(&dir, "residual.ivf.faiss", &residual, 10, 2);
    let error = write_relisted(&[&old], &[10], &from, &centroids, zero, &out).unwrap_err();
    assert!(error.to_string().contains("non-residually"), "{error}");

    let mut ranges = quantizer.clone();
    ranges.vdiff[0] *= 2.0;
    let other = index(&dir, "ranges.ivf.faiss", &ranges, 3, 4);
    let both: Vec<(u16, u32)> = from.iter().copied().chain([(1, 0)]).collect();
    let error = write_relisted(&[&base, &other], &[10, 3], &both, &centroids, zero, &out);
    assert!(error.is_err());

    let error = write_relisted(&[&base], &[10], &from, &centroids[4..], zero, &out).unwrap_err();
    assert!(error.to_string().contains("bytes of centroids"), "{error}");

    let past = |_: usize, _: usize| Ok(NLIST as u32);
    let error = write_relisted(&[&base], &[10], &from, &centroids, past, &out).unwrap_err();
    assert!(error.to_string().contains("past the last"), "{error}");
}
