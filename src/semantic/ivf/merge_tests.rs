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
