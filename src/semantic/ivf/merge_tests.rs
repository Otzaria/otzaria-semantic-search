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

/// What the in-memory writer this replaced wrote: every list's entries gathered, then
/// copied out from the sources' mapped lists.
fn reference(
    sources: &[&IvfLayout],
    from: &[(u16, u32)],
    head: Vec<u8>,
    list_of: impl Fn(usize, usize) -> usize,
) -> Vec<u8> {
    let first = sources[0];
    let (nlist, size) = (first.nlist(), first.code_size());
    let place = |seg: usize, slot: u32| -> (usize, usize) {
        (0..nlist)
            .find_map(|list| {
                let at = sources[seg]
                    .ids(list)
                    .iter()
                    .position(|id| id == i64::from(slot))?;
                Some((list, at))
            })
            .unwrap()
    };
    let mut lists: Vec<Vec<(u32, u16, usize, usize)>> = vec![Vec::new(); nlist];
    for (new, &(seg, slot)) in from.iter().enumerate() {
        let (list, at) = place(seg as usize, slot);
        lists[list_of(new, list)].push((new as u32, seg, list, at));
    }
    let mut out = head;
    out.extend_from_slice(b"ilar");
    out.extend_from_slice(&(nlist as u64).to_le_bytes());
    out.extend_from_slice(&(size as u64).to_le_bytes());
    out.extend_from_slice(b"full");
    out.extend_from_slice(&(nlist as u64).to_le_bytes());
    for list in &lists {
        out.extend_from_slice(&(list.len() as u64).to_le_bytes());
    }
    for entries in &lists {
        for &(_, seg, list, at) in entries {
            out.extend_from_slice(&sources[seg as usize].codes(list)[at * size..(at + 1) * size]);
        }
        for &(new, ..) in entries {
            out.extend_from_slice(&i64::from(new).to_le_bytes());
        }
    }
    out
}

/// Budgets of a record or a few — many ranges, a buffer flushed many times in each — up to
/// the default.
const BUDGETS: [usize; 5] = [1, (DIM + 8) * 3, (DIM + 8) * 40, 4096, DEFAULT_BUDGET];

#[test]
fn a_merge_in_any_budget_writes_what_the_in_memory_writer_wrote() {
    let dir = TempDir::new("ivf_merge_budget");
    let quantizer = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    let base = index(&dir, "base.ivf.faiss", &quantizer, 300, 2);
    let delta = index(&dir, "delta.ivf.faiss", &quantizer, 70, 3);
    let from: Vec<(u16, u32)> = (0..300u32)
        .filter(|slot| slot % 5 != 2)
        .map(|slot| (0, slot))
        .chain((0..70).filter(|slot| slot % 2 == 0).map(|slot| (1, slot)))
        .rev()
        .collect();
    let expected = reference(
        &[&base, &delta],
        &from,
        base.head_bytes(from.len() as u64).unwrap(),
        |_, list| list,
    );
    for budget in BUDGETS {
        let out = dir.join(&format!("merged-{budget}.ivf.faiss"));
        write_merged_within(&[&base, &delta], &[300, 70], &from, &out, budget).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), expected, "budget {budget}");
    }
}

#[test]
fn a_relist_in_any_budget_writes_what_the_in_memory_writer_wrote() {
    let dir = TempDir::new("ivf_relist_budget");
    let quantizer = non_residual(&Spec::random(&mut Random(1), DIM, &[0; NLIST]));
    let base = index(&dir, "base.ivf.faiss", &quantizer, 500, 2);
    let new = retrained(&quantizer);
    let centroids: Vec<u8> = new.centroids.iter().flat_map(|v| v.to_le_bytes()).collect();
    // Lists 1 and 3 left empty; most slots in list 0.
    let target = |slot: usize| if slot.is_multiple_of(4) { 2 } else { 0 };
    let from: Vec<(u16, u32)> = (0..500).map(|slot| (0, slot)).collect();
    let mut head = base.head_bytes(500).unwrap();
    head[base.centroids_range()].copy_from_slice(&centroids);
    let expected = reference(&[&base], &from, head, |new, _| target(new));
    for budget in BUDGETS {
        let out = dir.join(&format!("relisted-{budget}.ivf.faiss"));
        let count = write_relisted(
            &base,
            500,
            &centroids,
            |slot, _| Ok(target(slot as usize) as u32),
            &out,
            budget,
        )
        .unwrap();
        assert_eq!(count, 500);
        assert_eq!(std::fs::read(&out).unwrap(), expected, "budget {budget}");
        let relisted = IvfLayout::open(&out).unwrap();
        assert_eq!((relisted.list_len(1), relisted.list_len(3)), (0, 0));
    }
}

#[test]
fn an_index_of_empty_lists_is_relisted_to_one() {
    let dir = TempDir::new("ivf_relist_empty");
    let quantizer = non_residual(&Spec::random(&mut Random(1), DIM, &[0; NLIST]));
    let empty = index(&dir, "empty.ivf.faiss", &quantizer, 0, 2);
    let centroids: Vec<u8> = retrained(&quantizer)
        .centroids
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let out = dir.join("out.ivf.faiss");
    let count = write_relisted(&empty, 0, &centroids, |_, own| Ok(own as u32), &out, 1).unwrap();
    assert_eq!(count, 0);
    let relisted = IvfLayout::open(&out).unwrap();
    assert_eq!(
        (relisted.ntotal(), relisted.all_centroid_bytes()),
        (0, &centroids[..])
    );
}

#[test]
fn a_retrain_moves_every_code_unchanged_into_its_new_list() {
    let dir = TempDir::new("ivf_relist");
    let quantizer = non_residual(&Spec::random(&mut Random(1), DIM, &[0; NLIST]));
    let base = index(&dir, "base.ivf.faiss", &quantizer, 50, 2);
    let new = retrained(&quantizer);
    let centroids: Vec<u8> = new.centroids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = dir.join("relisted.ivf.faiss");
    let list_of = |slot: u32, _: usize| -> Result<u32, String> { Ok(slot * 7 % NLIST as u32) };
    write_relisted(&base, 50, &centroids, list_of, &out, 64).unwrap();
    let relisted = IvfLayout::open(&out).unwrap();
    assert_eq!(relisted.all_centroid_bytes(), &centroids[..]);
    assert!(relisted.same_codes(&base) && !relisted.same_quantizer(&base));
    assert_eq!(relisted.sq_bytes(), base.sq_bytes());
    for slot in 0..50u32 {
        let (list, code) = code_of(&relisted, slot);
        assert_eq!(code, code_of(&base, slot).1);
        assert_eq!(list, slot as usize * 7 % NLIST);
    }
}

#[test]
fn a_retrain_refuses_residual_codes_other_centroids_and_lists_past_the_last() {
    let dir = TempDir::new("ivf_relist_refused");
    let residual = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    let quantizer = non_residual(&residual);
    let base = index(&dir, "base.ivf.faiss", &quantizer, 10, 2);
    let centroids = vec![0u8; DIM * NLIST * 4];
    let out = dir.join("out.ivf.faiss");
    let zero = |_: u32, _: usize| Ok(0);

    let old = index(&dir, "residual.ivf.faiss", &residual, 10, 2);
    let error = write_relisted(&old, 10, &centroids, zero, &out, 64).unwrap_err();
    assert!(error.to_string().contains("non-residually"), "{error}");

    let error = write_relisted(&base, 10, &centroids[4..], zero, &out, 64).unwrap_err();
    assert!(error.to_string().contains("bytes of centroids"), "{error}");

    let past = |_: u32, _: usize| Ok(NLIST as u32);
    let error = write_relisted(&base, 10, &centroids, past, &out, 64).unwrap_err();
    assert!(error.to_string().contains("past the last"), "{error}");

    let error = write_relisted(&base, 11, &centroids, zero, &out, 64).unwrap_err();
    assert!(error.to_string().contains("11 slots"), "{error}");
}

#[test]
fn ids_that_are_not_the_slots_are_refused() {
    let dir = TempDir::new("ivf_merge_ids");
    let quantizer = Spec::random(&mut Random(1), DIM, &[0; NLIST]);
    let mut twice = quantizer.clone();
    twice.lists = vec![Vec::new(); NLIST];
    twice.lists[0] = vec![(vec![1; DIM], 0), (vec![2; DIM], 1)];
    twice.lists[1] = vec![(vec![3; DIM], 1)];
    twice.sparse = false;
    let layout = IvfLayout::open(&twice.write(&dir, "twice.ivf.faiss")).unwrap();
    let error = write_merged(&[&layout], &[3], &[(0, 0)], &dir.join("x")).unwrap_err();
    assert!(error.to_string().contains("twice"), "{error}");
    let error = write_merged(&[&layout], &[2], &[(0, 0)], &dir.join("x")).unwrap_err();
    assert!(error.to_string().contains("3 vectors"), "{error}");
    twice.lists[1][0].1 = 5;
    let layout = IvfLayout::open(&twice.write(&dir, "past.ivf.faiss")).unwrap();
    let error = write_merged(&[&layout], &[3], &[(0, 0)], &dir.join("x")).unwrap_err();
    assert!(error.to_string().contains("not a slot"), "{error}");
}
