//! The scan against brute force: the same hits, in the same order, at any thread count,
//! under any filter, with deleted slots and every kind of record.

use super::codec::Codec;
use super::kernel::{dot_f32, nibbles_scalar, select, PreparedQuery};
use super::reader::Segment;
use super::scan::{
    queries_per_pass, scan, scan_many, scan_reporting, scan_selected, scan_with,
    scan_with_penalties, score_slots_many, DuplicateSlots, Link, ReverseLink, ScanPenalties,
    ScanRequest, ScanSegment, ScanSet, LINK_UNRESOLVED, MIN_SLOTS_PER_THREAD, QUERIES_PER_PASS,
};
use super::testing::{key, random_books, spec, write_segment, Random, TempDir, TestBook};
use crate::cancellation::{probe, CancellationToken, SCAN_CHECK_INTERVAL};
use crate::distribution::package::PackageKind;
use crate::errors::VectorStoreError;
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::resolve::{BookSet, SelectedSlot, SlotRef, VectorHit, MAX_RECORDS_PER_HIT};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

const DIM: usize = 64;

#[test]
fn selected_slots_use_live_roles_before_top_k_at_every_codec() {
    use crate::semantic::oxv::occurrence::ALIAS_WINDOW;
    let dir = TempDir::new("selected_roles");
    let mut book = TestBook::named("id:7");
    for (slot, cosine) in [1.0_f32, 0.95, 0.90, 0.85].into_iter().enumerate() {
        let mut vector = vec![0.0; DIM];
        vector[0] = cosine;
        vector[1] = (1.0 - cosine * cosine).sqrt();
        book.primary.push((key(slot as u64), slot as u32, vector));
    }
    let vectors: Vec<_> = book.primary.iter().map(|(_, _, v)| v.as_slice()).collect();
    for codec in [
        int8(&vectors),
        per_vector(&vectors),
        rotated(&vectors),
        Codec::f32(DIM).unwrap(),
    ] {
        let path = dir.join(codec.name());
        write_segment(
            &path,
            spec(PackageKind::Base, 0, 1),
            codec,
            &[book.clone()],
            &[],
        );
        let segment = Segment::open(&path).unwrap();
        let views = [ScanSegment {
            segment: &segment,
            deleted: &[],
            links: &[],
        }];
        let set = ScanSet {
            segments: &views,
            reverse_links: &[],
        };
        let query = PreparedQuery::new(&book.primary[0].2, segment.codec()).unwrap();
        let selected: Vec<_> = [(1, ALIAS_WINDOW), (2, 0), (3, 1)]
            .into_iter()
            .map(|(slot, window)| SelectedSlot {
                slot: SlotRef {
                    seg: 0,
                    slot,
                    key: segment.key(slot),
                },
                window,
            })
            .collect();
        let request = ScanRequest {
            top_k: 1,
            books: None,
            threads: 1,
            window_penalty: 0.1,
        };
        let penalties = ScanPenalties {
            window: 0.1,
            alias: 0.2,
        };
        let found = scan_selected(
            &set,
            &[],
            &[],
            &query,
            &request,
            &selected,
            penalties,
            &CancellationToken::new(),
            false,
        )
        .unwrap();
        assert_eq!(found[0].key, segment.key(2), "{}", segment.codec().name());
        assert_eq!(found[0].window, 0);
        let found = scan_selected(
            &set,
            &[],
            &[],
            &query,
            &request,
            &selected,
            ScanPenalties {
                alias: 0.01,
                ..penalties
            },
            &CancellationToken::new(),
            false,
        )
        .unwrap();
        assert_eq!(found[0].key, segment.key(1));
        assert_eq!(found[0].window, ALIAS_WINDOW);
        assert_eq!(found[0].applied_penalty, 0.01);
        assert_eq!(
            segment.slot_window(found[0].slot),
            0,
            "the stored outside role must not win"
        );
        let mut repeated = selected.clone();
        repeated.extend(selected.iter().rev());
        let all = scan_selected(
            &set,
            &[],
            &[],
            &query,
            &ScanRequest {
                top_k: 10,
                ..request
            },
            &repeated,
            penalties,
            &CancellationToken::new(),
            false,
        )
        .unwrap();
        assert_eq!(all.len(), 3, "duplicate selections do not spend top-k");
        assert!(
            all.iter().all(|hit| hit.key != segment.key(0)),
            "unselected best vector is absent"
        );
        let primary = SelectedSlot {
            window: 0,
            ..selected[0]
        };
        for same_key in [vec![selected[0], primary], vec![primary, selected[0]]] {
            let found = scan_selected(
                &set,
                &[],
                &[],
                &query,
                &request,
                &same_key,
                penalties,
                &CancellationToken::new(),
                false,
            )
            .unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].key, segment.key(1));
            assert_eq!(
                found[0].window, 0,
                "the cheaper allowed role wins in either order"
            );
            assert_eq!(found[0].applied_penalty, 0.0);
        }
    }
}

#[test]
fn selected_slots_ignore_stale_deleted_and_missing_positions() {
    let fixture = Fixture::new(2, 8, 427, per_vector);
    let views = fixture.scan_segments();
    let set = ScanSet {
        segments: &views,
        reverse_links: &fixture.reverse,
    };
    let segment = &fixture.segments[0];
    let mut selected = vec![
        SelectedSlot {
            slot: SlotRef {
                seg: 0,
                slot: 0,
                key: segment.key(0),
            },
            window: 0,
        },
        SelectedSlot {
            slot: SlotRef {
                seg: 0,
                slot: 3,
                key: segment.key(3),
            },
            window: 0,
        },
        SelectedSlot {
            slot: SlotRef {
                seg: 0,
                slot: 4,
                key: key(99_999),
            },
            window: 0,
        },
        SelectedSlot {
            slot: SlotRef {
                seg: u16::MAX,
                slot: 0,
                key: key(0),
            },
            window: 0,
        },
        SelectedSlot {
            slot: SlotRef {
                seg: 0,
                slot: u32::MAX,
                key: key(0),
            },
            window: 0,
        },
    ];
    let query = PreparedQuery::new(&Random(428).unit(DIM), segment.codec()).unwrap();
    let request = ScanRequest {
        top_k: 10,
        books: None,
        threads: 1,
        window_penalty: 0.04,
    };
    let penalties = ScanPenalties {
        window: 0.04,
        alias: 0.02,
    };
    let found = scan_selected(
        &set,
        &[],
        &[],
        &query,
        &request,
        &selected,
        penalties,
        &CancellationToken::new(),
        false,
    )
    .unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].slot, 0);
    selected.clear();
    assert!(scan_selected(
        &set,
        &[],
        &[],
        &query,
        &request,
        &selected,
        penalties,
        &CancellationToken::new(),
        false
    )
    .unwrap()
    .is_empty());
}

#[test]
fn selected_slots_stop_during_scoring_without_returning_partial_hits() {
    let fixture = Fixture::new(2, 600, 429, per_vector);
    let views = fixture.scan_segments();
    let set = ScanSet {
        segments: &views,
        reverse_links: &fixture.reverse,
    };
    let segment = &fixture.segments[0];
    let selected: Vec<_> = (0..segment.slot_count())
        .map(|slot| SelectedSlot {
            slot: SlotRef {
                seg: 0,
                slot,
                key: segment.key(slot),
            },
            window: 0,
        })
        .collect();
    let query = PreparedQuery::new(&Random(430).unit(DIM), segment.codec()).unwrap();
    let token = CancellationToken::new();
    let (result, seen) = probe::cancelling_at(&token, SCAN_CHECK_INTERVAL, || {
        scan_selected(
            &set,
            &[],
            &[],
            &query,
            &ScanRequest {
                top_k: 10,
                books: None,
                threads: 1,
                window_penalty: 0.04,
            },
            &selected,
            ScanPenalties {
                window: 0.04,
                alias: 0.02,
            },
            &token,
            false,
        )
    });
    assert!(matches!(result, Err(VectorStoreError::Cancelled)));
    assert_eq!(seen.last(), Some(&SCAN_CHECK_INTERVAL));
}

/// A base and a delta over it: the base's books, the delta's new books, extras across
/// books, foreign records linked into the base, a few deleted slots.
struct Fixture {
    _dir: TempDir,
    segments: Vec<Segment>,
    deleted: Vec<Vec<u64>>,
    links: Vec<Vec<Link>>,
    reverse: Vec<ReverseLink>,
}

impl Fixture {
    fn new(books: usize, per_book: usize, seed: u64, codec: impl Fn(&[&[f32]]) -> Codec) -> Self {
        let dir = TempDir::new("scan");
        let mut random = Random(seed);
        let mut base_books = random_books(&mut random, books, per_book, DIM, 0);
        // Book 1 also holds book 0's first two keys, and book 0 holds its own third key a
        // second time further down.
        base_books[1].extras = vec![(1000, 0), (1001, 1)];
        base_books[0].extras = vec![(500, 2)];
        let vectors: Vec<&[f32]> = base_books
            .iter()
            .flat_map(|book| book.primary.iter().map(|(_, _, v)| v.as_slice()))
            .collect();
        let codec = codec(&vectors);
        let base = dir.join("base.oxv");
        write_segment(
            &base,
            spec(PackageKind::Base, 0, 29),
            codec.clone(),
            &base_books,
            &[],
        );

        // The delta: one new book, and an existing one gaining two records of base keys.
        let mut new_book = TestBook::named("id:99999");
        new_book.primary = (0..per_book)
            .map(|i| (key(1_000_000 + i as u64), i as u32, random.unit(DIM)))
            .collect();
        new_book.foreign = vec![(key(5), 77), (key(123_456_789), 3)];
        let mut grown = TestBook::named("id:00002");
        grown.foreign = vec![(key(0), 900)];
        let delta = dir.join("delta.oxv");
        write_segment(
            &delta,
            spec(PackageKind::Delta, 29, 30),
            codec,
            &[grown, new_book],
            &[],
        );

        let segments = vec![
            Segment::open(&base).unwrap(),
            Segment::open(&delta).unwrap(),
        ];
        // Slot 3 of the base is deleted, as a tombstone would; so is slot 0 of the delta.
        let mut deleted = vec![
            vec![0u64; (segments[0].slot_count() as usize).div_ceil(64)],
            vec![0u64; (segments[1].slot_count() as usize).div_ceil(64)],
        ];
        deleted[0][0] |= 1 << 3;
        deleted[1][0] |= 1;
        // The delta's foreign records, resolved against the base by key.
        let base_slots: HashMap<ChunkKey, u32> = (0..segments[0].slot_count())
            .map(|slot| (segments[0].key(slot), slot))
            .collect();
        let links: Vec<Link> = (0..segments[1].foreign_count())
            .map(|index| {
                let (key, _, _) = segments[1].foreign_record(index);
                match base_slots.get(&key) {
                    Some(slot) => Link {
                        seg: 0,
                        flags: 0,
                        slot: *slot,
                    },
                    None => Link {
                        seg: 0,
                        flags: LINK_UNRESOLVED,
                        slot: 0,
                    },
                }
            })
            .collect();
        let mut reverse: Vec<ReverseLink> = links
            .iter()
            .enumerate()
            .filter_map(|(index, link)| {
                link.target().map(|(seg, slot)| ReverseLink {
                    target_seg: seg,
                    target_slot: slot,
                    from_seg: 1,
                    foreign: index as u32,
                })
            })
            .collect();
        reverse.sort();
        Self {
            _dir: dir,
            segments,
            deleted,
            links: vec![Vec::new(), links],
            reverse,
        }
    }

    fn scan_segments(&self) -> Vec<ScanSegment<'_>> {
        self.segments
            .iter()
            .zip(&self.deleted)
            .zip(&self.links)
            .map(|((segment, deleted), links)| ScanSegment {
                segment,
                deleted,
                links,
            })
            .collect()
    }

    /// Every live slot, scored and ordered by the scan's total order, then deduplicated by
    /// key — what the scan must return, computed the slow way.
    fn brute_force(
        &self,
        query: &PreparedQuery,
        admit: impl Fn(u16, u32) -> bool,
    ) -> Vec<(i32, ChunkKey, u16, u32)> {
        let (kernel, _) = select();
        let mut all = Vec::new();
        for (seg, segment) in self.segments.iter().enumerate() {
            for slot in 0..segment.slot_count() {
                let deleted = self.deleted[seg][slot as usize / 64] & (1 << (slot % 64)) != 0;
                if deleted || !admit(seg as u16, slot) {
                    continue;
                }
                let vector = segment.vector(slot);
                let rank = match query {
                    PreparedQuery::Int8 { q16, .. } => kernel(q16, vector),
                    PreparedQuery::Int8PerVector { q16, .. } => super::kernel::ordered(
                        kernel(q16, vector) as f32 * segment.vector_scale(slot).unwrap(),
                    ),
                    PreparedQuery::Rotated { .. } => super::kernel::ordered(rotated_score(
                        query,
                        vector,
                        segment.vector_scale(slot).unwrap(),
                    )),
                    PreparedQuery::Float { q } => super::kernel::ordered(dot_f32(q, vector)),
                };
                all.push((rank, segment.key(slot), seg as u16, slot));
            }
        }
        all.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then(a.1.cmp(&b.1))
                .then((a.2, a.3).cmp(&(b.2, b.3)))
        });
        let mut seen = std::collections::HashSet::new();
        all.retain(|entry| seen.insert(entry.1));
        all
    }
}

fn int8(vectors: &[&[f32]]) -> Codec {
    Codec::calibrate_i8_sym_dim(vectors, 1.0).unwrap()
}

/// `rot192-i8i4` at this width: 32 int8 and 16 4-bit components, in format 3.
fn rotated(vectors: &[&[f32]]) -> Codec {
    Codec::fit_rot_i8i4(vectors, 32, 16).unwrap()
}

/// A rotated score the slow way: the scalar kernels, combined as the scan combines them.
fn rotated_score(query: &PreparedQuery, vector: &[u8], scale: f32) -> f32 {
    let PreparedQuery::Rotated {
        head,
        inv_head,
        tail_lo,
        tail_hi,
        inv_tail,
        constant,
        ..
    } = query
    else {
        panic!("a rotated query");
    };
    let (codes, packed) = vector.split_at(head.len());
    let acc8 = super::kernel::dot_scalar(head, codes);
    let acc4 = nibbles_scalar(tail_lo, tail_hi, packed);
    acc8 as f32 * scale * inv_head + (constant + acc4 as f32 * inv_tail)
}

fn per_vector(vectors: &[&[f32]]) -> Codec {
    Codec::i8_sym_vec(vectors[0].len()).unwrap()
}

fn run(
    fixture: &Fixture,
    query: &PreparedQuery,
    top_k: usize,
    books: Option<&BookSet>,
    threads: usize,
) -> Vec<(i32, ChunkKey, u16, u32)> {
    let segments = fixture.scan_segments();
    let set = ScanSet {
        segments: &segments,
        reverse_links: &fixture.reverse,
    };
    let request = ScanRequest {
        top_k,
        books,
        threads,
        window_penalty: 0.0,
    };
    let hits = scan(&set, query, &request, &CancellationToken::new()).unwrap();
    ranked(fixture, query, hits)
}

/// Each hit as `(rank, key, seg, slot)`, its score checked against the rank its vector
/// has for `query` and its key against its slot's.
fn ranked(
    fixture: &Fixture,
    query: &PreparedQuery,
    hits: Vec<VectorHit>,
) -> Vec<(i32, ChunkKey, u16, u32)> {
    let (kernel, _) = select();
    hits.into_iter()
        .map(|hit| {
            let vector = fixture.segments[hit.seg as usize].vector(hit.slot);
            let rank = match query {
                PreparedQuery::Int8 { q16, inv_scale } => {
                    let rank = kernel(q16, vector);
                    assert_eq!(hit.score, rank as f32 * inv_scale);
                    rank
                }
                PreparedQuery::Int8PerVector { q16, inv_scale } => {
                    let scale = fixture.segments[hit.seg as usize]
                        .vector_scale(hit.slot)
                        .unwrap();
                    let product = kernel(q16, vector) as f32 * scale;
                    assert_eq!(hit.score, product * inv_scale);
                    super::kernel::ordered(product)
                }
                PreparedQuery::Rotated { .. } => {
                    let scale = fixture.segments[hit.seg as usize]
                        .vector_scale(hit.slot)
                        .unwrap();
                    assert_eq!(hit.score, rotated_score(query, vector, scale));
                    super::kernel::ordered(hit.score)
                }
                PreparedQuery::Float { q } => {
                    assert_eq!(hit.score, dot_f32(q, vector));
                    super::kernel::ordered(hit.score)
                }
            };
            assert_eq!(hit.key, fixture.segments[hit.seg as usize].key(hit.slot));
            (rank, hit.key, hit.seg, hit.slot)
        })
        .collect()
}

/// The top `k` of a scan is the top `k` of a full sort, for every `k` — the threshold, the
/// lazy key and the tie-breaking included — and deleted slots never appear.
#[test]
fn the_top_k_is_the_head_of_a_full_sort() {
    for (seed, codec) in [
        (31u64, int8 as fn(&[&[f32]]) -> Codec),
        (32, |v: &[&[f32]]| Codec::f32(v[0].len()).unwrap()),
        (37, per_vector),
        (38, rotated),
    ] {
        let fixture = Fixture::new(40, 50, seed, codec);
        let mut random = Random(seed + 100);
        let query = PreparedQuery::new(&random.unit(DIM), fixture.segments[0].codec()).unwrap();
        let expected = fixture.brute_force(&query, |_, _| true);
        for k in [1, 2, 10, 137, expected.len(), expected.len() + 50] {
            let got = run(&fixture, &query, k, None, 1);
            assert_eq!(got, expected[..k.min(expected.len())], "k {k}");
        }
        assert!(run(&fixture, &query, 0, None, 1).is_empty());
        let all = run(&fixture, &query, usize::MAX >> 8, None, 3);
        assert!(!all
            .iter()
            .any(|(_, _, seg, slot)| (*seg, *slot) == (0, 3) || (*seg, *slot) == (1, 0)));
    }
}

/// Ties are broken by key, so a vector set holding many equal scores still answers the
/// same way every time.
#[test]
fn equal_scores_are_ordered_by_key() {
    let dir = TempDir::new("ties");
    let vector: Vec<f32> = (0..DIM).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let mut book = TestBook::named("id:1");
    book.primary = (0..300)
        .map(|i| (key(i), i as u32, vector.clone()))
        .collect();
    let path = dir.join("ties.oxv");
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 30),
        int8(&[vector.as_slice()]),
        &[book],
        &[],
    );
    let segment = Segment::open(&path).unwrap();
    let segments = [ScanSegment {
        segment: &segment,
        deleted: &[],
        links: &[],
    }];
    let set = ScanSet {
        segments: &segments,
        reverse_links: &[],
    };
    let query = PreparedQuery::new(&vector, segment.codec()).unwrap();
    for threads in [1, 4] {
        let hits = scan(
            &set,
            &query,
            &ScanRequest {
                top_k: 25,
                books: None,
                threads,
                window_penalty: 0.0,
            },
            &CancellationToken::new(),
        )
        .unwrap();
        let keys: Vec<ChunkKey> = hits.iter().map(|hit| hit.key).collect();
        let mut expected: Vec<ChunkKey> = (0..300).map(key).collect();
        expected.sort();
        assert_eq!(keys, expected[..25]);
    }
}

/// The partition into threads changes nothing: one thread and eight return the same hits,
/// in the same order, with the same records.
#[test]
fn one_thread_and_eight_return_the_same_hits() {
    for codec in [int8 as fn(&[&[f32]]) -> Codec, per_vector, rotated] {
        threads_agree(Fixture::new(200, 300, 33, codec));
    }
}

fn threads_agree(fixture: Fixture) {
    let segments = fixture.scan_segments();
    let set = ScanSet {
        segments: &segments,
        reverse_links: &fixture.reverse,
    };
    let mut random = Random(34);
    for _ in 0..5 {
        let query = PreparedQuery::new(&random.unit(DIM), fixture.segments[0].codec()).unwrap();
        let one = scan(
            &set,
            &query,
            &ScanRequest {
                top_k: 100,
                books: None,
                threads: 1,
                window_penalty: 0.0,
            },
            &CancellationToken::new(),
        )
        .unwrap();
        for threads in [2, 3, 8] {
            let many = scan(
                &set,
                &query,
                &ScanRequest {
                    top_k: 100,
                    books: None,
                    threads,
                    window_penalty: 0.0,
                },
                &CancellationToken::new(),
            )
            .unwrap();
            assert_eq!(many, one, "{threads} threads");
        }
    }
}

/// A filter scans the admitted books' ranges plus what their extras and foreign records
/// point to, and returns exactly what filtering a full scan by records would.
#[test]
fn a_filtered_scan_is_a_full_scan_filtered_by_records() {
    let fixture = Fixture::new(60, 40, 35, int8);
    let mut random = Random(36);
    let query = PreparedQuery::new(&random.unit(DIM), fixture.segments[0].codec()).unwrap();
    // Which books hold each live slot's key, from every kind of record.
    let mut holders: HashMap<(u16, u32), Vec<String>> = HashMap::new();
    for (seg, segment) in fixture.segments.iter().enumerate() {
        let seg = seg as u16;
        for book in segment.books() {
            for slot in book.slots.clone() {
                holders
                    .entry((seg, slot))
                    .or_default()
                    .push(book.name.to_string());
            }
            for extra in book.extras.clone() {
                let (slot, _) = segment.extra(extra);
                holders
                    .entry((seg, slot))
                    .or_default()
                    .push(book.name.to_string());
            }
            for foreign in book.foreign.clone() {
                if let Some(target) = fixture.links[seg as usize][foreign as usize].target() {
                    holders
                        .entry(target)
                        .or_default()
                        .push(book.name.to_string());
                }
            }
        }
    }
    for filter in [
        vec!["id:00001"],
        vec!["id:00000", "id:00007", "id:00031"],
        vec!["id:00002"],
        vec!["id:99999"],
        vec!["id:no-such-book"],
    ] {
        let books: BookSet = filter.iter().copied().collect();
        let expected = fixture.brute_force(&query, |seg, slot| {
            holders
                .get(&(seg, slot))
                .is_some_and(|names| names.iter().any(|name| books.contains(name)))
        });
        for threads in [1, 4] {
            let got = run(&fixture, &query, 1000, Some(&books), threads);
            assert_eq!(got, expected, "{filter:?}, {threads} threads");
        }
    }
}

/// A hit carries its primary record, its extras and the foreign records of later deltas,
/// the admitted books first.
#[test]
fn a_hit_carries_every_record_of_its_key_admitted_books_first() {
    let fixture = Fixture::new(10, 20, 37, int8);
    let segments = fixture.scan_segments();
    let set = ScanSet {
        segments: &segments,
        reverse_links: &fixture.reverse,
    };
    // Key 0: primary in book 0 at hint 0, an extra in book 1 at hint 1000, and a foreign
    // record in the delta's book id:00002 at hint 900. A query equal to its vector puts it
    // first.
    let mut decoded = vec![0f32; DIM];
    fixture.segments[0].codec().decode(
        fixture.segments[0].vector(0),
        fixture.segments[0].vector_scale(0),
        &mut decoded,
    );
    let norm = decoded.iter().map(|x| x * x).sum::<f32>().sqrt();
    let query: Vec<f32> = decoded.iter().map(|x| x / norm).collect();
    let query = PreparedQuery::new(&query, fixture.segments[0].codec()).unwrap();

    let hits = scan(
        &set,
        &query,
        &ScanRequest {
            top_k: 1,
            books: None,
            threads: 1,
            window_penalty: 0.0,
        },
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(hits[0].key, key(0));
    let records: Vec<(&str, u32)> = hits[0].records.iter().map(|r| (&*r.book, r.hint)).collect();
    assert_eq!(
        records,
        [("id:00000", 0), ("id:00001", 1000), ("id:00002", 900)]
    );

    let books: BookSet = ["id:00002"].into_iter().collect();
    let hits = scan(
        &set,
        &query,
        &ScanRequest {
            top_k: 1,
            books: Some(&books),
            threads: 1,
            window_penalty: 0.0,
        },
        &CancellationToken::new(),
    )
    .unwrap();
    let records: Vec<(&str, u32)> = hits[0].records.iter().map(|r| (&*r.book, r.hint)).collect();
    assert_eq!(
        records,
        [("id:00002", 900), ("id:00000", 0), ("id:00001", 1000)]
    );
}

/// A key held in a thousand books carries 32 of them.
#[test]
fn a_hit_carries_at_most_32_records() {
    let dir = TempDir::new("boilerplate");
    let mut random = Random(38);
    let mut books = vec![TestBook::named("id:0000")];
    books[0].primary = vec![(key(1), 0, random.unit(DIM))];
    for b in 1..1000 {
        let mut book = TestBook::named(&format!("id:{b:04}"));
        book.extras = vec![(5, 0)];
        books.push(book);
    }
    let path = dir.join("many.oxv");
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 30),
        int8(&[books[0].primary[0].2.as_slice()]),
        &books,
        &[],
    );
    let segment = Segment::open(&path).unwrap();
    let segments = [ScanSegment {
        segment: &segment,
        deleted: &[],
        links: &[],
    }];
    let set = ScanSet {
        segments: &segments,
        reverse_links: &[],
    };
    let query = PreparedQuery::new(&random.unit(DIM), segment.codec()).unwrap();
    let wanted: BookSet = ["id:0999"].into_iter().collect();
    let hits = scan(
        &set,
        &query,
        &ScanRequest {
            top_k: 1,
            books: Some(&wanted),
            threads: 1,
            window_penalty: 0.0,
        },
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(hits[0].records.len(), MAX_RECORDS_PER_HIT);
    assert_eq!(
        &*hits[0].records[0].book, "id:0999",
        "the admitted book comes first"
    );
}

/// A token cancelled before the scan stops it at its first checkpoint; one cancelled at a
/// checkpoint stops it there, on the calling thread.
#[test]
fn a_cancelled_scan_stops_at_its_next_checkpoint() {
    let fixture = Fixture::new(100, 100, 39, int8);
    let segments = fixture.scan_segments();
    let set = ScanSet {
        segments: &segments,
        reverse_links: &fixture.reverse,
    };
    let query = PreparedQuery::new(&Random(40).unit(DIM), fixture.segments[0].codec()).unwrap();
    let request = ScanRequest {
        top_k: 10,
        books: None,
        threads: 1,
        window_penalty: 0.0,
    };

    let token = CancellationToken::new();
    let (result, seen) = probe::checkpoints_of(|| scan(&set, &query, &request, &token));
    assert!(result.is_ok());
    let slots = 100 * 100 + 100;
    let expected: Vec<usize> = std::iter::once(0)
        .chain((0..slots).step_by(SCAN_CHECK_INTERVAL))
        .collect();
    assert_eq!(seen, expected, "one look first, then every interval");

    let token = CancellationToken::new();
    let at = 3 * SCAN_CHECK_INTERVAL;
    let (result, seen) = probe::cancelling_at(&token, at, || scan(&set, &query, &request, &token));
    assert!(matches!(result, Err(VectorStoreError::Cancelled)));
    assert_eq!(seen.last(), Some(&at));

    let token = CancellationToken::new();
    token.cancel();
    let (result, seen) = probe::checkpoints_of(|| scan(&set, &query, &request, &token));
    assert!(matches!(result, Err(VectorStoreError::Cancelled)));
    assert_eq!(seen, [0]);
}

/// Cancelled from another thread while four scan, every one of them stops within two
/// intervals of where it was when the token was cancelled: it notices at its next
/// checkpoint, and the position it last reported is at most one interval behind it.
///
/// On a busy machine the cancelling thread can be descheduled until a worker has all but
/// finished its share — a run that shows nothing, which is run again.
#[test]
fn a_scan_on_four_threads_stops_within_two_intervals_of_a_cancel() {
    let fixture = Fixture::new(200, 1000, 41, int8);
    let segments = fixture.scan_segments();
    let set = ScanSet {
        segments: &segments,
        reverse_links: &fixture.reverse,
    };
    let query = PreparedQuery::new(&Random(42).unit(DIM), fixture.segments[0].codec()).unwrap();
    let request = ScanRequest {
        top_k: 10,
        books: None,
        threads: 4,
        window_penalty: 0.0,
    };
    let share = (200 * 1000 + 1000) / 4;

    for attempt in 1.. {
        let progress: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
        let token = CancellationToken::new();
        let (result, snapshot) = std::thread::scope(|scope| {
            let scan =
                scope.spawn(|| scan_reporting(&set, &query, &request, &token, Some(&progress)));
            let started = std::time::Instant::now();
            while progress[0].load(Ordering::Relaxed) < 4 * SCAN_CHECK_INTERVAL {
                assert!(started.elapsed().as_secs() < 60, "the scan never got going");
                std::thread::yield_now();
            }
            token.cancel();
            let snapshot: Vec<usize> = progress.iter().map(|p| p.load(Ordering::Relaxed)).collect();
            (scan.join().unwrap(), snapshot)
        });
        let mid_scan = snapshot
            .iter()
            .all(|before| before + 2 * SCAN_CHECK_INTERVAL < share);
        if !mid_scan {
            assert!(
                attempt < 50,
                "in {attempt} runs the cancel never came mid-scan"
            );
            continue;
        }
        assert!(matches!(result, Err(VectorStoreError::Cancelled)));
        for (worker, (counter, before)) in progress.iter().zip(&snapshot).enumerate() {
            let stopped = counter.load(Ordering::Relaxed);
            assert!(
                stopped <= before + 2 * SCAN_CHECK_INTERVAL,
                "worker {worker} went on from {before} to {stopped}"
            );
        }
        break;
    }
}

/// [`scan_with`] of `fixture` under `request`'s fields, weighing `also` besides.
fn run_with(
    fixture: &Fixture,
    query: &PreparedQuery,
    top_k: usize,
    books: Option<&BookSet>,
    also: &[SlotRef],
    threads: usize,
) -> Vec<VectorHit> {
    let segments = fixture.scan_segments();
    let set = ScanSet {
        segments: &segments,
        reverse_links: &fixture.reverse,
    };
    let request = ScanRequest {
        top_k,
        books,
        threads,
        window_penalty: 0.0,
    };
    scan_with(&set, query, &request, also, &CancellationToken::new()).unwrap()
}

/// Slot `slot` of segment `seg`, named by the key it holds.
fn slot_ref(fixture: &Fixture, seg: u16, slot: u32) -> SlotRef {
    SlotRef {
        seg,
        slot,
        key: fixture.segments[seg as usize].key(slot),
    }
}

/// A hit as its bits: score, key, records, segment and slot.
type HitBits = (u32, ChunkKey, Vec<(String, u32)>, u16, u32);

/// Hits as their bits: a score that differs in its last bit is a different hit.
fn bits(hits: &[VectorHit]) -> Vec<HitBits> {
    hits.iter()
        .map(|hit| {
            (
                hit.score.to_bits(),
                hit.key,
                hit.records
                    .iter()
                    .map(|record| (record.book.to_string(), record.hint))
                    .collect(),
                hit.seg,
                hit.slot,
            )
        })
        .collect()
}

/// With nothing to weigh besides, `scan_with` is the scan, bit for bit: every codec, with
/// and without a filter, for every `k` and at every thread count.
#[test]
fn a_scan_with_nothing_besides_is_the_scan_bit_for_bit() {
    for (seed, codec) in [
        (51u64, int8 as fn(&[&[f32]]) -> Codec),
        (52, |v: &[&[f32]]| Codec::f32(v[0].len()).unwrap()),
        (53, per_vector),
    ] {
        let fixture = Fixture::new(60, 40, seed, codec);
        let segments = fixture.scan_segments();
        let set = ScanSet {
            segments: &segments,
            reverse_links: &fixture.reverse,
        };
        let query =
            PreparedQuery::new(&Random(seed + 7).unit(DIM), fixture.segments[0].codec()).unwrap();
        let one: BookSet = ["id:00001"].into_iter().collect();
        let several: BookSet = ["id:00000", "id:00007", "id:99999"].into_iter().collect();
        for books in [None, Some(&one), Some(&several)] {
            for top_k in [0, 1, 10, 500, 5000] {
                for threads in [1, 2, 3, 8] {
                    let request = ScanRequest {
                        top_k,
                        books,
                        threads,
                        window_penalty: 0.0,
                    };
                    let plain = scan(&set, &query, &request, &CancellationToken::new()).unwrap();
                    let with =
                        scan_with(&set, &query, &request, &[], &CancellationToken::new()).unwrap();
                    assert_eq!(
                        bits(&with),
                        bits(&plain),
                        "{books:?}, k {top_k}, {threads} threads"
                    );
                }
            }
        }
    }
}

/// A slot the filter does not reach is weighed at the score, and with the records, a full
/// scan gives it, and every hit of the filtered scan stays as it was: the result is the
/// filtered scan's hits and the best `k` of the others, merged in the scan's order.
#[test]
fn a_slot_the_filter_does_not_reach_is_weighed_beside_the_filtered_hits() {
    for (seed, codec) in [
        (54u64, int8 as fn(&[&[f32]]) -> Codec),
        (55, per_vector),
        (56, rotated),
    ] {
        let fixture = Fixture::new(60, 40, seed, codec);
        let query =
            PreparedQuery::new(&Random(seed + 7).unit(DIM), fixture.segments[0].codec()).unwrap();
        let books: BookSet = ["id:00001"].into_iter().collect();
        // Book 5's slots, and the delta's new book's: no record of the admitted book names
        // any of them.
        let also: Vec<SlotRef> = (5 * 40..6 * 40)
            .map(|slot| slot_ref(&fixture, 0, slot))
            .chain((1..fixture.segments[1].slot_count()).map(|slot| slot_ref(&fixture, 1, slot)))
            .collect();
        let also_keys: HashSet<ChunkKey> = also.iter().map(|slot| slot.key).collect();
        let everything = run_with(&fixture, &query, usize::MAX >> 8, None, &[], 1);
        for top_k in [1, 5, 40, 1000] {
            let filtered = run_with(&fixture, &query, top_k, Some(&books), &[], 1);
            let merged = run_with(&fixture, &query, top_k, Some(&books), &also, 1);
            let filtered_keys: HashSet<ChunkKey> = filtered.iter().map(|hit| hit.key).collect();

            let kept: Vec<&VectorHit> = merged
                .iter()
                .filter(|hit| filtered_keys.contains(&hit.key))
                .collect();
            assert_eq!(
                kept,
                filtered.iter().collect::<Vec<_>>(),
                "k {top_k}: every filtered hit stays, unchanged and in its order"
            );
            let weighed: Vec<&VectorHit> = merged
                .iter()
                .filter(|hit| !filtered_keys.contains(&hit.key))
                .collect();
            let expected: Vec<&VectorHit> = everything
                .iter()
                .filter(|hit| also_keys.contains(&hit.key) && !filtered_keys.contains(&hit.key))
                .take(top_k)
                .collect();
            assert_eq!(weighed, expected, "k {top_k}: the best k of the others");
            assert!(!weighed.is_empty());

            let ranks = ranked(&fixture, &query, merged.clone());
            assert!(
                ranks
                    .windows(2)
                    .all(|pair| (-pair[0].0, pair[0].1, pair[0].2, pair[0].3)
                        < (-pair[1].0, pair[1].1, pair[1].2, pair[1].3)),
                "k {top_k}: in the scan's order"
            );
        }
    }
}

/// A slot deleted in the set, past its segment's end, in no segment at all, or holding
/// another key than the one it is named by, is passed over.
#[test]
fn a_dead_missing_or_mislabelled_slot_is_passed_over() {
    let fixture = Fixture::new(20, 30, 56, int8);
    let query = PreparedQuery::new(&Random(57).unit(DIM), fixture.segments[0].codec()).unwrap();
    let books: BookSet = ["id:00001"].into_iter().collect();
    let filtered = run_with(&fixture, &query, 50, Some(&books), &[], 1);
    let past_end = fixture.segments[0].slot_count();
    let bad = [
        // Deleted in the base, and in the delta.
        slot_ref(&fixture, 0, 3),
        slot_ref(&fixture, 1, 0),
        SlotRef {
            seg: 0,
            slot: past_end,
            key: key(0),
        },
        SlotRef {
            seg: 2,
            slot: 0,
            key: key(0),
        },
        SlotRef {
            seg: 0,
            slot: 100,
            key: fixture.segments[0].key(101),
        },
    ];
    assert_eq!(
        run_with(&fixture, &query, 50, Some(&books), &bad, 1),
        filtered
    );

    // One good slot among them, and only it is added.
    let mut mixed = bad.to_vec();
    mixed.push(slot_ref(&fixture, 0, 200));
    let merged = run_with(&fixture, &query, 50, Some(&books), &mixed, 1);
    let added: Vec<(u16, u32)> = merged
        .iter()
        .filter(|hit| !filtered.contains(hit))
        .map(|hit| (hit.seg, hit.slot))
        .collect();
    assert_eq!(added, [(0, 200)]);
}

/// A key the filtered scan returned is one hit, as the scan returned it; a slot named
/// twice is weighed once.
#[test]
fn a_key_the_scan_returned_or_one_named_twice_is_one_hit() {
    let fixture = Fixture::new(20, 30, 58, int8);
    let query = PreparedQuery::new(&Random(59).unit(DIM), fixture.segments[0].codec()).unwrap();
    let books: BookSet = ["id:00001"].into_iter().collect();
    for top_k in [3, 1000] {
        let filtered = run_with(&fixture, &query, top_k, Some(&books), &[], 1);
        let returned: Vec<SlotRef> = filtered
            .iter()
            .map(|hit| SlotRef {
                seg: hit.seg,
                slot: hit.slot,
                key: hit.key,
            })
            .collect();
        assert_eq!(
            run_with(&fixture, &query, top_k, Some(&books), &returned, 1),
            filtered,
            "k {top_k}"
        );
    }
    let twice = [slot_ref(&fixture, 0, 300), slot_ref(&fixture, 0, 300)];
    let merged = run_with(&fixture, &query, 1000, Some(&books), &twice, 1);
    assert_eq!(
        merged.iter().filter(|hit| hit.key == twice[0].key).count(),
        1
    );
}

/// The merged hits are the same at every thread count, in the scan's total order.
#[test]
fn the_merged_hits_are_the_same_at_every_thread_count() {
    for codec in [int8 as fn(&[&[f32]]) -> Codec, per_vector] {
        let fixture = Fixture::new(200, 300, 60, codec);
        let books: BookSet = ["id:00003", "id:00150"].into_iter().collect();
        let also: Vec<SlotRef> = (0..fixture.segments[0].slot_count())
            .step_by(7)
            .map(|slot| slot_ref(&fixture, 0, slot))
            .chain(
                (0..fixture.segments[1].slot_count())
                    .step_by(3)
                    .map(|slot| slot_ref(&fixture, 1, slot)),
            )
            .collect();
        let mut random = Random(61);
        for _ in 0..5 {
            let query = PreparedQuery::new(&random.unit(DIM), fixture.segments[0].codec()).unwrap();
            let one = run_with(&fixture, &query, 100, Some(&books), &also, 1);
            assert!(one.len() > 100, "the weighed slots are besides the scan's");
            let ranks = ranked(&fixture, &query, one.clone());
            assert!(ranks
                .windows(2)
                .all(|pair| (-pair[0].0, pair[0].1, pair[0].2, pair[0].3)
                    < (-pair[1].0, pair[1].1, pair[1].2, pair[1].3)));
            for threads in [2, 3, 8] {
                assert_eq!(
                    bits(&run_with(
                        &fixture,
                        &query,
                        100,
                        Some(&books),
                        &also,
                        threads
                    )),
                    bits(&one),
                    "{threads} threads"
                );
            }
        }
    }
}

// ── the window penalty ──

/// One base of 40 books × 30 slots in `codec`, every third slot past a first window, and
/// the same base without SLOT_WINDOWS.
fn windowed_pair(dir: &TempDir, seed: u64, codec: fn(&[&[f32]]) -> Codec) -> [Segment; 2] {
    let mut random = Random(seed);
    let mut books = random_books(&mut random, 40, 30, DIM, 0);
    let vectors: Vec<&[f32]> = books
        .iter()
        .flat_map(|book| book.primary.iter().map(|(_, _, v)| v.as_slice()))
        .collect();
    let codec = codec(&vectors);
    let plain = dir.join(&format!("plain-{seed}.oxv"));
    write_segment(
        &plain,
        spec(PackageKind::Base, 0, 30),
        codec.clone(),
        &books,
        &[],
    );
    for (index, book) in books.iter_mut().enumerate() {
        book.windows = (0..30)
            .map(|i| ((index * 30 + i) % 3 == 1) as u8 * 2)
            .collect();
    }
    let windowed = dir.join(&format!("windowed-{seed}.oxv"));
    write_segment(
        &windowed,
        spec(PackageKind::Base, 0, 30),
        codec,
        &books,
        &[],
    );
    [
        Segment::open(&windowed).unwrap(),
        Segment::open(&plain).unwrap(),
    ]
}

fn scan_one(
    segment: &Segment,
    query: &[f32],
    top_k: usize,
    penalty: f32,
    threads: usize,
) -> Vec<VectorHit> {
    super::scan::scan_segments(
        &[segment],
        query,
        &ScanRequest {
            top_k,
            books: None,
            threads,
            window_penalty: penalty,
        },
        &CancellationToken::new(),
    )
    .unwrap()
}

/// Penalty 0 ranks as a segment without windows; otherwise a window scores its cosine less
/// the penalty, in that order at every `k` and thread count.
#[test]
fn the_window_penalty_ranks_by_the_penalized_score_before_the_top_k() {
    let dir = TempDir::new("window_penalty");
    for (seed, codec) in [
        (71u64, int8 as fn(&[&[f32]]) -> Codec),
        (72, |v: &[&[f32]]| Codec::f32(v[0].len()).unwrap()),
        (73, per_vector),
    ] {
        let [windowed, plain] = windowed_pair(&dir, seed, codec);
        let mut random = Random(seed * 3);
        for _ in 0..5 {
            let query = random.unit(DIM);
            let unpenalized = scan_one(&windowed, &query, 1200, 0.0, 1);
            let without = scan_one(&plain, &query, 1200, 0.0, 1);
            let strip = |hits: &[VectorHit]| {
                hits.iter()
                    .map(|hit| (hit.score.to_bits(), hit.key, hit.slot))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                strip(&unpenalized),
                strip(&without),
                "penalty 0 changes nothing"
            );
            assert!(without.iter().all(|hit| hit.window == 0));

            let all = scan_one(&windowed, &query, 1200, 0.04, 1);
            assert_eq!(all.len(), 1200);
            let cosine: HashMap<ChunkKey, f32> =
                unpenalized.iter().map(|hit| (hit.key, hit.score)).collect();
            for hit in &all {
                assert_eq!(hit.window, windowed.slot_window(hit.slot));
                let expected = cosine[&hit.key] - if hit.window > 0 { 0.04 } else { 0.0 };
                assert!(
                    (hit.score - expected).abs() < 2e-3,
                    "{} against {expected}",
                    hit.score
                );
            }
            assert!(all.windows(2).all(|pair| pair[0].score >= pair[1].score));
            assert!(all.iter().any(|hit| hit.window > 0) && all.iter().any(|hit| hit.window == 0));
            for (top_k, threads) in [(10, 1), (10, 8), (100, 3)] {
                assert_eq!(
                    strip(&scan_one(&windowed, &query, top_k, 0.04, threads)),
                    strip(&all[..top_k]),
                    "k {top_k}, {threads} threads"
                );
            }
        }
    }
}

/// A window that is the best match unpenalized loses its place to a first window once the
/// penalty is larger than the gap between them.
#[test]
fn the_penalty_moves_a_window_below_a_first_window() {
    let dir = TempDir::new("window_penalty_moves");
    let [windowed, _] = windowed_pair(&dir, 81, per_vector);
    let mut random = Random(82);
    let mut moved = 0;
    for _ in 0..20 {
        let query = random.unit(DIM);
        let before = scan_one(&windowed, &query, 1, 0.0, 1);
        if before[0].window == 0 {
            continue;
        }
        let after = scan_one(&windowed, &query, 1, 0.2, 1);
        assert_ne!(after[0].key, before[0].key);
        moved += 1;
    }
    assert!(moved > 0, "some query's best match was a window");
}

/// The slots a scan weighs besides its filter are penalized as the scan's own are.
#[test]
fn a_weighed_slot_is_penalized_as_the_scan_penalizes() {
    let dir = TempDir::new("window_penalty_also");
    let [windowed, _] = windowed_pair(&dir, 91, per_vector);
    let views = [ScanSegment {
        segment: &windowed,
        deleted: &[],
        links: &[],
    }];
    let set = ScanSet {
        segments: &views,
        reverse_links: &[],
    };
    let books: BookSet = ["id:00000"].into_iter().collect();
    let also: Vec<SlotRef> = (30..60)
        .map(|slot| SlotRef {
            seg: 0,
            slot,
            key: windowed.key(slot),
        })
        .collect();
    let query = PreparedQuery::new(&Random(92).unit(DIM), windowed.codec()).unwrap();
    let scan = |penalty: f32| {
        scan_with(
            &set,
            &query,
            &ScanRequest {
                top_k: 40,
                books: Some(&books),
                threads: 1,
                window_penalty: penalty,
            },
            &also,
            &CancellationToken::new(),
        )
        .unwrap()
    };
    let (before, after) = (scan(0.0), scan(0.04));
    assert_eq!(after.len(), 60);
    let cosine: HashMap<ChunkKey, f32> = before.iter().map(|hit| (hit.key, hit.score)).collect();
    for hit in after.iter().filter(|hit| hit.slot >= 30) {
        let expected = cosine[&hit.key] - if hit.window > 0 { 0.04 } else { 0.0 };
        assert!((hit.score - expected).abs() < 2e-3);
    }
    assert!(after.iter().any(|hit| hit.slot >= 30 && hit.window > 0));
}

#[test]
fn public_scan_rejects_a_negative_or_nonfinite_window_penalty() {
    let dir = TempDir::new("invalid_window_penalty");
    let [segment, _] = windowed_pair(&dir, 101, per_vector);
    let views = [ScanSegment {
        segment: &segment,
        deleted: &[],
        links: &[],
    }];
    let set = ScanSet {
        segments: &views,
        reverse_links: &[],
    };
    let query = PreparedQuery::new(&Random(102).unit(DIM), segment.codec()).unwrap();
    for penalty in [-0.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let result = scan(
            &set,
            &query,
            &ScanRequest {
                top_k: 1,
                books: None,
                threads: 1,
                window_penalty: penalty,
            },
            &CancellationToken::new(),
        );
        assert!(
            matches!(result,Err(VectorStoreError::SearchFailed {reason}) if reason.contains("finite and nonnegative"))
        );
    }
}

/// Fit and persist the full model width. Tail-only queries catch an accidental
/// historical 192-row assumption in query rotation, decoding or the scan kernel.
#[test]
fn a_full_width_224_32_rotation_round_trips_and_scans_every_dimension() {
    use super::codec::{CODEC_ROT_I8I4, ROT_I8I4_NAME};
    let dim = 256;
    let vectors: Vec<Vec<f32>> = (0..dim)
        .map(|at| {
            let mut vector = vec![0.0; dim];
            vector[at] = 1.0;
            vector
        })
        .collect();
    let refs: Vec<_> = vectors.iter().map(Vec::as_slice).collect();
    let fitted = Codec::fit_rot_i8i4(&refs, 224, 32).unwrap();
    assert_eq!(
        (fitted.dim(), fitted.name(), fitted.bytes_per_vector()),
        (256, ROT_I8I4_NAME, 240)
    );
    let codec = Codec::from_params(CODEC_ROT_I8I4, dim, fitted.params()).unwrap();
    assert_eq!(codec.params_sha256(), fitted.params_sha256());
    let layout = codec.rotated().unwrap();
    assert_eq!(
        (
            layout.head,
            layout.tail,
            layout.out_dim(),
            layout.rotation.len()
        ),
        (224, 32, 256, 256 * 256)
    );
    let dir = TempDir::new("full_width_rotated_scan");
    let path = dir.join("full.oxv");
    let mut book = TestBook::named("id:1");
    book.primary = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| (key(i as u64), i as u32, v.clone()))
        .collect();
    write_segment(
        &path,
        spec(PackageKind::Base, 0, 38),
        codec.clone(),
        &[book],
        &[],
    );
    let segment = Segment::open(&path).unwrap();
    assert_eq!(segment.codec(), &codec);
    assert_eq!(segment.key_len(), 8);
    let segments = [ScanSegment {
        segment: &segment,
        deleted: &[],
        links: &[],
    }];
    let set = ScanSet {
        segments: &segments,
        reverse_links: &[],
    };
    let request = ScanRequest {
        top_k: 1,
        books: None,
        threads: 1,
        window_penalty: 0.0,
    };
    let cancel = CancellationToken::new();
    let batch = super::scan::scan_segments_many(&[&segment], &refs, &request, &cancel).unwrap();
    assert_eq!(batch.len(), vectors.len());
    for (dimension, (vector, batched)) in vectors.iter().zip(batch).enumerate() {
        let query = PreparedQuery::new(vector, segment.codec()).unwrap();
        let PreparedQuery::Rotated {
            head,
            tail_lo,
            tail_hi,
            ..
        } = &query
        else {
            panic!("rotated query");
        };
        assert_eq!((head.len(), tail_lo.len(), tail_hi.len()), (224, 16, 16));
        let hits = scan(&set, &query, &request, &cancel).unwrap();
        assert_eq!(bits(&batched), bits(&hits));
        assert_eq!(hits.len(), 1);
        assert!(
            hits[0].key.same_text(key(dimension as u64)),
            "dimension {dimension}"
        );
        assert!(
            (hits[0].score - 1.0).abs() < 1e-5,
            "dimension {dimension}: {}",
            hits[0].score
        );
    }
}

/// Use enough work to exercise the actual worker/merge path, including with a book filter.
/// Each query keeps its own ordering, even when one query ties every slot.
#[test]
fn parallel_batches_match_separate_scans_bit_for_bit() {
    for (seed, codec) in [
        (81u64, int8 as fn(&[&[f32]]) -> Codec),
        (82, |v: &[&[f32]]| Codec::f32(v[0].len()).unwrap()),
        (83, per_vector),
        (84, rotated),
    ] {
        let fixture = Fixture::new(60, 300, seed, codec);
        let segments = fixture.scan_segments();
        let set = ScanSet {
            segments: &segments,
            reverse_links: &fixture.reverse,
        };
        let mut random = Random(seed + 11);
        let raw = std::iter::once(vec![0.0; DIM]).chain((1..12).map(|_| random.unit(DIM)));
        let queries: Vec<_> = raw
            .map(|query| PreparedQuery::new(&query, fixture.segments[0].codec()).unwrap())
            .collect();
        let books: BookSet = (0..32).map(|book| format!("id:{book:05}")).collect();
        let penalties = ScanPenalties {
            window: 0.0,
            alias: 0.0,
        };
        for books in [None, Some(&books)] {
            for top_k in [1, 40, 5000] {
                let request = ScanRequest {
                    top_k,
                    books,
                    threads: 8,
                    window_penalty: 0.0,
                };
                let token = CancellationToken::new();
                let (batch, checkpoints) = probe::checkpoints_of(|| {
                    scan_many(&set, &queries, &request, penalties, &token)
                });
                // The calling thread only scans its share. Both filters select more
                // than two full shares, and each share is below this threshold.
                assert!((1024..MIN_SLOTS_PER_THREAD).contains(checkpoints.last().unwrap()));
                let batch = batch.unwrap();
                assert_eq!(batch.len(), queries.len());
                for (query, hits) in queries.iter().zip(&batch) {
                    let alone = scan(&set, query, &request, &token).unwrap();
                    assert_eq!(
                        bits(hits),
                        bits(&alone),
                        "seed {seed}, {books:?}, k {top_k}"
                    );
                }
            }
        }
    }
}

#[test]
fn large_top_k_reduces_queries_per_pass() {
    assert_eq!(queries_per_pass(40 * 8), QUERIES_PER_PASS);
    assert_eq!(queries_per_pass(100_000 * 8), 1);
    assert_eq!(queries_per_pass(usize::MAX), 1);
}

#[test]
fn large_batches_preserve_input_order_across_groups_and_cancel_mid_scan() {
    let fixture = Fixture::new(60, 100, 85, per_vector);
    let segments = fixture.scan_segments();
    let set = ScanSet {
        segments: &segments,
        reverse_links: &fixture.reverse,
    };
    let mut random = Random(86);
    let queries: Vec<_> = (0..QUERIES_PER_PASS * 2 + 1)
        .map(|_| PreparedQuery::new(&random.unit(DIM), fixture.segments[0].codec()).unwrap())
        .collect();
    let request = ScanRequest {
        top_k: 10,
        books: None,
        threads: 1,
        window_penalty: 0.0,
    };
    let penalties = ScanPenalties {
        window: 0.0,
        alias: 0.0,
    };
    let token = CancellationToken::new();
    let batch = scan_many(&set, &queries, &request, penalties, &token).unwrap();
    assert_eq!(batch.len(), queries.len());
    for (query, hits) in queries.iter().zip(&batch) {
        let alone = scan(&set, query, &request, &token).unwrap();
        assert_eq!(bits(hits), bits(&alone));
    }

    let at = SCAN_CHECK_INTERVAL / QUERIES_PER_PASS;
    let (cancelled, checkpoints) = probe::cancelling_at(&token, at, || {
        scan_many(&set, &queries, &request, penalties, &token)
    });
    assert!(matches!(cancelled, Err(VectorStoreError::Cancelled)));
    assert_eq!(checkpoints, [0, 0, at]);
}

#[test]
fn many_queries_apply_the_same_window_penalty_as_separate_scans() {
    let dir = TempDir::new("scan_many_penalty");
    for (seed, codec) in [
        (91u64, int8 as fn(&[&[f32]]) -> Codec),
        (92, per_vector),
        (93, rotated),
        (94, |v: &[&[f32]]| Codec::f32(v[0].len()).unwrap()),
    ] {
        let [windowed, plain] = windowed_pair(&dir, seed, codec);
        let views = [ScanSegment {
            segment: &windowed,
            deleted: &[],
            links: &[],
        }];
        let set = ScanSet {
            segments: &views,
            reverse_links: &[],
        };
        let mut random = Random(seed * 5);
        let queries: Vec<_> = (0..4)
            .map(|_| PreparedQuery::new(&random.unit(DIM), plain.codec()).unwrap())
            .collect();
        let token = CancellationToken::new();
        let penalties = ScanPenalties {
            window: 0.04,
            alias: 0.04,
        };
        for top_k in [10, 100, 1200] {
            let request = ScanRequest {
                top_k,
                books: None,
                threads: 1,
                window_penalty: penalties.window,
            };
            let many = scan_many(&set, &queries, &request, penalties, &token).unwrap();
            assert_eq!(many.len(), queries.len());
            for (query, hits) in queries.iter().zip(&many) {
                let alone =
                    scan_with_penalties(&set, query, &request, &[], penalties, &token).unwrap();
                assert_eq!(bits(hits), bits(&alone), "k {top_k}");
            }
        }
    }
}

/// No queries, no hits; `k` 0, an empty list per query; queries of two codecs, or of
/// another width, or a cancelled token, an error.
#[test]
fn a_batch_of_queries_is_checked_as_one_query_is() {
    let fixture = Fixture::new(20, 20, 95, int8);
    let segments = fixture.scan_segments();
    let set = ScanSet {
        segments: &segments,
        reverse_links: &fixture.reverse,
    };
    let codec = fixture.segments[0].codec();
    let mut random = Random(96);
    let query = PreparedQuery::new(&random.unit(DIM), codec).unwrap();
    let request = |top_k| ScanRequest {
        top_k,
        books: None,
        threads: 2,
        window_penalty: 0.0,
    };
    let none = ScanPenalties {
        window: 0.0,
        alias: 0.0,
    };
    let go = |queries: &[PreparedQuery], top_k, cancel: &CancellationToken| {
        scan_many(&set, queries, &request(top_k), none, cancel)
    };
    assert!(go(&[], 10, &CancellationToken::new()).unwrap().is_empty());
    let empty = go(
        &[query.clone(), query.clone()],
        0,
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(empty, vec![Vec::<VectorHit>::new(); 2]);

    let float = Codec::f32(DIM).unwrap();
    let other = PreparedQuery::new(&random.unit(DIM), &float).unwrap();
    assert!(matches!(
        go(&[query.clone(), other], 10, &CancellationToken::new()),
        Err(VectorStoreError::SearchFailed { .. })
    ));

    let narrow = Codec::calibrate_i8_sym_dim(&[&random.unit(DIM / 2)[..]], 1.0).unwrap();
    let narrow = PreparedQuery::new(&random.unit(DIM / 2), &narrow).unwrap();
    assert!(matches!(
        go(&[query.clone(), narrow], 10, &CancellationToken::new()),
        Err(VectorStoreError::DimensionMismatch { .. })
    ));

    assert_eq!(
        go(std::slice::from_ref(&query), 10, &CancellationToken::new()).unwrap(),
        vec![scan(&set, &query, &request(10), &CancellationToken::new()).unwrap()],
    );

    let missing: BookSet = ["unknown"].into_iter().collect();
    let request = ScanRequest {
        books: Some(&missing),
        ..request(10)
    };
    let queries = [query.clone(), query];
    assert_eq!(
        scan_many(&set, &queries, &request, none, &CancellationToken::new()).unwrap(),
        vec![Vec::<VectorHit>::new(); 2],
    );

    let cancel = CancellationToken::new();
    cancel.cancel();
    assert!(matches!(
        go(&queries, 10, &cancel),
        Err(VectorStoreError::Cancelled)
    ));
    // A pre-cancelled request is stopped before preparing even its first query.
    assert!(matches!(
        super::scan::scan_segments_many(&[&fixture.segments[0]], &[&[]], &request, &cancel),
        Err(VectorStoreError::Cancelled),
    ));
}

#[test]
fn direct_slot_scores_match_the_full_scan_across_codecs_and_segments() {
    let dir = TempDir::new("direct_slot_scores");
    let cancel = CancellationToken::new();
    for (seed, codec) in [
        (111u64, int8 as fn(&[&[f32]]) -> Codec),
        (112, per_vector),
        (113, rotated),
        (114, |v: &[&[f32]]| Codec::f32(v[0].len()).unwrap()),
    ] {
        let [windowed, plain] = windowed_pair(&dir, seed, codec);
        let views = [
            ScanSegment {
                segment: &windowed,
                deleted: &[1 << 1],
                links: &[],
            },
            ScanSegment {
                segment: &plain,
                deleted: &[1],
                links: &[],
            },
        ];
        let set = ScanSet {
            segments: &views,
            reverse_links: &[],
        };
        let slots =
            [(1, 0), (0, 1), (0, 0), (1, 1), (0, 4), (1, 7), (0, 5)].map(|(seg, slot)| SlotRef {
                seg,
                slot,
                key: views[seg as usize].segment.key(slot),
            });
        // Key 4 has a windowed copy requested and a better plain copy outside the request.
        let mut random = Random(seed * 5);
        let queries = [random.unit(DIM), random.unit(DIM)];
        let queries = queries.each_ref().map(Vec::as_slice);
        let codec = windowed.codec();
        let duplicates = DuplicateSlots::default();
        for window_penalty in [0.0, 0.04] {
            let request = ScanRequest {
                top_k: 2400,
                books: None,
                threads: 1,
                window_penalty,
            };
            let rows = score_slots_many(
                &set,
                &[],
                codec,
                &duplicates,
                &queries,
                &slots,
                window_penalty,
                &cancel,
                false,
            )
            .unwrap();
            for (query, row) in queries.iter().zip(rows) {
                let query = PreparedQuery::new(query, codec).unwrap();
                let hits = scan(&set, &query, &request, &cancel).unwrap();
                for (slot, score) in slots.iter().zip(row) {
                    let expected = hits
                        .iter()
                        .find(|hit| (hit.seg, hit.slot) == (slot.seg, slot.slot))
                        .map(|hit| hit.score.to_bits());
                    assert_eq!(score.map(f32::to_bits), expected, "{seed}, {slot:?}");
                }
            }
        }
    }
}

/// What a host reads of a stored vector is what the scan scores: under every codec, the
/// decoded vector dotted with the query is the slot's score, to within the rounding the scan
/// applies to the query — so a host that decodes a book's vectors and compares them with a
/// query vector ranks as a scan would.
#[test]
fn a_decoded_slot_dotted_with_the_query_is_its_score() {
    for (seed, codec, tolerance) in [
        (101u64, int8 as fn(&[&[f32]]) -> Codec, 5e-5f32),
        (102, |v: &[&[f32]]| Codec::f32(v[0].len()).unwrap(), 1e-6),
        (103, per_vector, 5e-5),
        (104, rotated, 5e-5),
    ] {
        let fixture = Fixture::new(30, 40, seed, codec);
        let segments = fixture.scan_segments();
        let set = ScanSet {
            segments: &segments,
            reverse_links: &fixture.reverse,
        };
        let mut random = Random(seed + 7);
        let mut worst = 0.0f32;
        for _ in 0..4 {
            let query_vector = random.unit(DIM);
            let query = PreparedQuery::new(&query_vector, fixture.segments[0].codec()).unwrap();
            let hits = scan(
                &set,
                &query,
                &ScanRequest {
                    top_k: usize::MAX >> 8,
                    books: None,
                    threads: 2,
                    window_penalty: 0.0,
                },
                &CancellationToken::new(),
            )
            .unwrap();
            assert!(!hits.is_empty());
            let mut decoded = vec![0.0f32; DIM];
            for hit in &hits {
                let segment = &fixture.segments[hit.seg as usize];
                segment.codec().decode(
                    segment.vector(hit.slot),
                    segment.vector_scale(hit.slot),
                    &mut decoded,
                );
                let dot: f32 = decoded.iter().zip(&query_vector).map(|(a, b)| a * b).sum();
                worst = worst.max((dot - hit.score).abs());
            }
        }
        assert!(worst <= tolerance, "codec {seed}: off by {worst}");
    }
}
