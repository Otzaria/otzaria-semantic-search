//! Occurrence snapshots are correctness metadata, so malformed snapshots must fail closed.
use super::codec::Codec;
use super::format::{
    DirectoryEntry, Header, SectionKind, HEADER_LEN, HINT_MASK, SECTION_BLOCKSUMMED,
    SECTION_CRITICAL,
};
use super::occurrence::Occurrence;
use super::reader::Segment;
use super::testing::{key, reseal, spec, Random, TempDir};
use super::writer::SegmentBuilder;
use crate::cancellation::CancellationToken;
use crate::distribution::package::PackageKind;
use crate::errors::VectorStoreError;
use std::path::Path;

fn write_snapshot(path: &Path) -> Vec<Occurrence> {
    let mut builder = SegmentBuilder::new(spec(PackageKind::Base, 0, 30), Codec::f32(2).unwrap());
    builder
        .add_book_windowed("a", &[(key(1), 7), (key(2), 7)], &[0, 1], &[], &[])
        .unwrap();
    let mut records = vec![
        Occurrence {
            key: key(1),
            book: 0,
            hint: 7,
            anchor: key(1),
            window: 0,
        },
        Occurrence {
            key: key(2),
            book: 0,
            hint: 7,
            anchor: key(1),
            window: 1,
        },
    ];
    builder.add_occurrences("a", &records).unwrap();
    let mut sink = builder.write(path).unwrap();
    sink.push_f32(&[1.0, 0.0]).unwrap();
    sink.push_f32(&[0.0, 1.0]).unwrap();
    sink.finish().unwrap();
    records.sort_unstable();
    records
}

fn entry(header: &Header) -> DirectoryEntry {
    *header
        .sections
        .iter()
        .find(|entry| entry.kind == SectionKind::Occurrences.code())
        .unwrap()
}

fn rejection(path: &Path) -> String {
    match Segment::open(path) {
        Err(VectorStoreError::Corrupted { reason }) => reason,
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("malformed occurrence snapshot was accepted"),
    }
}

#[test]
fn alias_penalty_selects_top_k_role_before_the_heap_and_restores_the_actual_penalty() {
    use super::kernel::PreparedQuery;
    use super::scan::{scan_with_penalties, ScanPenalties, ScanRequest, ScanSegment, ScanSet};
    use crate::semantic::resolve::BookSet;

    let dir = TempDir::new("occurrence_alias_custom_penalty");
    let path = dir.join("base.oxv");
    let mut builder = SegmentBuilder::new(spec(PackageKind::Base, 0, 30), Codec::f32(2).unwrap());
    builder.set_format_version(3).unwrap();
    // The alias book also owns an unrelated normal first-window vector, so both keys
    // compete for top_k=1 under the same filter.
    builder
        .add_book_windowed("a", &[(key(1), 7)], &[1], &[], &[])
        .unwrap();
    builder
        .add_occurrences(
            "a",
            &[Occurrence {
                key: key(1),
                book: 0,
                hint: 7,
                anchor: key(1),
                window: 1,
            }],
        )
        .unwrap();
    builder
        .add_book_windowed("b", &[(key(2), 8)], &[0], &[(9, 0)], &[])
        .unwrap();
    builder
        .add_occurrences(
            "b",
            &[
                Occurrence {
                    key: key(1),
                    book: 1,
                    hint: 9,
                    anchor: key(1),
                    window: 255,
                },
                Occurrence {
                    key: key(2),
                    book: 1,
                    hint: 8,
                    anchor: key(2),
                    window: 0,
                },
            ],
        )
        .unwrap();
    let mut sink = builder.write(&path).unwrap();
    sink.push_f32(&[1.0, 0.0]).unwrap();
    sink.push_f32(&[0.95, 0.3122499]).unwrap();
    sink.finish().unwrap();
    let segment = Segment::open(&path).unwrap();
    let query = PreparedQuery::new(&[1.0, 0.0], segment.codec()).unwrap();
    let views = [ScanSegment {
        segment: &segment,
        deleted: &[],
        links: &[],
    }];
    let set = ScanSet {
        segments: &views,
        reverse_links: &[],
    };
    let books: BookSet = ["b"].into_iter().collect();
    assert_eq!(
        super::scan::penalty_sort_key(
            1,
            super::scan::ScanPenalties {
                window: -0.0,
                alias: 0.01,
            },
        ),
        super::scan::penalty_sort_key(
            0,
            super::scan::ScanPenalties {
                window: -0.0,
                alias: 0.01,
            },
        )
    );
    let request = ScanRequest {
        top_k: 1,
        books: Some(&books),
        threads: 1,
        window_penalty: 0.2,
    };
    assert!(matches!(
        scan_with_penalties(
            &set,
            &query,
            &request,
            &[],
            ScanPenalties {
                window: 0.1,
                alias: 0.01,
            },
            &CancellationToken::new(),
        ),
        Err(VectorStoreError::SearchFailed { .. })
    ));

    let alias_cheaper = scan_with_penalties(
        &set,
        &query,
        &request,
        &[],
        ScanPenalties {
            window: 0.2,
            alias: 0.01,
        },
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(alias_cheaper.len(), 1);
    assert!(alias_cheaper[0].key.same_text(key(1)));
    assert_eq!(alias_cheaper[0].window, 255);
    assert_eq!(alias_cheaper[0].applied_penalty, 0.01);
    assert_eq!(alias_cheaper[0].window_penalty, 0.2);
    assert_eq!(alias_cheaper[0].records[0].window, 255);
    assert!(alias_cheaper[0].score > 0.98);

    let costlier_request = ScanRequest {
        window_penalty: 0.01,
        ..request
    };
    let alias_costlier = scan_with_penalties(
        &set,
        &query,
        &costlier_request,
        &[],
        ScanPenalties {
            window: 0.01,
            alias: 0.2,
        },
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(alias_costlier.len(), 1);
    assert!(
        alias_costlier[0].key.same_text(key(2)),
        "{alias_costlier:?}"
    );
    assert_eq!(alias_costlier[0].window, 0);
    assert_eq!(alias_costlier[0].applied_penalty, 0.0);

    let queries = [
        query.clone(),
        PreparedQuery::new(&[0.0, 1.0], segment.codec()).unwrap(),
    ];
    let cancel = CancellationToken::new();
    for (request, alias) in [(request, 0.01), (costlier_request, 0.2)] {
        let penalties = ScanPenalties {
            window: request.window_penalty,
            alias,
        };
        let batch = super::scan::scan_many(&set, &queries, &request, penalties, &cancel).unwrap();
        assert_eq!(batch.len(), queries.len());
        for (query, batched) in queries.iter().zip(batch) {
            let alone =
                scan_with_penalties(&set, query, &request, &[], penalties, &cancel).unwrap();
            assert_eq!(batched, alone);
        }
    }

    let unfiltered_request = ScanRequest {
        books: None,
        top_k: 2,
        ..request
    };
    let unfiltered_alias_cheaper = scan_with_penalties(
        &set,
        &query,
        &unfiltered_request,
        &[],
        ScanPenalties {
            window: 0.2,
            alias: 0.01,
        },
        &CancellationToken::new(),
    )
    .unwrap();
    let selected = unfiltered_alias_cheaper
        .iter()
        .find(|hit| hit.key.same_text(key(1)))
        .unwrap();
    assert_eq!(selected.window, 255);
    assert_eq!(selected.applied_penalty, 0.01);
    assert_eq!(selected.records[0].window, 255);

    let unfiltered_alias_costlier = scan_with_penalties(
        &set,
        &query,
        &ScanRequest {
            window_penalty: 0.01,
            ..unfiltered_request
        },
        &[],
        ScanPenalties {
            window: 0.01,
            alias: 0.2,
        },
        &CancellationToken::new(),
    )
    .unwrap();
    let selected = unfiltered_alias_costlier
        .iter()
        .find(|hit| hit.key.same_text(key(1)))
        .unwrap();
    assert_eq!(selected.window, 1);
    assert_eq!(selected.applied_penalty, 0.01);
    assert_eq!(selected.records[0].window, 1);

    // A newer complete snapshot withdraws the alias even though the base segment's
    // source snapshot still has it. Unfiltered scans must use the newer role.
    let delta_path = dir.join("delta.oxv");
    let mut delta_builder =
        SegmentBuilder::new(spec(PackageKind::Delta, 30, 31), Codec::f32(2).unwrap());
    delta_builder.set_format_version(3).unwrap();
    delta_builder
        .add_book_windowed_hashed("c", &[], &[], &[], &[(key(1), 77)], Some(0))
        .unwrap();
    delta_builder
        .add_occurrences(
            "c",
            &[Occurrence {
                key: key(1),
                book: 0,
                hint: 77,
                anchor: key(1),
                window: 1,
            }],
        )
        .unwrap();
    delta_builder.write(&delta_path).unwrap().finish().unwrap();
    let delta = Segment::open(&delta_path).unwrap();
    let delta_views = [
        ScanSegment {
            segment: &segment,
            deleted: &[],
            links: &[],
        },
        ScanSegment {
            segment: &delta,
            deleted: &[],
            links: &[],
        },
    ];
    let delta_set = ScanSet {
        segments: &delta_views,
        reverse_links: &[],
    };
    let withdrawn = scan_with_penalties(
        &delta_set,
        &query,
        &unfiltered_request,
        &[],
        ScanPenalties {
            window: 0.2,
            alias: 0.01,
        },
        &CancellationToken::new(),
    )
    .unwrap();
    let selected = withdrawn
        .iter()
        .find(|hit| hit.key.same_text(key(1)))
        .unwrap();
    assert_eq!(selected.window, 1);
    assert_eq!(selected.applied_penalty, 0.2);
    assert_eq!(selected.records[0].book.as_ref(), "c");
}

#[test]
fn occurrence_snapshot_round_trip_and_payload_crc() {
    let dir = TempDir::new("occurrence_snapshot_round_trip");
    let path = dir.join("base.oxv");
    let records = write_snapshot(&path);
    let segment = Segment::open(&path).unwrap();
    assert_eq!(segment.occurrences().collect::<Vec<_>>(), records);
    for record in &records {
        assert_eq!(
            segment
                .key_occurrences(record.key)
                .unwrap()
                .collect::<Vec<_>>(),
            [*record]
        );
    }
    assert!(segment.key_occurrences(key(100)).is_none());
    segment
        .verify_blocks(&CancellationToken::new(), |_| {})
        .unwrap();
    drop(segment);
    let mut bytes = std::fs::read(&path).unwrap();
    let section = entry(&Header::decode(&bytes).unwrap());
    assert_eq!(section.flags, SECTION_CRITICAL | SECTION_BLOCKSUMMED);
    assert_eq!((section.elem_size, section.elem_count), (44, 2));
    // Corrupt the inner occurrence's anchor while leaving its structure valid.
    let inner = records.iter().position(|record| record.window > 0).unwrap();
    bytes[section.offset as usize + inner * 44 + 24] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    match Segment::open(&path)
        .unwrap()
        .verify_blocks(&CancellationToken::new(), |_| {})
    {
        Err(VectorStoreError::Corrupted { reason }) => {
            assert!(reason.contains("OCCURRENCES"), "{reason}")
        }
        other => panic!("snapshot payload corruption was not detected: {other:?}"),
    }
}

#[test]
fn occurrence_snapshots_must_be_critical_and_block_checked() {
    for removed in [SECTION_CRITICAL, SECTION_BLOCKSUMMED] {
        let dir = TempDir::new("occurrence_snapshot_flags");
        let path = dir.join("base.oxv");
        write_snapshot(&path);
        let mut bytes = std::fs::read(&path).unwrap();
        let mut header = Header::decode(&bytes).unwrap();
        let section = header
            .sections
            .iter_mut()
            .find(|entry| entry.kind == SectionKind::Occurrences.code())
            .unwrap();
        section.flags &= !removed;
        bytes[..HEADER_LEN].copy_from_slice(&header.encode());
        std::fs::write(&path, bytes).unwrap();
        let reason = rejection(&path);
        assert!(reason.contains("OCCURRENCES"), "{reason}");
    }
}

/// Write [`write_snapshot`], apply `damage` to its occurrence rows under block CRCs that
/// match them, and open it: open reads no row.
fn damaged_snapshot(dir: &TempDir, damage: &str) -> (Segment, Vec<Occurrence>) {
    let path = dir.join(&format!("{damage}.oxv"));
    let records = write_snapshot(&path);
    let mut bytes = std::fs::read(&path).unwrap();
    let section = entry(&Header::decode(&bytes).unwrap());
    let at = section.offset as usize;
    let row = |window: u8| at + records.iter().position(|r| r.window == window).unwrap() * 44;
    match damage {
        "book" => bytes[row(1) + 16..row(1) + 20].copy_from_slice(&99u32.to_le_bytes()),
        "hint" => bytes[row(1) + 20..row(1) + 24].copy_from_slice(&(HINT_MASK + 1).to_le_bytes()),
        "anchor" => bytes[row(0) + 24] ^= 1,
        "order" => {
            let first = bytes[at..at + 44].to_vec();
            bytes[at + 44..at + 88].copy_from_slice(&first);
        }
        "reserved" => bytes[at + 41] = 1,
        _ => unreachable!(),
    }
    reseal(&mut bytes);
    std::fs::write(&path, bytes).unwrap();
    (Segment::open(&path).unwrap(), records)
}

#[test]
fn occurrence_verification_rejects_invalid_location_role_order_and_reserved_bytes() {
    let dir = TempDir::new("occurrence_snapshot_bad_record");
    for (damage, expected) in [
        ("book", "invalid book or hint"),
        ("hint", "invalid book or hint"),
        ("anchor", "own anchor"),
        ("order", "ascend strictly"),
        ("reserved", "nonzero reserved bytes"),
    ] {
        let (segment, _) = damaged_snapshot(&dir, damage);
        match segment.verify_blocks(&CancellationToken::new(), |_| {}) {
            Err(VectorStoreError::Corrupted { reason }) => {
                assert!(reason.contains(expected), "{damage}: {reason}")
            }
            other => panic!("{damage}: the damaged snapshot was verified: {other:?}"),
        }
    }
}

/// An open leaves occurrence rows unread; one naming a book or hint the segment lacks is
/// skipped by every reader, and a key left without rows falls back to its stored record.
#[test]
fn an_unverified_occurrence_with_a_bad_book_or_hint_is_skipped() {
    use super::kernel::PreparedQuery;
    use super::scan::{scan, ScanRequest, ScanSegment, ScanSet};
    use crate::semantic::resolve::BookSet;
    let dir = TempDir::new("occurrence_snapshot_unverified");
    for damage in ["book", "hint"] {
        let (segment, records) = damaged_snapshot(&dir, damage);
        let views = [ScanSegment {
            segment: &segment,
            deleted: &[],
            links: &[],
        }];
        let set = ScanSet {
            segments: &views,
            reverse_links: &[],
        };
        let a: BookSet = ["a"].into_iter().collect();
        for books in [None, Some(&a)] {
            for query in [[1.0, 0.0], [0.0, 1.0]] {
                let query = PreparedQuery::new(&query, segment.codec()).unwrap();
                let request = ScanRequest {
                    top_k: 10,
                    books,
                    threads: 1,
                    window_penalty: 0.04,
                };
                let hits = scan(&set, &query, &request, &CancellationToken::new()).unwrap();
                assert_eq!(hits.len(), 2, "{damage}");
                assert!(hits
                    .iter()
                    .all(|hit| hit.records.iter().all(|r| r.book.as_ref() == "a")));
            }
        }
        let inner = records.iter().find(|r| r.window == 1).unwrap();
        let first = records.iter().find(|r| r.window == 0).unwrap();
        assert_eq!(segment.occurrences().collect::<Vec<_>>(), [*first]);
        assert!(segment.key_occurrences(inner.key).is_none(), "{damage}");
        assert_eq!(
            segment
                .key_occurrences(first.key)
                .unwrap()
                .collect::<Vec<_>>(),
            [*first]
        );
    }
}

#[test]
fn newest_occurrence_snapshot_replaces_removed_books_and_query_penalty() {
    use super::scan::{scan, Link, ScanRequest, ScanSegment, ScanSet};
    use crate::semantic::resolve::BookSet;
    let dir = TempDir::new("occurrence_snapshot_replacement");
    let base_path = dir.join("base.oxv");
    let mut base = SegmentBuilder::new(spec(PackageKind::Base, 0, 29), Codec::f32(2).unwrap());
    base.add_book("a", &[(key(1), 0)], &[], &[]).unwrap();
    base.add_occurrences(
        "a",
        &[Occurrence {
            key: key(1),
            book: 0,
            hint: 0,
            anchor: key(1),
            window: 0,
        }],
    )
    .unwrap();
    let mut sink = base.write(&base_path).unwrap();
    sink.push_f32(&[1.0, 0.0]).unwrap();
    sink.finish().unwrap();
    let delta_path = dir.join("delta.oxv");
    let mut delta = SegmentBuilder::new(spec(PackageKind::Delta, 29, 30), Codec::f32(2).unwrap());
    delta.add_book("b", &[], &[], &[(key(1), 40)]).unwrap();
    delta
        .add_occurrences(
            "b",
            &[Occurrence {
                key: key(1),
                book: 0,
                hint: 40,
                anchor: key(2),
                window: 1,
            }],
        )
        .unwrap();
    delta.write(&delta_path).unwrap().finish().unwrap();
    let segments = [
        Segment::open(&base_path).unwrap(),
        Segment::open(&delta_path).unwrap(),
    ];
    let links = [Link {
        seg: 0,
        slot: 0,
        flags: 0,
    }];
    let views = [
        ScanSegment {
            segment: &segments[0],
            deleted: &[],
            links: &[],
        },
        ScanSegment {
            segment: &segments[1],
            deleted: &[],
            links: &links,
        },
    ];
    let set = ScanSet {
        segments: &views,
        reverse_links: &[],
    };
    let query = super::kernel::PreparedQuery::new(&[1.0, 0.0], segments[0].codec()).unwrap();
    let a: BookSet = ["a"].into_iter().collect();
    let b: BookSet = ["b"].into_iter().collect();
    for books in [None, Some(&a), Some(&b)] {
        let hits = scan(
            &set,
            &query,
            &ScanRequest {
                top_k: 10,
                books,
                threads: 1,
                window_penalty: 0.04,
            },
            &CancellationToken::new(),
        )
        .unwrap();
        if books == Some(&a) {
            assert!(
                hits.is_empty(),
                "the removed old book must no longer admit the key"
            );
        } else {
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].window, 1);
            assert!((hits[0].score - 0.96).abs() < 1e-6);
            assert_eq!(hits[0].records.len(), 1);
            assert_eq!(hits[0].records[0].book.as_ref(), "b");
            assert_eq!(hits[0].records[0].hint, 40);
            assert_eq!(hits[0].records[0].anchor, Some(key(2)));
        }
    }
    // A live-index arrival can name a new book absent from the published snapshot.
    let c: BookSet = ["c"].into_iter().collect();
    let request = ScanRequest {
        top_k: 1,
        books: Some(&c),
        threads: 1,
        window_penalty: 0.04,
    };
    assert!(scan(&set, &query, &request, &CancellationToken::new())
        .unwrap()
        .is_empty());
    let hits = super::scan::scan_with(
        &set,
        &query,
        &request,
        &[crate::semantic::resolve::SlotRef {
            key: key(1),
            seg: 0,
            slot: 0,
        }],
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].window, 1);
    assert!((hits[0].score - 0.96).abs() < 1e-6);
    assert_eq!(hits[0].records[0].book.as_ref(), "b");
}

#[test]
fn occurrence_record_budget_keeps_other_books_and_filtered_role() {
    use super::scan::{scan_segments, ScanRequest};
    use crate::semantic::resolve::{BookSet, MAX_RECORDS_PER_HIT};
    let dir = TempDir::new("occurrence_snapshot_budget");
    let path = dir.join("base.oxv");
    let mut builder = SegmentBuilder::new(spec(PackageKind::Base, 0, 30), Codec::f32(2).unwrap());
    builder
        .add_book_windowed("a", &[(key(1), 0)], &[1], &[], &[])
        .unwrap();
    let repeated: Vec<_> = (0..MAX_RECORDS_PER_HIT as u32 + 5)
        .map(|hint| Occurrence {
            key: key(1),
            book: 0,
            hint,
            anchor: key(100 + hint as u64),
            window: 1,
        })
        .collect();
    builder.add_occurrences("a", &repeated).unwrap();
    builder.add_book("z", &[], &[(4, 0)], &[]).unwrap();
    builder
        .add_occurrences(
            "z",
            &[Occurrence {
                key: key(1),
                book: 0,
                hint: 4,
                anchor: key(1),
                window: 0,
            }],
        )
        .unwrap();
    let mut sink = builder.write(&path).unwrap();
    sink.push_f32(&[1.0, 0.0]).unwrap();
    sink.finish().unwrap();
    let segment = Segment::open(&path).unwrap();
    let a: BookSet = ["a"].into_iter().collect();
    let z: BookSet = ["z"].into_iter().collect();
    for books in [None, Some(&a), Some(&z)] {
        let hits = scan_segments(
            &[&segment],
            &[1.0, 0.0],
            &ScanRequest {
                top_k: 1,
                books,
                threads: 1,
                window_penalty: 0.04,
            },
            &CancellationToken::new(),
        )
        .unwrap();
        let hit = &hits[0];
        assert_eq!(hit.records.len(), MAX_RECORDS_PER_HIT);
        if books == Some(&a) {
            assert_eq!(hit.window, 1);
            assert!((hit.score - 0.96).abs() < 1e-6);
            assert!(hit.records.iter().all(|record| record.book.as_ref() == "a"));
        } else {
            assert_eq!(hit.window, 0);
            assert!((hit.score - 1.0).abs() < 1e-6);
            assert_eq!(hit.records[0].book.as_ref(), "z");
            assert!(hit.records.iter().any(|record| record.book.as_ref() == "a"));
        }
    }
}

/// Rows of `width`-byte keys, sorted, and every lookup `equal_range` answers against a
/// linear scan: present keys, absent ones, and keys past either end.
fn check_equal_range(mut keys: Vec<Vec<u8>>, random: &mut Random) {
    use crate::semantic::oxv::reader::equal_range;
    keys.sort();
    let naive = |wanted: &[u8]| {
        let start = keys
            .iter()
            .position(|k| k.as_slice() >= wanted)
            .unwrap_or(keys.len());
        let end = start
            + keys[start..]
                .iter()
                .take_while(|k| k.as_slice() == wanted)
                .count();
        start..end
    };
    let width = keys.first().map_or(8, Vec::len);
    let mut wanted: Vec<Vec<u8>> = keys.iter().step_by(7).cloned().collect();
    wanted.extend((0..200).map(|_| (0..width).map(|_| random.next() as u8).collect()));
    wanted.push(vec![0; width]);
    wanted.push(vec![0xFF; width]);
    for wanted in &wanted {
        assert_eq!(
            equal_range(keys.len(), |at| keys[at].as_slice(), wanted),
            naive(wanted),
            "{wanted:?}"
        );
    }
}

#[test]
fn a_key_lookup_finds_exactly_the_rows_a_scan_does_however_keys_are_spread() {
    let mut random = Random(41);
    let digest = |random: &mut Random, width: usize| -> Vec<u8> {
        (0..width).map(|_| random.next() as u8).collect()
    };
    for width in [8, 16] {
        // Digests, some repeated, one repeated a thousand times.
        let mut keys: Vec<Vec<u8>> = (0..20_000).map(|_| digest(&mut random, width)).collect();
        for i in 0..2_000 {
            keys.push(keys[i * 3].clone());
        }
        keys.extend(std::iter::repeat_n(keys[5].clone(), 1_000));
        check_equal_range(keys, &mut random);
        // Small integers: every prefix but the last bytes is zero, nothing like a digest.
        let keys = (0..5_000u64)
            .map(|n| {
                let mut key = vec![0; width];
                key[width - 8..].copy_from_slice(&(n * n / 7).to_be_bytes());
                key
            })
            .collect();
        check_equal_range(keys, &mut random);
        // Clustered at both ends of the key space.
        let keys = (0..5_000)
            .map(|i| {
                let mut key = digest(&mut random, width);
                key[..3].copy_from_slice(if i % 2 == 0 { &[0, 0, 0] } else { &[0xFF; 3] });
                key
            })
            .collect();
        check_equal_range(keys, &mut random);
        // One key, a single row, no rows.
        check_equal_range(vec![vec![9; width]; 3_000], &mut random);
        check_equal_range(vec![digest(&mut random, width)], &mut random);
        check_equal_range(Vec::new(), &mut random);
    }
    // Sixteen-byte keys alike in their first eight bytes: the prefix cannot tell them apart.
    let keys = (0..3_000u64)
        .map(|n| {
            let mut key = vec![7; 16];
            key[8..].copy_from_slice(&(n / 3).to_be_bytes());
            key
        })
        .collect();
    check_equal_range(keys, &mut random);
}
