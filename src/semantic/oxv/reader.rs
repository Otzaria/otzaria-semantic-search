//! Opening a segment: map it, check everything that is cheap to check, and read records
//! in place.
//!
//! [`Segment::open`] is the per-open layer of the store's integrity (the spec's §1.5(2)):
//! the header's CRC; a directory whose sections are sorted, disjoint, aligned, inside a
//! file of exactly the length they add up to, and of kinds this build knows when they are
//! critical; a CRC over every small section; and the invariants of the book table — slot,
//! extra and foreign ranges that tile their sections. About 5 MB of a full base is read to
//! do it. The block-summed sections — keys, hints, vectors, occurrences — are only mapped;
//! [`Segment::verify_blocks`] reads and checks them, and every occurrence row, once at
//! install and on demand after. Until then a reader skips an occurrence that names a book
//! or hint the segment lacks.
//!
//! Nothing is copied into the heap but the book table, so the vectors of an open set are
//! file-backed pages the operating system can share and reclaim.
//!
//! A **vectorless** segment has no VECTORS: its vectors are the codes of the IVF index its
//! [`IvfBinding`] names, and every slot of it is scored through that index.

use crate::cancellation::CancellationToken;
use crate::distribution::package::{PackageCounts, PackageKind};
use crate::errors::VectorStoreError;
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::ivf::prefetch::OncePages;
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::format::{
    foreign_len, key_len, le_u16, le_u32, occurrence_len, BookEntry, DirectoryEntry, Header,
    IvfBinding, SectionKind, BLOCK_SIZE, BOOK_ENTRY_LEN, EXTRA_LEN, FLAG_VECTORLESS, HAS_EXTRAS,
    HEADER_CRC_OFFSET, HEADER_LEN, HINT_MASK, MAGIC, READABLE_FORMATS, SECTION_ALIGN,
    VECTORS_ALIGN,
};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// One book of a segment, as the reader holds it.
#[derive(Debug, Clone)]
pub struct SegmentBook {
    pub name: Arc<str>,
    /// Its primary records: slots `slots.start..slots.end`.
    pub slots: Range<u32>,
    /// Its extra records: indexes into the segment's extras.
    pub extras: Range<u32>,
    /// Its foreign records: indexes into the segment's foreign records.
    pub foreign: Range<u32>,
}

/// A mapped, checked segment.
pub struct Segment {
    path: PathBuf,
    map: Mmap,
    header: Header,
    kind: PackageKind,
    codec: Codec,
    /// 16 bytes in format 2, 8 in format 3.
    key_len: usize,
    books: Box<[SegmentBook]>,
    hints: Range<usize>,
    keys: Range<usize>,
    /// VECTORS; `None` in a vectorless segment.
    vectors: Option<Range<usize>>,
    /// The index holding a vectorless segment's vectors.
    binding: Option<IvfBinding>,
    /// VECTOR_SCALES, for a codec with a scale per vector.
    scales: Option<Range<usize>>,
    /// SLOT_WINDOWS, when the segment has it.
    windows: Option<Range<usize>>,
    occurrences: Option<Range<usize>>,
    book_hashes: Option<Range<usize>>,
    extras: Range<usize>,
    extras_by_slot: Range<usize>,
    foreign: Range<usize>,
    tombstones: Range<usize>,
    block_crcs: Range<usize>,
    /// The block-summed sections, in directory order, for [`Self::verify_blocks`].
    blocksummed: Vec<(SectionKind, Range<usize>)>,
    prefetched: OncePages,
    occurrences_wanted: AtomicBool,
}

impl std::fmt::Debug for Segment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Segment")
            .field("path", &self.path)
            .field("kind", &self.kind)
            .field("slots", &self.header.slot_count)
            .finish_non_exhaustive()
    }
}

impl Segment {
    /// Map `path` and run every check that does not read the block-summed sections.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::OpenFailed`] when the file cannot be opened or mapped, or is a
    /// sound segment of a format or codec this build does not read — newer than it, not
    /// damaged — and [`VectorStoreError::Corrupted`], naming the file and what is wrong, for
    /// anything else about its bytes.
    pub fn open(path: &Path) -> Result<Self, VectorStoreError> {
        if cfg!(target_endian = "big") {
            return Err(VectorStoreError::OpenFailed {
                reason: "segments are little-endian, and this host is not".to_string(),
            });
        }
        let file = File::open(path).map_err(|error| VectorStoreError::OpenFailed {
            reason: format!("{}: {error}", path.display()),
        })?;
        // SAFETY: a mapping is only sound while nothing else writes or truncates the file,
        // and the store never does: a segment is written under staging/, renamed into
        // segments/ once complete, and never opened for writing again — every change to a
        // set is a new file. What remains is another process editing the file in place,
        // which this crate cannot prevent and which would be damage, not a mode of use; the
        // per-block CRCs exist to catch it.
        let map = unsafe { Mmap::map(&file) }.map_err(|error| VectorStoreError::OpenFailed {
            reason: format!("{}: could not be mapped: {error}", path.display()),
        })?;
        if let Some(reason) = unsupported(&map) {
            return Err(VectorStoreError::OpenFailed {
                reason: format!("segment {}: {reason}", path.display()),
            });
        }
        Self::check(path, map).map_err(|reason| VectorStoreError::Corrupted {
            reason: format!("segment {}: {reason}", path.display()),
        })
    }

    fn check(path: &Path, map: Mmap) -> Result<Self, String> {
        let header = Header::decode(&map)?;
        let kind = header
            .kind()
            .expect("decode refuses a header without a kind");
        let file_len = map.len() as u64;
        if header.block_size as usize != BLOCK_SIZE {
            return Err(format!(
                "its block size is {}, not {BLOCK_SIZE}",
                header.block_size
            ));
        }

        // The directory: sorted, disjoint, aligned, inside the file, and the file ends
        // where the last section does.
        let mut sections: HashMap<SectionKind, DirectoryEntry> = HashMap::new();
        let mut previous_end = HEADER_LEN as u64;
        for entry in &header.sections {
            let label = SectionKind::from_code(entry.kind).map_or_else(
                || format!("section {:#06x}", entry.kind),
                |k| k.name().to_string(),
            );
            if entry.offset < previous_end {
                return Err(format!(
                    "{label} starts at {} inside what comes before it, which ends at \
                     {previous_end}",
                    entry.offset
                ));
            }
            let align = if entry.kind == SectionKind::Vectors.code() {
                VECTORS_ALIGN
            } else {
                SECTION_ALIGN
            };
            if entry.offset % align != 0 {
                return Err(format!(
                    "{label} starts at {}, not on {align}",
                    entry.offset
                ));
            }
            if entry.end() > file_len || entry.offset.checked_add(entry.length).is_none() {
                return Err(format!(
                    "{label} runs to {}, past the file's {file_len} bytes — a truncated file",
                    entry.end()
                ));
            }
            previous_end = entry.end();
            match entry.known_kind() {
                Some(kind) => {
                    if sections.insert(kind, *entry).is_some() {
                        return Err(format!("{label} appears twice"));
                    }
                    if let Some(size) = kind.fixed_elem_size(header.format_version) {
                        if entry.elem_size != size
                            || entry.elem_count.checked_mul(u64::from(size)) != Some(entry.length)
                        {
                            return Err(format!(
                                "{label} declares {} element(s) of {} bytes in {} bytes",
                                entry.elem_count, entry.elem_size, entry.length
                            ));
                        }
                    }
                }
                None if entry.is_critical() => {
                    return Err(format!(
                        "{label} is critical and this build does not know it"
                    ));
                }
                // An ancillary section this build does not know: skipped, as the format
                // promises.
                None => {}
            }
        }
        if previous_end != file_len {
            return Err(format!(
                "its sections end at {previous_end} and the file holds {file_len} bytes"
            ));
        }

        // Every small section's CRC.
        for entry in sections.values().filter(|entry| !entry.is_blocksummed()) {
            let bytes = &map[range(entry)];
            let actual = crc32fast::hash(bytes);
            if actual != entry.crc32 {
                return Err(format!(
                    "{} hashes to CRC {actual:08x}, and the directory declares {:08x}",
                    SectionKind::from_code(entry.kind).map_or("a section", SectionKind::name),
                    entry.crc32
                ));
            }
        }

        let required = |kind: SectionKind| {
            sections
                .get(&kind)
                .copied()
                .ok_or_else(|| format!("it has no {} section", kind.name()))
        };
        // Optional only while there is nothing to put in them.
        let optional = |kind: SectionKind, count: u64| match sections.get(&kind) {
            Some(entry) => Ok(*entry),
            None if count == 0 => Ok(DirectoryEntry {
                kind: kind.code(),
                flags: 0,
                elem_size: kind.fixed_elem_size(header.format_version).unwrap_or(1),
                offset: 0,
                length: 0,
                elem_count: 0,
                crc32: 0,
            }),
            None => Err(format!(
                "the header counts {count} for {} and it has no such section",
                kind.name()
            )),
        };
        let books_entry = required(SectionKind::Books)?;
        let names_entry = required(SectionKind::BookNames)?;
        let params_entry = required(SectionKind::CodecParams)?;
        let crcs_entry = required(SectionKind::BlockCrcs)?;
        let hints_entry = required(SectionKind::SlotHints)?;
        let keys_entry = required(SectionKind::SlotKeys)?;
        let vectorless = header.flags & FLAG_VECTORLESS != 0;
        let vectors_entry = if vectorless {
            for kind in [SectionKind::Vectors, SectionKind::VectorScales] {
                if sections.contains_key(&kind) {
                    return Err(format!("it is vectorless and carries {}", kind.name()));
                }
            }
            None
        } else {
            Some(required(SectionKind::Vectors)?)
        };
        let binding = match (vectorless, sections.get(&SectionKind::IvfBinding)) {
            (true, Some(entry)) if entry.is_critical() && !entry.is_blocksummed() => {
                Some(IvfBinding::decode(&map[range(entry)]))
            }
            (true, Some(_)) => {
                return Err("IVF_BINDING must be critical and carry its own CRC".to_string())
            }
            (true, None) => return Err("it is vectorless and names no IVF index".to_string()),
            (false, Some(_)) => {
                return Err("it carries its vectors and an IVF_BINDING besides".to_string())
            }
            (false, None) => None,
        };
        let extras_entry = optional(SectionKind::Extras, header.extra_count)?;
        let by_slot_entry = optional(SectionKind::ExtrasBySlot, header.extra_count)?;
        let foreign_entry = optional(SectionKind::Foreign, header.foreign_count)?;
        let tombstones_entry = optional(SectionKind::Tombstones, header.tombstone_count)?;

        for (entry, kind, expected) in [
            (
                &books_entry,
                SectionKind::Books,
                u64::from(header.book_count),
            ),
            (&hints_entry, SectionKind::SlotHints, header.slot_count),
            (&keys_entry, SectionKind::SlotKeys, header.slot_count),
            (&extras_entry, SectionKind::Extras, header.extra_count),
            (
                &by_slot_entry,
                SectionKind::ExtrasBySlot,
                header.extra_count,
            ),
            (&foreign_entry, SectionKind::Foreign, header.foreign_count),
            (
                &tombstones_entry,
                SectionKind::Tombstones,
                header.tombstone_count,
            ),
        ] {
            if entry.elem_count != expected {
                return Err(format!(
                    "{} holds {} element(s), and the header counts {expected}",
                    kind.name(),
                    entry.elem_count
                ));
            }
        }
        if let Some(entry) = &vectors_entry {
            if entry.elem_count != header.slot_count {
                return Err(format!(
                    "VECTORS holds {} element(s), and the header counts {}",
                    entry.elem_count, header.slot_count
                ));
            }
        }
        if binding.is_some_and(|binding| {
            binding.nlist == 0 || binding.flags & !super::format::BINDING_ROTATED != 0
        }) {
            return Err("its IVF_BINDING names an index of no lists, or unknown flags".to_string());
        }
        if header.slot_count > u64::from(u32::MAX)
            || header.extra_count > u64::from(u32::MAX)
            || header.foreign_count > u64::from(u32::MAX)
        {
            return Err("its counts do not fit the 32-bit indexes its records use".into());
        }
        if kind != PackageKind::Delta && (header.foreign_count > 0 || header.tombstone_count > 0) {
            return Err(format!("a {kind} holds foreign records or tombstones"));
        }

        let codec = Codec::from_params(
            header.codec_id,
            usize::from(header.dim),
            &map[range(&params_entry)],
        )?;
        if codec.params_sha256() != header.codec_params_sha256 {
            return Err("its codec parameters are not the ones its header names".into());
        }
        if vectorless && !codec.ranks_are_cosines() {
            return Err(format!(
                "it is vectorless, and its IVF index's cosines do not rank with codec {}'s scores",
                codec.name()
            ));
        }
        if let Some(vectors_entry) =
            vectors_entry.filter(|entry| entry.elem_size as usize != codec.bytes_per_vector())
        {
            return Err(format!(
                "its vectors are {} bytes, and codec {} at width {} takes {}",
                vectors_entry.elem_size,
                codec.name(),
                codec.dim(),
                codec.bytes_per_vector()
            ));
        }
        let scales_entry = match (
            codec.has_vector_scales() && !vectorless,
            sections.get(&SectionKind::VectorScales),
        ) {
            (true, Some(entry)) => {
                if entry.elem_count != header.slot_count || !entry.is_blocksummed() {
                    return Err(format!(
                        "VECTOR_SCALES holds {} scale(s) for {} slot(s), or is not covered by \
                         block CRCs",
                        entry.elem_count, header.slot_count
                    ));
                }
                Some(*entry)
            }
            (true, None) => {
                return Err(format!(
                    "codec {} keeps a scale per vector, and it has no VECTOR_SCALES",
                    codec.name()
                ))
            }
            (false, Some(entry)) if entry.length > 0 => {
                return Err(format!(
                    "it carries per-vector scales, which codec {} does not read",
                    codec.name()
                ))
            }
            (false, _) => None,
        };
        let windows_entry = match sections.get(&SectionKind::SlotWindows) {
            Some(entry) if entry.elem_count != header.slot_count || !entry.is_blocksummed() => {
                return Err(format!(
                    "SLOT_WINDOWS holds {} window(s) for {} slot(s), or is not covered by block \
                     CRCs",
                    entry.elem_count, header.slot_count
                ))
            }
            entry => entry.copied(),
        };

        if sections
            .get(&SectionKind::Occurrences)
            .is_some_and(|entry| !entry.is_critical() || !entry.is_blocksummed())
        {
            return Err("OCCURRENCES must be critical and block-summed".to_string());
        }
        let key_len = key_len(header.format_version);
        if sections.get(&SectionKind::BookHashes).is_some_and(|entry| {
            entry.elem_count != u64::from(header.book_count)
                || !entry.is_critical()
                || !entry.is_blocksummed()
        }) {
            return Err(
                "BOOK_HASHES must contain one critical block-summed hash per book".to_string(),
            );
        }
        let blocksummed: Vec<(SectionKind, Range<usize>)> = header
            .sections
            .iter()
            .filter(|entry| entry.is_blocksummed())
            .map(|entry| {
                (
                    entry.known_kind().unwrap_or(SectionKind::Tier0Pq),
                    range(entry),
                )
            })
            .collect();
        let blocks: u64 = header
            .sections
            .iter()
            .filter(|entry| entry.is_blocksummed())
            .map(DirectoryEntry::block_count)
            .sum();
        if crcs_entry.elem_count != blocks {
            return Err(format!(
                "it carries {} block CRC(s) for {blocks} block(s)",
                crcs_entry.elem_count
            ));
        }
        for kind in [
            SectionKind::SlotHints,
            SectionKind::SlotKeys,
            SectionKind::Vectors,
        ] {
            if sections
                .get(&kind)
                .is_some_and(|entry| !entry.is_blocksummed())
            {
                return Err(format!("{} is not covered by block CRCs", kind.name()));
            }
        }

        // The book table: names sorted and inside BOOK_NAMES; slot, extra and foreign
        // ranges tiling their sections in order.
        let names = &map[range(&names_entry)];
        let table = &map[range(&books_entry)];
        let mut books = Vec::with_capacity(header.book_count as usize);
        let (mut slots, mut extras, mut foreign) = (0u64, 0u64, 0u64);
        let mut previous: Option<&[u8]> = None;
        for (index, bytes) in table.as_chunks::<BOOK_ENTRY_LEN>().0.iter().enumerate() {
            let entry = BookEntry::decode(bytes);
            let start = entry.name_off as usize;
            let name = names
                .get(start..start + entry.name_len as usize)
                .ok_or_else(|| format!("book {index}'s name lies outside BOOK_NAMES"))?;
            if name.is_empty() || previous.is_some_and(|previous| name <= previous) {
                return Err(format!("book {index}'s name is empty or out of byte order"));
            }
            previous = Some(name);
            let name = std::str::from_utf8(name)
                .map_err(|_| format!("book {index}'s name is not UTF-8"))?;
            for (label, at, count, cursor) in [
                ("slot", entry.slot_start, entry.slot_count, &mut slots),
                ("extra", entry.extra_start, entry.extra_count, &mut extras),
                (
                    "foreign",
                    entry.foreign_start,
                    entry.foreign_count,
                    &mut foreign,
                ),
            ] {
                if u64::from(at) != *cursor {
                    return Err(format!(
                        "book {index}'s {label} range starts at {at}, and the previous book's \
                         ends at {cursor}"
                    ));
                }
                *cursor += u64::from(count);
            }
            books.push(SegmentBook {
                name: Arc::from(name),
                slots: entry.slot_start..entry.slot_start + entry.slot_count,
                extras: entry.extra_start..entry.extra_start + entry.extra_count,
                foreign: entry.foreign_start..entry.foreign_start + entry.foreign_count,
            });
        }
        for (label, cursor, total) in [
            ("slot", slots, header.slot_count),
            ("extra", extras, header.extra_count),
            ("foreign", foreign, header.foreign_count),
        ] {
            if cursor != total {
                return Err(format!(
                    "the books' {label} ranges cover {cursor}, and the segment holds {total}"
                ));
            }
        }

        let segment = Self {
            path: path.to_path_buf(),
            kind,
            codec,
            key_len,
            books: books.into_boxed_slice(),
            hints: range(&hints_entry),
            keys: range(&keys_entry),
            vectors: vectors_entry.as_ref().map(range),
            binding,
            scales: scales_entry.as_ref().map(range),
            windows: windows_entry.as_ref().map(range),
            occurrences: sections.get(&SectionKind::Occurrences).map(range),
            book_hashes: sections.get(&SectionKind::BookHashes).map(range),
            extras: range(&extras_entry),
            extras_by_slot: range(&by_slot_entry),
            foreign: range(&foreign_entry),
            tombstones: range(&tombstones_entry),
            block_crcs: range(&crcs_entry),
            blocksummed,
            prefetched: OncePages::new(map.len()),
            occurrences_wanted: AtomicBool::new(false),
            header,
            map,
        };
        // Searches read OCCURRENCES by key, a few scattered rows a lookup: read-around
        // would fetch a window about each. Full passes advise it otherwise while they run.
        segment.advise_occurrences(false);
        segment.check_records()?;
        Ok(segment)
    }

    /// The small record sections against each other: every extra names a slot that exists
    /// and is listed once by EXTRAS_BY_SLOT in slot order, every foreign record names its
    /// own book, and the tombstones are sorted.
    fn check_records(&self) -> Result<(), String> {
        let slots = self.slot_count();
        let extras = self.extra_count();
        for book in self.books.iter() {
            let mut previous_hint = None;
            for index in book.extras.clone() {
                let (slot, hint) = self.extra(index);
                if slot >= slots || hint > HINT_MASK {
                    return Err(format!("extra {index} names slot {slot} or hint {hint}"));
                }
                if previous_hint.is_some_and(|previous| hint < previous) {
                    return Err(format!(
                        "book {:?}'s extras are not in hint order",
                        book.name
                    ));
                }
                previous_hint = Some(hint);
            }
        }
        let mut seen = vec![false; extras as usize];
        let mut previous_slot = 0;
        for position in 0..extras {
            let index = self.extra_by_slot(position);
            let slot_seen = seen
                .get_mut(index as usize)
                .ok_or_else(|| format!("EXTRAS_BY_SLOT names extra {index} of {extras}"))?;
            if std::mem::replace(slot_seen, true) {
                return Err(format!("EXTRAS_BY_SLOT names extra {index} twice"));
            }
            let (slot, _) = self.extra(index);
            if slot < previous_slot {
                return Err("EXTRAS_BY_SLOT is not in slot order".into());
            }
            previous_slot = slot;
        }
        for (book_index, book) in self.books.iter().enumerate() {
            for index in book.foreign.clone() {
                let (_, book, hint) = self.foreign_record(index);
                if book as usize != book_index || hint > HINT_MASK {
                    return Err(format!("foreign record {index} names book {book}"));
                }
            }
        }
        let tombstones: Vec<&[u8]> = self.map[self.tombstones.clone()]
            .chunks_exact(self.key_len)
            .collect();
        if tombstones.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("its tombstones are not sorted and unique".into());
        }
        Ok(())
    }

    /// Read every block-summed section and compare each 1 MiB block with its CRC, then check
    /// every occurrence row: the checks [`Self::open`] leaves out, run at install and by a
    /// scrub. `progress` hears the bytes checked after each block; `cancel` is looked at
    /// before each one.
    pub fn verify_blocks(
        &self,
        cancel: &CancellationToken,
        mut progress: impl FnMut(u64),
    ) -> Result<(), VectorStoreError> {
        let _whole = InFull::new(self);
        let crcs = &self.map[self.block_crcs.clone()];
        let mut index = 0usize;
        for (kind, section) in &self.blocksummed {
            for (block_number, block) in self.map[section.clone()].chunks(BLOCK_SIZE).enumerate() {
                if cancel.is_cancelled() {
                    return Err(VectorStoreError::Cancelled);
                }
                let expected = le_u32(crcs, index * 4);
                let actual = crc32fast::hash(block);
                if actual != expected {
                    return Err(VectorStoreError::Corrupted {
                        reason: format!(
                            "segment {}: block {block_number} of {} hashes to CRC {actual:08x}, \
                             and the segment declares {expected:08x}",
                            self.path.display(),
                            kind.name()
                        ),
                    });
                }
                index += 1;
                progress(block.len() as u64);
            }
        }
        self.check_occurrences(cancel)
    }

    /// For a search that looks up many keys — one under a filter — read all of OCCURRENCES
    /// into the page cache once, on a thread of its own, so its lookups and the next find
    /// the rows there rather than fault each in. A plain read: advice to the same effect is
    /// capped at one read-ahead window, and does nothing on Windows.
    pub fn want_occurrences(&self) {
        if self.occurrences_wanted.load(Ordering::Relaxed)
            || self.occurrences_wanted.swap(true, Ordering::Relaxed)
        {
            return;
        }
        let Some(rows) = self.occurrences.clone() else {
            return;
        };
        let path = self.path.clone();
        let _ = std::thread::Builder::new()
            .name("occurrences-read-ahead".into())
            .spawn(move || read_through(&path, rows));
    }

    /// How OCCURRENCES is about to be read: in full, or by key.
    fn advise_occurrences(&self, in_full: bool) {
        #[cfg(unix)]
        if let Some(rows) = &self.occurrences {
            let advice = if in_full {
                memmap2::Advice::Sequential
            } else {
                memmap2::Advice::Random
            };
            let _ = self.map.advise_range(advice, rows.start, rows.len());
        }
        #[cfg(not(unix))]
        let _ = in_full;
    }

    /// Every OCCURRENCES row: zero reserved bytes and a known role, a book and hint that
    /// exist, a first window that is its own anchor, and rows ascending strictly. Split
    /// across threads: a full base holds millions of rows.
    fn check_occurrences(&self, cancel: &CancellationToken) -> Result<(), VectorStoreError> {
        const MIN_ROWS_PER_THREAD: usize = 1 << 18;
        let Some(section) = &self.occurrences else {
            return Ok(());
        };
        let rows = &self.map[section.clone()];
        let row_len = occurrence_len(self.header.format_version);
        let count = rows.len() / row_len;
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(count.div_ceil(MIN_ROWS_PER_THREAD))
            .max(1);
        let per_thread = count.div_ceil(threads);
        let rule = OccurrenceRule {
            row_len,
            key_len: self.key_len,
            aliases: self.header.format_version >= super::format::SEGMENT_FORMAT_V3,
            books: self.books.len(),
        };
        let faults: Vec<Result<(), &'static str>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|part| {
                    let span = part * per_thread..((part + 1) * per_thread).min(count);
                    scope.spawn(move || rule.check(rows, span, cancel))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("an occurrence check panicked"))
                .collect()
        });
        if cancel.is_cancelled() {
            return Err(VectorStoreError::Cancelled);
        }
        faults
            .into_iter()
            .collect::<Result<(), _>>()
            .map_err(|reason| VectorStoreError::Corrupted {
                reason: format!("segment {}: {reason}", self.path.display()),
            })
    }

    /// Whether a reader may use an occurrence: its book and hint exist.
    fn usable(&self, occurrence: &super::occurrence::Occurrence) -> bool {
        (occurrence.book as usize) < self.books.len() && occurrence.hint <= HINT_MASK
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn header(&self) -> &Header {
        &self.header
    }

    pub fn kind(&self) -> PackageKind {
        self.kind
    }

    pub fn codec(&self) -> &Codec {
        &self.codec
    }

    /// The segment's format: 2, or 3 for 8-byte keys.
    pub fn format_version(&self) -> u32 {
        self.header.format_version
    }

    /// The bytes of a key as the segment stores it: 16, or 8 in format 3.
    pub fn key_len(&self) -> usize {
        self.key_len
    }

    pub fn segment_id(&self) -> [u8; 16] {
        self.header.segment_id
    }

    /// The header's CRC-32. The header holds every section's CRC — BLOCK_CRCS's covering
    /// every block's — so it changes with any byte of the file: a fingerprint of the bytes
    /// read from one page. A release's id does not cover its vectors or hints.
    pub fn header_crc32(&self) -> u32 {
        le_u32(&self.map, HEADER_CRC_OFFSET)
    }

    pub fn identity_digest(&self) -> [u8; 32] {
        self.header.identity_digest
    }

    pub fn codec_params_sha256(&self) -> [u8; 32] {
        self.header.codec_params_sha256
    }

    pub fn from_library_version(&self) -> u32 {
        self.header.from_library_version
    }

    pub fn to_library_version(&self) -> u32 {
        self.header.to_library_version
    }

    pub fn library_release_tag(&self) -> &str {
        &self.header.library_release_tag
    }

    pub fn counts(&self) -> PackageCounts {
        PackageCounts {
            books: self.header.book_count,
            slots: self.header.slot_count,
            extras: self.header.extra_count,
            foreign: self.header.foreign_count,
            tombstones: self.header.tombstone_count,
        }
    }

    /// The file's length.
    pub fn size(&self) -> u64 {
        self.map.len() as u64
    }

    /// Every byte of the file, as mapped when it was opened — whatever its path holds now.
    pub(crate) fn file_bytes(&self) -> &[u8] {
        &self.map
    }

    pub fn slot_count(&self) -> u32 {
        self.header.slot_count as u32
    }

    pub fn extra_count(&self) -> u32 {
        self.header.extra_count as u32
    }

    pub fn foreign_count(&self) -> u32 {
        self.header.foreign_count as u32
    }

    pub fn tombstone_count(&self) -> u32 {
        self.header.tombstone_count as u32
    }

    /// The books, in name order.
    pub fn books(&self) -> &[SegmentBook] {
        &self.books
    }

    /// The book whose primary range holds `slot`.
    pub fn book_of_slot(&self, slot: u32) -> usize {
        self.books.partition_point(|book| book.slots.end <= slot)
    }

    /// The book whose extra range holds extra `index`.
    pub fn book_of_extra(&self, index: u32) -> usize {
        self.books.partition_point(|book| book.extras.end <= index)
    }

    /// Slot `slot`'s key; in format 3, its eight bytes as [`ChunkKey::narrowed`]. Compare
    /// it with a computed key by [`ChunkKey::same_text`].
    pub fn key(&self, slot: u32) -> ChunkKey {
        self.key_at(self.keys.start + slot as usize * self.key_len)
    }

    /// Every slot's key, as [`Self::key`] reads it, in slot order.
    pub fn keys(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.map[self.keys.clone()]
            .chunks_exact(self.key_len)
            .map(|bytes| {
                let mut key = [0u8; 16];
                key[..bytes.len()].copy_from_slice(bytes);
                ChunkKey(key)
            })
    }

    /// Every slot's key, as the section stores them: [`Self::key_len`] bytes each, in slot
    /// order.
    pub fn key_bytes(&self) -> &[u8] {
        &self.map[self.keys.clone()]
    }

    fn key_at(&self, at: usize) -> ChunkKey {
        let mut key = [0u8; 16];
        key[..self.key_len].copy_from_slice(&self.map[at..at + self.key_len]);
        ChunkKey(key)
    }

    /// The record ordinal a slot was built at.
    pub fn hint(&self, slot: u32) -> u32 {
        self.raw_hint(slot) & HINT_MASK
    }

    /// Whether the slot's key has records in [`Self::extras_of_slot`].
    pub fn has_extras(&self, slot: u32) -> bool {
        self.raw_hint(slot) & HAS_EXTRAS != 0
    }

    fn raw_hint(&self, slot: u32) -> u32 {
        le_u32(&self.map, self.hints.start + slot as usize * 4)
    }

    /// Ask the OS to read ahead, once, what ranking and returning `slots` reads: their keys,
    /// hints and windows, and with `vectors` their vectors and scales. Scattered slots then
    /// arrive together, not one fault — and one read-ahead window around it — at a time.
    /// Best effort; returns how many extents were advised.
    pub fn prefetch_slots(&self, slots: &[u32], vectors: bool) -> usize {
        let mut sections = vec![(Some(&self.keys), self.key_len), (Some(&self.hints), 4)];
        sections.push((self.windows.as_ref(), 1));
        if vectors {
            sections.push((self.vectors.as_ref(), self.codec.bytes_per_vector()));
            sections.push((self.scales.as_ref(), 4));
        }
        let ranges = sections
            .into_iter()
            .filter_map(|(section, width)| section.map(|section| (section.start, width)))
            .flat_map(|(start, width)| {
                slots.iter().map(move |&slot| {
                    let at = start + slot as usize * width;
                    at..at + width
                })
            });
        self.prefetched.willneed(&self.map, ranges)
    }

    /// Whether the segment holds its vectors: false for a vectorless one.
    pub fn has_vectors(&self) -> bool {
        self.vectors.is_some()
    }

    /// The IVF index a vectorless segment's vectors are in; `None` for a segment that holds
    /// its own.
    pub fn ivf_binding(&self) -> Option<&IvfBinding> {
        self.binding.as_ref()
    }

    /// The slot's encoded vector.
    ///
    /// # Panics
    ///
    /// For a vectorless segment ([`Self::has_vectors`]).
    pub fn vector(&self, slot: u32) -> &[u8] {
        let vectors = self
            .vectors
            .as_ref()
            .expect("a vectorless segment's vectors are read through its IVF index");
        let width = self.codec.bytes_per_vector();
        let at = vectors.start + slot as usize * width;
        &self.map[at..at + width]
    }

    /// Slot `slot`'s own scale, for a codec with one per vector.
    pub fn vector_scale(&self, slot: u32) -> Option<f32> {
        let scales = self.scales.as_ref()?;
        let at = scales.start + slot as usize * 4;
        Some(f32::from_le_bytes(
            self.map[at..at + 4].try_into().expect("four bytes"),
        ))
    }

    /// Every slot's scale, little-endian `f32`s in slot order, for a codec with them.
    pub fn vector_scale_bytes(&self) -> Option<&[u8]> {
        self.scales.as_ref().map(|scales| &self.map[scales.clone()])
    }

    /// The least window ordinal of the slot's key: 0 for a line's first window, and for
    /// every slot of a segment without SLOT_WINDOWS.
    /// Source text hash of this book, or None for older/unknown metadata.
    pub fn book_source_hash(&self, name: &str) -> Option<u64> {
        let index = self
            .books
            .binary_search_by(|book| book.name.as_ref().cmp(name))
            .ok()?;
        let range = self.book_hashes.as_ref()?;
        let at = range.start + index * 8;
        let hash = u64::from_le_bytes(self.map[at..at + 8].try_into().expect("book hash"));
        (hash != 0).then_some(hash)
    }

    pub fn occurrences(&self) -> impl Iterator<Item = super::occurrence::Occurrence> + '_ {
        let whole = InFull::new(self);
        let key_len = self.key_len;
        self.occurrences
            .as_ref()
            .map_or(&[][..], |range| &self.map[range.clone()])
            .chunks_exact(occurrence_len(self.header.format_version))
            .map(move |row| {
                let _ = &whole;
                super::occurrence::Occurrence::decode_with(row, key_len)
            })
            .filter(|occurrence| self.usable(occurrence))
    }

    /// A complete snapshot for this key, or None when this segment does not update it.
    /// Rows naming a book or hint the segment lacks are skipped, and a key left with none is
    /// not updated.
    pub fn key_occurrences(
        &self,
        key: ChunkKey,
    ) -> Option<impl Iterator<Item = super::occurrence::Occurrence> + '_> {
        let bytes = self
            .occurrences
            .as_ref()
            .map(|range| &self.map[range.clone()])?;
        let key_len = self.key_len;
        // A key of the other width finds nothing: the set holds its keys at one width.
        if key_len < 16 && !key.is_narrow() {
            return None;
        }
        let row_len = occurrence_len(self.header.format_version);
        let row = move |index: usize| &bytes[index * row_len..(index + 1) * row_len];
        let count = bytes.len() / row_len;
        let wanted = key.0;
        let range = equal_range(count, |index| &row(index)[..key_len], &wanted[..key_len]);
        // Rows out of order can put another key's rows inside the range.
        let rows = move || {
            range
                .clone()
                .map(move |index| super::occurrence::Occurrence::decode_with(row(index), key_len))
                .filter(move |occurrence| {
                    occurrence.key.0[..key_len] == wanted[..key_len] && self.usable(occurrence)
                })
        };
        rows().next().is_some().then(rows)
    }

    pub fn slot_window(&self, slot: u32) -> u8 {
        self.windows
            .as_ref()
            .map_or(0, |windows| self.map[windows.start + slot as usize])
    }

    /// Every slot's window, in slot order, when the segment has SLOT_WINDOWS.
    pub fn slot_window_bytes(&self) -> Option<&[u8]> {
        self.windows
            .as_ref()
            .map(|windows| &self.map[windows.clone()])
    }

    /// Every encoded vector, in slot order; none for a vectorless segment.
    pub fn vector_bytes(&self) -> &[u8] {
        self.vectors
            .as_ref()
            .map_or(&[][..], |vectors| &self.map[vectors.clone()])
    }

    /// Extra record `index`: `(slot, hint)`.
    pub fn extra(&self, index: u32) -> (u32, u32) {
        let at = self.extras.start + index as usize * EXTRA_LEN;
        (le_u32(&self.map, at), le_u32(&self.map, at + 4))
    }

    fn extra_by_slot(&self, position: u32) -> u32 {
        le_u32(&self.map, self.extras_by_slot.start + position as usize * 4)
    }

    /// The extra records of one slot's key, as indexes into the extras, in book order.
    pub fn extras_of_slot(&self, slot: u32) -> impl Iterator<Item = u32> + '_ {
        let count = self.extra_count();
        // The first position whose extra names a slot at or past `slot`.
        let (mut low, mut high) = (0u32, count);
        while low < high {
            let middle = low + (high - low) / 2;
            if self.extra(self.extra_by_slot(middle)).0 < slot {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        (low..count)
            .map(|position| self.extra_by_slot(position))
            .take_while(move |index| self.extra(*index).0 == slot)
    }

    /// Foreign record `index`: `(key, book, hint)`.
    pub fn foreign_record(&self, index: u32) -> (ChunkKey, u32, u32) {
        let at = self.foreign.start + index as usize * foreign_len(self.header.format_version);
        (
            self.key_at(at),
            le_u32(&self.map, at + self.key_len),
            le_u32(&self.map, at + self.key_len + 4),
        )
    }

    /// Tombstone `index`, in key order.
    pub fn tombstone(&self, index: u32) -> ChunkKey {
        self.key_at(self.tombstones.start + index as usize * self.key_len)
    }
}

/// What [`Segment::verify_blocks`] holds each OCCURRENCES row to.
#[derive(Clone, Copy)]
struct OccurrenceRule {
    row_len: usize,
    key_len: usize,
    /// Format 3 gives the first reserved byte a role: an alias, of window 0.
    aliases: bool,
    books: usize,
}

impl OccurrenceRule {
    /// Rows `span` of `rows`, each against the one before it. Stops early, finding nothing,
    /// once `cancel` is cancelled.
    fn check(
        self,
        rows: &[u8],
        span: Range<usize>,
        cancel: &CancellationToken,
    ) -> Result<(), &'static str> {
        use super::occurrence::{Occurrence, ALIAS_WINDOW, ROLE_ALIAS};
        let row_len = self.row_len;
        let row = |index: usize| &rows[index * row_len..(index + 1) * row_len];
        let mut last = span
            .start
            .checked_sub(1)
            .map(|index| Occurrence::decode_with(row(index), self.key_len));
        for index in span {
            if index % (1 << 16) == 0 && cancel.is_cancelled() {
                return Ok(());
            }
            let bytes = row(index);
            // Window 255 is only ever an alias's role, never a window byte.
            let sound = match bytes[row_len - 3..] {
                _ if bytes[row_len - 4] == ALIAS_WINDOW => false,
                [0, 0, 0] => true,
                [role, 0, 0] => self.aliases && role == ROLE_ALIAS && bytes[row_len - 4] == 0,
                _ => false,
            };
            if !sound {
                return Err("an occurrence has nonzero reserved bytes or an unknown role");
            }
            let occurrence = Occurrence::decode_with(bytes, self.key_len);
            if occurrence.book as usize >= self.books || occurrence.hint > HINT_MASK {
                return Err("an occurrence names an invalid book or hint");
            }
            if occurrence.window == 0 && occurrence.anchor != occurrence.key {
                return Err("a first-window occurrence must name its own anchor");
            }
            if last.is_some_and(|last| last >= occurrence) {
                return Err("occurrences must ascend strictly");
            }
            last = Some(occurrence);
        }
        Ok(())
    }
}

/// Why a file that is a sound segment — its magic and its header's CRC — cannot be read by
/// this build: a format or a codec newer than it. `None` for anything else, which
/// [`Segment::check`] judges.
fn unsupported(bytes: &[u8]) -> Option<String> {
    if bytes.len() < HEADER_LEN
        || bytes[..8] != MAGIC
        || le_u32(bytes, HEADER_CRC_OFFSET) != crc32fast::hash(&bytes[..HEADER_CRC_OFFSET])
    {
        return None;
    }
    let version = le_u32(bytes, 8);
    if !READABLE_FORMATS.contains(&version) {
        return Some(format!(
            "it is segment format {version}, which this build does not read: it reads \
             {READABLE_FORMATS:?}"
        ));
    }
    let codec = le_u16(bytes, 22);
    crate::semantic::oxv::codec::codec_name(codec)
        .is_none()
        .then(|| format!("its codec {codec:#06x} is not one this build implements"))
}

/// The first index in `0..count` at which `before` is false, for a `before` that is true
/// and then false.
fn partition(count: usize, before: impl Fn(usize) -> bool) -> usize {
    let (mut low, mut high) = (0, count);
    while low < high {
        let middle = low + (high - low) / 2;
        if before(middle) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

/// OCCURRENCES advised for a full pass while this lives, and back to lookups after.
struct InFull<'a>(&'a Segment);

impl<'a> InFull<'a> {
    fn new(segment: &'a Segment) -> Self {
        segment.advise_occurrences(true);
        Self(segment)
    }
}

impl Drop for InFull<'_> {
    fn drop(&mut self) {
        self.0.advise_occurrences(false);
    }
}

/// Read `range` of the file at `path` and drop the bytes: what is left is the page cache.
fn read_through(path: &Path, range: Range<usize>) {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = File::open(path) else {
        return;
    };
    if file.seek(SeekFrom::Start(range.start as u64)).is_err() {
        return;
    }
    const CHUNK: usize = 1 << 20;
    let mut buffer = vec![0u8; CHUNK];
    let mut left = range.len();
    while left > 0 {
        match file.read(&mut buffer[..left.min(CHUNK)]) {
            Ok(0) | Err(_) => return,
            Ok(read) => left -= read,
        }
    }
}

/// The rows of `0..count`, sorted by `key`, whose key is `wanted`.
///
/// Keys are digests, spread evenly over their first eight bytes, so interpolating on those
/// lands within a few rows of the first one in two or three probes: about two pages and four
/// cache lines of a twelve-million-row table, where bisection reads fourteen pages. The
/// equal rows — usually one or two — are then walked, galloping past a long run. Unevenly
/// spread keys cost at most [`INTERPOLATION_STEPS`] probes and a gallop more than bisection.
pub(crate) fn equal_range<'a>(
    count: usize,
    key: impl Fn(usize) -> &'a [u8],
    wanted: &[u8],
) -> Range<usize> {
    let start = lower_bound(count, &key, wanted);
    let (mut known, mut step) = (start, 1usize);
    while known < count && key(known) == wanted {
        let next = known.saturating_add(step).min(count);
        if next == count || key(next) != wanted {
            let end = known + 1 + partition(next - known - 1, |at| key(known + 1 + at) == wanted);
            return start..end;
        }
        known = next;
        step *= 2;
    }
    start..start
}

const INTERPOLATION_STEPS: usize = 4;

/// The first row of `0..count` whose key is not below `wanted`.
fn lower_bound<'a>(count: usize, key: &impl Fn(usize) -> &'a [u8], wanted: &[u8]) -> usize {
    let prefix = |key: &[u8]| {
        let mut bytes = [0u8; 8];
        let len = key.len().min(8);
        bytes[..len].copy_from_slice(&key[..len]);
        u64::from_be_bytes(bytes)
    };
    let target = prefix(wanted);
    // The row is in `low..=high`; the prefixes beside that span are `low_prefix..=high_prefix`.
    let (mut low, mut high) = (0usize, count);
    let (mut low_prefix, mut high_prefix) = (0u64, u64::MAX);
    let mut last_probe = None;
    for _ in 0..INTERPOLATION_STEPS {
        let span = high - low;
        if span <= 16 {
            break;
        }
        let offset = u128::from(target - low_prefix) * span as u128
            / (u128::from(high_prefix - low_prefix) + 1);
        let probe = low + (offset as usize).min(span - 1);
        let probed = key(probe);
        if probed < wanted {
            (low, low_prefix) = (probe + 1, prefix(probed));
        } else {
            (high, high_prefix) = (probe, prefix(probed));
        }
        if last_probe
            .replace(probe)
            .is_some_and(|last: usize| last.abs_diff(probe) <= 16)
        {
            break;
        }
    }
    // Probes close in from one side; gallop from the last one to close the other.
    if let Some(probe) = last_probe.filter(|_| high - low > 16) {
        let mut step = 1;
        if low == probe + 1 {
            while low + step < high && key(low + step - 1) < wanted {
                low += step;
                step *= 2;
            }
            high = high.min(low + step);
        } else {
            while high > low + step && key(high - step) >= wanted {
                high -= step;
                step *= 2;
            }
            low = low.max(high.saturating_sub(step));
        }
    }
    low + partition(high - low, |at| key(low + at) < wanted)
}

fn range(entry: &DirectoryEntry) -> Range<usize> {
    entry.offset as usize..(entry.offset + entry.length) as usize
}
