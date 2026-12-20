//! Writing a segment: every table first, then the vectors, streamed.
//!
//! [`SegmentBuilder`] collects what a segment says about its records — books in name
//! order, each with its primary records (which take the next slots), its extras and its
//! foreign records, and the tombstones. That is everything but the vectors, and it is small
//! next to them: 16 bytes of key and 4 of hint per slot, 8 per extra, 24 per foreign record —
//! about 130 MB for a full library, against 1.6 GB of vectors. Keys are collected at 16 bytes
//! and written at the segment format's width: format 3 keeps their first eight.
//!
//! [`SegmentBuilder::write`] lays the file out, writes those tables, and hands back a
//! [`VectorSink`] that takes the vectors in slot order through a 4 MiB buffer. Nothing holds
//! more than one vector at a time, so a build streams a library through it in bounded memory
//! and a compaction copies vectors straight out of the segments it merges.
//! [`VectorSink::finish`] writes the block checksums and the header, flushes the file, and
//! reads it back once for its SHA-256 — the digest a package declares for it.
//!
//! The file is created new: a writer never replaces a segment, which is what lets a reader
//! map one without a lock.

use crate::distribution::package::{validate_release_tag, PackageCounts, PackageKind};
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::oxv::codec::Codec;
use crate::semantic::oxv::format::{
    align_up, default_format_version, foreign_len, key_len, occurrence_len, BookEntry,
    DirectoryEntry, Header, SectionKind, BLOCK_SIZE, EXTRA_LEN, FLAG_HAS_FOREIGN,
    FLAG_HAS_TOMBSTONES, HAS_EXTRAS, HEADER_CRC_OFFSET, HEADER_LEN, HINT_MASK, READABLE_FORMATS,
    SECTION_ALIGN, SECTION_BLOCKSUMMED, SECTION_CRITICAL, VECTORS_ALIGN,
};
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// What a segment is, apart from what it holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentSpec {
    pub kind: PackageKind,
    /// [`IndexVersion::identity_digest`](crate::semantic::versioning::IndexVersion::identity_digest)
    /// of the identity the vectors were built under.
    pub identity_digest: [u8; 32],
    /// The library version a delta applies on top of; `0` otherwise.
    pub from_library_version: u32,
    pub to_library_version: u32,
    /// For people; at most 64 bytes, no control characters.
    pub library_release_tag: String,
}

/// A segment's tables, collected before its vectors are written.
pub struct SegmentBuilder {
    spec: SegmentSpec,
    codec: Codec,
    /// The format written; the codec's default when not set.
    format_version: Option<u32>,
    /// Written vectorless, naming the index that holds the vectors.
    vectorless: Option<super::format::IvfBinding>,
    books: Vec<BookEntry>,
    book_hashes: Vec<u64>,
    has_book_hashes: bool,
    names: Vec<u8>,
    keys: Vec<[u8; 16]>,
    hints: Vec<u32>,
    /// One per slot; SLOT_WINDOWS is written only when one of them is not 0.
    windows: Vec<u8>,
    occurrences: Vec<[u8; 44]>,
    occurrence_slots: Vec<u64>,
    extras: Vec<(u32, u32)>,
    foreign: Vec<([u8; 16], u32, u32)>,
    tombstones: Vec<[u8; 16]>,
}

/// What [`VectorSink::finish`] wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenSegment {
    pub path: PathBuf,
    pub size: u64,
    /// SHA-256 of the whole file.
    pub sha256: [u8; 32],
    /// The deterministic id the file is installed under: [`segment_id`] for a release, and a
    /// digest of everything the file holds for a segment compacted on a device.
    pub segment_id: [u8; 16],
    pub spec: SegmentSpec,
    pub counts: PackageCounts,
    /// Components the codec clipped, over every vector pushed as floats.
    pub clipped_components: u64,
}

impl SegmentBuilder {
    pub fn new(spec: SegmentSpec, codec: Codec) -> Self {
        Self {
            spec,
            codec,
            format_version: None,
            vectorless: None,
            books: Vec::new(),
            book_hashes: Vec::new(),
            has_book_hashes: false,
            names: Vec::new(),
            keys: Vec::new(),
            hints: Vec::new(),
            windows: Vec::new(),
            occurrences: Vec::new(),
            occurrence_slots: Vec::new(),
            extras: Vec::new(),
            foreign: Vec::new(),
            tombstones: Vec::new(),
        }
    }

    /// Add the next book, in strictly increasing byte order of names.
    ///
    /// * `primary` — `(key, hint)` for each record whose vector this segment ships, in the
    ///   order their slots are to be numbered: the next `primary.len()` slots are this
    ///   book's, which is what makes a book filter a range.
    /// * `extras` — `(hint, slot)` for each further record of a key this segment ships, at
    ///   a slot of this book or an earlier one.
    /// * `foreign` — `(key, hint)` for each record whose vector an older segment ships.
    ///
    /// Extras and foreign records are stored sorted by hint. A book with no record at all
    /// is not stored.
    ///
    /// Returns the book's first slot.
    pub fn add_book(
        &mut self,
        name: &str,
        primary: &[(ChunkKey, u32)],
        extras: &[(u32, u32)],
        foreign: &[(ChunkKey, u32)],
    ) -> io::Result<u32> {
        self.add_book_windowed(name, primary, &[], extras, foreign)
    }

    /// [`Self::add_book`], with each primary record's window — one per record, or none for
    /// all 0 — in SLOT_WINDOWS.
    pub fn add_book_windowed(
        &mut self,
        name: &str,
        primary: &[(ChunkKey, u32)],
        windows: &[u8],
        extras: &[(u32, u32)],
        foreign: &[(ChunkKey, u32)],
    ) -> io::Result<u32> {
        self.add_book_windowed_hashed(name, primary, windows, extras, foreign, None)
    }

    /// The same book records with an optional full source-text hash. Some(0) records an
    /// unknown hash explicitly; metadata-only books are retained when a hash is supplied.
    #[allow(clippy::too_many_arguments)]
    pub fn add_book_windowed_hashed(
        &mut self,
        name: &str,
        primary: &[(ChunkKey, u32)],
        windows: &[u8],
        extras: &[(u32, u32)],
        foreign: &[(ChunkKey, u32)],
        source_hash: Option<u64>,
    ) -> io::Result<u32> {
        if !windows.is_empty() && windows.len() != primary.len() {
            return Err(invalid(format!(
                "book {name:?} has {} primary record(s) and {} window(s)",
                primary.len(),
                windows.len()
            )));
        }
        let first_slot = self.keys.len() as u32;
        if primary.is_empty() && extras.is_empty() && foreign.is_empty() && source_hash.is_none() {
            return Ok(first_slot);
        }
        if name.is_empty() || name.len() > u16::MAX as usize {
            return Err(invalid(format!(
                "a book name is 1 to 65535 bytes, and {name:?} is {}",
                name.len()
            )));
        }
        if let Some(last) = self.books.last() {
            let previous = &self.names[last.name_off as usize..][..last.name_len as usize];
            if name.as_bytes() <= previous {
                return Err(invalid(format!(
                    "books are added in increasing byte order, and {name:?} follows {:?}",
                    String::from_utf8_lossy(previous)
                )));
            }
        }
        let hint_too_large = |hint: u32| hint > HINT_MASK;
        if primary.iter().any(|(_, hint)| hint_too_large(*hint))
            || extras.iter().any(|(hint, _)| hint_too_large(*hint))
            || foreign.iter().any(|(_, hint)| hint_too_large(*hint))
        {
            return Err(invalid(format!(
                "a hint of book {name:?} is past {HINT_MASK}, which bit 31 of a slot's hint \
                 cannot share"
            )));
        }
        let total = |count: usize| u32::try_from(count).map_err(|_| invalid("too many records"));
        let name_off = total(self.names.len())?;
        let entry = BookEntry {
            name_off,
            name_len: name.len() as u16,
            flags: 0,
            slot_start: first_slot,
            slot_count: total(primary.len())?,
            extra_start: total(self.extras.len())?,
            extra_count: total(extras.len())?,
            foreign_start: total(self.foreign.len())?,
            foreign_count: total(foreign.len())?,
        };
        total(self.keys.len() + primary.len())?;
        total(self.extras.len() + extras.len())?;
        total(self.foreign.len() + foreign.len())?;
        total(self.names.len() + name.len())?;

        self.names.extend_from_slice(name.as_bytes());
        for (key, hint) in primary {
            self.keys.push(key.0);
            self.hints.push(*hint);
        }
        if windows.is_empty() {
            self.windows.resize(self.keys.len(), 0);
        } else {
            self.windows.extend_from_slice(windows);
        }
        let mut sorted: Vec<(u32, u32)> = extras.to_vec();
        sorted.sort_unstable();
        self.extras
            .extend(sorted.into_iter().map(|(hint, slot)| (slot, hint)));
        let mut sorted: Vec<(u32, [u8; 16])> = foreign.iter().map(|(k, h)| (*h, k.0)).collect();
        sorted.sort_unstable();
        let book = self.books.len() as u32;
        self.foreign
            .extend(sorted.into_iter().map(|(hint, key)| (key, book, hint)));
        self.books.push(entry);
        self.book_hashes.push(source_hash.unwrap_or(0));
        self.has_book_hashes |= source_hash.is_some();
        Ok(first_slot)
    }

    /// Add this book's complete snapshots for the keys whose locations changed.
    /// Call after adding the book's vector records. Keys are sorted at write time.
    pub fn add_occurrences(
        &mut self,
        name: &str,
        occurrences: &[super::occurrence::Occurrence],
    ) -> io::Result<()> {
        if occurrences.is_empty() {
            return Ok(());
        }
        let book = self
            .books
            .len()
            .checked_sub(1)
            .ok_or_else(|| invalid("occurrences need a book"))?;
        let entry = &self.books[book];
        if &self.names[entry.name_off as usize..][..entry.name_len as usize] != name.as_bytes() {
            return Err(invalid("occurrences must follow their book"));
        }
        let mut referenced = std::collections::HashMap::new();
        for slot in entry.slot_start..entry.slot_start + entry.slot_count {
            referenced.insert(self.keys[slot as usize], Some(slot));
        }
        for (slot, _) in &self.extras[entry.extra_start as usize..][..entry.extra_count as usize] {
            referenced.insert(self.keys[*slot as usize], Some(*slot));
        }
        for (key, _, _) in
            &self.foreign[entry.foreign_start as usize..][..entry.foreign_count as usize]
        {
            referenced.entry(*key).or_insert(None);
        }
        self.occurrence_slots
            .resize(self.keys.len().div_ceil(64), 0);
        for record in occurrences {
            let Some(slot) = referenced.get(&record.key.0) else {
                return Err(invalid("an occurrence needs a vector record in its book"));
            };
            if record.is_alias() {
                continue;
            }
            if let Some(slot) = slot {
                let slot = *slot as usize;
                let (word, bit) = (slot / 64, slot % 64);
                self.windows[slot] = if self.occurrence_slots[word] & (1u64 << bit) != 0 {
                    self.windows[slot].min(record.window)
                } else {
                    record.window
                };
                self.occurrence_slots[word] |= 1u64 << bit;
            }
        }
        self.occurrences.extend(occurrences.iter().map(|record| {
            let mut record = *record;
            record.book = book as u32;
            record.to_bytes()
        }));
        Ok(())
    }

    /// The keys a delta tells the set to forget. Sorted and deduplicated here.
    pub fn set_tombstones(&mut self, mut keys: Vec<ChunkKey>) {
        keys.sort_unstable();
        keys.dedup();
        self.tombstones = keys.into_iter().map(|key| key.0).collect();
    }

    /// A later book may provide a less penalized occurrence of an existing slot.
    pub fn minimize_slot_window(&mut self, slot: u32, window: u8) {
        self.windows[slot as usize] = self.windows[slot as usize].min(window);
    }

    /// Write segment format `version` — 2, or 3 for 8-byte keys — instead of the codec's
    /// [default](default_format_version).
    pub fn set_format_version(&mut self, version: u32) -> io::Result<()> {
        if !READABLE_FORMATS.contains(&version) {
            return Err(invalid(format!(
                "segment format {version} is not one this build writes"
            )));
        }
        self.format_version = Some(version);
        Ok(())
    }

    /// Write the segment vectorless (`docs/ARTIFACT_CONTRACT.md` §3.7): no VECTORS, no
    /// VECTOR_SCALES, and `binding` naming the index whose codes are its vectors. Its sink
    /// takes no vector. For a compaction of vectorless segments, whose index is carried
    /// over.
    pub fn set_vectorless(&mut self, binding: super::format::IvfBinding) -> io::Result<()> {
        if !self.codec.ranks_are_cosines() {
            return Err(invalid(format!(
                "codec {} ranks by its own integer scale, which an IVF index's cosines do not \
                 compare with",
                self.codec.name()
            )));
        }
        self.vectorless = Some(binding);
        Ok(())
    }

    /// Slots assigned so far.
    pub fn slot_count(&self) -> u32 {
        self.keys.len() as u32
    }

    pub fn codec(&self) -> &Codec {
        &self.codec
    }

    /// Encode the vectors with `codec` instead, of the same width, under the identity whose
    /// digest is `identity_digest` — the codec is part of it: for a codec calibrated on the
    /// vectors themselves, which are read after the tables are collected.
    pub fn set_codec(&mut self, codec: Codec, identity_digest: [u8; 32]) -> io::Result<()> {
        if codec.dim() != self.codec.dim() {
            return Err(invalid(format!(
                "the segment's vectors are {} wide, and the codec's {}",
                self.codec.dim(),
                codec.dim()
            )));
        }
        self.codec = codec;
        self.spec.identity_digest = identity_digest;
        Ok(())
    }

    /// Lay the file out at `path`, which must not exist, write every table, and return the
    /// sink the vectors go through.
    pub fn write(mut self, path: &Path) -> io::Result<VectorSink> {
        validate_release_tag(&self.spec.library_release_tag)
            .map_err(|error| invalid(error.to_string()))?;
        let slot_count = self.keys.len() as u32;
        if let Some((slot, _)) = self.extras.iter().find(|(slot, _)| *slot >= slot_count) {
            return Err(invalid(format!(
                "an extra record names slot {slot}, and the segment has {slot_count}"
            )));
        }
        let format_version = self
            .format_version
            .unwrap_or_else(|| default_format_version(&self.codec));
        let key_len = key_len(format_version);
        let has_foreign = !self.foreign.is_empty();
        let has_tombstones = !self.tombstones.is_empty();
        if self.spec.kind != PackageKind::Delta && (has_foreign || has_tombstones) {
            return Err(invalid(format!(
                "a {} carries no foreign records and no tombstones",
                self.spec.kind
            )));
        }

        // The tables, as bytes.
        let mut hints = self.hints;
        for (slot, _) in &self.extras {
            hints[*slot as usize] |= HAS_EXTRAS;
        }
        let mut by_slot: Vec<u32> = (0..self.extras.len() as u32).collect();
        // Within one slot, extras are in book order already, because they were appended
        // book by book; the index breaks the tie the same way.
        by_slot.sort_unstable_by_key(|index| (self.extras[*index as usize].0, *index));

        let mut books = Vec::with_capacity(self.books.len() * 40);
        for book in &self.books {
            book.encode(&mut books);
        }
        let mut extras = Vec::with_capacity(self.extras.len() * EXTRA_LEN);
        for (slot, hint) in &self.extras {
            extras.extend_from_slice(&slot.to_le_bytes());
            extras.extend_from_slice(&hint.to_le_bytes());
        }
        let mut extras_by_slot = Vec::with_capacity(by_slot.len() * 4);
        for index in &by_slot {
            extras_by_slot.extend_from_slice(&index.to_le_bytes());
        }
        let mut foreign = Vec::with_capacity(self.foreign.len() * foreign_len(format_version));
        for (key, book, hint) in &self.foreign {
            foreign.extend_from_slice(&key[..key_len]);
            foreign.extend_from_slice(&book.to_le_bytes());
            foreign.extend_from_slice(&hint.to_le_bytes());
        }
        // Sorted keys stay sorted cut to their prefix; two that share one become one.
        let mut narrow: Vec<&[u8]> = self.tombstones.iter().map(|key| &key[..key_len]).collect();
        narrow.dedup();
        let tombstone_count = narrow.len();
        let tombstones: Vec<u8> = narrow.concat();
        let hint_bytes: Vec<u8> = hints.iter().flat_map(|hint| hint.to_le_bytes()).collect();
        let key_bytes: Vec<u8> = self
            .keys
            .iter()
            .flat_map(|key| &key[..key_len])
            .copied()
            .collect();

        let vectorless = self.vectorless.map(|binding| binding.encode());
        let has_vectors = vectorless.is_none();
        let has_scales = self.codec.has_vector_scales() && has_vectors;
        let vector_bytes = self.codec.bytes_per_vector() as u64;
        let vectors_len = if has_vectors {
            u64::from(slot_count) * vector_bytes
        } else {
            0
        };
        let scales_len = if has_scales {
            u64::from(slot_count) * 4
        } else {
            0
        };
        // Left out when every slot is a line's first window: such a segment's bytes do not
        // depend on windows at all.
        let window_bytes = self
            .windows
            .iter()
            .any(|window| *window != 0)
            .then_some(self.windows);
        let windows_len = window_bytes.as_ref().map_or(0, |bytes| bytes.len() as u64);
        self.occurrences
            .sort_unstable_by_key(|row| super::occurrence::Occurrence::decode(row));
        // Identical parent lines are recovered through the anchor index. Keep only
        // their first hint; distinct parents and window roles remain separate.
        let mut current = None;
        let mut parents = std::collections::HashSet::new();
        self.occurrences.retain(|bytes| {
            let record = super::occurrence::Occurrence::decode(bytes);
            let group = (record.key, record.book);
            if current != Some(group) {
                current = Some(group);
                parents.clear();
            }
            parents.insert((record.anchor, record.window))
        });
        let mut occurrence_bytes =
            Vec::with_capacity(self.occurrences.len() * occurrence_len(format_version));
        for row in &self.occurrences {
            let row = super::occurrence::Occurrence::decode(row);
            if row.is_alias() && key_len == 16 {
                return Err(invalid("an alias occurrence needs segment format 3"));
            }
            row.encode_with(key_len, &mut occurrence_bytes);
        }
        let occurrence_count = self.occurrences.len() as u64;
        let occurrences_len = occurrence_bytes.len() as u64;
        let book_hash_bytes: Vec<u8> = if self.has_book_hashes {
            self.book_hashes
                .iter()
                .flat_map(|hash| hash.to_le_bytes())
                .collect()
        } else {
            Vec::new()
        };
        let book_hashes_len = book_hash_bytes.len() as u64;
        let blocks = |len: u64| len.div_ceil(BLOCK_SIZE as u64);
        let crc_count = blocks(hint_bytes.len() as u64)
            + blocks(key_bytes.len() as u64)
            + blocks(vectors_len)
            + blocks(scales_len)
            + blocks(windows_len)
            + blocks(occurrences_len)
            + blocks(book_hashes_len);

        // The layout: small metadata first, vectors last.
        let fixed = |kind: SectionKind| {
            kind.fixed_elem_size(format_version)
                .expect("a fixed-size section")
        };
        let mut plan: Vec<(SectionKind, u32, u64, u64, bool)> = vec![
            (
                SectionKind::Books,
                fixed(SectionKind::Books),
                books.len() as u64,
                self.books.len() as u64,
                false,
            ),
            (
                SectionKind::BookNames,
                1,
                self.names.len() as u64,
                self.names.len() as u64,
                false,
            ),
            (
                SectionKind::CodecParams,
                1,
                self.codec.params().len() as u64,
                self.codec.params().len() as u64,
                false,
            ),
            (
                SectionKind::Extras,
                fixed(SectionKind::Extras),
                extras.len() as u64,
                self.extras.len() as u64,
                false,
            ),
            (
                SectionKind::ExtrasBySlot,
                4,
                extras_by_slot.len() as u64,
                by_slot.len() as u64,
                false,
            ),
            (
                SectionKind::Foreign,
                fixed(SectionKind::Foreign),
                foreign.len() as u64,
                self.foreign.len() as u64,
                false,
            ),
            (
                SectionKind::Tombstones,
                key_len as u32,
                tombstones.len() as u64,
                tombstone_count as u64,
                false,
            ),
            (SectionKind::BlockCrcs, 4, crc_count * 4, crc_count, false),
            (
                SectionKind::SlotHints,
                4,
                hint_bytes.len() as u64,
                u64::from(slot_count),
                true,
            ),
            (
                SectionKind::SlotKeys,
                key_len as u32,
                key_bytes.len() as u64,
                u64::from(slot_count),
                true,
            ),
        ];
        if has_vectors {
            plan.push((
                SectionKind::Vectors,
                vector_bytes as u32,
                vectors_len,
                u64::from(slot_count),
                true,
            ));
        }
        // A codec with a scale per vector keeps them apart from the codes, after them, so
        // the rows of VECTORS stay `dim` bytes and aligned.
        if has_scales {
            plan.push((
                SectionKind::VectorScales,
                4,
                scales_len,
                u64::from(slot_count),
                true,
            ));
        }
        if window_bytes.is_some() {
            plan.push((
                SectionKind::SlotWindows,
                1,
                windows_len,
                u64::from(slot_count),
                true,
            ));
        }
        if occurrence_count > 0 {
            plan.push((
                SectionKind::Occurrences,
                fixed(SectionKind::Occurrences),
                occurrences_len,
                occurrence_count,
                true,
            ));
        }
        if self.has_book_hashes {
            plan.push((
                SectionKind::BookHashes,
                8,
                book_hashes_len,
                self.books.len() as u64,
                true,
            ));
        }
        if let Some(binding) = &vectorless {
            plan.push((
                SectionKind::IvfBinding,
                binding.len() as u32,
                binding.len() as u64,
                1,
                false,
            ));
        }
        let mut offset = HEADER_LEN as u64;
        let mut sections = Vec::with_capacity(plan.len());
        for (kind, elem_size, length, elem_count, blocksummed) in plan {
            let align = if kind == SectionKind::Vectors {
                VECTORS_ALIGN
            } else {
                SECTION_ALIGN
            };
            offset = align_up(offset, align);
            sections.push(DirectoryEntry {
                kind: kind.code(),
                flags: SECTION_CRITICAL | if blocksummed { SECTION_BLOCKSUMMED } else { 0 },
                elem_size,
                offset,
                length,
                elem_count,
                crc32: 0,
            });
            offset += length;
        }

        // A release's id is the one releases have always been published under. A compacted
        // segment's is a digest of everything else it holds, known once the last vector is:
        // see `finish`, and the section digests gathered for it below.
        let compacted = self.spec.kind == PackageKind::Compacted;
        let segment_id = if compacted {
            [0; 16]
        } else {
            segment_id(
                &self.spec.identity_digest,
                self.spec.kind,
                self.spec.from_library_version,
                self.spec.to_library_version,
                &Sha256::digest(&key_bytes).into(),
            )
        };
        let mut flags = Header::kind_flag(self.spec.kind);
        if has_foreign {
            flags |= FLAG_HAS_FOREIGN;
        }
        if has_tombstones {
            flags |= FLAG_HAS_TOMBSTONES;
        }
        if !has_vectors {
            flags |= super::format::FLAG_VECTORLESS;
        }
        let header = Header {
            format_version,
            flags,
            dim: self.codec.dim() as u16,
            codec_id: self.codec.id(),
            block_size: BLOCK_SIZE as u32,
            segment_id,
            identity_digest: self.spec.identity_digest,
            codec_params_sha256: self.codec.params_sha256(),
            slot_count: u64::from(slot_count),
            extra_count: self.extras.len() as u64,
            foreign_count: self.foreign.len() as u64,
            tombstone_count: tombstone_count as u64,
            book_count: self.books.len() as u32,
            from_library_version: self.spec.from_library_version,
            to_library_version: self.spec.to_library_version,
            library_release_tag: self.spec.library_release_tag.clone(),
            sections,
        };

        let file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(path)?;
        let mut out = Positioned {
            file: BufWriter::with_capacity(4 << 20, file),
            at: 0,
        };
        // The header is written last, once every CRC is known; until then, zeros.
        out.write_all(&[0u8; HEADER_LEN])?;
        let contents: [&[u8]; 7] = [
            &books,
            &self.names,
            self.codec.params(),
            &extras,
            &extras_by_slot,
            &foreign,
            &tombstones,
        ];
        let mut header = header;
        // For a compacted segment's id, every section's SHA-256: the block CRCs', the
        // vectors' and their scales' once they are known.
        let mut section_sha256 = compacted.then(|| vec![[0u8; 32]; header.sections.len()]);
        for (index, bytes) in contents.into_iter().enumerate() {
            out.pad_to(header.sections[index].offset)?;
            out.write_all(bytes)?;
            header.sections[index].crc32 = crc32fast::hash(bytes);
            if let Some(digests) = &mut section_sha256 {
                digests[index] = Sha256::digest(bytes).into();
            }
        }
        if let Some(digests) = &mut section_sha256 {
            digests[8] = Sha256::digest(&hint_bytes).into();
            digests[9] = Sha256::digest(&key_bytes).into();
        }
        // The block checksums of HINTS and KEYS are known now; those of VECTORS when the
        // last vector arrives.
        let mut block_crcs = Vec::with_capacity(crc_count as usize);
        block_crcs.extend(hint_bytes.chunks(BLOCK_SIZE).map(crc32fast::hash));
        block_crcs.extend(key_bytes.chunks(BLOCK_SIZE).map(crc32fast::hash));
        let crc_entry = 7;
        out.pad_to(header.sections[crc_entry].offset)?;
        out.write_all(&vec![0u8; header.sections[crc_entry].length as usize])?;
        out.pad_to(header.sections[8].offset)?;
        out.write_all(&hint_bytes)?;
        out.pad_to(header.sections[9].offset)?;
        out.write_all(&key_bytes)?;
        if has_vectors {
            out.pad_to(header.sections[10].offset)?;
        }

        let counts = PackageCounts {
            books: header.book_count,
            slots: header.slot_count,
            extras: header.extra_count,
            foreign: header.foreign_count,
            tombstones: header.tombstone_count,
        };
        Ok(VectorSink {
            out,
            path: path.to_path_buf(),
            header,
            spec: self.spec,
            codec: self.codec,
            counts,
            expected: if has_vectors {
                u64::from(slot_count)
            } else {
                0
            },
            written: 0,
            block: crc32fast::Hasher::new(),
            in_block: 0,
            block_crcs,
            vectors_sha256: (compacted && has_vectors).then(Sha256::new),
            section_sha256,
            scratch: Vec::new(),
            scales: has_scales.then(|| Vec::with_capacity(scales_len as usize)),
            windows: window_bytes,
            occurrences: occurrence_bytes,
            book_hashes: book_hash_bytes,
            binding: vectorless,
            clipped: 0,
        })
    }
}

/// The vectors' end of a segment being written. Take them in slot order, then
/// [`Self::finish`].
pub struct VectorSink {
    out: Positioned,
    path: PathBuf,
    header: Header,
    spec: SegmentSpec,
    codec: Codec,
    counts: PackageCounts,
    expected: u64,
    written: u64,
    block: crc32fast::Hasher,
    in_block: usize,
    block_crcs: Vec<u32>,
    /// For a compacted segment's id: every section's SHA-256 in directory order, and the
    /// vectors' as they arrive.
    section_sha256: Option<Vec<[u8; 32]>>,
    vectors_sha256: Option<Sha256>,
    scratch: Vec<u8>,
    /// VECTOR_SCALES, for a codec with a scale per vector: written after the last vector.
    scales: Option<Vec<u8>>,
    /// SLOT_WINDOWS, when the segment has it: written after the scales.
    windows: Option<Vec<u8>>,
    /// OCCURRENCES, at the format's key width.
    occurrences: Vec<u8>,
    book_hashes: Vec<u8>,
    /// IVF_BINDING, for a vectorless segment.
    binding: Option<[u8; super::format::IVF_BINDING_LEN]>,
    clipped: u64,
}

impl VectorSink {
    /// The next slot's vector, already encoded in a codec with no scale per vector.
    pub fn push(&mut self, encoded: &[u8]) -> io::Result<()> {
        self.push_encoded(encoded, None)
    }

    /// The next slot's vector, already encoded, with its own scale for a codec that has
    /// one per vector — `None` for any other.
    pub fn push_encoded(&mut self, encoded: &[u8], scale: Option<f32>) -> io::Result<()> {
        match (&self.scales, scale) {
            (Some(_), Some(scale)) if scale.is_finite() && scale >= 0.0 => {}
            (Some(_), _) => {
                return Err(invalid(format!(
                    "codec {} needs each vector's scale, finite and not negative",
                    self.codec.name()
                )))
            }
            (None, Some(_)) => {
                return Err(invalid(format!(
                    "codec {} has no scale per vector",
                    self.codec.name()
                )))
            }
            (None, None) => {}
        }
        if encoded.len() != self.codec.bytes_per_vector() {
            return Err(invalid(format!(
                "a vector of this codec is {} bytes, and this one is {}",
                self.codec.bytes_per_vector(),
                encoded.len()
            )));
        }
        if self.written == self.expected {
            return Err(invalid(format!(
                "the segment has {} slot(s), and every one has its vector",
                self.expected
            )));
        }
        self.out.write_all(encoded)?;
        if let Some(hasher) = &mut self.vectors_sha256 {
            hasher.update(encoded);
        }
        if let (Some(scales), Some(scale)) = (&mut self.scales, scale) {
            scales.extend_from_slice(&scale.to_le_bytes());
        }
        let mut rest = encoded;
        while !rest.is_empty() {
            let take = rest.len().min(BLOCK_SIZE - self.in_block);
            self.block.update(&rest[..take]);
            self.in_block += take;
            rest = &rest[take..];
            if self.in_block == BLOCK_SIZE {
                let full = std::mem::replace(&mut self.block, crc32fast::Hasher::new());
                self.block_crcs.push(full.finalize());
                self.in_block = 0;
            }
        }
        self.written += 1;
        Ok(())
    }

    /// The next slot's vector, as floats: encoded here, clipped components counted.
    pub fn push_f32(&mut self, vector: &[f32]) -> io::Result<()> {
        if vector.len() != self.codec.dim() {
            return Err(invalid(format!(
                "a vector of this segment has {} components, and this one has {}",
                self.codec.dim(),
                vector.len()
            )));
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.resize(self.codec.bytes_per_vector(), 0);
        let encoded = self.codec.encode(vector, &mut scratch);
        self.clipped += encoded.clipped as u64;
        let pushed = self.push_encoded(&scratch, encoded.scale);
        self.scratch = scratch;
        pushed
    }

    /// Vectors pushed so far.
    pub fn written(&self) -> u64 {
        self.written
    }

    pub fn codec(&self) -> &Codec {
        &self.codec
    }

    /// Write the block checksums and the header, flush the file to disk, and read it back
    /// once for its SHA-256.
    pub fn finish(mut self) -> io::Result<WrittenSegment> {
        if self.written != self.expected {
            return Err(invalid(format!(
                "the segment has {} slot(s), and {} vector(s) arrived",
                self.expected, self.written
            )));
        }
        if self.in_block > 0 {
            self.block_crcs.push(self.block.clone().finalize());
        }
        if let Some(scales) = self.scales.take() {
            let entry = self
                .header
                .sections
                .iter()
                .position(|entry| entry.kind == SectionKind::VectorScales.code())
                .expect("a codec with scales lays out their section");
            self.out.pad_to(self.header.sections[entry].offset)?;
            self.out.write_all(&scales)?;
            self.block_crcs
                .extend(scales.chunks(BLOCK_SIZE).map(crc32fast::hash));
            if let Some(digests) = &mut self.section_sha256 {
                digests[entry] = Sha256::digest(&scales).into();
            }
        }
        if let Some(windows) = self.windows.take() {
            let entry = self
                .header
                .sections
                .iter()
                .position(|entry| entry.kind == SectionKind::SlotWindows.code())
                .expect("windows lay out their section");
            self.out.pad_to(self.header.sections[entry].offset)?;
            self.out.write_all(&windows)?;
            self.block_crcs
                .extend(windows.chunks(BLOCK_SIZE).map(crc32fast::hash));
            if let Some(digests) = &mut self.section_sha256 {
                digests[entry] = Sha256::digest(&windows).into();
            }
        }
        if !self.occurrences.is_empty() {
            let entry = self
                .header
                .sections
                .iter()
                .position(|entry| entry.kind == SectionKind::Occurrences.code())
                .expect("occurrences section");
            self.out.pad_to(self.header.sections[entry].offset)?;
            self.out.write_all(&self.occurrences)?;
            self.block_crcs
                .extend(self.occurrences.chunks(BLOCK_SIZE).map(crc32fast::hash));
            if let Some(digests) = &mut self.section_sha256 {
                digests[entry] = Sha256::digest(&self.occurrences).into();
            }
        }
        if let Some(entry) = self
            .header
            .sections
            .iter()
            .position(|entry| entry.kind == SectionKind::BookHashes.code())
        {
            self.out.pad_to(self.header.sections[entry].offset)?;
            self.out.write_all(&self.book_hashes)?;
            self.block_crcs
                .extend(self.book_hashes.chunks(BLOCK_SIZE).map(crc32fast::hash));
            if let Some(digests) = &mut self.section_sha256 {
                digests[entry] = Sha256::digest(&self.book_hashes).into();
            }
        }
        if let Some(binding) = self.binding {
            let entry = self
                .header
                .sections
                .iter()
                .position(|entry| entry.kind == SectionKind::IvfBinding.code())
                .expect("a vectorless segment lays out its binding");
            self.out.pad_to(self.header.sections[entry].offset)?;
            self.out.write_all(&binding)?;
            self.header.sections[entry].crc32 = crc32fast::hash(&binding);
            if let Some(digests) = &mut self.section_sha256 {
                digests[entry] = Sha256::digest(binding).into();
            }
        }
        let crc_bytes: Vec<u8> = self
            .block_crcs
            .iter()
            .flat_map(|crc| crc.to_le_bytes())
            .collect();
        let crc_entry = &mut self.header.sections[7];
        if crc_bytes.len() as u64 != crc_entry.length {
            return Err(invalid("the block checksums do not fill their section"));
        }
        crc_entry.crc32 = crc32fast::hash(&crc_bytes);
        let crc_offset = crc_entry.offset;
        if let Some(mut digests) = self.section_sha256.take() {
            digests[7] = Sha256::digest(&crc_bytes).into();
            if let Some(vectors) = self.vectors_sha256.take() {
                digests[10] = vectors.finalize().into();
            }
            self.header.segment_id = compacted_segment_id(&self.header, &digests);
        }

        let mut file = self
            .out
            .file
            .into_inner()
            .map_err(|error| error.into_error())?;
        file.seek(SeekFrom::Start(crc_offset))?;
        file.write_all(&crc_bytes)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&self.header.encode())?;
        file.sync_all()?;
        let (size, sha256) = digest_from_start(&mut file)?;
        Ok(WrittenSegment {
            path: self.path,
            size,
            sha256,
            segment_id: self.header.segment_id,
            spec: self.spec,
            counts: self.counts,
            clipped_components: self.clipped,
        })
    }
}

/// The file's length and SHA-256, read back from its start: the bytes on disk, not the
/// ones meant.
fn digest_from_start(file: &mut File) -> io::Result<(u64, [u8; 32])> {
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut size = 0u64;
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        size += read as u64;
    }
    Ok((size, hasher.finalize().into()))
}

/// The id a release — a base or a delta — is installed under: SHA-256 over
/// `"oxv-segment-id"`, the identity digest, the kind, the two library versions and the
/// SHA-256 of its keys, cut to 16 bytes. Deterministic, so the same segment built twice is
/// the same file name, and a segment applied twice is one segment.
///
/// It is what every published release carries, and stays as it is. It does not cover the
/// hints or the vectors: two releases of one identity, kind, versions and keys but other
/// bytes share it, so such a release is published once (`docs/ARTIFACT_CONTRACT.md` §2.4),
/// and an install never puts one in place of the other while a generation that opens serves
/// the installed bytes (`segment_set::files::place_segment`).
pub fn segment_id(
    identity_digest: &[u8; 32],
    kind: PackageKind,
    from_library_version: u32,
    to_library_version: u32,
    keys_sha256: &[u8; 32],
) -> [u8; 16] {
    let mut hasher = Sha256::new();
    hasher.update(b"oxv-segment-id");
    hasher.update(identity_digest);
    hasher.update([Header::kind_flag(kind) as u8]);
    hasher.update(from_library_version.to_le_bytes());
    hasher.update(to_library_version.to_le_bytes());
    hasher.update(keys_sha256);
    let digest = hasher.finalize();
    digest[..16].try_into().expect("16 bytes")
}

/// The id a segment compacted on a device is installed under — never published, so free
/// of what releases carry: the first 16 bytes of SHA-256 over
/// `"oxv-compacted-segment-id\n"`, the header's CRC-covered bytes (0..4088) with the id
/// itself zeroed, and the SHA-256 of every section in directory order.
///
/// Everything the file holds goes into it but the id, the header's CRC and the zeros between
/// sections: the identity, the versions and the release tag, the directory with every
/// section's place and CRC, every section's bytes. So the same compaction done twice has one
/// id, and two that differ anywhere — a hint re-anchored on another live line — have two,
/// and one never takes the other's file. `section_sha256` holds a digest per entry of
/// `header.sections`.
pub(crate) fn compacted_segment_id(header: &Header, section_sha256: &[[u8; 32]]) -> [u8; 16] {
    debug_assert_eq!(header.sections.len(), section_sha256.len());
    let mut unnamed = header.clone();
    unnamed.segment_id = [0; 16];
    let mut hasher = Sha256::new();
    hasher.update(b"oxv-compacted-segment-id\n");
    hasher.update(&unnamed.encode()[..HEADER_CRC_OFFSET]);
    for digest in section_sha256 {
        hasher.update(digest);
    }
    let digest = hasher.finalize();
    digest[..16].try_into().expect("16 bytes")
}

/// The id a vectorless segment is installed under: the first 16 bytes of SHA-256 over
/// `"oxv-vectorless-segment-id\n"`, the full segment's id and the SHA-256 of the index file
/// that holds its vectors. Deterministic, and another index of the same segment — another
/// training, another range — is another vectorless segment.
pub fn vectorless_segment_id(source_segment_id: &[u8; 16], index_sha256: &[u8; 32]) -> [u8; 16] {
    let mut hasher = Sha256::new();
    hasher.update(b"oxv-vectorless-segment-id\n");
    hasher.update(source_segment_id);
    hasher.update(index_sha256);
    let digest = hasher.finalize();
    digest[..16].try_into().expect("16 bytes")
}

/// Write `source` again at `path`, which must not exist, without its vectors: every section
/// but VECTORS and VECTOR_SCALES, byte for byte, an IVF_BINDING naming the index that
/// holds them, the block CRCs of what is left, the vectorless flag and the id
/// [`vectorless_segment_id`] gives. `binding.source_segment_id` is set to `source`'s. A
/// file it fails to finish is removed.
///
/// The block-summed sections copied are checked against `source`'s block CRCs as they are
/// read, so damage in them is refused rather than checksummed afresh.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidInput`] for a source already vectorless, a codec whose ranks are
/// not cosines (see [`Codec::ranks_are_cosines`]) or a block that does not match its CRC;
/// any I/O error writing.
pub fn strip_vectors(
    source: &super::reader::Segment,
    mut binding: super::format::IvfBinding,
    path: &Path,
) -> io::Result<WrittenSegment> {
    use super::format::{FLAG_VECTORLESS, IVF_BINDING_LEN};
    if !source.has_vectors() {
        return Err(invalid(format!(
            "{} is vectorless already",
            source.path().display()
        )));
    }
    if !source.codec().ranks_are_cosines() {
        return Err(invalid(format!(
            "codec {} ranks by its own integer scale, which an IVF index's cosines do not \
             compare with",
            source.codec().name()
        )));
    }
    binding.source_segment_id = source.segment_id();
    let bytes = source.file_bytes();
    let header = source.header();
    let section_bytes = |entry: &DirectoryEntry| {
        &bytes[entry.offset as usize..(entry.offset + entry.length) as usize]
    };
    let dropped = |entry: &DirectoryEntry| {
        entry.kind == SectionKind::Vectors.code() || entry.kind == SectionKind::VectorScales.code()
    };

    // The source's block CRCs, section by section, to check what is copied.
    let source_crcs: Vec<u32> = header
        .sections
        .iter()
        .find(|entry| entry.kind == SectionKind::BlockCrcs.code())
        .map(|entry| {
            section_bytes(entry)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect()
        })
        .unwrap_or_default();
    let mut next_crc = 0usize;
    let mut block_crcs = Vec::new();
    for entry in header
        .sections
        .iter()
        .filter(|entry| entry.is_blocksummed())
    {
        let count = entry.block_count() as usize;
        let declared = source_crcs
            .get(next_crc..next_crc + count)
            .ok_or_else(|| invalid("the source's block CRCs do not cover its sections"))?;
        next_crc += count;
        if dropped(entry) {
            continue;
        }
        for (block, (data, expected)) in section_bytes(entry)
            .chunks(BLOCK_SIZE)
            .zip(declared)
            .enumerate()
        {
            let actual = crc32fast::hash(data);
            if actual != *expected {
                return Err(invalid(format!(
                    "block {block} of section {:#06x} of {} hashes to CRC {actual:08x}, and \
                     the segment declares {expected:08x}",
                    entry.kind,
                    source.path().display()
                )));
            }
            block_crcs.push(actual);
        }
    }
    let crc_bytes: Vec<u8> = block_crcs
        .iter()
        .flat_map(|crc| crc.to_le_bytes())
        .collect();
    let binding_bytes: [u8; IVF_BINDING_LEN] = binding.encode();

    // The directory: the source's order, the vectors left out, the binding before the
    // block CRCs, every section packed on a cache line.
    let mut sections = Vec::with_capacity(header.sections.len());
    let mut contents: Vec<&[u8]> = Vec::with_capacity(header.sections.len());
    let mut offset = HEADER_LEN as u64;
    let mut place = |entry: DirectoryEntry, data: &'_ [u8], sections: &mut Vec<DirectoryEntry>| {
        offset = align_up(offset, SECTION_ALIGN);
        sections.push(DirectoryEntry {
            offset,
            length: data.len() as u64,
            ..entry
        });
        offset += data.len() as u64;
    };
    for entry in header.sections.iter().filter(|entry| !dropped(entry)) {
        if entry.kind == SectionKind::BlockCrcs.code() {
            let binding_entry = DirectoryEntry {
                kind: SectionKind::IvfBinding.code(),
                flags: SECTION_CRITICAL,
                elem_size: IVF_BINDING_LEN as u32,
                offset: 0,
                length: 0,
                elem_count: 1,
                crc32: crc32fast::hash(&binding_bytes),
            };
            place(binding_entry, &binding_bytes, &mut sections);
            contents.push(&binding_bytes);
            place(
                DirectoryEntry {
                    elem_count: block_crcs.len() as u64,
                    crc32: crc32fast::hash(&crc_bytes),
                    ..*entry
                },
                &crc_bytes,
                &mut sections,
            );
            contents.push(&crc_bytes);
        } else {
            place(*entry, section_bytes(entry), &mut sections);
            contents.push(section_bytes(entry));
        }
    }
    if !sections
        .iter()
        .any(|entry| entry.kind == SectionKind::IvfBinding.code())
    {
        return Err(invalid("the source has no BLOCK_CRCS section"));
    }

    let out_header = Header {
        flags: header.flags | FLAG_VECTORLESS,
        segment_id: vectorless_segment_id(&binding.source_segment_id, &binding.index_sha256),
        sections,
        ..header.clone()
    };
    let file = OpenOptions::new()
        .write(true)
        .read(true)
        .create_new(true)
        .open(path)?;
    let written = (|| {
        let mut out = Positioned {
            file: BufWriter::with_capacity(4 << 20, file),
            at: 0,
        };
        out.write_all(&out_header.encode())?;
        for (entry, data) in out_header.sections.iter().zip(&contents) {
            out.pad_to(entry.offset)?;
            out.write_all(data)?;
        }
        let mut file = out.file.into_inner().map_err(|error| error.into_error())?;
        file.sync_all()?;
        digest_from_start(&mut file)
    })();
    let (size, sha256) = written.inspect_err(|_| {
        let _ = std::fs::remove_file(path);
    })?;
    Ok(WrittenSegment {
        path: path.to_path_buf(),
        size,
        sha256,
        segment_id: out_header.segment_id,
        spec: SegmentSpec {
            kind: source.kind(),
            identity_digest: source.identity_digest(),
            from_library_version: source.from_library_version(),
            to_library_version: source.to_library_version(),
            library_release_tag: source.library_release_tag().to_string(),
        },
        counts: source.counts(),
        clipped_components: 0,
    })
}

/// Write vectorless `source` again at `path`, which must not exist, naming another index:
/// every byte as it is but its IVF_BINDING, which becomes `binding` (its source segment kept),
/// and its id, the one [`vectorless_segment_id`] gives — the segment a strip with that index
/// writes. Read and written by positioned I/O in 1 MiB blocks, never mapped; the block CRCs
/// are carried, so damage in a block stays where a scrub finds it. A file it fails to finish
/// is removed.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidInput`] for a source with vectors; any I/O error.
pub fn rebind_vectorless(
    source: &super::reader::Segment,
    mut binding: super::format::IvfBinding,
    path: &Path,
) -> io::Result<WrittenSegment> {
    use crate::semantic::ivf::fileio::{read_exact_at, write_all_at, Pacer};
    let Some(old) = source.ivf_binding() else {
        return Err(invalid(format!(
            "{} keeps its vectors",
            source.path().display()
        )));
    };
    binding.source_segment_id = old.source_segment_id;
    let bytes = binding.encode();
    let header = source.header();
    let mut sections = header.sections.clone();
    let entry = sections
        .iter_mut()
        .find(|entry| entry.kind == SectionKind::IvfBinding.code())
        .ok_or_else(|| invalid("the source has no IVF_BINDING"))?;
    entry.crc32 = crc32fast::hash(&bytes);
    let binding_at = entry.offset;
    let out_header = Header {
        segment_id: vectorless_segment_id(&binding.source_segment_id, &binding.index_sha256),
        sections,
        ..header.clone()
    };
    let input = File::open(source.path())?;
    let file = OpenOptions::new()
        .write(true)
        .read(true)
        .create_new(true)
        .open(path)?;
    let written = (|| {
        let pacer = Pacer::new(&file);
        let mut hasher = Sha256::new();
        let encoded = out_header.encode();
        let size = source.size();
        let mut at = encoded.len() as u64;
        write_all_at(&file, &encoded, 0)?;
        hasher.update(&encoded);
        let mut buffer = vec![0u8; 1 << 20];
        while at < size {
            let len = ((size - at) as usize).min(buffer.len());
            let block = &mut buffer[..len];
            read_exact_at(&input, block, at)?;
            if (at..at + len as u64).contains(&binding_at) {
                let from = (binding_at - at) as usize;
                let to = (from + bytes.len()).min(len);
                block[from..to].copy_from_slice(&bytes[..to - from]);
            } else if (binding_at..binding_at + bytes.len() as u64).contains(&at) {
                let from = (at - binding_at) as usize;
                let to = (bytes.len() - from).min(len);
                block[..to].copy_from_slice(&bytes[from..from + to]);
            }
            write_all_at(&file, block, at)?;
            hasher.update(&*block);
            pacer.wrote(len as u64)?;
            at += len as u64;
        }
        pacer.finish()?;
        crate::semantic::ivf::fileio::drop_cached(&input, 0, 0);
        Ok::<_, io::Error>((size, hasher.finalize().into()))
    })();
    let (size, sha256) = written.inspect_err(|_| {
        let _ = std::fs::remove_file(path);
    })?;
    Ok(WrittenSegment {
        path: path.to_path_buf(),
        size,
        sha256,
        segment_id: out_header.segment_id,
        spec: SegmentSpec {
            kind: source.kind(),
            identity_digest: source.identity_digest(),
            from_library_version: source.from_library_version(),
            to_library_version: source.to_library_version(),
            library_release_tag: source.library_release_tag().to_string(),
        },
        counts: source.counts(),
        clipped_components: 0,
    })
}

/// A buffered writer that knows where it is, so padding to a section's offset is
/// arithmetic rather than a seek.
struct Positioned {
    file: BufWriter<File>,
    at: u64,
}

impl Positioned {
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.file.write_all(bytes)?;
        self.at += bytes.len() as u64;
        Ok(())
    }

    fn pad_to(&mut self, offset: u64) -> io::Result<()> {
        debug_assert!(offset >= self.at, "sections are laid out in file order");
        let zeros = [0u8; 4096];
        while self.at < offset {
            let take = ((offset - self.at) as usize).min(zeros.len());
            self.write_all(&zeros[..take])?;
        }
        Ok(())
    }
}

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason.into())
}
