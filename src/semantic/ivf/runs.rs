//! The runs table: for each book of a segment, where its slots lie in the IVF lists, and
//! for each slot, the list that holds it.
//!
//! The index's ids are the segment's slots, so a book's records — its primary slots and
//! the slots its extras share — are scattered across the lists. A **run** is a stretch of
//! one list holding only that book's slots: `(list, offset, count)`. A search filtered to a
//! few books scores exactly their runs, in list order, and reads nothing else.
//!
//! A single slot — one a filter gathers from another book, one a host names — is found by
//! its list, from the table, and its place in the list by a binary search of the list's
//! ids, which ascend: the index is built by adding the slots in order.
//!
//! The table is the sidecar `<id>.ivf.runs`, little-endian:
//!
//! ```text
//!  0  magic "OXVRUNS1"
//!  8  u32 version = 2
//! 12  u32 book_count                    the segment's, in its order
//! 16  u64 run_count
//! 24  [u8; 16] segment_id               the segment's header
//! 40  u32 nlist
//! 44  u32 segment_crc                   the segment's [`Segment::header_crc32`]
//! 48  u32 index_crc                     the index's [`IvfLayout::fingerprint`]
//! 52  u32 reserved = 0
//! 56  u64 slot_count
//! 64  u64 book_start[book_count + 1]    book b's runs are runs[book_start[b]..book_start[b + 1]]
//!  …  run_count × (list u32, offset u32, count u32)
//!  …  slot_count × u16 list             the list holding each slot
//!  …  u32 CRC-32 of every byte before it
//! ```
//!
//! The table binds the pair: the index and the runs open only beside the segment whose bytes
//! they were built from — not one that took its file name, as a compaction's or a release
//! published again under the same id would, nor one of the same slot count — and the runs
//! only with the index they were built against.
//!
//! A book's runs are sorted by `(list, offset)`, and runs that touch are merged. A slot a
//! book reaches twice — an extra of the book naming one of its own slots — is in one run
//! once. Foreign records have no slot in this segment and no run. Version 1 bound neither
//! the segment's bytes nor the index, and had no slots' lists; it is refused.
//!
//! Opening reads the header and the book starts, not the runs or the slots' lists: their CRC
//! and their agreement with the index and the segment are [`Runs::verify`]'s, run where a
//! table is built, installed, carried over or scrubbed. So a reader takes no run on trust —
//! one outside its list is skipped ([`Run::inside`]), a slot naming no list is not found —
//! and a damaged table gives wrong results, never a panic.

use super::fileio::Scratch;
use crate::errors::VectorStoreError;
use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::oxv::reader::Segment;
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

pub const MAGIC: [u8; 8] = *b"OXVRUNS1";
pub const VERSION: u32 = 2;
const HEADER_LEN: usize = 64;
const RUN_LEN: usize = 12;
/// A slot's list is stored in 16 bits.
pub const MAX_NLIST: usize = 1 << 16;

/// Vectors `offset..offset + count` of IVF list `list`.
///
/// `repr(C)` with three `u32`s and no padding: exactly a run's twelve bytes in the file, so
/// a mapped table is read in place.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Run {
    pub list: u32,
    pub offset: u32,
    pub count: u32,
}

impl Run {
    /// Whether the run holds a vector and lies inside its list of `layout`.
    pub fn inside(&self, layout: &IvfLayout) -> bool {
        (self.list as usize) < layout.nlist()
            && self.count > 0
            && u64::from(self.offset) + u64::from(self.count)
                <= (layout.list_len(self.list as usize) as u64).min(u64::from(u32::MAX))
    }
}

enum Store {
    Owned {
        runs: Box<[Run]>,
        /// A little-endian `u16` a slot.
        slot_lists: Scratch,
    },
    /// The file, its runs from byte `at` and its slots' lists after them.
    Mapped {
        path: std::path::PathBuf,
        map: Mmap,
        at: usize,
        count: usize,
        lists_at: usize,
    },
}

/// A segment's runs table, built or opened.
pub struct Runs {
    segment_id: [u8; 16],
    segment_crc: u32,
    index_crc: u32,
    nlist: u32,
    slot_count: u32,
    book_start: Box<[u64]>,
    store: Store,
}

impl std::fmt::Debug for Runs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runs")
            .field("books", &self.book_count())
            .field("runs", &self.run_count())
            .finish_non_exhaustive()
    }
}

impl Runs {
    pub fn book_count(&self) -> usize {
        self.book_start.len() - 1
    }

    pub fn run_count(&self) -> usize {
        self.all().len()
    }

    pub fn segment_id(&self) -> [u8; 16] {
        self.segment_id
    }

    pub fn nlist(&self) -> u32 {
        self.nlist
    }

    /// The [`IvfLayout::fingerprint`] of the index the table was built against.
    pub fn index_crc(&self) -> u32 {
        self.index_crc
    }

    pub fn slot_count(&self) -> u32 {
        self.slot_count
    }

    /// The list holding `slot`, as the table says: past the index's lists in a table not
    /// verified.
    ///
    /// # Panics
    ///
    /// When `slot` is not below [`Self::slot_count`].
    pub fn slot_list(&self, slot: u32) -> usize {
        assert!(slot < self.slot_count, "slot {slot} of {}", self.slot_count);
        match &self.store {
            Store::Owned { slot_lists, .. } => {
                let at = slot as usize * 2;
                usize::from(u16::from_le_bytes([slot_lists[at], slot_lists[at + 1]]))
            }
            Store::Mapped { map, lists_at, .. } => {
                let at = lists_at + slot as usize * 2;
                usize::from(u16::from_le_bytes([map[at], map[at + 1]]))
            }
        }
    }

    /// Every run, book after book.
    pub fn all(&self) -> &[Run] {
        match &self.store {
            Store::Owned { runs, .. } => runs,
            Store::Mapped { map, at, count, .. } => {
                let bytes = &map[*at..*at + count * RUN_LEN];
                // SAFETY: `Run` is three `u32`s with no padding, for which every bit pattern
                // is a value; `open` refuses a big-endian host and checked that `at` is
                // 4-aligned in a page-aligned mapping and that `count` runs fit. What the runs
                // say is not checked: readers skip those outside their lists.
                unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<Run>(), *count) }
            }
        }
    }

    /// Book `book`'s runs, sorted by `(list, offset)` in a sound table; any of them may be
    /// outside its list in one not verified.
    ///
    /// # Panics
    ///
    /// When `book` is not below [`Self::book_count`].
    pub fn runs_of(&self, book: usize) -> &[Run] {
        let start = self.book_start[book] as usize;
        let end = self.book_start[book + 1] as usize;
        &self.all()[start..end]
    }

    /// How long the file is.
    pub fn file_len(&self) -> u64 {
        (HEADER_LEN
            + self.book_start.len() * 8
            + self.run_count() * RUN_LEN
            + self.slot_count as usize * 2
            + 4) as u64
    }

    /// The file's bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.file_len() as usize);
        self.write_to(&mut out).expect("a vector takes every write");
        out
    }

    /// The file's bytes, into `out`, with no copy of the table.
    fn write_to(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        let mut crc = crc32fast::Hasher::new();
        let mut put = |bytes: &[u8]| {
            crc.update(bytes);
            out.write_all(bytes)
        };
        let runs = self.all();
        put(&MAGIC)?;
        put(&VERSION.to_le_bytes())?;
        put(&(self.book_count() as u32).to_le_bytes())?;
        put(&(runs.len() as u64).to_le_bytes())?;
        put(&self.segment_id)?;
        put(&self.nlist.to_le_bytes())?;
        put(&self.segment_crc.to_le_bytes())?;
        put(&self.index_crc.to_le_bytes())?;
        put(&0u32.to_le_bytes())?;
        put(&u64::from(self.slot_count).to_le_bytes())?;
        for start in self.book_start.iter() {
            put(&start.to_le_bytes())?;
        }
        for run in runs {
            put(&run.list.to_le_bytes())?;
            put(&run.offset.to_le_bytes())?;
            put(&run.count.to_le_bytes())?;
        }
        for slot in 0..self.slot_count {
            put(&(self.slot_list(slot) as u16).to_le_bytes())?;
        }
        let crc = crc.finalize();
        out.write_all(&crc.to_le_bytes())
    }

    /// Write the table to `path`, replacing what is there.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::CommitFailed`] when the file cannot be written.
    pub fn write(&self, path: &Path) -> Result<(), VectorStoreError> {
        let failed = |error: std::io::Error| VectorStoreError::CommitFailed {
            reason: format!("{}: {error}", path.display()),
        };
        let mut out =
            std::io::BufWriter::with_capacity(1 << 20, File::create(path).map_err(failed)?);
        self.write_to(&mut out).map_err(failed)?;
        std::io::Write::flush(&mut out).map_err(failed)
    }

    /// Check the CRC of the table written at `path`, reading it in blocks, not mapped: for a
    /// table [`Self::verify`]'d before it was written.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::Corrupted`] when it does not match, and
    /// [`VectorStoreError::OpenFailed`] when the file cannot be read.
    pub fn check_written(path: &Path) -> Result<(), VectorStoreError> {
        use std::io::Read;
        let failed = |error: std::io::Error| VectorStoreError::OpenFailed {
            reason: format!("runs table {}: {error}", path.display()),
        };
        let mut file = File::open(path).map_err(failed)?;
        let len = file.metadata().map_err(failed)?.len();
        if len < 4 {
            return Err(VectorStoreError::Corrupted {
                reason: format!("runs table {}: not a runs table", path.display()),
            });
        }
        let mut hasher = crc32fast::Hasher::new();
        let mut buffer = vec![0u8; 1 << 20];
        let mut left = len - 4;
        while left > 0 {
            let take = left.min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..take]).map_err(failed)?;
            hasher.update(&buffer[..take]);
            left -= take as u64;
        }
        let mut crc = [0u8; 4];
        file.read_exact(&mut crc).map_err(failed)?;
        super::fileio::drop_cached(&file, 0, 0);
        if u32::from_le_bytes(crc) != hasher.finalize() {
            return Err(VectorStoreError::Corrupted {
                reason: format!("runs table {}: its CRC does not match", path.display()),
            });
        }
        Ok(())
    }

    /// Map the table at `path` and check its header against the index and segment it
    /// describes: version, counts, lengths, the bindings and a `book_start` that rises from
    /// 0 to the run count. The runs and the slots' lists are not read: [`Self::verify`]
    /// checks them.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::OpenFailed`] when the file cannot be read, or describes another
    /// segment or index, and [`VectorStoreError::Corrupted`] for anything else.
    pub fn open(
        path: &Path,
        layout: &IvfLayout,
        segment: &Segment,
    ) -> Result<Self, VectorStoreError> {
        if cfg!(target_endian = "big") {
            return Err(VectorStoreError::OpenFailed {
                reason: "runs tables are little-endian, and this host is not".to_string(),
            });
        }
        let open_failed = |reason: String| VectorStoreError::OpenFailed {
            reason: format!("runs table {}: {reason}", path.display()),
        };
        let file = File::open(path).map_err(|error| open_failed(error.to_string()))?;
        // SAFETY: as for the index it sits beside: written once, renamed into place, never
        // opened for writing again.
        let map = unsafe { Mmap::map(&file) }
            .map_err(|error| open_failed(format!("could not be mapped: {error}")))?;
        let corrupted = |reason: String| VectorStoreError::Corrupted {
            reason: format!("runs table {}: {reason}", path.display()),
        };

        if map.len() < 16 || map[..8] != MAGIC {
            return Err(corrupted("not a runs table".to_string()));
        }
        let version = u32_at(&map, 8);
        if version != VERSION {
            return Err(open_failed(format!(
                "it is version {version}, and this build reads {VERSION}: build it again with \
                 ivf-runs"
            )));
        }
        if map.len() < HEADER_LEN + 8 + 4 {
            return Err(corrupted("not a runs table".to_string()));
        }
        let book_count = u32_at(&map, 12) as usize;
        let run_count = u64::from_le_bytes(map[16..24].try_into().expect("eight bytes"));
        let segment_id: [u8; 16] = map[24..40].try_into().expect("sixteen bytes");
        let nlist = u32_at(&map, 40);
        let segment_crc = u32_at(&map, 44);
        let index_crc = u32_at(&map, 48);
        if u32_at(&map, 52) != 0 {
            return Err(corrupted("its reserved field is not 0".to_string()));
        }
        let slot_count = u64::from_le_bytes(map[56..64].try_into().expect("eight bytes"));
        if segment_id != segment.segment_id()
            || book_count != segment.books().len()
            || slot_count != u64::from(segment.slot_count())
        {
            return Err(open_failed(format!(
                "it describes a segment of {book_count} book(s) with another id, not {}",
                segment.path().display()
            )));
        }
        if segment_crc != segment.header_crc32() {
            return Err(open_failed(format!(
                "it was built from other bytes than {} holds under that id",
                segment.path().display()
            )));
        }
        if nlist as usize != layout.nlist() || index_crc != layout.fingerprint() {
            return Err(open_failed(format!(
                "it was built against another index than {}",
                layout.path().display()
            )));
        }
        let runs_at = HEADER_LEN + (book_count + 1) * 8;
        let lists_at = usize::try_from(run_count)
            .ok()
            .and_then(|count| count.checked_mul(RUN_LEN))
            .and_then(|bytes| bytes.checked_add(runs_at));
        let expected = lists_at.and_then(|at| at.checked_add(slot_count as usize * 2 + 4));
        if expected != Some(map.len()) {
            return Err(corrupted(format!(
                "{book_count} book(s) and {run_count} run(s) do not fill its {} bytes",
                map.len()
            )));
        }
        let book_start: Box<[u64]> = map[HEADER_LEN..runs_at]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        if book_start[0] != 0
            || book_start[book_count] != run_count
            || book_start.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(corrupted(
                "its book starts do not rise from 0 to the run count".to_string(),
            ));
        }
        if !(map.as_ptr() as usize + runs_at).is_multiple_of(std::mem::align_of::<Run>()) {
            return Err(open_failed(
                "its runs are not aligned in memory".to_string(),
            ));
        }
        Ok(Self {
            segment_id,
            segment_crc,
            index_crc,
            nlist,
            slot_count: slot_count as u32,
            book_start,
            store: Store::Mapped {
                path: path.to_path_buf(),
                map,
                at: runs_at,
                count: run_count as usize,
                lists_at: lists_at.expect("checked with the file's length"),
            },
        })
    }

    /// Read the whole table and check what [`Self::open`] leaves out: the file's CRC, every
    /// run inside its list, each book's sorted with touching runs merged, covering no more
    /// than the book's records, and slots' lists that fill each list to its length. For
    /// `layout` and `segment`, the ones the table opened against.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::Corrupted`] naming what is wrong.
    pub fn verify(&self, layout: &IvfLayout, segment: &Segment) -> Result<(), VectorStoreError> {
        let what = match &self.store {
            Store::Mapped { path, .. } => format!("runs table {}", path.display()),
            Store::Owned { .. } => "runs table".to_string(),
        };
        let corrupted = |reason: String| VectorStoreError::Corrupted {
            reason: format!("{what}: {reason}"),
        };
        if let Store::Mapped { map, .. } = &self.store {
            let crc_at = map.len() - 4;
            if u32_at(map, crc_at) != crc32fast::hash(&map[..crc_at]) {
                return Err(corrupted("its CRC does not match".to_string()));
            }
        }
        self.check(layout, segment).map_err(corrupted)
    }

    fn check(&self, layout: &IvfLayout, segment: &Segment) -> Result<(), String> {
        for (index, book) in segment.books().iter().enumerate() {
            let runs = self.runs_of(index);
            let mut covered = 0u64;
            for (i, run) in runs.iter().enumerate() {
                if !run.inside(layout) {
                    return Err(format!(
                        "book {index}'s run {run:?} is empty or outside its list"
                    ));
                }
                if let Some(previous) = i.checked_sub(1).map(|p| runs[p]) {
                    if (
                        previous.list,
                        u64::from(previous.offset) + u64::from(previous.count),
                    ) >= (run.list, u64::from(run.offset))
                    {
                        return Err(format!(
                            "book {index}'s runs {previous:?} and {run:?} are out of order, \
                             overlap or touch"
                        ));
                    }
                }
                covered += u64::from(run.count);
            }
            let primary = u64::from(book.slots.end - book.slots.start);
            let extras = u64::from(book.extras.end - book.extras.start);
            if covered < primary || covered > primary + extras {
                return Err(format!(
                    "book {index}'s runs cover {covered} slot(s), for {primary} primary and \
                     {extras} extra record(s)"
                ));
            }
        }
        self.check_slot_lists(layout)
    }

    /// Every slot's list is one of the index's, and each list is named by as many slots as
    /// it holds: with as many slots as vectors, every slot is in the list it names or the
    /// ids' check at lookup refuses it.
    fn check_slot_lists(&self, layout: &IvfLayout) -> Result<(), String> {
        let nlist = self.nlist as usize;
        let shares = slot_shares(self.slot_count);
        let partial: Vec<Result<Vec<u64>, u32>> = std::thread::scope(|scope| {
            let workers: Vec<_> = shares
                .iter()
                .map(|share| {
                    let share = share.clone();
                    scope.spawn(move || {
                        let mut counts = vec![0u64; nlist];
                        for slot in share {
                            *counts.get_mut(self.slot_list(slot)).ok_or(slot)? += 1;
                        }
                        Ok(counts)
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().expect("a slot-list worker panicked"))
                .collect()
        });
        let mut counts = vec![0u64; nlist];
        for share in partial {
            let share = share.map_err(|slot| {
                format!(
                    "slot {slot} names list {}, past {nlist}",
                    self.slot_list(slot)
                )
            })?;
            counts.iter_mut().zip(share).for_each(|(a, b)| *a += b);
        }
        match (0..nlist).find(|&list| counts[list] != layout.list_len(list) as u64) {
            Some(list) => Err(format!(
                "{} slot(s) name list {list}, which holds {}",
                counts[list],
                layout.list_len(list)
            )),
            None => Ok(()),
        }
    }
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// `0..slot_count` in one share per core.
fn slot_shares(slot_count: u32) -> Vec<std::ops::Range<u32>> {
    let n = threads() as u64;
    let total = u64::from(slot_count);
    (0..n)
        .map(|i| (total * i / n) as u32..(total * (i + 1) / n) as u32)
        .collect()
}

/// Each slot's list and offset in it, in scratch areas the OS takes back when dropped.
pub(crate) struct Places {
    /// A `u16` a slot.
    lists: Scratch,
    /// A `u32` a slot: its offset + 1, 0 until placed.
    offsets: Scratch,
}

impl Places {
    fn new(slots: u32) -> std::io::Result<Self> {
        Ok(Self {
            lists: Scratch::new(slots as usize * 2)?,
            offsets: Scratch::new(slots as usize * 4)?,
        })
    }

    fn lists(&self) -> &[AtomicU16] {
        // SAFETY: a page-aligned map of 2 bytes a slot; any bits are a value.
        unsafe { std::slice::from_raw_parts(self.lists.as_ptr().cast(), self.lists.len() / 2) }
    }

    fn offsets(&self) -> &[AtomicU32] {
        // SAFETY: as for `lists`, 4 bytes a slot.
        unsafe { std::slice::from_raw_parts(self.offsets.as_ptr().cast(), self.offsets.len() / 4) }
    }

    /// `list << 32 | offset`.
    fn of(&self, slot: u32) -> u64 {
        let list = self.lists()[slot as usize].load(Ordering::Relaxed);
        let offset = self.offsets()[slot as usize].load(Ordering::Relaxed) - 1;
        u64::from(list) << 32 | u64::from(offset)
    }
}

/// Each slot's place in the index, from the index's ids, read from its file on every core.
/// Refuses ids that are not each of the segment's slots exactly once, ascending in every
/// list.
pub(crate) fn places(layout: &IvfLayout, slot_count: u32) -> Result<Places, String> {
    if layout.ntotal() != u64::from(slot_count) {
        return Err(format!(
            "the index holds {} vectors and the segment {slot_count} slots",
            layout.ntotal()
        ));
    }
    if let Some(list) = (0..layout.nlist()).find(|&list| layout.list_len(list) >= u32::MAX as usize)
    {
        return Err(format!("list {list} holds 2³² vectors or more"));
    }
    if layout.nlist() > MAX_NLIST {
        return Err(format!(
            "the index has {} lists, and a runs table names at most {MAX_NLIST}",
            layout.nlist()
        ));
    }
    let file = File::open(layout.path()).map_err(|error| error.to_string())?;
    let places = Places::new(slot_count).map_err(|error| error.to_string())?;
    let (lists, offsets) = (places.lists(), places.offsets());
    let next = AtomicUsize::new(0);
    let fault: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..threads() {
            scope.spawn(|| {
                let mut bytes = Vec::new();
                loop {
                    let list = next.fetch_add(1, Ordering::Relaxed);
                    if list >= layout.nlist() || fault.lock().expect("unpoisoned").is_some() {
                        return;
                    }
                    let range = layout.ids_range(list);
                    bytes.resize(range.len(), 0);
                    if let Err(error) =
                        super::fileio::read_exact_at(&file, &mut bytes, range.start as u64)
                    {
                        fault
                            .lock()
                            .expect("unpoisoned")
                            .get_or_insert(error.to_string());
                        return;
                    }
                    let mut previous = -1i64;
                    for (offset, id) in bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|b| i64::from_le_bytes(*b))
                        .enumerate()
                    {
                        let wrong = if !(0..i64::from(slot_count)).contains(&id) {
                            Some(format!(
                                "list {list} holds id {id}, not a slot of the segment"
                            ))
                        } else if id <= previous {
                            Some(format!(
                                "list {list}'s ids do not ascend: {id} follows {previous}; the \
                                 index was not built by adding the slots in order"
                            ))
                        } else {
                            previous = id;
                            lists[id as usize].store(list as u16, Ordering::Relaxed);
                            let before =
                                offsets[id as usize].swap(offset as u32 + 1, Ordering::Relaxed);
                            (before != 0).then(|| format!("slot {id} is in the index twice"))
                        };
                        if let Some(reason) = wrong {
                            fault.lock().expect("unpoisoned").get_or_insert(reason);
                            return;
                        }
                    }
                }
            });
        }
    });
    super::fileio::drop_cached(&file, 0, 0);
    // `ntotal` ids, each a distinct slot below `slot_count == ntotal`: every slot is placed.
    match fault.into_inner().expect("unpoisoned") {
        Some(reason) => Err(reason),
        None => Ok(places),
    }
}

/// One book's runs from its slots' places.
fn book_runs(mut places: Vec<u64>) -> Vec<Run> {
    places.sort_unstable();
    places.dedup();
    let mut runs: Vec<Run> = Vec::new();
    for place in places {
        let (list, offset) = ((place >> 32) as u32, place as u32);
        match runs.last_mut() {
            Some(run) if run.list == list && run.offset + run.count == offset => run.count += 1,
            _ => runs.push(Run {
                list,
                offset,
                count: 1,
            }),
        }
    }
    runs
}

/// Build `segment`'s runs table against `layout`, whose ids must be its slots.
///
/// Inverts the lists once — each slot's `(list, offset)`, from the index's ids read from its
/// file, not mapped — then gathers every book's places, both passes on every core.
///
/// # Errors
///
/// [`VectorStoreError::Corrupted`] when the index's ids are not the segment's slots, each
/// exactly once and ascending in every list, a list is too long for a run's `u32` offset,
/// or there are more than [`MAX_NLIST`] lists.
pub fn build_runs(layout: &IvfLayout, segment: &Segment) -> Result<Runs, VectorStoreError> {
    let places =
        places(layout, segment.slot_count()).map_err(|reason| VectorStoreError::Corrupted {
            reason: format!(
                "IVF index {} does not match segment {}: {reason}",
                layout.path().display(),
                segment.path().display()
            ),
        })?;
    let books = segment.books();
    let next = AtomicUsize::new(0);
    const BATCH: usize = 16;
    let mut per_book: Vec<Vec<Run>> = vec![Vec::new(); books.len()];
    let done: Vec<Vec<(usize, Vec<Run>)>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads())
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let first = next.fetch_add(BATCH, Ordering::Relaxed);
                        if first >= books.len() {
                            return out;
                        }
                        for (index, book) in
                            books.iter().enumerate().take(first + BATCH).skip(first)
                        {
                            let place = |slot: u32| places.of(slot);
                            let places: Vec<u64> = book
                                .slots
                                .clone()
                                .map(place)
                                .chain(
                                    book.extras
                                        .clone()
                                        .map(|extra| place(segment.extra(extra).0)),
                                )
                                .collect();
                            out.push((index, book_runs(places)));
                        }
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().expect("a runs worker panicked"))
            .collect()
    });
    for (index, runs) in done.into_iter().flatten() {
        per_book[index] = runs;
    }
    let Places { lists, offsets } = places;
    drop(offsets);
    let mut book_start = Vec::with_capacity(books.len() + 1);
    let mut runs = Vec::with_capacity(per_book.iter().map(Vec::len).sum());
    book_start.push(0u64);
    for book in per_book {
        runs.extend(book);
        book_start.push(runs.len() as u64);
    }
    Ok(Runs {
        segment_id: segment.segment_id(),
        segment_crc: segment.header_crc32(),
        index_crc: layout.fingerprint(),
        nlist: layout.nlist() as u32,
        slot_count: segment.slot_count(),
        book_start: book_start.into(),
        store: Store::Owned {
            runs: runs.into(),
            slot_lists: lists,
        },
    })
}

/// [`build_runs`]' table written straight to `path`, in memory that does not grow with the
/// runs: each book's runs are counted first, then made again batch by batch and streamed,
/// each checked as [`Runs::verify`] checks them. The runs written.
///
/// # Errors
///
/// As [`build_runs`]', [`VectorStoreError::Corrupted`] for runs that fail their checks, and
/// [`VectorStoreError::CommitFailed`] when the file cannot be written.
pub fn write_runs_bounded(
    layout: &IvfLayout,
    segment: &Segment,
    path: &Path,
) -> Result<u64, VectorStoreError> {
    let corrupted = |reason: String| VectorStoreError::Corrupted {
        reason: format!(
            "IVF index {} does not match segment {}: {reason}",
            layout.path().display(),
            segment.path().display()
        ),
    };
    let places = places(layout, segment.slot_count()).map_err(corrupted)?;
    let books = segment.books();
    let runs_of = |index: usize| -> Result<Vec<Run>, String> {
        let book = &books[index];
        let runs = book_runs(
            book.slots
                .clone()
                .map(|slot| places.of(slot))
                .chain(
                    book.extras
                        .clone()
                        .map(|extra| places.of(segment.extra(extra).0)),
                )
                .collect(),
        );
        let covered: u64 = runs.iter().map(|run| u64::from(run.count)).sum();
        let primary = u64::from(book.slots.end - book.slots.start);
        let extras = u64::from(book.extras.end - book.extras.start);
        match runs.iter().find(|run| !run.inside(layout)) {
            Some(run) => Err(format!("book {index}'s run {run:?} is outside its list")),
            None if covered < primary || covered > primary + extras => Err(format!(
                "book {index}'s runs cover {covered} slot(s), for {primary} primary and {extras} \
                 extra record(s)"
            )),
            None => Ok(runs),
        }
    };
    // Books `range`'s runs, made on every core, in order.
    let make = |range: std::ops::Range<usize>| -> Result<Vec<Vec<Run>>, String> {
        let shares = threads().min(range.len()).max(1);
        let per = range.len().div_ceil(shares).max(1);
        std::thread::scope(|scope| {
            let workers: Vec<_> = range
                .clone()
                .step_by(per)
                .map(|first| {
                    let end = (first + per).min(range.end);
                    scope.spawn(move || (first..end).map(runs_of).collect::<Result<Vec<_>, _>>())
                })
                .collect();
            let mut all = Vec::with_capacity(range.len());
            for worker in workers {
                all.extend(worker.join().expect("a runs worker panicked")?);
            }
            Ok(all)
        })
    };
    let counts: Vec<u64> = {
        let mut counts = Vec::with_capacity(books.len());
        const COUNTED: usize = 4096;
        for first in (0..books.len()).step_by(COUNTED) {
            let end = (first + COUNTED).min(books.len());
            counts.extend(
                make(first..end)
                    .map_err(corrupted)?
                    .iter()
                    .map(|runs| runs.len() as u64),
            );
        }
        counts
    };
    let mut book_start = Vec::with_capacity(books.len() + 1);
    book_start.push(0u64);
    for count in &counts {
        book_start.push(book_start.last().expect("one") + count);
    }
    let run_count = *book_start.last().expect("one");

    let failed = |error: std::io::Error| VectorStoreError::CommitFailed {
        reason: format!("{}: {error}", path.display()),
    };
    let mut out = std::io::BufWriter::with_capacity(1 << 20, File::create(path).map_err(failed)?);
    let mut crc = crc32fast::Hasher::new();
    let mut put = |bytes: &[u8]| {
        crc.update(bytes);
        std::io::Write::write_all(&mut out, bytes).map_err(failed)
    };
    put(&MAGIC)?;
    put(&VERSION.to_le_bytes())?;
    put(&(books.len() as u32).to_le_bytes())?;
    put(&run_count.to_le_bytes())?;
    put(&segment.segment_id())?;
    put(&(layout.nlist() as u32).to_le_bytes())?;
    put(&segment.header_crc32().to_le_bytes())?;
    put(&layout.fingerprint().to_le_bytes())?;
    put(&0u32.to_le_bytes())?;
    put(&u64::from(segment.slot_count()).to_le_bytes())?;
    for start in &book_start {
        put(&start.to_le_bytes())?;
    }
    // Batches of about a million runs.
    let mut first = 0;
    while first < books.len() {
        let mut end = first;
        let mut held = 0u64;
        while end < books.len() && (end == first || held + counts[end] <= 1 << 20) {
            held += counts[end];
            end += 1;
        }
        for (book, runs) in (first..end).zip(make(first..end).map_err(corrupted)?) {
            if runs.len() as u64 != counts[book] {
                return Err(corrupted(format!(
                    "book {book}'s runs changed between passes"
                )));
            }
            for run in runs {
                put(&run.list.to_le_bytes())?;
                put(&run.offset.to_le_bytes())?;
                put(&run.count.to_le_bytes())?;
            }
        }
        first = end;
    }
    let Places { lists, offsets } = places;
    drop(offsets);
    let nlist = layout.nlist();
    let mut held = vec![0u64; nlist];
    for pair in lists.as_chunks::<2>().0 {
        held[usize::from(u16::from_le_bytes(*pair))] += 1;
    }
    if let Some(list) = (0..nlist).find(|&list| held[list] != layout.list_len(list) as u64) {
        return Err(corrupted(format!(
            "{} slot(s) name list {list}, which holds {}",
            held[list],
            layout.list_len(list)
        )));
    }
    put(&lists)?;
    let crc = crc.finalize();
    std::io::Write::write_all(&mut out, &crc.to_le_bytes()).map_err(failed)?;
    std::io::Write::flush(&mut out).map_err(failed)?;
    Ok(run_count)
}

#[cfg(test)]
#[path = "runs_tests.rs"]
pub(crate) mod tests;
