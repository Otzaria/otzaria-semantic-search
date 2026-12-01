//! What a scan of the vector store returns, and what ties it to the lines a search shows.
//!
//! A stored vector knows the text it was embedded from — its key — and where that text
//! was when the vectors were built: a list of records, each a book and the ordinal of a
//! line in it. It does not know the line's id today, its section, its facets or whether it
//! still exists; the application's index does. So a scan returns [`VectorHit`]s, and a
//! [`CandidateResolver`] — the application's, over its live index — turns them into
//! [`ResolvedLine`]s: the lines that hold each hit's key now, whatever their ids, wherever
//! they moved. A hit whose key no live line holds resolves to nothing, and is dropped.
//!
//! The coordinator fuses on what the resolver returns, so every id, section, line hash and
//! facet a result carries is the live index's, never the vectors'.
//!
//! A filtered scan reads only the vectors with a record in a book the filter admits. A text
//! that moved into an admitted book since the set was built has records that name only the
//! books it was in, so the resolver, which knows where it is now, names its vector instead
//! ([`CandidateResolver::unreached`]), and the scan weighs it besides the ones it reaches —
//! at its own score, never in place of one of them.

use crate::cancellation::CancellationToken;
use crate::semantic::chunk_key::ChunkKey;
use crate::semantic::types::SearchFilters;
use std::collections::HashSet;
use std::sync::Arc;

/// One place a hit's key was found when the vectors were built.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RecordRef {
    /// The book's stable key — its `filePath` in the application's index, `id:<book.id>`
    /// for a book of the official library.
    pub book: Arc<str>,
    /// The line's ordinal in that book when the vectors were built: where to look first,
    /// not where the line must be.
    pub hint: u32,
    /// Exact role of this occurrence; legacy records inherit their slot's role.
    pub window: u8,
    /// The first-window key of the parent line, when recorded by the producer.
    pub anchor: Option<ChunkKey>,
}

/// One vector a scan returned.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorHit {
    /// Long-window penalty, retained so each resolved occurrence receives its own score.
    pub window_penalty: f32,
    /// Penalty actually applied to this hit's representative occurrence during scan.
    pub applied_penalty: f32,
    /// Codec similarity after the least penalty among admitted occurrences.
    pub score: f32,
    /// The key of the text the vector was embedded from.
    pub key: ChunkKey,
    /// Where that text was: the books admitted by the search's filter first, then the
    /// rest, at most [`MAX_RECORDS_PER_HIT`] in all.
    pub records: Vec<RecordRef>,
    /// Least window ordinal among the query's admitted occurrences; each record retains
    /// its own role so resolution can apply the correct per-line penalty.
    pub window: u8,
    /// Which segment of the set holds the vector, and at which slot. Stable for one
    /// generation of the set; for diagnostics, not for identity.
    pub seg: u16,
    pub slot: u32,
}

/// One vector of a generation of the set: where it is — the segment and slot a
/// [`VectorHit`] names — and the key it holds there.
///
/// What a host hands back for a scan to weigh besides the slots its filter reaches
/// ([`CandidateResolver::unreached`]). The key makes a slot of another generation harmless:
/// a slot that does not hold it is passed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotRef {
    pub seg: u16,
    pub slot: u32,
    pub key: ChunkKey,
}

/// One eligible vector and its best live occurrence role inside the requested range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectedSlot {
    pub slot: SlotRef,
    pub window: u8,
}

/// The most records one hit carries. A boilerplate line can occur thousands of times;
/// lexical search still finds every one, and a semantic result needs a handful.
pub const MAX_RECORDS_PER_HIT: usize = 32;

/// The books a search may return lines from, by stable key.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BookSet(pub HashSet<Box<str>>);

impl BookSet {
    pub fn contains(&self, book: &str) -> bool {
        self.0.contains(book)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<S: Into<Box<str>>> FromIterator<S> for BookSet {
    fn from_iter<I: IntoIterator<Item = S>>(books: I) -> Self {
        Self(books.into_iter().map(Into::into).collect())
    }
}

/// Why the application's index could not answer a question about live lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveError {
    /// The caller's token was cancelled while the index was being read.
    Cancelled,
    /// The index could not be read.
    Index { reason: String },
}

impl std::fmt::Display for ResolveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("cancelled"),
            Self::Index { reason } => write!(f, "the index could not be read: {reason}"),
        }
    }
}

impl std::error::Error for ResolveError {}

/// The application's index, as compaction asks it: which key each live line of a book
/// holds today.
pub trait LiveKeySource {
    /// The library version the index holds. Records are re-anchored only on an index of the
    /// set's own version: against another, a missing key is a library change, not a stale
    /// record.
    fn library_version(&self) -> u32;

    /// Resolve and verify one occurrence within its book against the live index.
    /// Returned records must name the same book. None means the source
    /// does not support full verification; Some(empty) means no live occurrence remains.
    fn resolve_record(
        &self,
        _key: ChunkKey,
        _record: &RecordRef,
        _cancel: &CancellationToken,
    ) -> Result<Option<Vec<RecordRef>>, ResolveError> {
        Ok(None)
    }

    /// Fill `out` with `(ordinal, chunk key column value)` for every live line of `book`
    /// — [`ChunkKey::column_value`], `0` for a line that is not embedded — and return
    /// `false` when the index holds no such book, whose records are then kept as they are.
    fn book_keys(&self, book: &str, out: &mut Vec<(u32, u64)>) -> Result<bool, ResolveError>;
}

/// One live line a hit resolved to, described by the live index.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedLine {
    /// Actual matched occurrence role, used to score mixed anchor/window hits.
    pub window: u8,
    /// Which of the hits handed to [`CandidateResolver::resolve`] it came from.
    pub hit: u32,
    /// The document id the index gives the line now.
    pub line_id: u64,
    /// The book's key, as the index stores it (`filePath`).
    pub file_path: String,
    pub section_id: u64,
    pub line_hash: u64,
    /// The line's ordinal in its book.
    pub segment: u64,
    pub is_pdf: bool,
    /// Every facet path describing the book — see
    /// [`BookForIndexing::all_facets`](crate::semantic::types::BookForIndexing::all_facets).
    pub facets: Arc<[String]>,
    pub title: String,
    /// Empty when the host fills it in when it hydrates the line.
    pub reference: String,
}

/// The application's live index, as a search asks it: which books a filter admits, and
/// which live lines hold the keys a scan returned.
///
/// Implemented by the host — `otzaria_search_engine` — over the index it has open. Every
/// method may look at `cancel` and return [`ResolveError::Cancelled`].
pub trait CandidateResolver: Send + Sync {
    /// The generation of what the resolver reads: it changes whenever the answer to the
    /// same question could. Folded into the query cache's key, so a cached result never
    /// carries ids from before an index commit.
    fn generation(&self) -> u64;

    /// An exclusive selection, before top-k; `None` uses the ordinary book scan.
    /// A range-aware host must resolve roles from the same live lines it will return.
    ///
    /// `Some(vec![])` selects no vectors. Entries belong to `set_generation`; stale
    /// slots are ignored. The cheapest permitted role of each key wins before top-k,
    /// independently of the order or repetition of entries. Built-at records of a hit
    /// remain hints: [`Self::resolve`] must return only the permitted live occurrences,
    /// including those beyond the stored record limit or copied after the set was built.
    /// Hosts without this capability reject active line ranges instead of scanning an
    /// unrestricted set and filtering away its highest-ranked results afterwards.
    fn selected_slots(
        &self,
        filters: Option<&SearchFilters>,
        _set_generation: u64,
        _cancel: &CancellationToken,
    ) -> Result<Option<Vec<SelectedSlot>>, ResolveError> {
        if filters
            .and_then(|filters| filters.line_ranges.as_ref())
            .is_some_and(|ranges| !ranges.is_empty())
        {
            return Err(ResolveError::Index {
                reason: "the live resolver does not support line ranges".into(),
            });
        }
        Ok(None)
    }

    /// The books `filters` admits, by stable key; `None` when they admit every book.
    fn admissible_books(
        &self,
        filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError>;

    /// The live lines that hold each hit's key, in books `filters` admits — at most a few
    /// per hit, the best-placed first. A line two hits resolve to is returned once, for the
    /// better-scored hit; a hit that resolves nowhere contributes nothing.
    ///
    /// A hit's lines all score alike, so the order they are returned in is the order a
    /// result list shows them: a resolver that wants a line of each book before a second
    /// line of any returns them so. The same index and hits must give the same order, or a
    /// page of them differs from one call to the next.
    fn resolve(
        &self,
        hits: &[VectorHit],
        filters: Option<&SearchFilters>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError>;

    /// The vectors a scan of the books [`Self::admissible_books`] returned for `filters`
    /// does not reach, though live lines of those books hold their texts: texts that moved
    /// or were copied into an admitted book since the set was built, whose records name only
    /// books the filter does not admit. Slots of the set's generation `set_generation`.
    ///
    /// Asked only of a search `admissible_books` restricted. Each slot returned is scored
    /// against the query as the scan scores, and the best of them are merged into the scan's
    /// hits at their own scores — none of the scan's hits gives way to them — and handed to
    /// [`Self::resolve`] with the rest; see
    /// [`SegmentSet::scan_with`](crate::semantic::segment_set::SegmentSet::scan_with). A slot
    /// that is not live in that generation, or does not hold its key, is passed over.
    ///
    /// The default is none: a scan of the admitted books alone, as before there was a way
    /// to say otherwise.
    fn unreached(
        &self,
        _filters: Option<&SearchFilters>,
        _set_generation: u64,
        _cancel: &CancellationToken,
    ) -> Result<Vec<SlotRef>, ResolveError> {
        Ok(Vec::new())
    }
}

/// The resolver of a search with no live index behind it: it admits every book and
/// resolves nothing, so an official vector set searched through it contributes nothing —
/// and says why. The self-built path never asks it anything.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoResolver;

impl CandidateResolver for NoResolver {
    fn generation(&self) -> u64 {
        0
    }

    fn admissible_books(
        &self,
        _filters: Option<&SearchFilters>,
    ) -> Result<Option<BookSet>, ResolveError> {
        Ok(None)
    }

    fn resolve(
        &self,
        _hits: &[VectorHit],
        _filters: Option<&SearchFilters>,
        _cancel: &CancellationToken,
    ) -> Result<Vec<ResolvedLine>, ResolveError> {
        Err(ResolveError::Index {
            reason: "an official vector set needs the host's resolver to tie its hits to live \
                     lines, and this search was given none"
                .to_string(),
        })
    }
}
