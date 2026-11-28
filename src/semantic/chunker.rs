//! Chunking: book lines → embeddable semantic chunks.
//!
//! One chunk per line, which is the granularity Tantivy indexes and the app
//! displays. A line too short to carry meaning on its own borrows context from
//! its neighbours within the same section.
//!
//! Whether prefixing the book title and reference helps retrieval, and whether
//! neighbour context helps at all, is an open question that stage S1 measures on a
//! labelled query set — the current behaviour is the starting point, not a validated
//! choice.
//!
//! The recipe has one implementation and two entry points. [`Chunker::chunk_book`] is the
//! build machine's: whole chunks, with the metadata a record carried. The application's
//! index needs only what a line embeds as and the [`ChunkKey`] that names its vector —
//! [`Chunker::embedded_text`] and [`Chunker::chunk_keys`], over the lines it stores — and
//! gets them from the same code, so a key computed on a device and a key computed when the
//! vectors were built are one function of one text.

use crate::errors::ArtifactError;
use crate::semantic::chunk_key::{ChunkKey, LineRef};
use crate::semantic::recipe::{ChunkingAlgorithm, EmbeddingTextRecipe, TextNormalizationRecipe};
use crate::semantic::types::{BookForIndexing, BookLine, SemanticChunk};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;

/// Serializable because a build declares its recipe in a file: `chunking_identity` in the
/// artifact is a hash, and a hash cannot be turned back into these five numbers. Whoever
/// applies the recipe has to be handed the recipe itself, and
/// [`Self::identity`] is what ties the two together — see
/// [`BuildPlan`](crate::distribution::builder::BuildPlan).
///
/// No `serde(default)`: a field left out of the file would silently become 20 or 512 and
/// change what every vector was built from, which is precisely the class of drift the
/// identity check exists to catch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkerConfig {
    /// Below this length a line borrows context from its neighbours.
    pub min_meaningful_chars: usize,
    /// How many lines on each side may be pulled in as context.
    pub context_window_lines: usize,
    pub max_chunk_chars: usize,
    /// Below this length a line is skipped entirely. Measured after trimming, so
    /// a line of blanks is never embedded.
    pub min_embeddable_chars: usize,
    /// Which algorithm turns a book into chunks — see
    /// [`ChunkingAlgorithm`]. Refused by
    /// [`Chunker::new`] when it names one this build does not implement, rather than
    /// travelling into a hash as an opaque number.
    pub chunking_version: u32,
    /// Which text a chunk carries to the model — see
    /// [`EmbeddingTextRecipe`].
    ///
    /// Here as well as in
    /// [`ModelIdentity`](crate::semantic::versioning::ModelIdentity) because the two need
    /// it for different reasons: the chunker to select a code path, and an installation to
    /// compare an artifact against itself without ever holding a configuration.
    /// [`EmbeddingRecipe::resolve`](crate::semantic::recipe::EmbeddingRecipe::resolve)
    /// compares the copies at the one point both are in hand.
    pub embedding_text_version: u32,
    /// What is done to the text before the model sees it — see
    /// [`TextNormalizationRecipe`]. **Text**, not the finished vector: L2 is an
    /// unconditional invariant of cosine and is deliberately not versioned.
    ///
    /// Here because the digest a record carries has to describe the string that was
    /// actually embedded, and that string is normalized before it is hashed. Also in
    /// `ModelIdentity`, for the same reason as `embedding_text_version`.
    pub normalization_version: u32,
    /// Characters of every window after the first; 0 under version 1. Defaulted only because
    /// absent is version 1's value, and [`Chunker::new`] refuses 0 under version 2.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub window_chars: usize,
    /// How many characters a window shares with the one before it, before the snap to a
    /// word start. Less than half of `window_chars`; zero under version 1.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub window_overlap_chars: usize,
    /// The most windows one line embeds, the first included; zero under version 1.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub max_windows_per_line: usize,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// One window of a line's embedded text: its ordinal (0 is [`Chunker::embedded_text`]), its
/// characters within the trimmed line, and the string the model is given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddedWindow {
    pub ordinal: u8,
    pub chars: std::ops::Range<u32>,
    pub text: String,
}

impl ChunkerConfig {
    /// Identity of this chunking configuration, recorded in the manifest.
    ///
    /// Every field is folded in, not just `chunking_version`: `max_chunk_chars`,
    /// `context_window_lines` and both minimums all change the text that was embedded,
    /// so a change to any of them has to invalidate the index the same way a version
    /// bump does. `chunking_version` remains the manual lever for a change in the
    /// algorithm rather than in these numbers.
    pub fn identity(&self) -> u64 {
        let mut hasher = Sha256::new();
        // `as u64`, so a 32-bit build derives the same identity as a 64-bit one.
        for field in [
            self.min_meaningful_chars as u64,
            self.context_window_lines as u64,
            self.max_chunk_chars as u64,
            self.min_embeddable_chars as u64,
            u64::from(self.chunking_version),
            u64::from(self.embedding_text_version),
            u64::from(self.normalization_version),
        ] {
            hasher.update(field.to_le_bytes());
        }
        // Only from version 2: a version 1 identity does not depend on the window fields.
        if self.chunking_version >= ChunkingAlgorithm::AnchoredLineWindows.version() {
            for field in [
                self.window_chars as u64,
                self.window_overlap_chars as u64,
                self.max_windows_per_line as u64,
            ] {
                hasher.update(field.to_le_bytes());
            }
        }
        let digest = hasher.finalize();
        u64::from_le_bytes(digest[..8].try_into().expect("SHA-256 yields 32 bytes"))
    }

    /// The legacy recipe without its windows. Version 3 keeps its identity because its
    /// first window and short-line context deliberately differ from versions 1 and 2.
    pub fn anchor(&self) -> Self {
        if self.chunking_version == ChunkingAlgorithm::CompleteAnchoredLineWindows.version() {
            return self.clone();
        }
        Self {
            chunking_version: ChunkingAlgorithm::AnchoredLine.version(),
            window_chars: 0,
            window_overlap_chars: 0,
            max_windows_per_line: 0,
            ..self.clone()
        }
    }

    /// Refuse window fields that do not belong to `algorithm`.
    fn check_windows(&self, algorithm: ChunkingAlgorithm) -> Result<(), ArtifactError> {
        let fields = [
            ("window_chars", self.window_chars),
            ("window_overlap_chars", self.window_overlap_chars),
            ("max_windows_per_line", self.max_windows_per_line),
        ];
        let refuse = |field: &'static str, found: usize, supported: &str| {
            Err(ArtifactError::UnsupportedRecipeVersion {
                field,
                found: u32::try_from(found).unwrap_or(u32::MAX),
                supported: supported.to_string(),
            })
        };
        match algorithm {
            ChunkingAlgorithm::AnchoredLine => {
                if let Some((field, found)) = fields.into_iter().find(|(_, value)| *value != 0) {
                    return refuse(field, found, "0 under chunking_version 1");
                }
            }
            ChunkingAlgorithm::AnchoredLineWindows
            | ChunkingAlgorithm::CompleteAnchoredLineWindows => {
                if let Some((field, found)) = fields.into_iter().find(|(_, value)| *value == 0) {
                    return refuse(field, found, "a positive value under chunking_version 2");
                }
                if self.window_overlap_chars >= self.window_chars.div_ceil(2) {
                    return refuse(
                        "window_overlap_chars",
                        self.window_overlap_chars,
                        "less than half of window_chars",
                    );
                }
                if algorithm == ChunkingAlgorithm::CompleteAnchoredLineWindows
                    && self.max_chunk_chars == 0
                {
                    return refuse(
                        "max_chunk_chars",
                        0,
                        "a positive value under chunking_version 3",
                    );
                }
                // Window 255 is no window: it is what an alias occurrence reads as.
                if self.max_windows_per_line > usize::from(u8::MAX) {
                    return refuse(
                        "max_windows_per_line",
                        self.max_windows_per_line,
                        "at most 255",
                    );
                }
            }
        }
        Ok(())
    }
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            min_meaningful_chars: 20,
            context_window_lines: 2,
            max_chunk_chars: 512,
            min_embeddable_chars: 5,
            chunking_version: ChunkingAlgorithm::AnchoredLine.version(),
            embedding_text_version: EmbeddingTextRecipe::LineOrNeighbourContext.version(),
            normalization_version: TextNormalizationRecipe::AsSuppliedByCorpus.version(),
            window_chars: 0,
            window_overlap_chars: 0,
            max_windows_per_line: 0,
        }
    }
}

pub struct Chunker {
    config: ChunkerConfig,
    /// Resolved once, in [`Self::new`]. Held as the enum rather than as the number it came
    /// from, so [`Self::chunk_book`] cannot run under a version nothing implements.
    algorithm: ChunkingAlgorithm,
    text_recipe: EmbeddingTextRecipe,
    normalization: TextNormalizationRecipe,
}

impl Chunker {
    /// Refuses a configuration naming an algorithm or a text recipe this build does not
    /// have.
    ///
    /// Fallible for one reason: `chunking_version` used to be folded into
    /// [`ChunkerConfig::identity`] and read by nothing else, so a build could declare
    /// version 99 and run version 1's code. The identity would be self-consistent and the
    /// artifact would describe a recipe that exists nowhere.
    pub fn new(config: ChunkerConfig) -> Result<Self, ArtifactError> {
        let algorithm = ChunkingAlgorithm::from_version(config.chunking_version)?;
        config.check_windows(algorithm)?;
        if config.embedding_text_version == EmbeddingTextRecipe::RolePrefixedMainAndNotes.version()
            && algorithm != ChunkingAlgorithm::CompleteAnchoredLineWindows
        {
            return Err(ArtifactError::UnsupportedRecipeVersion {
                field: "chunking_version",
                found: config.chunking_version,
                supported: "3 for embedding_text_version 4".to_string(),
            });
        }
        Ok(Self {
            algorithm,
            text_recipe: EmbeddingTextRecipe::from_version(config.embedding_text_version)?,
            normalization: TextNormalizationRecipe::from_version(config.normalization_version)?,
            config,
        })
    }

    /// The exact configuration this chunker applies, including its identity fields.
    pub fn config(&self) -> &ChunkerConfig {
        &self.config
    }

    /// What this chunker resolved to, so a builder can report the implemented recipe.
    pub fn recipe(
        &self,
    ) -> (
        ChunkingAlgorithm,
        EmbeddingTextRecipe,
        TextNormalizationRecipe,
    ) {
        (self.algorithm, self.text_recipe, self.normalization)
    }

    /// Build a book's bounded chunks. An authoritative version 3 build first calls
    /// [`Self::validate_book_coverage`] to refuse a line exceeding the window budget.
    pub fn chunk_book(&self, book: &BookForIndexing) -> Vec<SemanticChunk> {
        // Exhaustive on purpose: a second algorithm has to be written here before its
        // version number can be accepted anywhere.
        match self.algorithm {
            ChunkingAlgorithm::AnchoredLine
            | ChunkingAlgorithm::AnchoredLineWindows
            | ChunkingAlgorithm::CompleteAnchoredLineWindows => self.chunk_book_anchored(book),
        }
    }

    /// The exact string `lines[index]` is embedded as, or `None` when the recipe does not
    /// embed it — the text [`Self::chunk_book`] puts in that line's chunk, prefix included.
    ///
    /// `lines` is the book's lines in order, as the index stores them, or any window of
    /// them that holds the line and its `context_window_lines` neighbours on each side
    /// (fewer only where the book ends): nothing further out ever reaches a line's text. That
    /// is what lets the application re-check one result from five stored lines rather than
    /// from the whole book.
    ///
    /// # Panics
    ///
    /// When `index` is not inside `lines`, as slice indexing does.
    ///
    /// Under version 2 as well: the first window, the key an index's column holds.
    pub fn embedded_text(&self, lines: &[LineRef<'_>], index: usize) -> Option<String> {
        match self.algorithm {
            ChunkingAlgorithm::AnchoredLine
            | ChunkingAlgorithm::AnchoredLineWindows
            | ChunkingAlgorithm::CompleteAnchoredLineWindows => self.anchored_text(lines, index),
        }
    }

    /// Main-text windows `lines[index]` is embedded as, [`Self::embedded_text`] first;
    /// empty when the line is not embedded. Takes, and panics on, the same `lines` as
    /// that. Version 3 callers must validate the configured budget through
    /// [`Self::validate_line_coverage`] before accepting these as complete. Version 4
    /// callers with separate notes use [`Self::embedded_windows_with_notes`].
    pub fn embedded_windows(&self, lines: &[LineRef<'_>], index: usize) -> Vec<EmbeddedWindow> {
        self.windows_of(lines, index)
    }

    /// Main-text windows followed by independent notes anchored to the same line.
    /// Notes shorter than `min_embeddable_chars` are skipped; each longer note is
    /// windowed on its own, so its subject never enters the main passage's context.
    /// Only embedding text version 4 enables notes. Ordinals are contiguous there,
    /// including when the main text is empty and the first note supplies window 0.
    /// Call `validate_line_coverage` at a fallible indexing boundary before accepting
    /// these bounded windows as complete.
    pub fn embedded_windows_with_notes(
        &self,
        lines: &[LineRef<'_>],
        index: usize,
        notes: &[String],
    ) -> Vec<EmbeddedWindow> {
        let mut windows = self.windows_of(lines, index);
        if self.text_recipe != EmbeddingTextRecipe::RolePrefixedMainAndNotes {
            return windows;
        }
        for note in notes {
            if note.trim().chars().count() < self.config.min_embeddable_chars {
                continue;
            }
            let note_lines = [LineRef {
                text: note,
                section: 0,
            }];
            windows.extend(self.windows_of(note_lines.as_slice(), 0));
        }
        // Keep body boundaries: runtime note keys may be reconstructed without
        // main-line neighbours. Cross-body dedup would change note ordinals.
        // The store deduplicates identical vectors globally by ChunkKey.
        windows.truncate(self.config.max_windows_per_line);
        for (ordinal, window) in windows.iter_mut().enumerate() {
            window.ordinal = ordinal as u8;
        }
        windows
    }

    fn book_line_refs<'a>(&self, book: &'a BookForIndexing) -> Vec<LineRef<'a>> {
        book.lines
            .iter()
            .map(|line| LineRef {
                text: if self.text_recipe == EmbeddingTextRecipe::RolePrefixedMainAndNotes {
                    line.semantic_text.as_deref().unwrap_or(&line.text)
                } else {
                    &line.text
                },
                section: line.section_id,
            })
            .collect()
    }

    /// Whether a line of this text is embedded with its neighbours' context: one the recipe
    /// embeds that is shorter than `min_meaningful_chars`. What a plan records as
    /// `PlanRecord::short`.
    pub fn borrows_context(&self, line_text: &str) -> bool {
        let n = line_text.trim().chars().count();
        n >= self.config.min_embeddable_chars && n < self.config.min_meaningful_chars
    }

    /// Every line's key, in order: `Some` for a line the recipe embeds, `None` for one it
    /// skips. The keys are exactly the `chunk_hash`es [`Self::chunk_book`] would give the
    /// same lines — one recipe, one implementation, used by the build machine and by the
    /// application alike.
    pub fn chunk_keys(&self, lines: &[LineRef<'_>]) -> Vec<Option<ChunkKey>> {
        (0..lines.len())
            .map(|index| {
                self.embedded_text(lines, index)
                    .map(|text| ChunkKey::of(&text))
            })
            .collect()
    }

    /// One chunk per line, anchored on the line and borrowing context when it is short.
    fn chunk_book_anchored(&self, book: &BookForIndexing) -> Vec<SemanticChunk> {
        let mut chunks = Vec::with_capacity(book.lines.len());
        // Built once per book, not per line: every chunk carries the same set.
        let facets = book.all_facets();
        let chunking_identity = self.config.identity();

        let refs = self.book_line_refs(book);
        for (i, line) in book.lines.iter().enumerate() {
            for window in self.embedded_windows_with_notes(&refs, i, &line.semantic_notes) {
                let embedded_text = window.text;
                let chunk_hash = compute_chunk_hash(&embedded_text);
                let semantic_id = compute_window_semantic_id(
                    &book.source_book_key,
                    line.line_id,
                    chunking_identity,
                    window.ordinal,
                );

                chunks.push(SemanticChunk {
                    semantic_id,
                    source_book_key: book.source_book_key.clone(),
                    source_doc_key: format!("{}:{}", book.source_book_key, line.line_id),
                    line_id: line.line_id,
                    section_id: line.section_id,
                    line_hash: line.line_hash,
                    anchor_text: line.text.clone(),
                    borrows_context: window.ordinal == 0 && self.borrows_context(refs[i].text),
                    embedding_text: embedded_text,
                    chunk_hash,
                    content_hash: book.content_fingerprint,
                    reference: line.reference.clone(),
                    segment: line.segment,
                    is_pdf: book.is_pdf,
                    title: book.title.clone(),
                    facets: facets.clone(),
                    window: window.ordinal,
                });
            }
        }

        chunks
    }

    /// Every window one line embeds as: the first is [`Self::anchored_text`]; the rest, under
    /// version 2, only for a line that stands alone and is longer than the cap.
    fn windows_of<L: Lines + ?Sized>(&self, lines: &L, index: usize) -> Vec<EmbeddedWindow> {
        let Some(first) = self.anchored_text(lines, index) else {
            return Vec::new();
        };
        let text = lines.text(index).trim();
        let n = text.chars().count();
        let mut out = vec![EmbeddedWindow {
            ordinal: 0,
            chars: 0..if self.algorithm == ChunkingAlgorithm::CompleteAnchoredLineWindows
                && n >= self.config.min_meaningful_chars
            {
                word_prefix_end(
                    &text.chars().collect::<Vec<_>>(),
                    self.config.max_chunk_chars,
                ) as u32
            } else {
                n.min(self.config.max_chunk_chars) as u32
            },
            text: first,
        }];
        if self.algorithm == ChunkingAlgorithm::AnchoredLine
            || n < self.config.min_meaningful_chars
            || n <= self.config.max_chunk_chars
        {
            return out;
        }
        let chars: Vec<char> = text.chars().collect();
        let mut keys = vec![ChunkKey::of(&out[0].text)];
        let spans_fn = if self.algorithm == ChunkingAlgorithm::CompleteAnchoredLineWindows {
            complete_window_spans
        } else {
            window_spans
        };
        let spans = spans_fn(
            &chars,
            self.config.max_chunk_chars,
            self.config.window_chars,
            self.config.window_overlap_chars,
            self.config.max_windows_per_line,
        );
        for (ordinal, (start, end)) in spans.into_iter().enumerate().skip(1) {
            let piece: String = chars[start..end].iter().collect();
            let normalized = self.normalization.apply(&piece);
            if normalized.trim().is_empty() {
                continue;
            }
            let text = self.text_recipe.passage_text(&normalized).into_owned();
            let key = ChunkKey::of(&text);
            if keys.contains(&key) {
                continue;
            }
            keys.push(key);
            out.push(EmbeddedWindow {
                ordinal: ordinal as u8,
                chars: start as u32..end as u32,
                text,
            });
        }
        out
    }

    /// What version 1 of the algorithm embeds for one line, over either shape of lines.
    ///
    /// The one implementation: [`Self::chunk_book`] and [`Self::embedded_text`] both come
    /// here, so the vectors a build produces and the keys an index computes cannot be two
    /// readings of the recipe.
    fn anchored_text<L: Lines + ?Sized>(&self, lines: &L, index: usize) -> Option<String> {
        let text = lines.text(index);
        // Trimmed, so a line made of spaces or a lone newline is skipped
        // rather than embedded: it has no tokens, and a text with no tokens
        // yields a zero vector, which is a direction-less point that matches
        // nothing and pollutes the index.
        let char_count = text.trim().chars().count();

        if char_count < self.config.min_embeddable_chars {
            return None;
        }

        let embedding_text = self.embedding_text_for(lines, index, char_count);

        let truncated_text = if self.algorithm == ChunkingAlgorithm::CompleteAnchoredLineWindows {
            let chars: Vec<char> = embedding_text.trim().chars().collect();
            chars[..word_prefix_end(&chars, self.config.max_chunk_chars)]
                .iter()
                .collect()
        } else {
            truncate_to_chars(embedding_text.trim(), self.config.max_chunk_chars)
        };
        // Normalized *before* the digest, because the digest has to describe the string
        // the model is given. Hashing the pre-normalization text would put a digest of
        // something nothing was built from into every record — the same fault
        // `chunk_hash` describing the corpus line instead of the embedded text would be.
        let normalized = self.normalization.apply(&truncated_text);
        // Judged before any role prefix: a prefix is not content, and a line with none
        // must not embed as the prefix alone.
        if normalized.trim().is_empty() {
            return None;
        }
        // The recipe's last word, after the cap and the normalization, so the content
        // is what version 1 embeds — under version 2 without the space a cap can leave
        // at its end — and is hashed as given, prefix included, because the digest
        // describes the string the model is given. See
        // `EmbeddingTextRecipe::passage_text`.
        Some(self.text_recipe.passage_text(&normalized).into_owned())
    }

    /// The content the model is given for one line, before the cap, the normalization and
    /// the recipe's role prefix.
    ///
    /// The `match` is the point: whether a title prefix or a reference prefix helps is
    /// S1's measurement, and the answer becomes another [`EmbeddingTextRecipe`] with an
    /// arm here. Only a variant with an arm can be accepted as `embedding_text_version` —
    /// which is what stops an artifact declaring a recipe nobody wrote. Version 2 shares
    /// version 1's arm on purpose: its passage is version 1's text, trimmed and prefixed
    /// afterwards.
    fn embedding_text_for<'a, L: Lines + ?Sized>(
        &self,
        lines: &'a L,
        index: usize,
        char_count: usize,
    ) -> Cow<'a, str> {
        match self.text_recipe {
            EmbeddingTextRecipe::LineOrNeighbourContext
            | EmbeddingTextRecipe::RolePrefixedLineOrNeighbourContext
            | EmbeddingTextRecipe::PardesLineOrNeighbourContext
            | EmbeddingTextRecipe::RolePrefixedMainAndNotes
            | EmbeddingTextRecipe::BerelLineOrNeighbourContext => {
                if char_count < self.config.min_meaningful_chars {
                    Cow::Owned(self.build_context_text(lines, index))
                } else {
                    Cow::Borrowed(lines.text(index))
                }
            }
        }
    }

    fn build_context_text<L: Lines + ?Sized>(&self, lines: &L, index: usize) -> String {
        let section_id = lines.section(index);

        let mut start_idx = index;
        for _ in 0..self.config.context_window_lines {
            if start_idx == 0 {
                break;
            }
            if lines.section(start_idx - 1) != section_id {
                break;
            }
            start_idx -= 1;
        }

        let mut end_idx = index;
        for _ in 0..self.config.context_window_lines {
            if end_idx + 1 >= lines.len() {
                break;
            }
            if lines.section(end_idx + 1) != section_id {
                break;
            }
            end_idx += 1;
        }

        let mut context_lines = Vec::new();
        for i in start_idx..=end_idx {
            context_lines.push(lines.text(i));
        }

        if self.algorithm == ChunkingAlgorithm::CompleteAnchoredLineWindows {
            return balanced_context_text(
                &context_lines,
                index - start_idx,
                self.config.max_chunk_chars,
            );
        }
        context_lines.join(" ")
    }

    /// Refuse a version 3 book whose text cannot fit in the configured window budget.
    /// Call this at a fallible corpus/build boundary before publishing `chunk_book`'s
    /// chunks. Legacy versions intentionally retain their historical bounded coverage.
    pub fn validate_book_coverage(&self, book: &BookForIndexing) -> Result<(), ArtifactError> {
        let refs = self.book_line_refs(book);
        for (index, line) in book.lines.iter().enumerate() {
            if self.text_recipe == EmbeddingTextRecipe::RolePrefixedMainAndNotes
                && !book.is_pdf
                && line.semantic_text.is_none()
            {
                return Err(ArtifactError::IncompleteLineCoverage {
                    reason: format!("book {} line {}: embedding_text_version 4 requires an explicit prepared semantic_text projection", book.source_book_key, line.line_id),
                });
            }
            self.validate_line_coverage(&refs, index, &line.semantic_notes)
                .map_err(|error| ArtifactError::IncompleteLineCoverage {
                    reason: format!(
                        "book {} line {}: {error}",
                        book.source_book_key, line.line_id
                    ),
                })?;
        }
        Ok(())
    }

    /// Check main text and separate notes against the complete recipe's window
    /// budget. Exposed for an index that has a line and its neighbour slice rather
    /// than a whole `BookForIndexing`.
    pub fn validate_line_coverage(
        &self,
        lines: &[LineRef<'_>],
        index: usize,
        notes: &[String],
    ) -> Result<(), ArtifactError> {
        if self.algorithm != ChunkingAlgorithm::CompleteAnchoredLineWindows {
            return Ok(());
        }
        let mut count = 0;
        let inputs = std::iter::once(lines[index].text).chain(
            notes
                .iter()
                .filter(|note| {
                    self.text_recipe == EmbeddingTextRecipe::RolePrefixedMainAndNotes
                        && note.trim().chars().count() >= self.config.min_embeddable_chars
                })
                .map(String::as_str),
        );
        for text in inputs {
            let chars: Vec<char> = text.trim().chars().collect();
            if chars.len() < self.config.min_embeddable_chars {
                continue;
            }
            let spans = if chars.len() < self.config.min_meaningful_chars {
                vec![(0, chars.len().min(self.config.max_chunk_chars))]
            } else {
                complete_window_spans(
                    &chars,
                    self.config.max_chunk_chars,
                    self.config.window_chars,
                    self.config.window_overlap_chars,
                    self.config.max_windows_per_line,
                )
            };
            count += spans.len();
            let covered = spans.last().map_or(0, |(_, end)| *end);
            if covered < chars.len() || count > self.config.max_windows_per_line {
                return Err(ArtifactError::IncompleteLineCoverage {
                    reason: format!(
                        "requires more than {} windows for the main text and notes: {} of {} characters covered; split the source line or increase the window budget (at most 255)",
                        self.config.max_windows_per_line, covered, chars.len(),
                    ),
                });
            }
        }
        Ok(())
    }
}

/// The two shapes a book's lines arrive in: a builder's [`BookLine`]s, and the
/// [`LineRef`]s an index hands over from what it stores. The recipe reads a line's text,
/// its section, and how many lines there are — nothing else, which is why one
/// implementation serves both.
trait Lines {
    fn len(&self) -> usize;
    fn text(&self, index: usize) -> &str;
    fn section(&self, index: usize) -> u64;
}

impl Lines for [BookLine] {
    fn len(&self) -> usize {
        <[BookLine]>::len(self)
    }
    fn text(&self, index: usize) -> &str {
        &self[index].text
    }
    fn section(&self, index: usize) -> u64 {
        self[index].section_id
    }
}

impl Lines for [LineRef<'_>] {
    fn len(&self) -> usize {
        <[LineRef<'_>]>::len(self)
    }
    fn text(&self, index: usize) -> &str {
        self[index].text
    }
    fn section(&self, index: usize) -> u64 {
        self[index].section
    }
}

pub fn compute_semantic_id(source_book_key: &str, line_id: u64, chunking_identity: u64) -> String {
    use std::fmt::Write;
    let mut hasher = Sha256::new();
    hasher.update(source_book_key.as_bytes());
    hasher.update(b":");
    hasher.update(line_id.to_string().as_bytes());
    hasher.update(b":");
    hasher.update(chunking_identity.to_string().as_bytes());

    let result = hasher.finalize();
    let mut hex = String::with_capacity(32);
    for b in &result[..16] {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// [`compute_semantic_id`] for one window of a line; window 0's id is the line's
/// [`compute_semantic_id`] itself.
pub fn compute_window_semantic_id(
    source_book_key: &str,
    line_id: u64,
    chunking_identity: u64,
    window: u8,
) -> String {
    if window == 0 {
        return compute_semantic_id(source_book_key, line_id, chunking_identity);
    }
    use std::fmt::Write;
    let mut hasher = Sha256::new();
    hasher.update(source_book_key.as_bytes());
    hasher.update(format!(":{line_id}:{chunking_identity}#{window}").as_bytes());
    let mut hex = String::with_capacity(32);
    for b in &hasher.finalize()[..16] {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// Keep the full anchor, spending the remaining character budget on the nearest
/// text on either side. Reading order is preserved; preceding context is kept from
/// its end, following context from its beginning.
fn balanced_context_text(lines: &[&str], anchor: usize, cap: usize) -> String {
    let center = lines[anchor].trim();
    let center_len = center.chars().count();
    if center_len >= cap {
        let chars: Vec<char> = center.chars().collect();
        return chars[..word_prefix_end(&chars, cap)].iter().collect();
    }
    let before: Vec<char> = lines[..anchor].join(" ").trim().chars().collect();
    let after: Vec<char> = lines[anchor + 1..].join(" ").trim().chars().collect();
    let remaining = cap - center_len;
    let preceding = |budget: usize| -> String {
        if budget <= 1 || before.is_empty() {
            return String::new();
        }
        let mut start = before.len().saturating_sub(budget - 1);
        if start > 0 && !before[start - 1].is_whitespace() {
            if let Some(space) = (start..before.len()).find(|&i| before[i].is_whitespace()) {
                start = space + 1;
            }
        }
        before[start..]
            .iter()
            .collect::<String>()
            .trim()
            .to_string()
    };
    let following = |budget: usize| -> String {
        if budget <= 1 || after.is_empty() {
            return String::new();
        }
        after[..word_prefix_end(&after, budget - 1)]
            .iter()
            .collect::<String>()
            .trim()
            .to_string()
    };
    let cost = |text: &str| text.chars().count() + usize::from(!text.is_empty());
    let mut left = preceding(remaining / 2);
    let mut right = following(remaining - cost(&left));
    left = preceding(remaining - cost(&right));
    right = following(remaining - cost(&left));
    [left.as_str(), center, right.as_str()]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// End a prefix at whitespace when a word fits. An individual word longer than
/// the cap must still be split to guarantee progress and bound every model input.
fn word_prefix_end(chars: &[char], cap: usize) -> usize {
    if chars.len() <= cap {
        return chars.len();
    }
    if cap == 0 {
        return 0;
    }
    if chars[cap].is_whitespace() || chars[cap - 1].is_whitespace() {
        return cap;
    }
    (1..cap)
        .rev()
        .find(|&at| chars[at].is_whitespace())
        .unwrap_or(cap)
}

/// Version 3's sequential, gap-free windows. Their configured bound is checked
/// by `validate_book_coverage` before an authoritative build is accepted.
pub(crate) fn complete_window_spans(
    chars: &[char],
    first: usize,
    length: usize,
    overlap: usize,
    max_windows: usize,
) -> Vec<(usize, usize)> {
    let initial = complete_spans_with_overlap(chars, first, length, overlap, max_windows);
    if initial.last().is_some_and(|(_, end)| *end >= chars.len()) || max_windows <= 1 {
        return initial;
    }
    let first_end = word_prefix_end(chars, first);
    let capacity = first_end.saturating_add(length.saturating_mul(max_windows - 1));
    if chars.len() > capacity {
        return initial;
    }
    // Spend overlap only when the whole line still fits. The first attempt preserves
    // the measured overlap; very long lines reduce it instead of dropping their tail.
    let reduced = overlap.min((capacity - chars.len()) / (max_windows - 1));
    let adapted = complete_spans_with_overlap(chars, first, length, reduced, max_windows);
    if adapted.last().is_some_and(|(_, end)| *end >= chars.len()) {
        return adapted;
    }
    // Word-boundary snapping can consume the remaining slack. Keep a boundary when
    // possible, but spend the available cap when necessary to fit the remaining text.
    let mut out = vec![(0, first_end)];
    while let Some(&(_, start)) = out.last() {
        if start >= chars.len() || out.len() >= max_windows {
            break;
        }
        let remaining = max_windows - out.len();
        let minimum_end = chars
            .len()
            .saturating_sub(length.saturating_mul(remaining - 1));
        let natural_end = start + word_prefix_end(&chars[start..], length);
        let end = if natural_end >= minimum_end && natural_end > start {
            natural_end
        } else {
            start.saturating_add(length).min(chars.len())
        };
        out.push((start, end));
    }
    out
}

fn complete_spans_with_overlap(
    chars: &[char],
    first: usize,
    length: usize,
    overlap: usize,
    max_windows: usize,
) -> Vec<(usize, usize)> {
    let mut out = vec![(0, word_prefix_end(chars, first))];
    while let Some(&(previous_start, previous_end)) = out.last() {
        if previous_end >= chars.len() || out.len() >= max_windows {
            break;
        }
        let mut start = previous_end.saturating_sub(overlap).max(previous_start + 1);
        if start > 0 && !chars[start - 1].is_whitespace() {
            if let Some(space) = (start..previous_end).find(|&at| chars[at].is_whitespace()) {
                start = space + 1;
            }
        }
        // A very long word following a short prefix must move beyond the previous
        // endpoint even when its nearest whitespace lies in the overlap itself.
        let mut end = start + word_prefix_end(&chars[start..], length);
        if end <= previous_end {
            start = previous_end;
            end = start + word_prefix_end(&chars[start..], length);
        }
        if end <= previous_end {
            break;
        }
        out.push((start, end));
    }
    out
}

/// A long line's window spans in characters: `[0, first)`, then `length` each overlapping by
/// `overlap`, snapped to word boundaries — exactly as the quality measurement computed them.
pub(crate) fn window_spans(
    chars: &[char],
    first: usize,
    length: usize,
    overlap: usize,
    max_windows: usize,
) -> Vec<(usize, usize)> {
    let n = chars.len();
    let mut out = vec![(0, n.min(first))];
    while let Some(&(previous_start, previous_end)) = out.last() {
        if previous_end >= n || out.len() >= max_windows {
            break;
        }
        let mut start = previous_end.saturating_sub(overlap).max(previous_start + 1);
        if chars[start - 1] != ' ' {
            if let Some(space) = (start..previous_end).find(|&at| chars[at] == ' ') {
                start = space + 1;
            }
        }
        let mut end = n.min(start + length);
        if end < n {
            let from = start + length / 2;
            if from <= end {
                if let Some(space) = (from..=end).rev().find(|&at| chars[at] == ' ') {
                    end = space;
                }
            }
        }
        out.push((start, end));
    }
    out
}

/// 32 lowercase hex digits: [`ChunkKey::of`] the embedded text, as the records have always
/// carried it.
pub fn compute_chunk_hash(text: &str) -> String {
    ChunkKey::of(text).to_hex()
}

pub fn truncate_to_chars(s: &str, max_chars: usize) -> String {
    // Single-pass: find byte index of the max_chars-th character
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => s[..byte_idx].to_string(),
        None => s.to_string(), // string is shorter than max_chars
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every test here drives a configuration this build implements, so the resolution
    /// [`Chunker::new`] performs is not what any of them is about.
    fn chunker(config: ChunkerConfig) -> Chunker {
        Chunker::new(config).expect("the default recipe is implemented")
    }

    fn dummy_book(lines: Vec<(u64, &str)>) -> BookForIndexing {
        BookForIndexing {
            source_book_key: "book1.txt".to_string(),
            title: "Test".to_string(),
            content_fingerprint: 100,
            is_pdf: false,
            topics: String::new(),
            extra_facets: vec![],
            lines: lines
                .into_iter()
                .enumerate()
                .map(|(i, (sec, txt))| BookLine {
                    semantic_text: None,
                    semantic_notes: Vec::new(),
                    line_id: i as u64 + 1,
                    section_id: sec,
                    text: txt.to_string(),
                    line_hash: 100,
                    reference: format!("Ref {i}"),
                    segment: i as u64,
                })
                .collect(),
        }
    }

    #[test]
    fn skips_very_short_lines() {
        let chunker = chunker(ChunkerConfig::default());
        let book = dummy_book(vec![(1, "a"), (1, "ab"), (1, "abcde")]);
        let chunks = chunker.chunk_book(&book);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].line_id, 3);
    }

    #[test]
    fn long_lines_stand_alone() {
        let chunker = chunker(ChunkerConfig::default());
        let book = dummy_book(vec![(
            1,
            "This is a very long line that exceeds twenty characters.",
        )]);
        let chunks = chunker.chunk_book(&book);
        assert_eq!(chunks.len(), 1);
        assert_eq!(
            chunks[0].embedding_text,
            "This is a very long line that exceeds twenty characters."
        );
    }

    /// A line of blanks passes a raw character count but has no tokens, so it
    /// would embed to a zero vector — a point with no direction that matches
    /// nothing. It must never reach the model.
    #[test]
    fn skips_lines_that_are_only_whitespace() {
        let chunker = chunker(ChunkerConfig::default());
        let book = dummy_book(vec![
            (1, "          "),
            (1, "\t\t\n  "),
            (1, "\u{00a0}\u{00a0}\u{00a0}\u{00a0}\u{00a0}\u{00a0}"),
            (1, "שורה אמיתית עם תוכן"),
        ]);

        let chunks = chunker.chunk_book(&book);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].line_id, 4);
        assert!(!chunks[0].embedding_text.trim().is_empty());
    }

    /// A short line surrounded only by blank lines must not produce an empty
    /// chunk through the context path either.
    #[test]
    fn a_short_line_whose_only_context_is_blank_still_embeds_its_own_text() {
        let chunker = chunker(ChunkerConfig::default());
        let book = dummy_book(vec![(1, "     "), (1, "אמת ויציב"), (1, "     ")]);

        let chunks = chunker.chunk_book(&book);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].line_id, 2);
        assert!(chunks[0].embedding_text.contains("אמת ויציב"));
        assert!(!chunks[0].embedding_text.trim().is_empty());
    }

    #[test]
    fn short_lines_borrow_context_from_the_same_section_only() {
        let chunker = chunker(ChunkerConfig::default());
        let book = dummy_book(vec![
            (1, "סוף הסעיף הקודם עם מספיק תווים"),
            (2, "פתיחת הסעיף החדש עם מספיק תווים"),
            (2, "אמת ויציב"),
            (2, "המשך הסעיף החדש עם מספיק תווים"),
        ]);

        let chunks = chunker.chunk_book(&book);
        let short = chunks
            .iter()
            .find(|c| c.line_id == 3)
            .expect("the short line is still chunked");

        assert!(short.embedding_text.contains("אמת ויציב"));
        assert!(short.embedding_text.contains("פתיחת הסעיף החדש"));
        assert!(short.embedding_text.contains("המשך הסעיף החדש"));
        assert!(
            !short.embedding_text.contains("סוף הסעיף הקודם"),
            "context must not cross a section boundary"
        );
        assert_eq!(
            short.anchor_text, "אמת ויציב",
            "the anchor stays the line itself, only the embedded text grows"
        );
    }

    #[test]
    fn embedding_text_is_truncated_on_character_boundaries() {
        let chunker = chunker(ChunkerConfig {
            max_chunk_chars: 10,
            ..Default::default()
        });
        // Hebrew is multi-byte: truncating by bytes would split a character.
        let book = dummy_book(vec![(1, "אבגדהוזחטיכלמנסעפצקרשת")]);

        let chunks = chunker.chunk_book(&book);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].embedding_text.chars().count(), 10);
        assert_eq!(chunks[0].embedding_text, "אבגדהוזחטי");
    }

    #[test]
    fn semantic_ids_are_stable_and_unique_per_line_and_version() {
        let a = compute_semantic_id("book.txt", 1, 1);
        assert_eq!(a, compute_semantic_id("book.txt", 1, 1), "must be stable");
        assert_eq!(a.len(), 32);

        assert_ne!(a, compute_semantic_id("book.txt", 2, 1), "line must matter");
        assert_ne!(
            a,
            compute_semantic_id("other.txt", 1, 1),
            "book must matter"
        );
        assert_ne!(
            a,
            compute_semantic_id("book.txt", 1, 2),
            "chunking version must matter"
        );
    }

    /// The id must not be forgeable by shifting the separator: `("a:1", 1)` and
    /// `("a", 11)` would collide under naive concatenation.
    #[test]
    fn semantic_id_components_cannot_bleed_into_each_other() {
        assert_ne!(
            compute_semantic_id("book.txt", 11, 1),
            compute_semantic_id("book.txt", 1, 11)
        );
    }

    #[test]
    fn chunk_hash_tracks_the_embedded_text_not_the_source_line() {
        let chunker = chunker(ChunkerConfig::default());
        let book = dummy_book(vec![(1, "שורה ראשונה עם מספיק תווים כדי לעמוד לבד")]);
        let chunks = chunker.chunk_book(&book);

        assert_eq!(
            chunks[0].chunk_hash,
            compute_chunk_hash(&chunks[0].embedding_text)
        );
        assert_ne!(
            compute_chunk_hash("א"),
            compute_chunk_hash("ב"),
            "different text must hash differently"
        );
    }

    #[test]
    fn every_chunk_carries_its_books_metadata() {
        let chunker = chunker(ChunkerConfig::default());
        let mut book = dummy_book(vec![(7, "שורה ארוכה דיה כדי לעמוד בפני עצמה")]);
        book.title = "ספר הבדיקה".to_string();
        book.topics = "/מקרא/תורה".to_string();
        book.extra_facets = vec![
            "/author/מחבר ראשון".to_string(),
            "/author/מחבר שני".to_string(),
        ];
        book.is_pdf = true;

        let chunks = chunker.chunk_book(&book);
        assert_eq!(chunks.len(), 1);
        let chunk = &chunks[0];
        assert_eq!(chunk.title, "ספר הבדיקה");
        // Sorted: the order of facets carries no meaning, and canonicalizing it
        // is what keeps two descriptions of the same book fingerprinting alike.
        assert_eq!(
            chunk.facets,
            vec![
                "/author/מחבר ראשון".to_string(),
                "/author/מחבר שני".to_string(),
                "/מקרא/תורה".to_string(),
            ],
            "every facet of the book must reach the chunk, including both authors"
        );
        assert!(chunk.is_pdf);
        assert_eq!(chunk.section_id, 7);
        assert_eq!(chunk.content_hash, book.content_fingerprint);
        assert_eq!(chunk.source_book_key, book.source_book_key);
        assert_eq!(chunk.source_doc_key, "book1.txt:1");
    }

    /// A book that exercises every branch of version 1: a line standing alone, a short
    /// line borrowing its neighbours, a line too short to embed, and a line cut by the
    /// character cap.
    fn every_branch_book() -> BookForIndexing {
        dummy_book(vec![
            (1, "a line that stands alone"),
            (1, "short one"),
            (1, "no"),
            (2, "abcdefghijklmnopqrstuvwxyz0123456789"),
        ])
    }

    /// Version 1 is byte-identical to the recipe as it was before a second version
    /// existed. The expected texts are written out, and their digests were computed
    /// outside this crate (Python's hashlib), so neither can drift with the code.
    #[test]
    fn version_one_embeds_exactly_what_it_always_has() {
        let chunker = chunker(ChunkerConfig {
            max_chunk_chars: 30,
            ..ChunkerConfig::default()
        });
        let chunks = chunker.chunk_book(&every_branch_book());
        let produced: Vec<(u64, &str, &str)> = chunks
            .iter()
            .map(|c| (c.line_id, c.embedding_text.as_str(), c.chunk_hash.as_str()))
            .collect();
        assert_eq!(
            produced,
            vec![
                (
                    1,
                    "a line that stands alone",
                    "d5e703cd670772730f9f85bd4e17353c"
                ),
                // Borrowed from both neighbours in its section, then capped at 30.
                (
                    2,
                    "a line that stands alone short",
                    "2b7b0d10688b8fdebefd9b9d5b132a17"
                ),
                (
                    4,
                    "abcdefghijklmnopqrstuvwxyz0123",
                    "0bf245c7abbd87326a228aa4178257fb"
                ),
            ]
        );
    }

    /// Version 2 is version 1's text, trimmed, with `[PASSAGE] ` in front, once, on every
    /// chunk — the same lines, the cap spent on content, the digest over what the model is
    /// given.
    #[test]
    fn version_two_prefixes_every_passage_once_and_changes_nothing_else() {
        let v1 = chunker(ChunkerConfig {
            max_chunk_chars: 30,
            ..ChunkerConfig::default()
        });
        let v2 = chunker(ChunkerConfig {
            max_chunk_chars: 30,
            embedding_text_version: EmbeddingTextRecipe::RolePrefixedLineOrNeighbourContext
                .version(),
            ..ChunkerConfig::default()
        });
        let book = every_branch_book();
        let (before, after) = (v1.chunk_book(&book), v2.chunk_book(&book));

        assert_eq!(
            before.len(),
            after.len(),
            "the prefix decides no line's fate"
        );
        for (old, new) in before.iter().zip(&after) {
            assert_eq!(new.line_id, old.line_id);
            assert_eq!(
                new.embedding_text,
                format!("[PASSAGE] {}", old.embedding_text.trim()),
                "line {}",
                old.line_id
            );
            assert_eq!(new.embedding_text.matches("[PASSAGE]").count(), 1);
            assert_eq!(new.chunk_hash, compute_chunk_hash(&new.embedding_text));
            assert_ne!(new.chunk_hash, old.chunk_hash);
            assert_eq!(
                new.anchor_text, old.anchor_text,
                "the anchor is the line itself"
            );
            // The identity folds the version in, so the two never share an id.
            assert_ne!(new.semantic_id, old.semantic_id);
        }
    }

    /// The character cap can end a line on a space. Version 1 embeds that space, as it
    /// always has; version 2 does not — the space would reach a Metaspace tokenizer as a
    /// lone `▁` — and its digest describes the text without it, since that is what the
    /// model is given.
    #[test]
    fn version_two_drops_the_space_a_truncation_leaves_and_version_one_keeps_it() {
        let config = |embedding_text_version| ChunkerConfig {
            max_chunk_chars: 11,
            embedding_text_version,
            ..ChunkerConfig::default()
        };
        // Long enough to stand alone, and cut by the cap right after a space.
        let book = dummy_book(vec![(1, "abcdefghij klmnopqrstuvwxyz0123")]);

        let v1 = chunker(config(1)).chunk_book(&book);
        assert_eq!(
            v1[0].embedding_text, "abcdefghij ",
            "version 1 is unchanged"
        );

        let v2 = chunker(config(2)).chunk_book(&book);
        assert_eq!(v2[0].embedding_text, "[PASSAGE] abcdefghij");
        assert_eq!(v2[0].chunk_hash, compute_chunk_hash("[PASSAGE] abcdefghij"));
    }

    /// A line whose text already reads like a prefix is content: it is embedded with the
    /// role prefix in front of it, not instead of it.
    #[test]
    fn a_line_that_looks_like_a_prefix_is_still_content() {
        let v2 = chunker(ChunkerConfig {
            embedding_text_version: 2,
            ..ChunkerConfig::default()
        });
        let chunks = v2.chunk_book(&dummy_book(vec![(1, "[PASSAGE] a line about passages")]));
        assert_eq!(
            chunks[0].embedding_text,
            "[PASSAGE] [PASSAGE] a line about passages"
        );
    }

    #[test]
    fn an_empty_book_yields_no_chunks() {
        let chunker = chunker(ChunkerConfig::default());
        assert!(chunker.chunk_book(&dummy_book(vec![])).is_empty());
    }

    #[test]
    fn truncate_to_chars_handles_boundaries() {
        assert_eq!(truncate_to_chars("", 5), "");
        assert_eq!(truncate_to_chars("abc", 5), "abc");
        assert_eq!(truncate_to_chars("abcde", 5), "abcde");
        assert_eq!(truncate_to_chars("abcdef", 5), "abcde");
        assert_eq!(truncate_to_chars("שלום", 0), "");
        assert_eq!(truncate_to_chars("שלום עולם", 4), "שלום");
    }

    // ── one recipe, two entry points ──

    /// The recipe as it was written before [`Chunker::embedded_text`] existed, kept
    /// verbatim as the oracle the shared core is held to. The point of the property tests
    /// below is that the core *is not* this code: a refactor that changed one character of
    /// what a line embeds as fails here, on random books, before any key ships.
    fn reference_chunk_texts(
        config: &ChunkerConfig,
        book: &BookForIndexing,
    ) -> Vec<(usize, String)> {
        let text_recipe = EmbeddingTextRecipe::from_version(config.embedding_text_version).unwrap();
        let normalization =
            TextNormalizationRecipe::from_version(config.normalization_version).unwrap();
        let mut out = Vec::new();
        for (i, line) in book.lines.iter().enumerate() {
            let char_count = line.text.trim().chars().count();
            if char_count < config.min_embeddable_chars {
                continue;
            }
            let embedding_text = if char_count < config.min_meaningful_chars {
                let section_id = line.section_id;
                let mut start_idx = i;
                for _ in 0..config.context_window_lines {
                    if start_idx == 0 || book.lines[start_idx - 1].section_id != section_id {
                        break;
                    }
                    start_idx -= 1;
                }
                let mut end_idx = i;
                for _ in 0..config.context_window_lines {
                    if end_idx + 1 >= book.lines.len()
                        || book.lines[end_idx + 1].section_id != section_id
                    {
                        break;
                    }
                    end_idx += 1;
                }
                (start_idx..=end_idx)
                    .map(|j| book.lines[j].text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                line.text.clone()
            };
            let truncated = truncate_to_chars(embedding_text.trim(), config.max_chunk_chars);
            let normalized = normalization.apply(&truncated);
            if normalized.trim().is_empty() {
                continue;
            }
            out.push((i, text_recipe.passage_text(&normalized).into_owned()));
        }
        out
    }

    /// splitmix64: a few lines of deterministic randomness, so a failing book can be
    /// reproduced from its seed.
    struct Random(u64);
    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound.max(1)
        }
    }

    /// A line of the kinds a book holds: blank, whitespace only, a few letters, a sentence,
    /// and now and then one long enough for the 512-character cap.
    fn random_line(random: &mut Random) -> String {
        const PIECES: [&str; 12] = [
            "א",
            "בראשית",
            "ברא",
            " ",
            "  ",
            "\t",
            "\u{00a0}",
            "abc",
            "שלום עולם",
            ".",
            "׃",
            "x",
        ];
        let length = match random.below(10) {
            0 => 0,
            1 => 1,
            2..=5 => random.below(6) as usize,
            6..=8 => 4 + random.below(16) as usize,
            _ => 120 + random.below(200) as usize,
        };
        (0..length)
            .map(|_| PIECES[random.below(PIECES.len() as u64) as usize])
            .collect()
    }

    fn random_book(random: &mut Random) -> BookForIndexing {
        let lines = random.below(40) as usize;
        let mut section = 1u64;
        let mut book = dummy_book(Vec::new());
        for i in 0..lines {
            // Section edges as the index makes them: a run of lines, then a new heading.
            if random.below(5) == 0 {
                section += 1 + random.below(3);
            }
            book.lines.push(BookLine {
                semantic_text: None,
                semantic_notes: Vec::new(),
                line_id: i as u64 + 1,
                section_id: section,
                text: random_line(random),
                line_hash: 0,
                reference: String::new(),
                segment: i as u64,
            });
        }
        book
    }

    fn random_config(random: &mut Random) -> ChunkerConfig {
        if random.below(3) == 0 {
            return ChunkerConfig {
                embedding_text_version: 1 + random.below(2) as u32,
                ..ChunkerConfig::default()
            };
        }
        ChunkerConfig {
            min_meaningful_chars: random.below(30) as usize,
            context_window_lines: random.below(4) as usize,
            max_chunk_chars: 1 + random.below(600) as usize,
            min_embeddable_chars: random.below(8) as usize,
            embedding_text_version: 1 + random.below(2) as u32,
            ..ChunkerConfig::default()
        }
    }

    fn line_refs(book: &BookForIndexing) -> Vec<LineRef<'_>> {
        book.lines
            .iter()
            .map(|line| LineRef {
                text: &line.text,
                section: line.section_id,
            })
            .collect()
    }

    /// The property S1 promises the application: over random books — blank lines, section
    /// edges, the cap, short lines borrowing context — `chunk_keys` and `embedded_text`
    /// reproduce `chunk_book` exactly, and `chunk_book` reproduces the recipe as it was
    /// written before either existed.
    #[test]
    fn keys_and_texts_reproduce_chunk_book_on_random_books() {
        let mut random = Random(0x0715_2026);
        let mut embedded = 0usize;
        let mut skipped = 0usize;
        for case in 0..3000 {
            let config = random_config(&mut random);
            let book = random_book(&mut random);
            let chunker = chunker(config.clone());
            let refs = line_refs(&book);

            let expected = reference_chunk_texts(&config, &book);
            let chunks = chunker.chunk_book(&book);
            assert_eq!(chunks.len(), expected.len(), "case {case}: {config:?}");
            for (chunk, (index, text)) in chunks.iter().zip(&expected) {
                assert_eq!(chunk.line_id, book.lines[*index].line_id, "case {case}");
                assert_eq!(&chunk.embedding_text, text, "case {case}, line {index}");
                assert_eq!(chunk.chunk_hash, compute_chunk_hash(text), "case {case}");
            }

            let keys = chunker.chunk_keys(&refs);
            assert_eq!(keys.len(), book.lines.len());
            let mut expected = expected.iter().peekable();
            for (index, key) in keys.iter().enumerate() {
                let text = chunker.embedded_text(&refs, index);
                match expected.next_if(|(at, _)| *at == index) {
                    Some((_, want)) => {
                        embedded += 1;
                        assert_eq!(text.as_deref(), Some(want.as_str()), "case {case}");
                        assert_eq!(*key, Some(ChunkKey::of(want)), "case {case}");
                        assert_eq!(key.unwrap().to_hex(), compute_chunk_hash(want));
                    }
                    None => {
                        skipped += 1;
                        assert_eq!(text, None, "case {case}, line {index}");
                        assert_eq!(*key, None, "case {case}, line {index}");
                    }
                }
            }
        }
        // Both branches were exercised in earnest, or the property proved little.
        assert!(
            embedded > 10_000 && skipped > 10_000,
            "{embedded} / {skipped}"
        );
    }

    /// What the application relies on to verify a result: the line and its
    /// `context_window_lines` neighbours on each side are all a line's text depends on.
    #[test]
    fn a_window_of_neighbours_gives_the_same_text_as_the_whole_book() {
        let mut random = Random(0x5EED);
        for case in 0..2000 {
            let config = random_config(&mut random);
            let book = random_book(&mut random);
            let chunker = chunker(config.clone());
            let refs = line_refs(&book);
            let reach = config.context_window_lines;
            for index in 0..refs.len() {
                let low = index.saturating_sub(reach);
                let high = (index + reach).min(refs.len() - 1);
                assert_eq!(
                    chunker.embedded_text(&refs[low..=high], index - low),
                    chunker.embedded_text(&refs, index),
                    "case {case}, line {index}"
                );
            }
        }
    }

    /// The production recipe on a fixed book, against digests Python's hashlib computed: a
    /// line alone, a short line with context, a line cut at the cap, blank lines skipped.
    #[test]
    fn the_production_recipe_keys_a_fixed_book_as_python_does() {
        let chunker = chunker(ChunkerConfig {
            embedding_text_version: 2,
            max_chunk_chars: 30,
            ..ChunkerConfig::default()
        });
        let book = every_branch_book();
        let refs = line_refs(&book);
        let keys: Vec<Option<String>> = chunker
            .chunk_keys(&refs)
            .into_iter()
            .map(|key| key.map(ChunkKey::to_hex))
            .collect();
        assert_eq!(
            keys,
            vec![
                Some("0429557a367f9f5e6681647f940ff66e".to_string()),
                Some(compute_chunk_hash(
                    "[PASSAGE] a line that stands alone short"
                )),
                None,
                Some(compute_chunk_hash(
                    "[PASSAGE] abcdefghijklmnopqrstuvwxyz0123"
                )),
            ]
        );
    }

    // ── long-line windows ──

    const PUBLISHED_CHUNKING_IDENTITY: u64 = 2_685_558_872_390_372_738;

    fn family(dir: &str) -> (ChunkerConfig, serde_json::Value) {
        let path = format!("{}/config/models/{dir}", env!("CARGO_MANIFEST_DIR"));
        let read = |name: &str| std::fs::read_to_string(format!("{path}/{name}")).unwrap();
        (
            serde_json::from_str(&read("chunking.json")).unwrap(),
            serde_json::from_str(&read("model.json")).unwrap(),
        )
    }

    fn windows_config() -> ChunkerConfig {
        family("meivin-round2-windows-onnx").0
    }

    /// The production family keeps its identity; the windows family declares its own recipe's
    /// and differs from the production family in nothing else.
    #[test]
    fn the_windows_family_is_the_published_one_with_windows() {
        let (published, published_model) = family("meivin-round2-onnx");
        assert_eq!(published.identity(), PUBLISHED_CHUNKING_IDENTITY);
        assert_eq!(published.anchor(), published);

        let (windows, mut model) = family("meivin-round2-windows-onnx");
        Chunker::new(windows.clone()).unwrap();
        assert_eq!(model["chunking_identity"], windows.identity());
        assert_ne!(windows.identity(), PUBLISHED_CHUNKING_IDENTITY);
        assert_eq!(windows.anchor(), published);
        assert_eq!(windows.anchor().identity(), PUBLISHED_CHUNKING_IDENTITY);
        model["chunking_identity"] = published_model["chunking_identity"].clone();
        assert_eq!(model, published_model);
    }

    /// A version 1 configuration is read and written without the window fields, so its
    /// file and its identity are what they were.
    #[test]
    fn version_one_serializes_without_window_fields() {
        let json = serde_json::to_string(&ChunkerConfig::default()).unwrap();
        for field in [
            "window_chars",
            "window_overlap_chars",
            "max_windows_per_line",
        ] {
            assert!(!json.contains(field), "{json}");
        }
        assert_eq!(
            serde_json::from_str::<ChunkerConfig>(&json).unwrap(),
            ChunkerConfig::default()
        );
    }

    #[test]
    fn an_inconsistent_windows_configuration_is_refused() {
        let windows = windows_config();
        for (field, config) in [
            (
                "window_chars",
                ChunkerConfig {
                    window_chars: 0,
                    ..windows.clone()
                },
            ),
            (
                "max_windows_per_line",
                ChunkerConfig {
                    max_windows_per_line: 0,
                    ..windows.clone()
                },
            ),
            (
                "window_overlap_chars",
                ChunkerConfig {
                    window_overlap_chars: 256,
                    ..windows.clone()
                },
            ),
            (
                "max_windows_per_line",
                ChunkerConfig {
                    max_windows_per_line: 256,
                    ..windows.clone()
                },
            ),
            (
                "window_chars",
                ChunkerConfig {
                    chunking_version: 1,
                    ..windows.clone()
                },
            ),
        ] {
            match Chunker::new(config) {
                Err(ArtifactError::UnsupportedRecipeVersion { field: named, .. }) => {
                    assert_eq!(named, field)
                }
                other => panic!("{field}: expected a refusal, got {:?}", other.err()),
            }
        }
    }

    /// Window 0 is exactly what version 1 embeds, on the fixed book and on random ones —
    /// text, key and semantic id — and nothing but long lines gains windows.
    #[test]
    fn the_first_window_is_what_version_one_embeds() {
        let mut random = Random(0x00C0_FFEE);
        let books = std::iter::once(every_branch_book())
            .chain((0..1500).map(|_| random_book(&mut random)))
            .collect::<Vec<_>>();
        for windows in [
            windows_config(),
            ChunkerConfig {
                max_chunk_chars: 30,
                window_chars: 20,
                window_overlap_chars: 5,
                max_windows_per_line: 4,
                ..windows_config()
            },
        ] {
            let v1 = chunker(windows.anchor());
            let v2 = chunker(windows.clone());
            for (case, book) in books.iter().enumerate() {
                let before = v1.chunk_book(book);
                let after = v2.chunk_book(book);
                let firsts: Vec<&SemanticChunk> =
                    after.iter().filter(|chunk| chunk.window == 0).collect();
                assert_eq!(firsts.len(), before.len(), "case {case}");
                for (old, new) in before.iter().zip(firsts) {
                    assert_eq!(new.line_id, old.line_id);
                    assert_eq!(new.embedding_text, old.embedding_text, "case {case}");
                    assert_eq!(new.chunk_hash, old.chunk_hash);
                    assert_eq!(
                        new.semantic_id,
                        compute_semantic_id(&book.source_book_key, new.line_id, windows.identity())
                    );
                }
                let refs = line_refs(book);
                for chunk in after.iter().filter(|chunk| chunk.window > 0) {
                    let index = book
                        .lines
                        .iter()
                        .position(|line| line.line_id == chunk.line_id)
                        .unwrap();
                    let n = book.lines[index].text.trim().chars().count();
                    assert!(n > windows.max_chunk_chars && n >= windows.min_meaningful_chars);
                    assert!(usize::from(chunk.window) < windows.max_windows_per_line);
                    assert_eq!(
                        v2.embedded_text(&refs, index).as_deref(),
                        v1.embedded_text(&refs, index).as_deref()
                    );
                }
                let ids: std::collections::HashSet<&str> = after
                    .iter()
                    .map(|chunk| chunk.semantic_id.as_str())
                    .collect();
                assert_eq!(ids.len(), after.len(), "case {case}: ids are unique");
            }
        }
    }

    fn one_line_windows(text: &str) -> Vec<EmbeddedWindow> {
        let book = dummy_book(vec![(1, text)]);
        chunker(windows_config()).embedded_windows(&line_refs(&book), 0)
    }

    fn spans(windows: &[EmbeddedWindow]) -> Vec<(u32, u32)> {
        windows
            .iter()
            .map(|window| (window.chars.start, window.chars.end))
            .collect()
    }

    #[test]
    fn windows_snap_to_words_and_stop_at_six() {
        // 512 or fewer: the line's one window.
        assert_eq!(spans(&one_line_windows(&"א".repeat(512))), vec![(0, 512)]);

        // 513 characters of 4-character words: the second window starts on a word after
        // the 128-character overlap, and runs to the end.
        let words: String = "אבג ".repeat(129);
        let text = format!("{}ד", &words[..words.char_indices().nth(512).unwrap().0]);
        assert_eq!(text.chars().count(), 513);
        assert_eq!(spans(&one_line_windows(&text)), vec![(0, 512), (384, 513)]);

        // One word with no space: nothing to snap to.
        let word: String = (0..2000u32)
            .map(|at| char::from_u32(0x05D0 + at * 7 % 27).unwrap())
            .collect();
        assert_eq!(
            spans(&one_line_windows(&word)),
            vec![
                (0, 512),
                (384, 896),
                (768, 1280),
                (1152, 1664),
                (1536, 2000)
            ]
        );

        // Words everywhere: each end falls on a space, each start right after one.
        let text = (0..1500)
            .map(|i| format!("w{i:03}"))
            .collect::<Vec<_>>()
            .join(" ");
        let windows = one_line_windows(&text);
        assert_eq!(windows.len(), 6, "capped at six");
        let chars: Vec<char> = text.chars().collect();
        for window in &windows[1..] {
            let (start, end) = (window.chars.start as usize, window.chars.end as usize);
            assert_eq!(chars[start - 1], ' ', "a window starts a word");
            assert_eq!(chars[end], ' ', "a window ends a word");
            assert!(end - start <= 512);
            let content: String = chars[start..end].iter().collect();
            assert_eq!(window.text, format!("[PASSAGE] {}", content.trim()));
        }
        assert!(windows
            .windows(2)
            .all(|pair| pair[0].ordinal < pair[1].ordinal));
    }

    /// A short line borrows a long context, and still embeds one window: the rest of that
    /// text is its neighbours', each with windows of its own.
    #[test]
    fn a_short_line_with_a_long_context_has_one_window() {
        let long = "מילה ".repeat(300);
        let book = dummy_book(vec![
            (1, long.as_str()),
            (1, "שורה קצרה"),
            (1, long.as_str()),
        ]);
        let chunks = chunker(windows_config()).chunk_book(&book);
        assert_eq!(
            chunks.iter().filter(|chunk| chunk.line_id == 2).count(),
            1,
            "the short line"
        );
        let short = chunks.iter().find(|chunk| chunk.line_id == 2).unwrap();
        assert_eq!(short.window, 0);
        assert!(chunks.iter().filter(|chunk| chunk.line_id == 1).count() > 1);
    }

    /// A window whose key an earlier window of the line has is not embedded twice.
    #[test]
    fn a_repeated_window_is_recorded_once() {
        let text = "עולם ".repeat(1000);
        let windows = one_line_windows(text.trim());
        let keys: std::collections::HashSet<ChunkKey> = windows
            .iter()
            .map(|window| ChunkKey::of(&window.text))
            .collect();
        assert_eq!(keys.len(), windows.len());
    }

    fn complete_config() -> ChunkerConfig {
        ChunkerConfig {
            chunking_version: 3,
            max_windows_per_line: 255,
            ..windows_config()
        }
    }

    #[test]
    fn complete_context_keeps_anchor_and_nearest_neighbours() {
        let before = format!("{} סמוך לפני", "רחוק ".repeat(100));
        let after = format!("סמוך אחרי {}", "רחוק ".repeat(100));
        let book = dummy_book(vec![
            (0, "מחוץ לסעיף"),
            (1, &before),
            (1, "שורת עוגן"),
            (1, &after),
            (2, "מחוץ לסעיף"),
        ]);
        let text = chunker(complete_config())
            .embedded_text(&line_refs(&book), 2)
            .unwrap();
        assert!(text.contains("סמוך לפני שורת עוגן סמוך אחרי"), "{text}");
        assert!(!text.contains("מחוץ לסעיף"));
        assert!(text.strip_prefix("[PASSAGE] ").unwrap().chars().count() <= 512);
        let long = "מילים קרובות ".repeat(100);
        for (left, right) in [("", long.as_str()), (long.as_str(), "")] {
            let book = dummy_book(vec![(1, left), (1, "שורת עוגן"), (1, right)]);
            let text = chunker(complete_config())
                .embedded_text(&line_refs(&book), 1)
                .unwrap();
            let content = text.strip_prefix("[PASSAGE] ").unwrap();
            assert!(content.contains("שורת עוגן"));
            assert!((480..=512).contains(&content.chars().count()));
        }
    }

    #[test]
    fn complete_windows_cover_tail_and_keep_word_boundaries() {
        let text = (0..3000)
            .map(|i| format!("word{i:04}"))
            .collect::<Vec<_>>()
            .join(" ");
        let book = dummy_book(vec![(1, &text)]);
        let c = chunker(complete_config());
        c.validate_book_coverage(&book).unwrap();
        let windows = c.embedded_windows(&line_refs(&book), 0);
        assert!(windows.len() > 6);
        let chars: Vec<char> = text.chars().collect();
        assert_eq!(windows.last().unwrap().chars.end as usize, chars.len());
        let mut covered = vec![false; chars.len()];
        for w in &windows {
            let (start, end) = (w.chars.start as usize, w.chars.end as usize);
            assert!(end - start <= 512);
            assert!(start == 0 || chars[start - 1].is_whitespace());
            assert!(end == chars.len() || chars[end].is_whitespace());
            covered[start..end].fill(true);
            assert_eq!(
                w.text,
                format!(
                    "[PASSAGE] {}",
                    chars[start..end].iter().collect::<String>().trim()
                )
            );
        }
        assert!(chars
            .iter()
            .zip(covered)
            .all(|(ch, yes)| ch.is_whitespace() || yes));
    }

    #[test]
    fn complete_coverage_refuses_an_exhausted_budget() {
        let long = "אבג ".repeat(3000);
        let book = dummy_book(vec![(1, &long)]);
        let c = chunker(ChunkerConfig {
            max_windows_per_line: 6,
            ..complete_config()
        });
        let e = c.validate_book_coverage(&book).unwrap_err().to_string();
        assert!(
            e.contains("book1.txt") && e.contains("line 1") && e.contains("6 windows"),
            "{e}"
        );
        chunker(windows_config())
            .validate_book_coverage(&book)
            .unwrap();
    }

    #[test]
    fn complete_spans_reduce_overlap_for_real_library_sized_lines() {
        for n in [103_605, 130_000] {
            let chars: Vec<char> = (0..n).map(|i| if i % 7 == 6 { ' ' } else { 'א' }).collect();
            let spans = complete_window_spans(&chars, 512, 512, 128, 255);
            assert_eq!(spans.last().unwrap().1, n);
            assert!(spans.len() <= 255);
            assert!(spans.iter().all(|(start, end)| end - start <= 512));
            assert!(spans.windows(2).all(|pair| pair[1].0 <= pair[0].1));
        }
        let chars = vec!['א'; 131_000];
        assert!(
            complete_window_spans(&chars, 512, 512, 128, 255)
                .last()
                .unwrap()
                .1
                < chars.len()
        );
    }

    #[test]
    fn complete_spans_progress_with_long_words_and_unicode_whitespace() {
        for text in [
            "א".repeat(5000),
            format!("קצר {} סוף", "א".repeat(1000)),
            "מילה\tמילה\u{00a0}מילה\n".repeat(300),
        ] {
            let chars: Vec<char> = text.chars().collect();
            let spans = complete_window_spans(&chars, 31, 29, 7, 255);
            assert_eq!(spans.last().unwrap().1, chars.len());
            assert!(spans
                .windows(2)
                .all(|p| p[1].0 <= p[0].1 && p[1].1 > p[0].1));
            assert!(spans.iter().skip(1).all(|(s, e)| e - s <= 29));
        }
    }

    #[test]
    fn complete_entrypoints_agree_on_random_books_and_neighbour_slices() {
        let mut random = Random(0x00c0_de34);
        let config = complete_config();
        let c = chunker(config.clone());
        for _ in 0..300 {
            let book = random_book(&mut random);
            c.validate_book_coverage(&book).unwrap();
            let refs = line_refs(&book);
            let chunks = c.chunk_book(&book);
            for (i, line) in book.lines.iter().enumerate() {
                let windows = c.embedded_windows(&refs, i);
                let actual: Vec<_> = chunks
                    .iter()
                    .filter(|ch| ch.line_id == line.line_id)
                    .collect();
                assert_eq!(actual.len(), windows.len());
                for (chunk, w) in actual.iter().zip(&windows) {
                    assert_eq!(chunk.embedding_text, w.text);
                    assert_eq!(chunk.window, w.ordinal);
                    assert_eq!(chunk.chunk_hash, ChunkKey::of(&w.text).to_hex());
                }
                assert_eq!(
                    c.embedded_text(&refs, i),
                    windows.first().map(|w| w.text.clone())
                );
                let low = i.saturating_sub(config.context_window_lines);
                let high = (i + config.context_window_lines + 1).min(refs.len());
                assert_eq!(c.embedded_windows(&refs[low..high], i - low), windows);
            }
        }
    }

    #[test]
    fn note_windows_are_separate_and_keep_the_lexical_anchor() {
        let mut book = dummy_book(vec![(1, "גוף הטקסט עם הערה שהוחזרה לאינדקס")]);
        book.lines[0].semantic_text = Some("גוף הטקסט ללא ערבוב נושאי ההערה".to_string());
        book.lines[0].semantic_notes = vec!["הערה בנושא אחר ובה הסבר עצמאי ארוך מספיק".to_string()];
        let c = chunker(ChunkerConfig {
            embedding_text_version: 4,
            ..complete_config()
        });
        c.validate_book_coverage(&book).unwrap();
        let chunks = c.chunk_book(&book);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].embedding_text.contains("ללא ערבוב"));
        assert!(!chunks[0].embedding_text.contains("בנושא אחר"));
        assert!(chunks[1].embedding_text.contains("בנושא אחר"));
        assert_eq!(chunks[0].anchor_text, book.lines[0].text);
        assert_eq!(chunks[1].anchor_text, book.lines[0].text);
        assert_eq!((chunks[0].window, chunks[1].window), (0, 1));
        let refs = c.book_line_refs(&book);
        assert_eq!(
            c.embedded_windows_with_notes(&refs, 0, &book.lines[0].semantic_notes)
                .len(),
            2
        );
    }

    #[test]
    fn note_ordinals_are_independent_of_main_context_duplicates() {
        let c = chunker(ChunkerConfig {
            embedding_text_version: 4,
            ..complete_config()
        });
        let refs = [
            LineRef {
                text: "ראשית הטקסט",
                section: 1,
            },
            LineRef {
                text: "עוגן קצר",
                section: 1,
            },
            LineRef {
                text: "סוף הטקסט",
                section: 1,
            },
        ];
        let notes = vec![
            "ראשית הטקסט עוגן קצר סוף הטקסט".to_string(),
            "הערה נוספת בנושא שונה".to_string(),
        ];
        let contextual = c.embedded_windows_with_notes(&refs, 1, &notes);
        let alone = c.embedded_windows_with_notes(&refs[1..2], 0, &notes);
        assert_eq!(contextual.len(), 3);
        assert_eq!(contextual[0].text, contextual[1].text);
        assert_eq!(contextual[1..], alone[1..]);
    }

    #[test]
    fn version_four_refuses_unprepared_non_pdf_book_lines() {
        let mut book = dummy_book(vec![(1, "תוכן רגיל שהקורא עדיין לא הכין להטמעה")]);
        let c = chunker(ChunkerConfig {
            embedding_text_version: 4,
            ..complete_config()
        });
        assert!(c
            .validate_book_coverage(&book)
            .unwrap_err()
            .to_string()
            .contains("explicit prepared semantic_text"));
        book.lines[0].semantic_text = Some(book.lines[0].text.clone());
        c.validate_book_coverage(&book).unwrap();
        book.lines[0].semantic_text = None;
        book.is_pdf = true;
        c.validate_book_coverage(&book).unwrap();
    }

    #[test]
    fn notes_can_supply_first_window_and_share_the_line_budget() {
        let refs = [LineRef {
            text: "",
            section: 0,
        }];
        let notes = vec!["רמבם פסק אחרת".to_string()];
        let c = chunker(ChunkerConfig {
            embedding_text_version: 4,
            ..complete_config()
        });
        let windows = c.embedded_windows_with_notes(&refs, 0, &notes);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].ordinal, 0);
        assert_eq!(windows[0].text, "[PASSAGE] רמבם פסק אחרת");
        let limited = chunker(ChunkerConfig {
            embedding_text_version: 4,
            max_windows_per_line: 1,
            ..complete_config()
        });
        let refs = [LineRef {
            text: "גוף הטקסט הראשי עם מספיק תווים",
            section: 0,
        }];
        assert!(limited.validate_line_coverage(&refs, 0, &notes).is_err());
    }

    #[derive(serde::Deserialize)]
    struct Golden {
        window_chars: usize,
        window_overlap_chars: usize,
        max_windows_per_line: usize,
        cases: Vec<GoldenCase>,
    }

    #[derive(serde::Deserialize)]
    struct GoldenCase {
        source: String,
        text: String,
        spans: Vec<(u32, u32)>,
        keys: Vec<String>,
    }

    /// The windows the retrieval quality was measured on, by the measurement's own script
    /// (`windows.py`): real long lines of the library, and edge cases of spaces and words.
    #[test]
    fn windows_are_the_measured_ones() {
        let path = format!(
            "{}/tests/data/long_line_windows_golden.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let golden: Golden = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let config = windows_config();
        assert_eq!(
            (
                golden.window_chars,
                golden.window_overlap_chars,
                golden.max_windows_per_line
            ),
            (
                config.window_chars,
                config.window_overlap_chars,
                config.max_windows_per_line
            )
        );
        assert!(golden.cases.len() >= 40);
        let mut deduplicated = 0;
        for case in &golden.cases {
            let windows = one_line_windows(&case.text);
            // The measurement keeps a repeated window; the recipe records it once.
            let mut seen = std::collections::HashSet::new();
            let expected: Vec<((u32, u32), &str, u8)> = case
                .spans
                .iter()
                .zip(&case.keys)
                .enumerate()
                .filter(|(_, (_, key))| seen.insert(key.as_str()))
                .map(|(ordinal, (span, key))| (*span, key.as_str(), ordinal as u8))
                .collect();
            deduplicated += case.spans.len() - expected.len();
            let actual: Vec<((u32, u32), String, u8)> = windows
                .iter()
                .map(|window| {
                    (
                        (window.chars.start, window.chars.end),
                        ChunkKey::of(&window.text).to_hex(),
                        window.ordinal,
                    )
                })
                .collect();
            let expected: Vec<((u32, u32), String, u8)> = expected
                .into_iter()
                .map(|(span, key, ordinal)| (span, key.to_string(), ordinal))
                .collect();
            assert_eq!(actual, expected, "{}", case.source);
        }
        assert!(
            deduplicated > 0,
            "the golden set exercises a repeated window"
        );
    }
}
