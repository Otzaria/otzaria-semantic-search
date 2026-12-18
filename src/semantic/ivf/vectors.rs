//! A segment's vectors as its IVF index holds them: the code of each slot, found by the
//! list the runs table names and a binary search of that list's ascending ids, scored
//! against a query or decoded.
//!
//! What scores a single slot of a segment searched through its index — one a filter
//! gathers, one a host names — so every slot of it is scored on the index's scale; and
//! what a vectorless segment has instead of VECTORS. Pure Rust: no FAISS call.
//!
//! Only 8-bit codes score a slot well enough to stand in for VECTORS
//! ([`CodeKind::scores_alone`]): an index of coarser codes opens only beside a segment that
//! keeps its vectors, which then score every slot.
//!
//! An index built over rotated vectors holds `R·x` for each `x`, with `R` beside it in
//! `<id>.ivf.rot`; [`IvfVectors::index_query`] is the one place a query becomes `R·q`, and
//! [`IvfVectors::decode`] turns a code back with `Rᵀ`.

use super::layout::{CodeKind, IvfLayout, QueryScorer};
use super::runs::Runs;
use crate::errors::VectorStoreError;
use crate::semantic::oxv::reader::Segment;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// The index files beside a segment: `X.ivf.faiss` and `X.ivf.runs`.
pub fn sidecar_paths(segment: &Path) -> (PathBuf, PathBuf) {
    (
        segment.with_extension("ivf.faiss"),
        segment.with_extension("ivf.runs"),
    )
}

/// The rotation an index built with `--rotate` holds its vectors under, beside the segment.
pub fn rotation_path(segment: &Path) -> PathBuf {
    segment.with_extension("ivf.rot")
}

const ROT_MAGIC: &[u8; 8] = b"OXVROT01";
/// Magic, `u32` d, `u32` nlist, `u64` CRC-32 of the index's centroid bytes.
const ROT_HEADER: usize = 24;
/// How far `R·Rᵀ` may stray from the identity: f32 rounding of an orthogonal matrix
/// stays orders of magnitude below it.
const ROT_TOLERANCE: f32 = 1e-3;

/// The `d × d` row-major `R` of `path`, checked against `layout`, and the CRC-32 of the
/// file: the index holds `R·x` for every vector `x`, so a query is searched as `R·q`. `R`
/// is orthogonal, so inner products, and with them the scores, are those of the unrotated
/// vectors.
pub(crate) fn read_rotation(
    path: &Path,
    layout: &IvfLayout,
) -> Result<(Box<[f32]>, u32), VectorStoreError> {
    let refuse = |why: String| VectorStoreError::OpenFailed {
        reason: format!("{}: {why}", path.display()),
    };
    let bytes = std::fs::read(path).map_err(|error| refuse(error.to_string()))?;
    let d = layout.dim();
    if bytes.len() != ROT_HEADER + 4 * d * d || &bytes[..8] != ROT_MAGIC {
        return Err(refuse(format!("not a {d}-dimensional rotation")));
    }
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
    let crc = u64::from_le_bytes(bytes[16..24].try_into().expect("eight bytes"));
    if word(8) as usize != d || word(12) as usize != layout.nlist() {
        return Err(refuse(format!(
            "a rotation of width {} for {} lists, the index has {d} and {}",
            word(8),
            word(12),
            layout.nlist()
        )));
    }
    let mut hasher = crc32fast::Hasher::new();
    for list in 0..layout.nlist() {
        hasher.update(layout.centroid_bytes(list));
    }
    let actual = u64::from(hasher.finalize());
    if crc != actual {
        return Err(refuse(format!(
            "made for centroids of CRC-32 {crc:08x}, the index's are {actual:08x}"
        )));
    }
    let matrix: Box<[f32]> = bytes[ROT_HEADER..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let off = (0..d)
        .flat_map(|i| (i..d).map(move |j| (i, j)))
        .map(|(i, j)| {
            let dot = dot(&matrix[i * d..(i + 1) * d], &matrix[j * d..(j + 1) * d]);
            (dot - if i == j { 1.0 } else { 0.0 }).abs()
        })
        .fold(0f32, f32::max);
    if off > ROT_TOLERANCE || !matrix.iter().all(|v| v.is_finite()) {
        return Err(refuse(format!(
            "not orthogonal: R·Rᵀ is {off} from the identity"
        )));
    }
    Ok((matrix, crc32fast::hash(&bytes)))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub struct IvfVectors {
    layout: IvfLayout,
    runs: Runs,
    /// `R`, `dim × dim` row-major, when the index holds `R·x` for each vector `x`.
    rotation: Option<Box<[f32]>>,
}

impl std::fmt::Debug for IvfVectors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IvfVectors")
            .field("layout", &self.layout)
            .field("runs", &self.runs)
            .field("rotated", &self.rotation.is_some())
            .finish()
    }
}

impl IvfVectors {
    /// The index and runs table beside `segment`, or `None` when it has no index.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::OpenFailed`] when the files are there but describe another
    /// segment or, for a vectorless segment, another index or rotation than the ones it
    /// names, or an index whose codes do not score alone; a rotation of another index;
    /// whatever [`IvfLayout::open`] and [`Runs::open`] refuse. The runs table is not read
    /// whole: [`Self::verify`] checks it.
    pub fn open_beside(segment: &Segment) -> Result<Option<Self>, VectorStoreError> {
        let (index, runs) = sidecar_paths(segment.path());
        if !index.exists() {
            return Ok(None);
        }
        let layout = IvfLayout::open(&index)?;
        if layout.ntotal() != u64::from(segment.slot_count())
            || layout.dim() != segment.codec().dim()
        {
            return Err(VectorStoreError::OpenFailed {
                reason: format!(
                    "{}: {} vectors of width {}, and {} holds {} of width {}",
                    index.display(),
                    layout.ntotal(),
                    layout.dim(),
                    segment.path().display(),
                    segment.slot_count(),
                    segment.codec().dim()
                ),
            });
        }
        if !segment.has_vectors() && !layout.kind().scores_alone() {
            return Err(VectorStoreError::OpenFailed {
                reason: format!(
                    "{} keeps its vectors in its IVF index, and {} holds {} codes, which only \
                     pick candidates",
                    segment.path().display(),
                    index.display(),
                    layout.kind()
                ),
            });
        }
        if let Some(binding) = segment.ivf_binding() {
            if layout.file_len() != binding.index_len
                || layout.nlist() as u64 != u64::from(binding.nlist)
                || layout.fingerprint() != binding.index_fingerprint
            {
                return Err(VectorStoreError::OpenFailed {
                    reason: format!(
                        "{} is not the index whose codes are the vectors of {}",
                        index.display(),
                        segment.path().display()
                    ),
                });
            }
        }
        let rotation_file = rotation_path(segment.path());
        let rotation = if rotation_file.exists() {
            Some(read_rotation(&rotation_file, &layout)?)
        } else {
            None
        };
        if let Some(binding) = segment.ivf_binding() {
            let named = binding.rotated().then_some(binding.rotation_crc32);
            if rotation.as_ref().map(|(_, crc)| *crc) != named {
                return Err(VectorStoreError::OpenFailed {
                    reason: format!(
                        "{} is not the rotation {} names: {}",
                        rotation_file.display(),
                        segment.path().display(),
                        match (named, &rotation) {
                            (Some(_), None) => "it names one, and none is there",
                            (None, Some(_)) => "it names none",
                            _ => "another one is there",
                        }
                    ),
                });
            }
        }
        let runs = Runs::open(&runs, &layout, segment)?;
        Ok(Some(Self {
            layout,
            runs,
            rotation: rotation.map(|(matrix, _)| matrix),
        }))
    }

    /// Read the whole runs table and check it against the index and `segment`, the one it
    /// opened beside ([`Runs::verify`]).
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::Corrupted`] naming what is wrong.
    pub fn verify(&self, segment: &Segment) -> Result<(), VectorStoreError> {
        self.runs.verify(&self.layout, segment)
    }

    /// Whether the index holds its vectors rotated, and queries are rotated to match.
    pub fn rotated(&self) -> bool {
        self.rotation.is_some()
    }

    pub fn layout(&self) -> &IvfLayout {
        &self.layout
    }

    /// How the index codes the segment's vectors.
    pub fn kind(&self) -> CodeKind {
        self.layout.kind()
    }

    pub fn runs(&self) -> &Runs {
        &self.runs
    }

    /// `query` as the index scores it — `R·query` under a rotation: every search and every
    /// slot scored through the index takes its query from here, so the rotation is applied
    /// once, in this one place. A query of the wrong width is left for the scorer, or
    /// FAISS, to refuse.
    pub fn index_query<'q>(&self, query: &'q [f32]) -> Cow<'q, [f32]> {
        match &self.rotation {
            Some(matrix) if query.len() * query.len() == matrix.len() => Cow::Owned(
                matrix
                    .chunks_exact(query.len())
                    .map(|row| dot(row, query))
                    .collect(),
            ),
            _ => Cow::Borrowed(query),
        }
    }

    /// Where `slot`'s code is: `(list, offset)`.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::Corrupted`] when the list the runs table names does not hold
    /// the slot — an index whose ids are not what the table was built from, or a damaged
    /// table naming no list at all.
    ///
    /// # Panics
    ///
    /// When `slot` is not one of the segment's.
    pub fn locate(&self, slot: u32) -> Result<(usize, usize), VectorStoreError> {
        let list = self.runs.slot_list(slot);
        if list >= self.layout.nlist() {
            return Err(VectorStoreError::Corrupted {
                reason: format!(
                    "IVF index {}: its runs table places slot {slot} in list {list}, past its {}",
                    self.layout.path().display(),
                    self.layout.nlist()
                ),
            });
        }
        let ids = self.layout.ids(list);
        let wanted = i64::from(slot);
        let (mut low, mut high) = (0, ids.len());
        while low < high {
            let middle = low + (high - low) / 2;
            match ids.get(middle).cmp(&wanted) {
                std::cmp::Ordering::Less => low = middle + 1,
                std::cmp::Ordering::Greater => high = middle,
                std::cmp::Ordering::Equal => return Ok((list, middle)),
            }
        }
        Err(VectorStoreError::Corrupted {
            reason: format!(
                "IVF index {}: list {list} does not hold slot {slot}, where its runs table \
                 places it",
                self.layout.path().display()
            ),
        })
    }

    /// `query` prepared to score single slots.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::DimensionMismatch`] for a query not of the index's width.
    pub fn scorer(&self, query: &[f32]) -> Result<SlotScorer<'_>, VectorStoreError> {
        let query = self.index_query(query);
        Ok(SlotScorer {
            vectors: self,
            query: self.layout.scorer(&query)?,
        })
    }

    /// `slot`'s vector as the index decodes its code — turned back by `Rᵀ` under a
    /// rotation — into `out`, which must be the index's width. Its product with a unit query
    /// is the score [`SlotScorer::score`] gives, to within rounding.
    ///
    /// # Errors
    ///
    /// As [`Self::locate`].
    ///
    /// # Panics
    ///
    /// When `out` is not [`IvfLayout::dim`] long.
    pub fn decode(&self, slot: u32, out: &mut [f32]) -> Result<(), VectorStoreError> {
        let (list, offset) = self.locate(slot)?;
        let Some(matrix) = &self.rotation else {
            self.layout.decode(list, offset, out);
            return Ok(());
        };
        let mut rotated = vec![0f32; out.len()];
        self.layout.decode(list, offset, &mut rotated);
        let d = out.len();
        out.fill(0.0);
        for (row, y) in matrix.chunks_exact(d).zip(&rotated) {
            for (x, r) in out.iter_mut().zip(row) {
                *x += r * y;
            }
        }
        Ok(())
    }
}

/// A query prepared against one segment's index, for its slots one at a time.
pub struct SlotScorer<'a> {
    vectors: &'a IvfVectors,
    query: QueryScorer<'a>,
}

impl SlotScorer<'_> {
    /// The query's inner product with `slot`'s code.
    ///
    /// # Errors
    ///
    /// As [`IvfVectors::locate`].
    pub fn score(&self, slot: u32) -> Result<f32, VectorStoreError> {
        let (list, offset) = self.vectors.locate(slot)?;
        Ok(self.query.score_one(list, offset))
    }
}

#[cfg(test)]
#[path = "vectors_tests.rs"]
mod tests;
