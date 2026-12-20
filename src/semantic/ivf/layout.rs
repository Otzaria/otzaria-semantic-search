//! A FAISS IVF index file read in place: where each inverted list's codes and ids lie, the
//! coarse centroids, and how a code decodes — what a search needs that FAISS's C API does
//! not hand out.
//!
//! Three codes are read ([`CodeKind`]): an `IndexIVFScalarQuantizer` of 8-bit (`QT_8bit`)
//! or 4-bit (`QT_4bit`) non-uniform codes, and an `IndexIVFPQ` of 8-bit sub-quantizers. The
//! file is what FAISS 1.16.1's `write_index` writes for them (`index_write.cpp`):
//! little-endian, every field unaligned, in this order.
//!
//! ```text
//! "IwSq" | "IwPQ"
//! header      d i32, ntotal i64, 2 × i64 unused, is_trained u8, metric i32
//! nlist u64, nprobe u64
//! quantizer   "IxFI", header (ntotal = nlist), u64 nlist·d, nlist·d × f32
//! direct map  type u8, u64 n, n × i64 [, u64 m, m × (i64, i64) for a hashtable]
//! "IwSq":     SQ    qtype i32, rangestat i32, rangestat_arg f32, d u64, code_size u64,
//!                   u64 2·d, vmin[d] f32, vdiff[d] f32
//!             code_size u64, by_residual u8
//! "IwPQ":     by_residual u8, code_size u64
//!             PQ    d u64, M u64, nbits u64, u64 d·2^nbits, centroids f32
//!                   (sub-quantizer m's centroid c is floats ((m·2^nbits) + c)·d/M, d/M wide)
//! "ilar", nlist u64, code_size u64, then the list sizes:
//!   "full", u64 nlist, nlist × u64           (more than half the lists non-empty)
//!   "sprs", u64 2k, k × (list u64, size u64)  (otherwise; a list not named is empty)
//! then each non-empty list in turn: size × code_size code bytes, size × i64 ids
//! ```
//!
//! Another index, quantizer, code or metric is refused as unsupported; a length that does not
//! add up, a list outside the file or a byte after the last one, as corruption. Nothing is
//! copied but the list table and the scalar quantizer's ranges.

use crate::errors::VectorStoreError;
use crate::semantic::ivf::runs::Run;
use crate::semantic::oxv::kernel::dot_f32;
use memmap2::Mmap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// FAISS's `METRIC_INNER_PRODUCT`, the only metric read.
pub const METRIC_INNER_PRODUCT: i32 = 0;
/// FAISS's `ScalarQuantizer::QT_8bit`: a byte per component, with a range of its own per
/// dimension.
pub const QT_8BIT: i32 = 0;
/// FAISS's `ScalarQuantizer::QT_4bit`: four bits per component, two to a byte, the even one
/// low, with a range of its own per dimension.
pub const QT_4BIT: i32 = 1;
/// The bits of a product quantizer's sub-code read: one byte each.
pub const PQ_NBITS: u64 = 8;
const PQ_KSUB: usize = 1 << PQ_NBITS;

/// How an index codes its vectors.
///
/// Only [`CodeKind::Sq8`] is fine enough to rank slots by alone. The others only pick
/// candidates: a segment that keeps its VECTORS rescores them from those, and no segment
/// leaves its vectors to them ([`CodeKind::scores_alone`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeKind {
    /// `QT_8bit`: `d` bytes a vector.
    Sq8,
    /// `QT_4bit`: `⌈d / 2⌉` bytes a vector.
    Sq4,
    /// A product quantizer of `m` 8-bit sub-codes: `m` bytes a vector.
    Pq { m: usize },
}

impl CodeKind {
    /// Whether a slot's code is a fine enough score for a search to rank it by — what a
    /// vectorless segment, or one searched without rescoring, relies on. Measured on the
    /// real library (11.5M vectors of 256 dimensions, `nprobe` 64, recall against the f32
    /// truth), SQ4's own scores reach only recall@10 / @80 of 0.815 / 0.864, and PQ64's
    /// 0.711 / 0.786.
    pub fn scores_alone(self) -> bool {
        matches!(self, Self::Sq8)
    }

    /// How many candidates a search for the best `k` takes from an index of these codes,
    /// before deletes, penalties and — for a segment that keeps its VECTORS and rescores
    /// them — the exact scores pick its best `k` from them. More than `k` even for SQ8: a
    /// window penalty can push raw leaders out of the top `k`, so it is applied to more
    /// than `k` before they are cut.
    ///
    /// The coarser the code, the further down its own ranking the true neighbours fall,
    /// so the more it must hand over. Measured on the real library as above, every
    /// candidate rescored from today's int8 vectors (whose exact scan reaches 0.9966 /
    /// 0.9949), recall@10 / @80:
    ///
    /// * SQ8 (3.05 GB): 200 candidates 0.9950 / 0.9923. `max(4k, k + 64)`.
    /// * SQ4 (1.57 GB): 200 → 0.9950 / 0.9890, 320 → 0.9950 / 0.9922. `max(4k, 320)`.
    /// * PQ64 (0.83 GB): 320 → 0.9950 / 0.9849, 640 → 0.9950 / 0.9917, 1000 → 0.9950 /
    ///   0.9923. `max(12k, 1000)`.
    pub fn candidates(self, k: usize) -> usize {
        match self {
            Self::Sq8 => k.saturating_mul(4).max(k.saturating_add(64)),
            Self::Sq4 => k.saturating_mul(4).max(320),
            Self::Pq { .. } => k.saturating_mul(12).max(1000),
        }
    }
}

impl std::fmt::Display for CodeKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sq8 => f.write_str("SQ8"),
            Self::Sq4 => f.write_str("SQ4"),
            Self::Pq { m } => write!(f, "PQ{m}"),
        }
    }
}

/// What turns a code back into a vector.
enum Quantizer {
    /// Component `i` of code `c` is `vmin[i] + (c_i + 0.5) / levels · vdiff[i]`, `levels`
    /// 255 for [`CodeKind::Sq8`] and 15 for [`CodeKind::Sq4`].
    Scalar {
        kind: CodeKind,
        vmin: Box<[f32]>,
        vdiff: Box<[f32]>,
    },
    /// Sub-vector `j` of code `c` is sub-quantizer `j`'s centroid `c_j`: the file's floats in
    /// `centroids`, `m × 256 × d / m` of them.
    Product { m: usize, centroids: Range<usize> },
}

/// One inverted list: `len` codes of the index's `code_size` bytes from `start`, then its
/// `len` ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct List {
    start: usize,
    len: usize,
}

/// A mapped, checked IVF index file.
pub struct IvfLayout {
    path: PathBuf,
    map: Mmap,
    d: usize,
    ntotal: u64,
    nprobe: u64,
    by_residual: bool,
    centroids: Range<usize>,
    quantizer: Quantizer,
    code_size: usize,
    lists: Box<[List]>,
    /// Where the inverted lists' table starts: every byte before it is the trained index.
    lists_at: usize,
    /// No direct map is stored: nothing before `lists_at` names a vector.
    no_direct_map: bool,
}

impl std::fmt::Debug for IvfLayout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IvfLayout")
            .field("path", &self.path)
            .field("d", &self.d)
            .field("ntotal", &self.ntotal)
            .field("nlist", &self.lists.len())
            .field("codes", &self.kind())
            .finish_non_exhaustive()
    }
}

/// Why a file was refused, before the path is put on it.
enum Fault {
    /// A sound FAISS file of an index this reader does not read.
    Unsupported(String),
    Corrupt(String),
}

type Parsed<T> = Result<T, Fault>;

fn corrupt<T>(reason: impl Into<String>) -> Parsed<T> {
    Err(Fault::Corrupt(reason.into()))
}

fn unsupported<T>(reason: impl Into<String>) -> Parsed<T> {
    Err(Fault::Unsupported(reason.into()))
}

/// Reads fields front to back, refusing any that would run past the end.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, len: u64, what: &str) -> Parsed<Range<usize>> {
        let start = self.at;
        match usize::try_from(len)
            .ok()
            .and_then(|len| start.checked_add(len))
        {
            Some(end) if end <= self.bytes.len() => {
                self.at = end;
                Ok(start..end)
            }
            _ => corrupt(format!(
                "{what} ({len} bytes at {start}) runs past the file's {} bytes",
                self.bytes.len()
            )),
        }
    }

    fn array<const N: usize>(&mut self, what: &str) -> Parsed<[u8; N]> {
        let range = self.take(N as u64, what)?;
        Ok(self.bytes[range].try_into().expect("N bytes"))
    }

    fn u8(&mut self, what: &str) -> Parsed<u8> {
        Ok(self.array::<1>(what)?[0])
    }

    fn i32(&mut self, what: &str) -> Parsed<i32> {
        self.array(what).map(i32::from_le_bytes)
    }

    fn f32(&mut self, what: &str) -> Parsed<f32> {
        self.array(what).map(f32::from_le_bytes)
    }

    fn u64(&mut self, what: &str) -> Parsed<u64> {
        self.array(what).map(u64::from_le_bytes)
    }

    fn i64(&mut self, what: &str) -> Parsed<i64> {
        self.array(what).map(i64::from_le_bytes)
    }

    fn fourcc(&mut self, what: &str) -> Parsed<[u8; 4]> {
        self.array(what)
    }

    /// A FAISS vector: a `u64` count, then that many elements of `size` bytes.
    fn vector(&mut self, size: u64, what: &str) -> Parsed<(u64, Range<usize>)> {
        let count = self.u64(what)?;
        let Some(len) = count.checked_mul(size) else {
            return corrupt(format!("{what} declares {count} elements"));
        };
        Ok((count, self.take(len, what)?))
    }

    fn bool(&mut self, what: &str) -> Parsed<bool> {
        match self.u8(what)? {
            0 => Ok(false),
            1 => Ok(true),
            other => corrupt(format!("{what} is {other}, not a bool")),
        }
    }
}

/// The fields every FAISS index header holds.
struct Header {
    d: i32,
    ntotal: i64,
    is_trained: bool,
    metric: i32,
}

fn header(cursor: &mut Cursor, what: &str) -> Parsed<Header> {
    let d = cursor.i32(what)?;
    let ntotal = cursor.i64(what)?;
    cursor.i64(what)?;
    cursor.i64(what)?;
    let is_trained = cursor.bool(what)?;
    let metric = cursor.i32(what)?;
    if d <= 0 || d > 1 << 20 {
        return corrupt(format!("{what} gives dimension {d}"));
    }
    if ntotal < 0 {
        return corrupt(format!("{what} gives {ntotal} vectors"));
    }
    if metric != METRIC_INNER_PRODUCT {
        return unsupported(format!(
            "{what} gives metric {metric}, and only inner product ({METRIC_INNER_PRODUCT}) is read"
        ));
    }
    Ok(Header {
        d,
        ntotal,
        is_trained,
        metric,
    })
}

fn printable(code: [u8; 4]) -> String {
    code.iter()
        .map(|b| {
            if b.is_ascii_graphic() {
                *b as char
            } else {
                '?'
            }
        })
        .collect()
}

/// An `IwSq` index's scalar quantizer, code size and `by_residual`: `QT_8bit` or `QT_4bit`.
fn scalar_quantizer(c: &mut Cursor, map: &[u8], d: usize) -> Parsed<(Quantizer, usize, bool)> {
    let qtype = c.i32("the scalar quantizer's type")?;
    let (kind, code_size) = match qtype {
        QT_8BIT => (CodeKind::Sq8, d),
        QT_4BIT => (CodeKind::Sq4, d.div_ceil(2)),
        _ => {
            return unsupported(format!(
                "its scalar quantizer has type {qtype}, and only QT_8bit ({QT_8BIT}) and \
                 QT_4bit ({QT_4BIT}) are read"
            ))
        }
    };
    let rangestat = c.i32("the scalar quantizer's range statistic")?;
    if !(0..=3).contains(&rangestat) {
        return corrupt(format!("the range statistic is {rangestat}"));
    }
    c.f32("the range statistic's argument")?;
    let sq_d = c.u64("the scalar quantizer's dimension")?;
    let sq_code_size = c.u64("the scalar quantizer's code size")?;
    if sq_d != d as u64 || sq_code_size != code_size as u64 {
        return corrupt(format!(
            "the scalar quantizer has dimension {sq_d} and code size {sq_code_size}, for \
             {kind} codes of dimension {d}"
        ));
    }
    let (trained, ranges) = c.vector(4, "the scalar quantizer's ranges")?;
    if trained != 2 * d as u64 {
        return corrupt(format!(
            "the scalar quantizer holds {trained} trained values, not 2 × {d}"
        ));
    }
    let floats: Vec<f32> = map[ranges]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    if floats.iter().any(|x| !x.is_finite()) {
        return corrupt("the scalar quantizer's ranges are not all finite");
    }
    let (vmin, vdiff) = floats.split_at(d);
    let index_code_size = c.u64("the code size")?;
    if index_code_size != code_size as u64 {
        return corrupt(format!(
            "the code size is {index_code_size}, not {code_size}"
        ));
    }
    let by_residual = c.bool("by_residual")?;
    let quantizer = Quantizer::Scalar {
        kind,
        vmin: vmin.into(),
        vdiff: vdiff.into(),
    };
    Ok((quantizer, code_size, by_residual))
}

/// An `IwPQ` index's product quantizer, code size and `by_residual`: 8-bit sub-codes, at
/// least two bits a dimension — fewer pick candidates too poorly to be worth reading.
fn product_quantizer(c: &mut Cursor, d: usize) -> Parsed<(Quantizer, usize, bool)> {
    let by_residual = c.bool("by_residual")?;
    let code_size = c.u64("the code size")?;
    let pq_d = c.u64("the product quantizer's dimension")?;
    let m = c.u64("the product quantizer's sub-quantizers")?;
    let nbits = c.u64("the product quantizer's bits")?;
    if pq_d != d as u64 || m == 0 || !(d as u64).is_multiple_of(m) {
        return corrupt(format!(
            "the product quantizer splits dimension {pq_d} into {m}, for an index of \
             dimension {d}"
        ));
    }
    if nbits != PQ_NBITS {
        return unsupported(format!(
            "its product quantizer has {nbits}-bit sub-codes, and only {PQ_NBITS}-bit ones are \
             read"
        ));
    }
    if m * PQ_NBITS < 2 * d as u64 {
        return unsupported(format!(
            "its product quantizer codes {d} dimensions in {m} bytes, under the two bits a \
             dimension read"
        ));
    }
    if code_size != m {
        return corrupt(format!("the code size is {code_size}, not {m}"));
    }
    let (floats, centroids) = c.vector(4, "the product quantizer's centroids")?;
    if floats != d as u64 * PQ_KSUB as u64 {
        return corrupt(format!(
            "the product quantizer holds {floats} floats, not {d} × {PQ_KSUB}"
        ));
    }
    let m = m as usize;
    Ok((Quantizer::Product { m, centroids }, m, by_residual))
}

impl IvfLayout {
    /// Map `path` read-only and check every field and length of the index.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::OpenFailed`] when the file cannot be opened or mapped, or is an
    /// index this reader does not read — another index type, quantizer, code or metric —
    /// and [`VectorStoreError::Corrupted`], naming the file and what is wrong, for anything
    /// else about its bytes.
    pub fn open(path: &Path) -> Result<Self, VectorStoreError> {
        if cfg!(target_endian = "big") {
            return Err(VectorStoreError::OpenFailed {
                reason: "FAISS index files are little-endian, and this host is not".to_string(),
            });
        }
        let file = File::open(path).map_err(|error| VectorStoreError::OpenFailed {
            reason: format!("{}: {error}", path.display()),
        })?;
        // SAFETY: as for a segment (`Segment::open`): an index is written beside its
        // segment once, renamed into place complete and never opened for writing again.
        // Another process editing it in place would be damage this crate cannot prevent.
        let map = unsafe { Mmap::map(&file) }.map_err(|error| VectorStoreError::OpenFailed {
            reason: format!("{}: could not be mapped: {error}", path.display()),
        })?;
        Self::parse(path, map).map_err(|fault| match fault {
            Fault::Unsupported(reason) => VectorStoreError::OpenFailed {
                reason: format!("IVF index {}: {reason}", path.display()),
            },
            Fault::Corrupt(reason) => VectorStoreError::Corrupted {
                reason: format!("IVF index {}: {reason}", path.display()),
            },
        })
    }

    fn parse(path: &Path, map: Mmap) -> Parsed<Self> {
        let mut c = Cursor { bytes: &map, at: 0 };
        let kind = c.fourcc("the index type")?;
        let product = match &kind {
            b"IwSq" => false,
            b"IwPQ" => true,
            _ => {
                return unsupported(format!(
                    "it is a FAISS \"{}\" index, not an IndexIVFScalarQuantizer (\"IwSq\") or \
                     IndexIVFPQ (\"IwPQ\")",
                    printable(kind)
                ))
            }
        };
        let top = header(&mut c, "the index header")?;
        if !top.is_trained {
            return corrupt("the index is not trained");
        }
        let d = top.d as usize;
        let nlist = c.u64("nlist")?;
        let nprobe = c.u64("nprobe")?;
        if nlist == 0 || nlist > u64::from(u32::MAX) {
            return corrupt(format!("nlist is {nlist}"));
        }
        let nlist_usize = nlist as usize;

        let quantizer = c.fourcc("the quantizer type")?;
        if &quantizer != b"IxFI" {
            return unsupported(format!(
                "its quantizer is \"{}\", not a flat inner-product index (\"IxFI\")",
                printable(quantizer)
            ));
        }
        let coarse = header(&mut c, "the quantizer's header")?;
        if coarse.d != top.d || coarse.ntotal as u64 != nlist || coarse.metric != top.metric {
            return corrupt(format!(
                "the quantizer holds {} centroid(s) of dimension {}, for {nlist} list(s) of \
                 dimension {d}",
                coarse.ntotal, coarse.d
            ));
        }
        // The centroids are written as a count of floats, then the floats.
        let (floats, centroids) = c.vector(4, "the centroids")?;
        if Some(floats) != nlist.checked_mul(d as u64) {
            return corrupt(format!(
                "the quantizer stores {floats} floats, not {nlist} × {d}"
            ));
        }

        let mut no_direct_map = false;
        match c.u8("the direct map's type")? {
            0 => {
                no_direct_map = c.vector(8, "the direct map")?.0 == 0;
            }
            1 => {
                c.vector(8, "the direct map")?;
            }
            2 => {
                c.vector(8, "the direct map")?;
                c.vector(16, "the direct map's hashtable")?;
            }
            other => return corrupt(format!("the direct map's type is {other}")),
        }

        let (quantizer, code_size, by_residual) = if product {
            product_quantizer(&mut c, d)?
        } else {
            scalar_quantizer(&mut c, &map, d)?
        };

        let lists_at = c.at;
        let lists = c.fourcc("the inverted lists' type")?;
        if &lists != b"ilar" {
            return unsupported(format!(
                "its inverted lists are \"{}\", not stored in the file (\"ilar\")",
                printable(lists)
            ));
        }
        let il_nlist = c.u64("the inverted lists' count")?;
        let il_code_size = c.u64("the inverted lists' code size")?;
        if il_nlist != nlist || il_code_size != code_size as u64 {
            return corrupt(format!(
                "the inverted lists are {il_nlist} of code size {il_code_size}, for {nlist} \
                 of {code_size}"
            ));
        }
        let mut sizes = vec![0u64; nlist_usize];
        match &c.fourcc("the list sizes' encoding")? {
            b"full" => {
                let (count, range) = c.vector(8, "the list sizes")?;
                if count != nlist {
                    return corrupt(format!("{count} list sizes for {nlist} lists"));
                }
                for (size, bytes) in sizes.iter_mut().zip(map[range].as_chunks::<8>().0) {
                    *size = u64::from_le_bytes(*bytes);
                }
            }
            b"sprs" => {
                let (count, range) = c.vector(8, "the sparse list sizes")?;
                if count % 2 != 0 {
                    return corrupt(format!("{count} sparse list-size values, an odd count"));
                }
                let mut previous: Option<u64> = None;
                for pair in map[range].as_chunks::<16>().0 {
                    let list = u64::from_le_bytes(pair[..8].try_into().expect("eight bytes"));
                    let size = u64::from_le_bytes(pair[8..].try_into().expect("eight bytes"));
                    // FAISS writes the non-empty lists in order; anything else is not its file.
                    if list >= nlist || previous.is_some_and(|p| list <= p) {
                        return corrupt(format!(
                            "the sparse list sizes name list {list} out of order or past {nlist}"
                        ));
                    }
                    previous = Some(list);
                    sizes[list as usize] = size;
                }
            }
            other => {
                return corrupt(format!(
                    "the list sizes are encoded as \"{}\"",
                    printable(*other)
                ))
            }
        }
        let mut total = 0u64;
        let mut table = Vec::with_capacity(nlist_usize);
        let row = code_size as u64 + 8;
        for (list, &size) in sizes.iter().enumerate() {
            let Some(bytes) = size.checked_mul(row) else {
                return corrupt(format!("list {list} declares {size} vectors"));
            };
            let start = c.take(bytes, &format!("list {list}"))?.start;
            table.push(List {
                start,
                len: size as usize,
            });
            total = total.saturating_add(size);
        }
        if total != top.ntotal as u64 {
            return corrupt(format!(
                "its lists hold {total} vectors and its header {}",
                top.ntotal
            ));
        }
        if c.at != map.len() {
            return corrupt(format!(
                "its last list ends at {} and the file holds {} bytes",
                c.at,
                map.len()
            ));
        }
        Ok(Self {
            path: path.to_path_buf(),
            d,
            ntotal: total,
            nprobe,
            by_residual,
            centroids,
            quantizer,
            code_size,
            lists: table.into(),
            lists_at,
            no_direct_map,
            map,
        })
    }

    /// The file's bytes before its inverted lists — the trained index, empty — with the
    /// header's vector count set to `ntotal`: what an index of other vectors on the same
    /// quantizer starts with. `None` when the file stores a direct map, which names the
    /// vectors it holds.
    pub fn head_bytes(&self, ntotal: u64) -> Option<Vec<u8>> {
        if !self.no_direct_map {
            return None;
        }
        let mut head = self.map[..self.lists_at].to_vec();
        // The index type, d i32, then ntotal i64.
        head[8..16].copy_from_slice(&(ntotal as i64).to_le_bytes());
        Some(head)
    }

    /// Whether `other` codes every vector as this index does: the same code, coarse
    /// centroids, scalar ranges or sub-quantizer centroids, and residual encoding — so a
    /// slot's code in one is its code in the other, list for list.
    pub fn same_quantizer(&self, other: &IvfLayout) -> bool {
        let trained = match (&self.quantizer, &other.quantizer) {
            (
                Quantizer::Scalar { kind, vmin, vdiff },
                Quantizer::Scalar {
                    kind: other_kind,
                    vmin: other_vmin,
                    vdiff: other_vdiff,
                },
            ) => kind == other_kind && vmin == other_vmin && vdiff == other_vdiff,
            (
                Quantizer::Product { m, centroids },
                Quantizer::Product {
                    m: other_m,
                    centroids: other_centroids,
                },
            ) => m == other_m && self.map[centroids.clone()] == other.map[other_centroids.clone()],
            _ => false,
        };
        trained
            && self.d == other.d
            && self.code_size == other.code_size
            && self.by_residual == other.by_residual
            && self.map[self.centroids.clone()] == other.map[other.centroids.clone()]
    }

    /// Whether `other` codes every vector to the same bytes, whatever list it files it in:
    /// both non-residual, of one code and one set of scalar ranges. Their centroids may
    /// differ — a retrain changes nothing else.
    pub fn same_codes(&self, other: &IvfLayout) -> bool {
        let scalar = |layout: &IvfLayout| match &layout.quantizer {
            Quantizer::Scalar { kind, vmin, vdiff } => Some((*kind, vmin.clone(), vdiff.clone())),
            Quantizer::Product { .. } => None,
        };
        !self.by_residual
            && !other.by_residual
            && self.d == other.d
            && self.code_size == other.code_size
            && scalar(self).is_some()
            && scalar(self) == scalar(other)
    }

    /// Every centroid's bytes, list by list.
    pub fn all_centroid_bytes(&self) -> &[u8] {
        &self.map[self.centroids.clone()]
    }

    /// The scalar ranges as stored: `vmin` then `vdiff`, little-endian `f32`s.
    pub fn sq_bytes(&self) -> Vec<u8> {
        self.vmin()
            .iter()
            .chain(self.vdiff())
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The vectors' dimension.
    pub fn dim(&self) -> usize {
        self.d
    }

    /// Each code's length in bytes.
    pub fn code_size(&self) -> usize {
        self.code_size
    }

    pub fn ntotal(&self) -> u64 {
        self.ntotal
    }

    pub fn nlist(&self) -> usize {
        self.lists.len()
    }

    /// The file's length.
    pub fn file_len(&self) -> u64 {
        self.map.len() as u64
    }

    /// The `nprobe` FAISS stored, the default a search through FAISS starts from.
    pub fn nprobe(&self) -> u64 {
        self.nprobe
    }

    /// Always [`METRIC_INNER_PRODUCT`]: nothing else opens.
    pub fn metric(&self) -> i32 {
        METRIC_INNER_PRODUCT
    }

    /// How the index codes its vectors.
    pub fn kind(&self) -> CodeKind {
        match &self.quantizer {
            Quantizer::Scalar { kind, .. } => *kind,
            Quantizer::Product { m, .. } => CodeKind::Pq { m: *m },
        }
    }

    /// Whether codes encode a vector minus its list's centroid.
    pub fn by_residual(&self) -> bool {
        self.by_residual
    }

    /// A scalar quantizer's lower bound for each dimension, empty for a product quantizer:
    /// an 8-bit code `c` decodes to `vmin + (c + 0.5) / 255 · vdiff`, a 4-bit one to
    /// `vmin + (c + 0.5) / 15 · vdiff`.
    pub fn vmin(&self) -> &[f32] {
        match &self.quantizer {
            Quantizer::Scalar { vmin, .. } => vmin,
            Quantizer::Product { .. } => &[],
        }
    }

    /// A scalar quantizer's range width for each dimension, empty for a product quantizer.
    pub fn vdiff(&self) -> &[f32] {
        match &self.quantizer {
            Quantizer::Scalar { vdiff, .. } => vdiff,
            Quantizer::Product { .. } => &[],
        }
    }

    /// A product quantizer's centroids as stored — sub-quantizer by sub-quantizer, 256 of
    /// `dim / m` little-endian `f32`s each — and empty for a scalar quantizer.
    pub fn pq_centroid_bytes(&self) -> &[u8] {
        match &self.quantizer {
            Quantizer::Product { centroids, .. } => &self.map[centroids.clone()],
            Quantizer::Scalar { .. } => &[],
        }
    }

    /// The bytes of every centroid: `nlist × dim` little-endian `f32`s, list by list. Not
    /// aligned for `f32`.
    pub fn centroids_range(&self) -> Range<usize> {
        self.centroids.clone()
    }

    /// List `list`'s centroid as stored: `dim` little-endian `f32`s.
    pub fn centroid_bytes(&self, list: usize) -> &[u8] {
        let width = self.d * 4;
        let at = self.centroids.start + list * width;
        &self.map[at..at + width]
    }

    /// List `list`'s centroid.
    pub fn centroid(&self, list: usize) -> Vec<f32> {
        floats(self.centroid_bytes(list))
    }

    /// CRC-32 of what the index was trained to and holds: its centroids, its quantizer's
    /// ranges or sub-quantizer centroids and every list's length — and, for codes other than
    /// SQ8, their kind. A delta built on its base's quantizer differs from the base in its
    /// lengths; another training, in all of them.
    pub fn fingerprint(&self) -> u32 {
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&self.map[self.centroids.clone()]);
        match &self.quantizer {
            Quantizer::Scalar { vmin, vdiff, .. } => {
                for value in vmin.iter().chain(vdiff.iter()) {
                    hasher.update(&value.to_le_bytes());
                }
            }
            Quantizer::Product { centroids, .. } => hasher.update(&self.map[centroids.clone()]),
        }
        for list in self.lists.iter() {
            hasher.update(&(list.len as u64).to_le_bytes());
        }
        if self.kind() != CodeKind::Sq8 {
            hasher.update(self.kind().to_string().as_bytes());
        }
        hasher.finalize()
    }

    /// How many vectors list `list` holds.
    pub fn list_len(&self, list: usize) -> usize {
        self.lists[list].len
    }

    /// The file bytes of list `list`'s codes: `len × code_size`, one code after another.
    pub fn codes_range(&self, list: usize) -> Range<usize> {
        let List { start, len } = self.lists[list];
        start..start + len * self.code_size
    }

    /// The file bytes of list `list`'s ids: `len` little-endian `i64`s.
    pub fn ids_range(&self, list: usize) -> Range<usize> {
        let List { start, len } = self.lists[list];
        let at = start + len * self.code_size;
        at..at + len * 8
    }

    /// List `list`'s codes.
    pub fn codes(&self, list: usize) -> &[u8] {
        &self.map[self.codes_range(list)]
    }

    /// Vector `offset` of list `list`'s code.
    ///
    /// # Panics
    ///
    /// When the list holds no vector `offset`.
    pub fn code(&self, list: usize, offset: usize) -> &[u8] {
        assert!(
            offset < self.list_len(list),
            "list {list} has no vector {offset}"
        );
        let at = self.lists[list].start + offset * self.code_size;
        &self.map[at..at + self.code_size]
    }

    /// Vector `offset` of list `list` as FAISS decodes it, into `out`, which must be
    /// [`Self::dim`] long: each component from its scalar range, or each sub-vector from its
    /// sub-quantizer's centroids, plus the list's centroid for a residual index.
    ///
    /// # Panics
    ///
    /// As [`Self::code`], and when `out` is not [`Self::dim`] long.
    pub fn decode(&self, list: usize, offset: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.d, "a vector of the index's width");
        let code = self.code(list, offset);
        match &self.quantizer {
            Quantizer::Scalar { kind, vmin, vdiff } => {
                for (i, ((x, vmin), vdiff)) in out.iter_mut().zip(vmin).zip(vdiff).enumerate() {
                    let (c, levels) = match kind {
                        CodeKind::Sq4 => (nibble(code, i), 15.0),
                        _ => (code[i], 255.0),
                    };
                    *x = vmin + (f32::from(c) + 0.5) / levels * vdiff;
                }
            }
            Quantizer::Product { m, centroids } => {
                let dsub = self.d / m;
                let table = &self.map[centroids.clone()];
                for (j, (part, &c)) in out.chunks_exact_mut(dsub).zip(code).enumerate() {
                    let at = (j * PQ_KSUB + usize::from(c)) * dsub * 4;
                    for (x, b) in part
                        .iter_mut()
                        .zip(table[at..at + dsub * 4].as_chunks::<4>().0)
                    {
                        *x = f32::from_le_bytes(*b);
                    }
                }
            }
        }
        if self.by_residual {
            for (x, m) in out
                .iter_mut()
                .zip(self.centroid_bytes(list).as_chunks::<4>().0)
            {
                *x += f32::from_le_bytes(*m);
            }
        }
    }

    /// List `list`'s ids, in list order.
    pub fn ids(&self, list: usize) -> ListIds<'_> {
        ListIds(self.map[self.ids_range(list)].as_chunks::<8>().0)
    }

    /// Ask the OS to read `ranges` of the file ahead; see [`super::prefetch::willneed`].
    pub fn willneed(&self, ranges: impl IntoIterator<Item = Range<usize>>) -> usize {
        super::prefetch::willneed(&self.map, ranges)
    }

    /// `query` prepared for scoring codes of this index.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::DimensionMismatch`] when `query` is not [`Self::dim`] long.
    pub fn scorer(&self, query: &[f32]) -> Result<QueryScorer<'_>, VectorStoreError> {
        QueryScorer::new(self, query)
    }

    /// The inner products of `query` with vectors `start..start + count` of list `list`,
    /// appended to `out`. Preparing the query costs a pass over `dim`; a caller scoring
    /// many runs prepares it once with [`Self::scorer`].
    ///
    /// # Errors
    ///
    /// As [`Self::scorer`].
    ///
    /// # Panics
    ///
    /// When the run is not inside the list.
    pub fn score_run(
        &self,
        query: &[f32],
        list: usize,
        start: usize,
        count: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), VectorStoreError> {
        self.scorer(query)?.score_run(list, start, count, out);
        Ok(())
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// Component `i` of a 4-bit code: the low half of byte `i / 2` for an even `i`, the high
/// half for an odd one (FAISS's `Codec4bit`).
fn nibble(code: &[u8], i: usize) -> u8 {
    (code[i / 2] >> ((i & 1) * 4)) & 0xf
}

/// A list's ids, read in place: they are unaligned in the file.
#[derive(Debug, Clone, Copy)]
pub struct ListIds<'a>(&'a [[u8; 8]]);

impl<'a> ListIds<'a> {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn get(&self, index: usize) -> i64 {
        i64::from_le_bytes(self.0[index])
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = i64> + 'a {
        self.0.iter().map(|bytes| i64::from_le_bytes(*bytes))
    }
}

/// What a code's score is made of, once the query is known.
enum Table {
    /// A weight per component of an 8-bit code.
    Sq8(Box<[f32]>),
    /// A 4-bit code's weights by byte: the even components' (the low halves), then the odd
    /// ones' (the high halves), `⌈d / 2⌉` each.
    Sq4 { even: Box<[f32]>, odd: Box<[f32]> },
    /// For sub-quantizer `j` and sub-code `c`, at `j · 256 + c`, the query's product with
    /// that centroid.
    Pq(Box<[f32]>),
}

/// A query prepared against an index's quantizer.
///
/// A scalar code `c` decodes to `x_i = vmin_i + (c_i + 0.5) / L · vdiff_i` (FAISS's
/// `Codec8bit`, `L` = 255, or `Codec4bit`, `L` = 15, under a non-uniform
/// `QuantizerTemplate`), plus the list's centroid `m` when the index encodes residuals, so
///
/// ```text
/// q · x = (q · m + Σ q_i · (vmin_i + vdiff_i / 2L))  +  Σ (q_i · vdiff_i / L) · c_i
///       =  bias(list)                                +  weights · c
/// ```
///
/// — one pass over the code per vector, against weights computed once. A product code is
/// the sum, over its sub-codes, of the query's product with each one's centroid: a table of
/// `m × 256` products computed once, and `m` lookups per vector.
pub struct QueryScorer<'a> {
    layout: &'a IvfLayout,
    query: Box<[f32]>,
    table: Table,
    bias: f32,
}

impl<'a> QueryScorer<'a> {
    fn new(layout: &'a IvfLayout, query: &[f32]) -> Result<Self, VectorStoreError> {
        if query.len() != layout.d {
            return Err(VectorStoreError::DimensionMismatch {
                store_dim: layout.d as u32,
                vector_dim: query.len() as u32,
            });
        }
        let (table, bias) = match &layout.quantizer {
            Quantizer::Scalar { kind, vmin, vdiff } => {
                let levels = if *kind == CodeKind::Sq4 { 15.0 } else { 255.0 };
                let mut weights = Vec::with_capacity(layout.d);
                let mut bias = 0f64;
                for ((q, vmin), vdiff) in query.iter().zip(vmin).zip(vdiff) {
                    weights.push(q * vdiff / levels);
                    bias += f64::from(*q)
                        * (f64::from(*vmin) + f64::from(*vdiff) / (2.0 * f64::from(levels)));
                }
                let weights = weights.into_boxed_slice();
                let table = if *kind == CodeKind::Sq4 {
                    let half = layout.d.div_ceil(2);
                    let at = |i: usize| weights.get(i).copied().unwrap_or(0.0);
                    Table::Sq4 {
                        even: (0..half).map(|j| at(2 * j)).collect(),
                        odd: (0..half).map(|j| at(2 * j + 1)).collect(),
                    }
                } else {
                    Table::Sq8(weights)
                };
                (table, bias as f32)
            }
            Quantizer::Product { m, centroids } => {
                let dsub = layout.d / m;
                let centroids = &layout.map[centroids.clone()];
                let products = (0..m * PQ_KSUB)
                    .map(|at| {
                        let sub = &query[(at / PQ_KSUB) * dsub..][..dsub];
                        dot_f32(sub, &centroids[at * dsub * 4..(at + 1) * dsub * 4])
                    })
                    .collect();
                (Table::Pq(products), 0.0)
            }
        };
        Ok(Self {
            layout,
            query: query.into(),
            table,
            bias,
        })
    }

    /// What every vector of list `list` scores before its code: the query's product with
    /// the centroid, for a residual index, and for a scalar code with each range's lower
    /// bound and half step.
    pub fn list_bias(&self, list: usize) -> f32 {
        if self.layout.by_residual {
            self.bias + dot_f32(&self.query, self.layout.centroid_bytes(list))
        } else {
            self.bias
        }
    }

    /// The inner products with vectors `start..start + count` of list `list`, appended to
    /// `out`.
    ///
    /// # Panics
    ///
    /// When the run is not inside the list.
    pub fn score_run(&self, list: usize, start: usize, count: usize, out: &mut Vec<f32>) {
        self.score_codes(self.list_bias(list), list, start, count, out);
    }

    /// The inner product with vector `offset` of list `list`.
    ///
    /// # Panics
    ///
    /// When the list holds no vector `offset`.
    pub fn score_one(&self, list: usize, offset: usize) -> f32 {
        self.list_bias(list) + self.code_score(self.layout.code(list, offset))
    }

    /// The inner products with every vector of `runs`, in order, appended to `out`. The
    /// centroid's product is computed once per list, which a book's runs, sorted by list,
    /// share.
    ///
    /// # Panics
    ///
    /// When a run is not inside its list.
    pub fn score_runs(&self, runs: &[Run], out: &mut Vec<f32>) {
        let mut cached: Option<(u32, f32)> = None;
        for run in runs {
            let bias = match cached {
                Some((list, bias)) if list == run.list => bias,
                _ => {
                    let bias = self.list_bias(run.list as usize);
                    cached = Some((run.list, bias));
                    bias
                }
            };
            self.score_codes(
                bias,
                run.list as usize,
                run.offset as usize,
                run.count as usize,
                out,
            );
        }
    }

    /// A code's score without its list's bias.
    fn code_score(&self, code: &[u8]) -> f32 {
        match &self.table {
            Table::Sq8(weights) => dot_codes(weights, code),
            Table::Sq4 { even, odd } => dot_nibbles(even, odd, code),
            Table::Pq(products) => sum_products(products, code),
        }
    }

    fn score_codes(&self, bias: f32, list: usize, start: usize, count: usize, out: &mut Vec<f32>) {
        let size = self.layout.code_size;
        assert!(
            start
                .checked_add(count)
                .is_some_and(|end| end <= self.layout.list_len(list)),
            "run {start}+{count} is outside list {list} of {}",
            self.layout.list_len(list)
        );
        let codes =
            self.layout.codes(list)[start * size..(start + count) * size].chunks_exact(size);
        match &self.table {
            Table::Sq8(weights) => out.extend(codes.map(|code| bias + dot_codes(weights, code))),
            Table::Sq4 { even, odd } => {
                out.extend(codes.map(|code| bias + dot_nibbles(even, odd, code)));
            }
            Table::Pq(products) => {
                out.extend(codes.map(|code| bias + sum_products(products, code)))
            }
        }
    }
}

/// `Σ w_i · c_i` over sixteen lanes, summed in one fixed order: the lanes are independent
/// chains, which the compiler turns into vector registers on every target. The lanes are
/// summed first to last; a tree order makes LLVM shuffle the loop itself into two-wide
/// pieces, measured four times slower on NEON.
fn dot_codes(weights: &[f32], codes: &[u8]) -> f32 {
    let n = weights.len().min(codes.len());
    let (w_chunks, w_rest) = weights[..n].as_chunks::<16>();
    let (c_chunks, c_rest) = codes[..n].as_chunks::<16>();
    let mut lanes = [0f32; 16];
    for (w, c) in w_chunks.iter().zip(c_chunks) {
        for lane in 0..16 {
            lanes[lane] += w[lane] * f32::from(c[lane]);
        }
    }
    let mut total = 0f32;
    for lane in lanes {
        total += lane;
    }
    for (w, c) in w_rest.iter().zip(c_rest) {
        total += w * f32::from(*c);
    }
    total
}

#[cfg(test)]
#[path = "layout_tests.rs"]
pub(crate) mod tests;

/// [`dot_codes`] of a 4-bit code, a byte's two components weighted by `even` and `odd`.
fn dot_nibbles(even: &[f32], odd: &[f32], codes: &[u8]) -> f32 {
    let n = even.len().min(odd.len()).min(codes.len());
    let (e_chunks, e_rest) = even[..n].as_chunks::<16>();
    let (o_chunks, o_rest) = odd[..n].as_chunks::<16>();
    let (c_chunks, c_rest) = codes[..n].as_chunks::<16>();
    let mut lanes = [0f32; 16];
    for ((e, o), c) in e_chunks.iter().zip(o_chunks).zip(c_chunks) {
        for lane in 0..16 {
            lanes[lane] += e[lane] * f32::from(c[lane] & 0xf) + o[lane] * f32::from(c[lane] >> 4);
        }
    }
    let mut total = 0f32;
    for lane in lanes {
        total += lane;
    }
    for ((e, o), c) in e_rest.iter().zip(o_rest).zip(c_rest) {
        total += e * f32::from(c & 0xf) + o * f32::from(c >> 4);
    }
    total
}

/// The sum of `products[j · 256 + code[j]]` over a product code's sub-codes, in four
/// independent chains.
fn sum_products(products: &[f32], code: &[u8]) -> f32 {
    let (chunks, rest) = code.as_chunks::<4>();
    let mut lanes = [0f32; 4];
    for (at, c) in chunks.iter().enumerate() {
        for lane in 0..4 {
            lanes[lane] += products[(at * 4 + lane) * PQ_KSUB + usize::from(c[lane])];
        }
    }
    let mut total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    let done = chunks.len() * 4;
    for (j, &c) in rest.iter().enumerate() {
        total += products[(done + j) * PQ_KSUB + usize::from(c)];
    }
    total
}
