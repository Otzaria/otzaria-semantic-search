//! A FAISS `IndexIVFScalarQuantizer` file read in place: where each inverted list's codes and
//! ids lie, the coarse centroids, and the scalar quantizer's ranges — what a search needs
//! that FAISS's C API does not hand out.
//!
//! The file is what FAISS 1.16.1's `write_index` writes for that index (`index_write.cpp`):
//! little-endian, every field unaligned, in this order.
//!
//! ```text
//! "IwSq"
//! header      d i32, ntotal i64, 2 × i64 unused, is_trained u8, metric i32
//! nlist u64, nprobe u64
//! quantizer   "IxFI", header (ntotal = nlist), u64 nlist·d, nlist·d × f32
//! direct map  type u8, u64 n, n × i64 [, u64 m, m × (i64, i64) for a hashtable]
//! SQ          qtype i32, rangestat i32, rangestat_arg f32, d u64, code_size u64,
//!             u64 2·d, vmin[d] f32, vdiff[d] f32
//! code_size u64, by_residual u8
//! "ilar", nlist u64, code_size u64, then the list sizes:
//!   "full", u64 nlist, nlist × u64           (more than half the lists non-empty)
//!   "sprs", u64 2k, k × (list u64, size u64)  (otherwise; a list not named is empty)
//! then each non-empty list in turn: size × code_size code bytes, size × i64 ids
//! ```
//!
//! Only 8-bit non-uniform codes (`QT_8bit`) under inner product are read. Another index,
//! quantizer, code or metric is refused as unsupported; a length that does not add up, a
//! list outside the file or a byte after the last one, as corruption. Nothing is copied but
//! the list table and the quantizer's ranges.

use crate::errors::VectorStoreError;
use crate::semantic::ivf::runs::Run;
use crate::semantic::oxv::kernel::dot_f32;
use memmap2::Mmap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// FAISS's `METRIC_INNER_PRODUCT`, the only metric read.
pub const METRIC_INNER_PRODUCT: i32 = 0;
/// FAISS's `ScalarQuantizer::QT_8bit`, the only code read: a byte per component, with a
/// range of its own per dimension.
pub const QT_8BIT: i32 = 0;

/// One inverted list: `len` codes of the index's `code_size` bytes from `start`, then its
/// `len` ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct List {
    start: usize,
    len: usize,
}

/// A mapped, checked IVF-SQ8 index file.
pub struct IvfLayout {
    path: PathBuf,
    map: Mmap,
    d: usize,
    ntotal: u64,
    nprobe: u64,
    by_residual: bool,
    centroids: Range<usize>,
    vmin: Box<[f32]>,
    vdiff: Box<[f32]>,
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
        if &kind != b"IwSq" {
            return unsupported(format!(
                "it is a FAISS \"{}\" index, not an IndexIVFScalarQuantizer (\"IwSq\")",
                printable(kind)
            ));
        }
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

        let qtype = c.i32("the scalar quantizer's type")?;
        if qtype != QT_8BIT {
            return unsupported(format!(
                "its scalar quantizer has type {qtype}, and only QT_8bit ({QT_8BIT}) is read"
            ));
        }
        let rangestat = c.i32("the scalar quantizer's range statistic")?;
        if !(0..=3).contains(&rangestat) {
            return corrupt(format!("the range statistic is {rangestat}"));
        }
        c.f32("the range statistic's argument")?;
        let sq_d = c.u64("the scalar quantizer's dimension")?;
        let sq_code_size = c.u64("the scalar quantizer's code size")?;
        if sq_d != d as u64 || sq_code_size != d as u64 {
            return corrupt(format!(
                "the scalar quantizer has dimension {sq_d} and code size {sq_code_size}, for \
                 an index of dimension {d}"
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

        let code_size = c.u64("the code size")?;
        if code_size != d as u64 {
            return corrupt(format!("the code size is {code_size}, not {d}"));
        }
        let by_residual = c.bool("by_residual")?;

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
        if il_nlist != nlist || il_code_size != code_size {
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
        let row = code_size + 8;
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
            vmin: vmin.into(),
            vdiff: vdiff.into(),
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
        // "IwSq", d i32, then ntotal i64.
        head[8..16].copy_from_slice(&(ntotal as i64).to_le_bytes());
        Some(head)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The vectors' dimension, which is also each code's length in bytes.
    pub fn dim(&self) -> usize {
        self.d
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

    /// Always [`QT_8BIT`]: nothing else opens.
    pub fn qtype(&self) -> i32 {
        QT_8BIT
    }

    /// Whether codes encode a vector minus its list's centroid.
    pub fn by_residual(&self) -> bool {
        self.by_residual
    }

    /// Each dimension's lower bound: a code `c` decodes to `vmin + (c + 0.5) / 255 · vdiff`.
    pub fn vmin(&self) -> &[f32] {
        &self.vmin
    }

    /// Each dimension's range width.
    pub fn vdiff(&self) -> &[f32] {
        &self.vdiff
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
        self.centroid_bytes(list)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    /// CRC-32 of what the index was trained to and holds: its centroids, its scalar
    /// quantizer's ranges and every list's length. A delta built on its base's quantizer
    /// differs from the base in its lengths; another training, in all three.
    pub fn fingerprint(&self) -> u32 {
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&self.map[self.centroids.clone()]);
        for value in self.vmin.iter().chain(self.vdiff.iter()) {
            hasher.update(&value.to_le_bytes());
        }
        for list in self.lists.iter() {
            hasher.update(&(list.len as u64).to_le_bytes());
        }
        hasher.finalize()
    }

    /// How many vectors list `list` holds.
    pub fn list_len(&self, list: usize) -> usize {
        self.lists[list].len
    }

    /// The file bytes of list `list`'s codes: `len × dim`, one code after another.
    pub fn codes_range(&self, list: usize) -> Range<usize> {
        let List { start, len } = self.lists[list];
        start..start + len * self.d
    }

    /// The file bytes of list `list`'s ids: `len` little-endian `i64`s.
    pub fn ids_range(&self, list: usize) -> Range<usize> {
        let List { start, len } = self.lists[list];
        let at = start + len * self.d;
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
        let at = self.lists[list].start + offset * self.d;
        &self.map[at..at + self.d]
    }

    /// Vector `offset` of list `list` as FAISS decodes it, into `out`, which must be
    /// [`Self::dim`] long: `vmin + (c + 0.5) / 255 · vdiff`, plus the centroid for a residual
    /// index.
    ///
    /// # Panics
    ///
    /// As [`Self::code`], and when `out` is not [`Self::dim`] long.
    pub fn decode(&self, list: usize, offset: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.d, "a vector of the index's width");
        let code = self.code(list, offset);
        for (((x, c), vmin), vdiff) in out.iter_mut().zip(code).zip(&self.vmin).zip(&self.vdiff) {
            *x = vmin + (f32::from(*c) + 0.5) / 255.0 * vdiff;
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

/// A query prepared against an index's scalar quantizer.
///
/// A code `c` decodes to `x_i = vmin_i + (c_i + 0.5) / 255 · vdiff_i` (FAISS's `Codec8bit`
/// under a non-uniform `QuantizerTemplate`), plus the list's centroid `m` when the index
/// encodes residuals, so
///
/// ```text
/// q · x = (q · m + Σ q_i · (vmin_i + vdiff_i / 510))  +  Σ (q_i · vdiff_i / 255) · c_i
///       =  bias(list)                                 +  weights · c
/// ```
///
/// — one pass over the code's bytes per vector, against weights computed once.
pub struct QueryScorer<'a> {
    layout: &'a IvfLayout,
    query: Box<[f32]>,
    weights: Box<[f32]>,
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
        let mut weights = Vec::with_capacity(layout.d);
        let mut bias = 0f64;
        for ((q, vmin), vdiff) in query.iter().zip(&layout.vmin).zip(&layout.vdiff) {
            weights.push(q * vdiff / 255.0);
            bias += f64::from(*q) * (f64::from(*vmin) + f64::from(*vdiff) / 510.0);
        }
        Ok(Self {
            layout,
            query: query.into(),
            weights: weights.into(),
            bias: bias as f32,
        })
    }

    /// What every vector of list `list` scores before its code: the query's product with
    /// the centroid, for a residual index, and with each range's lower bound and half step.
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
        self.list_bias(list) + dot_codes(&self.weights, self.layout.code(list, offset))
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

    fn score_codes(&self, bias: f32, list: usize, start: usize, count: usize, out: &mut Vec<f32>) {
        let d = self.layout.d;
        assert!(
            start
                .checked_add(count)
                .is_some_and(|end| end <= self.layout.list_len(list)),
            "run {start}+{count} is outside list {list} of {}",
            self.layout.list_len(list)
        );
        let codes = &self.layout.codes(list)[start * d..(start + count) * d];
        out.extend(
            codes
                .chunks_exact(d)
                .map(|code| bias + dot_codes(&self.weights, code)),
        );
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
