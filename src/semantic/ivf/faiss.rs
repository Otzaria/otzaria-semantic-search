//! The linked FAISS (feature `faiss-ivf`): a segment's `IndexIVFScalarQuantizer`, opened
//! over a read-only mapping of its file and searched through the C API.
//!
//! FAISS v1.16.1, static, built by `tools/faiss/build_faiss.sh`; `build.rs` links it.
//! Every declaration in `sys` was checked against that tag's `c_api/*.h`.

use std::ffi::{c_int, CStr, CString};
use std::path::Path;
use std::ptr::{self, NonNull};

use crate::errors::VectorStoreError;

/// The C API, as far as this module uses it.
#[allow(non_camel_case_types, non_snake_case)]
mod sys {
    use std::ffi::{c_char, c_int};

    pub type idx_t = i64;

    /// `FaissIndex`, and `FaissIndexIVF`, which the C API aliases to it.
    #[repr(C)]
    pub struct FaissIndex {
        _opaque: [u8; 0],
    }

    /// `FaissSearchParameters`, and `FaissSearchParametersIVF`, aliased to it.
    #[repr(C)]
    pub struct FaissSearchParameters {
        _opaque: [u8; 0],
    }

    /// `FaissIDSelector`. `FaissIDSelectorBitmap` and `…Range` are C++ subclasses with
    /// single inheritance, so their pointers are `IDSelector` pointers.
    #[repr(C)]
    pub struct FaissIDSelector {
        _opaque: [u8; 0],
    }

    /// `FaissMetricType::METRIC_INNER_PRODUCT`.
    pub const METRIC_INNER_PRODUCT: c_int = 0;
    #[cfg(test)]
    pub const METRIC_L2: c_int = 1;

    /// `faiss::IO_FLAG_READ_ONLY` (`faiss/index_io.h`). The C header's own
    /// `FAISS_IO_FLAG_MMAP` (1) is the C++ `IO_FLAG_SKIP_STORAGE`, not a mapping.
    pub const IO_FLAG_READ_ONLY: c_int = 2;
    /// `faiss::IO_FLAG_MMAP_IFC`: inverted-list codes and ids are views into the mapping.
    pub const IO_FLAG_MMAP_IFC: c_int = 1 << 9;

    extern "C" {
        pub fn faiss_get_last_error() -> *const c_char;

        pub fn faiss_read_index_fname(
            fname: *const c_char,
            io_flags: c_int,
            p_out: *mut *mut FaissIndex,
        ) -> c_int;
        pub fn faiss_Index_free(obj: *mut FaissIndex);
        pub fn faiss_Index_d(index: *const FaissIndex) -> c_int;
        pub fn faiss_Index_ntotal(index: *const FaissIndex) -> idx_t;
        pub fn faiss_Index_metric_type(index: *const FaissIndex) -> c_int;
        pub fn faiss_Index_search(
            index: *const FaissIndex,
            n: idx_t,
            x: *const f32,
            k: idx_t,
            distances: *mut f32,
            labels: *mut idx_t,
        ) -> c_int;
        pub fn faiss_Index_search_with_params(
            index: *const FaissIndex,
            n: idx_t,
            x: *const f32,
            k: idx_t,
            params: *const FaissSearchParameters,
            distances: *mut f32,
            labels: *mut idx_t,
        ) -> c_int;

        pub fn faiss_IndexIVF_cast(index: *mut FaissIndex) -> *mut FaissIndex;
        pub fn faiss_IndexIVF_nlist(index: *const FaissIndex) -> usize;
        pub fn faiss_IndexIVF_quantizer(index: *const FaissIndex) -> *mut FaissIndex;

        pub fn faiss_SearchParametersIVF_new_with(
            p_sp: *mut *mut FaissSearchParameters,
            sel: *mut FaissIDSelector,
            nprobe: usize,
            max_codes: usize,
        ) -> c_int;
        pub fn faiss_SearchParametersIVF_free(obj: *mut FaissSearchParameters);

        pub fn faiss_IDSelectorBitmap_new(
            p_sel: *mut *mut FaissIDSelector,
            n: usize,
            bitmap: *const u8,
        ) -> c_int;
        pub fn faiss_IDSelectorRange_new(
            p_sel: *mut *mut FaissIDSelector,
            imin: idx_t,
            imax: idx_t,
        ) -> c_int;
        pub fn faiss_IDSelector_free(obj: *mut FaissIDSelector);
    }

    #[cfg(test)]
    extern "C" {
        pub fn faiss_index_factory(
            p_index: *mut *mut FaissIndex,
            d: c_int,
            description: *const c_char,
            metric: c_int,
        ) -> c_int;
        pub fn faiss_Index_train(index: *mut FaissIndex, n: idx_t, x: *const f32) -> c_int;
        pub fn faiss_Index_add_with_ids(
            index: *mut FaissIndex,
            n: idx_t,
            x: *const f32,
            xids: *const idx_t,
        ) -> c_int;
        pub fn faiss_write_index_fname(idx: *const FaissIndex, fname: *const c_char) -> c_int;
        pub fn faiss_Index_reset(index: *mut FaissIndex) -> c_int;
        pub fn faiss_IndexFlatIP_new_with(p_index: *mut *mut FaissIndex, d: idx_t) -> c_int;
        pub fn faiss_IndexIVFScalarQuantizer_new_with_metric(
            p_index: *mut *mut FaissIndex,
            quantizer: *mut FaissIndex,
            d: usize,
            nlist: usize,
            qt: c_int,
            metric: c_int,
            encode_residual: c_int,
        ) -> c_int;
        pub fn faiss_IndexIVFScalarQuantizer_set_own_fields(index: *mut FaissIndex, own: c_int);
    }
}

/// The message of the last FAISS call that failed on this thread (the C API keeps it
/// thread-local).
fn last_error() -> String {
    // The C API returns `what()` of the exception `std::rethrow_exception` throws; MSVC
    // throws a copy, freed before the pointer comes back, so it is never read there.
    if cfg!(target_env = "msvc") {
        return "FAISS failed (MSVC builds cannot read its message)".to_string();
    }
    // SAFETY: null, or a NUL-terminated string owned by the C API that stays valid until
    // the next failing call on this thread; it is copied at once.
    let message = unsafe { sys::faiss_get_last_error() };
    if message.is_null() {
        return "unknown FAISS error".to_string();
    }
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}

fn check(status: c_int) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(last_error())
    }
}

fn path_cstring(path: &Path) -> Result<CString, String> {
    #[cfg(unix)]
    let bytes = {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().to_vec()
    };
    #[cfg(windows)]
    let bytes = windows::narrow(path)?;
    #[cfg(not(any(unix, windows)))]
    let bytes = path
        .to_str()
        .ok_or_else(|| "the path is not valid UTF-8".to_string())?
        .as_bytes()
        .to_vec();
    CString::new(bytes).map_err(|_| "the path contains a NUL byte".to_string())
}

/// FAISS opens files with `fopen` and `CreateFileA`, which read a path in the ANSI code
/// page. A library under a Hebrew user name is reachable that way when the code page
/// has the letters (1255, or UTF-8 by manifest), else through its 8.3 short name.
#[cfg(windows)]
mod windows {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;

    const CP_ACP: u32 = 0;
    const CP_UTF8: u32 = 65001;
    const WC_NO_BEST_FIT_CHARS: u32 = 0x400;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetACP() -> u32;
        fn WideCharToMultiByte(
            code_page: u32,
            flags: u32,
            wide: *const u16,
            wide_len: i32,
            narrow: *mut u8,
            narrow_len: i32,
            default_char: *const u8,
            used_default: *mut i32,
        ) -> i32;
        fn GetShortPathNameW(long: *const u16, short: *mut u16, len: u32) -> u32;
    }

    pub(super) fn narrow(path: &Path) -> Result<Vec<u8>, String> {
        if let Some(text) = path.to_str() {
            if text.is_ascii() || unsafe { GetACP() } == CP_UTF8 {
                return Ok(text.as_bytes().to_vec());
            }
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        if let Some(bytes) = in_ansi(&wide) {
            return Ok(bytes);
        }
        let short = short_name(&wide).ok_or_else(|| {
            "the path has characters outside the ANSI code page and no 8.3 short name".to_string()
        })?;
        in_ansi(&short).ok_or_else(|| "the path's 8.3 short name is not ANSI".to_string())
    }

    /// `wide` in the ANSI code page, if every character has an exact equivalent there.
    fn in_ansi(wide: &[u16]) -> Option<Vec<u8>> {
        let len = i32::try_from(wide.len()).ok()?;
        if len == 0 {
            return Some(Vec::new());
        }
        let mut lossy = 0;
        // SAFETY: `wide` holds `len` units; a null output asks for the size.
        let size = unsafe {
            WideCharToMultiByte(
                CP_ACP,
                WC_NO_BEST_FIT_CHARS,
                wide.as_ptr(),
                len,
                ptr::null_mut(),
                0,
                ptr::null(),
                &mut lossy,
            )
        };
        if size <= 0 || lossy != 0 {
            return None;
        }
        let mut out = vec![0u8; size as usize];
        // SAFETY: `out` holds the `size` bytes asked for above.
        let written = unsafe {
            WideCharToMultiByte(
                CP_ACP,
                WC_NO_BEST_FIT_CHARS,
                wide.as_ptr(),
                len,
                out.as_mut_ptr(),
                size,
                ptr::null(),
                &mut lossy,
            )
        };
        (written == size && lossy == 0).then_some(out)
    }

    /// The 8.3 short form of an existing path, where the volume keeps one.
    fn short_name(wide: &[u16]) -> Option<Vec<u16>> {
        let long: Vec<u16> = wide.iter().copied().chain([0]).collect();
        // SAFETY: `long` is NUL-terminated; a zero length asks for the size.
        let size = unsafe { GetShortPathNameW(long.as_ptr(), ptr::null_mut(), 0) };
        if size == 0 {
            return None;
        }
        let mut short = vec![0u16; size as usize];
        // SAFETY: `short` holds `size` units, the terminator included.
        let len = unsafe { GetShortPathNameW(long.as_ptr(), short.as_mut_ptr(), size) };
        if len == 0 || len >= size {
            return None;
        }
        short.truncate(len as usize);
        Some(short)
    }
}

/// A segment's IVF index: inner product, ids = the segment's slots, codes left in the
/// file's mapping (`IO_FLAG_MMAP_IFC`), so opening reads the centroids and list sizes and
/// nothing of the lists.
pub struct FaissIvf {
    /// The owning `IndexIVF`; it owns the quantizer too.
    index: NonNull<sys::FaissIndex>,
    quantizer: NonNull<sys::FaissIndex>,
    nlist: usize,
    dim: usize,
    ntotal: u64,
}

// SAFETY: nothing mutates the index after `open`: nprobe and the selector travel with each
// call in its own `SearchParametersIVF`, never set on the index. FAISS's CPU indexes
// support concurrent `const` searches, the mapping is read-only, and the C API's error
// slot is thread-local.
unsafe impl Send for FaissIvf {}
unsafe impl Sync for FaissIvf {}

impl FaissIvf {
    /// Open the index at `path` over a read-only mapping.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::OpenFailed`] when FAISS cannot read the file, and
    /// [`VectorStoreError::Corrupted`] when it reads as something other than an inner
    /// product IVF index.
    pub fn open(path: &Path) -> Result<Self, VectorStoreError> {
        let open_failed = |reason: String| VectorStoreError::OpenFailed {
            reason: format!("IVF index {}: {reason}", path.display()),
        };
        let fname = path_cstring(path).map_err(open_failed)?;
        let mut raw = ptr::null_mut();
        // SAFETY: `fname` is NUL-terminated and `raw` is a valid out-pointer.
        check(unsafe {
            sys::faiss_read_index_fname(
                fname.as_ptr(),
                sys::IO_FLAG_MMAP_IFC | sys::IO_FLAG_READ_ONLY,
                &mut raw,
            )
        })
        .map_err(open_failed)?;
        let owned = NonNull::new(raw).ok_or_else(|| open_failed("no index returned".into()))?;
        // From here `owned` is freed on every early return.
        let guard = IndexGuard(owned);

        let corrupted = |reason: &str| VectorStoreError::Corrupted {
            reason: format!("IVF index {}: {reason}", path.display()),
        };
        // SAFETY: `guard.0` is a live index for every call below.
        let ivf = unsafe { sys::faiss_IndexIVF_cast(guard.0.as_ptr()) };
        let index = NonNull::new(ivf).ok_or_else(|| corrupted("not an IVF index"))?;
        if unsafe { sys::faiss_Index_metric_type(index.as_ptr()) } != sys::METRIC_INNER_PRODUCT {
            return Err(corrupted("its metric is not inner product"));
        }
        let quantizer = NonNull::new(unsafe { sys::faiss_IndexIVF_quantizer(index.as_ptr()) })
            .ok_or_else(|| corrupted("it has no coarse quantizer"))?;
        let nlist = unsafe { sys::faiss_IndexIVF_nlist(index.as_ptr()) };
        let dim = unsafe { sys::faiss_Index_d(index.as_ptr()) };
        let ntotal = unsafe { sys::faiss_Index_ntotal(index.as_ptr()) };
        if nlist == 0 || dim <= 0 || ntotal < 0 {
            return Err(corrupted(&format!(
                "nlist {nlist}, dimension {dim}, {ntotal} vectors"
            )));
        }
        std::mem::forget(guard);
        Ok(Self {
            index,
            quantizer,
            nlist,
            dim: dim as usize,
            ntotal: ntotal as u64,
        })
    }

    /// The number of inverted lists.
    pub fn nlist(&self) -> usize {
        self.nlist
    }

    /// The number of vectors indexed.
    pub fn ntotal(&self) -> u64 {
        self.ntotal
    }

    /// The vector dimension.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The `nprobe` lists nearest to `query` (clamped to `1..=nlist`), best first, with
    /// the inner product of their centroids.
    ///
    /// # Errors
    ///
    /// [`VectorStoreError::DimensionMismatch`] for a query of the wrong width, and
    /// [`VectorStoreError::SearchFailed`] when FAISS fails.
    pub fn coarse(
        &self,
        query: &[f32],
        nprobe: usize,
    ) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        self.check_query(query)?;
        let nprobe = nprobe.clamp(1, self.nlist);
        let mut scores = vec![0f32; nprobe];
        let mut lists = vec![-1 as sys::idx_t; nprobe];
        // SAFETY: the query holds `dim` floats and both outputs `nprobe` entries.
        check(unsafe {
            sys::faiss_Index_search(
                self.quantizer.as_ptr(),
                1,
                query.as_ptr(),
                nprobe as sys::idx_t,
                scores.as_mut_ptr(),
                lists.as_mut_ptr(),
            )
        })
        .map_err(search_failed)?;
        collect(&lists, &scores)
    }

    /// The `k` best slots for `query` among the `nprobe` nearest lists (clamped to
    /// `1..=nlist`), best first, restricted to `selector` when one is given. Fewer than
    /// `k` when fewer qualify.
    ///
    /// # Errors
    ///
    /// As [`Self::coarse`].
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        nprobe: usize,
        selector: Option<&Selector>,
    ) -> Result<Vec<(u32, f32)>, VectorStoreError> {
        self.check_query(query)?;
        // SAFETY: `self.index` is live, and the query was checked against its width.
        unsafe { search_ivf(self.index, query, k, nprobe.clamp(1, self.nlist), selector) }
    }

    fn check_query(&self, query: &[f32]) -> Result<(), VectorStoreError> {
        if query.len() == self.dim {
            Ok(())
        } else {
            Err(VectorStoreError::DimensionMismatch {
                store_dim: self.dim as u32,
                vector_dim: query.len() as u32,
            })
        }
    }
}

impl Drop for FaissIvf {
    fn drop(&mut self) {
        // SAFETY: the index is owned, and freeing it frees its quantizer and unmaps.
        unsafe { sys::faiss_Index_free(self.index.as_ptr()) }
    }
}

struct IndexGuard(NonNull<sys::FaissIndex>);

impl Drop for IndexGuard {
    fn drop(&mut self) {
        // SAFETY: the guard owns the index until it is forgotten.
        unsafe { sys::faiss_Index_free(self.0.as_ptr()) }
    }
}

fn search_failed(reason: String) -> VectorStoreError {
    VectorStoreError::SearchFailed {
        reason: format!("FAISS: {reason}"),
    }
}

/// `(label, score)` pairs, FAISS's `-1` padding dropped.
fn collect(labels: &[sys::idx_t], scores: &[f32]) -> Result<Vec<(u32, f32)>, VectorStoreError> {
    labels
        .iter()
        .zip(scores)
        .filter(|(&label, _)| label >= 0)
        .map(|(&label, &score)| {
            u32::try_from(label)
                .map(|label| (label, score))
                .map_err(|_| search_failed(format!("label {label} is not a slot")))
        })
        .collect()
}

/// # Safety
///
/// `index` is a live IVF index and `query` holds exactly its dimension's floats.
unsafe fn search_ivf(
    index: NonNull<sys::FaissIndex>,
    query: &[f32],
    k: usize,
    nprobe: usize,
    selector: Option<&Selector>,
) -> Result<Vec<(u32, f32)>, VectorStoreError> {
    if k == 0 {
        return Ok(Vec::new());
    }
    let sel = selector.map_or(ptr::null_mut(), |s| s.raw.as_ptr());
    let mut params = ptr::null_mut();
    // `max_codes` 0: no cap on the codes scanned.
    check(sys::faiss_SearchParametersIVF_new_with(
        &mut params,
        sel,
        nprobe,
        0,
    ))
    .map_err(search_failed)?;
    let params = ParamsGuard(params);
    let mut scores = vec![0f32; k];
    let mut labels = vec![-1 as sys::idx_t; k];
    check(sys::faiss_Index_search_with_params(
        index.as_ptr(),
        1,
        query.as_ptr(),
        k as sys::idx_t,
        params.0,
        scores.as_mut_ptr(),
        labels.as_mut_ptr(),
    ))
    .map_err(search_failed)?;
    collect(&labels, &scores)
}

struct ParamsGuard(*mut sys::FaissSearchParameters);

impl Drop for ParamsGuard {
    fn drop(&mut self) {
        // SAFETY: created by `faiss_SearchParametersIVF_new_with`, which does not take
        // ownership of the selector, so freeing it leaves the selector alone.
        unsafe { sys::faiss_SearchParametersIVF_free(self.0) }
    }
}

/// The slots a search may return: a FAISS `IDSelector`, freed on drop.
pub struct Selector {
    raw: NonNull<sys::FaissIDSelector>,
    /// The bitmap an `IDSelectorBitmap` points into; FAISS does not copy it.
    _bitmap: Option<Box<[u8]>>,
}

// SAFETY: a selector is immutable once built, and FAISS only calls its `const`
// `is_member`; the bitmap it reads is owned here and never written.
unsafe impl Send for Selector {}
unsafe impl Sync for Selector {}

impl Selector {
    /// Slot `i` is allowed when bit `i & 7` of `bitmap[i >> 3]` is set (FAISS's
    /// `IDSelectorBitmap` order); slots past the end are not.
    pub fn bitmap(bitmap: Box<[u8]>) -> Result<Self, VectorStoreError> {
        let mut raw = ptr::null_mut();
        // SAFETY: the bitmap's heap allocation does not move with the box and lives as
        // long as the selector.
        check(unsafe { sys::faiss_IDSelectorBitmap_new(&mut raw, bitmap.len(), bitmap.as_ptr()) })
            .map_err(search_failed)?;
        Self::wrap(raw, Some(bitmap))
    }

    /// Exactly `slots`, as a bitmap.
    pub fn slots(slots: impl IntoIterator<Item = u32>) -> Result<Self, VectorStoreError> {
        let mut bitmap = Vec::new();
        for slot in slots {
            let byte = (slot >> 3) as usize;
            if byte >= bitmap.len() {
                bitmap.resize(byte + 1, 0u8);
            }
            bitmap[byte] |= 1 << (slot & 7);
        }
        Self::bitmap(bitmap.into_boxed_slice())
    }

    /// The slots in `start..end`.
    pub fn range(start: u32, end: u32) -> Result<Self, VectorStoreError> {
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is a valid out-pointer.
        check(unsafe { sys::faiss_IDSelectorRange_new(&mut raw, start.into(), end.into()) })
            .map_err(search_failed)?;
        Self::wrap(raw, None)
    }

    fn wrap(
        raw: *mut sys::FaissIDSelector,
        bitmap: Option<Box<[u8]>>,
    ) -> Result<Self, VectorStoreError> {
        let raw = NonNull::new(raw).ok_or_else(|| search_failed("no selector returned".into()))?;
        Ok(Self {
            raw,
            _bitmap: bitmap,
        })
    }
}

impl Drop for Selector {
    fn drop(&mut self) {
        // SAFETY: owned; `IDSelector` has a virtual destructor.
        unsafe { sys::faiss_IDSelector_free(self.raw.as_ptr()) }
    }
}

/// Write an `IVF{nlist},SQ8` inner-product index over `vectors` (`dim` wide), ids = their
/// positions, to `path`: what the build tool makes, for tests.
#[cfg(test)]
pub(crate) fn write_test_index(path: &Path, dim: usize, nlist: usize, vectors: &[f32]) {
    write_test_index_trained_on(path, dim, nlist, vectors, vectors);
}

/// [`write_test_index`] trained on `train` rather than on `vectors`: the same `train`
/// gives the same centroids, as a delta built from its base's quantizer has.
#[cfg(test)]
pub(crate) fn write_test_index_trained_on(
    path: &Path,
    dim: usize,
    nlist: usize,
    train: &[f32],
    vectors: &[f32],
) {
    write_test_index_of(path, dim, &format!("IVF{nlist},SQ8"), train, vectors);
}

/// An inner-product index of the factory's `description` — `IVF8,SQ4`, `IVF8,PQ8` —
/// trained on `train`, over `vectors`, ids = their positions.
#[cfg(test)]
pub(crate) fn write_test_index_of(
    path: &Path,
    dim: usize,
    description: &str,
    train: &[f32],
    vectors: &[f32],
) {
    let description = CString::new(description).unwrap();
    let mut raw = std::ptr::null_mut();
    // SAFETY: the index is handed to `train_add_write`, which frees it.
    unsafe {
        check(sys::faiss_index_factory(
            &mut raw,
            dim as c_int,
            description.as_ptr(),
            sys::METRIC_INNER_PRODUCT,
        ))
        .unwrap();
        train_add_write(raw, dim, train, vectors, path);
    }
}

/// An empty `IVF{nlist},SQ8` inner-product index whose codes are of the vectors themselves
/// (`by_residual` false), not of their offsets from their lists' centroids: what the build
/// tool makes with `--no-residual`. The caller frees it.
#[cfg(test)]
pub(crate) fn new_test_index_non_residual(dim: usize, nlist: usize) -> *mut sys::FaissIndex {
    const QT_8BIT: c_int = 0;
    let (mut quantizer, mut raw) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: the index takes the quantizer and frees it with itself.
    unsafe {
        check(sys::faiss_IndexFlatIP_new_with(
            &mut quantizer,
            dim as sys::idx_t,
        ))
        .unwrap();
        check(sys::faiss_IndexIVFScalarQuantizer_new_with_metric(
            &mut raw,
            quantizer,
            dim,
            nlist,
            QT_8BIT,
            sys::METRIC_INNER_PRODUCT,
            0,
        ))
        .unwrap();
        sys::faiss_IndexIVFScalarQuantizer_set_own_fields(raw, 1);
    }
    raw
}

/// [`write_test_index_trained_on`], its codes of the vectors themselves: the build tool's
/// `--no-residual`.
#[cfg(test)]
pub(crate) fn write_test_index_non_residual(
    path: &Path,
    dim: usize,
    nlist: usize,
    train: &[f32],
    vectors: &[f32],
) {
    // SAFETY: the index is handed to `train_add_write`, which frees it.
    unsafe {
        train_add_write(
            new_test_index_non_residual(dim, nlist),
            dim,
            train,
            vectors,
            path,
        )
    }
}

/// Train `raw` on `train`, add `vectors` (ids = their positions), write it to `path` and
/// free it.
///
/// # Safety
///
/// `raw` is an index of width `dim`, owned by the caller and not used after.
#[cfg(test)]
unsafe fn train_add_write(
    raw: *mut sys::FaissIndex,
    dim: usize,
    train: &[f32],
    vectors: &[f32],
    path: &Path,
) {
    let n = vectors.len() / dim;
    let ids: Vec<sys::idx_t> = (0..n as sys::idx_t).collect();
    let fname = path_cstring(path).unwrap();
    // SAFETY: every buffer is as long as the call is told.
    unsafe {
        check(sys::faiss_Index_train(
            raw,
            (train.len() / dim) as sys::idx_t,
            train.as_ptr(),
        ))
        .unwrap();
        check(sys::faiss_Index_add_with_ids(
            raw,
            n as sys::idx_t,
            vectors.as_ptr(),
            ids.as_ptr(),
        ))
        .unwrap();
        check(sys::faiss_write_index_fname(raw, fname.as_ptr())).unwrap();
        sys::faiss_Index_free(raw);
    }
}

/// Write an index over `vectors`, ids = their positions, to `path`, on the trained quantizer
/// and SQ ranges of the index at `base`: what the build tool makes of a delta with
/// `--base-index`, for tests.
#[cfg(test)]
pub(crate) fn write_test_index_on(path: &Path, base: &Path, vectors: &[f32]) {
    let base = path_cstring(base).unwrap();
    let fname = path_cstring(path).unwrap();
    let mut raw = std::ptr::null_mut();
    // SAFETY: as in `write_test_index`; the index read is ours alone and freed below.
    unsafe {
        check(sys::faiss_read_index_fname(base.as_ptr(), 0, &mut raw)).unwrap();
        let n = vectors.len() / sys::faiss_Index_d(raw) as usize;
        let ids: Vec<sys::idx_t> = (0..n as sys::idx_t).collect();
        check(sys::faiss_Index_reset(raw)).unwrap();
        check(sys::faiss_Index_add_with_ids(
            raw,
            n as sys::idx_t,
            vectors.as_ptr(),
            ids.as_ptr(),
        ))
        .unwrap();
        check(sys::faiss_write_index_fname(raw, fname.as_ptr())).unwrap();
        sys::faiss_Index_free(raw);
    }
}

#[cfg(test)]
mod tests;
