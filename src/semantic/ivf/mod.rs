//! The IVF index beside a segment: a FAISS `IndexIVFScalarQuantizer` (inner product, 8-bit
//! codes) whose ids are the segment's slots, and the tables a search reads with it.
//!
//! * [`layout`] reads the index file's own bytes: list offsets, scalar-quantizer ranges,
//!   centroids. Pure Rust, compiled into every build.
//! * [`runs`] maps each book of the segment to its slots' runs inside the lists, so a
//!   search filtered to a few books scans exactly those codes.
//!   It also names each slot's list, which [`vectors`] reads to find and score one slot's
//!   code: how a slot is scored where the segment is searched through its index, and all a
//!   vectorless segment has in place of VECTORS.
//! * [`strip`] makes a vectorless segment from a full one and its index.
//! * [`prefetch`] asks the OS for the pages a search is about to read.
//! * [`merge`] writes a compacted segment's index from its sources' on one quantizer.
//! * `faiss` (feature `faiss-ivf`) is the linked library: open, search, filter; and
//!   `SegmentIvf` puts them together for one segment. The rotation of an index built over
//!   rotated vectors (`<id>.ivf.rot`) is applied to every query in one place,
//!   [`IvfVectors::index_query`].

pub mod layout;
pub mod merge;
pub mod prefetch;
pub mod runs;
pub mod strip;
pub mod vectors;

pub use vectors::{rotation_path, sidecar_paths, IvfVectors};

#[cfg(feature = "faiss-ivf")]
pub mod faiss;

#[cfg(feature = "faiss-ivf")]
mod segment;
#[cfg(feature = "faiss-ivf")]
pub use segment::{SegmentIvf, EXACT_FILTER_MAX, NPROBE};
