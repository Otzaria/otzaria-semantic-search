//! The IVF index beside a segment: a FAISS `IndexIVFScalarQuantizer` (inner product, 8-bit
//! codes) whose ids are the segment's slots, and the tables a search reads with it.
//!
//! * [`layout`] reads the index file's own bytes: list offsets, scalar-quantizer ranges,
//!   centroids. Pure Rust, compiled into every build.
//! * [`runs`] maps each book of the segment to its slots' runs inside the lists, so a
//!   search filtered to a few books scans exactly those codes.
//! * [`prefetch`] asks the OS for the pages a search is about to read.
//! * `faiss` (feature `faiss-ivf`) is the linked library: open, search, filter; and
//!   `SegmentIvf` puts the four together for one segment, with the rotation of an index
//!   built over rotated vectors (`<id>.ivf.rot`) applied to every query.

pub mod layout;
pub mod prefetch;
pub mod runs;

#[cfg(feature = "faiss-ivf")]
pub mod faiss;

#[cfg(feature = "faiss-ivf")]
mod segment;
#[cfg(feature = "faiss-ivf")]
pub use segment::{rotation_path, sidecar_paths, SegmentIvf, EXACT_FILTER_MAX, NPROBE};
