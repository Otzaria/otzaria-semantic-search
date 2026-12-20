//! The IVF index beside a segment: a FAISS `IndexIVFScalarQuantizer` (inner product, 8-bit
//! codes) whose ids are the segment's slots, and the tables a search reads with it.
//!
//! A segment that keeps its VECTORS may ship a smaller index instead — 4-bit codes, or a
//! product quantizer (`IndexIVFPQ`) — which only picks candidates: every slot it reaches is
//! scored from VECTORS, and a filtered search scans exactly, whatever the set's switches
//! say ([`layout::CodeKind::scores_alone`]); the candidates it hands over grow as its codes
//! coarsen ([`layout::CodeKind::candidates`]). No segment leaves its vectors to one.
//!
//! * [`layout`] reads the index file's own bytes: list offsets, the scalar quantizer's
//!   ranges or the product quantizer's centroids, the coarse centroids. Pure Rust, compiled
//!   into every build.
//! * [`runs`] maps each book of the segment to its slots' runs inside the lists, so a
//!   search filtered to a few books scans exactly those codes.
//!   It also names each slot's list, which [`vectors`] reads to find and score one slot's
//!   code: how a slot is scored where the segment is searched through its index, and all a
//!   vectorless segment has in place of VECTORS.
//! * [`strip`] makes a vectorless segment from a full one and its index.
//! * [`prefetch`] asks the OS for the pages a search is about to read.
//! * [`merge`] writes a compacted segment's index from its sources' on one quantizer, and
//!   a retrain's relisted one, in bounded memory. It and the runs table read an index by
//!   positioned reads (`fileio`), never mapped.
//! * `faiss` (feature `faiss-ivf`) is the linked library: open, search, filter; and
//!   `SegmentIvf` puts them together for one segment. The rotation of an index built over
//!   rotated vectors (`<id>.ivf.rot`) is applied to every query in one place,
//!   [`IvfVectors::index_query`].

pub(crate) mod fileio;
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
