use super::{
    check_dim, check_penalties, hits, penalty_for, Candidate, QueryScorer, ScanPenalties,
    ScanRequest, ScanSet, Scorer, SlotRanker,
};
use crate::cancellation::{CancellationToken, SCAN_CHECK_INTERVAL};
use crate::errors::VectorStoreError;
use crate::semantic::ivf::vectors::IvfVectors;
use crate::semantic::oxv::kernel::PreparedQuery;
use crate::semantic::resolve::{SelectedSlot, VectorHit};
use std::collections::HashMap;

/// The best of `selected`, each scored as [`SlotRanker`] decides from `indexes` (with the
/// raw `query`) and `rerank`, and from VECTORS with `prepared` elsewhere.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_selected(
    set: &ScanSet<'_>,
    indexes: &[Option<&IvfVectors>],
    query: &[f32],
    prepared: &PreparedQuery,
    request: &ScanRequest<'_>,
    selected: &[SelectedSlot],
    penalties: ScanPenalties,
    cancel: &CancellationToken,
    rerank: bool,
) -> Result<Vec<VectorHit>, VectorStoreError> {
    cancel.scan_checkpoint(0)?;
    check_penalties(request, penalties)?;
    if request.top_k == 0 {
        return Ok(Vec::new());
    }
    check_dim(set, prepared)?;
    let indexes = indexes.iter().copied();
    macro_rules! ranked {
        ($scorer:expr) => {
            select(
                &SlotRanker::new(set, $scorer, indexes, query, rerank)?,
                request,
                selected,
                penalties,
                cancel,
            )
        };
    }
    match QueryScorer::new(prepared) {
        QueryScorer::Int8(scorer) => ranked!(&scorer),
        QueryScorer::Int8PerVector(scorer) => ranked!(&scorer),
        QueryScorer::Rotated(scorer) => ranked!(&scorer),
        QueryScorer::Float(scorer) => ranked!(&scorer),
    }
}

fn select<S: Scorer>(
    ranker: &SlotRanker<'_, S>,
    request: &ScanRequest<'_>,
    selected: &[SelectedSlot],
    penalties: ScanPenalties,
    cancel: &CancellationToken,
) -> Result<Vec<VectorHit>, VectorStoreError> {
    let (set, scorer) = (ranker.set, ranker.scorer());
    let mut by_key = HashMap::new();
    for (visited, wanted) in selected.iter().enumerate() {
        if visited.is_multiple_of(SCAN_CHECK_INTERVAL) {
            cancel.scan_checkpoint(visited)?;
        }
        let slot = wanted.slot;
        let Some(segment) = set.segments.get(slot.seg as usize) else {
            continue;
        };
        if slot.slot >= segment.segment.slot_count() || segment.is_deleted(slot.slot) {
            continue;
        }
        let key = segment.segment.key(slot.slot);
        if !key.same_text(slot.key) {
            continue;
        }
        let mut rank = ranker.rank(slot.seg, slot.slot)?;
        let penalty = penalty_for(wanted.window, penalties);
        if penalty != 0.0 {
            rank = scorer.penalize(rank, penalty);
        }
        let candidate = Candidate {
            rank,
            key,
            seg: slot.seg,
            slot: slot.slot,
            window: wanted.window,
        };
        let kept = by_key.entry(key).or_insert(candidate);
        if Candidate::best_first(&candidate, kept).is_lt() {
            *kept = candidate;
        }
    }
    let mut found: Vec<_> = by_key.into_values().collect();
    found.sort_unstable_by(Candidate::best_first);
    found.truncate(request.top_k);
    cancel.check_scan_cancelled()?;
    Ok(hits(set, found, request, penalties, scorer))
}
