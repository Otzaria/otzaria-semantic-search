use super::{
    check_dim, check_penalties, hits, penalty_for, Candidate, QueryScorer, ScanPenalties,
    ScanRequest, ScanSet, Scorer,
};
use crate::cancellation::{CancellationToken, SCAN_CHECK_INTERVAL};
use crate::errors::VectorStoreError;
use crate::semantic::oxv::kernel::PreparedQuery;
use crate::semantic::resolve::{SelectedSlot, VectorHit};
use std::collections::HashMap;

pub(crate) fn scan_selected(
    set: &ScanSet<'_>,
    query: &PreparedQuery,
    request: &ScanRequest<'_>,
    selected: &[SelectedSlot],
    penalties: ScanPenalties,
    cancel: &CancellationToken,
) -> Result<Vec<VectorHit>, VectorStoreError> {
    cancel.scan_checkpoint(0)?;
    check_penalties(request, penalties)?;
    if request.top_k == 0 {
        return Ok(Vec::new());
    }
    check_dim(set, query)?;
    match QueryScorer::new(query) {
        QueryScorer::Int8(scorer) => select(set, &scorer, request, selected, penalties, cancel),
        QueryScorer::Int8PerVector(scorer) => {
            select(set, &scorer, request, selected, penalties, cancel)
        }
        QueryScorer::Rotated(scorer) => select(set, &scorer, request, selected, penalties, cancel),
        QueryScorer::Float(scorer) => select(set, &scorer, request, selected, penalties, cancel),
    }
}

fn select(
    set: &ScanSet<'_>,
    scorer: &impl Scorer,
    request: &ScanRequest<'_>,
    selected: &[SelectedSlot],
    penalties: ScanPenalties,
    cancel: &CancellationToken,
) -> Result<Vec<VectorHit>, VectorStoreError> {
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
        let scale = segment.segment.vector_scale(slot.slot).unwrap_or(1.0);
        let mut rank = scorer.rank(segment.segment.vector(slot.slot), scale);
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
