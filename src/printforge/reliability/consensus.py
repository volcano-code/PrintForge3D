"""Positive-support weighting alongside the original visibility rule.

This is a deterministic reliability heuristic, not a calibrated probability.
Occlusion retains its geometric label but is not independent confirmation of
the projected surface. Missing source observations do not enter the score.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite, ulp

from printforge.foundation_models.contracts import ViewPrediction
from printforge.reliability.visibility import VisibilityEvidence, build_visibility_evidence

CONSENSUS_POLICY_VERSION = "positive-support-v1"


def _positive_finite(value, name):
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if isinstance(value, bool) or not isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return normalized


@dataclass(frozen=True)
class ConsensusPolicy:
    """Fixed confidence policy; defaults are declared before benchmark runs."""

    support_prior: float = 1.0
    confidence_floor: float = 0.1

    def __post_init__(self):
        prior = _positive_finite(self.support_prior, "support_prior")
        floor = _positive_finite(self.confidence_floor, "confidence_floor")
        if floor > 1:
            raise ValueError("confidence_floor must lie in (0, 1]")
        object.__setattr__(self, "support_prior", prior)
        object.__setattr__(self, "confidence_floor", floor)


def build_consensus_evidence(
    reference: ViewPrediction,
    sources: Sequence[ViewPrediction],
    *,
    support_prior: float = 1.0,
    confidence_floor: float = 0.1,
    absolute_tolerance: float = 0.01,
    relative_tolerance: float = 0.01,
) -> VisibilityEvidence:
    """Replace only fusion confidence using positive cross-view agreement.

    For counts C/O/D/U = consistent/occluded/contradicted/unobserved,
    n = C + O + D and s = (C + support_prior) / (n + support_prior).
    The multiplier is confidence_floor + (1 - confidence_floor) * s.
    It multiplies the original reference confidence, never legacy visibility
    confidence. With no observed sources, confidence therefore stays unchanged.

    Classifications, six visibility features and validity are unchanged. The
    floor retains positive observations rather than hard-deleting unsupported
    surfaces. A subnormal product is rounded up to the smallest positive float
    if needed to preserve that property. Invalid or explicitly zero-confidence
    reference observations remain zero-weight.

    Agreement improves the score, but correlated wrong depths may agree and
    genuine occluded surfaces may lack support. Two disagreeing same-camera
    observations receive equal weights; the rule does not infer which is true.
    """
    policy = ConsensusPolicy(support_prior, confidence_floor)
    evidence = build_visibility_evidence(
        reference,
        sources,
        absolute_tolerance=absolute_tolerance,
        relative_tolerance=relative_tolerance,
    )
    rows = []
    for y, valid_row in enumerate(evidence.valid_mask):
        row = []
        for x, valid in enumerate(valid_row):
            base = evidence.features[y][x][-1]
            if not valid or base == 0:
                row.append(0.0)
                continue
            consistent, occluded, contradicted, _ = evidence.counts[y][x]
            observed = consistent + occluded + contradicted
            support = (consistent + policy.support_prior) / (observed + policy.support_prior)
            factor = policy.confidence_floor + (1.0 - policy.confidence_floor) * support
            row.append(max(ulp(0.0), base * factor))
        rows.append(tuple(row))
    return replace(evidence, confidence=tuple(rows))
