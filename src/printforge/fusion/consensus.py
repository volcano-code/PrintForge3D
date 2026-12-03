"""Atomic multi-view integration with positive-support consensus weights."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from printforge.foundation_models.contracts import ViewPrediction
from printforge.fusion.depth_integration import VoxelBounds, integrate_depth_frame
from printforge.fusion.weighted_tsdf import WeightedTSDF
from printforge.reliability.consensus import (
    CONSENSUS_POLICY_VERSION,
    ConsensusPolicy,
    build_consensus_evidence,
)
from printforge.reliability.visibility import VisibilityEvidence


@dataclass(frozen=True)
class ConsensusFusionReport:
    """Per-view observations/evidence plus the policy used to compute weights."""

    image_ids: tuple[str, ...]
    observation_counts: tuple[int, ...]
    evidence: tuple[VisibilityEvidence, ...]
    support_prior: float
    confidence_floor: float
    policy_version: str = CONSENSUS_POLICY_VERSION


def integrate_consensus_views(
    volume: WeightedTSDF,
    views: Sequence[ViewPrediction],
    *,
    voxel_bounds: VoxelBounds | None = None,
    max_voxels: int = 2_000_000,
    support_prior: float = 1.0,
    confidence_floor: float = 0.1,
    absolute_tolerance: float = 0.01,
    relative_tolerance: float = 0.01,
) -> ConsensusFusionReport:
    """Integrate original observations with the explicit consensus policy.

    This opt-in path leaves uniform and legacy visibility fusion unchanged.
    The view order, depth samples, masks, grid and ROI are preserved. Positive
    base-confidence observations keep positive weight, so the policy does not
    delete their voxel support. Geometry may still change with relative weights.

    All frames are staged in the existing TSDF transaction. Any input, work-limit
    or policy error leaves the original volume untouched. Concurrent writes to
    the same volume are unsupported; staging uses O(observed voxels) memory.
    """
    policy = ConsensusPolicy(support_prior, confidence_floor)
    if not isinstance(volume, WeightedTSDF) or volume.grid is None:
        raise ValueError("consensus fusion requires a grid-bound WeightedTSDF")
    ordered_views = tuple(views)
    if not ordered_views:
        raise ValueError("consensus fusion requires at least one view")
    image_ids = tuple(view.image_id for view in ordered_views)
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("view image IDs must be unique")
    counts = []
    evidences = []
    with volume.transaction() as staged:
        for reference in ordered_views:
            sources = tuple(view for view in ordered_views if view.image_id != reference.image_id)
            evidence = build_consensus_evidence(
                reference,
                sources,
                support_prior=policy.support_prior,
                confidence_floor=policy.confidence_floor,
                absolute_tolerance=absolute_tolerance,
                relative_tolerance=relative_tolerance,
            )
            if reference.intrinsics is None or reference.world_from_camera is None:
                raise ValueError("consensus fusion requires intrinsics and world_from_camera")
            counts.append(integrate_depth_frame(
                staged,
                reference.depth,
                reference.intrinsics,
                reference.world_from_camera,
                confidence=evidence.confidence,
                valid_mask=reference.valid_mask,
                voxel_bounds=voxel_bounds,
                max_voxels=max_voxels,
            ))
            evidences.append(evidence)
    return ConsensusFusionReport(
        image_ids, tuple(counts), tuple(evidences),
        policy.support_prior, policy.confidence_floor,
    )
