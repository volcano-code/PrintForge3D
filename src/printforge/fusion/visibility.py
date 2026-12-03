"""Visibility-aware multi-view integration built on the CPU TSDF reference."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from printforge.foundation_models.contracts import ViewPrediction
from printforge.fusion.depth_integration import VoxelBounds, integrate_depth_frame
from printforge.fusion.weighted_tsdf import WeightedTSDF
from printforge.reliability.visibility import VisibilityEvidence, build_visibility_evidence


@dataclass(frozen=True)
class VisibilityFusionReport:
    """Per-view evidence and the number of unique TSDF updates submitted."""

    image_ids: tuple[str, ...]
    observation_counts: tuple[int, ...]
    evidence: tuple[VisibilityEvidence, ...]


def integrate_visibility_aware_views(
    volume: WeightedTSDF,
    views: Sequence[ViewPrediction],
    *,
    voxel_bounds: VoxelBounds | None = None,
    max_voxels: int = 2_000_000,
    absolute_tolerance: float = 0.01,
    relative_tolerance: float = 0.01,
) -> VisibilityFusionReport:
    """Integrate views after separating visible contradictions from occlusions.

    Each view is checked against all other views. A nearer source surface marks
    the reference point as occluded and does not suppress it; a farther observed
    surface is a visible contradiction and reduces its weight. Unobserved source
    pixels remain neutral. Views are integrated in caller order, matching the
    bounded TSDF's documented frame-order semantics. The entire call is atomic:
    malformed input or a work-limit failure in any frame leaves the original
    volume unchanged. Staging costs O(number of observed voxels) extra memory;
    concurrent writes to the same volume are unsupported.
    """
    if not isinstance(volume, WeightedTSDF) or volume.grid is None:
        raise ValueError("visibility-aware fusion requires a grid-bound WeightedTSDF")
    ordered_views = tuple(views)
    if not ordered_views:
        raise ValueError("visibility-aware fusion requires at least one view")
    image_ids = tuple(view.image_id for view in ordered_views)
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("view image IDs must be unique")

    counts = []
    evidences = []
    with volume.transaction() as staged:
        for reference in ordered_views:
            sources = tuple(view for view in ordered_views if view.image_id != reference.image_id)
            evidence = build_visibility_evidence(
                reference,
                sources,
                absolute_tolerance=absolute_tolerance,
                relative_tolerance=relative_tolerance,
            )
            if reference.intrinsics is None or reference.world_from_camera is None:
                raise ValueError(
                    "visibility-aware fusion requires intrinsics and world_from_camera"
                )
            count = integrate_depth_frame(
                staged,
                reference.depth,
                reference.intrinsics,
                reference.world_from_camera,
                valid_mask=reference.valid_mask,
                confidence=evidence.confidence,
                voxel_bounds=voxel_bounds,
                max_voxels=max_voxels,
            )
            counts.append(count)
            evidences.append(evidence)

    return VisibilityFusionReport(image_ids, tuple(counts), tuple(evidences))
