"""Visibility-aware cross-view evidence for occlusion-safe depth reliability.

A projected reference point is compared with the nearest valid camera-Z depth
sample in each source view. A nearer source surface is treated as occlusion,
not as a contradiction; a farther observed surface means the projected point
lies in source free space and is contradictory. Missing observations stay
unknown. No ground-truth geometry is read by this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from math import floor, isfinite

from printforge.foundation_models.contracts import (
    CoordinateFrame,
    DepthConvention,
    ViewPrediction,
    validate_world_from_camera,
)

VisibilityCounts = tuple[int, int, int, int]
VisibilityFeature = tuple[float, float, float, float, float, float]

VISIBILITY_FEATURE_NAMES = (
    "consistent_fraction",
    "contradicted_fraction",
    "occluded_fraction",
    "observed_fraction",
    "mean_visible_residual",
    "base_confidence",
)


class VisibilityClass(str, Enum):
    """Relationship between a projected point and a source depth observation."""

    CONSISTENT = "consistent"
    OCCLUDED = "occluded"
    CONTRADICTED = "contradicted"
    UNOBSERVED = "unobserved"


@dataclass(frozen=True)
class VisibilityEvidence:
    """Per-reference-pixel counts, normalized features, and fusion weights.

    counts uses the fixed order (consistent, occluded, contradicted, unobserved).
    features is H x W x 6. confidence is ready for depth-frame integration.
    Invalid reference pixels have zero confidence.
    """

    counts: tuple[tuple[VisibilityCounts, ...], ...]
    features: tuple[tuple[VisibilityFeature, ...], ...]
    confidence: tuple[tuple[float, ...], ...]
    valid_mask: tuple[tuple[bool, ...], ...]


def _finite_nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and non-negative")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and non-negative") from exc
    if not isfinite(normalized) or normalized < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return normalized


def _positive_depth(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and positive")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if not isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return normalized


def classify_visibility(
    projected_depth: float,
    observed_depth: float | None,
    *,
    absolute_tolerance: float = 0.01,
    relative_tolerance: float = 0.01,
) -> VisibilityClass:
    """Classify one camera-Z comparison without confusing occlusion and error.

    Let delta = observed_depth - projected_depth and
    tol = max(absolute_tolerance, relative_tolerance * max(zp, zo)).

    - abs(delta) <= tol: consistent.
    - delta < -tol: occluded by a nearer source surface.
    - delta > tol: contradicted; the point lies in observed free space.
    - Missing source depth: unobserved.

    absolute_tolerance uses the same physical length unit as depth;
    relative_tolerance is dimensionless.
    """
    projected = _positive_depth(projected_depth, "projected_depth")
    absolute = _finite_nonnegative(absolute_tolerance, "absolute_tolerance")
    relative = _finite_nonnegative(relative_tolerance, "relative_tolerance")
    if observed_depth is None:
        return VisibilityClass.UNOBSERVED
    observed = _positive_depth(observed_depth, "observed_depth")
    tolerance = max(absolute, relative * max(projected, observed))
    delta = observed - projected
    if abs(delta) <= tolerance:
        return VisibilityClass.CONSISTENT
    if delta < 0:
        return VisibilityClass.OCCLUDED
    return VisibilityClass.CONTRADICTED


def _normalized_residual(projected: float, observed: float, absolute: float, relative: float):
    """Return a bounded residual even when a finite relative tolerance overflows."""
    scale = max(projected, observed)
    difference = abs(observed - projected)
    tolerance = max(absolute, relative * scale, 1e-12)
    if isfinite(tolerance):
        return min(1.0, difference / tolerance)
    # Positive finite depths imply difference <= scale. Dividing in this order
    # avoids overflowing the product while retaining the finite normalized value.
    return min(1.0, (difference / scale) / relative)


def _camera(view: ViewPrediction) -> tuple[tuple[float, ...], ...]:
    if (
        view.depth_frame is not CoordinateFrame.CAMERA
        or view.depth_convention is not DepthConvention.CAMERA_Z
    ):
        raise ValueError("visibility evidence requires camera-frame camera-Z depth")
    if view.intrinsics is None or view.world_from_camera is None:
        raise ValueError("visibility evidence requires intrinsics and world_from_camera")
    if view.intrinsics.model != "PINHOLE" or any(view.intrinsics.distortion):
        raise ValueError("visibility evidence requires undistorted PINHOLE images")
    return validate_world_from_camera(view.world_from_camera)


def _valid_depth(view: ViewPrediction, u: int, v: int) -> float | None:
    if view.valid_mask is not None and not bool(view.valid_mask[v][u]):
        return None
    value = float(view.depth[v][u])
    return value if isfinite(value) and value > 0 else None


def build_visibility_evidence(
    reference: ViewPrediction,
    sources: Sequence[ViewPrediction],
    *,
    absolute_tolerance: float = 0.01,
    relative_tolerance: float = 0.01,
) -> VisibilityEvidence:
    """Build occlusion-aware evidence by reprojecting each valid reference pixel.

    Occluded and unobserved sources do not reduce confidence. Among sources
    where the point should be visible, confidence is multiplied by the fraction
    that agree. If no source can observe the point, base confidence is retained:
    lack of evidence is not evidence of an outlier.

    Only observed depth, calibration, masks, and optional base confidence are
    inputs. Synthetic ground-truth labels remain outside this inference path.
    Source confidence does not gate comparisons; mask unreliable source pixels
    explicitly. Every supplied reference confidence must be finite in [0, 1],
    including at masked or invalid-depth pixels. Zero, negative, and nonfinite
    numeric depths are invalid observations rather than free-space evidence.
    """
    absolute = _finite_nonnegative(absolute_tolerance, "absolute_tolerance")
    relative = _finite_nonnegative(relative_tolerance, "relative_tolerance")
    if any(source.image_id == reference.image_id for source in sources):
        raise ValueError("reference view cannot be one of its own sources")
    if len({source.image_id for source in sources}) != len(sources):
        raise ValueError("source image IDs must be unique")

    reference_pose = _camera(reference)
    source_poses = tuple(_camera(source) for source in sources)
    intrinsics = reference.intrinsics
    assert intrinsics is not None
    total_sources = len(sources)

    count_rows: list[tuple[VisibilityCounts, ...]] = []
    feature_rows: list[tuple[VisibilityFeature, ...]] = []
    confidence_rows: list[tuple[float, ...]] = []
    mask_rows: list[tuple[bool, ...]] = []

    for v in range(reference.height):
        count_row: list[VisibilityCounts] = []
        feature_row: list[VisibilityFeature] = []
        confidence_row: list[float] = []
        mask_row: list[bool] = []
        for u in range(reference.width):
            base_confidence = (
                1.0 if reference.confidence is None else float(reference.confidence[v][u])
            )
            if not isfinite(base_confidence) or not 0 <= base_confidence <= 1:
                raise ValueError("base confidence must be finite and in [0, 1]")
            depth = _valid_depth(reference, u, v)
            if depth is None:
                count_row.append((0, 0, 0, total_sources))
                feature_row.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                confidence_row.append(0.0)
                mask_row.append(False)
                continue

            camera_point = (
                ((u - intrinsics.cx) / intrinsics.fx) * depth,
                ((v - intrinsics.cy) / intrinsics.fy) * depth,
                depth,
            )
            world_point = tuple(
                sum(reference_pose[r][c] * camera_point[c] for c in range(3))
                + reference_pose[r][3]
                for r in range(3)
            )
            if any(not isfinite(value) for value in world_point):
                raise ValueError("reference reprojection exceeds finite coordinate range")

            consistent = occluded = contradicted = unobserved = 0
            residuals: list[float] = []
            for source, pose in zip(sources, source_poses, strict=True):
                relative_point = tuple(world_point[c] - pose[c][3] for c in range(3))
                point = tuple(
                    sum(pose[c][r] * relative_point[c] for c in range(3))
                    for r in range(3)
                )
                if any(not isfinite(value) for value in point) or point[2] <= 0:
                    unobserved += 1
                    continue

                source_intrinsics = source.intrinsics
                assert source_intrinsics is not None
                projected_u = source_intrinsics.fx * (point[0] / point[2]) + source_intrinsics.cx
                projected_v = source_intrinsics.fy * (point[1] / point[2]) + source_intrinsics.cy
                if (
                    not isfinite(projected_u)
                    or not isfinite(projected_v)
                    or not (-0.5 <= projected_u < source.width - 0.5)
                    or not (-0.5 <= projected_v < source.height - 0.5)
                ):
                    unobserved += 1
                    continue

                pixel_u, pixel_v = floor(projected_u + 0.5), floor(projected_v + 0.5)
                observed = _valid_depth(source, pixel_u, pixel_v)
                classification = classify_visibility(
                    point[2],
                    observed,
                    absolute_tolerance=absolute,
                    relative_tolerance=relative,
                )
                if classification is VisibilityClass.CONSISTENT:
                    consistent += 1
                elif classification is VisibilityClass.OCCLUDED:
                    occluded += 1
                elif classification is VisibilityClass.CONTRADICTED:
                    contradicted += 1
                else:
                    unobserved += 1

                if classification in (
                    VisibilityClass.CONSISTENT,
                    VisibilityClass.CONTRADICTED,
                ):
                    assert observed is not None
                    residuals.append(_normalized_residual(point[2], observed, absolute, relative))

            visible = consistent + contradicted
            observed_count = consistent + occluded + contradicted
            consistent_fraction = consistent / visible if visible else 0.0
            contradicted_fraction = contradicted / visible if visible else 0.0
            occluded_fraction = occluded / total_sources if total_sources else 0.0
            observed_fraction = observed_count / total_sources if total_sources else 0.0
            mean_residual = sum(residuals) / len(residuals) if residuals else 0.0

            # Occlusion and missing coverage are neutral. Only visible-source
            # contradictions reduce the reference observation's fusion weight.
            agreement = consistent / visible if visible else 1.0
            confidence = base_confidence * agreement

            count_row.append((consistent, occluded, contradicted, unobserved))
            feature_row.append(
                (
                    consistent_fraction,
                    contradicted_fraction,
                    occluded_fraction,
                    observed_fraction,
                    mean_residual,
                    base_confidence,
                )
            )
            confidence_row.append(confidence)
            mask_row.append(True)

        count_rows.append(tuple(count_row))
        feature_rows.append(tuple(feature_row))
        confidence_rows.append(tuple(confidence_row))
        mask_rows.append(tuple(mask_row))

    return VisibilityEvidence(
        tuple(count_rows),
        tuple(feature_rows),
        tuple(confidence_rows),
        tuple(mask_rows),
    )
