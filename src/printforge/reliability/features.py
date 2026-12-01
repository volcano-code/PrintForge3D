"""Observed-depth reprojection features; no reference geometry is an input."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import floor, isfinite

from printforge.foundation_models.contracts import (
    CoordinateFrame,
    DepthConvention,
    ViewPrediction,
    validate_world_from_camera,
)

FEATURE_NAMES = ("minimum_depth_disagreement", "mean_depth_disagreement", "support", "confidence")
Feature = tuple[float, float, float, float]


@dataclass(frozen=True)
class ReprojectionFeatures:
    """H x W x 4 features in [0, 1] and an H x W reference-validity mask."""

    values: tuple[tuple[Feature, ...], ...]
    valid_mask: tuple[tuple[bool, ...], ...]


def _camera(view: ViewPrediction) -> tuple[tuple[float, ...], ...]:
    if (
        view.depth_frame != CoordinateFrame.CAMERA
        or view.depth_convention != DepthConvention.CAMERA_Z
    ):
        raise ValueError("reprojection features require camera-frame camera-Z depth")
    if view.intrinsics is None or view.world_from_camera is None:
        raise ValueError("reprojection features require intrinsics and world_from_camera")
    if view.intrinsics.model != "PINHOLE" or any(view.intrinsics.distortion):
        raise ValueError("reprojection features require undistorted PINHOLE images")
    return validate_world_from_camera(view.world_from_camera)


def _valid_depth(view: ViewPrediction, u: int, v: int) -> float | None:
    if view.valid_mask is not None and not bool(view.valid_mask[v][u]):
        return None
    value = float(view.depth[v][u])
    return value if isfinite(value) and value > 0 else None


def build_features(
    reference: ViewPrediction,
    sources: Sequence[ViewPrediction],
    *,
    disagreement_scale: float = 0.05,
) -> ReprojectionFeatures:
    """Reproject reference samples into other cameras using nearest depth samples.

    Disagreements are ``abs(z_observed - z_projected) / z_projected`` divided
    by ``disagreement_scale`` and clipped to one. A missing source contributes
    no residual; support is the usable-source fraction. Without any usable
    source both residual channels are one. Occlusion is deliberately represented
    as disagreement rather than labeled automatically as an outlier.

    Only observed depth, calibration, masks, and optional base confidence enter
    these features. Clean synthetic depth is used separately for training labels.
    """
    if not isfinite(disagreement_scale) or disagreement_scale <= 0:
        raise ValueError("disagreement_scale must be finite and positive")
    if any(source.image_id == reference.image_id for source in sources):
        raise ValueError("reference view cannot be one of its own sources")
    if len({source.image_id for source in sources}) != len(sources):
        raise ValueError("source image IDs must be unique")
    reference_pose = _camera(reference)
    source_poses = [_camera(source) for source in sources]
    intrinsics = reference.intrinsics
    assert intrinsics is not None
    rows: list[tuple[Feature, ...]] = []
    masks: list[tuple[bool, ...]] = []
    for v in range(reference.height):
        row: list[Feature] = []
        mask: list[bool] = []
        for u in range(reference.width):
            depth = _valid_depth(reference, u, v)
            if depth is None:
                row.append((1.0, 1.0, 0.0, 0.0))
                mask.append(False)
                continue
            confidence = 1.0 if reference.confidence is None else float(reference.confidence[v][u])
            if not isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("base confidence must be finite and in [0, 1]")
            camera_point = (
                (u - intrinsics.cx) * depth / intrinsics.fx,
                (v - intrinsics.cy) * depth / intrinsics.fy,
                depth,
            )
            world_point = tuple(
                sum(reference_pose[r][c] * camera_point[c] for c in range(3)) + reference_pose[r][3]
                for r in range(3)
            )
            residuals: list[float] = []
            for source, pose in zip(sources, source_poses, strict=True):
                relative_point = tuple(world_point[c] - pose[c][3] for c in range(3))
                point = tuple(
                    sum(pose[c][r] * relative_point[c] for c in range(3)) for r in range(3)
                )
                if any(not isfinite(value) for value in point) or point[2] <= 0:
                    continue
                source_intrinsics = source.intrinsics
                assert source_intrinsics is not None
                projected_u = source_intrinsics.fx * point[0] / point[2] + source_intrinsics.cx
                projected_v = source_intrinsics.fy * point[1] / point[2] + source_intrinsics.cy
                if not isfinite(projected_u) or not isfinite(projected_v):
                    continue
                pixel_u, pixel_v = floor(projected_u + 0.5), floor(projected_v + 0.5)
                if not 0 <= pixel_u < source.width or not 0 <= pixel_v < source.height:
                    continue
                observed = _valid_depth(source, pixel_u, pixel_v)
                if observed is not None:
                    residuals.append(
                        min(1.0, abs(observed - point[2]) / point[2] / disagreement_scale)
                    )
            support = len(residuals) / len(sources) if sources else 0.0
            minimum = min(residuals) if residuals else 1.0
            mean = sum(residuals) / len(residuals) if residuals else 1.0
            row.append((minimum, mean, support, confidence))
            mask.append(True)
        rows.append(tuple(row))
        masks.append(tuple(mask))
    return ReprojectionFeatures(tuple(rows), tuple(masks))
