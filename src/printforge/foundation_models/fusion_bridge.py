"""Explicit metre/camera-Z boundary between reconstruction backends and fusion.

This CPU reference deliberately samples existing pixels; it does not resize or
interpolate depth across edges. Learned metric scale is carried as provenance,
not upgraded to independently verified scale by unit conversion.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Integral
from typing import Any

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    CoordinateFrame,
    DepthConvention,
    LengthUnit,
    ReconstructionBatch,
    ViewPrediction,
)
from printforge.fusion.consensus import integrate_consensus_views
from printforge.fusion.depth_integration import VoxelBounds, integrate_depth_frame
from printforge.fusion.visibility import integrate_visibility_aware_views
from printforge.fusion.weighted_tsdf import WeightedTSDF


@dataclass(frozen=True)
class BatchFusionReport:
    """JSON-compatible summary of the exact observations offered to fusion."""

    method: str
    image_ids: tuple[str, ...]
    observation_counts: tuple[int, ...]
    valid_pixel_counts: tuple[int, ...]
    observed_voxels: int
    length_unit: str
    metric_scale_verified: bool
    normalization: Mapping[str, Any]
    # Per-view totals ordered consistent, occluded, contradicted, unobserved.
    # Empty for uniform fusion, which does not compute visibility evidence.
    evidence_counts: tuple[tuple[int, int, int, int], ...] = ()


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _number(value: Any, name: str) -> float:
    try:
        return float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric") from exc


def _mask(value: Any) -> bool:
    normalized = _number(value, "valid_mask")
    if normalized not in (0.0, 1.0):
        raise ValueError("valid_mask values must be boolean or numeric 0/1")
    return bool(normalized)


def _normalize_view(view: ViewPrediction, scale: float, stride: int, max_depth_m: float):
    if view.depth_frame is not CoordinateFrame.CAMERA:
        raise ValueError("fusion requires camera-frame depth")
    if view.intrinsics is None or view.world_from_camera is None:
        raise ValueError("fusion requires intrinsics and world_from_camera for every view")
    camera = view.intrinsics
    if camera.model != "PINHOLE" or any(camera.distortion):
        raise ValueError("fusion requires undistorted PINHOLE intrinsics")

    depth_rows, confidence_rows, mask_rows = [], [], []
    invalid_depth_count = masked_count = depth_limit_count = 0
    for v in range(view.height):
        depth_row, confidence_row, mask_row = [], [], []
        for u in range(view.width):
            # Check all supplied confidence/mask pixels, including discarded
            # samples, rather than hiding malformed backend outputs by decimation.
            weight = 1.0 if view.confidence is None else _number(
                view.confidence[v][u], "confidence"
            )
            if not isfinite(weight) or not 0.0 <= weight <= 1.0:
                raise ValueError("confidence must be finite and in [0, 1]")
            source_valid = True if view.valid_mask is None else _mask(view.valid_mask[v][u])
            valid = source_valid
            if v % stride or u % stride:
                continue
            depth = _number(view.depth[v][u], "depth") * scale
            if not isfinite(depth) or depth <= 0.0:
                invalid_depth_count += 1
                valid = False
                depth = 0.0
            elif view.depth_convention is DepthConvention.ALONG_RAY:
                ray_norm = hypot(1.0, (u - camera.cx) / camera.fx, (v - camera.cy) / camera.fy)
                if not isfinite(ray_norm):
                    raise ValueError("intrinsics exceed finite ray-coordinate range")
                depth /= ray_norm
                if depth <= 0.0:  # Extreme finite values can underflow during ray conversion.
                    invalid_depth_count += 1
                    valid = False
            if depth > max_depth_m:
                depth_limit_count += 1
                valid = False
            if not source_valid:
                masked_count += 1
            # Keep rejected depths zero as well as masked, so downstream users
            # cannot accidentally consume their numerical values as observations.
            depth_row.append(depth if valid else 0.0)
            confidence_row.append(weight)
            mask_row.append(valid)
        if v % stride == 0:
            depth_rows.append(tuple(depth_row))
            confidence_rows.append(tuple(confidence_row))
            mask_rows.append(tuple(mask_row))
    height, width = len(depth_rows), len(depth_rows[0])
    pose = tuple(tuple(value * scale if c == 3 and r < 3 else value
                       for c, value in enumerate(row))
                 for r, row in enumerate(view.world_from_camera))
    normalized = ViewPrediction(
        image_id=view.image_id,
        width=width,
        height=height,
        depth=tuple(depth_rows),
        confidence=None if view.confidence is None else tuple(confidence_rows),
        valid_mask=tuple(mask_rows),
        intrinsics=CameraIntrinsics(
            camera.fx / stride, camera.fy / stride,
            camera.cx / stride, camera.cy / stride, width, height,
        ),
        world_from_camera=pose,
        depth_frame=CoordinateFrame.CAMERA,
        depth_convention=DepthConvention.CAMERA_Z,
    )
    audit = {
        "image_id": view.image_id,
        "source_size": [view.width, view.height],
        "fusion_size": [width, height],
        "source_depth_convention": view.depth_convention.value,
        "sampled_pixels": width * height,
        "valid_pixels": sum(sum(row) for row in mask_rows),
        "invalid_depth_samples": invalid_depth_count,
        "source_masked_samples": masked_count,
        "depth_limit_samples": depth_limit_count,
    }
    return normalized, audit


def prepare_fusion_batch(
    batch: ReconstructionBatch,
    *,
    stride: int = 1,
    max_depth_m: float = 5.0,
) -> ReconstructionBatch:
    """Copy a batch into bounded, calibrated camera-Z observations in metres.

    Translations and depth are scaled together. Unknown units, missing poses,
    distorted cameras, and malformed confidence/masks fail before integration.
    Non-positive/non-finite numeric depths are missing observations. The range
    limit applies to camera-Z *after* conversion and is explicitly reported.

    A stride ``s`` selects original pixels ``[::s, ::s]``. Intrinsics are divided
    by ``s`` with no half-pixel offset: the output integer pixel (u, v) represents
    original integer pixel (s*u, s*v). This is sampling, not image resizing.
    Point maps are not consumed; poses and depth determine projective fusion.
    No input array, pose, metadata mapping, or validity mask is modified.
    """
    if not isinstance(batch, ReconstructionBatch):
        raise ValueError("batch must be a ReconstructionBatch")
    if batch.coordinate_frame is not CoordinateFrame.WORLD:
        raise ValueError("fusion requires a shared world-coordinate batch")
    if batch.length_unit is LengthUnit.UNKNOWN:
        raise ValueError("fusion requires explicit metre or millimetre units")
    stride = _positive_integer(stride, "stride")
    limit = _number(max_depth_m, "max_depth_m")
    if isinstance(max_depth_m, bool) or not isfinite(limit) or limit <= 0:
        raise ValueError("max_depth_m must be finite and positive")
    scale = 0.001 if batch.length_unit is LengthUnit.MILLIMETER else 1.0
    prepared = tuple(_normalize_view(view, scale, stride, limit) for view in batch.views)
    metadata = dict(batch.metadata)
    metadata["metric_scale_verified"] = batch.metadata.get("metric_scale_verified", False)
    metadata["fusion_preparation"] = {
        "source_backend": batch.backend,
        "source_length_unit": batch.length_unit.value,
        "length_unit": LengthUnit.METER.value,
        "unit_scale_to_metre": scale,
        "depth_convention": DepthConvention.CAMERA_Z.value,
        "sampling": "integer_pixels_from_origin",
        "stride": stride,
        "max_depth_m": limit,
        "pointmap_consumed": False,
        "views": [audit for _, audit in prepared],
    }
    return ReconstructionBatch(
        backend=batch.backend,
        coordinate_frame=CoordinateFrame.WORLD,
        length_unit=LengthUnit.METER,
        views=tuple(view for view, _ in prepared),
        metadata=metadata,
    )


def integrate_reconstruction_batch(
    volume: WeightedTSDF,
    batch: ReconstructionBatch,
    *,
    method: str = "uniform",
    stride: int = 1,
    max_depth_m: float = 5.0,
    voxel_bounds: VoxelBounds | None = None,
    max_voxels: int = 2_000_000,
    absolute_tolerance: float = 0.01,
    relative_tolerance: float = 0.01,
) -> BatchFusionReport:
    """Normalize and atomically fuse all views using a metre-based volume.

    ``uniform`` assigns every retained depth sample unit weight, ignoring model
    confidence. ``legacy`` and ``consensus`` use the existing visibility policies
    and bounded base confidence as relative weights, not calibrated probability.
    The caller must express voxel spacing, origin, truncation and absolute
    tolerance in metres. A work-limit error in any view rolls back every view.
    The max_voxels bound applies to each frame's conservative candidate box.
    """
    if not isinstance(volume, WeightedTSDF) or volume.grid is None:
        raise ValueError("batch fusion requires a grid-bound WeightedTSDF in metres")
    if method not in ("uniform", "legacy", "consensus"):
        raise ValueError("method must be uniform, legacy, or consensus")
    max_voxels = _positive_integer(max_voxels, "max_voxels")
    normalized = prepare_fusion_batch(batch, stride=stride, max_depth_m=max_depth_m)
    evidence_counts = ()
    if method == "uniform":
        counts = []
        with volume.transaction() as staged:
            for view in normalized.views:
                counts.append(integrate_depth_frame(
                    staged, view.depth, view.intrinsics, view.world_from_camera,
                    valid_mask=view.valid_mask, voxel_bounds=voxel_bounds,
                    max_voxels=max_voxels,
                ))
        observation_counts = tuple(counts)
    else:
        integrate = (integrate_visibility_aware_views if method == "legacy"
                     else integrate_consensus_views)
        report = integrate(
            volume, normalized.views, voxel_bounds=voxel_bounds, max_voxels=max_voxels,
            absolute_tolerance=absolute_tolerance, relative_tolerance=relative_tolerance,
        )
        observation_counts = report.observation_counts
        evidence_counts = tuple(
            tuple(sum(count[axis] for row in evidence.counts for count in row)
                  for axis in range(4))
            for evidence in report.evidence
        )
    audit = normalized.metadata["fusion_preparation"]
    return BatchFusionReport(
        method=method,
        image_ids=tuple(view.image_id for view in normalized.views),
        observation_counts=observation_counts,
        valid_pixel_counts=tuple(view["valid_pixels"] for view in audit["views"]),
        observed_voxels=len(volume),
        length_unit=LengthUnit.METER.value,
        metric_scale_verified=normalized.metadata["metric_scale_verified"],
        normalization=audit,
        evidence_counts=evidence_counts,
    )
