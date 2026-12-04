"""Unaligned geometry diagnostics for captured RGB-D reference samples.

References use original sensor rays, including the exact original pixel IDs
carried through nearest-neighbour depth preprocessing. Predicted points remain
the model's point map; neither fitted calibration nor fitted registration is
substituted. NumPy is imported only when a diagnostic is called.
"""
from __future__ import annotations

import hashlib
import math
from numbers import Integral

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    validate_world_from_camera,
)

_THRESHOLDS_M = (0.01, 0.02, 0.05)
_DEPTH_BINS = (("near", 0.0, 1.0), ("middle", 1.0, 2.0), ("far", 2.0, 5.0))
_MAX_CLOUD_POINTS = 8192
_DISTANCE_CHUNK = 128


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _positive_number(value, name):
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if isinstance(value, bool) or not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return normalized


def _points(value, name, *, allow_empty=False):
    import numpy as np

    try:
        points = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an N x 3 or H x W x 3 numeric array") from exc
    if points.ndim not in (2, 3) or points.shape[-1] != 3:
        raise ValueError(f"{name} must be an N x 3 or H x W x 3 numeric array")
    if not allow_empty and any(size == 0 for size in points.shape[:-1]):
        raise ValueError(f"{name} must have nonempty spatial dimensions")
    return points


def _mask(value, shape):
    import numpy as np

    if value is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(value)
    if mask.shape != shape or mask.dtype.kind not in "buif":
        raise ValueError("prediction mask must match the spatial shape and contain boolean or 0/1")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("prediction mask must contain boolean or 0/1 values")
    return mask.astype(bool)


def _pixel_ids(value, shape, *, upper_bound=None):
    import numpy as np

    ids = np.asarray(value)
    if ids.shape != shape or ids.dtype.kind not in "iu":
        raise ValueError("raw pixel IDs must be an integer array matching the spatial shape")
    if (np.any(ids < 0) or (upper_bound is not None and np.any(ids >= upper_bound))
            or np.any(ids > np.iinfo(np.int64).max)):
        raise ValueError("raw pixel IDs must be nonnegative and within the original image")
    if np.unique(ids).size != ids.size:
        raise ValueError("raw pixel IDs must be unique within each view")
    return ids.astype(np.int64)


def reference_camera_points(depth, raw_pixel_ids, original_camera: CameraIntrinsics):
    """Backproject captured camera-Z using exact *original* sensor pixel centres.

    The float64 result is H x W x 3. A zero depth is unavailable and becomes an
    all-NaN point. Nonfinite/negative sensor depths, repeated IDs and distorted
    cameras are rejected. The original camera dimensions bound the pixel IDs;
    the processed depth shape need not equal the original image shape.
    """
    import numpy as np

    if (not isinstance(original_camera, CameraIntrinsics)
            or original_camera.model != "PINHOLE" or any(original_camera.distortion)):
        raise ValueError("reference camera must be an undistorted PINHOLE CameraIntrinsics")
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2 or not all(depth.shape):
        raise ValueError("reference depth must be a nonempty H x W array")
    if not np.all(np.isfinite(depth)) or np.any(depth < 0):
        raise ValueError("reference depth must be finite and nonnegative")
    ids = _pixel_ids(
        raw_pixel_ids, depth.shape,
        upper_bound=original_camera.width * original_camera.height,
    )
    rows, columns = np.divmod(ids, original_camera.width)
    with np.errstate(over="raise", invalid="raise"):
        try:
            points = np.stack((
                (columns - original_camera.cx) * depth / original_camera.fx,
                (rows - original_camera.cy) * depth / original_camera.fy,
                depth,
            ), axis=-1)
        except FloatingPointError as exc:
            raise ValueError("reference backprojection exceeds the finite numerical range") from exc
    points[depth == 0] = np.nan
    return points


def _transform(points, rotation, translation):
    import numpy as np

    valid = np.all(np.isfinite(points), axis=-1)
    result = np.full(points.shape, np.nan, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        try:
            result[valid] = points[valid] @ rotation.T + translation
        except FloatingPointError as exc:
            raise ValueError("point transformation exceeds the finite numerical range") from exc
    if not np.all(np.isfinite(result[valid])):
        raise ValueError("point transformation exceeds the finite numerical range")
    return result


def camera_points_from_world(points_world, world_from_camera):
    """Transform a real predicted world point map into its predicted camera.

    Invalid point rows remain unavailable (all NaN). Rigid poses use the shared
    contract's 1e-6 tolerance, which accepts ordinary float32 model rotations.
    """
    import numpy as np

    points = _points(points_world, "world points")
    pose = np.asarray(validate_world_from_camera(world_from_camera), dtype=np.float64)
    rotation = pose[:3, :3].T
    return _transform(points, rotation, -rotation @ pose[:3, 3])


def points_in_anchor_camera(camera_points, world_from_camera, anchor_world_from_camera):
    """Apply T_anchor^-1 T_view without fitted registration, rotation or scale."""
    import numpy as np

    points = _points(camera_points, "camera points")
    pose = np.asarray(validate_world_from_camera(world_from_camera), dtype=np.float64)
    anchor = np.asarray(validate_world_from_camera(anchor_world_from_camera), dtype=np.float64)
    rotation = anchor[:3, :3].T @ pose[:3, :3]
    translation = anchor[:3, :3].T @ (pose[:3, 3] - anchor[:3, 3])
    return _transform(points, rotation, translation)


def _distance_summary(distances):
    import numpy as np

    if not distances.size:
        return {name: None for name in ("mean_m", "rmse_m", "median_m", "p90_m")}
    with np.errstate(over="raise", invalid="raise"):
        try:
            result = {
                "mean_m": float(np.mean(distances)),
                "rmse_m": float(np.sqrt(np.mean(np.square(distances)))),
                "median_m": float(np.median(distances)),
                "p90_m": float(np.quantile(distances, 0.9, method="linear")),
            }
        except FloatingPointError as exc:
            raise ValueError("distance summary exceeds the finite numerical range") from exc
    if any(not math.isfinite(value) for value in result.values()):
        raise ValueError("distance summary exceeds the finite numerical range")
    return result


def _paired_summary(reference, prediction, reference_valid, prediction_valid):
    import numpy as np

    paired = reference_valid & prediction_valid
    reference_count, pair_count = int(reference_valid.sum()), int(paired.sum())
    with np.errstate(over="raise", invalid="raise"):
        try:
            errors = prediction[paired] - reference[paired]
            distances = np.sqrt(np.sum(np.square(errors), axis=-1))
            axis_bias = np.mean(errors, axis=0).tolist() if pair_count else None
            axis_rmse = np.sqrt(np.mean(np.square(errors), axis=0)).tolist() if pair_count else None
        except FloatingPointError as exc:
            raise ValueError("paired geometry errors exceed the finite numerical range") from exc
    return {
        "reference_valid_pixels": reference_count,
        "paired_valid_pixels": pair_count,
        "prediction_coverage": pair_count / reference_count if reference_count else 0.0,
        **_distance_summary(distances),
        "axis_signed_bias_m": axis_bias,
        "axis_rmse_m": axis_rmse,
        "thresholds": [{
            "threshold_m": threshold,
            "count_within": int(np.count_nonzero(distances <= threshold)),
            "paired_fraction_within": (
                float(np.mean(distances <= threshold)) if pair_count else None
            ),
            "reference_recall": (
                int(np.count_nonzero(distances <= threshold)) / reference_count
                if reference_count else None
            ),
        } for threshold in _THRESHOLDS_M],
    }


def paired_point_diagnostics(
    reference_points, prediction_points, prediction_mask=None, *, max_reference_m=5.0,
) -> dict:
    """Compare corresponding original sensor samples in their camera frames.

    Inputs can be H x W x 3 maps or pooled N x 3 arrays. References must be
    finite with camera-Z in (0, max_reference_m]; predictions must be finite,
    have positive camera-Z and pass the supplied mask. Positive predictions
    beyond the reference limit remain errors. Missing predictions lower recall.
    """
    import numpy as np

    maximum = _positive_number(max_reference_m, "max_reference_m")
    reference = _points(reference_points, "reference points")
    prediction = _points(prediction_points, "prediction points")
    if reference.shape != prediction.shape:
        raise ValueError("reference and prediction point shapes must match")
    mask = _mask(prediction_mask, reference.shape[:-1])
    reference_valid = (
        np.all(np.isfinite(reference), axis=-1)
        & (reference[..., 2] > 0) & (reference[..., 2] <= maximum)
    )
    prediction_valid = (
        mask & np.all(np.isfinite(prediction), axis=-1) & (prediction[..., 2] > 0)
    )
    report = _paired_summary(reference, prediction, reference_valid, prediction_valid)
    report["depth_bins"] = [{
        "name": name,
        "sensor_z_lower_exclusive_m": lower,
        "sensor_z_upper_inclusive_m": upper,
        **_paired_summary(
            reference, prediction,
            reference_valid & (reference[..., 2] > lower) & (reference[..., 2] <= upper),
            prediction_valid,
        ),
    } for name, lower, upper in _DEPTH_BINS]
    outside = reference_valid & (reference[..., 2] > _DEPTH_BINS[-1][2])
    report.update({
        "reference_pixels_outside_fixed_depth_bins": int(outside.sum()),
        "paired_pixels_outside_fixed_depth_bins": int((outside & prediction_valid).sum()),
        "axis_order": ["x", "y", "z"],
        "signed_error_convention": "predicted camera point minus original-ray sensor point",
        "point_correspondence": "identical original sensor pixel IDs within each view",
        "scale_alignment": "none",
        "pose_alignment": "none",
        "prediction_correction_applied": False,
    })
    return report


def sampled_anchor_cloud(
    camera_points_by_view, poses, raw_pixel_ids_by_view, masks, *,
    original_width=640, stride=8, max_points=_MAX_CLOUD_POINTS,
):
    """Build a bounded observed-point sample in the first camera's coordinates.

    Each original sensor row and column must be divisible by ``stride``. The
    masks should explicitly encode the caller's declared comparison domain,
    including reference validity and any shared prediction mask. Sampling is
    fixed before errors are measured; no point is trimmed to improve a score.
    Exceeding the work bound raises instead of silently changing the sample.
    """
    import numpy as np

    width = _positive_integer(original_width, "original_width")
    stride = _positive_integer(stride, "stride")
    maximum = _positive_integer(max_points, "max_points")
    if maximum > _MAX_CLOUD_POINTS:
        raise ValueError(f"max_points cannot exceed the fixed {_MAX_CLOUD_POINTS}-point work bound")
    count = len(camera_points_by_view)
    if (not count or len(poses) != count or len(raw_pixel_ids_by_view) != count
            or len(masks) != count):
        raise ValueError("point maps, poses, pixel IDs and masks need equal nonzero view counts")
    checked_poses = tuple(validate_world_from_camera(pose) for pose in poses)
    clouds, audits, total = [], [], 0
    for index, (raw_points, pose, raw_ids, raw_mask) in enumerate(zip(
        camera_points_by_view, checked_poses, raw_pixel_ids_by_view, masks, strict=True,
    )):
        points = _points(raw_points, "camera points")
        ids = _pixel_ids(raw_ids, points.shape[:-1])
        mask = _mask(raw_mask, points.shape[:-1])
        rows, columns = np.divmod(ids, width)
        lattice = (rows % stride == 0) & (columns % stride == 0)
        valid = mask & np.all(np.isfinite(points), axis=-1) & (points[..., 2] > 0)
        selected = lattice & valid
        selected_ids = ids[selected]
        order = np.argsort(selected_ids, kind="stable")
        selected_ids = selected_ids[order]
        selected_points = points[selected][order]
        total += len(selected_points)
        if total > maximum:
            raise ValueError("observed surface sample exceeds the fixed point work bound")
        if len(selected_points):
            clouds.append(points_in_anchor_camera(selected_points, pose, checked_poses[0]))
        audits.append({
            "view_index": index,
            "available_pixels": ids.size,
            "lattice_pixels": int(lattice.sum()),
            "eligible_valid_pixels": int(valid.sum()),
            "selected_points": len(selected_points),
            "selected_raw_pixel_ids_sha256": hashlib.sha256(
                selected_ids.astype("<i8").tobytes()
            ).hexdigest(),
        })
    cloud = np.concatenate(clouds, axis=0) if clouds else np.empty((0, 3), dtype=np.float64)
    return cloud, {
        "view_count": count, "point_count": total, "views": audits,
        "original_image_width": width, "original_pixel_stride": stride,
        "sampling_rule": "original row % stride == 0 and original column % stride == 0",
        "order": "declared view order, then ascending original pixel ID",
        "coordinate_frame": "first declared camera; T_0^-1 T_i",
        "maximum_points": maximum, "registration": "none", "scale_alignment": "none",
    }


def _nearest_distances(source, target):
    """Exact brute-force Euclidean NN using at most two 128 x 8192 buffers."""
    import numpy as np

    result = np.empty(len(source), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        try:
            for start in range(0, len(source), _DISTANCE_CHUNK):
                block = source[start:start + _DISTANCE_CHUNK]
                squared = np.zeros((len(block), len(target)), dtype=np.float64)
                difference = np.empty_like(squared)
                for axis in range(3):
                    np.subtract(block[:, axis, None], target[None, :, axis], out=difference)
                    np.square(difference, out=difference)
                    squared += difference
                result[start:start + len(block)] = np.sqrt(np.min(squared, axis=1))
        except FloatingPointError as exc:
            raise ValueError(
                "nearest-neighbour distances exceed the finite numerical range"
            ) from exc
    return result


def observed_surface_diagnostics(
    reference_cloud, prediction_cloud, *, thresholds_m=_THRESHOLDS_M,
) -> dict:
    """Bidirectional exact NN distances between observed surface *point samples*.

    Accuracy is prediction-to-reference and completeness is reference-to-
    prediction. These are neither continuous point-to-mesh distances nor full
    object completeness. Both clouds use their independently anchored first
    camera coordinates. No fitted transform, scale or outlier trimming occurs.
    Empty clouds retain unavailable distances and F1; they never score a win.
    """
    import numpy as np

    reference = _points(reference_cloud, "reference cloud", allow_empty=True)
    prediction = _points(prediction_cloud, "prediction cloud", allow_empty=True)
    for name, cloud in (("reference", reference), ("prediction", prediction)):
        if cloud.ndim != 2:
            raise ValueError(f"{name} cloud must be N x 3")
        if len(cloud) > _MAX_CLOUD_POINTS:
            raise ValueError("point cloud exceeds the fixed point work bound")
        if not np.all(np.isfinite(cloud)):
            raise ValueError(f"{name} cloud must contain only finite points")
    thresholds = tuple(_positive_number(value, "threshold") for value in thresholds_m)
    if not thresholds or any(a >= b for a, b in zip(thresholds, thresholds[1:])):
        raise ValueError("thresholds must be a nonempty strictly increasing sequence")
    available = bool(len(reference) and len(prediction))
    accuracy = _nearest_distances(prediction, reference) if available else np.array([])
    completeness = _nearest_distances(reference, prediction) if available else np.array([])
    threshold_reports = []
    for threshold in thresholds:
        precision = float(np.mean(accuracy <= threshold)) if available else (
            0.0 if len(prediction) else None
        )
        recall = float(np.mean(completeness <= threshold)) if available else (
            0.0 if len(reference) else None
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if available and precision + recall > 0 else (0.0 if available else None)
        )
        threshold_reports.append({
            "threshold_m": threshold, "precision": precision, "recall": recall, "f1": f1,
        })
    return {
        "status": "completed" if available else "insufficient_samples",
        "reference_point_count": len(reference), "prediction_point_count": len(prediction),
        "accuracy": _distance_summary(accuracy),
        "completeness": _distance_summary(completeness),
        "thresholds": threshold_reports,
        "distance": "exact Euclidean nearest neighbour between observed point samples",
        "accuracy_direction": "prediction to sensor reference",
        "completeness_direction": "sensor reference to prediction",
        "coordinate_frame": "each reconstruction independently anchored to its first camera",
        "scale_alignment": "none", "pose_alignment": "first-camera rigid gauge only; no fit",
        "outlier_trimming": "none", "continuous_surface_metric": False,
        "full_object_completeness_established": False,
        "sampling_note": "pixel samples retain view multiplicity and sampled-surface density",
        "distance_work_bound": {
            "maximum_points_per_cloud": _MAX_CLOUD_POINTS,
            "source_chunk_points": _DISTANCE_CHUNK,
            "maximum_two_distance_buffers_bytes": 2 * _DISTANCE_CHUNK * _MAX_CLOUD_POINTS * 8,
        },
    }
