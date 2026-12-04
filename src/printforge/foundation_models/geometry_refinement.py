"""Explicit pinhole reconstruction and image-derived sparse depth constraints.

These operations use camera-Z depth, supplied pinhole cameras and optional RGB
triangulation. No reference depth, reference point cloud, fitted registration or
evaluation routine is accepted. Supplying calibration data does not certify its
physical accuracy. NumPy is optional until an operation is called.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from math import exp, fsum, isfinite

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    CoordinateFrame,
    DepthConvention,
    LengthUnit,
    ReconstructionBatch,
    validate_world_from_camera,
)
from printforge.foundation_models.metric_scale import (
    _copy_observation_field,
    _numeric_array,
    _positive_scalar,
    _scaled_depth,
)

MINIMUM_SPARSE_DEPTH_SUPPORT = 12
MINIMUM_SPARSE_AXIS_SPAN_FRACTION = 0.1


def _check_batch(batch):
    if not isinstance(batch, ReconstructionBatch):
        raise ValueError("batch must be a ReconstructionBatch")
    if batch.coordinate_frame is not CoordinateFrame.WORLD:
        raise ValueError("geometric refinement requires a shared world-coordinate batch")
    if batch.length_unit is not LengthUnit.METER:
        raise ValueError("geometric refinement requires explicit metre units")
    if any(view.depth_frame is not CoordinateFrame.CAMERA
           or view.depth_convention is not DepthConvention.CAMERA_Z for view in batch.views):
        raise ValueError("geometric refinement requires camera-frame camera-Z depth")


def _items(values, count, name):
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{name} must contain one item per view")
    try:
        items = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must contain one item per view") from exc
    if len(items) != count:
        raise ValueError(f"{name} must contain {count} items")
    return items


def _intrinsics(values, batch, *, processed):
    cameras = _items(values, len(batch.views), "camera_intrinsics")
    for camera, view in zip(cameras, batch.views, strict=True):
        if not isinstance(camera, CameraIntrinsics):
            raise ValueError("camera_intrinsics must contain CameraIntrinsics objects")
        if camera.model != "PINHOLE" or any(value != 0 for value in camera.distortion):
            raise ValueError("geometric refinement requires undistorted PINHOLE intrinsics")
        if processed and (camera.width, camera.height) != (view.width, view.height):
            raise ValueError("processed camera dimensions must match each depth map")
    return cameras


def _json_copy(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON mapping")
    try:
        return json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain only finite JSON values") from exc


def _pose(value):
    if value is None:
        raise ValueError("world_from_camera must be supplied for every reprojected view")
    return validate_world_from_camera(value)


def _relative_pose(pose, origin):
    import numpy as np

    camera = np.asarray(_pose(pose), dtype=np.float64)
    anchor = np.asarray(_pose(origin), dtype=np.float64)
    relative = np.eye(4)
    with np.errstate(over="raise", invalid="raise"):
        try:
            relative[:3, :3] = anchor[:3, :3].T @ camera[:3, :3]
            relative[:3, 3] = anchor[:3, :3].T @ (camera[:3, 3] - anchor[:3, 3])
        except FloatingPointError as exc:
            raise ValueError("relative camera pose exceeds the finite numerical range") from exc
    return validate_world_from_camera(relative)


def hard_pair_poses(batch: ReconstructionBatch, anchor_poses):
    """Return first-camera-frame poses with exactly the supplied first pair.

    The first two outputs are identity and ``inverse(anchor0) @ anchor1``.
    Each later output is independently ``inverse(source0) @ source_i``.
    Replacing the first pair therefore does not pretend to propagate a supplied
    camera-1 correction into the other model poses. Translation units must
    already be metres; this operation performs no scale estimation.
    """
    import numpy as np

    _check_batch(batch)
    if len(batch.views) < 2:
        raise ValueError("hard-pair replacement requires at least two views")
    anchors = tuple(_pose(value) for value in _items(anchor_poses, 2, "anchor_poses"))
    source = tuple(_pose(view.world_from_camera) for view in batch.views)
    return (
        validate_world_from_camera(np.eye(4)),
        _relative_pose(anchors[1], anchors[0]),
        *(_relative_pose(value, source[0]) for value in source[2:]),
    )


def reproject_batch(
    batch: ReconstructionBatch,
    *,
    camera_intrinsics,
    world_from_camera=None,
    depth_scales=None,
    operation: str,
    provenance: Mapping,
) -> ReconstructionBatch:
    """Copy a batch and regenerate world points from camera-Z and pinhole rays.

    ``camera_intrinsics`` describes each processed depth grid. Optional poses
    replace all views together; otherwise the source poses are retained. An
    optional positive per-view depth factor multiplies camera-Z only, without
    moving cameras. World points are then exactly ``R @ (z * K^-1 pixel) + t``.

    Source IDs, ordering, masks and confidence are preserved. Existing invalid
    depth values remain invalid, with unavailable (NaN) regenerated points.
    Any positive finite depth that overflows or underflows to zero fails.
    Arrays and metadata are independent copies. Source K/poses and the supplied
    provenance are retained in the audit; both physical-verification flags are
    explicitly false after the transformation.
    """
    import numpy as np

    _check_batch(batch)
    if not isinstance(operation, str) or not operation.strip():
        raise ValueError("operation must identify the explicit geometric transformation")
    supplied_provenance = _json_copy(provenance, "provenance")
    cameras = _intrinsics(camera_intrinsics, batch, processed=True)
    poses = tuple(_pose(value) for value in (
        tuple(view.world_from_camera for view in batch.views) if world_from_camera is None
        else _items(world_from_camera, len(batch.views), "world_from_camera")
    ))
    factors = ((1.0,) * len(batch.views) if depth_scales is None else tuple(
        _positive_scalar(value, "depth_scales")
        for value in _items(depth_scales, len(batch.views), "depth_scales")
    ))
    views = []
    view_audits = []
    for index, (view, camera, pose, factor) in enumerate(zip(
        batch.views, cameras, poses, factors, strict=True,
    )):
        source_depth = _numeric_array(view.depth, "depth")
        depth = _scaled_depth(source_depth, factor)
        positive = np.isfinite(source_depth) & (source_depth > 0)
        if np.any(positive & (~np.isfinite(depth) | (depth <= 0))):
            raise ValueError("positive finite depth must remain positive and finite after scaling")
        y, x = np.indices((view.height, view.width), dtype=np.float64)
        camera_points = np.empty((int(positive.sum()), 3), dtype=np.float64)
        camera_points[:, 2] = depth[positive]
        pose_array = np.asarray(pose)
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            try:
                camera_points[:, 0] = ((x[positive] - camera.cx) / camera.fx) * depth[positive]
                camera_points[:, 1] = ((y[positive] - camera.cy) / camera.fy) * depth[positive]
                world_points = camera_points @ pose_array[:3, :3].T + pose_array[:3, 3]
            except FloatingPointError as exc:
                raise ValueError("reprojected points exceed the finite numerical range") from exc
        if not np.isfinite(world_points).all():
            raise ValueError("positive finite depth must produce finite world points")
        pointmap = np.full((view.height, view.width, 3), np.nan, dtype=np.float64)
        pointmap[positive] = world_points
        views.append(replace(
            view, depth=depth, pointmap=pointmap, intrinsics=camera,
            world_from_camera=pose, pointmap_frame=CoordinateFrame.WORLD,
            confidence=_copy_observation_field(view.confidence, "confidence"),
            valid_mask=_copy_observation_field(view.valid_mask, "valid_mask"),
        ))
        view_audits.append({
            "view_index": index, "image_id": view.image_id,
            "source_intrinsics": None if view.intrinsics is None else asdict(view.intrinsics),
            "source_world_from_camera": view.world_from_camera,
            "source_pointmap_frame": view.pointmap_frame.value,
            "camera_intrinsics": asdict(camera), "world_from_camera": pose,
            "depth_scale_factor": factor,
            "positive_finite_depth_count": int(positive.sum()),
        })
    metadata = deepcopy(dict(batch.metadata))
    audit = {
        "method": "explicit-pinhole-reprojection-v1", "operation": operation.strip(),
        "length_unit": LengthUnit.METER.value, "provenance": supplied_provenance,
        "source_backend": batch.backend, "source_length_unit": batch.length_unit.value,
        "source_metric_scale_source": metadata.get("metric_scale_source"),
        "source_metric_scale_verified": metadata.get("metric_scale_verified", False),
        "source_physical_scale_verified": metadata.get("physical_scale_verified", False),
        "previous_refinement": metadata.get("geometry_refinement"),
        "geometry_transform": "X_world = R_world_camera @ (camera_z * inverse(K) @ pixel) + t",
        "depth_convention": DepthConvention.CAMERA_Z.value,
        "camera_centres_scaled_by_depth_factors": False,
        "source_learned_pointmap_replaced": True,
        "confidence_and_masks_preserved": True,
        "reference_depth_or_xyz_fit": False,
        "metric_scale_verified": False, "physical_scale_verified": False,
        "views": view_audits,
    }
    metadata["geometry_refinement"] = audit
    metadata["metric_scale_verified"] = False
    metadata["physical_scale_verified"] = False
    return ReconstructionBatch(
        backend=batch.backend, coordinate_frame=CoordinateFrame.WORLD,
        length_unit=LengthUnit.METER, views=tuple(views), metadata=metadata,
    )


def _sparse_inputs(sparse_geometry, count):
    import numpy as np

    if not isinstance(sparse_geometry, Mapping):
        raise ValueError("sparse_geometry must be a mapping")
    source_audit = _json_copy(sparse_geometry.get("audit"), "sparse_geometry audit")
    if source_audit.get("length_unit") != LengthUnit.METER.value:
        raise ValueError("sparse geometry requires explicit metre units")
    poses = tuple(None if value is None else _pose(value) for value in _items(
        sparse_geometry.get("camera_poses"), count, "sparse camera_poses",
    ))
    points = _numeric_array(sparse_geometry.get("points_world"), "sparse points_world")
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("sparse points_world must be a finite N x 3 array")
    observations = []
    for value in _items(sparse_geometry.get("observations"), count, "sparse observations"):
        if not isinstance(value, Mapping):
            raise ValueError("each sparse observation must be a mapping")
        try:
            indices = np.asarray(value.get("point_indices"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("point_indices must be an integer vector") from exc
        if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
            raise ValueError("point_indices must be an integer vector")
        if (np.any(indices < 0) or np.any(indices >= len(points))
                or len(np.unique(indices)) != len(indices)):
            raise ValueError("point_indices must be unique valid landmark row indices")
        pixels = _numeric_array(value.get("pixels"), "sparse observation pixels")
        if pixels.shape != (len(indices), 2) or not np.isfinite(pixels).all():
            raise ValueError("sparse pixels must be a finite M x 2 array matching point_indices")
        observations.append((indices.astype(np.int64, copy=True), pixels))
    return poses, points, tuple(observations), source_audit


def _validate_sparse_source_binding(source_audit, batch, original_intrinsics):
    """Validate declared view/calibration identities without inventing bindings."""
    if "inputs" not in source_audit:
        return {"declarations_present": False, "verified": False,
                "meaning": "caller-aligned arrays; sparse audit does not declare input identities"}
    inputs = source_audit["inputs"]
    if not isinstance(inputs, Mapping):
        raise ValueError("declared sparse inputs must be a mapping")
    images = _items(inputs.get("images"), len(batch.views), "declared sparse input images")
    if any(not isinstance(image, Mapping) or image.get("image_id") != view.image_id
           for image, view in zip(images, batch.views, strict=True)):
        raise ValueError(
            "declared sparse image identities or order differ from the prediction batch"
        )
    declared_cameras = _items(
        inputs.get("camera_intrinsics"), len(batch.views), "declared sparse original intrinsics",
    )

    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    if any(canonical(declared) != canonical(asdict(actual)) for declared, actual in zip(
        declared_cameras, original_intrinsics, strict=True,
    )):
        raise ValueError("declared sparse original intrinsics differ from the supplied calibration")
    return {"declarations_present": True, "verified": True,
            "meaning": "sparse image IDs/order and original intrinsics match the prediction inputs"}


def _median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    # Dividing the terms avoids overflow for two large positive ratios.
    return ordered[middle - 1] / 2 + ordered[middle] / 2


def _support_statistics(supports):
    if not supports:
        return None
    ratios = [item["ratio"] for item in supports]
    logs = [item["log_ratio"] for item in supports]
    log_mean, log_median = fsum(value / len(logs) for value in logs), _median(logs)
    return {
        "mean_ratio": fsum(value / len(ratios) for value in ratios),
        "median_ratio": _median(ratios),
        "mean_log_ratio": log_mean, "median_log_ratio": log_median,
        "log_ratio_standard_deviation": (
            fsum((value - log_mean) ** 2 / len(logs) for value in logs) ** 0.5
        ),
        "log_ratio_median_absolute_deviation": _median([
            abs(value - log_median) for value in logs
        ]),
        "minimum_ratio": min(ratios), "maximum_ratio": max(ratios),
    }


def _sample_supports(view, original, processed, pose, points, indices, pixels):
    import numpy as np

    depth = _numeric_array(view.depth, "depth")
    valid_mask = _copy_observation_field(view.valid_mask, "valid_mask")
    if valid_mask is None:
        valid_mask = np.ones(depth.shape, dtype=bool)
    pose_array = np.asarray(pose)
    supports, rejected = [], []
    for point_index, pixel in zip(indices, pixels, strict=True):
        item = {"point_index": int(point_index), "original_pixel": pixel.tolist()}
        x, y = (float(value) for value in pixel)
        if not (0 <= x < original.width and 0 <= y < original.height):
            rejected.append({**item, "reason": "outside_original_image"})
            continue
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            try:
                mapped = np.array([
                    (pixel[0] - original.cx) / original.fx * processed.fx + processed.cx,
                    (pixel[1] - original.cy) / original.fy * processed.fy + processed.cy,
                ])
                camera_point = (points[point_index] - pose_array[:3, 3]) @ pose_array[:3, :3]
            except FloatingPointError as exc:
                raise ValueError("sparse projection exceeds the finite numerical range") from exc
        if not np.isfinite(mapped).all() or not np.isfinite(camera_point).all():
            raise ValueError("sparse projection exceeds the finite numerical range")
        item["processed_pixel"] = mapped.tolist()
        x, y = (float(value) for value in mapped)
        if not (0 <= x < processed.width - 1 and 0 <= y < processed.height - 1):
            rejected.append({**item, "reason": "outside_complete_bilinear_footprint"})
            continue
        target_z = float(camera_point[2])
        if target_z <= 0:
            rejected.append({**item, "reason": "nonpositive_triangulated_camera_z"})
            continue
        x0, y0 = int(x), int(y)
        xs = np.array([x0, x0 + 1, x0, x0 + 1])
        ys = np.array([y0, y0, y0 + 1, y0 + 1])
        corners = depth[ys, xs]
        if not np.all(np.isfinite(corners) & (corners > 0) & valid_mask[ys, xs].astype(bool)):
            rejected.append({**item, "reason": "invalid_bilinear_corner"})
            continue
        dx, dy = x - x0, y - y0
        weights = np.array([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
        sampled = float(np.dot(weights, corners))
        if not isfinite(sampled) or sampled <= 0:
            raise ValueError("bilinear depth must remain positive and finite")
        ratio = target_z / sampled
        if not isfinite(ratio) or ratio <= 0:
            raise ValueError("sparse depth ratio exceeds the finite positive numerical range")
        # Subtraction of logarithms avoids intermediate division in the estimator.
        log_ratio = float(np.log(target_z) - np.log(sampled))
        supports.append({
            **item, "predicted_depth_m": sampled, "triangulated_camera_z_m": target_z,
            "ratio": ratio, "log_ratio": log_ratio,
            "bilinear_corner_pixels": np.column_stack((xs, ys)).tolist(),
            "bilinear_corner_depths_m": corners.tolist(),
            "bilinear_weights": weights.tolist(),
        })
    return supports, rejected


def calibrate_sparse_depth_scales(
    batch: ReconstructionBatch,
    *,
    sparse_geometry: Mapping,
    original_intrinsics,
    processed_intrinsics,
) -> tuple[tuple[float, ...], dict]:
    """Estimate one camera-Z factor per view from finalized RGB sparse inliers.

    Sparse points and poses must share a metre world frame. Observations are
    original RGB pixels paired with unique landmark row indices. Only a view's
    supplied sparse pose can turn those points into target camera-Z; an absent
    sparse pose is never silently replaced with the batch's predicted pose.

    Pixel mapping is ``K_processed @ inverse(K_original)`` because model depth
    lives on a resized/cropped grid. Bilinear sampling requires all four depth
    and validity corners, including corners with zero interpolation weight.
    At least 12 supports and a bounding-box span of at least 0.1 of processed
    image width AND height are required. The estimator is exactly the exponent
    of the median log ratio. Insufficient support retains factor 1, with an
    explicit status. There is no offset, reference fit, tuning or clipping.

    The returned JSON audit retains actual ratios, input pixels, depths, support
    IDs, rejected-support reasons, dispersion and coverage. These fitting
    supports are not independent acceptance evidence.
    """
    import numpy as np

    _check_batch(batch)
    original = _intrinsics(original_intrinsics, batch, processed=False)
    processed = _intrinsics(processed_intrinsics, batch, processed=True)
    poses, points, observations, sparse_audit = _sparse_inputs(sparse_geometry, len(batch.views))
    sparse_input_binding = _validate_sparse_source_binding(sparse_audit, batch, original)
    factors, view_audits = [], []
    for index, (view, original_k, processed_k, pose, observation) in enumerate(zip(
        batch.views, original, processed, poses, observations, strict=True,
    )):
        indices, pixels = observation
        audit = {
            "view_index": index, "image_id": view.image_id, "scale_factor": 1.0,
            "candidate_count": len(indices), "support_count": 0, "bbox": None,
            "statistics": None, "supports": [], "rejected_supports": [],
            "original_intrinsics": asdict(original_k),
            "processed_intrinsics": asdict(processed_k),
            "sparse_world_from_camera": None if pose is None else [list(row) for row in pose],
        }
        if pose is None:
            audit["status"] = "unchanged_pose_unavailable"
            audit["rejected_supports"] = [
                {"point_index": int(point_index), "original_pixel": pixel.tolist(),
                 "reason": "sparse_pose_unavailable"}
                for point_index, pixel in zip(indices, pixels, strict=True)
            ]
        else:
            supports, rejected = _sample_supports(
                view, original_k, processed_k, pose, points, indices, pixels,
            )
            audit.update({
                "support_count": len(supports), "supports": supports,
                "rejected_supports": rejected, "statistics": _support_statistics(supports),
            })
            if supports:
                positions = np.asarray([item["processed_pixel"] for item in supports])
                lower, upper = positions.min(axis=0), positions.max(axis=0)
                span = (upper - lower) / [processed_k.width, processed_k.height]
                audit["bbox"] = {
                    "minimum_pixel": lower.tolist(), "maximum_pixel": upper.tolist(),
                    "axis_span_fraction": span.tolist(),
                    "fraction_denominator": [processed_k.width, processed_k.height],
                }
            if len(supports) < MINIMUM_SPARSE_DEPTH_SUPPORT:
                audit["status"] = "unchanged_insufficient_support"
            elif any(value < MINIMUM_SPARSE_AXIS_SPAN_FRACTION for value in span):
                audit["status"] = "unchanged_insufficient_coverage"
            else:
                try:
                    factor = exp(audit["statistics"]["median_log_ratio"])
                except OverflowError as exc:
                    raise ValueError(
                        "sparse depth factor exceeds the finite numerical range"
                    ) from exc
                audit["scale_factor"] = _positive_scalar(factor, "sparse depth factor")
                audit["status"] = "calibrated"
        factors.append(audit["scale_factor"])
        view_audits.append(audit)
    audit = {
        "method": "rgb-sparse-median-log-camera-z-ratio-v1", "length_unit": "meter",
        "minimum_support": MINIMUM_SPARSE_DEPTH_SUPPORT,
        "minimum_axis_span_fraction": MINIMUM_SPARSE_AXIS_SPAN_FRACTION,
        "pixel_mapping": "processed K @ inverse(original K), homogeneous original RGB pixels",
        "pixel_mapping_reason": "sparse observations and model depth occupy different image grids",
        "sampling": "bilinear; all four corners finite, positive and valid, even at zero weight",
        "pose_source": "supplied sparse camera pose only; no predicted-pose fallback for fitting",
        "estimator": "exp(median(log(triangulated_camera_z / sampled_predicted_camera_z)))",
        "sparse_geometry_audit": sparse_audit,
        "sparse_input_binding": sparse_input_binding,
        "source_backend": batch.backend, "reference_depth_or_xyz_fit": False,
        "fitting_support_is_independent_acceptance": False,
        "silent_clamping": False, "metric_scale_verified": False,
        "physical_scale_verified": False, "views": view_audits,
    }
    # Also guard against accidental non-JSON values or nonfinite audit statistics.
    return tuple(factors), _json_copy(audit, "sparse depth calibration audit")
