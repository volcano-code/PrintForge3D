"""Fit RGB-track corrections and accept them on disjoint RGB landmarks.

The input is an explicitly calibrated, hard-first-pair batch in camera-0
coordinates. No reference depth, evaluator or later reference pose is accepted.
Validation is internal RGB consistency, not a guarantee of dense accuracy.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from math import exp, isfinite

from printforge.foundation_models.contracts import (
    CoordinateFrame,
    ReconstructionBatch,
)
from printforge.foundation_models.geometry_refinement import (
    _check_batch,
    _intrinsics,
    _json_copy,
    _pose,
    _sample_supports,
    _sparse_inputs,
    _support_statistics,
    _validate_sparse_source_binding,
    reproject_batch,
)
from printforge.foundation_models.metric_scale import (
    _copy_observation_field,
    _numeric_array,
    _positive_scalar,
)


def track_acceptance_settings() -> dict:
    """Return the frozen fit and heldout acceptance rules, without dependencies."""
    return {
        "method": "rgb-track-heldout-joint-correction-v1",
        "minimum_fit_support": 12,
        "minimum_validation_support": 6,
        "minimum_axis_span_fraction": 0.1,
        "depth_estimator": "exp(median(log(triangulated_camera_z / sampled_predicted_camera_z)))",
        "depth_fit_domain": (
            "all fit observations after source footprint and positive candidate camera-Z checks"
        ),
        "depth_sampling": "bilinear source depth; all four corners finite, positive and valid",
        "validation_sampling": "source depth and masks only, before candidate geometry",
        "world_residual": "L2 of model depth/K/pose world point minus anchor-RGB landmark",
        "required_mean_world_residual_ratio": 0.9,
        "required_median_world_residual_ratio": 0.9,
        "minimum_absolute_world_improvement_m": 1e-6,
        "world_p90_must_not_increase": True,
        "percentile_method": "linear",
        "maximum_validation_reprojection_p90_pixels": 2.0,
        "reprojection": "anchor-RGB landmark projected by pose against observed RGB pixel",
        "all_validation_landmarks_must_have_positive_candidate_camera_z": True,
        "reprojection_not_worse_when_all_source_projections_positive": True,
        "validation_pose_domain": (
            "all heldout observations, including unavailable depth footprints"
        ),
        "validation_candidate_filtering": False,
        "validation_refit": False,
        "acceptance_unit": "joint pose and depth factor per view versus hard-pair source",
        "insufficient_fit_or_validation": "retain exact source view with explicit reason",
        "source_and_candidate_world_origin": "supplied camera 0",
        "source_anchor_pose_tolerance": 1e-12,
        "partition_binding": "anchor identities, image hashes, keypoint IDs, payload/role/digest",
        "scale_deadband": None,
        "silent_clamping": False,
        "reference_depth_or_xyz_used": False,
        "dense_accuracy_certified": False,
        "metric_scale_verified": False,
        "physical_scale_verified": False,
    }


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _partition(track_geometry, points, audit):
    import numpy as np

    mask = np.asarray(track_geometry.get("fit_mask"))
    if mask.shape != (len(points),) or mask.dtype.kind != "b":
        raise ValueError("track fit_mask must be a boolean vector with one item per landmark")
    declared = audit.get("partition")
    if not isinstance(declared, Mapping):
        raise ValueError("track audit must declare its fit/validation partition")
    for label, selected in (("fit", mask), ("validation", ~mask)):
        values = np.asarray(declared.get(f"{label}_point_indices"))
        if (values.ndim != 1 or (values.size and values.dtype.kind not in "iu")
                or not np.array_equal(values, np.flatnonzero(selected))):
            raise ValueError(f"declared {label} point indices differ from track fit_mask")
        count = declared.get(f"{label}_count")
        if isinstance(count, bool) or not isinstance(count, int) or count != int(selected.sum()):
            raise ValueError(f"declared {label} count differs from track fit_mask")
    entries, tracks = declared.get("entries"), audit.get("accepted_tracks")
    if (declared.get("schema") != "printforge-track-split-v1"
            or declared.get("rebalanced") is not False
            or not isinstance(entries, list) or len(entries) != len(points)
            or not isinstance(tracks, list) or len(tracks) != len(points)
            or declared.get("sha256") != _digest(entries)):
        raise ValueError("track partition schema, entries or digest differs from the frozen rule")
    images = audit["inputs"]["images"][:2]
    hashes = [image.get("sha256") for image in images]
    if any(not isinstance(value, str) or len(value) != 64
           or any(char not in "0123456789abcdef" for char in value) for value in hashes):
        raise ValueError("track partition requires canonical anchor image SHA-256 values")
    for i, (entry, track) in enumerate(zip(entries, tracks, strict=True)):
        if (not isinstance(entry, Mapping) or not isinstance(track, Mapping)
                or type(entry.get("point_index")) is not int or entry["point_index"] != i
                or type(track.get("point_index")) is not int or track["point_index"] != i):
            raise ValueError("track partition entries must follow landmark row identity")
        nodes = track.get("nodes")
        if (not isinstance(nodes, list) or any(
            not isinstance(node, list) or len(node) != 2
            or type(node[0]) is not int or type(node[1]) is not int
            or not 0 <= node[0] < 4 or node[1] < 0 for node in nodes
        )):
            raise ValueError("partition binding requires valid accepted-track feature nodes")
        mapping = dict(nodes)
        if len(mapping) != len(nodes) or 0 not in mapping or 1 not in mapping:
            raise ValueError("partition tracks must contain one feature per view and both anchors")
        payload = {
            "schema": "printforge-track-split-v1",
            "anchor_image_ids": [image["image_id"] for image in images],
            "anchor_image_sha256": hashes,
            "anchor_keypoint_indices": [mapping[0], mapping[1]],
        }
        digest = _digest(payload)
        role = "validation" if int(digest[:8], 16) % 3 == 0 else "fit"
        if (entry.get("payload") != payload or entry.get("sha256") != digest
                or entry.get("role") != role or bool(mask[i]) != (role == "fit")):
            raise ValueError("track partition identity, hash or role differs from the frozen rule")
    return mask.copy()


def _bbox(samples, camera):
    import numpy as np

    if not samples:
        return None
    positions = np.asarray([sample["processed_pixel"] for sample in samples])
    lower, upper = positions.min(axis=0), positions.max(axis=0)
    return {
        "minimum_pixel": lower.tolist(), "maximum_pixel": upper.tolist(),
        "axis_span_fraction": ((upper - lower) / [camera.width, camera.height]).tolist(),
        "fraction_denominator": [camera.width, camera.height],
    }


def _spans_enough(bbox, settings):
    return bbox is not None and all(
        span >= settings["minimum_axis_span_fraction"] for span in bbox["axis_span_fraction"]
    )


def _sample_validation_depth(view, original, processed, indices, pixels):
    """Choose validation depth samples without a pose, landmark or candidate."""
    import numpy as np

    depth = _numeric_array(view.depth, "depth")
    valid = _copy_observation_field(view.valid_mask, "valid_mask")
    if valid is None:
        valid = np.ones(depth.shape, dtype=bool)
    samples, rejected = [], []
    for index, pixel in zip(indices, pixels, strict=True):
        item = {"point_index": int(index), "original_pixel": pixel.tolist()}
        x, y = (float(value) for value in pixel)
        if not (0 <= x < original.width and 0 <= y < original.height):
            rejected.append({**item, "reason": "outside_original_image"})
            continue
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                mapped = np.array([
                    (x - original.cx) / original.fx * processed.fx + processed.cx,
                    (y - original.cy) / original.fy * processed.fy + processed.cy,
                ])
            except FloatingPointError as exc:
                raise ValueError(
                    "validation pixel mapping exceeds the finite numerical range"
                ) from exc
        if not np.isfinite(mapped).all():
            raise ValueError("validation pixel mapping exceeds the finite numerical range")
        item["processed_pixel"] = mapped.tolist()
        x, y = (float(value) for value in mapped)
        if not (0 <= x < processed.width - 1 and 0 <= y < processed.height - 1):
            rejected.append({**item, "reason": "outside_complete_bilinear_footprint"})
            continue
        x0, y0 = int(x), int(y)
        xs, ys = np.array([x0, x0 + 1, x0, x0 + 1]), np.array([y0, y0, y0 + 1, y0 + 1])
        corners = depth[ys, xs]
        if not np.all(np.isfinite(corners) & (corners > 0) & valid[ys, xs].astype(bool)):
            rejected.append({**item, "reason": "invalid_bilinear_corner"})
            continue
        dx, dy = x - x0, y - y0
        weights = np.array([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
        sampled = float(np.dot(weights, corners))
        if not isfinite(sampled) or sampled <= 0:
            raise ValueError("validation bilinear depth must remain finite and positive")
        samples.append({
            **item, "predicted_depth_m": sampled,
            "bilinear_corner_pixels": np.column_stack((xs, ys)).tolist(),
            "bilinear_corner_depths_m": corners.tolist(), "bilinear_weights": weights.tolist(),
        })
    return samples, rejected


def _fit_depth(view, original, processed, pose, points, indices, pixels, settings):
    record = {
        "candidate_point_indices": indices.tolist(), "candidate_count": len(indices),
        "support_count": 0, "supports": [], "rejected_supports": [], "bbox": None,
        "statistics": None, "scale_factor": 1.0,
    }
    if pose is None:
        record["status"] = "unavailable_pose"
        record["rejected_supports"] = [
            {"point_index": int(index), "original_pixel": pixel.tolist(),
             "reason": "track_pose_unavailable"}
            for index, pixel in zip(indices, pixels, strict=True)
        ]
        return record
    supports, rejected = _sample_supports(
        view, original, processed, pose, points, indices, pixels,
    )
    bbox = _bbox(supports, processed)
    statistics = _support_statistics(supports)
    record.update(supports=supports, rejected_supports=rejected, support_count=len(supports),
                  bbox=bbox, statistics=statistics)
    if len(supports) < settings["minimum_fit_support"]:
        record["status"] = "insufficient_fit_support"
    elif not _spans_enough(bbox, settings):
        record["status"] = "insufficient_fit_coverage"
    else:
        try:
            factor = exp(statistics["median_log_ratio"])
        except OverflowError as exc:
            raise ValueError("track depth factor exceeds the finite numerical range") from exc
        record["scale_factor"] = _positive_scalar(factor, "track depth factor")
        record["status"] = "calibrated"
    return record


def _residual_summary(values):
    import numpy as np

    if not len(values):
        return None
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("track validation residuals must be finite")
    return {
        "count": len(values), "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90, method="linear")),
        "maximum": float(np.max(values)),
    }


def _project_landmarks(points, indices, pixels, pose, camera):
    """Project independent RGB landmarks, never a reconstructed depth ray."""
    import numpy as np

    transform = np.asarray(pose, dtype=np.float64)
    rows, errors = [], []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            camera_points = (points[indices] - transform[:3, 3]) @ transform[:3, :3]
            for index, observed, point in zip(indices, pixels, camera_points, strict=True):
                positive = bool(point[2] > 0)
                row = {"point_index": int(index), "original_pixel": observed.tolist(),
                       "triangulated_camera_z_m": float(point[2]), "positive": positive,
                       "projected_pixel": None, "reprojection_error_pixels": None}
                if positive:
                    projected = np.array([
                        point[0] / point[2] * camera.fx + camera.cx,
                        point[1] / point[2] * camera.fy + camera.cy,
                    ])
                    error = float(np.linalg.norm(projected - observed))
                    row.update(projected_pixel=projected.tolist(), reprojection_error_pixels=error)
                    errors.append(error)
                rows.append(row)
        except FloatingPointError as exc:
            raise ValueError(
                "track validation projection exceeds the finite numerical range"
            ) from exc
    if not np.isfinite(camera_points).all():
        raise ValueError("track validation projection exceeds the finite numerical range")
    all_positive = bool(len(indices) and len(errors) == len(indices))
    return {
        "observation_count": len(indices), "positive_count": len(errors),
        "all_positive": all_positive, "rows": rows,
        # No statistic over a cherry-picked positive subset substitutes for the
        # full validation set. Null denotes a failed whole-set pose check.
        "errors_pixels": _residual_summary(errors) if all_positive else None,
    }


def _world_residuals(samples, points, processed, source_pose, candidate_pose, factor):
    import numpy as np

    source = np.asarray(source_pose, dtype=np.float64)
    candidate = np.asarray(candidate_pose, dtype=np.float64)
    rows, before, after = [], [], []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            for sample in samples:
                x, y = sample["processed_pixel"]
                ray = np.array([(x - processed.cx) / processed.fx,
                                (y - processed.cy) / processed.fy, 1.0])
                local = sample["predicted_depth_m"] * ray
                old_point = source[:3, :3] @ local + source[:3, 3]
                new_point = candidate[:3, :3] @ (local * factor) + candidate[:3, 3]
                target = points[sample["point_index"]]
                old_error = float(np.linalg.norm(old_point - target))
                new_error = float(np.linalg.norm(new_point - target))
                before.append(old_error)
                after.append(new_error)
                rows.append({
                    **sample, "triangulated_world_point_m": target.tolist(),
                    "source_world_point_m": old_point.tolist(),
                    "candidate_world_point_m": new_point.tolist(),
                    "source_world_residual_m": old_error,
                    "candidate_world_residual_m": new_error,
                })
        except FloatingPointError as exc:
            raise ValueError(
                "track validation world residual exceeds the finite numerical range"
            ) from exc
    return {"rows": rows, "source": _residual_summary(before),
            "candidate": _residual_summary(after)}


def _decision(fit, validation, source_projection, candidate_projection, available, settings):
    before = validation["world_residuals"]["source"]
    after = validation["world_residuals"]["candidate"]
    source_stats = source_projection["errors_pixels"]
    candidate_stats = candidate_projection["errors_pixels"]
    source_projection_comparable = source_projection["all_positive"]
    gates = {
        "pose_available": available,
        "fit_support_and_coverage": fit["status"] == "calibrated",
        "validation_support_sufficient": (
            validation["support_count"] >= settings["minimum_validation_support"]
        ),
        "validation_coverage_sufficient": _spans_enough(validation["bbox"], settings),
        "candidate_all_validation_landmarks_positive": candidate_projection["all_positive"],
        "candidate_validation_reprojection_bounded": (
            candidate_stats is not None
            and candidate_stats["p90"] <= settings["maximum_validation_reprojection_p90_pixels"]
        ),
        "validation_reprojection_not_worse": (
            candidate_stats is not None and (not source_projection_comparable
                                           or candidate_stats["p90"] <= source_stats["p90"])
        ),
        "validation_mean_world_improves": (
            before is not None and after is not None
            and after["mean"] <= settings["required_mean_world_residual_ratio"] * before["mean"]
            and before["mean"] - after["mean"] >= settings["minimum_absolute_world_improvement_m"]
        ),
        "validation_median_world_improves": (
            before is not None and after is not None
            and after["median"]
            <= settings["required_median_world_residual_ratio"] * before["median"]
            and before["median"] - after["median"]
            >= settings["minimum_absolute_world_improvement_m"]
        ),
        "validation_p90_world_not_worse": (
            before is not None and after is not None and after["p90"] <= before["p90"]
        ),
    }
    return {
        "accepted": all(gates.values()), "gates": gates,
        "rejection_reasons": [name for name, passed in gates.items() if not passed],
        "source_reprojection_comparison_applied": source_projection_comparable,
    }


def refine_with_track_validation(
    batch: ReconstructionBatch, *, track_geometry, original_intrinsics, processed_intrinsics,
) -> dict:
    """Return pose-only, joint candidate and heldout-guarded copies plus audit.

    ``batch`` is the hard-first-pair pinhole source. Track landmarks are metric
    in its camera-0 frame. Fit/validation membership is already frozen per track;
    all raw track observations, including noninliers, must be supplied. Candidate
    poses were fitted using fit tracks only. Validation cannot change that pose
    or the fit-only depth scalar. Missing support rejects the whole view update.

    The return keys are ``pose_proposal``, ``candidate``, ``guarded`` and ``audit``.
    Rejected guarded views are exact independent copies of the source view,
    including its original pointmap, mask and confidence. No output certifies
    physical scale, dense geometry, training independence or printability.
    """
    import numpy as np

    _check_batch(batch)
    if len(batch.views) != 4:
        raise ValueError("track validation requires exactly four hard-pair source views")
    original = _intrinsics(original_intrinsics, batch, processed=False)
    processed = _intrinsics(processed_intrinsics, batch, processed=True)
    source_poses = tuple(_pose(view.world_from_camera) for view in batch.views)
    if any(view.intrinsics != camera or view.pointmap_frame is not CoordinateFrame.WORLD
           or view.pointmap is None for view, camera in zip(batch.views, processed, strict=True)):
        raise ValueError("hard-pair source must have supplied processed K and world pointmaps")
    poses, points, observations, track_audit = _sparse_inputs(track_geometry, 4)
    binding = _validate_sparse_source_binding(track_audit, batch, original)
    if not binding["verified"]:
        raise ValueError(
            "track geometry must declare bound image identities and original intrinsics"
        )
    fit_mask = _partition(track_geometry, points, track_audit)
    settings = track_acceptance_settings()
    tolerance = settings["source_anchor_pose_tolerance"]
    if not np.allclose(source_poses[0], np.eye(4), rtol=0, atol=tolerance):
        raise ValueError("hard-pair source must use supplied camera 0 as its world origin")
    if any(pose is None or not np.allclose(pose, source_poses[i], rtol=0, atol=tolerance)
           for i, pose in enumerate(poses[:2])):
        raise ValueError("track anchor poses must match the hard-pair source")
    declared_anchors = track_audit.get("normalized_anchor_poses")
    if (not isinstance(declared_anchors, list) or len(declared_anchors) != 2
            or any(not np.array_equal(_pose(value), poses[i])
                   for i, value in enumerate(declared_anchors))):
        raise ValueError("declared track anchor poses differ from actual track poses")

    proposed_poses, factors, audits = [], [], []
    for i, (view, original_k, processed_k, pose, observation) in enumerate(zip(
        batch.views, original, processed, poses, observations, strict=True,
    )):
        indices, pixels = observation
        fit_here = fit_mask[indices]
        train_ids, train_pixels = indices[fit_here], pixels[fit_here]
        valid_ids, valid_pixels = indices[~fit_here], pixels[~fit_here]
        # Domain selection does not receive points, a pose or a fitted scalar.
        samples, rejected = _sample_validation_depth(
            view, original_k, processed_k, valid_ids, valid_pixels,
        )
        fit = _fit_depth(
            view, original_k, processed_k, pose, points, train_ids, train_pixels, settings,
        )
        resolved = source_poses[i] if pose is None else pose
        factor = fit["scale_factor"]
        source_projection = _project_landmarks(
            points, valid_ids, valid_pixels, source_poses[i], original_k,
        )
        candidate_projection = _project_landmarks(
            points, valid_ids, valid_pixels, resolved, original_k,
        )
        validation = {
            "candidate_point_indices": valid_ids.tolist(), "candidate_count": len(valid_ids),
            "support_count": len(samples), "rejected_supports": rejected,
            "bbox": _bbox(samples, processed_k),
            "world_residuals": _world_residuals(
                samples, points, processed_k, source_poses[i], resolved, factor,
            ),
            "source_landmark_projection": source_projection,
            "candidate_landmark_projection": candidate_projection,
        }
        decision = _decision(fit, validation, source_projection, candidate_projection,
                             pose is not None, settings)
        audits.append({
            "view_index": i, "image_id": view.image_id,
            "source_world_from_camera": [list(row) for row in source_poses[i]],
            "proposed_world_from_camera": [list(row) for row in resolved],
            "pose_available": pose is not None, "fit": fit, "validation": validation,
            "decision": decision, "candidate_scale_factor": factor,
            "accepted": decision["accepted"],
            "guarded_scale_factor": factor if decision["accepted"] else 1.0,
            "status": "accepted_joint_correction" if decision["accepted"] else "retained_source",
        })
        proposed_poses.append(resolved)
        factors.append(factor)

    audit = _json_copy({
        "method": settings["method"], "settings": settings,
        "source_backend": batch.backend, "length_unit": "meter",
        "track_audit_sha256": _digest(track_audit), "track_partition": track_audit["partition"],
        "track_input_binding": binding, "views": audits,
        "fit_only_candidate": True, "validation_refit": False,
        "reference_depth_or_xyz_used": False, "dense_accuracy_certified": False,
        "metric_scale_verified": False, "physical_scale_verified": False,
    }, "track acceptance audit")
    provenance = {"track_acceptance": audit, "reference_depth_or_xyz_used": False}
    pose_proposal = reproject_batch(
        batch, camera_intrinsics=processed, world_from_camera=proposed_poses,
        operation="track_pose", provenance=provenance,
    )
    candidate = reproject_batch(
        batch, camera_intrinsics=processed, world_from_camera=proposed_poses, depth_scales=factors,
        operation="track_depth_candidate", provenance=provenance,
    )
    accepted = [record["decision"]["accepted"] for record in audits]
    guarded = reproject_batch(
        batch, camera_intrinsics=processed,
        world_from_camera=[pose if keep else source for pose, source, keep
                           in zip(proposed_poses, source_poses, accepted, strict=True)],
        depth_scales=[factor if keep else 1.0
                      for factor, keep in zip(factors, accepted, strict=True)],
        operation="track_guarded", provenance=provenance,
    )
    # Preserve the entire rejected source geometry exactly, even when its
    # floating-point pinhole reconstruction could round differently on a repeat.
    guarded = replace(guarded, views=tuple(
        derived if keep else deepcopy(source)
        for source, derived, keep in zip(batch.views, guarded.views, accepted, strict=True)
    ))
    return {"pose_proposal": pose_proposal, "candidate": candidate,
            "guarded": guarded, "audit": audit}
