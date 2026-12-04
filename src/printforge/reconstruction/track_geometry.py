"""Four-image RGB tracks with a deterministic fit/validation landmark split.

The full descriptor graph can connect the supplied camera pair through another
image. Only camera-0/1 image coordinates and the supplied poses triangulate its
metric landmarks. Later poses are proposals fitted on the fit partition alone.
All descriptor-track observations, including validation outliers and tracks for
unavailable poses, are returned unchanged for a separately implemented gate.

No depth, model output or additional camera pose is accepted. This module does
not certify dense accuracy. NumPy, Pillow and OpenCV remain optional at import.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from time import perf_counter

from printforge.foundation_models.contracts import CameraIntrinsics, validate_world_from_camera
from printforge.reconstruction.sparse_geometry import (
    _camera_matrix,
    _estimate_pose,
    _extract_features,
    _load_rgb,
    _project,
    _reciprocal_matches,
    _rigid_inverse,
    _validate_inputs,
    sparse_geometry_settings,
)

SPLIT_SCHEMA = "printforge-track-split-v1"


def track_geometry_settings() -> dict:
    """Return the complete, fresh JSON configuration for the track experiment."""
    return {
        **sparse_geometry_settings(),
        "random_seed": 270071,
        "graph_pairs": [[i, j] for i, j in combinations(range(4), 2)],
        "graph_nodes": "(view_index, canonical SIFT keypoint_index)",
        "graph_edges": "all full-image reciprocal descriptor matches; no pose filtering",
        "graph_components": "undirected connected components; reject any repeated view",
        "anchor_tracks": "consistent components containing views 0 and 1; direct or transitive",
        "landmark_order": "lexicographic anchor keypoint pair after fixed geometric gates",
        "triangulation_inputs": "only original anchor pixels, K and supplied camera-0/1 poses",
        "partition": {
            "schema": SPLIT_SCHEMA,
            "payload": ["schema", "anchor_image_ids", "anchor_image_sha256",
                        "anchor_keypoint_indices"],
            "encoding": "UTF-8 canonical JSON; sort_keys=True; separators=(',', ':')",
            "rule": "int(SHA256(payload).hexdigest()[:8], 16) % 3 == 0 is validation",
            "rebalancing": False,
            "assignment_before_pose_or_depth_fitting": True,
        },
        "pose_fit_partition": "fit landmarks only; validation landmarks never enter RANSAC/LM",
        "returned_observations": "all descriptor tracks; no pose-residual filtering",
        "pose_failure": "explicit unavailable proposal; all observations retained",
        "validation_role": "RGB internal acceptance only; not independent dense ground truth",
    }


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _track_components(pair_records):
    """Keep complete components; do not greedily repair inconsistent tracks."""
    adjacency = {}
    edges = set()
    for record in pair_records:
        first, second = record["view_indices"]
        for a, b in record["matches"]:
            left, right = (int(first), int(a)), (int(second), int(b))
            edge = tuple(sorted((left, right)))
            edges.add(edge)
            adjacency.setdefault(left, set()).add(right)
            adjacency.setdefault(right, set()).add(left)
    pending = set(adjacency)
    components = []
    while pending:
        stack = [min(pending)]
        nodes = set()
        while stack:
            node = stack.pop()
            if node in nodes:
                continue
            nodes.add(node)
            pending.discard(node)
            stack.extend(adjacency[node] - nodes)
        ordered = sorted(nodes)
        # Canonical final sorting, not traversal order, defines component IDs.
        components.append(ordered)
    components.sort()
    records, tracks = [], []
    for component_index, nodes in enumerate(components):
        component_edges = sorted((node, other) for node in nodes
                                 for other in adjacency[node] if node < other)
        repeated = sorted(view for view in range(4)
                          if sum(node[0] == view for node in nodes) > 1)
        mapping = {view: keypoint for view, keypoint in nodes}
        consistent = not repeated
        has_anchors = consistent and 0 in mapping and 1 in mapping
        status = ("rejected_repeated_view" if repeated else
                  "anchor_candidate" if has_anchors else "no_anchor_pair")
        direct_anchor_edge = (has_anchors
                              and ((0, mapping[0]), (1, mapping[1])) in edges)
        record = {
            "component_index": component_index, "nodes": [list(node) for node in nodes],
            "edges": [[list(a), list(b)] for a, b in component_edges],
            "status": status, "repeated_views": repeated,
            "direct_anchor_edge": bool(direct_anchor_edge),
        }
        records.append(record)
        if has_anchors:
            tracks.append({"component_index": component_index,
                           "keypoints": mapping,
                           "direct_anchor_edge": bool(direct_anchor_edge)})
    tracks.sort(key=lambda track: (track["keypoints"][0], track["keypoints"][1]))
    return tracks, {
        "node_count": len(adjacency), "edge_count": len(edges),
        "component_count": len(records),
        "conflicting_component_count": sum(bool(r["repeated_views"]) for r in records),
        "anchor_candidate_count": len(tracks),
        "transitive_anchor_candidate_count": sum(not t["direct_anchor_edge"] for t in tracks),
        "components": records,
    }


def _triangulate_tracks(tracks, features, matrices, poses, settings):
    """Apply the original fixed geometric gates to graph-selected anchor pixels."""
    import cv2
    import numpy as np

    pairs = np.asarray([[t["keypoints"][0], t["keypoints"][1]] for t in tracks],
                       dtype=np.int64).reshape(-1, 2)
    pixels = [features[i]["pixels"][pairs[:, i]] for i in range(2)]
    first_inverse = _rigid_inverse(poses[1])
    tx, ty, tz = first_inverse[:3, 3]
    skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
    fundamental = (np.linalg.inv(matrices[1]).T @ skew @ first_inverse[:3, :3]
                   @ np.linalg.inv(matrices[0]))
    homogeneous = [np.column_stack((pixel, np.ones(len(pixel)))) for pixel in pixels]
    lines1, lines0 = homogeneous[0] @ fundamental.T, homogeneous[1] @ fundamental
    numerator = np.abs(np.sum(homogeneous[1] * lines1, axis=1))
    denominator = np.column_stack((np.linalg.norm(lines0[:, :2], axis=1),
                                   np.linalg.norm(lines1[:, :2], axis=1)))
    epipolar = np.full_like(denominator, np.inf)
    good_lines = np.isfinite(denominator).all(axis=1) & (denominator > 0).all(axis=1)
    epipolar[good_lines] = numerator[good_lines, None] / denominator[good_lines]
    epipolar_valid = np.max(epipolar, axis=1) <= settings["epipolar_max_error_pixels"]
    candidate_indices = np.flatnonzero(epipolar_valid)
    selected_pixels = [pixel[epipolar_valid] for pixel in pixels]
    audit = {
        "candidate_count": len(tracks), "epipolar_pass_count": int(epipolar_valid.sum()),
        "finite_dlt_count": 0, "positive_depth_count": 0,
        "triangulation_angle_pass_count": 0, "landmark_count": 0,
        "candidate_anchor_keypoint_indices": pairs.tolist(),
        "candidate_component_indices": [t["component_index"] for t in tracks],
        "epipolar_pass_candidate_indices": candidate_indices.tolist(),
        "accepted_candidate_indices": [], "accepted_component_indices": [],
        "accepted_anchor_keypoint_indices": [],
        "accepted_triangulation_angles_degrees": [],
        "accepted_reprojection_errors_pixels": [],
        "status": "unavailable", "reason": None,
    }
    if not len(candidate_indices):
        audit["reason"] = ("no_consistent_anchor_tracks" if not tracks
                           else "no_epipolar_consistent_anchor_tracks")
        return np.empty((0, 3), dtype=np.float64), [], audit
    projections = [matrices[i] @ _rigid_inverse(poses[i])[:3] for i in range(2)]
    points_h = cv2.triangulatePoints(
        projections[0], projections[1], selected_pixels[0].T.copy(),
        selected_pixels[1].T.copy(),
    ).T
    finite = np.isfinite(points_h).all(axis=1)
    finite &= np.abs(points_h[:, 3]) > np.finfo(np.float64).eps
    points = np.full((len(points_h), 3), np.nan, dtype=np.float64)
    points[finite] = points_h[finite, :3] / points_h[finite, 3:4]
    finite &= np.isfinite(points).all(axis=1)
    audit["finite_dlt_count"] = int(finite.sum())
    projected = [_project(points, poses[i], matrices[i]) for i in range(2)]
    positive = finite & (projected[0][1] > 0) & (projected[1][1] > 0)
    audit["positive_depth_count"] = int(positive.sum())
    rays = [points - poses[i][:3, 3] for i in range(2)]
    angles = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(*rays), axis=1),
                                  np.sum(rays[0] * rays[1], axis=1)))
    angled = positive & (angles >= settings["minimum_triangulation_angle_degrees"])
    audit["triangulation_angle_pass_count"] = int(angled.sum())
    errors = np.column_stack([np.linalg.norm(projected[i][0] - selected_pixels[i], axis=1)
                              for i in range(2)])
    accepted = angled & (errors <= settings["maximum_reprojection_error_pixels"]).all(axis=1)
    kept_indices = candidate_indices[accepted]
    kept_tracks = [tracks[index] for index in kept_indices]
    audit.update({
        "landmark_count": int(accepted.sum()),
        "status": "available" if accepted.any() else "unavailable",
        "reason": None if accepted.any() else "no_valid_triangulated_tracks",
        "accepted_candidate_indices": kept_indices.tolist(),
        "accepted_component_indices": [t["component_index"] for t in kept_tracks],
        "accepted_anchor_keypoint_indices": pairs[kept_indices].tolist(),
        "accepted_triangulation_angles_degrees": angles[accepted].tolist(),
        "accepted_reprojection_errors_pixels": errors[accepted].tolist(),
    })
    return points[accepted].copy(), kept_tracks, audit


def _partition_tracks(tracks, image_ids, image_hashes):
    import numpy as np

    records = []
    for point_index, track in enumerate(tracks):
        payload = {
            "schema": SPLIT_SCHEMA,
            "anchor_image_ids": list(image_ids[:2]),
            "anchor_image_sha256": list(image_hashes[:2]),
            "anchor_keypoint_indices": [track["keypoints"][0], track["keypoints"][1]],
        }
        digest = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
        role = "validation" if int(digest[:8], 16) % 3 == 0 else "fit"
        records.append({"point_index": point_index, "payload": payload,
                        "sha256": digest, "role": role})
    fit = np.asarray([record["role"] == "fit" for record in records], dtype=bool)
    audit = {
        "schema": SPLIT_SCHEMA, "entries": records,
        "sha256": hashlib.sha256(_canonical(records).encode("utf-8")).hexdigest(),
        "fit_point_indices": np.flatnonzero(fit).tolist(),
        "validation_point_indices": np.flatnonzero(~fit).tolist(),
        "fit_count": int(fit.sum()), "validation_count": int((~fit).sum()),
        "rebalanced": False,
    }
    return fit, audit


def reconstruct_track_geometry(
    image_paths: Sequence[Path], *, camera_intrinsics: Sequence[CameraIntrinsics],
    anchor_poses: Sequence, image_ids: Sequence[str], measurement_source: str,
) -> dict:
    """Return metric track landmarks, fit-only pose proposals and all observations.

    Inputs have exactly the Phase-2.6 sparse API contract. ``fit_mask`` is a
    length-N boolean array indexed by ``points_world`` rows. ``observations``
    contains every accepted descriptor-track observation, not just fit inliers.
    Later ``camera_poses`` are None on insufficient fit support or failed PnP.
    There is no validation-driven retry, refit, reassignment or track removal.
    """
    paths, cameras, supplied, ids, source = _validate_inputs(
        image_paths, camera_intrinsics, anchor_poses, image_ids, measurement_source,
    )
    import cv2
    import numpy as np
    import PIL

    started = perf_counter()
    settings = track_geometry_settings()
    original_poses = [np.asarray(pose, dtype=np.float64) for pose in supplied]
    relative = np.eye(4, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        try:
            relative[:3, :3] = original_poses[0][:3, :3].T @ original_poses[1][:3, :3]
            relative[:3, 3] = original_poses[0][:3, :3].T @ (
                original_poses[1][:3, 3] - original_poses[0][:3, 3]
            )
        except FloatingPointError as exc:
            raise ValueError("relative anchor pose exceeds the finite numerical range") from exc
    validate_world_from_camera(relative)
    baseline = float(np.linalg.norm(relative[:3, 3]))
    if not np.isfinite(baseline) or baseline <= 1e-8:
        raise ValueError("the supplied anchor pair must have a finite nonzero baseline")
    poses = [np.eye(4, dtype=np.float64), relative, None, None]
    matrices = [_camera_matrix(camera) for camera in cameras]
    rgb_inputs = [_load_rgb(path, camera, image_id, i)
                  for i, (path, camera, image_id)
                  in enumerate(zip(paths, cameras, ids, strict=True))]
    prior_threads, prior_opencl = cv2.getNumThreads(), cv2.ocl.useOpenCL()
    cv2.setNumThreads(settings["opencv_threads"])
    cv2.ocl.setUseOpenCL(False)
    try:
        features_started = perf_counter()
        features = [_extract_features(rgb, settings) for rgb, _ in rgb_inputs]
        features_seconds = perf_counter() - features_started
        graph_started = perf_counter()
        pair_records = []
        for first, second in combinations(range(4), 2):
            matches, distances, counts = _reciprocal_matches(
                features[first]["descriptors"], features[second]["descriptors"], settings,
            )
            pair_records.append({"view_indices": [first, second], "matches": matches.tolist(),
                                 "distances": distances.tolist(), **counts})
        candidates, graph_audit = _track_components(pair_records)
        points, tracks, triangulation_audit = _triangulate_tracks(
            candidates, features, matrices, poses, settings,
        )
        fit_mask, partition = _partition_tracks(
            tracks, ids, [evidence["sha256"] for _, evidence in rgb_inputs],
        )
        graph_seconds = perf_counter() - graph_started
        observations = []
        views = []
        pose_started = perf_counter()
        for i in range(4):
            indices = np.asarray([point for point, track in enumerate(tracks)
                                  if i in track["keypoints"]], dtype=np.int64)
            keypoints = np.asarray([tracks[point]["keypoints"][i] for point in indices],
                                   dtype=np.int64)
            pixels = features[i]["pixels"][keypoints].copy()
            observations.append({"point_indices": indices.copy(), "pixels": pixels})
            fit_selection = fit_mask[indices]
            fit_indices = indices[fit_selection]
            if i < 2:
                pose_audit = {"status": "supplied_anchor", "reason": None,
                              "accepted_point_indices": [],
                              "validated_inlier_count": 0}
            else:
                pose, _, pose_audit = _estimate_pose(
                    points, fit_indices, pixels[fit_selection], keypoints[fit_selection],
                    matrices[i], i, settings,
                )
                poses[i] = pose
            views.append({
                "view_index": i, "image_id": ids[i],
                "feature_count": len(features[i]["pixels"]), **pose_audit,
                "observation_count": len(indices),
                "observation_point_indices": indices.tolist(),
                "observation_keypoint_indices": keypoints.tolist(),
                "fit_candidate_point_indices": fit_indices.tolist(),
                "validation_point_indices": indices[~fit_selection].tolist(),
                "pose_fit_partition": "fit_only" if i >= 2 else "supplied_anchor",
                "returned_observation_selection": "all_descriptor_tracks",
            })
        pose_seconds = perf_counter() - pose_started
        runtime = {
            "opencv_version": cv2.__version__, "numpy_version": np.__version__,
            "pillow_version": PIL.__version__, "opencv_threads": cv2.getNumThreads(),
            "opencl_enabled": bool(cv2.ocl.useOpenCL()),
            "feature_seconds": features_seconds, "graph_seconds": graph_seconds,
            "additional_pose_seconds": pose_seconds,
            "elapsed_seconds": perf_counter() - started,
        }
    finally:
        cv2.setNumThreads(prior_threads)
        cv2.ocl.setUseOpenCL(prior_opencl)
    audit = {
        "schema_version": "rgb-track-geometry-v1", "measurement_source": source,
        "length_unit": "meter", "camera_convention": "OpenCV cam2world",
        "world_frame": settings["world_frame"],
        "input_modalities": ["rgb", "intrinsics", "camera_poses"],
        "reference_depth_or_xyz_used": False, "additional_view_pose_inputs": False,
        "metric_scale_verified": False, "physical_scale_verified": False,
        "settings": settings,
        "inputs": {
            "images": [evidence for _, evidence in rgb_inputs],
            "camera_intrinsics": [{**asdict(camera), "distortion": list(camera.distortion)}
                                  for camera in cameras],
            "anchor_poses": [pose.tolist() for pose in original_poses] + [None, None],
        },
        "normalized_anchor_poses": [pose.tolist() for pose in poses[:2]],
        "anchor_baseline_m": baseline,
        "features": [{"view_index": i, "pixels": feature["pixels"].tolist(),
                      "feature_count": len(feature["pixels"])}
                     for i, feature in enumerate(features)],
        "pair_matches": pair_records, "graph": graph_audit,
        "triangulation": triangulation_audit, "partition": partition,
        "accepted_tracks": [{"point_index": i, "component_index": track["component_index"],
                             "nodes": [[view, keypoint]
                                       for view, keypoint in sorted(track["keypoints"].items())],
                             "direct_anchor_edge": track["direct_anchor_edge"]}
                            for i, track in enumerate(tracks)],
        "views": views,
        "output": {"camera_poses": [None if pose is None else pose.tolist() for pose in poses],
                   "landmark_count": len(points),
                   "observation_counts": [len(obs["point_indices"]) for obs in observations]},
        "runtime": runtime,
    }
    # Validate that the retained evidence is finite, fully JSON-serializable data.
    audit = json.loads(json.dumps(audit, allow_nan=False))
    return {"points_world": points, "camera_poses": poses,
            "observations": observations, "fit_mask": fit_mask, "audit": audit}
