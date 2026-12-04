"""RGB-only metric landmarks and additional camera poses from a measured pair.

Only original RGB images, undistorted pinhole intrinsics, and the first two
camera-to-world poses are accepted. Landmark coordinates and all returned poses
use supplied camera 0 as their world frame. Camera translations must be in
metres. No predicted or reference depth, point map, or additional pose is read.

Unusable image geometry is an explicit unavailable estimate, never an identity
pose. The caller may retain its separately labelled source prediction when a
pose is unavailable. NumPy, Pillow, and OpenCV are imported lazily.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from time import perf_counter

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    validate_world_from_camera,
)


def sparse_geometry_settings() -> dict:
    """Return a fresh copy of the fixed image-geometric algorithm settings.

    The last two fields state the downstream policy: this function returns None
    on failure and can be called once to share its RGB evidence between sources.
    Neither policy introduces model predictions into the sparse estimator.
    """
    return {
        "image_domain": "original RGB images and original undistorted K",
        "feature_method": "SIFT", "maximum_features": 4000,
        "sift_octave_layers": 3, "sift_contrast_threshold": 0.04,
        "sift_edge_threshold": 10.0, "sift_sigma": 1.6,
        "sift_enable_precise_upscale": True,
        "matching": "reciprocal brute-force L2 two-neighbour ratio",
        "ratio_threshold": 0.75,
        "epipolar_max_error_pixels": 2.0,
        "minimum_triangulation_angle_degrees": 1.0,
        "maximum_reprojection_error_pixels": 2.0,
        "triangulation": "linear DLT; positive depth in both anchor cameras",
        "world_frame": "supplied camera 0",
        "pose_method": "EPNP RANSAC then inlier LM refinement",
        "random_seed": 260071,
        "ransac_iterations": 1000, "ransac_confidence": 0.999,
        "minimum_pose_inliers": 12,
        "refinement_max_iterations": 30, "refinement_epsilon": 1e-8,
        "opencv_threads": 1,
        "pose_failure": "explicit unavailable estimate; retain hard-pair source pose",
        "feature_inputs_shared_between_families": True,
    }


def _four_items(values, name):
    if (isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
            or len(values) != 4):
        raise ValueError(f"{name} must contain exactly four items")
    return tuple(values)


def _validate_inputs(image_paths, cameras, anchor_poses, image_ids, measurement_source):
    paths = tuple(Path(value) for value in _four_items(image_paths, "image_paths"))
    intrinsics = _four_items(cameras, "camera_intrinsics")
    for camera in intrinsics:
        if not isinstance(camera, CameraIntrinsics):
            raise ValueError("camera_intrinsics must contain CameraIntrinsics objects")
        if camera.model != "PINHOLE" or any(camera.distortion):
            raise ValueError("sparse geometry requires original undistorted PINHOLE intrinsics")
    ids = _four_items(image_ids, "image_ids")
    if (any(not isinstance(value, str) or not value.strip() for value in ids)
            or len(set(ids)) != 4):
        raise ValueError("image_ids must contain four distinct nonempty strings")
    if not isinstance(measurement_source, str) or not measurement_source.strip():
        raise ValueError("measurement_source must identify the supplied poses' provenance")
    if (isinstance(anchor_poses, (str, bytes)) or not isinstance(anchor_poses, Sequence)
            or len(anchor_poses) not in (2, 4)
            or any(pose is None for pose in anchor_poses[:2])
            or any(pose is not None for pose in anchor_poses[2:])):
        raise ValueError("anchor_poses must supply only the first two poses, as 2 or 4 items")
    poses = tuple(validate_world_from_camera(pose) for pose in anchor_poses[:2])
    return paths, intrinsics, poses, ids, measurement_source.strip()


def _camera_matrix(camera):
    import numpy as np

    return np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy],
                     [0, 0, 1]], dtype=np.float64)


def _rigid_inverse(pose):
    import numpy as np

    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = pose[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ pose[:3, 3]
    return result


def _empty_observation():
    import numpy as np

    return {"point_indices": np.empty(0, dtype=np.int64),
            "pixels": np.empty((0, 2), dtype=np.float64)}


def _load_rgb(path, camera, image_id, view_index):
    import numpy as np
    from PIL import Image

    payload = path.read_bytes()
    with Image.open(BytesIO(payload)) as image:
        orientation = image.getexif().get(274, 1)
        if orientation != 1:
            raise ValueError("RGB images must have identity EXIF orientation for supplied K")
        if image.size != (camera.width, camera.height):
            raise ValueError("original RGB dimensions must match supplied intrinsics")
        mode = image.mode
        rgb = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    return rgb, {
        "view_index": view_index, "image_id": image_id,
        "sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload),
        "width": camera.width, "height": camera.height,
        "mode": mode, "decoded_mode": "RGB", "exif_orientation": int(orientation),
    }


def _extract_features(rgb, settings):
    import cv2
    import numpy as np

    sift = cv2.SIFT_create(
        nfeatures=settings["maximum_features"],
        nOctaveLayers=settings["sift_octave_layers"],
        contrastThreshold=settings["sift_contrast_threshold"],
        edgeThreshold=settings["sift_edge_threshold"],
        sigma=settings["sift_sigma"],
        enable_precise_upscale=settings["sift_enable_precise_upscale"],
    )
    keypoints, descriptors = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    if descriptors is None or not keypoints:
        return {"pixels": np.empty((0, 2), dtype=np.float64),
                "descriptors": np.empty((0, 128), dtype=np.float32)}
    # OpenCV can return tied responses beyond nfeatures. A canonical order and
    # explicit cap make feature IDs and the advertised work bound unambiguous.
    order = sorted(range(len(keypoints)), key=lambda i: (
        -keypoints[i].response, keypoints[i].pt[1], keypoints[i].pt[0],
        keypoints[i].size, keypoints[i].angle, keypoints[i].octave,
        keypoints[i].class_id, i,
    ))[:settings["maximum_features"]]
    return {
        "pixels": np.array([keypoints[i].pt for i in order], dtype=np.float64),
        "descriptors": np.ascontiguousarray(descriptors[order], dtype=np.float32),
    }


def _reciprocal_matches(first, second, settings):
    import cv2
    import numpy as np

    counts = {"first_descriptor_count": len(first), "second_descriptor_count": len(second),
              "forward_ratio_pass_count": 0, "reverse_ratio_pass_count": 0,
              "reciprocal_match_count": 0}
    if min(len(first), len(second)) < 2:
        return np.empty((0, 2), dtype=np.int64), np.empty(0), counts
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def filtered(source, target):
        selected = {}
        for neighbours in matcher.knnMatch(source, target, k=2):
            if len(neighbours) != 2:
                continue
            best, runner_up = sorted(neighbours, key=lambda item: (item.distance, item.trainIdx))
            if best.distance < settings["ratio_threshold"] * runner_up.distance:
                selected[int(best.queryIdx)] = (int(best.trainIdx), float(best.distance))
        return selected

    forward, reverse = filtered(first, second), filtered(second, first)
    pairs = [(i, j, distance) for i, (j, distance) in sorted(forward.items())
             if j in reverse and reverse[j][0] == i]
    counts.update({"forward_ratio_pass_count": len(forward),
                   "reverse_ratio_pass_count": len(reverse),
                   "reciprocal_match_count": len(pairs)})
    return (np.array([[i, j] for i, j, _ in pairs], dtype=np.int64).reshape(-1, 2),
            np.array([distance for _, _, distance in pairs], dtype=np.float64), counts)


def _project(points, pose, matrix):
    import numpy as np

    camera_points = (points - pose[:3, 3]) @ pose[:3, :3]
    homogeneous = camera_points @ matrix.T
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    valid = np.isfinite(homogeneous).all(axis=1) & (camera_points[:, 2] > 0)
    pixels[valid] = homogeneous[valid, :2] / homogeneous[valid, 2:3]
    return pixels, camera_points[:, 2]


def _triangulate_pair(first, second, matrices, poses, settings):
    import cv2
    import numpy as np

    pairs, _, matching = _reciprocal_matches(first["descriptors"], second["descriptors"], settings)
    pixels = [first["pixels"][pairs[:, 0]], second["pixels"][pairs[:, 1]]]
    camera1_from_camera0 = _rigid_inverse(poses[1])
    tx, ty, tz = camera1_from_camera0[:3, 3]
    skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
    fundamental = (np.linalg.inv(matrices[1]).T @ skew @ camera1_from_camera0[:3, :3]
                   @ np.linalg.inv(matrices[0]))
    homogeneous = [np.column_stack((pixel, np.ones(len(pixel)))) for pixel in pixels]
    lines1, lines0 = homogeneous[0] @ fundamental.T, homogeneous[1] @ fundamental
    numerator = np.abs(np.sum(homogeneous[1] * lines1, axis=1))
    denominators = np.column_stack((np.linalg.norm(lines0[:, :2], axis=1),
                                    np.linalg.norm(lines1[:, :2], axis=1)))
    epipolar_errors = np.full_like(denominators, np.inf)
    valid_lines = np.isfinite(denominators).all(axis=1) & (denominators > 0).all(axis=1)
    epipolar_errors[valid_lines] = numerator[valid_lines, None] / denominators[valid_lines]
    epipolar_valid = np.max(epipolar_errors, axis=1) <= settings["epipolar_max_error_pixels"]
    pairs = pairs[epipolar_valid]
    pixels = [pixel[epipolar_valid] for pixel in pixels]
    audit = {
        "matching": matching, "matched_pair_count": matching["reciprocal_match_count"],
        "epipolar_pass_count": int(epipolar_valid.sum()),
        "finite_dlt_count": 0, "positive_depth_count": 0,
        "triangulation_angle_pass_count": 0, "reprojection_pass_count": 0,
        "landmark_count": 0, "status": "unavailable", "reason": None,
        "accepted_anchor_keypoint_indices": [],
        "accepted_triangulation_angles_degrees": [],
        "accepted_reprojection_errors_pixels": [],
    }
    if not len(pairs):
        audit["reason"] = ("no_reciprocal_anchor_matches" if not matching["reciprocal_match_count"]
                           else "no_epipolar_consistent_anchor_matches")
        return np.empty((0, 3), dtype=np.float64), pairs, pixels, audit
    projections = [matrices[i] @ _rigid_inverse(poses[i])[:3] for i in range(2)]
    homogeneous_points = cv2.triangulatePoints(
        projections[0], projections[1], pixels[0].T.copy(), pixels[1].T.copy(),
    ).T
    finite = np.isfinite(homogeneous_points).all(axis=1)
    finite &= np.abs(homogeneous_points[:, 3]) > np.finfo(np.float64).eps
    points = np.full((len(pairs), 3), np.nan, dtype=np.float64)
    points[finite] = homogeneous_points[finite, :3] / homogeneous_points[finite, 3:4]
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
    errors = np.column_stack([np.linalg.norm(projected[i][0] - pixels[i], axis=1)
                              for i in range(2)])
    accepted = angled & (errors <= settings["maximum_reprojection_error_pixels"]).all(axis=1)
    audit.update({
        "reprojection_pass_count": int(accepted.sum()), "landmark_count": int(accepted.sum()),
        "status": "available" if accepted.any() else "unavailable",
        "reason": None if accepted.any() else "no_valid_triangulated_landmarks",
        "accepted_anchor_keypoint_indices": pairs[accepted].tolist(),
        "accepted_triangulation_angles_degrees": angles[accepted].tolist(),
        "accepted_reprojection_errors_pixels": errors[accepted].tolist(),
    })
    return (points[accepted].copy(), pairs[accepted].copy(),
            [p[accepted].copy() for p in pixels], audit)


def _match_landmarks(features, pair_indices, target_index, settings):
    """Use both anchor descriptors, with stable one-track/one-target assignment."""
    import numpy as np

    candidates = []
    per_anchor = []
    for anchor in range(2):
        pairs, distances, counts = _reciprocal_matches(
            features[anchor]["descriptors"][pair_indices[:, anchor]],
            features[target_index]["descriptors"], settings,
        )
        per_anchor.append(counts)
        candidates.extend((float(distance), int(point), int(target), anchor)
                          for (point, target), distance in zip(pairs, distances, strict=True))
    # Resolve exact duplicate candidates first, then conflicting landmark and
    # target feature IDs. Distance ties are resolved without iteration-order ties.
    unique = {}
    for candidate in sorted(candidates):
        unique.setdefault((candidate[1], candidate[2]), candidate)
    selected = []
    used_points, used_targets = set(), set()
    duplicate_points = duplicate_targets = 0
    for candidate in sorted(unique.values()):
        _, point, target, _ = candidate
        if point in used_points:
            duplicate_points += 1
            continue
        if target in used_targets:
            duplicate_targets += 1
            continue
        used_points.add(point)
        used_targets.add(target)
        selected.append(candidate)
    selected.sort(key=lambda value: (value[1], value[2], value[3]))
    points = np.array([item[1] for item in selected], dtype=np.int64)
    targets = np.array([item[2] for item in selected], dtype=np.int64)
    return points, targets, {
        "anchor_matching": per_anchor, "raw_candidate_count": len(candidates),
        "duplicate_pair_count": len(candidates) - len(unique),
        "duplicate_point_rejection_count": duplicate_points,
        "duplicate_target_rejection_count": duplicate_targets,
        "candidate_correspondence_count": len(selected),
    }


def _estimate_pose(points, point_indices, pixels, target_indices, matrix, view_index, settings):
    import cv2
    import numpy as np

    audit = {
        "status": "unavailable", "reason": None,
        "random_seed": settings["random_seed"] + view_index,
        "candidate_correspondence_count": len(point_indices),
        "ransac_inlier_count": 0, "validated_inlier_count": 0,
        "refinement_performed": False, "accepted_point_indices": [],
        "accepted_target_keypoint_indices": [], "reprojection_errors_pixels": [],
    }
    if len(point_indices) < settings["minimum_pose_inliers"]:
        audit["reason"] = "insufficient_landmark_matches"
        return None, _empty_observation(), audit
    objects = np.ascontiguousarray(points[point_indices], dtype=np.float64)
    image_points = np.ascontiguousarray(pixels, dtype=np.float64)
    # Report conditioning, without fitting a reference alignment or adding a
    # result-dependent acceptance threshold for planar scenes.
    audit["object_singular_values"] = np.linalg.svd(
        objects - objects.mean(axis=0), compute_uv=False,
    ).tolist()
    cv2.setRNGSeed(audit["random_seed"])
    try:
        success, rotation, translation, inliers = cv2.solvePnPRansac(
            objects, image_points, matrix, None,
            iterationsCount=settings["ransac_iterations"],
            reprojectionError=settings["maximum_reprojection_error_pixels"],
            confidence=settings["ransac_confidence"], flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error as exc:
        audit.update(reason="pnp_ransac_error", opencv_error=str(exc))
        return None, _empty_observation(), audit
    if not success or inliers is None:
        audit["reason"] = "pnp_ransac_failed"
        return None, _empty_observation(), audit
    inliers = np.unique(np.asarray(inliers, dtype=np.int64).reshape(-1))
    if np.any((inliers < 0) | (inliers >= len(objects))):
        raise RuntimeError("OpenCV returned an out-of-range PnP inlier index")
    audit["ransac_inlier_count"] = len(inliers)
    if len(inliers) < settings["minimum_pose_inliers"]:
        audit["reason"] = "insufficient_ransac_inliers"
        return None, _empty_observation(), audit
    try:
        rotation, translation = cv2.solvePnPRefineLM(
            objects[inliers], image_points[inliers], matrix, None, rotation, translation,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                      settings["refinement_max_iterations"], settings["refinement_epsilon"]),
        )
        audit["refinement_performed"] = True
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            audit["reason"] = "nonfinite_refined_pose"
            return None, _empty_observation(), audit
        camera_from_world = np.eye(4, dtype=np.float64)
        camera_from_world[:3, :3] = cv2.Rodrigues(rotation)[0]
        camera_from_world[:3, 3] = np.asarray(translation).reshape(3)
        pose = _rigid_inverse(camera_from_world)
        validate_world_from_camera(pose)
    except cv2.error as exc:
        audit.update(reason="pnp_refinement_error", opencv_error=str(exc))
        return None, _empty_observation(), audit
    except ValueError:
        audit["reason"] = "invalid_refined_pose"
        return None, _empty_observation(), audit
    projected, depth = _project(objects[inliers], pose, matrix)
    errors = np.linalg.norm(projected - image_points[inliers], axis=1)
    validated = (depth > 0) & np.isfinite(errors)
    validated &= errors <= settings["maximum_reprojection_error_pixels"]
    final_inliers = inliers[validated]
    audit["validated_inlier_count"] = len(final_inliers)
    if len(final_inliers) < settings["minimum_pose_inliers"]:
        audit["reason"] = "insufficient_validated_inliers"
        return None, _empty_observation(), audit
    audit.update({
        "status": "estimated", "accepted_point_indices": point_indices[final_inliers].tolist(),
        "accepted_target_keypoint_indices": target_indices[final_inliers].tolist(),
        "reprojection_errors_pixels": errors[validated].tolist(),
    })
    return pose, {"point_indices": point_indices[final_inliers].copy(),
                  "pixels": image_points[final_inliers].copy()}, audit


def reconstruct_sparse_geometry(
    image_paths: Sequence[Path], *, camera_intrinsics: Sequence[CameraIntrinsics],
    anchor_poses: Sequence, image_ids: Sequence[str], measurement_source: str,
) -> dict:
    """Reconstruct four-view sparse geometry from only a measured anchor pair.

    ``anchor_poses`` contains either two poses or four entries with the last two
    None. Poses are OpenCV camera-to-world transforms in metres. Images must
    already be undistorted, with identity EXIF orientation and the dimensions
    declared by their original pinhole K. No image resize is performed.

    Returns ``camera_poses`` (four 4x4 float64 arrays or None), ``points_world``
    (N x 3 float64), four ``observations`` dictionaries (``point_indices`` int64
    and original ``pixels`` M x 2 float64), and a JSON-serializable ``audit``.
    Point IDs are rows of points_world. Anchor observations are accepted DLT
    landmarks; other observations are only final validated PnP inliers. Missing
    estimates have empty observations. All output arrays are newly allocated.

    Input/setting/output evidence is deterministic in the pinned CPU runtime;
    elapsed timings are diagnostic. OpenCV threads/OpenCL are temporarily set
    for CPU determinism and restored. OpenCV's global RNG is explicitly seeded
    for each PnP solve, so callers must serialize concurrent OpenCV RNG users.
    """
    paths, cameras, supplied, ids, source = _validate_inputs(
        image_paths, camera_intrinsics, anchor_poses, image_ids, measurement_source,
    )
    import cv2
    import numpy as np
    import PIL

    started = perf_counter()
    settings = sparse_geometry_settings()
    original_poses = [np.array(pose, dtype=np.float64) for pose in supplied]
    # Subtract centres before rotating, matching the hard-pair transform and
    # avoiding cancellation between two separately rotated large world origins.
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
        cv2.setRNGSeed(settings["random_seed"])
        features_started = perf_counter()
        features = [_extract_features(rgb, settings) for rgb, _ in rgb_inputs]
        features_seconds = perf_counter() - features_started
        pair_started = perf_counter()
        points, pair_indices, anchor_pixels, pair_audit = _triangulate_pair(
            features[0], features[1], matrices, poses, settings,
        )
        pair_seconds = perf_counter() - pair_started
        observations = [{"point_indices": np.arange(len(points), dtype=np.int64),
                         "pixels": pixel.copy()} for pixel in anchor_pixels]
        views = [{"view_index": i, "image_id": ids[i],
                  "feature_count": len(features[i]["pixels"]), "status": "supplied_anchor",
                  "reason": None, "observation_count": len(points)} for i in range(2)]
        pose_started = perf_counter()
        for i in (2, 3):
            indices, target_indices, matching = _match_landmarks(
                features, pair_indices, i, settings,
            )
            pose, observation, pose_audit = _estimate_pose(
                points, indices, features[i]["pixels"][target_indices], target_indices,
                matrices[i], i, settings,
            )
            poses[i] = pose
            observations.append(observation)
            views.append({"view_index": i, "image_id": ids[i],
                          "feature_count": len(features[i]["pixels"]),
                          "matching": matching, **pose_audit,
                          "observation_count": len(observation["point_indices"])})
        pose_seconds = perf_counter() - pose_started
        runtime = {"opencv_version": cv2.__version__, "numpy_version": np.__version__,
                   "pillow_version": PIL.__version__, "opencv_threads": cv2.getNumThreads(),
                   "opencl_enabled": bool(cv2.ocl.useOpenCL()),
                   "feature_seconds": features_seconds, "first_pair_seconds": pair_seconds,
                   "additional_pose_seconds": pose_seconds,
                   "elapsed_seconds": perf_counter() - started}
    finally:
        cv2.setNumThreads(prior_threads)
        cv2.ocl.setUseOpenCL(prior_opencl)
    audit = {
        "schema_version": "rgb-sparse-geometry-v1", "measurement_source": source,
        "length_unit": "meter", "camera_convention": "OpenCV cam2world",
        "world_frame": settings["world_frame"],
        "input_modalities": ["rgb", "intrinsics", "camera_poses"],
        "reference_depth_or_xyz_used": False, "additional_view_pose_inputs": False,
        "metric_scale_verified": False, "physical_scale_verified": False,
        "settings": settings,
        "inputs": {"images": [evidence for _, evidence in rgb_inputs],
                   "camera_intrinsics": [{**asdict(camera), "distortion": list(camera.distortion)}
                                         for camera in cameras],
                   "anchor_poses": [pose.tolist() for pose in original_poses] + [None, None]},
        "normalized_anchor_poses": [pose.tolist() for pose in poses[:2]],
        "anchor_baseline_m": baseline, "first_pair": pair_audit, "views": views,
        "output": {"camera_poses": [None if pose is None else pose.tolist() for pose in poses],
                   "landmark_count": len(points),
                   "observation_counts": [len(obs["point_indices"]) for obs in observations]},
        "runtime": runtime,
    }
    return {"camera_poses": poses, "points_world": points,
            "observations": observations, "audit": audit}
