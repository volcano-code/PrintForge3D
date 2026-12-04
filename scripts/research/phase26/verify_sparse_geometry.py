#!/usr/bin/env python3
"""Independent Phase 2.6 RGB sparse geometry artifact verification.

Run with the pinned NumPy/OpenCV/Pillow environment:
  .venv/bin/python artifacts/phase26-review/verify_sparse_geometry.py \
      --root artifacts/github-phase26/geometric-summary --output audit.json

No printforge module is imported. The auditor independently implements source
binding, quaternion interpolation, NumPy descriptor distances, epipolar geometry,
NumPy-SVD DLT, triangulation gates and pose projection. OpenCV supplies SIFT and
an explicitly separate seeded PnP/LM corroboration; its shared implementation is
reported, not presented as a second independent pose solver. No benchmark depth
is loaded. Sparse conditioning is diagnostic, never an acceptance threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

SCENES = ("cabinet", "structure_texture_far", "nostructure_texture_far")
MANIFEST_SHA256 = {
    "cabinet": "2475c83431cd51a3787ebaf5a9c072afb8788fbfded5a04daf0d07de6bbafd28",
    "structure_texture_far": "4f17f26bc8df996cd3971b46f645ae178a57895ce315b4d7b40d933fce20cb39",
    "nostructure_texture_far": "d0429a7202b5f6293054f2053cfbe9956e737238d5bd68f30d2a61df6b73893c",
}
EXPECTED_SOURCE_COMMIT = "68814bcfd7dd9e951da153e20bf6a43c26d983f6"
EXPECTED_RUN = "https://github.com/volcano-code/PrintForge3D/actions/runs/47287096506"
EXPECTED_PACKAGE_SHA256 = "0a8d9ee56150dbf64226c4d621cfb6ce52a288fcda46a1db0aeebdfd7c888ee0"
EXPECTED_PROTOCOL_SHA256 = "792f5c0a455c31ce48aa10578a93817b42bd5314fa9c538591cd576b5dc677ad"
EXPECTED_SETTINGS = {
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
EXPECTED_VERSIONS = {
    "numpy": "2.2.6", "opencv-python-headless": "4.10.0.84", "Pillow": "12.2.0",
}
CHECKS = {}
FILES = []
INTERPOLATION = {"queries": 0, "normalized_linear_queries": 0,
                 "max_difference_from_exact_slerp": 0.0}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path):
    def bad(value):
        raise ValueError(f"Nonfinite JSON token: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=bad)


def require(category, condition, details=""):
    if not condition:
        raise AssertionError(f"{category}: {details}")
    CHECKS.setdefault(category, {"comparisons": 0, "maximum_absolute_difference": 0.0})[
        "comparisons"
    ] += 1


def close(category, actual, expected, tolerance=1e-10):
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError(f"{category}: incompatible finite shapes {a.shape}/{b.shape}")
    delta = float(np.max(np.abs(a - b))) if a.size else 0.0
    require(category, delta <= tolerance, f"maximum difference {delta} > {tolerance}")
    CHECKS[category]["maximum_absolute_difference"] = max(
        CHECKS[category]["maximum_absolute_difference"], delta,
    )


def digest(path, expected=None):
    path = Path(path)
    payload = path.read_bytes()
    value = {"file": str(path), "bytes": len(payload),
             "sha256": hashlib.sha256(payload).hexdigest()}
    if expected is not None:
        size = expected.get("bytes", expected.get("size_bytes"))
        require("file_bytes_and_sha256", value["bytes"] == size
                and value["sha256"] == expected["sha256"], str(path))
    FILES.append(value)
    return value


def array_digest(array):
    value = np.ascontiguousarray(array)
    return hashlib.sha256(value.dtype.str.encode() + str(value.shape).encode()
                          + value.tobytes()).hexdigest()


def rigid(value, category="rigid_pose"):
    pose = np.asarray(value, dtype=np.float64)
    require(category, pose.shape == (4, 4) and np.isfinite(pose).all())
    close(category + "_homogeneous", pose[3], [0, 0, 0, 1], 1e-12)
    close(category + "_rotation", pose[:3, :3].T @ pose[:3, :3], np.eye(3), 1e-9)
    close(category + "_determinant", np.linalg.det(pose[:3, :3]), 1.0, 1e-9)
    return pose


def quaternion_rotation(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def interpolate_pose(table, time, maximum_interval):
    right = int(np.searchsorted(table[:, 0], time))
    require("pose_time_inside_trajectory", 0 <= right < len(table)
            and time >= table[0, 0])
    INTERPOLATION["queries"] += 1
    if table[right, 0] == time:
        translation = table[right, 1:4]
        rotation = quaternion_rotation(table[right, 4:8])
        interval_record = {"left_timestamp": time, "right_timestamp": time,
                           "interval_seconds": 0.0, "interpolation_fraction": 0.0}
    else:
        left = right - 1
        interval = table[right, 0] - table[left, 0]
        require("pose_bracket_limit", 0 < interval <= maximum_interval)
        alpha = (time - table[left, 0]) / interval
        translation = table[left, 1:4] * (1 - alpha) + table[right, 1:4] * alpha
        q0, q1 = table[[left, right], 4:8].copy()
        q0 /= np.linalg.norm(q0)
        q1 /= np.linalg.norm(q1)
        cosine = float(np.dot(q0, q1))
        if cosine < 0:
            q1, cosine = -q1, -cosine
        cosine = min(1.0, max(-1.0, cosine))
        theta = math.acos(cosine)
        if theta <= np.finfo(float).eps:
            exact = quaternion_rotation(q0)
        else:
            exact = quaternion_rotation(
                (math.sin((1-alpha)*theta) * q0 + math.sin(alpha*theta) * q1)
                / math.sin(theta)
            )
        if cosine > 0.9995:
            rotation = quaternion_rotation((1-alpha)*q0 + alpha*q1)
            INTERPOLATION["normalized_linear_queries"] += 1
        else:
            rotation = exact
        INTERPOLATION["max_difference_from_exact_slerp"] = max(
            INTERPOLATION["max_difference_from_exact_slerp"],
            float(np.max(np.abs(rotation - exact))),
        )
        interval_record = {"left_timestamp": float(table[left, 0]),
                           "right_timestamp": float(table[right, 0]),
                           "interval_seconds": float(interval),
                           "interpolation_fraction": float(alpha)}
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, translation
    return result, interval_record


def camera_matrix(camera):
    return np.array([[camera["fx"], 0, camera["cx"]],
                     [0, camera["fy"], camera["cy"]], [0, 0, 1]], dtype=np.float64)


def bind_sources(scene_dir, scene, report, audit):
    name = scene["scene_id"]
    manifest = scene["dataset_manifest"]
    manifest_hash = hashlib.sha256(canonical(manifest).encode()).hexdigest()
    require("pinned_scene_manifest", manifest_hash == MANIFEST_SHA256[name])
    for item in scene["input_rgb_bundles"] + scene["input_pose_bundles"]:
        digest(scene_dir / "inputs" / item["file"], item)
    source_reports = []
    for family in ("baseline", "native_metric"):
        path = scene_dir / f"{family}_source_report.json"
        digest(path, scene["source_cases"][family]["source_report_bundle"])
        source_reports.append(read_json(path))
    provenance_keys = ("source_commit", "checkout_commit", "python_package_sha256",
                       "github_run_url", "working_tree_dirty")
    for source in source_reports:
        require("source_provenance_equal", all(source["provenance"][key] == report["provenance"][key]
                for key in provenance_keys))
        require("source_manifest_equal", source["dataset_manifest"] == manifest)
        require("source_fixed_four_views", source["case"]["frame_indices"] == [0, 1, 2, 3])
    identities = [view["image_id"] for view in source_reports[0]["output_views"]]
    require("source_family_identity_order", len(identities) == 4
            and identities == [v["image_id"] for v in source_reports[1]["output_views"]])
    require("sparse_source_identity_order", identities == [v["image_id"]
            for v in audit["inputs"]["images"]])
    camera = {k: manifest["camera"][k] for k in ("fx", "fy", "cx", "cy", "width", "height")}
    camera.update(model="PINHOLE", distortion=[])
    # CameraIntrinsics normalizes the four continuous parameters to Python float.
    for key in ("fx", "fy", "cx", "cy"):
        camera[key] = float(camera[key])
    expected_cameras = [camera] * 4
    require("sparse_original_calibration_binding", canonical(audit["inputs"]["camera_intrinsics"])
            == canonical(expected_cameras))
    images = []
    for i, frame in enumerate(manifest["frames"]):
        path = scene_dir / "inputs" / f"rgb_{i}.png"
        spec = manifest["members"][frame["rgb_path"]]
        file_info = digest(path, spec)
        evidence = audit["inputs"]["images"][i]
        require("sparse_actual_rgb_hash", evidence["sha256"] == file_info["sha256"]
                and evidence["size_bytes"] == file_info["bytes"])
        for source in source_reports:
            require("source_rgb_hash_and_order", source["model_metadata"]["input_sha256"][i]
                    == file_info["sha256"]
                    and source["model_metadata"]["input_order"][i] == identities[i])
        with Image.open(path) as image:
            require("rgb_dimensions_and_orientation", image.size == (camera["width"], camera["height"])
                    and image.getexif().get(274, 1) == 1
                    and evidence["width"] == camera["width"]
                    and evidence["height"] == camera["height"]
                    and evidence["decoded_mode"] == "RGB"
                    and evidence["exif_orientation"] == 1)
            images.append(np.array(image.convert("RGB"), dtype=np.uint8, copy=True))
    trajectory_path = scene_dir / "inputs" / "groundtruth.txt"
    trajectory_info = digest(trajectory_path, manifest["members"]["groundtruth.txt"])
    lines = [line for line in trajectory_path.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    table = np.array([[float(x) for x in line.split()] for line in lines], dtype=np.float64)
    require("finite_ordered_source_trajectory", table.ndim == 2 and table.shape[1] == 8
            and np.isfinite(table).all() and np.all(np.diff(table[:, 0]) > 0)
            and np.all(np.linalg.norm(table[:, 4:8], axis=1) > 0))
    record = read_json(scene_dir / "inputs" / "metric_inputs.json")
    require("metric_input_record_binding", record == scene["metric_inputs"]
            and record == source_reports[1]["metric_inputs"]
            and record["scene_manifest_sha256"] == manifest_hash)
    require("input_reference_derived_disclosure", record["length_unit"] == "meter"
            and record["pose_timestamp"] == "rgb" and record["pose_view_indices"] == [0, 1]
            and record["frame_indices"] == [0, 1, 2, 3]
            and record["reference_depth_decoded"] is False
            and record["derived_from_reference_trajectory"] is True
            and record["poses_are_independent_measurements"] is False
            and record["measurement_source"] == "tum_mocap_rgb_time_simulated_measurement"
            and audit["measurement_source"] == record["measurement_source"])
    require("input_source_trajectory_binding", record["source_file"]["sha256"] == trajectory_info["sha256"]
            and record["source_file"]["size_bytes"] == trajectory_info["bytes"])
    supplied = []
    for i in (0, 1):
        entry, frame = record["views"][i], manifest["frames"][i]
        require("input_rgb_timestamp_binding", entry["view_index"] == i and entry["frame_index"] == i
                and entry["rgb_timestamp"] == frame["rgb_timestamp"]
                and entry["depth_timestamp"] == frame["depth_timestamp"]
                and entry["rgb_metadata_index"] == frame["rgb_index"])
        time = float(frame["rgb_timestamp"])
        pose, interval = interpolate_pose(table, time, record["max_pose_bracket_seconds"])
        supplied.append(pose)
        close("independent_rgb_time_pose", entry["world_from_camera"], pose, 1e-12)
        for key, value in interval.items():
            close("independent_pose_bracket", entry["interpolation"][key], value, 1e-14)
        close("rgb_depth_timestamp_difference", entry["rgb_minus_depth_seconds"],
              time - float(frame["depth_timestamp"]), 0)
        close("actual_sparse_supplied_pose", audit["inputs"]["anchor_poses"][i], pose, 1e-12)
    require("no_additional_view_pose_inputs", audit["inputs"]["anchor_poses"][2:] == [None, None]
            and audit["additional_view_pose_inputs"] is False
            and audit["reference_depth_or_xyz_used"] is False)
    baseline = float(np.linalg.norm(supplied[1][:3, 3] - supplied[0][:3, 3]))
    close("independent_rgb_baseline", record["baseline_m"], baseline, 1e-12)
    close("sparse_declared_baseline", audit["anchor_baseline_m"], baseline, 1e-12)
    normalized = [np.eye(4), np.linalg.inv(supplied[0]) @ supplied[1]]
    close("independent_anchor_normalization", audit["normalized_anchor_poses"], normalized, 1e-12)
    return images, [camera_matrix(value) for value in expected_cameras], normalized, {
        "manifest_sha256": manifest_hash, "rgb_sha256": [v["sha256"] for v in audit["inputs"]["images"]],
        "image_ids": identities, "groundtruth_sha256": trajectory_info["sha256"],
        "rgb_timestamps": [f["rgb_timestamp"] for f in manifest["frames"][:2]],
        "baseline_m": baseline,
        "source_job_environments": [source["provenance"]["environment"] for source in source_reports],
    }


def canonical_sift(rgb):
    sift = cv2.SIFT_create(nfeatures=4000, nOctaveLayers=3, contrastThreshold=0.04,
                           edgeThreshold=10.0, sigma=1.6, enable_precise_upscale=True)
    keys, descriptor = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    if not keys or descriptor is None:
        return np.empty((0, 2)), np.empty((0, 128), dtype=np.float32)
    order = sorted(range(len(keys)), key=lambda i: (
        -keys[i].response, keys[i].pt[1], keys[i].pt[0], keys[i].size, keys[i].angle,
        keys[i].octave, keys[i].class_id, i,
    ))[:4000]
    return np.array([keys[i].pt for i in order], dtype=np.float64), descriptor[order].copy()


def independent_two_neighbours(first, second):
    """NumPy L2 matching; no OpenCV matcher or project matcher is called.

    SIFT descriptors are integer-valued float32 histograms. Float64 squared L2
    sums are exact for this range. OpenCV's returned DMatch distance is float32;
    rounding the independent square root to that representation reproduces the
    declared strict 0.75 test while retaining an independent distance calculation.
    """
    if min(len(first), len(second)) < 2:
        return {}, {"ratio_tests": 0, "minimum_ratio_margin": None}
    a, b = first.astype(np.float64), second.astype(np.float64)
    result, margins = {}, []
    bnorm = np.sum(b*b, axis=1)
    for start in range(0, len(a), 256):
        block = a[start:start+256]
        squared = np.sum(block*block, axis=1)[:, None] + bnorm[None, :] - 2 * (block @ b.T)
        squared = np.maximum(squared, 0)
        nearest = np.argpartition(squared, 1, axis=1)[:, :2]
        for row, candidates in enumerate(nearest):
            ordered = sorted((float(squared[row, j]), int(j)) for j in candidates)
            exact_d0, exact_d1 = math.sqrt(ordered[0][0]), math.sqrt(ordered[1][0])
            d0, d1 = float(np.float32(exact_d0)), float(np.float32(exact_d1))
            margins.append(abs(d0 - 0.75*d1))
            if d0 < 0.75*d1:
                result[start+row] = (ordered[0][1], d0)
    return result, {"ratio_tests": len(a), "minimum_ratio_margin": min(margins)}


def independent_mutual(first, second):
    counts = {"first_descriptor_count": len(first), "second_descriptor_count": len(second),
              "forward_ratio_pass_count": 0, "reverse_ratio_pass_count": 0,
              "reciprocal_match_count": 0}
    forward, first_audit = independent_two_neighbours(first, second)
    reverse, second_audit = independent_two_neighbours(second, first)
    result = [(i, j, d) for i, (j, d) in sorted(forward.items())
              if j in reverse and reverse[j][0] == i]
    counts.update(forward_ratio_pass_count=len(forward), reverse_ratio_pass_count=len(reverse),
                  reciprocal_match_count=len(result))
    return (np.array([[i, j] for i, j, _ in result], dtype=np.int64).reshape(-1, 2),
            np.array([d for _, _, d in result]), counts, [first_audit, second_audit])


def project(points, pose, matrix):
    # A full homogeneous inverse independently checks the producer's transpose
    # rigid inverse and row-vector camera point implementation.
    camera = (np.linalg.inv(pose) @ np.column_stack((points, np.ones(len(points)))).T).T[:, :3]
    pixel_h = (matrix @ camera.T).T
    pixels = np.full((len(points), 2), np.nan)
    valid = np.isfinite(pixel_h).all(axis=1) & (camera[:, 2] > 0)
    pixels[valid] = pixel_h[valid, :2] / pixel_h[valid, 2:3]
    return pixels, camera[:, 2]


def epipolar(pixels0, pixels1, matrices, poses):
    relative = np.linalg.inv(poses[1]) @ poses[0]
    tx, ty, tz = relative[:3, 3]
    skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
    fundamental = np.linalg.inv(matrices[1]).T @ skew @ relative[:3, :3] @ np.linalg.inv(matrices[0])
    h0, h1 = [np.column_stack((p, np.ones(len(p)))) for p in (pixels0, pixels1)]
    line1, line0 = (fundamental @ h0.T).T, (fundamental.T @ h1.T).T
    numerator = np.abs(np.einsum("ij,ij->i", h1, line1))
    denominator = np.column_stack((np.linalg.norm(line0[:, :2], axis=1),
                                   np.linalg.norm(line1[:, :2], axis=1)))
    result = np.full(denominator.shape, np.inf)
    valid = np.isfinite(denominator).all(axis=1) & (denominator > 0).all(axis=1)
    result[valid] = numerator[valid, None] / denominator[valid]
    return result


def numpy_dlt(pixels0, pixels1, matrices, poses):
    if not len(pixels0):
        return np.empty((0, 3)), np.empty(0, dtype=bool)
    projection = [matrix @ np.linalg.inv(pose)[:3] for matrix, pose in zip(matrices, poses)]
    systems = np.stack((
        pixels0[:, 0, None]*projection[0][2] - projection[0][0],
        pixels0[:, 1, None]*projection[0][2] - projection[0][1],
        pixels1[:, 0, None]*projection[1][2] - projection[1][0],
        pixels1[:, 1, None]*projection[1][2] - projection[1][1],
    ), axis=1)
    _, _, vh = np.linalg.svd(systems)
    homogeneous = vh[:, -1]
    valid = np.isfinite(homogeneous).all(axis=1)
    valid &= np.abs(homogeneous[:, 3]) > np.finfo(np.float64).eps
    points = np.full((len(homogeneous), 3), np.nan)
    points[valid] = homogeneous[valid, :3] / homogeneous[valid, 3:4]
    valid &= np.isfinite(points).all(axis=1)
    return points, valid


def angles_degrees(points, poses):
    a, b = [points - pose[:3, 3] for pose in poses]
    # Independent acos form; the production code uses atan2(cross,dot).
    cosine = np.sum(a*b, axis=1) / (np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def conditioning(points):
    if not len(points):
        return {"point_count": 0, "singular_values_m": [], "numerical_rank": 0,
                "second_over_first": None, "third_over_first": None}
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    top = singular[0] if len(singular) else 0
    return {"point_count": len(points), "singular_values_m": singular.tolist(),
            "numerical_rank": int(np.linalg.matrix_rank(centered)),
            "second_over_first": float(singular[1]/top) if len(singular) > 1 and top > 0 else None,
            "third_over_first": float(singular[2]/top) if len(singular) > 2 and top > 0 else None,
            "interpretation": "diagnostic conditioning only; no planar/collinear acceptance gate"}


def verify_pair(features, matrices, poses, points, observations, audit):
    pairs, _, matching, margin = independent_mutual(features[0][1], features[1][1])
    require("independent_anchor_match_counts", matching == audit["matching"])
    require("independent_anchor_matched_count", len(pairs) == audit["matched_pair_count"])
    pixel0, pixel1 = features[0][0][pairs[:, 0]], features[1][0][pairs[:, 1]]
    errors_epi = epipolar(pixel0, pixel1, matrices[:2], poses[:2])
    epipolar_pass = np.max(errors_epi, axis=1) <= 2
    require("independent_epipolar_pass_count", int(epipolar_pass.sum()) == audit["epipolar_pass_count"])
    eligible = pairs[epipolar_pass]
    p0, p1 = pixel0[epipolar_pass], pixel1[epipolar_pass]
    xyz, finite = numpy_dlt(p0, p1, matrices[:2], poses[:2])
    reprojections = [project(xyz, poses[i], matrices[i]) for i in (0, 1)]
    positive = finite & (reprojections[0][1] > 0) & (reprojections[1][1] > 0)
    angles = angles_degrees(xyz, poses[:2])
    angled = positive & (angles >= 1)
    errors = np.column_stack([np.linalg.norm(reprojections[i][0] - pixels, axis=1)
                              for i, pixels in enumerate((p0, p1))])
    accepted = angled & (errors <= 2).all(axis=1)
    for name, value in (("finite_dlt_count", finite.sum()), ("positive_depth_count", positive.sum()),
                        ("triangulation_angle_pass_count", angled.sum()),
                        ("reprojection_pass_count", accepted.sum()), ("landmark_count", accepted.sum())):
        require("independent_triangulation_gate_counts", int(value) == audit[name], name)
    accepted_pairs = eligible[accepted]
    close("independent_accepted_feature_ids", accepted_pairs,
          np.asarray(audit["accepted_anchor_keypoint_indices"]).reshape(-1, 2), 0)
    close("independent_numpy_dlt_world_points", points, xyz[accepted], 1e-8)
    close("independent_triangulation_angles", audit["accepted_triangulation_angles_degrees"],
          angles[accepted], 2e-8)
    close("independent_pair_reprojection_errors",
          np.asarray(audit["accepted_reprojection_errors_pixels"]).reshape(-1, 2), errors[accepted], 1e-8)
    for i in (0, 1):
        close("anchor_landmark_row_ids", observations[i]["point_indices"], np.arange(len(points)), 0)
        close("anchor_saved_pixels_match_actual_rgb_features", observations[i]["pixels"],
              features[i][0][accepted_pairs[:, i]], 0)
    expected_status = "available" if len(points) else "unavailable"
    require("pair_failure_semantics", audit["status"] == expected_status
            and (audit["reason"] is None if len(points) else isinstance(audit["reason"], str)))
    if len(points):
        saved_epipolar = epipolar(observations[0]["pixels"], observations[1]["pixels"], matrices[:2], poses[:2])
        saved_angles = angles_degrees(points, poses[:2])
        saved_checks = [project(points, poses[i], matrices[i]) for i in (0, 1)]
        saved_errors = np.column_stack([np.linalg.norm(saved_checks[i][0] - observations[i]["pixels"], axis=1)
                                       for i in (0, 1)])
        require("retained_landmarks_positive_camera_z", all(np.all(v[1] > 0) for v in saved_checks))
        require("retained_pair_epipolar_gate", np.all(saved_epipolar <= 2))
        require("retained_pair_angle_gate", np.all(saved_angles >= 1))
        require("retained_pair_reprojection_gate", np.all(saved_errors <= 2))
        extremes = {"maximum_epipolar_error_pixels": float(saved_epipolar.max()),
                    "minimum_triangulation_angle_degrees": float(saved_angles.min()),
                    "maximum_reprojection_error_pixels": float(saved_errors.max()),
                    "minimum_camera_z_m": min(float(v[1].min()) for v in saved_checks)}
    else:
        extremes = None
    return accepted_pairs, {"matched_count": len(pairs), "epipolar_pass_count": len(eligible),
                            "landmark_count": len(points), "ratio_margins": margin,
                            "retained_geometry_extremes": extremes,
                            "conditioning": conditioning(points), "status": audit["status"],
                            "reason": audit["reason"]}


def independent_landmark_matches(features, anchor_pairs, target):
    proposals, per_anchor, margins = [], [], []
    for first in (0, 1):
        pairs, distances, counts, margin = independent_mutual(
            features[first][1][anchor_pairs[:, first]], features[target][1],
        )
        per_anchor.append(counts)
        margins.append(margin)
        proposals += [(float(distance), int(point), int(pixel), first)
                      for (point, pixel), distance in zip(pairs, distances)]
    unique = {}
    for item in sorted(proposals):
        unique.setdefault((item[1], item[2]), item)
    chosen, used_points, used_pixels = [], set(), set()
    duplicates = [0, 0]
    for value in sorted(unique.values()):
        _, point, pixel, anchor = value
        if point in used_points:
            duplicates[0] += 1
        elif pixel in used_pixels:
            duplicates[1] += 1
        else:
            chosen.append((point, pixel, anchor))
            used_points.add(point)
            used_pixels.add(pixel)
    chosen.sort()
    point_indices = np.array([v[0] for v in chosen], dtype=np.int64)
    pixel_indices = np.array([v[1] for v in chosen], dtype=np.int64)
    counts = {"anchor_matching": per_anchor, "raw_candidate_count": len(proposals),
              "duplicate_pair_count": len(proposals) - len(unique),
              "duplicate_point_rejection_count": duplicates[0],
              "duplicate_target_rejection_count": duplicates[1],
              "candidate_correspondence_count": len(chosen)}
    return point_indices, pixel_indices, counts, margins


def corroborate_pnp(points, pixels, matrix, view_index):
    """Shared-library corroboration, distinct from independent projection checks."""
    result = {"status": "unavailable", "reason": None, "ransac_inlier_count": 0,
              "validated_inlier_count": 0, "refinement_performed": False,
              "pose": None, "inlier_indices": np.empty(0, dtype=np.int64)}
    if len(points) < 12:
        result["reason"] = "insufficient_landmark_matches"
        return result
    objects = np.ascontiguousarray(points, dtype=np.float64)
    image_points = np.ascontiguousarray(pixels, dtype=np.float64)
    cv2.setRNGSeed(260071 + view_index)
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            objects, image_points, matrix, None, iterationsCount=1000,
            reprojectionError=2.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error:
        result["reason"] = "pnp_ransac_error"
        return result
    if not ok or inliers is None:
        result["reason"] = "pnp_ransac_failed"
        return result
    inliers = np.unique(inliers.ravel())
    result["ransac_inlier_count"] = len(inliers)
    if len(inliers) < 12:
        result["reason"] = "insufficient_ransac_inliers"
        return result
    try:
        rvec, tvec = cv2.solvePnPRefineLM(
            objects[inliers], image_points[inliers], matrix, None, rvec, tvec,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-8),
        )
        result["refinement_performed"] = True
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            result["reason"] = "nonfinite_refined_pose"
            return result
        camera_from_world = np.eye(4)
        camera_from_world[:3, :3] = cv2.Rodrigues(rvec)[0]
        camera_from_world[:3, 3] = tvec.ravel()
        candidate = np.linalg.inv(camera_from_world)
    except cv2.error:
        result["reason"] = "pnp_refinement_error"
        return result
    projected, depth = project(objects[inliers], candidate, matrix)
    error = np.linalg.norm(projected - image_points[inliers], axis=1)
    accepted = inliers[(depth > 0) & np.isfinite(error) & (error <= 2)]
    result["validated_inlier_count"] = len(accepted)
    if len(accepted) < 12:
        result["reason"] = "insufficient_validated_inliers"
        return result
    result.update(status="estimated", pose=candidate, inlier_indices=accepted)
    return result


def verify_extra_views(features, anchor_pairs, matrices, poses, points, observations, audit):
    results = []
    for i in (2, 3):
        entry, observation = audit["views"][i], observations[i]
        point_ids, feature_ids, matching, margins = independent_landmark_matches(features, anchor_pairs, i)
        require("independent_extra_view_match_counts", matching == entry["matching"])
        require("independent_pnp_candidate_count", len(point_ids) == entry["candidate_correspondence_count"])
        if len(point_ids) >= 12:
            close("independent_pnp_object_singular_values", entry["object_singular_values"],
                  conditioning(points[point_ids])["singular_values_m"], 1e-10)
        replay = corroborate_pnp(points[point_ids], features[i][0][feature_ids], matrices[i], i)
        for field in ("status", "reason", "ransac_inlier_count", "validated_inlier_count", "refinement_performed"):
            require("opencv_pnp_replay_" + field, replay[field] == entry[field], str(i))
        require("saved_observation_count", len(observation["point_indices"]) == entry["observation_count"]
                == audit["output"]["observation_counts"][i])
        if poses[i] is None:
            require("unavailable_pose_has_no_depth_fit_observations", entry["status"] == "unavailable"
                    and entry["reason"] is not None and observation["pixels"].shape == (0, 2)
                    and observation["point_indices"].shape == (0,)
                    and entry["accepted_point_indices"] == []
                    and entry["accepted_target_keypoint_indices"] == []
                    and entry["reprojection_errors_pixels"] == []
                    and replay["pose"] is None)
            extra = {"minimum_camera_z_m": None, "maximum_reprojection_error_pixels": None,
                     "final_inlier_conditioning": conditioning(np.empty((0, 3)))}
        else:
            rigid(poses[i], "additional_sparse_pose")
            require("successful_pose_minimum_final_support", entry["status"] == "estimated"
                    and entry["reason"] is None and len(observation["point_indices"]) >= 12)
            close("opencv_pnp_replay_pose", poses[i], replay["pose"], 1e-8)
            selected = replay["inlier_indices"]
            close("opencv_pnp_replay_final_point_ids", observation["point_indices"], point_ids[selected], 0)
            close("opencv_pnp_replay_final_feature_ids", entry["accepted_target_keypoint_indices"], feature_ids[selected], 0)
            close("saved_final_point_ids", observation["point_indices"], entry["accepted_point_indices"], 0)
            close("saved_final_pixels_match_actual_rgb_features", observation["pixels"],
                  features[i][0][entry["accepted_target_keypoint_indices"]], 0)
            xyz = points[observation["point_indices"]]
            projected, camera_z = project(xyz, poses[i], matrices[i])
            residual = np.linalg.norm(projected - observation["pixels"], axis=1)
            require("final_inlier_positive_depth", np.isfinite(camera_z).all() and np.all(camera_z > 0))
            require("final_inlier_reprojection_gate", np.isfinite(residual).all() and np.all(residual <= 2))
            close("final_inlier_reprojection_error_audit", residual, entry["reprojection_errors_pixels"], 1e-9)
            require("final_inlier_count_is_actual_observation_count", len(residual) == entry["validated_inlier_count"])
            extra = {"minimum_camera_z_m": float(camera_z.min()),
                     "maximum_reprojection_error_pixels": float(residual.max()),
                     "median_reprojection_error_pixels": float(np.median(residual)),
                     "final_inlier_conditioning": conditioning(xyz)}
        results.append({
            "view_index": i, "status": entry["status"], "reason": entry["reason"],
            "candidate_count": len(point_ids), "ransac_inlier_count": entry["ransac_inlier_count"],
            "final_inlier_count": entry["validated_inlier_count"],
            "candidate_conditioning": conditioning(points[point_ids]),
            "ratio_margins": margins, "opencv_pnp_replay_verified": True, **extra,
        })
    return results


def verify_scene(root, report, name):
    scene_dir = root / "scenes" / name
    scene = read_json(scene_dir / "scene.json")
    require("scene_report_binding", scene == report["scenes"][name] and scene["scene_id"] == name)
    digest(scene_dir / "scene.json")
    audit = read_json(scene_dir / "sparse_audit.json")
    require("sparse_json_binding", audit == scene["sparse_geometry"]["audit"])
    require("frozen_sparse_settings", audit["settings"] == EXPECTED_SETTINGS
            and report["protocol"]["sparse_geometry"] == EXPECTED_SETTINGS)
    require("actual_sparse_runtime_pinned", audit["runtime"]["opencv_version"] == "4.10.0"
            and audit["runtime"]["numpy_version"] == "2.2.6"
            and audit["runtime"]["pillow_version"] == "12.2.0"
            and audit["runtime"]["opencv_threads"] == 1
            and audit["runtime"]["opencl_enabled"] is False)
    require("sparse_noncertification", audit["metric_scale_verified"] is False
            and audit["physical_scale_verified"] is False and audit["length_unit"] == "meter")
    for item in scene["sparse_geometry"]["bundles"]:
        digest(scene_dir / item["file"], item)
    images, matrices, anchors, input_record = bind_sources(scene_dir, scene, report, audit)
    poses, observations = [], []
    with np.load(scene_dir / "sparse_geometry.npz", allow_pickle=False) as arrays:
        points = arrays["points_world"].copy()
        require("finite_sparse_point_array", points.dtype == np.float64
                and points.ndim == 2 and points.shape[1] == 3 and np.isfinite(points).all())
        require("landmark_count_binding", len(points) == audit["output"]["landmark_count"])
        for i in range(4):
            available = arrays[f"view_{i}_pose_available"]
            require("pose_availability_scalar", available.shape == () and available.dtype == bool)
            key = f"view_{i}_world_from_camera"
            require("unavailable_pose_array_absent", (key in arrays.files) == bool(available))
            pose = arrays[key].copy() if available else None
            poses.append(pose)
            if pose is not None:
                rigid(pose)
                close("sparse_pose_json_npz_binding", pose, audit["output"]["camera_poses"][i], 0)
            else:
                require("unavailable_pose_json_null", audit["output"]["camera_poses"][i] is None)
            ids = arrays[f"view_{i}_point_indices"].copy()
            pixels = arrays[f"view_{i}_pixels"].copy()
            require("finite_unique_sparse_observation_arrays", ids.dtype == np.int64 and ids.ndim == 1
                    and pixels.dtype == np.float64 and pixels.shape == (len(ids), 2)
                    and np.isfinite(pixels).all() and len(np.unique(ids)) == len(ids)
                    and np.all((ids >= 0) & (ids < len(points))))
            require("all_observation_count_bindings", len(ids) == audit["views"][i]["observation_count"]
                    == audit["output"]["observation_counts"][i])
            observations.append({"point_indices": ids, "pixels": pixels})
    close("saved_first_pose_is_identity", poses[0], np.eye(4), 0)
    close("saved_first_pair_is_measured_camera0_gauge", poses[:2], anchors, 1e-12)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(260071)
    features = []
    feature_evidence = []
    for i, rgb in enumerate(images):
        pixels, descriptors = canonical_sift(rgb)
        features.append((pixels, descriptors))
        require("actual_rgb_sift_feature_count", len(pixels) == audit["views"][i]["feature_count"])
        maximum_descriptor = float(np.max(np.abs(descriptors))) if descriptors.size else 0.0
        require("integer_histogram_sift_descriptor_arithmetic", np.isfinite(descriptors).all()
                and np.all(descriptors == np.floor(descriptors)) and np.all(descriptors >= 0)
                and 128 * (2 * maximum_descriptor) ** 2 < 2**53)
        feature_evidence.append({"view_index": i, "feature_count": len(pixels),
                                 "pixels_array_sha256": array_digest(pixels),
                                 "descriptors_array_sha256": array_digest(descriptors)})
    anchor_pairs, first_pair = verify_pair(features, matrices, poses, points, observations, audit["first_pair"])
    extra_views = verify_extra_views(features, anchor_pairs, matrices, poses, points, observations, audit)
    return {"scene_id": name, "input_binding": input_record, "features": feature_evidence,
            "first_pair": first_pair, "extra_views": extra_views, "passed": True,
            "sparse_npz_sha256": hashlib.sha256((scene_dir / "sparse_geometry.npz").read_bytes()).hexdigest()}


def find_root(path):
    path = Path(path)
    if (path / "scenes").is_dir() and (path / "report.json").is_file():
        return path
    candidates = [p.parent for p in path.rglob("report.json")
                  if (p.parent / "scenes").is_dir()
                  and read_json(p).get("protocol_version") == "mapanything-image-geometric-refinement-v1"]
    if len(candidates) != 1:
        raise ValueError(f"Expected one geometric summary artifact root, found {len(candidates)}")
    return candidates[0]


def self_test():
    """Only synthetic data; does not inspect a real benchmark or model output."""
    rng = np.random.default_rng(260071)
    pixels, descriptors_from_rgb = canonical_sift(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    require("synthetic_actual_sift_numeric_contract", len(pixels) > 0
            and np.isfinite(descriptors_from_rgb).all()
            and np.all(descriptors_from_rgb == np.floor(descriptors_from_rgb)))
    descriptors = rng.integers(0, 128, (64, 128)).astype(np.float32)
    target = np.concatenate((descriptors[::-1], rng.integers(0, 128, (17, 128)).astype(np.float32)))
    pairs, _, counts, _ = independent_mutual(descriptors, target)
    close("synthetic_numpy_match_ids", pairs, np.column_stack((np.arange(64), np.arange(63, -1, -1))), 0)
    require("synthetic_numpy_match_count", counts["reciprocal_match_count"] == 64)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    native = matcher.knnMatch(descriptors, target, k=2)
    numpy_neighbours, _ = independent_two_neighbours(descriptors, target)
    for i, match in enumerate(native):
        if match[0].distance < 0.75*match[1].distance:
            require("synthetic_opencv_distance_crosscheck", numpy_neighbours[i][0] == match[0].trainIdx)
            close("synthetic_opencv_distance_crosscheck", numpy_neighbours[i][1], match[0].distance, 0)
    matrix = np.array([[500, 0, 320], [0, 510, 240], [0, 0, 1]], dtype=float)
    poses = [np.eye(4), np.eye(4)]
    poses[1][:3, 3] = [.6, .02, .01]
    points = rng.uniform([-1, -.6, 3], [1, .6, 6], (48, 3))
    pixels = [project(points, pose, matrix)[0] for pose in poses]
    result, finite = numpy_dlt(*pixels, [matrix, matrix], poses)
    require("synthetic_dlt_finite", finite.all())
    close("synthetic_dlt_recovery", result, points, 1e-12)
    close("synthetic_epipolar_zero", epipolar(*pixels, [matrix, matrix], poses),
          np.zeros((48, 2)), 1e-12)
    replay = corroborate_pnp(points, pixels[1], matrix, 2)
    require("synthetic_pnp_available", replay["status"] == "estimated")
    close("synthetic_pnp_recovery", replay["pose"], poses[1], 1e-8)
    quaternion = np.array([.2, -.1, .3, .9])
    close("synthetic_quaternion_rotation", quaternion_rotation(quaternion).T
          @ quaternion_rotation(quaternion), np.eye(3), 1e-14)
    return {"passed": True, "synthetic_only": True, "checks": CHECKS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    result = {"passed": False, "scenes": {}, "checks": CHECKS}
    try:
        versions = {key: version(key) for key in EXPECTED_VERSIONS}
        require("pinned_auditor_runtime", versions == EXPECTED_VERSIONS)
        if args.self_test:
            result.update(self_test())
        else:
            if args.root is None:
                parser.error("--root is required without --self-test")
            root = find_root(args.root)
            report = read_json(root / "report.json")
            result.update(artifact_root=str(root), artifact_report=digest(root / "report.json"),
                          provenance=report["provenance"])
            require("complete_successful_fixed_inventory", report["passed"] is True
                    and set(report["scenes"]) == set(SCENES))
            require("expected_frozen_source_and_run", report["provenance"]["source_commit"] == EXPECTED_SOURCE_COMMIT
                    and report["provenance"]["github_run_url"] == EXPECTED_RUN
                    and report["provenance"]["python_package_sha256"] == EXPECTED_PACKAGE_SHA256
                    and report["provenance"]["working_tree_dirty"] is False)
            require("protocol_self_hash", hashlib.sha256(canonical(report["protocol"]).encode()).hexdigest()
                    == report["protocol_sha256"] == EXPECTED_PROTOCOL_SHA256)
            for scene in SCENES:
                print(f"Independently verifying sparse RGB geometry: {scene}", flush=True)
                result["scenes"][scene] = verify_scene(root, report, scene)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            result["scope_counts"] = {
                "scenes": 3, "rgb_images": 12, "first_pair_input_poses": 6,
                "feature_sets_recomputed": 12,
                "triangulated_landmarks": sum(v["first_pair"]["landmark_count"] for v in result["scenes"].values()),
                "additional_view_pose_estimates_checked": 6,
                "additional_views_available": sum(v["status"] == "estimated" for s in result["scenes"].values() for v in s["extra_views"]),
                "additional_views_unavailable": sum(v["status"] == "unavailable" for s in result["scenes"].values() for v in s["extra_views"]),
                "first_pair_reciprocal_matches": sum(v["first_pair"]["matched_count"] for v in result["scenes"].values()),
                "first_pair_epipolar_eligible_matches": sum(v["first_pair"]["epipolar_pass_count"] for v in result["scenes"].values()),
                "additional_view_candidate_correspondences": sum(v["candidate_count"] for s in result["scenes"].values() for v in s["extra_views"]),
                "additional_view_final_observations": sum(v["final_inlier_count"] for s in result["scenes"].values() for v in s["extra_views"]),
            }
            agreement_fields = (
                "independent_rgb_time_pose", "independent_anchor_normalization",
                "independent_numpy_dlt_world_points", "independent_triangulation_angles",
                "independent_pair_reprojection_errors", "opencv_pnp_replay_pose",
                "final_inlier_reprojection_error_audit",
                "anchor_saved_pixels_match_actual_rgb_features",
                "saved_final_pixels_match_actual_rgb_features",
            )
            result["maximum_numeric_discrepancies"] = {
                field: CHECKS.get(field, {}).get("maximum_absolute_difference")
                for field in agreement_fields
            }
            result["passed"] = True
        require("no_project_modules_imported", not any(
            name == "printforge" or name.startswith("printforge.") for name in sys.modules
        ))
        result["versions"] = versions
    except Exception as exc:
        result.update(passed=False, failure={"type": type(exc).__name__, "message": str(exc)})
        traceback.print_exc()
    result.update(elapsed_seconds=perf_counter()-started, files=FILES,
                  interpolation_diagnostics=INTERPOLATION,
                  auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  project_modules_imported=False,
                  method_differences={
                      "feature_extraction": "Original retained RGB decoded anew and canonical SIFT regenerated with the pinned OpenCV implementation.",
                      "descriptor_matching": "Independent NumPy float64 squared L2 sums; square roots rounded to DMatch float32 precision; no OpenCV matcher used for the real artifact.",
                      "triangulation": "Independent NumPy batched SVD DLT versus producer cv2.triangulatePoints, across every epipolar-eligible first-pair correspondence.",
                      "camera_transform": "Independent full homogeneous inverse versus producer rigid-transpose inverse.",
                      "triangulation_angle": "Independent acos of normalized ray dot product versus producer atan2(cross magnitude, dot product).",
                      "pose_input_interpolation": "Independent NumPy quaternion normalization/matrix algebra, preserving the declared near-parallel normalized-linear branch and separately reporting exact-SLERP difference.",
                      "additional_pose": "Independent rigidity/positive-Z/reprojection/observation-ID checks plus separately labelled same-OpenCV seeded EPNP RANSAC and LM corroboration; not a second independent PnP solver.",
                  },
                  limitations=[
                      "First-pair poses are reference-derived simulated measurements, not independent physical measurements.",
                      "SIFT extraction and PnP/LM replay use the same pinned OpenCV implementation; independent checks use NumPy geometry and descriptor distances.",
                      "Sparse reprojection, matching and fitting support are not independent dense geometry acceptance.",
                      "Collinearity and planarity singular values are reported diagnostically, without post-result threshold tuning.",
                  ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "output": str(args.output),
                      "scope_counts": result.get("scope_counts"), "failure": result.get("failure")},
                     allow_nan=False), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
