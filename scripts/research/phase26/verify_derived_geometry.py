#!/usr/bin/env python3
"""Independent NumPy verification of retained Phase 2.6 geometry artifacts.

No project imports, production helpers, reference depth fitting, feature
extraction, model inference, or benchmark execution. Sparse RGB geometry is
treated as a separately audited input; this script verifies its downstream
binding, every dense transformation, and every depth-calibration observation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

SCENES = ("cabinet", "structure_texture_far", "nostructure_texture_far")
FAMILIES = ("baseline", "native_metric")
STAGES = ("learned", "pinhole_output_k", "pinhole_input_k",
          "hard_pair", "sparse_pose", "sparse_depth")
SOURCE_CASES = {"baseline": "known_k_518_4v", "native_metric": "pose_metric_518_4v"}
FIELDS = ("depth", "confidence", "pointmap", "world_from_camera", "valid_mask", "intrinsics")
PROVENANCE_KEYS = ("source_commit", "checkout_commit", "python_package_sha256",
                   "github_run_url", "working_tree_dirty")
MEASUREMENT_SOURCE = "tum_mocap_rgb_time_simulated_measurement"
MIN_SUPPORT = 12
MIN_AXIS_SPAN = 0.1
NUMERIC_ATOL = 5e-11
NUMERIC_RTOL = 2e-12


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_json(path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"nonfinite JSON constant {value!r} in {path}")

    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=unique_keys, parse_constant=invalid_constant)


def file_digest(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as stream:
        while data := stream.read(4 * 1024 * 1024):
            digest.update(data)
            size += len(data)
    return {"bytes": size, "sha256": digest.hexdigest()}


def compact(value, limit=500):
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


class Verification:
    def __init__(self, root):
        self.root = Path(root)
        self.counts = Counter()
        self.failures = []
        self.maxima = {}
        self.hashed_files = {}

    def require(self, condition, label, *, actual=None, expected=None, category="integrity"):
        self.counts[category] += 1
        if not bool(condition):
            self.failures.append({"check": label, "category": category,
                                  "actual": compact(actual), "expected": compact(expected)})
            return False
        return True

    def equal(self, actual, expected, label, *, category="integrity"):
        return self.require(actual == expected, label, actual=actual, expected=expected,
                            category=category)

    def same_json(self, actual, expected, label):
        return self.equal(canonical(actual), canonical(expected), label, category="json_binding")

    def numbers(self, actual, expected, label, *, category="numeric", exact=False,
                atol=NUMERIC_ATOL, rtol=NUMERIC_RTOL):
        a, b = np.asarray(actual), np.asarray(expected)
        if not self.equal(a.shape, b.shape, label + "/shape", category=category):
            return None
        if a.dtype.kind not in "biuf" or b.dtype.kind not in "biuf":
            self.require(False, label + "/numeric_type", actual=(str(a.dtype), str(b.dtype)),
                         expected="real numeric arrays", category=category)
            return None
        finite = np.isfinite(a) & np.isfinite(b)
        same_availability = (np.array_equal(np.isnan(a), np.isnan(b))
                             and np.array_equal(np.isposinf(a), np.isposinf(b))
                             and np.array_equal(np.isneginf(a), np.isneginf(b)))
        self.require(same_availability, label + "/nonfinite_pattern", category=category)
        error = float(np.max(np.abs(a[finite].astype(np.float64)
                                   - b[finite].astype(np.float64)))) if finite.any() else 0.0
        self.maxima[category] = max(error, self.maxima.get(category, 0.0))
        if exact:
            okay = np.array_equal(a, b, equal_nan=True)
        else:
            okay = np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True)
        self.require(okay, label + "/values", actual={"maximum_absolute_error": error},
                     expected={"exact": exact, "atol": 0.0 if exact else atol,
                               "rtol": 0.0 if exact else rtol}, category=category)
        return error

    def bundle(self, path, declaration, label, *, renamed=False):
        path = Path(path)
        key = str(path.resolve())
        if key not in self.hashed_files:
            self.hashed_files[key] = file_digest(path)
        actual = self.hashed_files[key]
        if not renamed:
            self.equal(declaration["file"], path.name, label + "/filename", category="byte_hash")
        self.equal(actual["bytes"], declaration["bytes"], label + "/bytes", category="byte_hash")
        self.equal(actual["sha256"], declaration["sha256"], label + "/sha256",
                   category="byte_hash")
        return dict(actual)

    def exception(self, label, exc):
        self.failures.append({"check": label, "category": "exception",
                              "type": type(exc).__name__, "message": str(exc),
                              "traceback": traceback.format_exc(limit=6)})


def camera_matrix(record):
    return np.array([[record["fx"], 0., record["cx"]],
                     [0., record["fy"], record["cy"]], [0., 0., 1.]], dtype=np.float64)


def camera_record(matrix, width, height):
    return {"fx": float(matrix[0, 0]), "fy": float(matrix[1, 1]),
            "cx": float(matrix[0, 2]), "cy": float(matrix[1, 2]),
            "width": int(width), "height": int(height), "model": "PINHOLE", "distortion": []}


def relative_pose(origin, target):
    """Use the declared retained-rotation transpose convention, without an SVD."""
    origin, target = np.asarray(origin, dtype=np.float64), np.asarray(target, dtype=np.float64)
    result = np.eye(4)
    result[:3, :3] = origin[:3, :3].T @ target[:3, :3]
    result[:3, 3] = origin[:3, :3].T @ (target[:3, 3] - origin[:3, 3])
    return result


def pinhole_world(depth, matrix, pose):
    """Independent full inverse-K homogeneous-ray implementation."""
    depth = np.asarray(depth, dtype=np.float64)
    yy, xx = np.indices(depth.shape, dtype=np.float64)
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    rays = np.einsum("ij,hwj->hwi", np.linalg.inv(matrix), pixels)
    local = rays * depth[..., None]
    world = np.einsum("ij,hwj->hwi", pose[:3, :3], local) + pose[:3, 3]
    usable = np.isfinite(depth) & (depth > 0)
    world[~usable] = np.nan
    return world


def check_pose(verifier, pose, label):
    value = np.asarray(pose, dtype=np.float64)
    verifier.equal(value.shape, (4, 4), label + "/shape")
    if value.shape != (4, 4):
        return
    verifier.require(np.isfinite(value).all(), label + "/finite")
    verifier.numbers(value[3], [0, 0, 0, 1], label + "/homogeneous",
                     category="pose_rigidity", atol=1e-6, rtol=0)
    verifier.numbers(value[:3, :3].T @ value[:3, :3], np.eye(3),
                     label + "/orthogonal", category="pose_rigidity", atol=1e-6, rtol=0)
    verifier.numbers(np.linalg.det(value[:3, :3]), 1., label + "/proper",
                     category="pose_rigidity", atol=1e-6, rtol=0)


def load_npz(path, expected_keys=None):
    with np.load(path, allow_pickle=False) as archive:
        if expected_keys is not None and set(archive.files) != set(expected_keys):
            raise ValueError(f"{path}: unexpected NPZ keys {sorted(archive.files)}")
        return {key: archive[key].copy() for key in archive.files}


def dense_views(arrays):
    return [{field: arrays[f"view_{i}_{field}"] for field in FIELDS} for i in range(4)]


def source_views(raw, family, supplied_baseline):
    """Recompute the family source using saved model arrays, never derived arrays."""
    origin = np.asarray(raw[0]["world_from_camera"], dtype=np.float64)
    length = float(np.linalg.norm(np.asarray(raw[1]["world_from_camera"], dtype=np.float64)[:3, 3]
                                  - origin[:3, 3]))
    if family == "baseline" and (not math.isfinite(length) or length < 1e-6):
        raise ValueError("raw predicted pair has no usable baseline")
    factor = supplied_baseline / length if family == "baseline" else 1.
    views = []
    for view in raw:
        copied = {field: np.array(value, copy=True, dtype=(
            bool if field == "valid_mask" else np.float64))
                  for field, value in view.items()}
        if family == "baseline":
            copied["depth"] *= factor
            copied["pointmap"] = ((copied["pointmap"] - origin[:3, 3]) * factor
                                  + origin[:3, 3])
            copied["world_from_camera"][:3, 3] = (
                (copied["world_from_camera"][:3, 3] - origin[:3, 3]) * factor
                + origin[:3, 3])
        views.append(copied)
    return views, factor, length


def support_statistics(supports):
    if not supports:
        return None
    ratios = np.array([value["ratio"] for value in supports])
    logs = np.array([value["log_ratio"] for value in supports])
    median = float(np.median(logs))
    return {"mean_ratio": float(np.mean(ratios)), "median_ratio": float(np.median(ratios)),
            "mean_log_ratio": float(np.mean(logs)), "median_log_ratio": median,
            "log_ratio_standard_deviation": float(np.std(logs)),
            "log_ratio_median_absolute_deviation": float(np.median(np.abs(logs - median))),
            "minimum_ratio": float(np.min(ratios)), "maximum_ratio": float(np.max(ratios))}


def expected_calibration(depth, mask, original, processed, pose, points, indices, pixels):
    """Independently enumerate ALL candidates, including every rejected observation."""
    supports, rejected = [], []
    original_k, processed_k = camera_matrix(original), camera_matrix(processed)
    # Exact identity is an algebraic invariant, not a rounded K @ inverse(K).
    # Preserving it matters when a zero-weight bilinear corner is still required.
    mapping = (np.eye(3) if np.array_equal(processed_k, original_k)
               else processed_k @ np.linalg.inv(original_k))
    for point_id, original_pixel in zip(indices, pixels, strict=True):
        item = {"point_index": int(point_id), "original_pixel": original_pixel.tolist()}
        if pose is None:
            rejected.append({**item, "reason": "sparse_pose_unavailable"})
            continue
        x, y = original_pixel
        if not (0 <= x < original["width"] and 0 <= y < original["height"]):
            rejected.append({**item, "reason": "outside_original_image"})
            continue
        homogeneous = mapping @ np.r_[original_pixel, 1.]
        mapped = homogeneous[:2] / homogeneous[2]
        item["processed_pixel"] = mapped.tolist()
        x, y = mapped
        if not (0 <= x < processed["width"] - 1 and 0 <= y < processed["height"] - 1):
            rejected.append({**item, "reason": "outside_complete_bilinear_footprint"})
            continue
        target_z = float(pose[:3, :3].T[2] @ (points[point_id] - pose[:3, 3]))
        if target_z <= 0:
            rejected.append({**item, "reason": "nonpositive_triangulated_camera_z"})
            continue
        ix, iy = int(math.floor(x)), int(math.floor(y))
        corners_xy = np.array([[ix, iy], [ix + 1, iy], [ix, iy + 1], [ix + 1, iy + 1]])
        corner_depths = depth[corners_xy[:, 1], corners_xy[:, 0]]
        corner_valid = mask[corners_xy[:, 1], corners_xy[:, 0]]
        if not (np.isfinite(corner_depths).all() and (corner_depths > 0).all()
                and corner_valid.all()):
            rejected.append({**item, "reason": "invalid_bilinear_corner"})
            continue
        weights = np.outer([1 - (y - iy), y - iy], [1 - (x - ix), x - ix]).reshape(-1)
        predicted = float(np.sum(weights * corner_depths))
        ratio = target_z / predicted
        supports.append({
            **item, "predicted_depth_m": predicted, "triangulated_camera_z_m": target_z,
            "ratio": ratio, "log_ratio": math.log(ratio),
            "bilinear_corner_pixels": corners_xy.tolist(),
            "bilinear_corner_depths_m": corner_depths.tolist(),
            "bilinear_weights": weights.tolist(),
        })
    bbox = None
    if supports:
        xy = np.array([value["processed_pixel"] for value in supports])
        lower, upper = np.min(xy, axis=0), np.max(xy, axis=0)
        denominators = [processed["width"], processed["height"]]
        bbox = {"minimum_pixel": lower.tolist(), "maximum_pixel": upper.tolist(),
                "axis_span_fraction": ((upper - lower) / denominators).tolist(),
                "fraction_denominator": denominators}
    statistics = support_statistics(supports)
    factor = 1.
    if pose is None:
        status = "unchanged_pose_unavailable"
    elif len(supports) < MIN_SUPPORT:
        status = "unchanged_insufficient_support"
    elif min(bbox["axis_span_fraction"]) < MIN_AXIS_SPAN:
        status = "unchanged_insufficient_coverage"
    else:
        status = "calibrated"
        factor = math.exp(statistics["median_log_ratio"])
    return {"candidate_count": len(indices), "support_count": len(supports), "bbox": bbox,
            "statistics": statistics, "supports": supports, "rejected_supports": rejected,
            "status": status, "scale_factor": factor}


def compare_records(verifier, actual, expected, label):
    """Require schema and discrete decisions exactly, allowing float rounding only."""
    if isinstance(expected, dict):
        if not verifier.require(isinstance(actual, dict), label + "/mapping"):
            return
        verifier.equal(set(actual), set(expected), label + "/keys", category="support_schema")
        for key in expected.keys() & actual.keys():
            compare_records(verifier, actual[key], expected[key], label + "/" + key)
    elif isinstance(expected, list):
        if not verifier.require(isinstance(actual, list), label + "/list"):
            return
        if not verifier.equal(len(actual), len(expected), label + "/length"):
            return
        array = np.asarray(expected) if not any(isinstance(x, dict) for x in expected) else None
        if array is not None and array.dtype.kind in "biuf":
            exact = (array.dtype.kind in "biu"
                     or label.endswith("/original_pixel")
                     or label.endswith("/bilinear_corner_pixels"))
            verifier.numbers(actual, expected, label, category="calibration_support",
                             exact=exact)
        else:
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                compare_records(verifier, a, b, f"{label}/{i}")
    elif isinstance(expected, float):
        verifier.numbers(actual, expected, label, category="calibration_support")
    else:
        verifier.equal(actual, expected, label, category="support_decision")


def verify_scene_inputs(verifier, scene_dir, scene_name, scene):
    label = f"{scene_name}/inputs"
    verifier.equal(scene["scene_id"], scene_name, label + "/scene")
    manifest = scene["dataset_manifest"]
    input_dir = scene_dir / "inputs"
    verifier.equal(scene.get("input_directory"), "inputs", label + "/directory")
    verifier.equal(set(item["file"] for item in scene["input_pose_bundles"]),
                   {"groundtruth.txt", "metric_inputs.json"}, label + "/pose_files")
    for declaration in scene["input_pose_bundles"]:
        verifier.bundle(input_dir / declaration["file"], declaration,
                        label + "/" + declaration["file"])
    record = load_json(input_dir / "metric_inputs.json")
    verifier.same_json(record, scene["metric_inputs"], label + "/record_embedded_copy")
    expected_flags = {
        "schema_version": "metric-pose-inputs-v1", "measurement_source": MEASUREMENT_SOURCE,
        "scene_id": scene_name, "frame_indices": [0, 1, 2, 3], "pose_view_indices": [0, 1],
        "camera_convention": "OpenCV cam2world", "pose_timestamp": "rgb", "length_unit": "meter",
        "reference_depth_decoded": False, "derived_from_reference_trajectory": True,
        "poses_are_independent_measurements": False,
    }
    for key, value in expected_flags.items():
        verifier.equal(record.get(key), value, label + "/record/" + key)
    manifest_sha = hashlib.sha256(canonical(manifest).encode()).hexdigest()
    verifier.equal(record["scene_manifest_sha256"], manifest_sha, label + "/manifest_sha")
    trajectory = file_digest(input_dir / "groundtruth.txt")
    for declaration in (record["source_file"], manifest["members"]["groundtruth.txt"]):
        verifier.equal(trajectory["sha256"], declaration["sha256"], label + "/trajectory_sha")
        verifier.equal(trajectory["bytes"], declaration["size_bytes"], label + "/trajectory_size")
    verifier.equal(len(record["views"]), 2, label + "/only_first_pair_recorded")
    anchors = []
    for i, view in enumerate(record["views"]):
        verifier.equal(view["view_index"], i, f"{label}/pose{i}/view_index")
        verifier.equal(view["frame_index"], i, f"{label}/pose{i}/frame_index")
        verifier.equal(view["rgb_timestamp"], manifest["frames"][i]["rgb_timestamp"],
                       f"{label}/pose{i}/rgb_timestamp")
        verifier.equal(view["depth_timestamp"], manifest["frames"][i]["depth_timestamp"],
                       f"{label}/pose{i}/depth_timestamp_diagnostic")
        pose = np.asarray(view["world_from_camera"], dtype=np.float64)
        check_pose(verifier, pose, f"{label}/pose{i}")
        anchors.append(pose)
    baseline = float(np.linalg.norm(anchors[1][:3, 3] - anchors[0][:3, 3]))
    verifier.numbers(record["baseline_m"], baseline, label + "/supplied_pair_length",
                     category="supplied_baseline")
    verifier.require(math.isfinite(baseline) and baseline > 1e-8, label + "/nonzero_baseline")
    supplied = [np.eye(4), relative_pose(anchors[0], anchors[1])]
    rgb_hashes = []
    expected_rgb_names = {f"rgb_{i}.png" for i in range(4)}
    verifier.equal(set(item["file"] for item in scene["input_rgb_bundles"]),
                   expected_rgb_names, label + "/rgb_files")
    by_filename = {item["file"]: item for item in scene["input_rgb_bundles"]}
    for i in range(4):
        digest = verifier.bundle(input_dir / f"rgb_{i}.png", by_filename[f"rgb_{i}.png"],
                                 f"{label}/rgb{i}")
        member = manifest["members"][manifest["frames"][i]["rgb_path"]]
        verifier.equal(digest["sha256"], member["sha256"], f"{label}/rgb{i}/manifest_sha")
        verifier.equal(digest["bytes"], member["size_bytes"], f"{label}/rgb{i}/manifest_size")
        rgb_hashes.append(digest["sha256"])
    original = camera_record(camera_matrix(manifest["camera"]),
                             manifest["camera"]["width"], manifest["camera"]["height"])
    verifier.equal((original["width"], original["height"]), (640, 480),
                   label + "/original_image_dimensions")
    return record, anchors, supplied, baseline, rgb_hashes, original


def verify_sparse_binding(verifier, scene_dir, scene_name, scene, anchors, normalized, original,
                          rgb_hashes):
    label = f"{scene_name}/sparse"
    declarations = scene["sparse_geometry"]["bundles"]
    verifier.equal(set(item["file"] for item in declarations),
                   {"sparse_geometry.npz", "sparse_audit.json"}, label + "/files")
    for declaration in declarations:
        verifier.bundle(scene_dir / declaration["file"], declaration,
                        label + "/" + declaration["file"])
    audit = load_json(scene_dir / "sparse_audit.json")
    verifier.same_json(audit, scene["sparse_geometry"]["audit"], label + "/embedded_copy")
    verifier.equal(audit["schema_version"], "rgb-sparse-geometry-v1", label + "/schema")
    verifier.equal(audit["length_unit"], "meter", label + "/units")
    verifier.equal(audit["world_frame"], "supplied camera 0", label + "/gauge")
    verifier.equal(audit["measurement_source"], MEASUREMENT_SOURCE, label + "/source")
    for key in ("reference_depth_or_xyz_used", "additional_view_pose_inputs",
                "metric_scale_verified", "physical_scale_verified"):
        verifier.require(audit[key] is False, label + "/" + key)
    verifier.same_json(audit["inputs"]["camera_intrinsics"], [original] * 4,
                       label + "/original_intrinsics")
    verifier.numbers(audit["inputs"]["anchor_poses"][:2], np.stack(anchors),
                     label + "/declared_anchors", category="input_pose_binding", exact=True)
    verifier.equal(audit["inputs"]["anchor_poses"][2:], [None, None], label + "/withheld_poses")
    verifier.equal([item["sha256"] for item in audit["inputs"]["images"]], rgb_hashes,
                   label + "/rgb_hash_order")
    verifier.numbers(audit["normalized_anchor_poses"], np.stack(normalized),
                     label + "/anchor_gauge", category="sparse_pose_binding")
    arrays = load_npz(scene_dir / "sparse_geometry.npz")
    expected_keys = {"points_world"}
    points = arrays["points_world"]
    verifier.require(points.ndim == 2 and points.shape[1] == 3, label + "/points_shape")
    verifier.require(np.isfinite(points).all(), label + "/finite_landmarks")
    verifier.equal(audit["output"]["landmark_count"], len(points), label + "/landmark_count")
    poses, observations = [], []
    for i in range(4):
        view_label = f"{label}/view{i}"
        names = {f"view_{i}_pose_available", f"view_{i}_point_indices", f"view_{i}_pixels"}
        expected_keys |= names
        available_array = arrays[f"view_{i}_pose_available"]
        verifier.equal((available_array.shape, available_array.dtype.kind), ((), "b"),
                       view_label + "/availability_type")
        available = bool(available_array.item())
        pose = None
        if available:
            expected_keys.add(f"view_{i}_world_from_camera")
            pose = np.asarray(arrays[f"view_{i}_world_from_camera"], dtype=np.float64)
            check_pose(verifier, pose, view_label + "/pose")
            verifier.numbers(audit["output"]["camera_poses"][i], pose,
                             view_label + "/pose_json_binding", exact=True,
                             category="sparse_pose_binding")
        else:
            verifier.require(audit["output"]["camera_poses"][i] is None,
                             view_label + "/explicit_unavailable")
        ids, pixels = arrays[f"view_{i}_point_indices"], arrays[f"view_{i}_pixels"]
        verifier.require(ids.ndim == 1 and ids.dtype.kind in "iu", view_label + "/integer_ids")
        verifier.equal(pixels.shape, (len(ids), 2), view_label + "/pixel_shape")
        verifier.require(np.isfinite(pixels).all(), view_label + "/finite_pixels")
        verifier.require(((ids >= 0) & (ids < len(points))).all(), view_label + "/id_range")
        verifier.equal(len(np.unique(ids)), len(ids), view_label + "/unique_landmark_ids")
        verifier.equal(audit["output"]["observation_counts"][i], len(ids),
                       view_label + "/observation_count")
        verifier.equal(audit["views"][i]["observation_count"], len(ids),
                       view_label + "/view_observation_count")
        if i < 2:
            verifier.require(available, view_label + "/anchor_available")
            verifier.numbers(pose, normalized[i], view_label + "/hard_anchor",
                             category="sparse_pose_binding")
            verifier.numbers(ids, np.arange(len(points)), view_label + "/all_accepted_landmarks",
                             exact=True, category="sparse_observation_binding")
            verifier.equal(audit["views"][i]["status"], "supplied_anchor",
                           view_label + "/anchor_status")
        elif available:
            verifier.equal(audit["views"][i]["status"], "estimated", view_label + "/pose_status")
            verifier.require(len(ids) >= 12, view_label + "/minimum_validated_inliers")
            verifier.equal(audit["views"][i]["validated_inlier_count"], len(ids),
                           view_label + "/validated_count")
            verifier.numbers(audit["views"][i]["accepted_point_indices"], ids,
                             view_label + "/final_inlier_binding", exact=True,
                             category="sparse_observation_binding")
        else:
            verifier.equal(len(ids), 0, view_label + "/no_failed_pose_observations")
            verifier.equal(audit["views"][i]["status"], "unavailable", view_label + "/pose_status")
            verifier.require(bool(audit["views"][i]["reason"]), view_label + "/explicit_reason")
        poses.append(pose)
        observations.append((ids.astype(np.int64), pixels.astype(np.float64)))
    verifier.equal(set(arrays), expected_keys, label + "/npz_keys")
    return {"audit": audit, "poses": poses, "points": points, "observations": observations}


def verify_calibration(verifier, label, recorded, source, original, processed, sparse, image_ids):
    verifier.equal(recorded["minimum_support"], MIN_SUPPORT, label + "/fixed_minimum_support")
    verifier.equal(recorded["minimum_axis_span_fraction"], MIN_AXIS_SPAN,
                   label + "/fixed_axis_span")
    verifier.equal(recorded["estimator"],
                   "exp(median(log(triangulated_camera_z / sampled_predicted_camera_z)))",
                   label + "/estimator")
    for key in ("reference_depth_or_xyz_fit", "silent_clamping",
                "fitting_support_is_independent_acceptance", "metric_scale_verified",
                "physical_scale_verified"):
        verifier.require(recorded[key] is False, label + "/" + key)
    verifier.require(recorded["sparse_input_binding"]["verified"] is True,
                     label + "/declared_input_binding_verified")
    verifier.same_json(recorded["sparse_geometry_audit"], sparse["audit"],
                       label + "/sparse_input_evidence")
    verifier.equal(len(recorded["views"]), 4, label + "/view_count")
    computed, factors = [], []
    for i, (view, camera, pose, observation) in enumerate(zip(
        source, processed, sparse["poses"], sparse["observations"], strict=True,
    )):
        view_label = f"{label}/view{i}"
        actual = recorded["views"][i]
        verifier.equal(actual["view_index"], i, view_label + "/index")
        verifier.equal(actual["image_id"], image_ids[i], view_label + "/identity")
        verifier.same_json(actual["original_intrinsics"], original, view_label + "/original_k")
        verifier.same_json(actual["processed_intrinsics"], camera, view_label + "/processed_k")
        if pose is None:
            verifier.require(actual["sparse_world_from_camera"] is None,
                             view_label + "/no_predicted_pose_substitution")
        else:
            verifier.numbers(actual["sparse_world_from_camera"], pose,
                             view_label + "/pose", exact=True, category="calibration_pose")
        expected = expected_calibration(
            view["depth"], view["valid_mask"], original, camera, pose, sparse["points"],
            observation[0], observation[1],
        )
        compare_records(verifier, {key: actual[key] for key in expected}, expected, view_label)
        computed.append({"view_index": i, "status": expected["status"],
                         "candidate_count": expected["candidate_count"],
                         "support_count": expected["support_count"],
                         "rejected_count": len(expected["rejected_supports"]),
                         "bbox": expected["bbox"], "scale_factor": expected["scale_factor"]})
        factors.append(expected["scale_factor"])
    return factors, computed


def verify_metadata(verifier, label, actual, source_metadata, family, stage, factor,
                    predicted_baseline, supplied_baseline, source_views_value, expected_poses,
                    expected_cameras, depth_factors, image_ids, sparse, scale_audit):
    mutable = {"metric_scale_source", "metric_scale_verified", "physical_scale_verified",
               "metric_scale_calibration", "geometry_refinement"}
    for key in source_metadata.keys() - mutable:
        verifier.same_json(actual.get(key), source_metadata[key], label + "/preserved/" + key)
    verifier.require(actual.get("metric_scale_verified") is False, label + "/unverified_metric")
    verifier.require(actual.get("physical_scale_verified", False) is False,
                     label + "/unverified_physical")
    if family == "baseline":
        verifier.equal(actual["metric_scale_source"], "externally supplied camera-baseline length",
                       label + "/baseline_scale_source")
        calibration = actual["metric_scale_calibration"]
        for key, value in (("scale_factor", factor), ("supplied_baseline_m", supplied_baseline),
                           ("predicted_baseline_m", predicted_baseline)):
            verifier.numbers(calibration[key], value, label + "/baseline/" + key,
                             category="baseline_calibration")
        verifier.equal(calibration["image_ids"], image_ids[:2], label + "/baseline/image_ids")
        verifier.equal(calibration["anchor_image_id"], image_ids[0], label + "/baseline/anchor")
        verifier.equal(calibration["measurement_source"], MEASUREMENT_SOURCE,
                       label + "/baseline/source")
        for key in ("depth_or_pointmap_used_for_scale_estimation", "fitted_rotation_or_translation",
                    "metric_scale_verified", "physical_scale_verified"):
            verifier.require(calibration[key] is False, label + "/baseline/" + key)
    else:
        verifier.equal(actual.get("metric_scale_calibration"),
                       source_metadata.get("metric_scale_calibration"),
                       label + "/no_added_baseline_fit")
        verifier.equal(actual.get("metric_scale_source"),
                       source_metadata.get("metric_scale_source"),
                       label + "/native_scale_source")
    if stage == "learned":
        verifier.equal(actual.get("geometry_refinement"),
                       source_metadata.get("geometry_refinement"),
                       label + "/no_hidden_learned_refinement")
        return
    refinement = actual["geometry_refinement"]
    verifier.equal(refinement["operation"], stage, label + "/operation")
    verifier.equal(refinement["depth_convention"], "camera_z", label + "/camera_z")
    for key in ("camera_centres_scaled_by_depth_factors", "reference_depth_or_xyz_fit",
                "metric_scale_verified", "physical_scale_verified"):
        verifier.require(refinement[key] is False, label + "/" + key)
    for key in ("source_learned_pointmap_replaced", "confidence_and_masks_preserved"):
        verifier.require(refinement[key] is True, label + "/" + key)
    verifier.equal(refinement["previous_refinement"], None, label + "/single_source_operation")
    provenance = refinement["provenance"]
    verifier.equal(provenance["family"], family, label + "/family")
    verifier.equal(provenance["source_image_ids"], image_ids, label + "/source_image_ids")
    verifier.require(provenance["reference_depth_or_xyz_used"] is False,
                     label + "/no_reference_geometry")
    verifier.require(provenance["reference_derived_simulated_input"] is True,
                     label + "/reference_derived_pose_label")
    if stage in ("sparse_pose", "sparse_depth"):
        verifier.equal(provenance["supplied_pose_view_indices"], [0, 1],
                       label + "/supplied_pose_indices")
        verifier.equal(provenance["image_estimated_pose_view_indices"],
                       [i for i in (2, 3) if sparse["poses"][i] is not None],
                       label + "/estimated_indices")
        verifier.equal(provenance["retained_predicted_pose_view_indices"],
                       [i for i in (2, 3) if sparse["poses"][i] is None],
                       label + "/fallback_indices")
        verifier.equal(provenance["pose_fallback"],
                       "retain source relative pose in supplied camera 0 gauge",
                       label + "/explicit_fallback_policy")
    if stage == "sparse_depth":
        verifier.same_json(provenance["image_geometry_depth_calibration"], scale_audit,
                           label + "/actual_calibration_evidence")
    verifier.equal(len(refinement["views"]), 4, label + "/view_count")
    for i, (view, pose, camera, applied) in enumerate(zip(
        source_views_value, expected_poses, expected_cameras, depth_factors, strict=True,
    )):
        record = refinement["views"][i]
        sub = f"{label}/view{i}"
        verifier.equal(record["image_id"], image_ids[i], sub + "/identity")
        verifier.equal(record["view_index"], i, sub + "/index")
        verifier.numbers(record["source_world_from_camera"], view["world_from_camera"],
                         sub + "/source_pose", category="metadata_geometry")
        verifier.numbers(record["world_from_camera"], pose, sub + "/output_pose",
                         category="metadata_geometry")
        verifier.same_json(record["camera_intrinsics"], camera, sub + "/output_k")
        verifier.numbers(record["depth_scale_factor"], applied, sub + "/depth_factor",
                         category="metadata_geometry")
        positive = np.isfinite(view["depth"]) & (view["depth"] > 0)
        verifier.equal(record["positive_finite_depth_count"], int(positive.sum()),
                       sub + "/positive_depth_count")


def verify_family(
    verifier, scene_dir, scene_name, family, scene, report_provenance, inputs, sparse,
):
    record, anchors, normalized, supplied_baseline, rgb_hashes, original = inputs
    label = f"{scene_name}/{family}"
    source_case = scene["source_cases"][family]
    report_path = scene_dir / f"{family}_source_report.json"
    verifier.bundle(report_path, source_case["source_report_bundle"], label + "/source_report")
    source_report = load_json(report_path)
    verifier.same_json(source_case["output_views"], source_report["output_views"],
                       label + "/source_output_view_binding")
    verifier.same_json(source_case["bundles"], source_report["bundles"],
                       label + "/source_bundle_declaration_binding")
    verifier.equal(source_report["case"]["case_id"], SOURCE_CASES[family], label + "/source_case")
    verifier.equal(source_report["case"]["frame_indices"], [0, 1, 2, 3], label + "/four_frames")
    verifier.equal(source_report["scene_id"], scene_name, label + "/source_scene")
    verifier.require(source_report["passed"] is True, label + "/source_completed")
    verifier.same_json(source_report["dataset_manifest"], scene["dataset_manifest"],
                       label + "/source_manifest")
    for key in PROVENANCE_KEYS:
        verifier.equal(source_report["provenance"][key], report_provenance[key],
                       label + "/source_provenance/" + key)
    original_file = scene_dir / f"{family}_source_predictions.npz"
    retained_digest = verifier.bundle(original_file, source_case["retained_prediction_bundle"],
                                      label + "/retained_source_bytes")
    originals = {item["file"]: item for item in source_report["bundles"]}
    verifier.equal(set(originals), {"predictions.npz", "evaluation.npz"},
                   label + "/original_bundle_inventory")
    verifier.bundle(original_file, originals["predictions.npz"],
                    label + "/original_prediction_bytes", renamed=True)
    # Hash retained reference archives for preservation without loading their arrays.
    reference_file = scene_dir / f"{family}_source_evaluation.npz"
    verifier.bundle(reference_file, source_case["retained_evaluation_bundle"],
                    label + "/retained_reference_bytes")
    verifier.bundle(reference_file, originals["evaluation.npz"],
                    label + "/original_reference_bytes", renamed=True)
    expected_keys = {f"view_{i}_{field}" for i in range(4) for field in FIELDS}
    raw = dense_views(load_npz(original_file, expected_keys))
    metadata = source_report["model_metadata"]
    image_ids = [value["image_id"] for value in source_report["output_views"]]
    verifier.equal(len(image_ids), 4, label + "/four_image_ids")
    verifier.equal(len(set(image_ids)), 4, label + "/unique_image_ids")
    verifier.equal(metadata["input_order"], image_ids, label + "/input_order")
    verifier.equal(metadata["input_sha256"], rgb_hashes, label + "/input_bytes")
    verifier.equal([item["image_id"] for item in sparse["audit"]["inputs"]["images"]],
                   image_ids, label + "/sparse_image_order")
    verifier.numbers(metadata["input_intrinsics"], np.stack([camera_matrix(original)] * 4),
                     label + "/original_input_k", exact=True, category="camera_binding")
    processed_matrices = np.asarray(metadata["processed_input_intrinsics"], dtype=np.float64)
    verifier.equal(processed_matrices.shape, (4, 3, 3), label + "/processed_k_shape")
    processed = []
    for i, (view, saved_view) in enumerate(zip(raw, source_report["output_views"], strict=True)):
        view_label = f"{label}/source/view{i}"
        width, height = saved_view["width"], saved_view["height"]
        verifier.equal([width, height], [518, 392], view_label + "/fixed_processed_size")
        verifier.equal(view["depth"].shape, (height, width), view_label + "/depth_shape")
        verifier.equal(view["pointmap"].shape, (height, width, 3), view_label + "/pointmap_shape")
        verifier.equal(view["confidence"].shape, (height, width), view_label + "/confidence_shape")
        verifier.equal(view["valid_mask"].dtype.kind, "b", view_label + "/mask_type")
        verifier.equal(view["valid_mask"].shape, (height, width), view_label + "/mask_shape")
        verifier.numbers(view["world_from_camera"],
                         np.asarray(saved_view["world_from_camera"], dtype=np.float32),
                         view_label + "/serialized_pose", exact=True, category="source_binding")
        verifier.numbers(view["intrinsics"], camera_matrix(saved_view["intrinsics"]),
                         view_label + "/serialized_k", exact=True, category="source_binding")
        check_pose(verifier, view["world_from_camera"], view_label + "/pose")
        processed.append(camera_record(processed_matrices[i], width, height))
    source, baseline_factor, predicted_baseline = source_views(raw, family, supplied_baseline)
    calibrated_factors, calibration = verify_calibration(
        verifier, label + "/depth_calibration", scene["depth_calibration"][family],
        source, original, processed, sparse, image_ids,
    )
    hard_poses = [normalized[0], normalized[1]]
    hard_poses.extend(relative_pose(source[0]["world_from_camera"], source[i]["world_from_camera"])
                      for i in (2, 3))
    resolved = [estimate if estimate is not None else fallback
                for estimate, fallback in zip(sparse["poses"], hard_poses, strict=True)]
    result = {
        "original_prediction_sha256": retained_digest["sha256"],
        "original_prediction_bytes": retained_digest["bytes"],
        "image_ids": image_ids, "raw_predicted_baseline_m": predicted_baseline,
        "supplied_baseline_m": supplied_baseline, "family_scale_factor": baseline_factor,
        "depth_calibration": calibration,
        "sparse_pose_available": [pose is not None for pose in sparse["poses"]],
        "retained_prediction_pose_indices": [i for i in (2, 3) if sparse["poses"][i] is None],
        "stages": {},
    }
    for stage in STAGES:
        name = f"{family}_{stage}_518_4v"
        case_label = f"{scene_name}/{name}"
        failure_before = len(verifier.failures)
        case_dir = scene_dir / name
        case = load_json(case_dir / "case.json")
        verifier.same_json(case, scene["cases"][name], case_label + "/embedded_case")
        verifier.equal(case["scenario_id"], name, case_label + "/identity")
        verifier.equal(case["source_case_id"], SOURCE_CASES[family], case_label + "/source_case")
        verifier.equal(case["source_prediction_sha256"], retained_digest["sha256"],
                       case_label + "/source_bytes")
        verifier.bundle(case_dir / "predictions.npz", case["bundle"],
                        case_label + "/derived_bundle")
        derived = dense_views(load_npz(case_dir / "predictions.npz", expected_keys))
        verifier.equal([v["image_id"] for v in case["output_views"]], image_ids,
                       case_label + "/ordered_ids")
        if stage in ("learned", "pinhole_output_k", "pinhole_input_k"):
            poses = [view["world_from_camera"] for view in source]
        elif stage == "hard_pair":
            poses = hard_poses
        else:
            poses = resolved
        matrices = ([view["intrinsics"] for view in source]
                    if stage in ("learned", "pinhole_output_k") else processed_matrices)
        factors = calibrated_factors if stage == "sparse_depth" else [1.] * 4
        cameras = [camera_record(matrix, view["depth"].shape[1], view["depth"].shape[0])
                   for matrix, view in zip(matrices, source, strict=True)]
        view_results = []
        for i, (base, actual, pose, matrix, factor) in enumerate(zip(
            source, derived, poses, matrices, factors, strict=True,
        )):
            view_label = f"{case_label}/view{i}"
            expected_depth = base["depth"] * factor
            expected_points = (base["pointmap"] if stage == "learned"
                               else pinhole_world(expected_depth, matrix, pose))
            expected = {"depth": expected_depth, "pointmap": expected_points,
                        "intrinsics": matrix, "world_from_camera": pose,
                        "valid_mask": raw[i]["valid_mask"], "confidence": raw[i]["confidence"]}
            errors = {}
            for field in FIELDS:
                errors[field] = verifier.numbers(
                    actual[field], expected[field], view_label + "/" + field,
                    category="derived_" + field,
                    exact=(field in ("valid_mask", "confidence", "intrinsics")
                           or (family == "native_metric" and stage == "learned")),
                )
                expected_kind = "b" if field == "valid_mask" else "f"
                verifier.equal(actual[field].dtype.kind, expected_kind,
                               view_label + "/" + field + "/dtype_kind")
                if field != "valid_mask":
                    verifier.equal(actual[field].dtype.itemsize, 8,
                                   view_label + "/" + field + "/float64")
            verifier.numbers(case["output_views"][i]["world_from_camera"],
                             actual["world_from_camera"], view_label + "/pose_metadata",
                             exact=True, category="case_output_binding")
            verifier.same_json(case["output_views"][i]["intrinsics"], cameras[i],
                               view_label + "/k_metadata")
            valid = raw[i]["valid_mask"]
            verifier.require(np.isfinite(actual["depth"][valid]).all()
                             and (actual["depth"][valid] > 0).all()
                             and np.isfinite(actual["pointmap"][valid]).all(),
                             view_label + "/all_source_valid_observations_preserved")
            view_results.append({"view_index": i, "image_id": image_ids[i],
                                 "valid_count": int(valid.sum()),
                                 "maximum_absolute_errors": errors,
                                 "expected_depth_factor": factor})
        verify_metadata(
            verifier, case_label + "/metadata", case["metadata"], metadata, family, stage,
            baseline_factor, predicted_baseline, supplied_baseline, source, poses, cameras,
            factors, image_ids, sparse, scene["depth_calibration"][family],
        )
        result["stages"][stage] = {
            "verified": len(verifier.failures) == failure_before, "views": view_results,
            "bundle": case["bundle"],
        }
    return result


def locate_root(given):
    given = Path(given).resolve()
    if given.is_file():
        given = given.parent
    candidates = {given}
    candidates.update(path.parent for path in given.rglob("report.json"))
    matches = [path for path in candidates
               if (path / "scenes").is_dir() and (path / "report.json").is_file()]
    if len(matches) != 1:
        raise ValueError(
            f"expected one artifact report/scenes root beneath {given}, found {matches}"
        )
    return matches[0]


def verify_artifact(given, *, expected_source_commit=None, expected_run_id=None):
    started = perf_counter()
    root = locate_root(given)
    verifier = Verification(root)
    report = load_json(root / "report.json")
    result = {
        "schema_version": "independent-derived-geometry-verification-v1",
        "artifact_root": str(root), "script_sha256": file_digest(Path(__file__))["sha256"],
        "numpy_version": np.__version__, "production_helpers_imported": False,
        "reference_evaluation_arrays_loaded": False,
        "model_or_rgb_geometry_inference_executed": False,
        "scope": "6 original prediction archives and 36 derived four-view batches",
        "independent_formulations": [
            "supplied first-pair centre distance divided by raw predicted centre distance",
            "inverse-K homogeneous pinhole rays with retained camera-Z",
            "retained rotation transpose and camera-centre difference for relative poses",
            "full K_processed @ inverse(K_original) pixel mapping",
            "all sparse candidates, bilinear outer-product weights, all-four-corner validity",
            "12-support and 0.1-per-axis coverage gates; exp(median(log(target_z/predicted_z)))",
        ],
        "delegated_checks": [
            "RGB feature extraction, matching and triangulation/PnP provenance: sparse verifier",
            "sensor/reference evaluation metrics and residual energies: metrics verifier",
            "first-pair trajectory interpolation: sparse verifier; this script hashes its source "
            "bytes and verifies declared matrices, baseline and all downstream usage",
        ],
        "tolerances": {"atol": NUMERIC_ATOL, "rtol": NUMERIC_RTOL,
                       "mask_confidence_intrinsics_and_native_learned": "exact values",
                       "retained_original_npz": "exact SHA-256 and byte count"},
        "expected_source_commit": expected_source_commit, "expected_run_id": expected_run_id,
        "source_provenance": report.get("provenance"), "scenes": {},
    }
    verifier.require(report.get("passed") is True, "artifact/completed")
    verifier.equal(report.get("status"), "completed", "artifact/status")
    verifier.equal(report["protocol_version"], "mapanything-image-geometric-refinement-v1",
                   "artifact/protocol_version")
    verifier.equal(hashlib.sha256(canonical(report["protocol"]).encode()).hexdigest(),
                   report["protocol_sha256"], "artifact/protocol_sha256")
    protocol = report["protocol"]
    verifier.equal(protocol["scenes"], list(SCENES), "artifact/fixed_scenes")
    verifier.equal(protocol["families"], list(FAMILIES), "artifact/fixed_families")
    verifier.equal(protocol["stages"], list(STAGES), "artifact/fixed_stages")
    verifier.equal(protocol["view_count"], 4, "artifact/fixed_view_count")
    verifier.equal(protocol["selected_source_condition_count"], 6, "artifact/source_count")
    verifier.equal(protocol["depth_calibration"]["minimum_support"], MIN_SUPPORT,
                   "artifact/fixed_minimum_support")
    verifier.equal(protocol["depth_calibration"]["minimum_axis_span_fraction"], MIN_AXIS_SPAN,
                   "artifact/fixed_axis_span")
    verifier.require(report["metric_scale_verified"] is False, "artifact/unverified_metric_scale")
    verifier.require(report["physical_scale_verified"] is False,
                     "artifact/unverified_physical_scale")
    verifier.require(report["provenance"]["working_tree_dirty"] is False,
                     "artifact/clean_source_tree")
    if expected_source_commit is not None:
        verifier.equal(report["provenance"]["source_commit"], expected_source_commit,
                       "artifact/expected_source_commit")
    if expected_run_id is not None:
        run_url = report["provenance"]["github_run_url"]
        verifier.require(isinstance(run_url, str)
                         and run_url.rstrip("/").endswith("/actions/runs/" + str(expected_run_id)),
                         "artifact/expected_run", actual=run_url, expected=expected_run_id)
    verifier.equal(set(report["scenes"]), set(SCENES), "artifact/complete_scene_inventory")
    expected_cases = {f"{family}_{stage}_518_4v" for family in FAMILIES for stage in STAGES}
    for scene_name in SCENES:
        try:
            scene_dir = root / "scenes" / scene_name
            scene = load_json(scene_dir / "scene.json")
            verifier.same_json(scene, report["scenes"][scene_name],
                               f"{scene_name}/embedded_scene")
            verifier.equal(set(scene["cases"]), expected_cases,
                           f"{scene_name}/complete_stage_inventory")
            verifier.equal(set(scene["source_cases"]), set(FAMILIES),
                           f"{scene_name}/complete_source_inventory")
            verifier.equal(set(scene["depth_calibration"]), set(FAMILIES),
                           f"{scene_name}/complete_calibration_inventory")
            inputs = verify_scene_inputs(verifier, scene_dir, scene_name, scene)
            _, anchors, normalized, _, rgb_hashes, original = inputs
            sparse = verify_sparse_binding(verifier, scene_dir, scene_name, scene, anchors,
                                            normalized, original, rgb_hashes)
            verifier.same_json(sparse["audit"]["settings"], protocol["sparse_geometry"],
                               f"{scene_name}/sparse_frozen_settings")
            result["scenes"][scene_name] = {}
            for family in FAMILIES:
                try:
                    original_report = report["source_inventory"][
                        f"{scene_name}/{SOURCE_CASES[family]}"
                    ]["report_bundle"]
                    verifier.bundle(
                        scene_dir / f"{family}_source_report.json", original_report,
                        f"{scene_name}/{family}/original_source_report_bytes", renamed=True,
                    )
                    result["scenes"][scene_name][family] = verify_family(
                        verifier, scene_dir, scene_name, family, scene, report["provenance"],
                        inputs, sparse,
                    )
                except Exception as exc:
                    verifier.exception(f"{scene_name}/{family}", exc)
            verifier.require(scene["source_arrays_unchanged"] is True,
                             f"{scene_name}/producer_unchanged_claim")
        except Exception as exc:
            verifier.exception(scene_name, exc)
    families = [value for scene in result["scenes"].values() for value in scene.values()]
    batches = [value for family in families for value in family["stages"].values()]
    views = [value for batch in batches for value in batch["views"]]
    verifier.equal(len(families), 6, "verification/complete_six_source_families")
    verifier.equal(len(batches), 36, "verification/complete_36_derived_batches")
    verifier.equal(len(views), 144, "verification/complete_144_derived_views")
    verifier.require(not any(name == "printforge" or name.startswith("printforge.")
                             for name in sys.modules), "verification/no_project_imports")
    result.update({
        "verified": not verifier.failures,
        "complete_source_families": len(families),
        "complete_derived_batches": len(batches),
        "complete_derived_views": len(views),
        "check_count": sum(verifier.counts.values()),
        "check_counts_by_category": dict(sorted(verifier.counts.items())),
        "maximum_absolute_errors": dict(sorted(verifier.maxima.items())),
        "unique_files_hashed": len(verifier.hashed_files),
        "failures": verifier.failures, "elapsed_seconds": perf_counter() - started,
    })
    return result


def self_test():
    """Closed-form synthetic checks of the independent math and rejection branches."""
    outcomes = []

    def check(name, condition):
        outcomes.append({"name": name, "passed": bool(condition)})

    matrix = np.array([[2., 0., 1.], [0., 3., 1.], [0., 0., 1.]])
    pose = np.eye(4)
    pose[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    pose[:3, 3] = [10., 20., 30.]
    world = pinhole_world(np.full((3, 3), 2.), matrix, pose)
    check("camera-Z is not unit-ray distance",
          np.allclose(world[0, 0], [10. + 2. / 3., 19., 32.], atol=1e-13))
    check("principal point and camera-to-world direction",
          np.array_equal(world[1, 1], [10., 20., 32.]))
    invalid = np.array([[np.nan, 0.], [-1., 2.]])
    output = pinhole_world(invalid, matrix, pose)
    check("invalid camera-Z yields unavailable points", np.isnan(output[:1]).all()
          and np.isnan(output[1, 0]).all() and np.isfinite(output[1, 1]).all())
    other = pose.copy()
    other[:3, 3] += [0., 2., 0.]
    relative = relative_pose(pose, other)
    check("relative centre expressed in origin camera frame",
          np.allclose(relative[:3, 3], [2., 0., 0.], atol=1e-13))
    camera = camera_record(np.array([[20., 0., 16.], [0., 20., 12.], [0., 0., 1.]]), 32, 24)
    yy, xx = np.indices((24, 32))
    depth = 2. + xx * 0.1 + yy * 0.2
    mask = np.ones(depth.shape, dtype=bool)
    pixels = np.array([[x, y] for y in (3.2, 8.1, 14.4, 18.3) for x in (3.3, 10.2, 19.1, 27.2)])
    target_depths = 3. * (2. + pixels[:, 0] * 0.1 + pixels[:, 1] * 0.2)
    rays = np.column_stack(((pixels[:, 0] - 16.) / 20.,
                            (pixels[:, 1] - 12.) / 20., np.ones(len(pixels))))
    points = rays * target_depths[:, None]
    ids = np.arange(len(points), dtype=np.int64)
    computed = expected_calibration(depth, mask, camera, camera, np.eye(4), points, ids, pixels)
    check("bilinear plane and median log scale",
          computed["status"] == "calibrated" and computed["support_count"] == 16
          and abs(computed["scale_factor"] - 3.) < 1e-13)
    check("all bilinear weights sum to one",
          all(abs(sum(item["bilinear_weights"]) - 1.) < 1e-13 for item in computed["supports"]))
    weak = expected_calibration(depth, mask, camera, camera, np.eye(4),
                                points, ids[:11], pixels[:11])
    check("minimum support is twelve", weak["status"] == "unchanged_insufficient_support"
          and weak["scale_factor"] == 1.)
    unavailable = expected_calibration(depth, mask, camera, camera, None, points, ids, pixels)
    check("missing pose never uses a dense-source fallback",
          unavailable["status"] == "unchanged_pose_unavailable"
          and unavailable["scale_factor"] == 1. and not unavailable["supports"]
          and len(unavailable["rejected_supports"]) == len(ids))
    narrow_pixels = pixels.copy()
    narrow_pixels[:, 0] = 15. + np.arange(len(pixels)) * 0.01
    narrow = expected_calibration(depth, mask, camera, camera, np.eye(4),
                                  points, ids, narrow_pixels)
    check("coverage must span both axes",
          narrow["status"] == "unchanged_insufficient_coverage"
          and narrow["scale_factor"] == 1.)
    bad_mask = mask.copy()
    bad_mask[6, 6] = False
    strict = expected_calibration(depth, bad_mask, camera, camera, np.eye(4),
                                  points[:1], np.array([0]), np.array([[5., 5.]]))
    check("zero-weight bilinear corner must still be valid",
          strict["support_count"] == 0
          and strict["rejected_supports"][0]["reason"] == "invalid_bilinear_corner")
    return {"schema_version": "independent-derived-geometry-self-test-v1",
            "passed": all(item["passed"] for item in outcomes), "checks": outcomes,
            "numpy_version": np.__version__, "production_helpers_imported": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Extracted geometric artifact root or its parent")
    parser.add_argument("--output", type=Path, required=True, help="Independent JSON report")
    parser.add_argument("--expected-source-commit")
    parser.add_argument("--expected-run-id")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.self_test:
            result = self_test()
            success = result["passed"]
        else:
            if args.root is None:
                parser.error("--root is required unless --self-test is specified")
            result = verify_artifact(
                args.root, expected_source_commit=args.expected_source_commit,
                expected_run_id=args.expected_run_id,
            )
            success = result["verified"]
    except Exception as exc:
        result = {"verified": False, "failure": {"type": type(exc).__name__, "message": str(exc),
                  "traceback": traceback.format_exc(limit=8)}}
        success = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {key: result[key] for key in ("passed", "verified", "complete_source_families",
               "complete_derived_batches", "complete_derived_views", "check_count",
               "unique_files_hashed", "elapsed_seconds") if key in result}
    if "failures" in result:
        summary["failure_count"] = len(result["failures"])
        summary["first_failures"] = result["failures"][:4]
    if "failure" in result:
        summary["failure"] = result["failure"]
    print(json.dumps({"output": str(args.output), **summary}, indent=2, allow_nan=False))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
