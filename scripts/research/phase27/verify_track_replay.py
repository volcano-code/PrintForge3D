#!/usr/bin/env python3
"""Corroborate Phase 2.7 RGB features, all-pair matches and fit-only PnP.

No printforge helpers are imported. This intentionally shares pinned OpenCV
SIFT, matching and PnP with the producer, so it is corroboration, not an
independent solver. No sensor arrays or later reference poses are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from importlib.metadata import version
from io import BytesIO
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

SCENES = ("cabinet", "structure_texture_far", "nostructure_texture_far")
RUNTIME = {"numpy": "2.2.6", "opencv-python-headless": "4.10.0.84", "Pillow": "12.2.0"}
SETTINGS = {
    "maximum_features": 4000, "sift_octave_layers": 3, "sift_contrast_threshold": 0.04,
    "sift_edge_threshold": 10.0, "sift_sigma": 1.6, "sift_enable_precise_upscale": True,
    "ratio_threshold": 0.75, "random_seed": 270071, "minimum_pose_inliers": 12,
    "ransac_iterations": 1000, "maximum_reprojection_error_pixels": 2.0,
    "ransac_confidence": 0.999, "refinement_max_iterations": 30,
    "refinement_epsilon": 1e-8, "opencv_threads": 1,
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    def reject(value):
        raise ValueError("Nonfinite JSON: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


class Audit:
    def __init__(self):
        self.checks, self.bindings = {}, []
        self.context = "initialization"

    def equal(self, category, actual, expected, context):
        self.context = context
        row = self.checks.setdefault(category, {"count": 0, "max_difference": 0.0,
                                                "tolerance": 0.0})
        if actual != expected:
            raise AssertionError(context + ": exact mismatch")
        row["count"] += 1

    def array(self, category, actual, expected, context, tolerance=0.0):
        self.context = context
        first, second = np.asarray(actual), np.asarray(expected)
        if first.shape != second.shape:
            raise AssertionError(context + ": array shape mismatch")
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            raise AssertionError(context + ": nonfinite array")
        error = float(np.max(np.abs(first - second))) if first.size else 0.0
        row = self.checks.setdefault(category, {"count": 0, "max_difference": 0.0,
                                                "tolerance": tolerance})
        if row["tolerance"] != tolerance:
            raise AssertionError("Mixed replay tolerances")
        row["count"] += 1
        row["max_difference"] = max(row["max_difference"], error)
        if error > tolerance:
            raise AssertionError(f"{context}: discrepancy {error} exceeds {tolerance}")

    def bundle(self, directory, spec, context):
        path = directory / spec["file"]
        self.equal("bundle.bytes", path.stat().st_size, spec["bytes"], context)
        self.equal("bundle.sha256", sha(path), spec["sha256"], context)
        self.bindings.append({"context": context, "file": str(path),
                              "bytes": spec["bytes"], "sha256": spec["sha256"]})
        return path


def features(rgb):
    sift = cv2.SIFT_create(
        nfeatures=4000, nOctaveLayers=3, contrastThreshold=0.04, edgeThreshold=10.0,
        sigma=1.6, enable_precise_upscale=True,
    )
    keys, descriptions = sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
    if descriptions is None or not keys:
        return np.empty((0, 2), np.float64), np.empty((0, 128), np.float32)
    ordered = sorted(range(len(keys)), key=lambda i: (
        -keys[i].response, keys[i].pt[1], keys[i].pt[0], keys[i].size,
        keys[i].angle, keys[i].octave, keys[i].class_id, i,
    ))[:4000]
    return np.asarray([keys[i].pt for i in ordered], dtype=np.float64), np.ascontiguousarray(
        descriptions[ordered], dtype=np.float32,
    )


def pair_matches(first, second):
    counts = {"first_descriptor_count": len(first), "second_descriptor_count": len(second),
              "forward_ratio_pass_count": 0, "reverse_ratio_pass_count": 0,
              "reciprocal_match_count": 0}
    if min(len(first), len(second)) < 2:
        return [], [], counts
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def directional(source, target):
        result = {}
        for neighbours in matcher.knnMatch(source, target, k=2):
            if len(neighbours) == 2:
                best, other = sorted(neighbours, key=lambda item: (item.distance, item.trainIdx))
                if best.distance < 0.75 * other.distance:
                    result[int(best.queryIdx)] = (int(best.trainIdx), float(best.distance))
        return result

    forward, reverse = directional(first, second), directional(second, first)
    pairs = [(i, j, distance) for i, (j, distance) in sorted(forward.items())
             if j in reverse and reverse[j][0] == i]
    counts.update(forward_ratio_pass_count=len(forward), reverse_ratio_pass_count=len(reverse),
                  reciprocal_match_count=len(pairs))
    return [[i, j] for i, j, _ in pairs], [distance for _, _, distance in pairs], counts


def projection(points, pose, matrix):
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    homogeneous = local @ matrix.T
    good = np.isfinite(homogeneous).all(axis=1) & (local[:, 2] > 0)
    pixels = np.full((len(points), 2), np.nan, np.float64)
    pixels[good] = homogeneous[good, :2] / homogeneous[good, 2:3]
    return pixels, local[:, 2]


def pose_replay(points, point_ids, pixels, target_ids, matrix, view):
    """Replay only the fit partition, with a fresh per-view RNG seed."""
    record = {"status": "unavailable", "reason": None, "random_seed": 270071 + view,
              "candidate_correspondence_count": len(point_ids), "ransac_inlier_count": 0,
              "validated_inlier_count": 0, "refinement_performed": False,
              "accepted_point_indices": [], "accepted_target_keypoint_indices": [],
              "reprojection_errors_pixels": []}
    if len(point_ids) < 12:
        record["reason"] = "insufficient_landmark_matches"
        return None, record
    objects = np.ascontiguousarray(points[point_ids], dtype=np.float64)
    measured = np.ascontiguousarray(pixels, dtype=np.float64)
    record["object_singular_values"] = np.linalg.svd(
        objects - objects.mean(axis=0), compute_uv=False,
    ).tolist()
    cv2.setRNGSeed(270071 + view)
    try:
        good, rotation, translation, inliers = cv2.solvePnPRansac(
            objects, measured, matrix, None, iterationsCount=1000, reprojectionError=2.0,
            confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error:
        record["reason"] = "pnp_ransac_error"
        return None, record
    if not good or inliers is None:
        record["reason"] = "pnp_ransac_failed"
        return None, record
    inliers = np.unique(np.asarray(inliers, dtype=np.int64).reshape(-1))
    if np.any((inliers < 0) | (inliers >= len(objects))):
        raise AssertionError("Replay PnP returned invalid inlier indices")
    record["ransac_inlier_count"] = len(inliers)
    if len(inliers) < 12:
        record["reason"] = "insufficient_ransac_inliers"
        return None, record
    try:
        rotation, translation = cv2.solvePnPRefineLM(
            objects[inliers], measured[inliers], matrix, None, rotation, translation,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-8),
        )
        record["refinement_performed"] = True
        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            record["reason"] = "nonfinite_refined_pose"
            return None, record
        camera_rotation = cv2.Rodrigues(rotation)[0]
        pose = np.eye(4)
        pose[:3, :3] = camera_rotation.T
        pose[:3, 3] = -camera_rotation.T @ translation.reshape(3)
        if (not np.isfinite(pose).all()
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), rtol=0, atol=1e-6)
                or abs(np.linalg.det(pose[:3, :3]) - 1) > 1e-6):
            record["reason"] = "invalid_refined_pose"
            return None, record
    except cv2.error:
        record["reason"] = "pnp_refinement_error"
        return None, record
    predicted, z = projection(objects[inliers], pose, matrix)
    errors = np.linalg.norm(predicted - measured[inliers], axis=1)
    keep = (z > 0) & np.isfinite(errors) & (errors <= 2.0)
    selected = inliers[keep]
    record["validated_inlier_count"] = len(selected)
    if len(selected) < 12:
        record["reason"] = "insufficient_validated_inliers"
        return None, record
    record.update(status="estimated", accepted_point_indices=point_ids[selected].tolist(),
                  accepted_target_keypoint_indices=target_ids[selected].tolist(),
                  reprojection_errors_pixels=errors[keep].tolist())
    return pose, record


def scene_replay(root, name, summary, audit):
    scene_dir = root / "scenes" / name
    scene = summary["scenes"][name]
    retained = scene["track_geometry"]["audit"]
    for spec in scene["track_geometry"]["bundles"]:
        audit.bundle(scene_dir, spec, name + "/" + spec["file"])
    audit.equal("audit.json_binding", read_json(scene_dir / "track_audit.json"), retained, name)
    for key, expected in SETTINGS.items():
        audit.equal("frozen.settings", retained["settings"][key], expected, name + "/" + key)
    for key, expected in (("reference_depth_or_xyz_used", False),
                          ("additional_view_pose_inputs", False), ("length_unit", "meter")):
        audit.equal("input.budget", retained[key], expected, name + "/" + key)
    original = []
    for family in ("baseline", "native_metric"):
        spec = scene["source_cases"][family]["source_report_bundle"]
        source = read_json(audit.bundle(scene_dir, spec, name + "/" + family + "/source"))
        # Some provenance objects also contain timing/job-specific fields.
        for key in ("source_commit", "checkout_commit", "python_package_sha256",
                    "github_run_url", "working_tree_dirty"):
            audit.equal("source.provenance", source["provenance"][key],
                        summary["provenance"][key], name + "/" + key)
        original.append(source)
    with np.load(scene_dir / "track_geometry.npz", allow_pickle=False) as bundle:
        arrays = {key: bundle[key].copy() for key in bundle.files}
    pixels, descriptors = [], []
    inputs = retained["inputs"]["images"]
    audit.equal("input.count", len(inputs), 4, name)
    camera = scene["dataset_manifest"]["camera"]
    expected_k = {key: camera[key] for key in ("fx", "fy", "cx", "cy", "width", "height")}
    expected_k.update(model="PINHOLE", distortion=[])
    for i in range(4):
        path = scene_dir / "inputs" / f"rgb_{i}.png"
        audit.bundle(path.parent, scene["input_rgb_bundles"][i], name + f"/rgb{i}")
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        for source in original:
            audit.equal("rgb.inference_bytes", digest,
                        source["model_metadata"]["input_sha256"][i], name + f"/rgb{i}")
            audit.equal("rgb.inference_identity", inputs[i]["image_id"],
                        source["output_views"][i]["image_id"], name + f"/rgb{i}")
        audit.equal("rgb.audit_bytes", [digest, len(payload)],
                    [inputs[i]["sha256"], inputs[i]["size_bytes"]], name + f"/rgb{i}")
        audit.equal("rgb.input_k", retained["inputs"]["camera_intrinsics"][i], expected_k, name)
        with Image.open(BytesIO(payload)) as image:
            audit.equal("rgb.exif", image.getexif().get(274, 1), 1, name + f"/rgb{i}")
            audit.equal("rgb.shape", list(image.size), [camera["width"], camera["height"]], name)
            rgb = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        positions, description = features(rgb)
        feature = retained["features"][i]
        audit.equal("features.count", feature["feature_count"], len(positions), name + f"/view{i}")
        audit.array("features.pixels", positions,
                    np.asarray(feature["pixels"], dtype=float).reshape(-1, 2), name + f"/view{i}")
        pixels.append(positions)
        descriptors.append(description)
    audit.equal("matching.pair_count", len(retained["pair_matches"]), 6, name)
    pair_counts = []
    for (a, b), record in zip(combinations(range(4), 2), retained["pair_matches"], strict=True):
        pairs, distances, counts = pair_matches(descriptors[a], descriptors[b])
        audit.equal("matching.pair_identity", record["view_indices"], [a, b], name)
        audit.equal("matching.indices", record["matches"], pairs, name + f"/{a}-{b}")
        audit.array("matching.distances", distances, record["distances"], name + f"/{a}-{b}")
        for key, value in counts.items():
            audit.equal("matching.counts", record[key], value, name + f"/{a}-{b}/{key}")
        pair_counts.append({"views": [a, b], **counts})
    tracks = retained["accepted_tracks"]
    points, fit = arrays["points_world"], arrays["fit_mask"]
    audit.equal("landmarks.count", len(tracks), len(points), name)
    audit.equal("partition.boolean_shape", [str(fit.dtype), list(fit.shape)],
                ["bool", [len(points)]], name)
    split_entries = []
    for i, track in enumerate(tracks):
        nodes = dict(track["nodes"])
        payload = {"schema": "printforge-track-split-v1",
                   "anchor_image_ids": [item["image_id"] for item in inputs[:2]],
                   "anchor_image_sha256": [item["sha256"] for item in inputs[:2]],
                   "anchor_keypoint_indices": [nodes[0], nodes[1]]}
        digest = hashlib.sha256(canonical(payload)).hexdigest()
        role = "validation" if int(digest[:8], 16) % 3 == 0 else "fit"
        audit.equal("partition.membership", bool(fit[i]), role == "fit", name + f"/{i}")
        split_entries.append({"point_index": i, "payload": payload, "sha256": digest, "role": role})
    audit.equal("partition.entries", split_entries, retained["partition"]["entries"], name)
    audit.equal("partition.digest", hashlib.sha256(canonical(split_entries)).hexdigest(),
                retained["partition"]["sha256"], name)
    outputs = []
    for i in range(4):
        view = retained["views"][i]
        ids, targets = [], []
        for point, track in enumerate(tracks):
            nodes = dict(track["nodes"])
            if i in nodes:
                ids.append(point)
                targets.append(nodes[i])
        ids, targets = np.asarray(ids, np.int64), np.asarray(targets, np.int64)
        observations = pixels[i][targets]
        audit.array("observation.ids", ids, arrays[f"view_{i}_point_indices"], name + f"/{i}")
        audit.array("observation.pixels", observations, arrays[f"view_{i}_pixels"], name + f"/{i}")
        audit.equal("observation.json_ids", ids.tolist(), view["observation_point_indices"], name)
        audit.equal("observation.target_ids", targets.tolist(),
                    view["observation_keypoint_indices"], name)
        train = fit[ids]
        audit.equal("partition.fit_candidates", ids[train].tolist(),
                    view["fit_candidate_point_indices"], name + f"/{i}")
        audit.equal("partition.validation_candidates", ids[~train].tolist(),
                    view["validation_point_indices"], name + f"/{i}")
        if i < 2:
            audit.equal("pose.anchor_status", view["status"], "supplied_anchor", name)
            continue
        k = retained["inputs"]["camera_intrinsics"][i]
        matrix = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]])
        pose, result = pose_replay(
            points, ids[train], observations[train], targets[train], matrix, i,
        )
        for key, value in result.items():
            if key == "object_singular_values":
                audit.array("pose.object_singular_values_m", value, view[key], name, 1e-12)
            elif key == "reprojection_errors_pixels":
                audit.array("pose.reprojection_pixels", value, view[key], name, 1e-8)
            else:
                audit.equal("pose.discrete_outputs", value, view[key], name + f"/{i}/{key}")
        audit.equal("pose.available", pose is not None, bool(arrays[f"view_{i}_pose_available"]),
                    name)
        if pose is not None:
            target = arrays[f"view_{i}_world_from_camera"]
            audit.array("pose.rotation_matrix", pose[:3, :3], target[:3, :3], name, 1e-10)
            audit.array("pose.translation_m", pose[:3, 3], target[:3, 3], name, 1e-10)
            audit.array("pose.homogeneous", pose[3], target[3], name)
        outputs.append({"view_index": i, "fit_count": int(train.sum()),
                        "validation_count": int((~train).sum()), **result})
    return {"feature_counts": [len(value) for value in pixels], "pair_counts": pair_counts,
            "landmark_count": len(points), "fit_count": int(fit.sum()),
            "validation_count": int((~fit).sum()), "pose_replays": outputs}


def self_test():
    rng = np.random.default_rng(270071)
    rgb = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)
    pixels, descriptions = features(rgb)
    twice, second = features(rgb)
    if (len(pixels) < 2 or not np.array_equal(pixels, twice)
            or not np.array_equal(descriptions, second)):
        raise AssertionError("SIFT reproducibility self-test")
    matches, distances, _ = pair_matches(descriptions, second)
    if (len(matches) < 2 or any(i != j for i, j in matches)
            or any(distance != 0 for distance in distances)):
        raise AssertionError("Reciprocal match self-test")
    points = rng.uniform(-0.5, 0.5, size=(80, 3))
    points[:, 2] += 3
    pose = np.eye(4)
    pose[:3, :3] = cv2.Rodrigues(np.array([0.03, -0.02, 0.01]))[0]
    pose[:3, 3] = [.1, -.05, .02]
    k = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1.]])
    observed, _ = projection(points, pose, k)
    observed[-8:] += [40, -30]
    estimated, result = pose_replay(points, np.arange(80), observed, np.arange(80), k, 2)
    if (estimated is None or np.max(np.abs(estimated - pose)) > 1e-8
            or result["validated_inlier_count"] != 72):
        raise AssertionError("Robust pose replay self-test")
    empty, result = pose_replay(points, np.arange(5), observed[:5], np.arange(5), k, 3)
    if empty is not None or result["reason"] != "insufficient_landmark_matches":
        raise AssertionError("Unavailable pose self-test")
    return {"passed": True, "feature_count": len(pixels), "reciprocal_count": len(matches),
            "robust_final_inliers": 72}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--expected-source-commit")
    parser.add_argument("--expected-run-id")
    parser.add_argument("--expected-protocol-sha256")
    args = parser.parse_args(argv)
    if not args.self_test and (args.root is None or args.output is None):
        parser.error("--root and --output are required for artifact corroboration")
    actual_runtime = {key: version(key) for key in RUNTIME}
    if actual_runtime != RUNTIME:
        raise RuntimeError(f"Replay requires the pinned runtime: {actual_runtime}")
    prior_threads, prior_opencl = cv2.getNumThreads(), cv2.ocl.useOpenCL()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    started, audit = perf_counter(), Audit()
    result = {
        "schema_version": "printforge-track-rgb-replay-v1", "passed": False,
        "independent_solver": False, "project_helpers_imported": False,
        "shared_opencv_algorithm_corroboration": True, "sensor_arrays_read": False,
        "runtime": actual_runtime, "opencv_version": cv2.__version__,
        "verifier_sha256": sha(__file__), "scenes": {},
        "scope": (
            "RGB bytes/features/descriptor matches; retained RGB landmarks; fit-only PnP replay"
        ),
    }
    try:
        if any(name == "printforge" or name.startswith("printforge.") for name in sys.modules):
            raise AssertionError("Replay must not import production project code")
        result["self_test"] = self_test()
        if args.self_test:
            result["passed"] = True
        else:
            root = args.root.resolve()
            report = read_json(root / "report.json")
            result["root"] = str(root)
            result["report_sha256"] = sha(root / "report.json")
            result["provenance"] = report["provenance"]
            audit.equal("summary.success", [report["status"], report["passed"]],
                        ["completed", True], "report")
            audit.equal("summary.scenes", sorted(report["scenes"]), sorted(SCENES), "report")
            protocol_hash = hashlib.sha256(canonical(report["protocol"])).hexdigest()
            audit.equal("protocol.binding", report["protocol_sha256"], protocol_hash, "report")
            if args.expected_source_commit is not None:
                audit.equal("summary.expected_source", report["provenance"]["source_commit"],
                            args.expected_source_commit, "report")
            if args.expected_run_id is not None:
                audit.equal("summary.expected_run", report["provenance"]["github_run_url"],
                            "https://github.com/volcano-code/PrintForge3D/actions/runs/"
                            + str(args.expected_run_id), "report")
            if args.expected_protocol_sha256 is not None:
                audit.equal("summary.expected_protocol", protocol_hash,
                            args.expected_protocol_sha256, "report")
            for name in SCENES:
                result["scenes"][name] = scene_replay(root, name, report, audit)
                print(name + ": replayed RGB features, six pair matches and fit-only poses",
                      flush=True)
            result["passed"] = True
    except Exception as exc:
        result["failure"] = {"type": type(exc).__name__, "message": str(exc),
                             "context": audit.context, "traceback": traceback.format_exc()}
    finally:
        cv2.setNumThreads(prior_threads)
        cv2.ocl.setUseOpenCL(prior_opencl)
    result.update(checks=audit.checks, bindings=audit.bindings,
                  elapsed_seconds=perf_counter() - started)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "elapsed_seconds": result["elapsed_seconds"],
                      "checks": sum(row["count"] for row in audit.checks.values()),
                      "failure": result.get("failure"), "output": str(args.output)}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
