#!/usr/bin/env python3
"""Independent NumPy/SciPy verification of all frozen Phase 2.8 metrics.

No project modules are imported. Run with --root ARTIFACT/track-summary
--output audit.json and the expected source, run, package and protocol identity
arguments. Obtain those values from the reviewed source/CI record, not from the
artifact being verified. --self-test runs analytic checks without artifacts.

Adapted from the Phase 2.7 auditor archived at 64488b63195bb97b50f5f220fd58336eb45fcd03.
This adaptation was written AFTER the Run 73 report had been read. It is an
independent calculation, not a preregistered blind audit. Numerical definitions
and tolerances are retained; five scenes, group macros, and both selection
policies are explicitly covered. No model inference or producer import occurs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import platform
import re
import sys
import traceback
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

SCENES = ("cabinet", "structure_texture_far", "nostructure_texture_far",
          "long_office_household", "nostructure_notexture_far")
GROUPS = {"regression": SCENES[:3], "external": SCENES[3:], "all": SCENES}
FAMILIES = ("baseline", "native_metric")
STAGES = ("learned", "hard_pair", "track_depth_candidate", "track_guarded",
          "track_spatial_guarded")
SCENARIOS = tuple(f"{family}_{stage}_518_4v" for family in FAMILIES for stage in STAGES)
THRESHOLDS = (.01, .02, .05)
BINS = (("near", 0., 1.), ("middle", 1., 2.), ("far", 2., 5.))
COMPONENTS = ("local_shape", "rotation", "translation")
PROTOCOL_VERSION = "mapanything-spatial-validation-v1"
PREVIOUS_PROTOCOL = "1b0e0e3f934c0c4ccf415626ac3d7df2fee6b5dc66f1257dba25551b59cc45aa"
PROVENANCE_FIELDS = ("source_commit", "checkout_commit", "python_package_sha256",
                     "github_run_url", "working_tree_dirty")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_json(path):
    def reject(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tolerance_for(key):
    if key.endswith("_deg"):
        return "degree", 1e-5
    if key.endswith("_m2"):
        return "square metre", 1e-9
    if key.endswith("_m"):
        return "metre", 1e-10
    return "dimensionless", 1e-10


class Audit:
    def __init__(self):
        self.checks, self.bundles = {}, []
        self.surface_groups = self.point_groups = 0
        self.context = "initializing"

    def equal(self, category, actual, expected, context=""):
        self.context = context or category
        require(actual == expected, f"{self.context}: unequal discrete values")
        row = self.checks.setdefault(category, {
            "comparisons": 0, "unit": "exact discrete value", "tolerance": 0,
            "maximum_absolute_difference": 0.})
        row["comparisons"] += 1

    def number(self, category, actual, expected, *, unit, atol, context=""):
        self.context = context or category
        if actual is None or expected is None:
            self.equal(category + ".availability", actual, expected, self.context)
            return
        a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
                f"{self.context}: nonfinite values or unequal shapes {a.shape}/{b.shape}")
        error = float(np.max(np.abs(a - b))) if a.size else 0.
        row = self.checks.setdefault(category, {
            "comparisons": 0, "scalar_elements": 0, "unit": unit, "tolerance": atol,
            "maximum_absolute_difference": 0., "maximum_at": None})
        require(row["unit"] == unit and row["tolerance"] == atol, "Mixed audit units/tolerances")
        row["comparisons"] += 1
        row["scalar_elements"] += a.size
        if error > row["maximum_absolute_difference"]:
            row["maximum_absolute_difference"], row["maximum_at"] = error, self.context
        require(error <= atol, f"{self.context}: {error:.17g} {unit} exceeds {atol}")

    def metric(self, category, key, actual, expected, context=""):
        unit, atol = tolerance_for(key)
        self.number(category + "." + unit, actual, expected, unit=unit, atol=atol,
                    context=(context + "/" + key).strip("/"))

    def bundle(self, directory, spec, context):
        relative = Path(spec["file"])
        require(len(relative.parts) == 1 and not relative.is_absolute()
                and relative.name not in {"", ".", ".."}, context + ": unsafe bundle filename")
        path = Path(directory) / relative
        require(not path.is_symlink() and path.is_file(), context + ": bundle is not a regular file")
        self.equal("bundle.bytes", path.stat().st_size, spec["bytes"], context)
        value = digest(path)
        self.equal("bundle.sha256", value, spec["sha256"], context)
        self.bundles.append({"context": context, "file": str(path),
                             "bytes": path.stat().st_size, "sha256": value})
        return path


def compare_tree(audit, actual, expected, category, context, inherited_unit=None):
    """Compare our independently computed numeric subset with the report."""
    if isinstance(actual, dict):
        require(isinstance(expected, dict), context + ": expected mapping")
        for key, value in actual.items():
            require(key in expected, context + ": missing " + key)
            if key in {"reference_relative_pose", "predicted_relative_pose"}:
                a, b = np.asarray(value), np.asarray(expected[key])
                require(a.shape == b.shape == (4, 4), context + ": relative pose matrix shape")
                audit.number(category + ".rotation_matrix", a[:3, :3], b[:3, :3],
                             unit="dimensionless", atol=1e-12, context=context + "/" + key)
                audit.number(category + ".translation_matrix", a[:3, 3], b[:3, 3],
                             unit="metre", atol=1e-10, context=context + "/" + key)
                audit.number(category + ".homogeneous_matrix", a[3], b[3],
                             unit="dimensionless", atol=0., context=context + "/" + key)
                continue
            unit = ("square metre" if key.endswith("_m2") else
                    "metre" if key.endswith("_m") else
                    "degree" if key.endswith("_deg") else inherited_unit)
            compare_tree(audit, value, expected[key], category, context + "/" + key, unit)
    elif isinstance(actual, list):
        require(isinstance(expected, list) and len(actual) == len(expected), context + ": list length")
        for i, (value, target) in enumerate(zip(actual, expected)):
            compare_tree(audit, value, target, category, context + f"/{i}", inherited_unit)
    elif isinstance(actual, (str, bool, int)) or actual is None:
        audit.equal(category + ".discrete", actual, expected, context)
    else:
        key = context.rsplit("/", 1)[-1]
        unit, atol = ((inherited_unit, {"square metre": 1e-9, "metre": 1e-10, "degree": 1e-5}[inherited_unit])
                      if inherited_unit else tolerance_for(key))
        if key in {"prediction_coverage", "fraction_within_ratio_1p25", "paired_fraction_within",
                   "reference_recall", "precision", "recall", "f1"}:
            unit, atol = "exact fraction", 0.
        audit.number(category + "." + unit, actual, expected, unit=unit, atol=atol, context=context)


def distance_stats(distance):
    if not len(distance):
        return {key: None for key in ("mean_m", "rmse_m", "median_m", "p90_m")}
    return {"mean_m": float(np.mean(distance)),
            "rmse_m": float(np.sqrt(np.mean(distance ** 2))),
            "median_m": float(np.median(distance)),
            "p90_m": float(np.quantile(distance, .9, method="linear"))}


def depth_stats(reference, prediction, reference_valid, prediction_valid):
    paired = reference_valid & prediction_valid
    r, p = reference[paired], prediction[paired]
    n, nr = len(r), int(reference_valid.sum())
    out = {"reference_valid_pixels": nr, "paired_valid_pixels": n,
           "prediction_coverage": n / nr if nr else 0.}
    if n:
        delta, ratio = p - r, p / r
        out.update({
            "mae_m": float(np.mean(np.abs(delta))), "rmse_m": float(np.sqrt(np.mean(delta ** 2))),
            "abs_rel": float(np.mean(np.abs(delta) / r)),
            "median_predicted_over_sensor_depth": float(np.median(ratio)),
            "fraction_within_ratio_1p25": int(np.count_nonzero((ratio > .8) & (ratio < 1.25))) / n,
            "mean_signed_error_m": float(np.mean(delta)), "median_signed_error_m": float(np.median(delta)),
            "paired_sensor_median_m": float(np.median(r)), "paired_prediction_median_m": float(np.median(p)),
            "centered_error_rmse_m": float(np.std(delta))})
    else:
        out.update({key: None for key in (
            "mae_m", "rmse_m", "abs_rel", "median_predicted_over_sensor_depth",
            "fraction_within_ratio_1p25", "mean_signed_error_m", "median_signed_error_m",
            "paired_sensor_median_m", "paired_prediction_median_m", "centered_error_rmse_m")})
    return out


def depth_metrics(reference, prediction, own):
    valid = np.isfinite(reference) & (reference > 0) & (reference <= 5)
    own = own & np.isfinite(prediction) & (prediction > 0)
    out = depth_stats(reference, prediction, valid, own)
    out["depth_bins"] = [{
        "name": name, "sensor_z_lower_exclusive_m": lower, "sensor_z_upper_inclusive_m": upper,
        **depth_stats(reference, prediction, valid & (reference > lower) & (reference <= upper), own)
    } for name, lower, upper in BINS]
    out["reference_pixels_outside_fixed_depth_bins"] = int(np.count_nonzero(valid & (reference > 5)))
    out["paired_pixels_outside_fixed_depth_bins"] = int(np.count_nonzero(valid & own & (reference > 5)))
    return out


def xyz_stats(reference, prediction, reference_valid, prediction_valid):
    paired = reference_valid & prediction_valid
    delta = prediction[paired] - reference[paired]
    distance = np.linalg.norm(delta, axis=1)
    n, nr = len(distance), int(reference_valid.sum())
    out = {"reference_valid_pixels": nr, "paired_valid_pixels": n,
           "prediction_coverage": n / nr if nr else 0., **distance_stats(distance),
           "axis_signed_bias_m": delta.mean(axis=0).tolist() if n else None,
           "axis_rmse_m": np.sqrt(np.mean(delta ** 2, axis=0)).tolist() if n else None}
    out["thresholds"] = [{
        "threshold_m": threshold, "count_within": int(np.count_nonzero(distance <= threshold)),
        "paired_fraction_within": int(np.count_nonzero(distance <= threshold)) / n if n else None,
        "reference_recall": int(np.count_nonzero(distance <= threshold)) / nr if nr else None,
    } for threshold in THRESHOLDS]
    return out


def xyz_metrics(reference, prediction, own):
    valid = np.isfinite(reference).all(axis=1) & (reference[:, 2] > 0) & (reference[:, 2] <= 5)
    own = own & np.isfinite(prediction).all(axis=1) & (prediction[:, 2] > 0)
    out = xyz_stats(reference, prediction, valid, own)
    out["depth_bins"] = [{
        "name": name, "sensor_z_lower_exclusive_m": lower, "sensor_z_upper_inclusive_m": upper,
        **xyz_stats(reference, prediction,
                    valid & (reference[:, 2] > lower) & (reference[:, 2] <= upper), own)
    } for name, lower, upper in BINS]
    out["reference_pixels_outside_fixed_depth_bins"] = int(np.count_nonzero(valid & (reference[:, 2] > 5)))
    out["paired_pixels_outside_fixed_depth_bins"] = int(np.count_nonzero(valid & own & (reference[:, 2] > 5)))
    return out


def world_to_camera(points, pose):
    # Independent subtraction-before-rotation path; retain float32 rotation deviations.
    return np.einsum("...j,jk->...k", points - pose[:3, 3], pose[:3, :3])


def camera_to_anchor(points, view, origin):
    world = np.einsum("...j,ij->...i", points, view[:3, :3]) + view[:3, 3]
    return world_to_camera(world, origin)


def relative_pose(pose, origin):
    out = np.eye(4)
    out[:3, :3] = origin[:3, :3].T @ pose[:3, :3]
    out[:3, 3] = np.einsum("ji,j->i", origin[:3, :3], pose[:3, 3] - origin[:3, 3])
    return out


def pose_metrics(views, frames):
    rows = []
    for i in frames:
        if i == 0:
            continue
        r = relative_pose(views[i]["ref_pose"], views[0]["ref_pose"])
        p = relative_pose(views[i]["pred_pose"], views[0]["pred_pose"])
        rn, pn = float(np.linalg.norm(r[:3, 3])), float(np.linalg.norm(p[:3, 3]))
        cosine = (float(np.sum(r[:3, :3] * p[:3, :3])) - 1.) / 2.
        rz, pz = rn > 1e-12, pn > 1e-12
        direction = (math.degrees(math.acos(float(np.clip(
            np.dot(r[:3, 3] / rn, p[:3, 3] / pn), -1., 1.)))) if rz and pz else None)
        rows.append({
            "view_index": len(rows) + 1, "reference_relative_pose": r.tolist(),
            "predicted_relative_pose": p.tolist(),
            "rotation_error_deg": math.degrees(math.acos(float(np.clip(cosine, -1., 1.)))),
            "translation_endpoint_error_m": float(np.linalg.norm(p[:3, 3] - r[:3, 3])),
            "reference_baseline_m": rn, "predicted_baseline_m": pn,
            "predicted_over_reference_baseline": pn / rn if rz else None,
            "translation_direction_error_deg": direction})
    rots = [v["rotation_error_deg"] for v in rows]
    trans = [v["translation_endpoint_error_m"] for v in rows]
    dirs = [v["translation_direction_error_deg"] for v in rows if v["translation_direction_error_deg"] is not None]
    ratios = [v["predicted_over_reference_baseline"] for v in rows if v["predicted_over_reference_baseline"] is not None]
    n = len(rows)
    return {"views": rows, "aggregate": {
        "relative_pose_count": n, "rotation_mean_error_deg": float(np.mean(rots)),
        "rotation_max_error_deg": max(rots), "translation_mean_error_m": float(np.mean(trans)),
        "translation_rmse_m": float(np.sqrt(np.mean(np.square(trans)))),
        "translation_direction_available_count": len(dirs),
        "translation_direction_unavailable_count": n - len(dirs),
        "translation_direction_mean_error_deg": float(np.mean(dirs)) if dirs else None,
        "baseline_ratio_available_count": len(ratios), "baseline_ratio_unavailable_count": n - len(ratios),
        "mean_predicted_over_reference_baseline": float(np.mean(ratios)) if ratios else None}}


def nearest_metrics(reference, prediction):
    require(0 < len(reference) <= 8192 and 0 < len(prediction) <= 8192,
            "Observed clouds must be nonempty and within 8192-point bounds")
    a = cKDTree(reference).query(prediction, k=1, eps=0, p=2, workers=1)[0]
    c = cKDTree(prediction).query(reference, k=1, eps=0, p=2, workers=1)[0]
    rows = []
    for threshold in THRESHOLDS:
        pc, rc = int(np.count_nonzero(a <= threshold)), int(np.count_nonzero(c <= threshold))
        precision, recall = pc / len(prediction), rc / len(reference)
        rows.append({"threshold_m": threshold, "precision": precision, "recall": recall,
                     "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.,
                     "prediction_count_within": pc, "reference_count_within": rc})
    return {"reference_point_count": len(reference), "prediction_point_count": len(prediction),
            "accuracy": distance_stats(a), "completeness": distance_stats(c), "thresholds": rows}


def residual_vectors(view, reference_origin, prediction_origin, mask):
    r, p = view["ref_xyz"][mask], view["pred_xyz"][mask]
    error = p - r
    unit = r / np.linalg.norm(r, axis=1)[:, None]
    signed = np.sum(error * unit, axis=1)
    radial = signed[:, None] * unit
    transverse = np.cross(unit, np.cross(error, unit))
    rr = relative_pose(view["ref_pose"], reference_origin)
    pr = relative_pose(view["pred_pose"], prediction_origin)
    return {
        "camera_error": error, "signed_radial": signed, "radial": radial, "transverse": transverse,
        "local_shape": np.einsum("ij,nj->ni", pr[:3, :3], error),
        "rotation": np.einsum("ij,nj->ni", pr[:3, :3] - rr[:3, :3], r),
        "translation": np.repeat((pr[:3, 3] - rr[:3, 3])[None, :], len(r), axis=0),
        "anchor_error": (camera_to_anchor(p, view["pred_pose"], prediction_origin)
                         - camera_to_anchor(r, view["ref_pose"], reference_origin)),
        "depth_difference": p[:, 2] - view["pred_z"][mask]}


def residual_summary(v):
    n = len(v["camera_error"])
    mse = lambda value: float(np.mean(np.sum(value * value, axis=1)))
    radial, transverse, total = float(np.mean(v["signed_radial"] ** 2)), mse(v["transverse"]), mse(v["camera_error"])
    dots = np.sum(v["radial"] * v["transverse"], axis=1)
    cross = float(2 * np.mean(dots))
    camera = {"total_mse_m2": total, "radial_mse_m2": radial, "transverse_mse_m2": transverse,
              "radial_signed_bias_m": float(np.mean(v["signed_radial"])),
              "twice_radial_transverse_cross_m2": cross,
              "maximum_abs_radial_transverse_dot_m2": float(np.max(np.abs(dots))),
              "total_rmse_m": math.sqrt(total), "radial_rmse_m": math.sqrt(radial),
              "transverse_rmse_m": math.sqrt(transverse), "component_energy_sum_m2": radial + transverse,
              "energy_closure_error_m2": total - radial - transverse - cross}
    gram = [[float(np.sum(v[a] * v[b]) / n) for b in COMPONENTS] for a in COMPONENTS]
    energies = {name: gram[i][i] for i, name in enumerate(COMPONENTS)}
    crosses = {f"{a}__{b}": 2 * gram[i][j] for i, a in enumerate(COMPONENTS)
               for j, b in enumerate(COMPONENTS) if i < j}
    diagonal, signed_cross = math.fsum(energies.values()), math.fsum(crosses.values())
    total = mse(v["anchor_error"])
    closure = v["anchor_error"] - sum(v[name] for name in COMPONENTS)
    anchor = {
        "gram_matrix_m2": gram, "total_mse_m2": total, "total_rmse_m": math.sqrt(total),
        "mean_signed_error_xyz_m": v["anchor_error"].mean(axis=0).tolist(),
        "maximum_vector_closure_error_m": float(np.linalg.norm(closure, axis=1).max()),
        "component_mse_m2": energies,
        "component_rmse_m": {name: math.sqrt(value) for name, value in energies.items()},
        "signed_cross_terms_m2": crosses, "component_energy_sum_m2": diagonal,
        "signed_cross_energy_sum_m2": signed_cross, "reconstructed_mse_m2": diagonal + signed_cross,
        "energy_closure_error_m2": total - diagonal - signed_cross}
    for part in (camera, anchor):
        require(abs(part["energy_closure_error_m2"])
                <= 1e-10 * max(1., part["total_mse_m2"], part["component_energy_sum_m2"]),
                "Independent energy decomposition does not close")
    d = v["depth_difference"]
    return {"paired_valid_pixels": n, "camera": camera, "anchor": anchor,
            "depth_point_z_consistency": {
                "mean_signed_m": float(np.mean(d)), "mse_m2": float(np.mean(d ** 2)),
                "rmse_m": float(np.sqrt(np.mean(d ** 2))), "maximum_absolute_m": float(np.max(np.abs(d)))}}


def pose_at(table, timestamp):
    times = table[:, 0]
    right = int(np.searchsorted(times, timestamp))
    require(0 <= right < len(times) and timestamp >= times[0], "Reference timestamp outside trajectory")
    if times[right] == timestamp:
        position, matrix = table[right, 1:4], Rotation.from_quat(table[right, 4:8]).as_matrix()
    else:
        left = right - 1
        require(0 < times[right] - times[left] <= .05, "Reference pose bracket exceeds 50ms")
        fraction = (timestamp - times[left]) / (times[right] - times[left])
        position = table[left, 1:4] + fraction * (table[right, 1:4] - table[left, 1:4])
        quaternions = table[[left, right], 4:8].copy()
        quaternions /= np.linalg.norm(quaternions, axis=1)[:, None]
        cosine = float(np.dot(*quaternions))
        if cosine < 0:
            quaternions[1] *= -1
            cosine = -cosine
        if cosine > .9995:
            # Preserve the declared normalized-linear near-parallel branch.
            matrix = Rotation.from_quat((1 - fraction) * quaternions[0] + fraction * quaternions[1]).as_matrix()
        else:
            matrix = Slerp(times[[left, right]], Rotation.from_quat(quaternions))([timestamp]).as_matrix()[0]
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = matrix, position
    return pose


def own_mask(view):
    return (view["mask"] & np.isfinite(view["pred_z"]) & (view["pred_z"] > 0)
            & np.isfinite(view["pred_xyz"]).all(axis=1) & (view["pred_xyz"][:, 2] > 0))


def load_scene(root, scene, report, audit):
    scene_dir = root / "scenes" / scene
    audit.equal("scene.report_identity", read_json(scene_dir / "scene.json"), report, scene)
    require(set(report["cases"]) == set(SCENARIOS), scene + ": incomplete scenario inventory")
    manifest, camera = report["dataset_manifest"], report["dataset_manifest"]["camera"]
    audit.equal("sensor.image_shape", [camera["width"], camera["height"]], [640, 480], scene)
    gt = scene_dir / "inputs" / "groundtruth.txt"
    pin = manifest["members"]["groundtruth.txt"]
    audit.equal("trajectory.bytes", gt.stat().st_size, pin["size_bytes"], scene)
    audit.equal("trajectory.sha256", digest(gt), pin["sha256"], scene)
    table = np.loadtxt(gt, comments="#", dtype=np.float64)
    require(table.ndim == 2 and table.shape[1] == 8 and np.isfinite(table).all()
            and np.all(np.diff(table[:, 0]) > 0), scene + ": malformed trajectory")
    references, source_identities, source_prediction_hashes = {}, {}, {}
    for family in FAMILIES:
        source = report["source_cases"][family]
        spath = audit.bundle(scene_dir, source["source_report_bundle"], scene + "/" + family + "/source_report")
        original = read_json(spath)
        audit.equal("source.completed", [original["status"], original["passed"]], ["completed", True], f"{scene}/{family}")
        audit.equal("source.frames", original["case"]["frame_indices"], [0, 1, 2, 3], f"{scene}/{family}")
        expected_case = "known_k_518_4v" if family == "baseline" else "pose_metric_518_4v"
        audit.equal("source.case", original["case"]["case_id"], expected_case, f"{scene}/{family}")
        source_identities[family] = [view["image_id"] for view in original["output_views"]]
        prediction_path = audit.bundle(scene_dir, source["retained_prediction_bundle"],
                                       scene + "/" + family + "/prediction")
        prediction_binding = next(item for item in original["bundles"] if item["file"] == "predictions.npz")
        source_prediction_hashes[family] = digest(prediction_path)
        audit.equal("source.prediction_original_sha256", source_prediction_hashes[family],
                    prediction_binding["sha256"], f"{scene}/{family}")
        for field in PROVENANCE_FIELDS:
            audit.equal("source.provenance", original["provenance"][field],
                        audit.provenance[field], f"{scene}/{family}/{field}")
        audit.equal("source.manifest", original["dataset_manifest"], manifest, f"{scene}/{family}")
        path = audit.bundle(scene_dir, source["retained_evaluation_bundle"], scene + "/" + family + "/evaluation")
        binding = next(item for item in original["bundles"] if item["file"] == "evaluation.npz")
        audit.equal("source.reference_original_sha256", digest(path), binding["sha256"], f"{scene}/{family}")
        views = []
        with np.load(path, allow_pickle=False) as arrays:
            for i in range(4):
                prefix = f"view_{i}_"
                ids = arrays[prefix + "raw_pixel_ids"]
                z = arrays[prefix + "reference_depth"].astype(np.float64)
                xyz = arrays[prefix + "reference_camera_points"].astype(np.float64)
                pose = arrays[prefix + "reference_world_from_camera"].astype(np.float64)
                require(ids.shape == z.shape == (392, 518) and ids.dtype.kind in "iu"
                        and np.unique(ids).size == ids.size, f"{scene}/{family}/{i}: invalid ID grid")
                expected_ids = (np.floor(np.arange(392)[:, None] * 480 / 392).astype(np.int64) * 640
                                + np.floor((np.arange(518)[None, :] + 2) * 640 / 522).astype(np.int64))
                require(np.array_equal(ids, expected_ids), f"{scene}/{family}/{i}: original pixel trace")
                expected_xyz = np.stack(((ids % 640 - camera["cx"]) * z / camera["fx"],
                                         (ids // 640 - camera["cy"]) * z / camera["fy"], z), axis=-1)
                expected_xyz[z == 0] = np.nan
                require(np.array_equal(expected_xyz, xyz, equal_nan=True), f"{scene}/{family}/{i}: sensor rays")
                require(np.isfinite(z).all() and np.all(z >= 0), "Invalid reference depth")
                timestamp = float(manifest["frames"][i]["depth_timestamp"])
                independently_associated = pose_at(table, timestamp)
                audit.number("reference.depth_time_rotation", pose[:3, :3], independently_associated[:3, :3],
                             unit="dimensionless", atol=1e-12,
                             context=f"{scene}/{family}/{i}")
                audit.number("reference.depth_time_translation", pose[:3, 3], independently_associated[:3, 3],
                             unit="metre", atol=1e-12,
                             context=f"{scene}/{family}/{i}")
                order = np.argsort(ids, axis=None)
                views.append({"ids": ids.reshape(-1)[order], "ref_z": z.reshape(-1)[order],
                              "ref_xyz": xyz.reshape(-1, 3)[order], "ref_pose": pose, "order": order})
        references[family] = views
    scenarios = {}
    for name in SCENARIOS:
        family = "native_metric" if name.startswith("native_metric_") else "baseline"
        spec = report["cases"][name]
        audit.equal("case.scenario_identity", spec["scenario_id"], name, scene + "/" + name)
        audit.equal("case.source_prediction_binding", spec["source_prediction_sha256"],
                    source_prediction_hashes[family], scene + "/" + name)
        audit.equal("case.output_image_identities", [view["image_id"] for view in spec["output_views"]],
                    source_identities[family], scene + "/" + name)
        path = audit.bundle(scene_dir / name, spec["bundle"], scene + "/" + name)
        audit.equal("case.report_identity", read_json(scene_dir / name / "case.json"), spec, scene + "/" + name)
        views = []
        with np.load(path, allow_pickle=False) as arrays:
            for i in range(4):
                prefix, ref = f"view_{i}_", references[family][i]
                z = arrays[prefix + "depth"].astype(np.float64)
                world = arrays[prefix + "pointmap"].astype(np.float64)
                pose = arrays[prefix + "world_from_camera"].astype(np.float64)
                mask = arrays[prefix + "valid_mask"]
                require(z.shape == mask.shape == (392, 518) and world.shape == (392, 518, 3)
                        and mask.dtype == np.bool_, scene + "/" + name + ": malformed arrays")
                require(pose.shape == (4, 4) and np.isfinite(pose).all(), "Invalid prediction pose")
                audit.number("pose.rigidity", pose[:3, :3].T @ pose[:3, :3], np.eye(3),
                             unit="dimensionless", atol=1e-6, context=f"{scene}/{name}/{i}")
                audit.number("pose.determinant", np.linalg.det(pose[:3, :3]), 1.,
                             unit="dimensionless", atol=1e-6, context=f"{scene}/{name}/{i}")
                audit.number("pose.homogeneous", pose[3], [0., 0., 0., 1.],
                             unit="dimensionless", atol=0., context=f"{scene}/{name}/{i}")
                xyz, order = world_to_camera(world, pose), ref["order"]
                views.append({key: value for key, value in ref.items() if key != "order"})
                views[-1].update(pred_z=z.reshape(-1)[order], pred_xyz=xyz.reshape(-1, 3)[order],
                                 pred_pose=pose, mask=mask.reshape(-1)[order])
        scenarios[name] = views
    for family in FAMILIES:
        base = scenarios[f"{family}_learned_518_4v"]
        for stage in STAGES:
            for i, view in enumerate(scenarios[f"{family}_{stage}_518_4v"]):
                require(np.array_equal(view["mask"], base[i]["mask"]), "Refinement changed source mask")
                require(np.array_equal(own_mask(view), own_mask(base[i])), "Refinement changed valid observations")
    return scenarios


def scalar_metrics(result):
    d, x, p = result["all_case_common_mask"], result["common_camera_points"], result["relative_pose"]["aggregate"]
    s = result["observed_surface"]
    out = {"depth_mae_m": d["mae_m"], "depth_rmse_m": d["rmse_m"],
           "depth_signed_bias_m": d["mean_signed_error_m"],
           "camera_point_mean_m": x["mean_m"], "camera_point_rmse_m": x["rmse_m"],
           "individual_prediction_coverage": result["individual_mask"]["prediction_coverage"],
           "common_prediction_coverage": d["prediction_coverage"],
           "relative_rotation_error_deg": p["rotation_mean_error_deg"],
           "relative_translation_error_m": p["translation_mean_error_m"],
           "observed_accuracy_mean_m": s["accuracy"]["mean_m"],
           "observed_completeness_mean_m": s["completeness"]["mean_m"]}
    for row in s["thresholds"]:
        label = f"{round(row['threshold_m'] * 100)}cm"
        for metric in ("precision", "recall", "f1"):
            out[f"observed_{metric}_{label}"] = row[metric]
    residual = result["residual_decomposition"]["pooled"]
    c, a = residual["camera"], residual["anchor"]
    out.update({"camera_radial_rmse_m": c["radial_rmse_m"],
                "camera_transverse_rmse_m": c["transverse_rmse_m"],
                "camera_radial_mse_m2": c["radial_mse_m2"],
                "camera_transverse_mse_m2": c["transverse_mse_m2"],
                "camera_radial_signed_bias_m": c["radial_signed_bias_m"],
                "anchor_total_rmse_m": a["total_rmse_m"], "anchor_total_mse_m2": a["total_mse_m2"],
                "anchor_cross_energy_sum_m2": a["signed_cross_energy_sum_m2"],
                "camera_energy_closure_error_m2": c["energy_closure_error_m2"],
                "anchor_energy_closure_error_m2": a["energy_closure_error_m2"]})
    for name in COMPONENTS:
        out[f"anchor_{name}_rmse_m"] = a["component_rmse_m"][name]
        out[f"anchor_{name}_mse_m2"] = a["component_mse_m2"][name]
    for name, value in a["signed_cross_terms_m2"].items():
        out[f"anchor_cross_{name}_m2"] = value
    return out


def contrasts():
    transitions = (
        ("supplied_geometry", "learned", "hard_pair"),
        ("unchanged_track_proposal", "hard_pair", "track_depth_candidate"),
        ("prior_rgb_policy", "track_depth_candidate", "track_guarded"),
        ("spatial_rgb_policy", "track_depth_candidate", "track_spatial_guarded"),
        ("spatial_policy_only", "track_guarded", "track_spatial_guarded"),
        ("spatial_guarded_vs_source", "hard_pair", "track_spatial_guarded"),
    )
    pairs = [(kind, f"{family}_{before}_518_4v", f"{family}_{after}_518_4v")
             for family in FAMILIES for kind, before, after in transitions]
    return pairs + [("source_family", f"baseline_{stage}_518_4v", f"native_metric_{stage}_518_4v")
                    for stage in STAGES]

def verify_contrasts(audit, values, actual, context):
    audit.equal("contrast.count", len(actual), 17, context)
    for (kind, control, treatment), row in zip(contrasts(), actual):
        audit.equal("contrast.identity", [row["contrast_kind"], row["control"], row["treatment"]],
                    [kind, control, treatment], context)
        audit.equal("contrast.fields", sorted(row["treatment_minus_control"]), sorted(values[control]), context)
        for key in values[control]:
            audit.metric("contrast.values", key, values[treatment][key] - values[control][key],
                         row["treatment_minus_control"][key], f"{context}/{control}->{treatment}")


def compare_scope(scenarios, frames, actual, audit, context):
    audit.equal("comparison.inventory", sorted(actual["cases"]), sorted(SCENARIOS), context)
    audit.equal("comparison.frames", actual["evaluated_frame_indices"], list(frames), context)
    audit.equal("comparison.origin", actual["origin_frame_index"], 0, context)
    aligned = {name: {} for name in SCENARIOS}
    domains, ids_by_frame, common, sensor = [], {}, {}, {}
    for frame in frames:
        ids = scenarios[SCENARIOS[0]][frame]["ids"]
        for name in SCENARIOS[1:]:
            ids = np.intersect1d(ids, scenarios[name][frame]["ids"], assume_unique=True)
        require(len(ids) > 0, context + ": no common original pixels")
        first, masks = None, []
        for name in SCENARIOS:
            view = scenarios[name][frame]
            positions = np.searchsorted(view["ids"], ids)
            selected = {key: (value[positions] if key not in ("ref_pose", "pred_pose") else value)
                        for key, value in view.items()}
            if first is None:
                first = selected
            else:
                for key in ("ref_z", "ref_xyz", "ref_pose"):
                    require(np.array_equal(first[key], selected[key], equal_nan=True),
                            context + "/" + name + ": unequal reference at matching original IDs")
            aligned[name][frame] = selected
            masks.append(own_mask(selected))
        shared = np.logical_and.reduce(masks)
        ref_valid = (first["ref_z"] > 0) & (first["ref_z"] <= 5)
        counts = {
            "frame_index": frame, "common_sample_pixels": len(ids),
            "sensor_valid_common_sample_pixels": int(ref_valid.sum()),
            "all_case_valid_prediction_pixels": int((ref_valid & shared).sum()),
            "all_case_prediction_coverage": float((ref_valid & shared).sum() / ref_valid.sum()),
            "sample_ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
            "source_common_prediction_mask_sha256": hashlib.sha256(shared.astype("uint8").tobytes()).hexdigest(),
            "sensor_valid_mask_sha256": hashlib.sha256(ref_valid.astype("uint8").tobytes()).hexdigest(),
            "native_sample_pixels_by_case": {name: len(scenarios[name][frame]["ids"]) for name in SCENARIOS}}
        audit.equal("comparison.domain", {key: actual["frame_domains"][len(domains)][key] for key in counts},
                    counts, context + f"/frame{frame}")
        domains.append(counts)
        ids_by_frame[frame], common[frame], sensor[frame] = ids, shared, ref_valid
    ref = aligned[SCENARIOS[0]]
    reference_origin = scenarios[SCENARIOS[0]][0]["ref_pose"]
    rz, rx = (np.concatenate([ref[i][key] for i in frames]) for key in ("ref_z", "ref_xyz"))
    common_mask = np.concatenate([common[i] for i in frames])
    lattice = {i: (ids_by_frame[i] // 640 % 8 == 0) & (ids_by_frame[i] % 640 % 8 == 0) for i in frames}
    reference_cloud = np.concatenate([
        camera_to_anchor(ref[i]["ref_xyz"][sensor[i] & lattice[i]], ref[i]["ref_pose"], reference_origin)
        for i in frames])
    results = {}
    for name in SCENARIOS:
        expected, views, all_views = actual["cases"][name], aligned[name], scenarios[name]
        pz, px = (np.concatenate([views[i][key] for i in frames]) for key in ("pred_z", "pred_xyz"))
        own = np.concatenate([own_mask(views[i]) for i in frames])
        prediction_cloud = np.concatenate([
            camera_to_anchor(views[i]["pred_xyz"][sensor[i] & common[i] & lattice[i]],
                             views[i]["pred_pose"], all_views[0]["pred_pose"]) for i in frames])
        result = {
            "individual_mask": depth_metrics(rz, pz, own),
            "all_case_common_mask": depth_metrics(rz, pz, common_mask),
            "individual_camera_points": xyz_metrics(rx, px, own),
            "common_camera_points": xyz_metrics(rx, px, common_mask),
            "relative_pose": pose_metrics(all_views, frames),
            "observed_surface": nearest_metrics(reference_cloud, prediction_cloud)}
        vectors = [residual_vectors(views[i], reference_origin, all_views[0]["pred_pose"],
                                    sensor[i] & common[i]) for i in frames]
        per_view = [{"frame_index": frame, **residual_summary(value)} for frame, value in zip(frames, vectors)]
        pooled = residual_summary({key: np.concatenate([value[key] for value in vectors]) for key in vectors[0]})
        result["residual_decomposition"] = {"per_view": per_view, "pooled": pooled}
        for section in ("individual_mask", "all_case_common_mask", "individual_camera_points", "common_camera_points"):
            compare_tree(audit, result[section], expected[section], "dense_metrics", context + "/" + name + "/" + section)
        compare_tree(audit, result["relative_pose"], expected["relative_pose"], "pose_metrics", context + "/" + name + "/pose")
        compare_tree(audit, result["residual_decomposition"], expected["residual_decomposition"], "residual_metrics", context + "/" + name + "/residual")
        surface = result["observed_surface"]
        compare_tree(audit, {key: value for key, value in surface.items() if key != "thresholds"},
                     expected["observed_surface"], "independent_nearest_neighbours", context + "/" + name + "/surface")
        require(len(expected["observed_surface"]["thresholds"]) == 3, "Surface threshold inventory")
        for row, target in zip(surface["thresholds"], expected["observed_surface"]["thresholds"]):
            for key in ("threshold_m", "precision", "recall", "f1"):
                audit.number("surface.thresholds", row[key], target[key], unit="exact threshold/fraction", atol=0.,
                             context=f"{context}/{name}/{row['threshold_m']}/{key}")
            audit.equal("surface.threshold_counts", row["prediction_count_within"],
                        round(target["precision"] * surface["prediction_point_count"]), context + "/" + name)
            audit.equal("surface.threshold_counts", row["reference_count_within"],
                        round(target["recall"] * surface["reference_point_count"]), context + "/" + name)
            audit.surface_groups += 1
        audit.point_groups += 2 * 4 * len(THRESHOLDS)
        for direction, cloud_masks in (("reference", sensor), ("prediction", {i: sensor[i] & common[i] for i in frames})):
            sampling = expected["observed_surface_sampling"][direction]
            audit.equal("sampling.origin", sampling["origin_frame_index"], 0, context + "/" + name)
            audit.equal("sampling.frames", sampling["contributing_frame_indices"], list(frames), context + "/" + name)
            audit.equal("sampling.placeholder", sampling["views"][0]["selected_points"], 0, context + "/" + name)
            audit.equal("sampling.view_count", sampling["view_count"], 3, context + "/" + name)
            audit.equal("sampling.audit_view_count", len(sampling["views"]), 3, context + "/" + name)
            audit.equal("sampling.configuration", [sampling["original_image_width"], sampling["original_pixel_stride"],
                                                   sampling["maximum_points"]], [640, 8, 8192], context + "/" + name)
            audit.equal("sampling.total_points", sampling["point_count"], surface[direction + "_point_count"],
                        context + "/" + name)
            for position, frame in enumerate(frames, start=1):
                chosen, target = ids_by_frame[frame][cloud_masks[frame] & lattice[frame]], sampling["views"][position]
                audit.equal("sampling.count", len(chosen), target["selected_points"], context + "/" + name)
                audit.equal("sampling.available_pixels", len(ids_by_frame[frame]), target["available_pixels"],
                            context + "/" + name)
                audit.equal("sampling.lattice_pixels", int(lattice[frame].sum()), target["lattice_pixels"],
                            context + "/" + name)
                audit.equal("sampling.eligible_pixels", int(cloud_masks[frame].sum()), target["eligible_valid_pixels"],
                            context + "/" + name)
                audit.equal("sampling.hash", hashlib.sha256(chosen.astype("<i8").tobytes()).hexdigest(),
                            target["selected_raw_pixel_ids_sha256"], context + "/" + name)
        result["scalars"] = scalar_metrics(result)
        results[name] = result
    verify_contrasts(audit, {name: value["scalars"] for name, value in results.items()}, actual["contrasts"], context)
    return {"frame_domains": domains, "cases": results}


def verify_macros(scenes, report, audit):
    result = {}
    for scope in ("anchors", "unconditioned_views"):
        result[scope] = {}
        for group, names in GROUPS.items():
            actual = (report["comparison"][scope]["aggregate"] if group == "all"
                      else report["comparison"][scope]["groups"][group])
            label = scope + "/" + group
            audit.equal("macro.group", actual["group"], group, label)
            audit.equal("macro.scenes", actual["scene_count"], len(names), label)
            audit.equal("macro.weights", actual["scene_weights"],
                        {scene: 1 / len(names) for scene in names}, label)
            audit.equal("macro.inventory", sorted(actual["macro_cases"]), sorted(SCENARIOS), label)
            values = {}
            for name in SCENARIOS:
                keys = scenes[names[0]][scope]["cases"][name]["scalars"]
                audit.equal("macro.fields", sorted(keys), sorted(actual["macro_cases"][name]), label + "/" + name)
                values[name] = {}
                for key in keys:
                    data = {scene: scenes[scene][scope]["cases"][name]["scalars"][key] for scene in names}
                    average = math.fsum(data.values()) / len(names)
                    values[name][key] = average
                    audit.metric("macro.values", key, average, actual["macro_cases"][name][key], label + "/" + name)
                    ranges = actual["scene_ranges"][name][key]
                    audit.metric("macro.ranges", key, min(data.values()), ranges["minimum"], label + "/" + name)
                    audit.metric("macro.ranges", key, max(data.values()), ranges["maximum"], label + "/" + name)
                    for scene, value in data.items():
                        audit.metric("macro.ranges", key, value, ranges["values_by_scene"][scene],
                                     label + "/" + name + "/" + scene)
            verify_contrasts(audit, values, actual["macro_contrasts"], label + "/macro")
            result[scope][group] = values
    return result

def verify_dense_acceptance(scenarios, scopes, scene_report, audit, scene):
    """Bind both unchanged legacy and spatial decisions to independent dense outcomes.

    The independent report auditor recomputes the spatial-rule arithmetic.
    This verifier uses those recorded Booleans to check selected arrays and
    independently rebuilds sensor-based metrics; it does not tune decisions.
    """
    expected_rows = []
    for family in FAMILIES:
        old_decisions = scene_report["track_acceptance"][family]["views"]
        decisions = scene_report["spatial_acceptance"][family]["views"]
        audit.equal("acceptance.view_count", len(decisions), 4, scene + "/" + family)
        audit.equal("acceptance.legacy_view_count", len(old_decisions), 4, scene + "/" + family)
        for domain, frames in (("anchors", (0, 1)), ("unconditioned_views", (2, 3))):
            source_name = f"{family}_hard_pair_518_4v"
            candidate_name = f"{family}_track_depth_candidate_518_4v"
            legacy_name = f"{family}_track_guarded_518_4v"
            selected_name = f"{family}_track_spatial_guarded_518_4v"
            case_map = scopes[domain]["cases"]
            per_view = {label: case_map[name]["residual_decomposition"]["per_view"]
                        for label, name in (("source", source_name), ("candidate", candidate_name),
                                            ("legacy_selected", legacy_name), ("selected", selected_name))}
            for position, frame in enumerate(frames):
                old, decision = old_decisions[frame], decisions[frame]
                legacy_accepted, accepted = old["decision"]["accepted"], decision["decision"]["accepted"]
                require(type(accepted) is bool and type(legacy_accepted) is bool, "Acceptance must be Boolean")
                require(not accepted or legacy_accepted, "Spatial rule cannot add a legacy-rejected update")
                status = "accepted_spatial_joint_correction" if accepted else "retained_source"
                for field, value in (("view_index", frame), ("status", status), ("accepted", accepted),
                                     ("legacy_accepted", legacy_accepted)):
                    audit.equal("acceptance." + field, decision[field], value, f"{scene}/{family}/{frame}")
                for take, name in ((legacy_accepted, legacy_name), (accepted, selected_name)):
                    expected_view = scenarios[candidate_name if take else source_name][frame]
                    selected_view = scenarios[name][frame]
                    for field in ("ids", "mask", "pred_z", "pred_xyz", "pred_pose"):
                        audit.equal("acceptance.selected_arrays_exact",
                                    bool(np.array_equal(selected_view[field], expected_view[field], equal_nan=True)),
                                    True, f"{scene}/{name}/{frame}/{field}")
                row = {"family": family, "view_index": frame, "domain": domain,
                       "legacy_accepted": legacy_accepted, "accepted": accepted,
                       "decision_status": status, "dense_values_used_to_choose_correction": False}
                for label, residuals in per_view.items():
                    for metric_domain in ("camera", "anchor"):
                        row[f"{label}_{metric_domain}_rmse_m"] = residuals[position][metric_domain]["total_rmse_m"]
                expected_rows.append(row)
    compare_tree(audit, expected_rows, scene_report["acceptance_evaluation"],
                 "dense_acceptance_outcomes", scene + "/acceptance_evaluation")
    return expected_rows


def verify_exact_raw_selection(root, scene, scene_report, audit):
    """Check all six stored per-view arrays and output metadata, not just metrics."""
    scene_root = root / "scenes" / scene
    fields = ("depth", "confidence", "pointmap", "world_from_camera", "valid_mask", "intrinsics")
    # Six numerical payload fields: confidence and intrinsic matrices are not
    # silently inferred from depth or derived camera-space coordinates.
    checked = 0
    for family in FAMILIES:
        names = {stage: f"{family}_{stage}_518_4v" for stage in
                 ("hard_pair", "track_depth_candidate", "track_guarded", "track_spatial_guarded")}
        arrays = {}
        try:
            for stage, name in names.items():
                arrays[stage] = np.load(scene_root / name / scene_report["cases"][name]["bundle"]["file"],
                                       allow_pickle=False)
            for policy, decision_key in (("track_guarded", "track_acceptance"),
                                         ("track_spatial_guarded", "spatial_acceptance")):
                for frame, decision in enumerate(scene_report[decision_key][family]["views"]):
                    selected = "track_depth_candidate" if decision["accepted"] else "hard_pair"
                    for field in fields:
                        key = f"view_{frame}_{field}"
                        left, right = arrays[policy][key], arrays[selected][key]
                        audit.equal("acceptance.raw_dtype_exact", left.dtype.str, right.dtype.str,
                                    f"{scene}/{family}/{policy}/{frame}/{field}")
                        audit.equal("acceptance.raw_payload_exact",
                                    bool(np.array_equal(left, right, equal_nan=True)), True,
                                    f"{scene}/{family}/{policy}/{frame}/{field}")
                        checked += 1
                    audit.equal("acceptance.output_metadata_exact",
                                scene_report["cases"][names[policy]]["output_views"][frame],
                                scene_report["cases"][names[selected]]["output_views"][frame],
                                f"{scene}/{family}/{policy}/{frame}")
        finally:
            for value in arrays.values():
                value.close()
    return checked

def verify(root, audit, expected):
    path = root / "report.json"
    report = read_json(path)
    audit.equal("summary.status", [report["status"], report["passed"]], ["completed", True])
    audit.equal("summary.scenes", sorted(report["scenes"]), sorted(SCENES))
    encoded = json.dumps(report["protocol"], sort_keys=True, separators=(",", ":")).encode()
    audit.equal("protocol.sha256", hashlib.sha256(encoded).hexdigest(), expected["protocol_sha256"])
    audit.equal("protocol.reported_sha256", report["protocol_sha256"], expected["protocol_sha256"])
    audit.equal("protocol.version", report["protocol_version"], PROTOCOL_VERSION)
    audit.equal("protocol.previous_version_sha256", report["protocol"]["track_protocol_sha256"],
                PREVIOUS_PROTOCOL)
    audit.equal("protocol.scenarios", [row["scenario_id"] for row in report["protocol"]["scenarios"]], list(SCENARIOS))
    audit.equal("protocol.stage_order", report["protocol"]["stages"], list(STAGES))
    audit.equal("protocol.families", report["protocol"]["families"], list(FAMILIES))
    audit.equal("protocol.contrasts", [(row["kind"], row["control"], row["treatment"])
                                      for row in report["protocol"]["contrasts"]], contrasts())
    audit.equal("protocol.comparison_counts", [report["protocol"]["primary_comparison_count"],
                                               report["protocol"]["secondary_comparison_count"]], [50, 50])
    audit.equal("summary.model_inference", report["model_inference_executed_in_this_job"], False)
    audit.equal("summary.integrity_gates", report["gates"], {
        "complete_same_run_sources": True, "all_scenes": True,
        "all_scenarios": True, "original_predictions_preserved": True})
    audit.provenance = {key: report["provenance"][key] for key in PROVENANCE_FIELDS}
    audit.equal("summary.source", audit.provenance["source_commit"], expected["source_commit"])
    audit.equal("summary.run", audit.provenance["github_run_url"], expected["github_run_url"])
    audit.equal("summary.package", audit.provenance["python_package_sha256"], expected["python_package_sha256"])
    if expected.get("checkout_commit"):
        audit.equal("summary.checkout", audit.provenance["checkout_commit"], expected["checkout_commit"])
    audit.equal("summary.clean_checkout", audit.provenance["working_tree_dirty"], False)
    require(not any(name == "printforge" or name.startswith("printforge.") for name in sys.modules),
            "Verifier must not import production project code")
    result = {"summary_sha256": digest(path), "provenance": audit.provenance,
              "expected_identity": expected, "scenes": {}, "acceptance_dense_outcomes": {}, "exact_raw_selection_arrays": 0}
    for scene in SCENES:
        scenarios = load_scene(root, scene, report["scenes"][scene], audit)
        scopes = {}
        for scope, frames in (("anchors", (0, 1)), ("unconditioned_views", (2, 3))):
            scopes[scope] = compare_scope(
                scenarios, frames, report["scenes"][scene]["comparison"][scope], audit, scene + "/" + scope)
        result["scenes"][scene] = scopes
        result["acceptance_dense_outcomes"][scene] = verify_dense_acceptance(
            scenarios, scopes, report["scenes"][scene], audit, scene)
        result["exact_raw_selection_arrays"] += verify_exact_raw_selection(root, scene, report["scenes"][scene], audit)
        print(scene + ": independently verified 20 scope/scenario comparisons", flush=True)
        del scenarios
    result["macro"] = verify_macros(result["scenes"], report, audit)
    audit.equal("coverage.comparisons", sum(len(result["scenes"][scene][scope]["cases"])
                for scene in SCENES for scope in ("anchors", "unconditioned_views")), 100)
    audit.equal("coverage.surface_threshold_groups", audit.surface_groups, 300)
    audit.equal("coverage.point_threshold_groups", audit.point_groups, 2400)
    audit.equal("coverage.dense_acceptance_views",
                sum(len(value) for value in result["acceptance_dense_outcomes"].values()), 40)
    result["scope"] = {"scene_count": 5, "derived_case_count": 50, "comparison_count": 100,
                       "surface_threshold_groups": audit.surface_groups,
                       "point_threshold_groups_including_depth_bins": audit.point_groups,
                       "residual_per_view_groups": 200, "residual_pooled_groups": 100,
                       "scene_contrasts": 170, "macro_contrasts": 102,
                       "macro_groups": ["regression", "external", "all"],
                       "dense_acceptance_view_outcomes": 40,
                       "exact_raw_selection_arrays": result["exact_raw_selection_arrays"]}
    worst = {"camera_energy_closure_m2": 0., "anchor_energy_closure_m2": 0.,
             "anchor_vector_closure_m": 0., "camera_orthogonality_dot_m2": 0.}
    for scene in result["scenes"].values():
        for scope in scene.values():
            for case in scope["cases"].values():
                residual = case["residual_decomposition"]
                for row in residual["per_view"] + [residual["pooled"]]:
                    values = {
                        "camera_energy_closure_m2": abs(row["camera"]["energy_closure_error_m2"]),
                        "anchor_energy_closure_m2": abs(row["anchor"]["energy_closure_error_m2"]),
                        "anchor_vector_closure_m": row["anchor"]["maximum_vector_closure_error_m"],
                        "camera_orthogonality_dot_m2": row["camera"]["maximum_abs_radial_transverse_dot_m2"]}
                    for key, value in values.items():
                        worst[key] = max(worst[key], value)
    result["worst_independent_numerical_closure"] = worst
    return result


def self_test_acceptance_binding():
    """Check both policy outputs, followed by a selected-depth corruption."""
    scenarios, scopes = {}, {scope: {"cases": {}} for scope in ("anchors", "unconditioned_views")}
    scene_report = {"track_acceptance": {}, "spatial_acceptance": {}, "acceptance_evaluation": []}
    for family in FAMILIES:
        old = [{"view_index": i, "decision": {"accepted": i % 2 == 0}, "accepted": i % 2 == 0}
               for i in range(4)]
        new = [{"view_index": i, "decision": {"accepted": i == 0}, "accepted": i == 0,
                "legacy_accepted": i % 2 == 0,
                "status": "accepted_spatial_joint_correction" if i == 0 else "retained_source"}
               for i in range(4)]
        scene_report["track_acceptance"][family] = {"views": old}
        scene_report["spatial_acceptance"][family] = {"views": new}
        for stage in ("hard_pair", "track_depth_candidate", "track_guarded", "track_spatial_guarded"):
            name = f"{family}_{stage}_518_4v"
            views = []
            for i in range(4):
                candidate = (stage == "track_depth_candidate" or
                             stage == "track_guarded" and old[i]["accepted"] or
                             stage == "track_spatial_guarded" and new[i]["accepted"])
                depth = 1. if candidate else 1.2
                views.append({"ids": np.array([0]), "mask": np.array([True]),
                              "pred_z": np.array([depth]), "pred_xyz": np.array([[0., 0., depth]]),
                              "pred_pose": np.eye(4)})
            scenarios[name] = views
            for scope, frames in (("anchors", (0, 1)), ("unconditioned_views", (2, 3))):
                scopes[scope]["cases"][name] = {"residual_decomposition": {"per_view": [
                    {"frame_index": i, "camera": {"total_rmse_m": abs(float(views[i]["pred_z"][0]) - 1.)},
                     "anchor": {"total_rmse_m": abs(float(views[i]["pred_z"][0]) - 1.)}}
                    for i in frames]}}
        for scope, frames in (("anchors", (0, 1)), ("unconditioned_views", (2, 3))):
            for i in frames:
                row = {"family": family, "view_index": i, "domain": scope,
                       "legacy_accepted": old[i]["accepted"], "accepted": new[i]["accepted"],
                       "decision_status": new[i]["status"], "dense_values_used_to_choose_correction": False}
                for domain in ("camera", "anchor"):
                    row[f"source_{domain}_rmse_m"] = .2
                    row[f"candidate_{domain}_rmse_m"] = 0.
                    row[f"legacy_selected_{domain}_rmse_m"] = 0. if old[i]["accepted"] else .2
                    row[f"selected_{domain}_rmse_m"] = 0. if new[i]["accepted"] else .2
                scene_report["acceptance_evaluation"].append(row)
    require(len(verify_dense_acceptance(scenarios, scopes, scene_report, Audit(), "synthetic")) == 8,
            "Dense acceptance outcome inventory")
    for name in ("baseline_track_guarded_518_4v", "baseline_track_spatial_guarded_518_4v"):
        original = scenarios[name][1]["pred_z"][0]
        scenarios[name][1]["pred_z"][0] += .1
        caught = False
        try:
            verify_dense_acceptance(scenarios, scopes, scene_report, Audit(), "tampered_selected_depth")
        except AssertionError:
            caught = True
        finally:
            scenarios[name][1]["pred_z"][0] = original
        require(caught, "Verifier must reject incorrect selected arrays for either policy")

def self_test():
    require(len(SCENARIOS) == 10 and len(set(SCENARIOS)) == 10, "Fixed scenario inventory")
    require(len(contrasts()) == 17 and len(set(contrasts())) == 17, "Fixed contrast inventory")
    identity, pose = np.eye(4), np.eye(4)
    pose[0, 3] = -.2
    view = {"ref_xyz": np.array([[0., 0., 1.]]), "pred_xyz": np.array([[.2, 0., 1.]]),
            "ref_pose": identity, "pred_pose": pose, "pred_z": np.array([1.])}
    value = residual_summary(residual_vectors(view, identity, identity, np.array([True])))
    require(abs(value["anchor"]["total_mse_m2"]) < 1e-30, "Cancellation self-test")
    require(abs(value["anchor"]["signed_cross_terms_m2"]["local_shape__translation"] + .08) < 1e-15,
            "Signed cross-term self-test")
    require(abs(value["camera"]["transverse_mse_m2"] - .04) < 1e-15, "Transverse self-test")
    nearest = nearest_metrics(np.array([[0., 0., 0.], [1., 0., 0.]]),
                              np.array([[0., 0., 0.], [.5, 0., 0.], [1., 0., 0.]]))
    require(nearest["thresholds"][0]["prediction_count_within"] == 2, "Nearest count self-test")
    require(nearest["thresholds"][0]["reference_count_within"] == 2, "Reference count self-test")
    require(abs(nearest["thresholds"][0]["f1"] - .8) < 1e-15, "F1 self-test")
    depth = depth_metrics(np.array([1., 0., 3.]), np.array([2., 100., 6.]), np.array([True, True, True]))
    require(depth["paired_valid_pixels"] == 2 and depth["mae_m"] == 2., "Over-range depth self-test")
    require(depth["depth_bins"][1]["mae_m"] is None, "Empty depth bin self-test")
    checker = Audit()
    compare_tree(checker, value, value, "self", "residual")
    caught = False
    try:
        checker.equal("intentional_mismatch", 1, 2)
    except AssertionError:
        caught = True
    require(caught, "Verifier must reject mismatches")
    values = {name: {"depth_mae_m": i / 100, "observed_f1_5cm": 1 - i / 100}
              for i, name in enumerate(SCENARIOS)}
    rows = [{"contrast_kind": kind, "control": control, "treatment": treatment,
             "treatment_minus_control": {
                 key: values[treatment][key] - values[control][key] for key in values[control]}}
            for kind, control, treatment in contrasts()]
    verify_contrasts(Audit(), values, rows, "self/contrasts")
    rows[-1]["treatment_minus_control"]["depth_mae_m"] += .01
    caught = False
    try:
        verify_contrasts(Audit(), values, rows, "self/tampered_contrast")
    except AssertionError:
        caught = True
    require(caught, "Verifier must reject a changed contrast")
    self_test_acceptance_binding()
    print("PASS independent verifier analytic self-tests", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--expected-source-commit")
    parser.add_argument("--expected-checkout-commit")
    parser.add_argument("--expected-run-id", type=int)
    parser.add_argument("--expected-package-sha256")
    parser.add_argument("--expected-protocol-sha256")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.root is None or args.output is None:
        parser.error("--root and --output are required for artifact verification")
    for name, length in (("expected_source_commit", 40), ("expected_package_sha256", 64),
                         ("expected_protocol_sha256", 64)):
        value = getattr(args, name)
        if value is None or re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is None:
            parser.error("--" + name.replace("_", "-") + f" requires {length} lowercase hex characters")
    if (args.expected_checkout_commit is not None
            and re.fullmatch(r"[0-9a-f]{40}", args.expected_checkout_commit) is None):
        parser.error("--expected-checkout-commit requires 40 lowercase hex characters")
    if args.expected_run_id is None or args.expected_run_id <= 0:
        parser.error("--expected-run-id requires a positive GitHub Actions run ID")
    expected = {
        "source_commit": args.expected_source_commit,
        "checkout_commit": args.expected_checkout_commit,
        "github_run_url": ("https://github.com/volcano-code/PrintForge3D/actions/runs/"
                           + str(args.expected_run_id)),
        "python_package_sha256": args.expected_package_sha256,
        "protocol_sha256": args.expected_protocol_sha256,
    }
    started, audit = perf_counter(), Audit()
    result = {"passed": False, "independent_implementation": True,
              "project_modules_imported": False, "root": str(args.root.resolve()),
              "verifier_sha256": digest(__file__),
              "runtime": {"python": sys.version, "platform": platform.platform(),
                          "numpy": np.__version__, "scipy": scipy.__version__},
              "method": "NumPy direct retained-array algebra; exact SciPy cKDTree eps=0 workers=1",
              "auditor_written_after_run73_report_read": True,
              "interpretation_limits": [
                  "This adaptation is post-result independent recomputation, not a blind preregistered audit.",
                  "Acceptance-rule arithmetic and RGB/PnP fitting are outside this dense-metric verifier.",
                  "Reference-derived first-pair simulated measurements, not physical deployment validation.",
                  "Frames2/3 are RGB model/refinement inputs, not unseen or independent fitting observations.",
                  "Sensor rays/depth-time poses are evaluator-only; RGB-time priors remain distinct.",
                  "MSE/cross energies use square metres; RMSE/point distances use metres; angles use degrees.",
                  "Signed cross terms are algebraic interactions, not causal percentages."]}
    try:
        self_test()
        result.update(verify(args.root.resolve(), audit, expected))
        result["passed"] = True
    except Exception as error:
        result["failure"] = {"type": type(error).__name__, "message": str(error),
                             "context": audit.context, "traceback": traceback.format_exc()}
    result.update(checks=audit.checks, bundles=audit.bundles, elapsed_seconds=perf_counter() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(("PASS " if result["passed"] else "FAIL ") + str(args.output), flush=True)
    print("SHA256 " + digest(args.output), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
