"""Strict, equally weighted multi-scene comparisons of captured model geometry."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path

from printforge.datasets.tum_scenes import SCENE_IDS, scene_manifest
from printforge.evaluation.captured_protocol import captured_protocol, captured_protocol_sha256
from printforge.evaluation.model_diagnostics import (
    depth_bias_diagnostics,
    relative_pose_diagnostics,
)
from printforge.evaluation.visibility_benchmark import _provenance
from printforge.foundation_models.contracts import CameraIntrinsics, validate_world_from_camera
from printforge.foundation_models.pinned_runtime import model_lock

_PROVENANCE_KEYS = (
    "source_commit", "checkout_commit", "python_package_sha256", "github_run_url",
    "working_tree_dirty",
)


def _cases():
    return {case["case_id"]: case for case in captured_protocol()["cases"]}


def _contrasts():
    """Every edge of the retained K x view-count factorial, without ranking."""
    cases = _cases()
    result = []
    for before, control in cases.items():
        for after, treatment in cases.items():
            changed = [key for key in ("known_intrinsics", "frame_indices")
                       if control[key] != treatment[key]]
            if len(changed) != 1:
                continue
            factor = changed[0]
            if factor == "known_intrinsics" and control[factor]:
                continue
            if factor == "frame_indices" and len(control[factor]) >= len(treatment[factor]):
                continue
            result.append({"factor": factor, "control": before, "treatment": after})
    return result


def _validate_runtime(report):
    lock, runtime, metadata = model_lock(), report["runtime"], report["model_metadata"]
    expected_sources = {
        "mapanything": {"revision": lock["source"]["revision"], "working_tree_clean": True},
        "dinov2": {"revision": lock["encoder_source"]["revision"], "working_tree_clean": True},
    }
    expected_files = {name: dict(spec, verified=True)
                      for name, spec in lock["checkpoint"]["files"].items()}
    if (runtime.get("sources") != expected_sources
            or runtime.get("versions") != lock["runtime_versions"]
            or runtime.get("checkpoint_repository") != lock["checkpoint"]["repository"]
            or runtime.get("checkpoint_revision") != lock["checkpoint"]["revision"]
            or runtime.get("checkpoint_files") != expected_files
            or runtime.get("encoder_import_verified") is not True):
        raise ValueError("case runtime differs from pinned sources, versions or verified weights")
    if (metadata.get("checkpoint") != lock["checkpoint"]["repository"]
            or metadata.get("checkpoint_revision") != lock["checkpoint"]["revision"]
            or metadata.get("adapter_source_contract_revision") != lock["source"]["revision"]
            or metadata.get("checkpoint_loading_strict") is not True
            or metadata.get("local_files_only") is not True
            or metadata.get("inference_use_amp") is not False
            or metadata.get("memory_efficient_inference") is not True
            or metadata.get("minibatch_size") != 1):
        raise ValueError("case model loading or inference settings differ from fixed protocol")
    protocol = captured_protocol()
    threads = report.get("torch_threads")
    if (report.get("random_seed") != protocol["random_seed"]
            or isinstance(threads, bool) or not isinstance(threads, Integral)
            or not 1 <= threads <= protocol["maximum_intraop_threads"]):
        raise ValueError("case seed or CPU thread settings differ from fixed protocol")



def _validate_sensor_provenance(report, manifest, case):
    """Bind evaluation observations, timestamps and calibration to the same scene."""
    sensor = report.get("evaluation", {}).get("sensor_provenance", {})
    expected = {
        key: manifest[key] for key in (
            "protocol_version", "dataset", "sequence", "source_kind", "archive",
            "depth_divisor_per_meter", "pose_convention", "pose_association",
        )
    }
    expected.update(selected_members=manifest["members"], source_intrinsics=manifest["camera"])
    if (any(sensor.get(key) != value for key, value in expected.items())
            or sensor.get("stride") != 1 or isinstance(sensor.get("stride"), bool)
            or sensor.get("model_inference") is not False
            or sensor.get("metric_scale_verified") is not False):
        raise ValueError("sensor provenance differs from the pinned scene/reference contract")
    associations = sensor.get("associations", [])
    if not isinstance(associations, list) or len(associations) != len(case["frame_indices"]):
        raise ValueError("sensor association count differs from fixed case")
    for association, index in zip(associations, case["frame_indices"], strict=True):
        frame = manifest["frames"][index]
        if (not isinstance(association, dict)
                or {key: value for key, value in association.items() if key != "pose"} != frame):
            raise ValueError("sensor association frame identities or timestamp order differ")
        # The pinned source computed these diagnostics from groundtruth.txt.
        # When retained, check their time geometry without inventing new poses.
        pose = association.get("pose")
        if pose is not None:
            keys = ("left_timestamp", "right_timestamp", "interval_seconds",
                    "interpolation_fraction")
            values = [pose.get(key) for key in keys] if isinstance(pose, dict) else []
            if len(values) != 4 or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) for value in values
            ):
                raise ValueError("sensor pose interpolation diagnostics must be finite")
            left, right, interval, fraction = values
            timestamp = float(frame["depth_timestamp"])
            expected_fraction = (timestamp - left) / (right - left) if right > left else 0.0
            if (not left <= timestamp <= right or interval != right - left
                    or not 0 <= interval <= manifest["max_pose_bracket_seconds"]
                    or not 0 <= fraction <= 1
                    or not math.isclose(fraction, expected_fraction, rel_tol=0, abs_tol=1e-12)):
                raise ValueError(
                    "sensor pose interpolation does not bracket the selected depth time"
                )


def _validate_report_provenance(reports, current_provenance=None):
    """Bind every scene/configuration to source, data, protocol and actual runtime."""
    cases, signatures, anchor_hashes = _cases(), [], {}
    expected = {(scene, case) for scene in SCENE_IDS for case in cases}
    if set(reports) != expected:
        raise ValueError("all three scenes and four conditions are required")
    for (scene, case_id), report in reports.items():
        case = cases[case_id]
        if (report.get("scene_id") != scene or report.get("case") != case
                or report.get("protocol") != captured_protocol()
                or report.get("protocol_sha256") != captured_protocol_sha256()
                or report.get("protocol_version") != captured_protocol()["protocol_version"]):
            raise ValueError("case report does not match the fixed captured protocol")
        provenance = report["provenance"]
        if provenance.get("working_tree_dirty") is not False:
            raise ValueError("case source checkout must be clean")
        if any(not provenance.get(key) for key in _PROVENANCE_KEYS[:-1]):
            raise ValueError("case source/package/run provenance must be present")
        signatures.append({key: provenance[key] for key in _PROVENANCE_KEYS})
        metadata = report["model_metadata"]
        if (report.get("status") != "completed" or report.get("passed") is not True
                or report.get("model_inference_executed") is not True
                or metadata.get("input_modalities") != case["input_modalities"]
                or metadata.get("metric_scale_verified") is not False):
            raise ValueError("case actual inference/modality/metric-scale contract differs")
        seconds, rss = report.get("inference_seconds"), report.get("process_peak_rss_bytes")
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds <= 0
                or isinstance(rss, bool) or not isinstance(rss, Integral) or rss <= 0):
            raise ValueError("completed case must retain finite timing and positive peak RSS")
        _validate_runtime(report)
        manifest = report["dataset_manifest"]
        if manifest != scene_manifest(scene):
            raise ValueError("case dataset manifest differs from the pinned public fixture")
        _validate_sensor_provenance(report, manifest, case)
        hashes = metadata["input_sha256"]
        if len(hashes) != len(case["frame_indices"]):
            raise ValueError("input identity count differs from fixed case")
        for frame, digest in zip(case["frame_indices"], hashes, strict=True):
            expected_hash = manifest["members"][manifest["frames"][frame]["rgb_path"]]["sha256"]
            if digest != expected_hash:
                raise ValueError("model input hash differs from the pinned dataset manifest")
        anchor_hashes.setdefault(scene, []).append(hashes[:2])
    if any(signature != signatures[0] for signature in signatures):
        raise ValueError("case source/package/run provenance differs")
    if current_provenance is not None:
        current = {key: current_provenance[key] for key in _PROVENANCE_KEYS}
        if current != signatures[0]:
            raise ValueError("case source/package/run does not match the current summary")
    if any(any(value != values[0] for value in values) for values in anchor_hashes.values()):
        raise ValueError("anchor RGB identities differ between conditions of a scene")
    return {
        "all_case_provenance_identical": True, "compared_fields": list(_PROVENANCE_KEYS),
        "all_manifests_and_input_hashes_pinned": True,
        "all_runtimes_and_weights_pinned": True,
        "all_sensor_reference_identities_pinned": True, "condition_count": len(reports),
    }


def _load_case(report_path, report, *, include_all_views=False):
    """Hash both archives before loading; validate every view, not only anchors."""
    import numpy as np

    from printforge.evaluation.captured_geometry import (
        camera_points_from_world,
        reference_camera_points,
    )

    root, bundles = report_path.parent, report.get("bundles", [])
    if (len(bundles) != 2
            or {item["file"] for item in bundles} != {"predictions.npz", "evaluation.npz"}):
        raise ValueError("each case must bind both prediction and evaluation bundles")
    for item in bundles:
        path = root / item["file"]
        if (path.stat().st_size != item["bytes"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]):
            raise ValueError("case bundle checksum mismatch")
    camera_spec = report["dataset_manifest"]["camera"]
    camera = CameraIntrinsics(**{key: camera_spec[key]
                                 for key in ("fx", "fy", "cx", "cy", "width", "height")})
    width, height = report["case"]["expected_output_wh"]
    shape, views = (height, width), []
    frames = report["case"]["frame_indices"]
    if len(report["evaluation"]["views"]) != len(frames):
        raise ValueError("evaluation view count differs from fixed case")
    with np.load(root / "predictions.npz", allow_pickle=False) as predictions, np.load(
        root / "evaluation.npz", allow_pickle=False,
    ) as evaluation:
        for i, frame in enumerate(frames):
            ids = evaluation[f"view_{i}_raw_pixel_ids"]
            reference = evaluation[f"view_{i}_reference_depth"]
            reference_points = evaluation[f"view_{i}_reference_camera_points"]
            reference_pose = evaluation[f"view_{i}_reference_world_from_camera"]
            prediction = predictions[f"view_{i}_depth"]
            mask = predictions[f"view_{i}_valid_mask"]
            pointmap = predictions[f"view_{i}_pointmap"]
            pose = predictions[f"view_{i}_world_from_camera"]
            confidence = predictions[f"view_{i}_confidence"]
            intrinsics = predictions[f"view_{i}_intrinsics"]
            scalar_arrays = (ids, reference, prediction, mask, confidence)
            if (any(array.shape != shape for array in scalar_arrays)
                    or reference_points.shape != (*shape, 3) or pointmap.shape != (*shape, 3)
                    or pose.shape != (4, 4) or reference_pose.shape != (4, 4)
                    or intrinsics.shape != (3, 3)):
                raise ValueError("case bundle shape differs from the fixed resolution")
            if (not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0
                    or ids.max() >= camera.width * camera.height
                    or np.unique(ids).size != ids.size or mask.dtype != np.bool_):
                raise ValueError("case source pixel IDs or prediction mask are invalid")
            if (not np.isfinite(reference).all() or (reference < 0).any()
                    or not np.isfinite(confidence).all()
                    or (confidence < 0).any() or (confidence > 1).any()
                    or not np.isfinite(intrinsics).all()
                    or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0):
                raise ValueError("case reference, confidence or camera intrinsics are invalid")
            validate_world_from_camera(reference_pose)
            validate_world_from_camera(pose)
            expected_points = reference_camera_points(reference, ids, camera)
            if not np.array_equal(expected_points, reference_points, equal_nan=True):
                raise ValueError("reference camera points differ from original sensor pixel rays")
            audit = report["evaluation"]["views"][i]["preprocessing_audit"]
            if (audit["source_pixel_count"] != camera.width * camera.height
                    or audit["sampled_pixel_count"] != width * height
                    or audit["rgb_only_and_known_k_pixels_identical"] is not True
                    or hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
                    != audit["raw_pixel_ids_sha256"]):
                raise ValueError("case source pixel trace differs from its preprocessing audit")
            if report["evaluation"]["views"][i]["frame_index"] != frame:
                raise ValueError("evaluation frame order differs from fixed case")
            camera_points = camera_points_from_world(pointmap, pose)
            usable = mask & np.isfinite(prediction) & (prediction > 0)
            if (not np.isfinite(camera_points[usable]).all()
                    or (camera_points[usable, 2] <= 0).any()):
                raise ValueError("valid model predictions contain invalid camera-frame points")
            views.append({
                "raw_pixel_ids": ids, "reference": reference, "prediction": prediction,
                "mask": mask, "reference_points": reference_points,
                "prediction_points": camera_points, "reference_pose": reference_pose,
                "prediction_pose": pose,
            })
    return views if include_all_views else views[:2]


def _indexed_view(view):
    import numpy as np

    ids = np.asarray(view["raw_pixel_ids"])
    if (ids.ndim != 2 or not ids.size or not np.issubdtype(ids.dtype, np.integer)
            or (ids < 0).any() or np.unique(ids).size != ids.size):
        raise ValueError("raw pixel IDs must be a nonempty injective nonnegative integer grid")
    result = {}
    for key in ("reference", "prediction", "mask"):
        array = np.asarray(view[key])
        if array.shape != ids.shape:
            raise ValueError("comparison arrays must have identical grid shapes")
        if key == "mask" and not np.isin(array, [False, True]).all():
            raise ValueError("prediction mask must be boolean or zero/one")
        result[key] = array.reshape(-1)
    if (not np.isfinite(result["reference"]).all() or (result["reference"] < 0).any()):
        raise ValueError("captured sensor reference must be finite and nonnegative")
    for key in ("reference_points", "prediction_points"):
        array = np.asarray(view[key], dtype=np.float64)
        if array.shape != (*ids.shape, 3):
            raise ValueError("comparison points must have one XYZ triplet per pixel")
        result[key] = array.reshape(-1, 3)
    for key in ("reference_pose", "prediction_pose"):
        result[key] = np.asarray(validate_world_from_camera(view[key]), dtype=np.float64)
    order = np.argsort(ids, axis=None)
    result["ids"] = ids.reshape(-1)[order]
    for key in ("reference", "prediction", "mask", "reference_points", "prediction_points"):
        result[key] = result[key][order]
    return result


def exact_scene_comparison(case_views: dict, *, original_width=640) -> dict:
    """Shared sensor sampling and four-condition validity, without fitted geometry."""
    import numpy as np

    from printforge.evaluation.captured_geometry import (
        observed_surface_diagnostics,
        paired_point_diagnostics,
        sampled_anchor_cloud,
    )

    expected = list(_cases())
    if set(case_views) != set(expected):
        raise ValueError("complete four-case protocol is required for scene comparison")
    if any(len(views) != 2 for views in case_views.values()):
        raise ValueError("scene comparison requires exactly two anchor frames")
    indexed = {case: [_indexed_view(view) for view in case_views[case]] for case in expected}
    aligned = {case: [] for case in expected}
    shared_masks, reference_masks, ids_by_view, domains = [], [], [], []
    protocol = captured_protocol()
    max_depth = protocol["reference_max_depth_m"]
    surface_spec = protocol["observed_surface"]
    for frame in (0, 1):
        common_ids = indexed[expected[0]][frame]["ids"]
        for case in expected[1:]:
            common_ids = np.intersect1d(common_ids, indexed[case][frame]["ids"], assume_unique=True)
        if not common_ids.size:
            raise ValueError("fixed conditions have no common original sensor samples")
        reference, reference_points, reference_pose = None, None, None
        masks = []
        for case in expected:
            view = indexed[case][frame]
            positions = np.searchsorted(view["ids"], common_ids)
            selected = {key: view[key][positions] for key in (
                "reference", "prediction", "mask", "reference_points", "prediction_points",
            )}
            selected.update({key: view[key] for key in ("reference_pose", "prediction_pose")})
            if reference is None:
                reference, reference_points = selected["reference"], selected["reference_points"]
                reference_pose = selected["reference_pose"]
            elif (not np.array_equal(reference, selected["reference"])
                    or not np.array_equal(reference_points, selected["reference_points"],
                                          equal_nan=True)
                    or not np.array_equal(reference_pose, selected["reference_pose"])):
                raise ValueError("same source pixels have inconsistent sensor geometry or poses")
            own_mask = (selected["mask"].astype(bool) & np.isfinite(selected["prediction"])
                        & (selected["prediction"] > 0)
                        & np.isfinite(selected["prediction_points"]).all(axis=-1)
                        & (selected["prediction_points"][:, 2] > 0))
            selected["own_mask"] = own_mask
            masks.append(own_mask)
            aligned[case].append(selected)
        reference_mask = (reference > 0) & (reference <= max_depth)
        if not np.isfinite(reference_points[reference_mask]).all():
            raise ValueError("valid sensor pixels contain invalid camera-frame points")
        shared = np.logical_and.reduce(masks)
        pairs = int((shared & reference_mask).sum())
        reference_count = int(reference_mask.sum())
        domains.append({
            "frame_index": frame, "common_sample_pixels": int(common_ids.size),
            "native_sample_pixels_by_case": {
                case: int(indexed[case][frame]["ids"].size) for case in expected
            },
            "sensor_valid_common_sample_pixels": reference_count,
            "all_case_valid_prediction_pixels": pairs,
            "all_case_prediction_coverage": pairs / reference_count if reference_count else 0.0,
            "sample_ids_sha256": hashlib.sha256(common_ids.astype("<i8").tobytes()).hexdigest(),
        })
        shared_masks.append(shared)
        reference_masks.append(reference_mask)
        ids_by_view.append(common_ids.reshape(1, -1))
    if any(domain["all_case_valid_prediction_pixels"] == 0 for domain in domains):
        raise ValueError("each anchor frame requires shared valid sensor/prediction pairs")
    ref_depth = np.concatenate([view["reference"] for view in aligned[expected[0]]])
    ref_points = np.concatenate([view["reference_points"] for view in aligned[expected[0]]])
    shared_mask = np.concatenate(shared_masks)
    ref_poses = [view["reference_pose"] for view in aligned[expected[0]]]
    # Reference support is sensor-only: discarded predictions remain missing
    # reference surface samples instead of disappearing from recall denominators.
    reference_cloud, reference_audit = sampled_anchor_cloud(
        [view["reference_points"].reshape(1, -1, 3) for view in aligned[expected[0]]],
        ref_poses, ids_by_view, [mask.reshape(1, -1) for mask in reference_masks],
        original_width=original_width, stride=surface_spec["raw_pixel_stride"],
        max_points=surface_spec["maximum_points_per_cloud"],
    )
    results = {}
    for case in expected:
        views = aligned[case]
        pred_depth = np.concatenate([view["prediction"] for view in views])
        pred_points = np.concatenate([view["prediction_points"] for view in views])
        own_mask = np.concatenate([view["own_mask"] for view in views])
        poses = [view["prediction_pose"] for view in views]
        prediction_cloud, prediction_audit = sampled_anchor_cloud(
            [view["prediction_points"].reshape(1, -1, 3) for view in views],
            poses, ids_by_view,
            [(shared & ref).reshape(1, -1)
             for shared, ref in zip(shared_masks, reference_masks, strict=True)],
            original_width=original_width, stride=surface_spec["raw_pixel_stride"],
            max_points=surface_spec["maximum_points_per_cloud"],
        )
        results[case] = {
            "individual_mask": depth_bias_diagnostics(
                ref_depth.reshape(1, -1), pred_depth.reshape(1, -1), own_mask.reshape(1, -1),
                max_reference_m=max_depth,
            ),
            "all_case_common_mask": depth_bias_diagnostics(
                ref_depth.reshape(1, -1), pred_depth.reshape(1, -1), shared_mask.reshape(1, -1),
                max_reference_m=max_depth,
            ),
            "individual_camera_points": paired_point_diagnostics(
                ref_points, pred_points, own_mask, max_reference_m=max_depth,
            ),
            "common_camera_points": paired_point_diagnostics(
                ref_points, pred_points, shared_mask, max_reference_m=max_depth,
            ),
            "relative_pose": relative_pose_diagnostics(ref_poses, poses),
            "observed_surface": observed_surface_diagnostics(
                reference_cloud, prediction_cloud, thresholds_m=surface_spec["thresholds_m"],
            ),
            "observed_surface_sampling": {
                "reference": reference_audit, "prediction": prediction_audit,
                "reference_mask": "all valid sensor samples in common source sampling domain",
                "prediction_mask": "four-case common valid predictions and valid sensor samples",
            },
        }
    return {
        "anchor_frame_indices": [0, 1], "frame_domains": domains, "cases": results,
        "contrasts": _metric_contrasts({case: _scalar_metrics(value)
                                        for case, value in results.items()}),
        "sampling_alignment": "identical original sensor pixel IDs; no interpolation",
        "point_reference": "original source-pixel camera rays and measured camera-Z",
        "point_prediction": "actual learned-ray world pointmap transformed into camera frame",
        "pose_alignment": "own first camera frame; no fitted transform or scale",
        "observed_surface_scope": "sampled visible sensor surfaces; not full-object completeness",
    }


def _scalar_metrics(metrics):
    depth, points = metrics["all_case_common_mask"], metrics["common_camera_points"]
    pose, surface = metrics["relative_pose"]["aggregate"], metrics["observed_surface"]
    result = {
        "depth_mae_m": depth["mae_m"], "depth_rmse_m": depth["rmse_m"],
        "depth_signed_bias_m": depth["mean_signed_error_m"],
        "camera_point_mean_m": points["mean_m"], "camera_point_rmse_m": points["rmse_m"],
        "individual_prediction_coverage": metrics["individual_mask"]["prediction_coverage"],
        "common_prediction_coverage": depth["prediction_coverage"],
        "relative_rotation_error_deg": pose["rotation_mean_error_deg"],
        "relative_translation_error_m": pose["translation_mean_error_m"],
        "observed_accuracy_mean_m": surface["accuracy"]["mean_m"],
        "observed_completeness_mean_m": surface["completeness"]["mean_m"],
    }
    for threshold in surface["thresholds"]:
        label = f"{round(threshold['threshold_m'] * 100):d}cm"
        for metric in ("precision", "recall", "f1"):
            result[f"observed_{metric}_{label}"] = threshold[metric]
    if any(value is None or not math.isfinite(value) for value in result.values()):
        raise ValueError("complete scene comparison requires finite scalar metrics")
    return result


def _metric_contrasts(values):
    return [{**contrast, "treatment_minus_control": {
        key: values[contrast["treatment"]][key] - values[contrast["control"]][key]
        for key in values[contrast["control"]]
    }} for contrast in _contrasts()]


def aggregate_scene_comparisons(scenes):
    """Give each of the three predeclared scenes exactly one third of the weight."""
    if set(scenes) != set(SCENE_IDS):
        raise ValueError("equal-scene macro aggregation requires all three fixed scenes")
    expected = set(_cases())
    if any(set(scene["cases"]) != expected for scene in scenes.values()):
        raise ValueError("macro aggregation requires every fixed condition in every scene")
    scalar = {scene: {case: _scalar_metrics(value) for case, value in result["cases"].items()}
              for scene, result in scenes.items()}
    macro, ranges = {}, {}
    for case in _cases():
        keys = scalar[SCENE_IDS[0]][case]
        macro[case] = {key: math.fsum(scalar[scene][case][key] for scene in SCENE_IDS)
                       / len(SCENE_IDS) for key in keys}
        ranges[case] = {key: {
            "minimum": min(scalar[scene][case][key] for scene in SCENE_IDS),
            "maximum": max(scalar[scene][case][key] for scene in SCENE_IDS),
            "values_by_scene": {scene: scalar[scene][case][key] for scene in SCENE_IDS},
        } for key in keys}
    return {
        "aggregation": "arithmetic mean of scene-level metrics; equal weight for each fixed scene",
        "scene_count": len(SCENE_IDS), "scene_weights": {scene: 1 / 3 for scene in SCENE_IDS},
        "macro_cases": macro, "scene_ranges": ranges, "macro_contrasts": _metric_contrasts(macro),
        "uncertainty": "descriptive three-scene results; no confidence interval or held-out claim",
    }


def _compact_case(report):
    evaluation = report.get("evaluation", {})
    return {
        "status": report.get("status"), "passed": report.get("passed", False),
        "stage": report.get("stage"), "failure": report.get("failure"),
        "inference_seconds": report.get("inference_seconds"),
        "process_peak_rss_bytes": report.get("process_peak_rss_bytes"),
        "native_anchor_depth": evaluation.get("native_anchor_depth"),
        "native_all_view_depth": evaluation.get("native_all_view_depth"),
        "relative_pose": evaluation.get("relative_pose"),
        "output_views": report.get("output_views"), "evaluation_views": evaluation.get("views"),
        "raw_topology": report.get("reconstruction", {}).get("raw_topology"),
        "bundles": report.get("bundles"),
    }


def _write_tables(output, report):
    rows = []
    comparison = report.get("comparison", {})
    for scene, result in comparison.get("scenes", {}).items():
        for case, metrics in result["cases"].items():
            case_report = report["cases"][scene][case]
            rows.append({
                "scene": scene, "case": case, **_scalar_metrics(metrics),
                "inference_seconds": case_report["inference_seconds"],
                "peak_rss_gib": case_report["process_peak_rss_bytes"] / 1024 ** 3,
            })
    for case, values in comparison.get("aggregate", {}).get("macro_cases", {}).items():
        rows.append({"scene": "equal_scene_macro", "case": case, **values,
                     "inference_seconds": None, "peak_rss_gib": None})
    fields = list(rows[0]) if rows else ["scene", "case", "depth_mae_m", "camera_point_mean_m"]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Phase 2.4 captured multi-scene geometry", "",
        f"Status: **{report['status']}**. Protocol SHA-256: `{captured_protocol_sha256()}`.", "",
        "Three fixed scenes, all four 518-resolution conditions, anchor frames 0/1.",
        "Depth and 3D errors use the same sensor pixels and four-case common prediction mask.",
        "3D reference points use original sensor pixel rays; predicted points retain learned rays.",
        "No scale or pose fitting. Surface recall covers sampled visible sensor surfaces only.",
        "Individual coverage, all scene results and all four paired contrasts are retained.", "",
    ]
    if rows:
        lines += [
            "| Scene | Condition | Depth MAE m | Camera XYZ mean m | Pose translation m | "
            "Observed accuracy m | Observed recall 5 cm | Observed F1 5 cm | Coverage |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        keys = ("depth_mae_m", "camera_point_mean_m", "relative_translation_error_m",
                "observed_accuracy_mean_m", "observed_recall_5cm", "observed_f1_5cm",
                "individual_prediction_coverage")
        for row in rows:
            cells = [f"{row[key]:.6f}" for key in keys]
            lines.append(f"| {row['scene']} | {row['case']} | " + " | ".join(cells) + " |")
        lines += ["", "Macro rows weight each scene equally; they are not pixel-pooled metrics.",
                  "The JSON retains per-scene ranges and every factor contrast, including losses."]
    else:
        lines += ["No complete comparison was computed.", "", json.dumps(report.get("failure", {}))]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _reject_nonfinite_json(token):
    raise ValueError(f"case report contains nonfinite JSON number: {token}")


def summarize_captured(inputs: Path, output: Path) -> dict:
    """Missing, stale, duplicate or corrupt results never shrink the protocol."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "protocol_version": captured_protocol()["protocol_version"],
        "protocol_sha256": captured_protocol_sha256(), "provenance": _provenance(),
        "status": "incomplete", "passed": False, "cases": {scene: {} for scene in SCENE_IDS},
    }
    expected = {(scene, case) for scene in SCENE_IDS for case in _cases()}
    reports, paths = {}, {}
    try:
        for path in sorted(Path(inputs).rglob("report.json")):
            report = json.loads(
                path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json,
            )
            scene, case = report.get("scene_id"), report.get("case", {}).get("case_id")
            key = (scene, case)
            if key not in expected:
                continue
            if key in reports:
                raise ValueError(f"duplicate report for fixed scene/condition {scene}/{case}")
            reports[key], paths[key] = report, path
            result["cases"][scene][case] = _compact_case(report)
        missing = sorted(expected - set(reports))
        failed = sorted(key for key, report in reports.items() if report.get("passed") is not True)
        if missing or failed:
            result["failure"] = {
                "missing_conditions": ["/".join(key) for key in missing],
                "failed_conditions": ["/".join(key) for key in failed],
            }
        else:
            result["provenance_checks"] = _validate_report_provenance(reports, result["provenance"])
            scenes = {}
            for scene in SCENE_IDS:
                scenes[scene] = exact_scene_comparison({
                    case: _load_case(paths[(scene, case)], reports[(scene, case)])
                    for case in _cases()
                }, original_width=scene_manifest(scene)["camera"]["width"])
            result["comparison"] = {
                "scenes": scenes, "aggregate": aggregate_scene_comparisons(scenes),
            }
            result["passed"], result["status"] = True, "completed"
    except Exception as exc:
        result["status"] = "failed_summary_validation"
        result["failure"] = {"type": type(exc).__name__, "message": str(exc)}
    (output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    _write_tables(output, result)
    return result
