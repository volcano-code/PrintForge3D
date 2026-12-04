"""Matched raw and explicitly constrained geometry on fixed captured scenes.

The constrained measurements are reference-derived simulations. A reproduced
input baseline is not an independent quality test, and the original outputs
and their provenance remain separately identifiable throughout the report.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path

from printforge.datasets.tum_scenes import SCENE_IDS, scene_manifest
from printforge.evaluation.captured_protocol import CASE_IDS as CAPTURED_CASE_IDS
from printforge.evaluation.captured_summary import (
    _PROVENANCE_KEYS,
    _compact_case,
    _indexed_view,
    _load_case,
    _reject_nonfinite_json,
    _scalar_metrics,
    _validate_report_provenance,
    _validate_runtime,
    _validate_sensor_provenance,
)
from printforge.evaluation.metric_protocol import (
    BASE_CASE_IDS,
    MEASUREMENT_SOURCE,
    NATIVE_CASE_IDS,
    metric_protocol,
    metric_protocol_sha256,
    metric_scenarios,
    native_case,
)
from printforge.evaluation.model_diagnostics import (
    depth_bias_diagnostics,
    relative_pose_diagnostics,
)
from printforge.evaluation.visibility_benchmark import _provenance


def _scenario_specs(*, secondary=False):
    return {spec["scenario_id"]: spec for spec in metric_scenarios()
            if not secondary or spec["view_count"] == 4}


def _annotate_constraint(metrics, spec):
    """Do not inherit 'uncorrected' annotations for externally scaled arrays."""
    mode = spec["mode"]
    constrained = mode == "baseline"
    label = "one supplied RGB-time camera baseline length" if constrained else "none"

    def annotate(value):
        if isinstance(value, dict):
            if "scale_alignment" in value:
                value["scale_alignment"] = label
            if "prediction_correction_applied" in value:
                value["prediction_correction_applied"] = constrained
            for item in value.values():
                annotate(item)
        elif isinstance(value, list):
            for item in value:
                annotate(item)

    for name in ("individual_mask", "all_case_common_mask", "individual_camera_points",
                 "common_camera_points"):
        annotate(metrics[name])
        metrics[name]["scale_alignment"] = label
        metrics[name]["prediction_correction_applied"] = constrained
    for name in ("relative_pose", "observed_surface"):
        metrics[name]["scale_alignment"] = label
    metrics["observed_surface_sampling"]["prediction"]["scale_alignment"] = label
    metrics["constraint"] = {
        "mode": mode, "reference_derived_simulated_input": mode != "raw",
        "scale_operation_after_inference": label,
        "depth_or_point_reference_fit": False,
        "pose_inputs": spec["pose_input_frame_indices"],
        "baseline_calibration_frames": spec["baseline_calibration_frame_indices"],
        "metric_scale_verified": False,
    }


def _cloud(points, poses, ids, masks, *, anchor, frames, original_width):
    """Keep camera zero as origin even when only frames 2/3 contribute points."""
    import numpy as np

    from printforge.evaluation.captured_geometry import sampled_anchor_cloud

    surface = metric_protocol()["observed_surface"]
    # A masked placeholder supplies the original camera-0 pose without adding
    # any observation. This also retains the shared bounded sampling helper.
    cloud, audit = sampled_anchor_cloud(
        [np.array([[[0., 0., 1.]]])] + [p.reshape(1, -1, 3) for p in points],
        [anchor] + poses,
        [np.zeros((1, 1), dtype=np.int64)] + [v.reshape(1, -1) for v in ids],
        [np.zeros((1, 1), dtype=bool)] + [m.reshape(1, -1) for m in masks],
        original_width=original_width, stride=surface["raw_pixel_stride"],
        max_points=surface["maximum_points_per_cloud"],
    )
    audit.update(
        origin_frame_index=0, contributing_frame_indices=list(frames),
        first_entry_is_masked_origin_placeholder=True,
    )
    return cloud, audit


def exact_metric_comparison(scenario_views: dict, *, secondary=False, original_width=640):
    """Compare eight anchor scenarios or four unconditioned-output-view scenarios."""
    import numpy as np

    from printforge.evaluation.captured_geometry import (
        observed_surface_diagnostics,
        paired_point_diagnostics,
    )

    specs = _scenario_specs(secondary=secondary)
    if set(scenario_views) != set(specs):
        raise ValueError("complete fixed metric scenario inventory is required")
    if any(len(scenario_views[name]) != spec["view_count"] for name, spec in specs.items()):
        raise ValueError("metric scenario view count differs from its fixed input case")
    frames = (2, 3) if secondary else (0, 1)
    names = list(specs)
    indexed = {name: [_indexed_view(view) for view in scenario_views[name]] for name in names}
    reference_origin = indexed[names[0]][0]["reference_pose"]
    if any(not np.array_equal(indexed[name][0]["reference_pose"], reference_origin)
           for name in names):
        raise ValueError("original camera-zero sensor poses differ across scenarios")
    aligned = {name: [] for name in names}
    ids_by_frame, reference_masks, shared_masks, domains = [], [], [], []
    maximum = metric_protocol()["reference_max_depth_m"]
    for frame in frames:
        ids = indexed[names[0]][frame]["ids"]
        for name in names[1:]:
            ids = np.intersect1d(ids, indexed[name][frame]["ids"], assume_unique=True)
        if not ids.size:
            raise ValueError("metric scenarios have no common original sensor samples")
        first, masks = None, []
        for name in names:
            view = indexed[name][frame]
            positions = np.searchsorted(view["ids"], ids)
            selected = {key: view[key][positions] for key in (
                "reference", "prediction", "mask", "reference_points", "prediction_points",
            )}
            selected.update({key: view[key] for key in ("reference_pose", "prediction_pose")})
            if first is None:
                first = selected
            elif any(not np.array_equal(first[key], selected[key], equal_nan=True)
                     for key in ("reference", "reference_points", "reference_pose")):
                raise ValueError("same original pixels have inconsistent sensor geometry or poses")
            own = (selected["mask"].astype(bool) & np.isfinite(selected["prediction"])
                   & (selected["prediction"] > 0)
                   & np.isfinite(selected["prediction_points"]).all(axis=-1)
                   & (selected["prediction_points"][:, 2] > 0))
            selected["own_mask"] = own
            masks.append(own)
            aligned[name].append(selected)
        reference_mask = (first["reference"] > 0) & (first["reference"] <= maximum)
        if not np.isfinite(first["reference_points"][reference_mask]).all():
            raise ValueError("valid reference sample contains unavailable camera points")
        shared = np.logical_and.reduce(masks)
        count, pairs = int(reference_mask.sum()), int((shared & reference_mask).sum())
        if pairs == 0:
            raise ValueError("every evaluated frame requires shared valid sensor/prediction pairs")
        domains.append({
            "frame_index": frame, "common_sample_pixels": int(ids.size),
            "native_sample_pixels_by_case": {
                name: int(indexed[name][frame]["ids"].size) for name in names
            },
            "sensor_valid_common_sample_pixels": count,
            "all_case_valid_prediction_pixels": pairs,
            "all_case_prediction_coverage": pairs / count,
            "sample_ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        })
        ids_by_frame.append(ids)
        reference_masks.append(reference_mask)
        shared_masks.append(shared)
    reference_views = aligned[names[0]]
    ref_depth = np.concatenate([v["reference"] for v in reference_views])
    ref_points = np.concatenate([v["reference_points"] for v in reference_views])
    shared_mask = np.concatenate(shared_masks)
    ref_poses = [v["reference_pose"] for v in reference_views]
    reference_cloud, reference_audit = _cloud(
        [v["reference_points"] for v in reference_views], ref_poses,
        ids_by_frame, reference_masks, anchor=reference_origin,
        frames=frames, original_width=original_width,
    )
    results = {}
    for name, spec in specs.items():
        views = aligned[name]
        depth = np.concatenate([v["prediction"] for v in views])
        points = np.concatenate([v["prediction_points"] for v in views])
        own = np.concatenate([v["own_mask"] for v in views])
        poses = [v["prediction_pose"] for v in views]
        origin = indexed[name][0]["prediction_pose"]
        prediction_cloud, prediction_audit = _cloud(
            [v["prediction_points"] for v in views], poses, ids_by_frame,
            [a & b for a, b in zip(shared_masks, reference_masks, strict=True)],
            anchor=origin, frames=frames, original_width=original_width,
        )
        # The primary pair contains camera zero already; secondary motion is
        # still measured against camera zero, never re-anchored on camera two.
        pose_refs = [reference_origin] + ref_poses if secondary else ref_poses
        pose_preds = [origin] + poses if secondary else poses
        result = {
            "individual_mask": depth_bias_diagnostics(
                ref_depth.reshape(1, -1), depth.reshape(1, -1), own.reshape(1, -1),
                max_reference_m=maximum,
            ),
            "all_case_common_mask": depth_bias_diagnostics(
                ref_depth.reshape(1, -1), depth.reshape(1, -1), shared_mask.reshape(1, -1),
                max_reference_m=maximum,
            ),
            "individual_camera_points": paired_point_diagnostics(
                ref_points, points, own, max_reference_m=maximum,
            ),
            "common_camera_points": paired_point_diagnostics(
                ref_points, points, shared_mask, max_reference_m=maximum,
            ),
            "relative_pose": relative_pose_diagnostics(pose_refs, pose_preds),
            "observed_surface": observed_surface_diagnostics(
                reference_cloud, prediction_cloud,
                thresholds_m=metric_protocol()["observed_surface"]["thresholds_m"],
            ),
            "observed_surface_sampling": {
                "reference": reference_audit, "prediction": prediction_audit,
                "reference_mask": "all sensor-valid samples in the common original-pixel domain",
                "prediction_mask": "all-scenario valid mask intersected with sensor validity",
            },
            "motion_interpretation": (
                "cameras 2/3 were not supplied as pose hints; relative to original camera zero"
                if secondary else "constraint-pair diagnostic; not independent acceptance"
            ),
        }
        result["relative_pose"]["evaluated_original_frame_indices"] = list(frames)
        _annotate_constraint(result, spec)
        results[name] = result
    return {
        "evaluated_frame_indices": list(frames), "origin_frame_index": 0,
        "frames_not_supplied_as_pose_inputs": secondary,
        "frame_domains": domains, "cases": results,
        "contrasts": _contrasts({name: _scalar_metrics(value) for name, value in results.items()}),
        "sampling_alignment": "same original sensor pixel IDs; no reference interpolation",
        "pose_alignment": "original camera zero; no fitted rotation or translation",
        "scale_constraints": "raw/native output unchanged; baseline uses one supplied distance",
        "observed_surface_scope": "sampled visible sensor points, not full object or mesh quality",
        "training_holdout_established": False,
    }


def _contrasts(values):
    pairs = []
    for count in (2, 4):
        suffix = f"_518_{count}v"
        for control, treatment in (
            ("raw", "baseline"), ("raw", "pose_geometry_only"),
            ("pose_geometry_only", "pose_metric"), ("baseline", "pose_metric"),
        ):
            if control + suffix in values and treatment + suffix in values:
                pairs.append((control + suffix, treatment + suffix))
    for mode in ("raw", "baseline", "pose_geometry_only", "pose_metric"):
        if f"{mode}_518_2v" in values and f"{mode}_518_4v" in values:
            pairs.append((f"{mode}_518_2v", f"{mode}_518_4v"))
    return [{"control": control, "treatment": treatment, "treatment_minus_control": {
        key: values[treatment][key] - values[control][key] for key in values[control]
    }} for control, treatment in pairs]


def aggregate_metric_scenes(scenes, *, secondary=False):
    """Use one third per scene, retaining every scenario and its scene range."""
    names = _scenario_specs(secondary=secondary)
    if set(scenes) != set(SCENE_IDS):
        raise ValueError("metric macro aggregation requires all three fixed scenes")
    if any(set(value["cases"]) != set(names) for value in scenes.values()):
        raise ValueError("metric macro aggregation requires every fixed scenario")
    scalar = {scene: {name: _scalar_metrics(value) for name, value in result["cases"].items()}
              for scene, result in scenes.items()}
    means, ranges = {}, {}
    for name in names:
        keys = scalar[SCENE_IDS[0]][name]
        means[name] = {key: math.fsum(scalar[scene][name][key] for scene in SCENE_IDS) / 3
                       for key in keys}
        ranges[name] = {key: {
            "minimum": min(scalar[scene][name][key] for scene in SCENE_IDS),
            "maximum": max(scalar[scene][name][key] for scene in SCENE_IDS),
            "values_by_scene": {scene: scalar[scene][name][key] for scene in SCENE_IDS},
        } for key in keys}
    return {
        "aggregation": "equal arithmetic mean of scene metrics; RMSE is mean scene RMSE",
        "scene_weights": {scene: 1 / 3 for scene in SCENE_IDS}, "scene_count": 3,
        "macro_cases": means, "scene_ranges": ranges, "macro_contrasts": _contrasts(means),
        "uncertainty": "three descriptive public scenes; training overlap unknown",
    }


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_calibration(report):
    """Bind the K controls and native arms to identical recorded preprocessing."""
    case, metadata = report["case"], report["model_metadata"]
    camera = scene_manifest(report["scene_id"])["camera"]
    count = len(case["frame_indices"])
    width, height = case["expected_output_wh"]
    original = [[camera["fx"], 0.0, camera["cx"]],
                [0.0, camera["fy"], camera["cy"]], [0.0, 0.0, 1.0]]
    expected = {
        "resize_mode": "fixed_mapping", "resolution": 518, "size": None,
        "norm_type": "dinov2", "mask_edges": True,
        "preprocessing_function": "preprocess_inputs",
        "input_intrinsics_are_conditioning_priors": True,
        "input_intrinsics": [original for _ in range(count)],
        "input_calibration_shapes_hw": [[camera["height"], camera["width"]]
                                        for _ in range(count)],
        "processed_shapes_hw": [[height, width] for _ in range(count)],
    }
    if any(key not in metadata or _canonical(metadata[key]) != _canonical(value)
           for key, value in expected.items()):
        raise ValueError("actual calibrated preprocessing differs from fixed RGB/K conditions")
    views = report.get("evaluation", {}).get("views", [])
    processed = metadata.get("processed_input_intrinsics")
    if not isinstance(processed, list) or len(processed) != count or len(views) != count:
        raise ValueError("processed calibration count differs from evaluated input views")
    for matrix, view in zip(processed, views, strict=True):
        reference = view.get("preprocessing_audit", {}).get("reference_intrinsics", {})
        if (reference.get("width") != width or reference.get("height") != height
                or reference.get("model") != "PINHOLE" or reference.get("distortion") != []
                or any(key not in reference for key in ("fx", "fy", "cx", "cy"))):
            raise ValueError("processed calibration audit must describe the fixed pinhole grid")
        expected_matrix = [[reference["fx"], 0.0, reference["cx"]],
                           [0.0, reference["fy"], reference["cy"]], [0.0, 0.0, 1.0]]
        if _canonical(matrix) != _canonical(expected_matrix):
            raise ValueError("actual processed K differs from the sensor preprocessing audit")


def _validate_metric_inputs(path, report):
    """Reconstruct RGB-time hints from the original, hash-pinned trajectory."""
    import numpy as np

    from printforge.evaluation.metric_inputs import metric_pose_inputs_from_source

    bundles = report.get("input_bundles", [])
    expected = {"metric_inputs.json", "groundtruth.txt"}
    if (len(bundles) != 2 or {item.get("file") for item in bundles} != expected):
        raise ValueError("native report must bind metric_inputs.json and original groundtruth.txt")
    root = path.parent
    for bundle in bundles:
        file = root / bundle["file"]
        if (file.stat().st_size != bundle.get("bytes")
                or hashlib.sha256(file.read_bytes()).hexdigest() != bundle.get("sha256")):
            raise ValueError("native metric input bundle size or checksum mismatch")
    case = report["case"]
    poses, expected_record = metric_pose_inputs_from_source(
        (root / "groundtruth.txt").read_bytes(), report["scene_id"],
        frame_indices=tuple(case["frame_indices"]),
    )
    stored_record = json.loads(
        (root / "metric_inputs.json").read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_json,
    )
    if (_canonical(stored_record) != _canonical(expected_record)
            or _canonical(report.get("metric_inputs")) != _canonical(expected_record)):
        raise ValueError("native metric input record differs from pinned RGB-time trajectory")
    conditioning = report["model_metadata"].get("pose_conditioning", {})
    expected_processed = [
        None if pose is None else np.asarray(pose, dtype=np.float32).tolist() for pose in poses
    ]
    expected_conditioning = {
        "input_camera_poses": poses, "processed_camera_poses": expected_processed,
        "pose_scale_is_metric": case["pose_scale_is_metric"],
        "processed_is_metric_scale": [
            case["pose_scale_is_metric"] if pose is not None else None for pose in poses
        ],
        "supplied_view_indices": [0, 1], "camera_convention": "OpenCV cam2world",
        "output_poses_are_predictions": True,
    }
    if _canonical(conditioning) != _canonical(expected_conditioning):
        raise ValueError("actual native pose inputs or metric-scale flags differ from fixed hints")
    return expected_record


def _validate_native_reports(reports, paths, current_provenance):
    expected = {(scene, case) for scene in SCENE_IDS for case in NATIVE_CASE_IDS}
    if set(reports) != expected or set(paths) != expected:
        raise ValueError("all three scenes and four native pose conditions are required")
    protocol, records = metric_protocol(), {}
    signature = {key: current_provenance[key] for key in _PROVENANCE_KEYS}
    for key, report in reports.items():
        scene, case_id = key
        case = native_case(case_id)
        if (report.get("scene_id") != scene or report.get("case") != case
                or report.get("protocol") != protocol
                or report.get("protocol_sha256") != metric_protocol_sha256()
                or report.get("protocol_version") != protocol["protocol_version"]):
            raise ValueError("native case differs from fixed metric protocol")
        provenance = report.get("provenance", {})
        if (provenance.get("working_tree_dirty") is not False
                or any(not provenance.get(field) for field in _PROVENANCE_KEYS[:-1])
                or {field: provenance.get(field) for field in _PROVENANCE_KEYS} != signature):
            raise ValueError("native source/package/run provenance differs from current raw run")
        metadata = report.get("model_metadata", {})
        if (report.get("status") != "completed" or report.get("passed") is not True
                or report.get("model_inference_executed") is not True
                or metadata.get("input_modalities") != case["input_modalities"]
                or metadata.get("metric_scale_verified") is not False):
            raise ValueError("native model execution, modalities or metric verification differ")
        seconds, rss = report.get("inference_seconds"), report.get("process_peak_rss_bytes")
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds <= 0
                or isinstance(rss, bool) or not isinstance(rss, Integral) or rss <= 0):
            raise ValueError("native inference requires finite timing and positive process RSS")
        _validate_runtime(report)
        manifest = scene_manifest(scene)
        if report.get("dataset_manifest") != manifest:
            raise ValueError("native manifest differs from pinned scene")
        _validate_sensor_provenance(report, manifest, case)
        expected_separation = {
            "input_timestamp": "rgb", "evaluation_timestamp": "depth",
            "input_view_indices": [0, 1],
            "pose_free_view_indices": [i for i in range(len(case["frame_indices"]))
                                      if i not in (0, 1)],
            "sensor_depth_decoded_after_inference": True,
        }
        if report["evaluation"].get("pose_input_reference_separation") != expected_separation:
            raise ValueError("native input and evaluation pose timestamps must remain separated")
        expected_hashes = [manifest["members"][manifest["frames"][i]["rgb_path"]]["sha256"]
                           for i in case["frame_indices"]]
        if metadata.get("input_sha256") != expected_hashes:
            raise ValueError("native model RGB identities differ from the fixed source views")
        _validate_calibration(report)
        records[key] = _validate_metric_inputs(paths[key], report)
    # Hints must be identical across modes and view-count changes. Only the
    # is_metric_scale flag differs, never the supplied pose matrix values.
    for scene in SCENE_IDS:
        first = records[(scene, NATIVE_CASE_IDS[0])]
        for case_id in NATIVE_CASE_IDS[1:]:
            record = records[(scene, case_id)]
            if (record["views"] != first["views"]
                    or record["baseline_m"] != first["baseline_m"]):
                raise ValueError("native conditions of a scene supplied different pose hints")
    return records


def _scaled_views(views, baseline_m, *, image_ids):
    """Scale prediction arrays only, using a solver with no reference-depth argument."""
    import numpy as np

    from printforge.foundation_models.metric_scale import (
        baseline_scale_factor,
        scale_world_from_camera,
    )

    anchor = views[0]["prediction_pose"]
    audit = baseline_scale_factor(
        anchor, views[1]["prediction_pose"], baseline_m=baseline_m,
        image_ids=image_ids, measurement_source=MEASUREMENT_SOURCE,
        minimum_predicted_baseline_m=metric_protocol()["baseline_calibration"][
            "minimum_predicted_baseline_m"
        ],
    )
    scale = audit["scale_factor"]
    result = []
    for view in views:
        transformed = dict(view)
        with np.errstate(over="raise", invalid="raise"):
            transformed["prediction"] = np.asarray(view["prediction"], dtype=np.float64) * scale
            transformed["prediction_points"] = (
                np.asarray(view["prediction_points"], dtype=np.float64) * scale
            )
        transformed["prediction_pose"] = np.asarray(scale_world_from_camera(
            view["prediction_pose"], scale_factor=scale, anchor_world_from_camera=anchor,
        ), dtype=np.float64)
        result.append(transformed)
    return result, audit


def _fast_pair_metrics(views, masks, frames, multiplier):
    """Fixed-mask sensitivity without NN recomputation or a reference-derived fit."""
    import numpy as np

    refs, preds, reference_points, points = [], [], [], []
    maximum = metric_protocol()["reference_max_depth_m"]
    for frame, mask in zip(frames, masks, strict=True):
        view = views[frame]
        paired = (mask & np.isfinite(view["reference"]) & (view["reference"] > 0)
                  & (view["reference"] <= maximum))
        refs.append(view["reference"][paired])
        preds.append(view["prediction"][paired] * multiplier)
        reference_points.append(view["reference_points"][paired])
        points.append(view["prediction_points"][paired] * multiplier)
    depth_errors = np.concatenate(preds) - np.concatenate(refs)
    xyz_errors = np.concatenate(points) - np.concatenate(reference_points)
    if not len(depth_errors):
        raise ValueError("baseline sensitivity requires a fixed nonempty paired domain")
    return {
        "paired_valid_pixels": int(len(depth_errors)),
        "depth_mae_m": float(np.mean(np.abs(depth_errors))),
        "camera_xyz_mean_m": float(np.mean(np.linalg.norm(xyz_errors, axis=-1))),
    }


def baseline_sensitivity(scenarios, *, secondary=False):
    """Apply predeclared +/-5% measurement errors on the comparison's exact masks."""
    import numpy as np

    specs = _scenario_specs(secondary=secondary)
    if set(scenarios) != set(specs):
        raise ValueError("sensitivity requires the full fixed comparison inventory")
    frames = (2, 3) if secondary else (0, 1)
    # Real retained cases have identical image mapping. Require it instead of
    # quietly using an easier denominator than the primary intersection.
    first = scenarios[next(iter(specs))]
    masks = []
    for frame in frames:
        ids = first[frame]["raw_pixel_ids"]
        own = []
        for name in specs:
            view = scenarios[name][frame]
            if not np.array_equal(view["raw_pixel_ids"], ids):
                raise ValueError("sensitivity requires identical source-pixel grids")
            own.append(
                view["mask"].astype(bool) & np.isfinite(view["prediction"])
                & (view["prediction"] > 0)
                & np.isfinite(view["prediction_points"]).all(axis=-1)
                & (view["prediction_points"][..., 2] > 0)
            )
        masks.append(np.logical_and.reduce(own))
    multipliers = metric_protocol()["baseline_calibration"]["sensitivity_measurement_multipliers"]
    return {
        "measurement_multipliers": multipliers, "evaluated_frame_indices": list(frames),
        "mask_policy": "same original pixel grid and all-scenario valid mask as comparison",
        "case_selection_or_parameter_fit": False,
        "cases": {name: [{
            "measurement_multiplier": value,
            **_fast_pair_metrics(scenarios[name], masks, frames, value),
        } for value in multipliers] for name, spec in specs.items() if spec["mode"] == "baseline"},
    }


def _write_tables(output, report):
    rows = []
    comparison = report.get("comparison", {})
    for scope in ("anchors", "unconditioned_views"):
        section = comparison.get(scope, {})
        for scene, value in section.get("scenes", {}).items():
            rows.extend({"scope": scope, "scene": scene, "scenario": name,
                         **_scalar_metrics(metrics)} for name, metrics in value["cases"].items())
        macros = section.get("aggregate", {}).get("macro_cases", {})
        rows.extend({"scope": scope, "scene": "equal_scene_macro", "scenario": name, **metrics}
                    for name, metrics in macros.items())
    fields = list(rows[0]) if rows else ["scope", "scene", "scenario", "depth_mae_m"]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Phase 2.5 metric constraints", "",
        f"Status: **{report['status']}**. Protocol SHA-256: `{metric_protocol_sha256()}`.", "",
        "Three public scenes; additional measurements come from the reference trajectory.",
        "Raw outputs remain separate. Baseline mode adds one RGB-time distance; native modes add",
        "the same first-two RGB-time poses, toggling only their metric flag. No depth inputs.",
        "Input-pair pose/baseline agreement is diagnostic, not independent quality acceptance.",
        "Cameras 2/3 receive no pose hints. Their geometry remains anchored to camera zero.",
        "Shared masks are fixed within each comparison; per-scenario coverage is retained.",
        "Observed-point F1 is neither full-object completeness nor fused-mesh accuracy.", "",
    ]
    if rows:
        lines += [
            "| Scope | Scene | Scenario | Depth MAE m | XYZ mean m | Translation m | "
            "F1 @5cm | Coverage |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        keys = ("depth_mae_m", "camera_point_mean_m", "relative_translation_error_m",
                "observed_f1_5cm", "individual_prediction_coverage")
        for row in rows:
            cells = " | ".join(f"{row[key]:.6f}" for key in keys)
            lines.append(f"| {row['scope']} | {row['scene']} | {row['scenario']} | {cells} |")
        lines += ["", "Macros weight scenes equally; all contrasts and ranges remain in JSON.",
                  "Sensitivity uses fixed 0.95/1/1.05 measurement multipliers without fitting."]
    else:
        lines += ["No complete comparison was computed.", "", json.dumps(report.get("failure", {}))]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_metric(inputs: Path, output: Path) -> dict:
    """Require the same-run twelve raw and twelve native conditions before scoring."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "protocol_version": metric_protocol()["protocol_version"],
        "protocol_sha256": metric_protocol_sha256(), "protocol": metric_protocol(),
        "provenance": _provenance(), "status": "incomplete", "passed": False,
        "raw_cases": {scene: {} for scene in SCENE_IDS},
        "native_cases": {scene: {} for scene in SCENE_IDS},
    }
    raw_expected = {(scene, case) for scene in SCENE_IDS for case in CAPTURED_CASE_IDS}
    native_expected = {(scene, case) for scene in SCENE_IDS for case in NATIVE_CASE_IDS}
    raw, native, raw_paths, native_paths = {}, {}, {}, {}
    try:
        for path in sorted(Path(inputs).rglob("report.json")):
            report = json.loads(
                path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json,
            )
            scene, case_id = report.get("scene_id"), report.get("case", {}).get("case_id")
            key = (scene, case_id)
            if key in raw_expected:
                reports, paths, compact = raw, raw_paths, result["raw_cases"]
            elif key in native_expected:
                reports, paths, compact = native, native_paths, result["native_cases"]
            else:
                continue
            if key in reports:
                raise ValueError(f"duplicate metric input report for {scene}/{case_id}")
            reports[key], paths[key] = report, path
            compact[scene][case_id] = _compact_case(report)
            if key in native_expected:
                compact[scene][case_id].update(
                    metric_inputs=report.get("metric_inputs"),
                    input_bundles=report.get("input_bundles"),
                    pose_conditioning=report.get("model_metadata", {}).get("pose_conditioning"),
                )
        missing = sorted((raw_expected - set(raw)) | (native_expected - set(native)))
        failed = sorted(key for key, report in {**raw, **native}.items()
                        if report.get("passed") is not True)
        if missing or failed:
            result["failure"] = {
                "missing_conditions": ["/".join(key) for key in missing],
                "failed_conditions": ["/".join(key) for key in failed],
            }
        else:
            raw_checks = _validate_report_provenance(raw, result["provenance"])
            for (scene, case_id), report in raw.items():
                if case_id in BASE_CASE_IDS:
                    _validate_calibration(report)
            records = _validate_native_reports(native, native_paths, result["provenance"])
            for (scene, case_id), report in native.items():
                control = raw[(scene, native_case(case_id)["base_case_id"])]
                if (_canonical(report["model_metadata"]["processed_input_intrinsics"])
                        != _canonical(control["model_metadata"]["processed_input_intrinsics"])):
                    raise ValueError("native and raw controls used different processed calibration")
            anchors, secondary, sensitivities, audits = {}, {}, {}, {}
            for scene in SCENE_IDS:
                loaded = {}
                # Validate RGB-only bundles too, even though Phase2.5's geometry
                # contrasts use K-conditioned controls. No partial inventory.
                for case_id in CAPTURED_CASE_IDS:
                    views = _load_case(raw_paths[(scene, case_id)], raw[(scene, case_id)],
                                       include_all_views=True)
                    if case_id in BASE_CASE_IDS:
                        loaded[case_id] = views
                for case_id in NATIVE_CASE_IDS:
                    loaded[case_id] = _load_case(
                        native_paths[(scene, case_id)], native[(scene, case_id)],
                        include_all_views=True,
                    )
                record = records[(scene, NATIVE_CASE_IDS[0])]
                scenarios, scene_audits = {}, {}
                for spec in metric_scenarios():
                    name, source = spec["scenario_id"], spec["source_case_id"]
                    views = loaded[source]
                    if spec["mode"] == "baseline":
                        image_ids = raw[(scene, source)]["model_metadata"]["input_sha256"][:2]
                        views, audit = _scaled_views(
                            views, record["baseline_m"], image_ids=image_ids,
                        )
                        audit.update(
                            input_record=record,
                            original_bundles=raw[(scene, source)]["bundles"],
                            source_case_id=source, reference_depth_used_for_scale=False,
                            image_id_kind="RGB SHA256", calibration_frame_indices=[0, 1],
                            source_rgb_inputs=[{
                                "frame_index": index,
                                "rgb_path": raw[(scene, source)]["dataset_manifest"]["frames"][
                                    index
                                ]["rgb_path"],
                                "rgb_sha256": digest,
                            } for index, digest in enumerate(image_ids)],
                        )
                        scene_audits[name] = audit
                    scenarios[name] = views
                width = scene_manifest(scene)["camera"]["width"]
                anchors[scene] = exact_metric_comparison(scenarios, original_width=width)
                four = {name: scenarios[name] for name in _scenario_specs(secondary=True)}
                secondary[scene] = exact_metric_comparison(
                    four, secondary=True, original_width=width,
                )
                sensitivities[scene] = {
                    "anchors": baseline_sensitivity(scenarios),
                    "unconditioned_views": baseline_sensitivity(four, secondary=True),
                }
                audits[scene] = scene_audits
            result["provenance_checks"] = {
                "raw": raw_checks, "native_condition_count": len(native),
                "native_input_trajectory_sha_and_rgb_time_interpolation_verified": True,
                "native_pose_tensors_and_metric_flags_verified": True,
                "all_case_sources_packages_and_runs_identical": True,
                "all_prediction_and_reference_bundles_verified": True,
            }
            result["comparison"] = {
                "anchors": {"scenes": anchors, "aggregate": aggregate_metric_scenes(anchors)},
                "unconditioned_views": {
                    "scenes": secondary,
                    "aggregate": aggregate_metric_scenes(secondary, secondary=True),
                },
            }
            result["baseline_constraints"] = audits
            result["baseline_sensitivity"] = sensitivities
            result["status"], result["passed"] = "completed", True
    except Exception as exc:
        result["status"] = "failed_summary_validation"
        result["failure"] = {"type": type(exc).__name__, "message": str(exc)}
    (output / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    _write_tables(output, result)
    return result
