"""Isolated model sources for independently frozen Phase 2.8 external scenes.

This namespace leaves every regression case list and protocol unchanged. The
two source families retain raw predictions and references without source fusion.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
from dataclasses import asdict
from numbers import Integral
from pathlib import Path
from time import perf_counter

from printforge.datasets.tum_external import (
    EXTERNAL_SCENE_IDS,
    PREPARATION_VERSION,
    external_metric_pose_inputs_from_source,
    external_scene_manifest,
    prepare_external_fixture,
)
from printforge.evaluation.captured_protocol import captured_case, captured_protocol
from printforge.evaluation.captured_summary import (
    _PROVENANCE_KEYS,
    _load_case,
    _reject_nonfinite_json,
    _validate_runtime,
    _validate_sensor_provenance,
)
from printforge.evaluation.metric_protocol import MEASUREMENT_SOURCE, native_case
from printforge.evaluation.model_ablation import (
    _aligned_sensor_view,
    _bundle_digest,
    _camera_from_manifest,
    _camera_matrix,
)
from printforge.evaluation.model_smoke import _projective_residual, _write_prediction_bundle
from printforge.evaluation.visibility_benchmark import _provenance
from printforge.foundation_models.pinned_runtime import model_lock, prepare_model_runtime

EXTERNAL_SOURCE_VERSION = "mapanything-external-sources-v1"
EXTERNAL_FAMILIES = ("known_k", "pose_metric")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require_frozen_source_identity(provenance):
    """Reject uncommitted or unidentifiable input code before any fixture/runtime work."""
    if not isinstance(provenance, dict) or provenance.get("working_tree_dirty") is not False:
        raise ValueError(
            "external source requires working_tree_dirty=False before fixture or runtime setup"
        )
    for field, digits in (("source_commit", 40), ("checkout_commit", 40),
                          ("python_package_sha256", 64)):
        value = provenance.get(field)
        if not isinstance(value, str) or re.fullmatch(rf"[0-9a-fA-F]{{{digits}}}", value) is None:
            raise ValueError(
                f"external source requires {field} to be a {digits}-digit hexadecimal identity "
                "before fixture or runtime setup"
            )


def external_source_case(family):
    if family == "known_k":
        return captured_case("known_k_518_4v")
    if family == "pose_metric":
        return native_case("pose_metric_518_4v")
    raise ValueError(f"external source family must be one of {EXTERNAL_FAMILIES}")


def external_source_protocol():
    captured = captured_protocol()
    return {
        "protocol_version": EXTERNAL_SOURCE_VERSION,
        "scenes": list(EXTERNAL_SCENE_IDS),
        "families": list(EXTERNAL_FAMILIES),
        "cases": [external_source_case(family) for family in EXTERNAL_FAMILIES],
        "input_preparation_protocol": PREPARATION_VERSION,
        "input_freeze_precedes_image_algorithms": True,
        "result_driven_selection": False,
        "training_overlap": "unknown; external evaluation is not a certified training holdout",
        "random_seed": captured["random_seed"], "device": "cpu", "use_amp": False,
        "maximum_intraop_threads": captured["maximum_intraop_threads"],
        "interop_threads": captured["interop_threads"],
        "reference_max_depth_m": captured["reference_max_depth_m"],
        "input_contract": {
            "known_k_model_inputs": ["rgb", "intrinsics"],
            "pose_metric_model_inputs": ["rgb", "intrinsics", "camera_poses"],
            "pose_metric_input_frames": [0, 1], "pose_scale_is_metric": True,
            "pose_timestamp": "rgb", "reference_pose_timestamp": "depth",
            "measurement_source": MEASUREMENT_SOURCE,
            "reference_derived_simulated_measurements": True,
            "depth_or_pointmap_model_inputs": False,
            "metric_input_record_retained_for_both_families": True,
            "baseline_scaling_applied_to_source": False,
            "sensor_depth_decoded_after_inference": True,
        },
        "source_fusion_executed": False,
        "quality_threshold": None,
    }


def external_source_protocol_sha256():
    return hashlib.sha256(_canonical(external_source_protocol()).encode()).hexdigest()


def _input_separation(family):
    return {
        "metric_record_timestamp": "rgb", "evaluation_timestamp": "depth",
        "input_view_indices": [0, 1] if family == "pose_metric" else [],
        "pose_free_view_indices": [2, 3] if family == "pose_metric" else [0, 1, 2, 3],
        "baseline_measurement_view_indices": [0, 1],
        "baseline_applied_to_source": False,
        "sensor_depth_decoded_after_inference": True,
    }


def _evaluate_external(cache, scene_id, paths, batch, case, output):
    import numpy as np

    from printforge.datasets.tum_external import load_external_batch
    from printforge.evaluation.captured_geometry import (
        camera_points_from_world,
        paired_point_diagnostics,
        reference_camera_points,
    )
    from printforge.evaluation.model_diagnostics import (
        aggregate_depth_diagnostics,
        depth_bias_diagnostics,
        intrinsics_diagnostics,
        relative_pose_diagnostics,
    )

    sensor = load_external_batch(
        cache, scene_id, frame_indices=tuple(case["frame_indices"]), stride=1, download=False,
    )
    views, arrays, refs, preds, masks = [], {}, [], [], []
    for i, (path, reference, prediction) in enumerate(
        zip(paths, sensor.views, batch.views, strict=True)
    ):
        aligned, pixel_ids, reference_k, audit = _aligned_sensor_view(
            path, reference, prediction, known_intrinsics=case["known_intrinsics"],
        )
        ref_points = reference_camera_points(aligned, pixel_ids, reference.intrinsics)
        pred_points = camera_points_from_world(prediction.pointmap, prediction.world_from_camera)
        mask = np.asarray(prediction.valid_mask, dtype=bool)
        arrays[f"view_{i}_reference_depth"] = aligned
        arrays[f"view_{i}_raw_pixel_ids"] = pixel_ids
        arrays[f"view_{i}_reference_camera_points"] = ref_points
        arrays[f"view_{i}_reference_world_from_camera"] = np.asarray(
            reference.world_from_camera, dtype=np.float64,
        )
        refs.append(ref_points)
        preds.append(pred_points)
        masks.append(mask)
        processed = np.asarray(batch.metadata["processed_input_intrinsics"][i])
        if not np.array_equal(processed.astype(np.float32), _camera_matrix(reference_k)):
            raise ValueError("external reference K differs from the model input K")
        valid_z = mask & np.isfinite(pred_points).all(axis=-1)
        residual = np.abs(pred_points[..., 2] - np.asarray(prediction.depth))[valid_z]
        views.append({
            "frame_index": case["frame_indices"][i], "image_id": prediction.image_id,
            "sensor_image_id": reference.image_id, "preprocessing_audit": audit,
            "depth": depth_bias_diagnostics(aligned, prediction.depth, mask),
            "camera_points": paired_point_diagnostics(ref_points, pred_points, mask),
            "camera_z_consistency": {
                "valid_pixels": int(residual.size),
                "max_absolute_m": float(residual.max()) if residual.size else None,
                "meaning": "learned world pointmap inverse pose Z minus predicted camera depth",
            },
            "intrinsics": intrinsics_diagnostics(reference_k, prediction.intrinsics),
        })
    np.savez_compressed(output / "evaluation.npz", **arrays)
    return {
        "views": views,
        "native_anchor_depth": aggregate_depth_diagnostics([v["depth"] for v in views[:2]]),
        "native_all_view_depth": aggregate_depth_diagnostics([v["depth"] for v in views]),
        "native_anchor_camera_points": paired_point_diagnostics(
            np.concatenate(refs[:2]), np.concatenate(preds[:2]), np.concatenate(masks[:2]),
        ),
        "native_all_view_camera_points": paired_point_diagnostics(
            np.concatenate(refs), np.concatenate(preds), np.concatenate(masks),
        ),
        "relative_pose": relative_pose_diagnostics(
            [v.world_from_camera for v in sensor.views],
            [v.world_from_camera for v in batch.views],
        ),
        "sensor_provenance": dict(sensor.metadata),
        "reference_3d_definition": "original source pixel centres and original calibrated K",
        "predicted_3d_definition": "actual learned world pointmap inverse predicted camera pose",
        "pose_reference_timestamp": "sensor depth timestamps; RGB differences retained in manifest",
    }


def run_external_case(
    output: Path, cache: Path, *, scene_id: str, family="known_k",
    source_dir: Path, torch_home: Path, hf_home: Path,
):
    """Run one fixed four-view source in a fresh process, without source fusion."""
    case, protocol = external_source_case(family), external_source_protocol()
    if scene_id not in EXTERNAL_SCENE_IDS:
        raise ValueError("unknown fixed external scene")
    # Loading the committed manifest precedes output creation and runtime setup.
    manifest = external_scene_manifest(scene_id)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started, lock = perf_counter(), model_lock()
    report = {
        "protocol_version": EXTERNAL_SOURCE_VERSION, "protocol": protocol,
        "protocol_sha256": external_source_protocol_sha256(),
        "scene_id": scene_id, "family": family, "case": case,
        "dataset_manifest": manifest, "provenance": None,
        "status": "started", "passed": False, "model_inference_executed": False,
        "source_fusion_executed": False,
        "source_identity_verified_before_fixture": False,
        "limitations": [
            "Two scenes fixed by descriptions before image inspection; training overlap unknown.",
            "First-pair RGB-time poses and baseline are reference-derived simulated measurements.",
            "Known-K inference receives no pose or baseline; no source output is scaled.",
            "Pose-metric inference receives first-pair poses only as soft conditions.",
            "Sensor depth is decoded after inference and is never a model input.",
            "Sensor evaluation uses depth-time poses; simulated inputs use RGB-time poses.",
            "Observed-point diagnostics do not verify full-object, closed-mesh or print quality.",
            "Physical scale and real external-measurement deployment remain unverified.",
        ],
    }

    def checkpoint(stage):
        report["stage"], report["elapsed_seconds"] = stage, perf_counter() - started
        (output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        print(f"External {scene_id}/{family}: {stage}", flush=True)

    try:
        report["provenance"] = _provenance()
        checkpoint("validating_clean_source_identity")
        _require_frozen_source_identity(report["provenance"])
        report["source_identity_verified_before_fixture"] = True
        checkpoint("verifying_frozen_rgb_and_declared_pose_metadata")
        fixture = prepare_external_fixture(cache, scene_id)
        paths = tuple(fixture.rgb_paths[i] for i in case["frame_indices"])
        trajectory = (fixture.root / "groundtruth.txt").read_bytes()
        poses, inputs = external_metric_pose_inputs_from_source(
            trajectory, scene_id, frame_indices=tuple(case["frame_indices"]),
        )
        if len(poses) != 4 or [i for i, pose in enumerate(poses) if pose is not None] != [0, 1]:
            raise ValueError("external experiment requires exactly first-pair pose metadata")
        report["metric_inputs"] = inputs
        (output / "metric_inputs.json").write_text(
            json.dumps(inputs, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        (output / "groundtruth.txt").write_bytes(trajectory)
        report["input_bundles"] = [
            _bundle_digest(output / name) for name in ("metric_inputs.json", "groundtruth.txt")
        ]
        checkpoint("preparing_pinned_runtime")
        report["runtime"] = prepare_model_runtime(source_dir, torch_home, hf_home)
        import torch

        from printforge.foundation_models.mapanything_adapter import MapAnythingAdapter

        torch.hub.set_dir(str(Path(torch_home).resolve() / "hub"))
        torch.manual_seed(protocol["random_seed"])
        torch.set_num_threads(min(os.cpu_count() or 1, protocol["maximum_intraop_threads"]))
        torch.set_num_interop_threads(protocol["interop_threads"])
        report["torch_threads"], report["random_seed"] = torch.get_num_threads(), 0
        checkpoint("loading_model")
        load_started = perf_counter()
        adapter = MapAnythingAdapter(
            device="cpu", local_files_only=True, cache_dir=Path(hf_home).resolve() / "hub",
        )
        import dinov2

        expected_encoder = (
            Path(torch_home).resolve() / "hub" / lock["encoder_source"]["hub_cache_name"]
        )
        if Path(dinov2.__file__).resolve().parents[1] != expected_encoder:
            raise ValueError("imported DINOv2 does not come from the audited checkout")
        report["runtime"]["encoder_import_verified"] = True
        report["model_load_seconds"] = perf_counter() - load_started
        report["model_parameter_count"] = sum(p.numel() for p in adapter.model.parameters())
        camera = _camera_from_manifest(manifest)
        arguments = {
            "config": {"resize_mode": case["resize_mode"]},
            "camera_intrinsics": tuple(camera for _ in paths),
        }
        if family == "pose_metric":
            arguments.update(camera_poses=poses, pose_scale_is_metric=True)
        checkpoint("running_model_inference")
        inference_started = perf_counter()
        batch = adapter.predict(paths, **arguments)
        report["inference_seconds"] = perf_counter() - inference_started
        report["model_inference_executed"] = True
        report["model_metadata"] = dict(batch.metadata)
        if any([v.width, v.height] != case["expected_output_wh"] for v in batch.views):
            raise ValueError("external source returned an unexpected output resolution")
        report["output_views"] = [{
            "image_id": v.image_id, "width": v.width, "height": v.height,
            "intrinsics": asdict(v.intrinsics), "world_from_camera": v.world_from_camera,
            "projective_approximation": _projective_residual(v),
        } for v in batch.views]
        del adapter
        gc.collect()
        checkpoint("saving_raw_predictions_then_decoding_sensor_reference")
        _write_prediction_bundle(batch, output / "predictions.npz")
        report["evaluation"] = _evaluate_external(cache, scene_id, paths, batch, case, output)
        report["evaluation"]["pose_input_reference_separation"] = _input_separation(family)
        report["bundles"] = [
            _bundle_digest(output / name) for name in ("predictions.npz", "evaluation.npz")
        ]
        conditioning = batch.metadata.get("pose_conditioning", {})
        report["gates"] = {
            "actual_model_inference": True, "expected_view_count": len(batch.views) == 4,
            "declared_pose_input_scope": (
                tuple(conditioning.get("supplied_view_indices", ())) == (0, 1)
                and conditioning.get("pose_scale_is_metric") is True
                if family == "pose_metric" else "pose_conditioning" not in batch.metadata
            ),
            "every_view_has_sensor_pairs": all(
                v["depth"]["paired_valid_pixels"] > 0 for v in report["evaluation"]["views"]
            ),
            "every_view_has_camera_point_pairs": all(
                v["camera_points"]["paired_valid_pixels"] > 0
                for v in report["evaluation"]["views"]
            ),
            "preprocessing_equivalence": all(
                v["preprocessing_audit"]["rgb_only_and_known_k_pixels_identical"]
                for v in report["evaluation"]["views"]
            ),
        }
        report["passed"] = all(report["gates"].values())
        report["status"] = "completed" if report["passed"] else "failed_integration_gate"
        import resource

        report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        checkpoint("finished")
        return report
    except Exception as error:
        report["status"] = "failed"
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        checkpoint("failed")
        raise


def _validate_external_calibration(report, manifest):
    """Require the original and processed K to match the same sensor audit."""
    camera, metadata, case = manifest["camera"], report["model_metadata"], report["case"]
    width, height = case["expected_output_wh"]
    original = [[camera["fx"], 0.0, camera["cx"]],
                [0.0, camera["fy"], camera["cy"]], [0.0, 0.0, 1.0]]
    expected = {
        "resize_mode": "fixed_mapping", "resolution": 518, "size": None,
        "norm_type": "dinov2", "mask_edges": True,
        "preprocessing_function": "preprocess_inputs",
        "input_intrinsics_are_conditioning_priors": True,
        "input_intrinsics": [original for _ in range(4)],
        "input_calibration_shapes_hw": [[camera["height"], camera["width"]] for _ in range(4)],
        "processed_shapes_hw": [[height, width] for _ in range(4)],
    }
    if any(key not in metadata or _canonical(metadata[key]) != _canonical(value)
           for key, value in expected.items()):
        raise ValueError("external calibrated preprocessing differs from fixed RGB/K conditions")
    views = report.get("evaluation", {}).get("views", [])
    processed = metadata.get("processed_input_intrinsics")
    if not isinstance(processed, list) or len(processed) != 4 or len(views) != 4:
        raise ValueError("external calibration count differs from four input views")
    for matrix, view in zip(processed, views, strict=True):
        reference = view.get("preprocessing_audit", {}).get("reference_intrinsics", {})
        if (reference.get("width") != width or reference.get("height") != height
                or reference.get("model") != "PINHOLE" or reference.get("distortion") != []
                or any(key not in reference for key in ("fx", "fy", "cx", "cy"))):
            raise ValueError("external K audit must describe the fixed pinhole grid")
        expected_matrix = [[reference["fx"], 0.0, reference["cx"]],
                           [0.0, reference["fy"], reference["cy"]], [0.0, 0.0, 1.0]]
        if _canonical(matrix) != _canonical(expected_matrix):
            raise ValueError("external processed K differs from the sensor preprocessing audit")


def _validate_external_inputs(path, report):
    """Rebuild both families' baseline record; verify actual pose tensors only for native."""
    import numpy as np

    bundles = report.get("input_bundles", [])
    expected_files = {"metric_inputs.json", "groundtruth.txt"}
    if len(bundles) != 2 or {item.get("file") for item in bundles} != expected_files:
        raise ValueError("external source must bind metric inputs and original trajectory")
    for item in bundles:
        source = path.parent / item["file"]
        if (source.is_symlink() or not source.is_file()
                or source.stat().st_size != item.get("bytes")
                or hashlib.sha256(source.read_bytes()).hexdigest() != item.get("sha256")):
            raise ValueError("external metric input bundle size or checksum mismatch")
    poses, record = external_metric_pose_inputs_from_source(
        (path.parent / "groundtruth.txt").read_bytes(), report["scene_id"],
        frame_indices=tuple(report["case"]["frame_indices"]),
    )
    saved = json.loads(
        (path.parent / "metric_inputs.json").read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_json,
    )
    if _canonical(saved) != _canonical(record) or _canonical(report.get("metric_inputs")) != (
        _canonical(record)
    ):
        raise ValueError("external metric input record differs from pinned RGB-time trajectory")
    metadata = report["model_metadata"]
    if report["family"] == "known_k":
        if "pose_conditioning" in metadata:
            raise ValueError("external known-K model must not receive pose conditioning")
    else:
        expected = {
            "input_camera_poses": poses,
            "processed_camera_poses": [
                None if pose is None else np.asarray(pose, dtype=np.float32).tolist()
                for pose in poses
            ],
            "pose_scale_is_metric": True, "processed_is_metric_scale": [True, True, None, None],
            "supplied_view_indices": [0, 1], "camera_convention": "OpenCV cam2world",
            "output_poses_are_predictions": True,
        }
        if _canonical(metadata.get("pose_conditioning")) != _canonical(expected):
            raise ValueError("external native pose inputs or metric flags differ from fixed hints")
    return record


def validate_external_sources(inputs, provenance):
    """Validate all four sources and return the existing summary's keyed inventory."""
    from printforge.evaluation.geometric_summary import _validate_prediction_identity

    families = {external_source_case(f)["case_id"]: f for f in EXTERNAL_FAMILIES}
    expected = {(scene, case) for scene in EXTERNAL_SCENE_IDS for case in families}
    reports, paths, records = {}, {}, {}
    for path in sorted(Path(inputs).rglob("report.json")):
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json)
        if value.get("scene_id") not in EXTERNAL_SCENE_IDS:
            continue
        key = value["scene_id"], value.get("case", {}).get("case_id")
        if key not in expected:
            raise ValueError("unexpected external source condition")
        if key in reports:
            raise ValueError(f"duplicate external source report for {key}")
        if path.is_symlink():
            raise ValueError("external source report must not be a symlink")
        reports[key], paths[key] = value, path
    if set(reports) != expected:
        raise ValueError(f"incomplete external sources: missing={sorted(expected - set(reports))}")
    signature = {key: provenance.get(key) for key in _PROVENANCE_KEYS}
    if (signature["working_tree_dirty"] is not False
            or any(not signature[key] for key in _PROVENANCE_KEYS[:-1])):
        raise ValueError("external summary requires clean complete source/package/run provenance")
    protocol = external_source_protocol()
    for key, report in reports.items():
        scene, case_id = key
        family, case = families[case_id], external_source_case(families[case_id])
        if (report.get("family") != family or report.get("case") != case
                or report.get("protocol") != protocol
                or report.get("protocol_sha256") != external_source_protocol_sha256()
                or report.get("protocol_version") != EXTERNAL_SOURCE_VERSION):
            raise ValueError("external source differs from its fixed protocol")
        source_identity = {field: report.get("provenance", {}).get(field)
                           for field in _PROVENANCE_KEYS}
        if source_identity != signature:
            raise ValueError("external source/package/checkout/run differs from current summary")
        metadata = report.get("model_metadata", {})
        if (report.get("status") != "completed" or report.get("passed") is not True
                or report.get("model_inference_executed") is not True
                or metadata.get("input_modalities") != case["input_modalities"]
                or metadata.get("metric_scale_verified") is not False
                or report.get("source_fusion_executed") is not False
                or "reconstruction" in report):
            raise ValueError("external inference, modalities or unmodified-source contract differs")
        seconds, rss = report.get("inference_seconds"), report.get("process_peak_rss_bytes")
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds <= 0
                or isinstance(rss, bool) or not isinstance(rss, Integral) or rss <= 0):
            raise ValueError("external inference requires finite timing and positive process RSS")
        _validate_runtime(report)
        manifest = external_scene_manifest(scene)
        if report.get("dataset_manifest") != manifest:
            raise ValueError("external manifest differs from committed scene")
        _validate_sensor_provenance(report, manifest, case)
        if report["evaluation"].get("pose_input_reference_separation") != _input_separation(family):
            raise ValueError("external model inputs and depth-time references must stay separated")
        hashes = [manifest["members"][manifest["frames"][i]["rgb_path"]]["sha256"]
                  for i in case["frame_indices"]]
        if metadata.get("input_sha256") != hashes:
            raise ValueError("external RGB input identities differ from the frozen selection")
        _validate_external_calibration(report, manifest)
        records[key] = _validate_external_inputs(paths[key], report)
        _validate_prediction_identity(report)
        _load_case(paths[key], report, include_all_views=True)
    raw = {key: report for key, report in reports.items() if report["family"] == "known_k"}
    native = {key: report for key, report in reports.items() if report["family"] == "pose_metric"}
    for scene in EXTERNAL_SCENE_IDS:
        first, second = (scene, "known_k_518_4v"), (scene, "pose_metric_518_4v")
        if _canonical(records[first]) != _canonical(records[second]):
            raise ValueError("external families retain different baseline or first-pair records")
        if _canonical(raw[first]["model_metadata"]["processed_input_intrinsics"]) != (
            _canonical(native[second]["model_metadata"]["processed_input_intrinsics"])
        ):
            raise ValueError("external known-K and native processed calibration differs")
    return raw, native, paths, records, {
        "protocol_version": EXTERNAL_SOURCE_VERSION,
        "protocol_sha256": external_source_protocol_sha256(),
        "validated_source_conditions": len(reports),
        "validated_prediction_reference_npz_count": 2 * len(reports),
        "all_sources_match_current_package_commit_checkout_and_run": True,
        "all_manifests_and_input_hashes_pinned": True,
        "all_runtimes_and_weights_pinned": True,
        "all_rgb_time_records_and_native_pose_tensors_verified": True,
        "known_k_model_receives_no_pose_or_baseline_inputs": True,
        "all_original_sensor_bundles_verified": True,
        "source_fusion_executed": False,
        "training_holdout_established": False,
    }
