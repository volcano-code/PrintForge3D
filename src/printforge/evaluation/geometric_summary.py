"""Same-run RGB geometry refinement with separately bound sensor evaluation.

Production receives RGB, declared calibration, two supplied poses and model
predictions. Retained sensor arrays are attached only to comparison views after
the production transformations. Every source and every fixed stage is retained.
"""
from __future__ import annotations

import csv
import hashlib
import json
import resource
import shutil
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from printforge.datasets.tum_scenes import SCENE_IDS, prepare_scene_fixture, scene_manifest
from printforge.evaluation.captured_protocol import CASE_IDS as CAPTURED_CASE_IDS
from printforge.evaluation.captured_summary import (
    _compact_case,
    _load_case,
    _reject_nonfinite_json,
    _validate_report_provenance,
)
from printforge.evaluation.geometric_protocol import (
    FAMILIES,
    STAGES,
    geometric_protocol,
    geometric_protocol_sha256,
    geometric_scenarios,
)
from printforge.evaluation.metric_protocol import BASE_CASE_IDS, MEASUREMENT_SOURCE, NATIVE_CASE_IDS
from printforge.evaluation.metric_summary import (
    _canonical,
    _validate_calibration,
    _validate_native_reports,
)
from printforge.evaluation.model_ablation import _bundle_digest, _camera_from_manifest
from printforge.evaluation.visibility_benchmark import _provenance
from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    CoordinateFrame,
    LengthUnit,
    ReconstructionBatch,
    ViewPrediction,
)


def _json_file(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _source_inventory(inputs: Path):
    expected_raw = {(scene, case) for scene in SCENE_IDS for case in CAPTURED_CASE_IDS}
    expected_native = {(scene, case) for scene in SCENE_IDS for case in NATIVE_CASE_IDS}
    expected = expected_raw | expected_native
    reports, paths = {}, {}
    for path in sorted(Path(inputs).rglob("report.json")):
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json)
        key = (value.get("scene_id"), value.get("case", {}).get("case_id"))
        if key not in expected:
            continue
        if key in reports:
            raise ValueError(f"duplicate geometric input report for {key[0]}/{key[1]}")
        reports[key], paths[key] = value, path
    missing = sorted(expected - set(reports))
    failed = sorted(key for key, value in reports.items() if value.get("passed") is not True)
    if missing or failed:
        raise ValueError(f"incomplete geometric inputs: missing={missing}; failed={failed}")
    return (
        {key: reports[key] for key in expected_raw},
        {key: reports[key] for key in expected_native}, paths,
    )


def _validate_sources(inputs: Path, provenance):
    raw, native, paths = _source_inventory(inputs)
    raw_checks = _validate_report_provenance(raw, provenance)
    for (_, case), report in raw.items():
        if case in BASE_CASE_IDS:
            _validate_calibration(report)
    records = _validate_native_reports(
        native, {key: paths[key] for key in native}, provenance,
    )
    for (scene, case), report in native.items():
        count = 2 if case.endswith("2v") else 4
        control = raw[(scene, f"known_k_518_{count}v")]
        if (_canonical(report["model_metadata"]["processed_input_intrinsics"])
                != _canonical(control["model_metadata"]["processed_input_intrinsics"])):
            raise ValueError("raw and native source calibration differs")
    # Validate every retained source bundle, including all unused two-view and
    # RGB-only controls. Memory is bounded to one source at a time here.
    for key, report in {**raw, **native}.items():
        _validate_prediction_identity(report)
        _load_case(paths[key], report, include_all_views=True)
    return raw, native, paths, records, {
        "raw": raw_checks, "native_condition_count": len(native),
        "validated_source_conditions": len(raw) + len(native),
        "validated_prediction_reference_npz_count": 2 * (len(raw) + len(native)),
        "all_sources_match_current_package_commit_checkout_and_run": True,
        "all_native_rgb_time_pose_inputs_and_tensors_verified": True,
        "all_original_sensor_bundles_verified": True,
    }


def _validate_prediction_identity(report):
    outputs = report.get("output_views", [])
    frames = report["case"]["frame_indices"]
    inputs = report["model_metadata"].get("input_order")
    identities = [value.get("image_id") for value in outputs]
    if (len(outputs) != len(frames) or inputs != identities
            or len(set(identities)) != len(identities)
            or any(not isinstance(value, str) or not value for value in identities)):
        raise ValueError("output image identity/order differs from actual model inputs")
    width, height = report["case"]["expected_output_wh"]
    if any(value.get("width") != width or value.get("height") != height for value in outputs):
        raise ValueError("output view dimensions differ from fixed case")


def _load_prediction_batch(report_path, report):
    """Read prediction arrays alone after the source/bundle gate has passed."""
    import numpy as np

    _validate_prediction_identity(report)
    result = []
    with np.load(report_path.parent / "predictions.npz", allow_pickle=False) as arrays:
        for i, view in enumerate(report["output_views"]):
            k = arrays[f"view_{i}_intrinsics"]
            result.append(ViewPrediction(
                image_id=view["image_id"], width=view["width"], height=view["height"],
                depth=arrays[f"view_{i}_depth"].copy(),
                confidence=arrays[f"view_{i}_confidence"].copy(),
                pointmap=arrays[f"view_{i}_pointmap"].copy(),
                valid_mask=arrays[f"view_{i}_valid_mask"].copy(),
                world_from_camera=arrays[f"view_{i}_world_from_camera"].copy(),
                intrinsics=CameraIntrinsics(
                    k[0, 0], k[1, 1], k[0, 2], k[1, 2], view["width"], view["height"],
                ),
            ))
    return ReconstructionBatch(
        backend="mapanything", coordinate_frame=CoordinateFrame.WORLD,
        length_unit=LengthUnit.METER, views=tuple(result), metadata=report["model_metadata"],
    )


def _processed_intrinsics(report):
    width, height = report["case"]["expected_output_wh"]
    return tuple(CameraIntrinsics(k[0][0], k[1][1], k[0][2], k[1][2], width, height)
                 for k in report["model_metadata"]["processed_input_intrinsics"])


def _write_derived_bundle(batch, path):
    """Keep exact float64 derived geometry; do not quantize it back to model dtype."""
    import numpy as np

    arrays = {}
    for i, view in enumerate(batch.views):
        for key in ("depth", "confidence", "pointmap", "world_from_camera"):
            arrays[f"view_{i}_{key}"] = np.asarray(getattr(view, key), dtype=np.float64)
        arrays[f"view_{i}_valid_mask"] = np.asarray(view.valid_mask, dtype=bool)
        k = view.intrinsics
        arrays[f"view_{i}_intrinsics"] = np.array([
            [k.fx, 0., k.cx], [0., k.fy, k.cy], [0., 0., 1.],
        ], dtype=np.float64)
    np.savez_compressed(path, **arrays)
    return _bundle_digest(path)


def _comparison_views(source_views, batch):
    """Attach independently retained references only after correction is complete."""
    import numpy as np

    from printforge.evaluation.captured_geometry import camera_points_from_world

    return [{
        **source,
        "prediction": np.asarray(view.depth),
        "mask": np.asarray(view.valid_mask),
        "prediction_points": camera_points_from_world(view.pointmap, view.world_from_camera),
        "prediction_pose": np.asarray(view.world_from_camera, dtype=np.float64),
    } for source, view in zip(source_views, batch.views, strict=True)]


def _save_sparse_evidence(output, sparse):
    import numpy as np

    arrays = {"points_world": np.asarray(sparse["points_world"], dtype=np.float64)}
    for i, pose in enumerate(sparse["camera_poses"]):
        arrays[f"view_{i}_pose_available"] = np.array(pose is not None, dtype=bool)
        if pose is not None:
            arrays[f"view_{i}_world_from_camera"] = np.asarray(pose, dtype=np.float64)
        observation = sparse["observations"][i]
        arrays[f"view_{i}_point_indices"] = np.asarray(observation["point_indices"], dtype=np.int64)
        arrays[f"view_{i}_pixels"] = np.asarray(observation["pixels"], dtype=np.float64)
    path = output / "sparse_geometry.npz"
    np.savez_compressed(path, **arrays)
    _json_file(output / "sparse_audit.json", sparse["audit"])
    return [_bundle_digest(path), _bundle_digest(output / "sparse_audit.json")]


def _assert_preserved(source, derived):
    import numpy as np

    if [v.image_id for v in source.views] != [v.image_id for v in derived.views]:
        raise ValueError("derived image identities or order changed")
    for before, after in zip(source.views, derived.views, strict=True):
        for name in ("valid_mask", "confidence"):
            if not np.array_equal(getattr(before, name), getattr(after, name), equal_nan=True):
                raise ValueError(f"derived {name} changed")
        usable = np.asarray(before.valid_mask, dtype=bool)
        if (not np.isfinite(np.asarray(after.depth)[usable]).all()
                or np.any(np.asarray(after.depth)[usable] <= 0)
                or not np.isfinite(np.asarray(after.pointmap)[usable]).all()):
            raise ValueError("derived geometry removed a valid source observation")


def _family_ladder(batch, *, family, processed_intrinsics, original_intrinsics,
                   anchor_poses, sparse, baseline_m):
    """Apply every predeclared operation without access to reference arrays."""
    from printforge.foundation_models.geometry_refinement import (
        calibrate_sparse_depth_scales,
        hard_pair_poses,
        reproject_batch,
    )
    from printforge.foundation_models.metric_scale import calibrate_from_baseline

    if family not in FAMILIES:
        raise ValueError("unknown geometric source family")
    source = batch
    if family == "baseline":
        source = calibrate_from_baseline(
            batch, baseline_m=baseline_m, image_ids=tuple(v.image_id for v in batch.views[:2]),
            measurement_source=MEASUREMENT_SOURCE,
        )
    provenance = {
        "measurement_source": MEASUREMENT_SOURCE, "reference_derived_simulated_input": True,
        "family": family, "reference_depth_or_xyz_used": False,
        "source_image_ids": [v.image_id for v in batch.views],
    }
    stages = {"learned": source}
    stages["pinhole_output_k"] = reproject_batch(
        source, camera_intrinsics=tuple(v.intrinsics for v in source.views),
        operation="pinhole_output_k", provenance=provenance,
    )
    stages["pinhole_input_k"] = reproject_batch(
        source, camera_intrinsics=processed_intrinsics,
        operation="pinhole_input_k", provenance=provenance,
    )
    hard_poses = hard_pair_poses(source, anchor_poses[:2])
    stages["hard_pair"] = reproject_batch(
        source, camera_intrinsics=processed_intrinsics, world_from_camera=hard_poses,
        operation="hard_pair", provenance=provenance,
    )
    available = sparse["camera_poses"]
    if len(available) != len(source.views):
        raise ValueError("sparse pose count differs from the fixed source")
    resolved = tuple(estimate if estimate is not None else fallback
                     for estimate, fallback in zip(available, hard_poses, strict=True))
    pose_provenance = {
        **provenance, "supplied_pose_view_indices": [0, 1],
        "image_estimated_pose_view_indices": [i for i in (2, 3) if available[i] is not None],
        "retained_predicted_pose_view_indices": [i for i in (2, 3) if available[i] is None],
        "pose_fallback": "retain source relative pose in supplied camera 0 gauge",
    }
    stages["sparse_pose"] = reproject_batch(
        source, camera_intrinsics=processed_intrinsics, world_from_camera=resolved,
        operation="sparse_pose", provenance=pose_provenance,
    )
    factors, scale_audit = calibrate_sparse_depth_scales(
        source, sparse_geometry=sparse, original_intrinsics=original_intrinsics,
        processed_intrinsics=processed_intrinsics,
    )
    expected = geometric_protocol()["depth_calibration"]
    for key in ("minimum_support", "minimum_axis_span_fraction", "estimator",
                "reference_depth_or_xyz_fit", "silent_clamping"):
        if scale_audit.get(key) != expected[key]:
            raise ValueError(f"actual sparse depth policy differs from frozen {key}")
    stages["sparse_depth"] = reproject_batch(
        source, camera_intrinsics=processed_intrinsics, world_from_camera=resolved,
        depth_scales=factors, operation="sparse_depth",
        provenance={**pose_provenance, "image_geometry_depth_calibration": scale_audit},
    )
    for stage in STAGES:
        _assert_preserved(source, stages[stage])
    return stages, scale_audit


def _run_scene(scene, raw, native, paths, records, cache, output):
    from printforge.evaluation.geometric_comparison import exact_geometric_comparison
    from printforge.evaluation.model_smoke import _fuse_predictions
    from printforge.reconstruction.sparse_geometry import reconstruct_sparse_geometry

    scene_dir = output / "scenes" / scene
    scene_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    fixture = prepare_scene_fixture(cache, scene)
    record = records[(scene, "pose_metric_518_4v")]
    anchor_poses = tuple(v["world_from_camera"] for v in record["views"]) + (None, None)
    original_intrinsics = tuple(_camera_from_manifest(fixture.manifest) for _ in range(4))
    rgb_paths = tuple(fixture.rgb_paths)
    source_report = raw[(scene, "known_k_518_4v")]
    rgb_hashes = tuple(source_report["model_metadata"]["input_sha256"])
    image_ids = tuple(value["image_id"] for value in source_report["output_views"])
    native_ids = tuple(value["image_id"]
                       for value in native[(scene, "pose_metric_518_4v")]["output_views"])
    if image_ids != native_ids:
        raise ValueError("source families disagree on ordered image identities")
    if len(rgb_paths) != 4 or len(rgb_hashes) != 4 or len(image_ids) != 4:
        raise ValueError("four fixed RGB inputs are required")
    input_dir = scene_dir / "inputs"
    input_dir.mkdir()
    rgb_bundles = []
    retained_rgb_paths = []
    for i, (path, digest) in enumerate(zip(rgb_paths, rgb_hashes, strict=True)):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("RGB geometry bytes differ from inference inputs")
        target = input_dir / f"rgb_{i}.png"
        target.write_bytes(data)
        rgb_bundles.append(_bundle_digest(target))
        retained_rgb_paths.append(target)
    for name in ("groundtruth.txt", "metric_inputs.json"):
        shutil.copyfile(paths[(scene, "pose_metric_518_4v")].parent / name, input_dir / name)
    sparse_started = perf_counter()
    sparse = reconstruct_sparse_geometry(
        tuple(retained_rgb_paths), camera_intrinsics=original_intrinsics, anchor_poses=anchor_poses,
        image_ids=image_ids, measurement_source=MEASUREMENT_SOURCE,
    )
    sparse_seconds = perf_counter() - sparse_started
    if sparse["audit"].get("settings") != geometric_protocol()["sparse_geometry"]:
        raise ValueError("actual sparse geometry settings differ from the frozen protocol")
    actual_inputs = sparse["audit"]["inputs"]
    if (tuple(item["sha256"] for item in actual_inputs["images"]) != rgb_hashes
            or tuple(item["image_id"] for item in actual_inputs["images"]) != image_ids
            or _canonical(actual_inputs["camera_intrinsics"])
            != _canonical([asdict(camera) for camera in original_intrinsics])
            or _canonical(actual_inputs["anchor_poses"]) != _canonical(anchor_poses)):
        raise ValueError("actual sparse inputs differ from bound RGB, K or first-pair poses")
    sparse_bundles = _save_sparse_evidence(scene_dir, sparse)
    scene_result = {
        "scene_id": scene, "dataset_manifest": scene_manifest(scene),
        "input_directory": "inputs",
        "metric_inputs": record, "input_rgb_bundles": rgb_bundles,
        "input_pose_bundles": [_bundle_digest(input_dir / name)
                               for name in ("groundtruth.txt", "metric_inputs.json")],
        "sparse_geometry": {
            "audit": sparse["audit"], "bundles": sparse_bundles,
            "elapsed_seconds": sparse_seconds,
        },
        "cases": {}, "source_cases": {}, "depth_calibration": {}, "meshes": {},
    }
    comparison_views = {}
    for family in FAMILIES:
        case = "known_k_518_4v" if family == "baseline" else "pose_metric_518_4v"
        key = (scene, case)
        report = raw[key] if family == "baseline" else native[key]
        batch = _load_prediction_batch(paths[key], report)
        original_digest = hashlib.sha256((paths[key].parent / "predictions.npz").read_bytes())
        original_digest = original_digest.hexdigest()
        # This loads reference arrays in the evaluator only; _family_ladder
        # receives a prediction-only batch and sparse RGB geometry.
        references = _load_case(paths[key], report, include_all_views=True)
        original_copy = scene_dir / f"{family}_source_predictions.npz"
        shutil.copyfile(paths[key].parent / "predictions.npz", original_copy)
        before = _bundle_digest(original_copy)
        ladder_started = perf_counter()
        stages, scale_audit = _family_ladder(
            batch, family=family, processed_intrinsics=_processed_intrinsics(report),
            original_intrinsics=original_intrinsics, anchor_poses=anchor_poses, sparse=sparse,
            baseline_m=record["baseline_m"],
        )
        scene_result["depth_calibration"][family] = scale_audit
        scene_result["source_cases"][family] = {
            **_compact_case(report),
            "retained_prediction_bundle": before,
            "ladder_seconds": perf_counter() - ladder_started,
        }
        source_report_path = scene_dir / f"{family}_source_report.json"
        shutil.copyfile(paths[key], source_report_path)
        scene_result["source_cases"][family]["source_report_bundle"] = _bundle_digest(
            source_report_path,
        )
        shutil.copyfile(paths[key].parent / "evaluation.npz",
                        scene_dir / f"{family}_source_evaluation.npz")
        scene_result["source_cases"][family]["retained_evaluation_bundle"] = _bundle_digest(
            scene_dir / f"{family}_source_evaluation.npz",
        )
        for stage, derived in stages.items():
            name = f"{family}_{stage}_518_4v"
            case_dir = scene_dir / name
            case_dir.mkdir()
            digest = _write_derived_bundle(derived, case_dir / "predictions.npz")
            case_result = {
                "scenario_id": name, "source_case_id": case,
                "source_prediction_sha256": original_digest, "bundle": digest,
                "metadata": dict(derived.metadata),
                "output_views": [{
                    "image_id": v.image_id, "intrinsics": asdict(v.intrinsics),
                    "world_from_camera": v.world_from_camera,
                } for v in derived.views],
                "validity_confidence_and_input_identities_preserved": True,
            }
            _json_file(case_dir / "case.json", case_result)
            scene_result["cases"][name] = case_result
            comparison_views[name] = _comparison_views(references, derived)
            if stage in {"pinhole_output_k", "sparse_depth"}:
                mesh_started = perf_counter()
                scene_result["meshes"][name] = {
                    **_fuse_predictions(derived, case_dir, geometric_protocol()["fusion"]),
                    "elapsed_seconds": perf_counter() - mesh_started,
                    "geometry_accuracy_certified": False,
                }
        after = _write_derived_bundle(batch, scene_dir / f"{family}_source_after.npz")
        # NPZ ZIP header timestamps can vary; compare arrays rather than ZIP
        # bytes to check that production did not mutate the source batch.
        import numpy as np

        with np.load(scene_dir / before["file"], allow_pickle=False) as first, np.load(
            scene_dir / after["file"], allow_pickle=False,
        ) as last:
            if (set(first.files) != set(last.files)
                    or any(not np.array_equal(first[k], last[k], equal_nan=True)
                           for k in first.files)):
                raise ValueError("production refinement mutated source predictions")
        (scene_dir / after["file"]).unlink()
    width = fixture.manifest["camera"]["width"]
    scene_result["comparison"] = {
        "anchors": exact_geometric_comparison(comparison_views, original_width=width),
        "unconditioned_views": exact_geometric_comparison(
            comparison_views, secondary=True, original_width=width,
        ),
    }
    scene_result["source_arrays_unchanged"] = True
    scene_result["elapsed_seconds"] = perf_counter() - started
    _json_file(scene_dir / "scene.json", scene_result)
    return scene_result


def _write_tables(output, report):
    from printforge.evaluation.geometric_comparison import scalar_geometric_metrics

    lines = ["# Phase 2.6 — image-geometric refinement", "", f"Status: {report['status']}", ""]
    if not report.get("passed"):
        lines.append("The complete protocol did not finish. See report.json for the failure.")
        (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    rows = []
    for domain in ("anchors", "unconditioned_views"):
        lines += [f"## {domain}", "", "Distances are metres; F1 is at 5 cm.", "",
                  "| Scene | Scenario | XYZ | F1 | Depth MAE | Translation | Rotation (deg) |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for scene in SCENE_IDS:
            for name, value in report["scenes"][scene]["comparison"][domain]["cases"].items():
                metrics = scalar_geometric_metrics(value)
                rows.append({"domain": domain, "scene": scene, "scenario": name, **metrics})
                lines.append(
                    f"| {scene} | {name} | {metrics['camera_point_mean_m']:.6f} | "
                    f"{metrics['observed_f1_5cm']:.3%} | {metrics['depth_mae_m']:.6f} | "
                    f"{metrics['relative_translation_error_m']:.6f} | "
                    f"{metrics['relative_rotation_error_deg']:.6f} |"
                )
        lines.append("")
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines += [
        "Input poses are reference-derived simulated measurements. Reference depth and",
        "additional-view poses are evaluator-only. All source masks and RGB identities",
        "are retained. Insufficient sparse support retains the declared source prediction",
        "and is explicitly logged. Constraints, reprojection fit and calibration support",
        "are not independent accuracy acceptance. Full residual energy and cross terms,",
        "macros, failures, source bindings and mesh topology remain in report.json.",
    ]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_geometric(inputs: Path, output: Path, cache: Path) -> dict:
    """Run the immutable twelve-scenario ladder on all three same-run scenes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    report = {
        "protocol_version": geometric_protocol()["protocol_version"],
        "protocol_sha256": geometric_protocol_sha256(), "protocol": geometric_protocol(),
        "provenance": _provenance(), "status": "started", "passed": False, "scenes": {},
        "source_inventory": {}, "model_inference_executed_in_this_job": False,
        "artifact_layout": {
            "scene_directory": "scenes/{scene_id}", "inputs": "inputs",
            "scenario_directory": "{scenario_id}",
            "source_reports": "{family}_source_report.json",
        },
    }

    def checkpoint(stage):
        report["stage"] = stage
        report["elapsed_seconds"] = perf_counter() - started
        _json_file(output / "report.json", report)
        print(f"Geometric refinement: {stage}", flush=True)

    try:
        checkpoint("validating_runtime_and_same_run_sources")
        actual = {name: version(name) for name in geometric_protocol()["runtime_versions"]}
        if actual != geometric_protocol()["runtime_versions"]:
            raise ValueError(f"geometric runtime differs from fixed versions: {actual}")
        report["runtime_versions"] = actual
        raw, native, paths, records, checks = _validate_sources(inputs, report["provenance"])
        report["source_validation"] = checks
        report["source_inventory"] = {
            f"{scene}/{case}": {**_compact_case(value), "report_bundle": _bundle_digest(paths[key])}
            for key, value in {**raw, **native}.items() for scene, case in (key,)
        }
        for scene in SCENE_IDS:
            checkpoint(f"processing_{scene}")
            report["scenes"][scene] = _run_scene(
                scene, raw, native, paths, records, Path(cache), output,
            )
        checkpoint("aggregating_complete_fixed_inventory")
        from printforge.evaluation.geometric_comparison import aggregate_geometric_scenes

        report["comparison"] = {
            domain: {
                "aggregate": aggregate_geometric_scenes(
                    {scene: value["comparison"][domain]
                     for scene, value in report["scenes"].items()},
                    secondary=domain == "unconditioned_views",
                ),
            } for domain in ("anchors", "unconditioned_views")
        }
        report["gates"] = {
            "complete_same_run_sources": len(raw) + len(native) == 24,
            "all_scenes": set(report["scenes"]) == set(SCENE_IDS),
            "all_scenarios": all(
                set(scene["cases"]) == {spec["scenario_id"] for spec in geometric_scenarios()}
                for scene in report["scenes"].values()
            ),
            "original_predictions_preserved": all(
                scene["source_arrays_unchanged"] for scene in report["scenes"].values()
            ),
        }
        report["metric_scale_verified"] = False
        report["physical_scale_verified"] = False
        report["passed"] = all(report["gates"].values())
        report["status"] = "completed" if report["passed"] else "failed_integrity_gate"
    except Exception as exc:
        report["status"] = "failed_geometric_execution"
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
    report["elapsed_seconds"] = perf_counter() - started
    report["process_peak_rss_bytes"] = int(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    _json_file(output / "report.json", report)
    _write_tables(output, report)
    return report
