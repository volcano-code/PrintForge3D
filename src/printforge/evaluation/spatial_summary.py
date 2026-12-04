"""Same proposals under legacy and conservative spatial acceptance on fixed scenes."""
from __future__ import annotations

import csv
import hashlib
import math
import resource
import shutil
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from printforge.datasets.tum_external import (
    external_scene_manifest,
    prepare_external_fixture,
)
from printforge.datasets.tum_scenes import prepare_scene_fixture, scene_manifest
from printforge.evaluation.captured_summary import _compact_case, _load_case
from printforge.evaluation.geometric_summary import (
    _assert_preserved,
    _comparison_views,
    _family_ladder,
    _json_file,
    _load_prediction_batch,
    _processed_intrinsics,
    _save_sparse_evidence,
    _validate_sources,
    _write_derived_bundle,
)
from printforge.evaluation.metric_protocol import MEASUREMENT_SOURCE
from printforge.evaluation.metric_summary import _canonical
from printforge.evaluation.model_ablation import _bundle_digest, _camera_from_manifest
from printforge.evaluation.spatial_protocol import (
    EXTERNAL_SCENES,
    FAMILIES,
    SCENE_GROUPS,
    SCENE_IDS,
    STAGES,
    spatial_protocol,
    spatial_protocol_sha256,
    spatial_scenarios,
)
from printforge.evaluation.visibility_benchmark import _provenance


def _validate_all_sources(inputs, provenance):
    from printforge.evaluation.model_external import validate_external_sources

    raw, native, paths, records, old_checks = _validate_sources(inputs, provenance)
    ext_raw, ext_native, ext_paths, ext_records, checks = validate_external_sources(
        inputs, provenance,
    )
    for first, extra in ((raw, ext_raw), (native, ext_native), (paths, ext_paths),
                         (records, ext_records)):
        if set(first) & set(extra):
            raise ValueError("external and regression source identities overlap")
        first.update(extra)
    return raw, native, paths, records, {
        "regression": old_checks, "external": checks,
        "validated_source_conditions": len(raw) + len(native),
        "validated_prediction_reference_npz_count": 2 * (len(raw) + len(native)),
        "all_sources_match_current_package_commit_checkout_and_run": True,
    }


def _aggregate_scenes(scenes, domain, group):
    from printforge.evaluation.geometric_comparison import _contrasts, scalar_geometric_metrics

    expected = SCENE_IDS if group == "all" else SCENE_GROUPS[group]
    if set(scenes) != set(expected):
        raise ValueError("spatial aggregation requires its entire frozen scene group")
    names = [spec["scenario_id"] for spec in spatial_scenarios()]
    frames = [0, 1] if domain == "anchors" else [2, 3]
    if any(set(result["cases"]) != set(names) or result["evaluated_frame_indices"] != frames
           for result in scenes.values()):
        raise ValueError("spatial aggregation cannot omit cases or mix frame domains")
    scalar = {scene: {name: scalar_geometric_metrics(value)
                      for name, value in result["cases"].items()}
              for scene, result in scenes.items()}
    means, ranges = {}, {}
    for name in names:
        keys = scalar[expected[0]][name]
        means[name] = {key: math.fsum(scalar[scene][name][key] for scene in expected)
                            / len(expected) for key in keys}
        ranges[name] = {key: {
            "minimum": min(scalar[scene][name][key] for scene in expected),
            "maximum": max(scalar[scene][name][key] for scene in expected),
            "values_by_scene": {scene: scalar[scene][name][key] for scene in expected},
        } for key in keys}
    return {
        "aggregation": "equal arithmetic mean of scene metrics; RMSE is mean scene RMSE",
        "residual_energy_aggregation": "mean scene MSE/cross energies; not squared macro RMSE",
        "group": group, "scene_weights": {scene: 1 / len(expected) for scene in expected},
        "scene_count": len(expected), "evaluated_frame_indices": frames,
        "macro_cases": means, "scene_ranges": ranges,
        "macro_contrasts": _contrasts(means, experiment="spatial"),
        "uncertainty": "fixed descriptive public scenes; training overlap unknown",
    }


def _save_track_evidence(output, tracks):
    import numpy as np

    arrays = {"points_world": np.asarray(tracks["points_world"], dtype=np.float64),
              "fit_mask": np.asarray(tracks["fit_mask"], dtype=bool)}
    for i, pose in enumerate(tracks["camera_poses"]):
        arrays[f"view_{i}_pose_available"] = np.array(pose is not None, dtype=bool)
        if pose is not None:
            arrays[f"view_{i}_world_from_camera"] = np.asarray(pose, dtype=np.float64)
        obs = tracks["observations"][i]
        arrays[f"view_{i}_point_indices"] = np.asarray(obs["point_indices"], dtype=np.int64)
        arrays[f"view_{i}_pixels"] = np.asarray(obs["pixels"], dtype=np.float64)
    path = output / "track_geometry.npz"
    np.savez_compressed(path, **arrays)
    _json_file(output / "track_audit.json", tracks["audit"])
    return [_bundle_digest(path), _bundle_digest(output / "track_audit.json")]


def _spatial_ladder(batch, *, family, processed_intrinsics, original_intrinsics,
                  anchor_poses, sparse, tracks, baseline_m):
    from printforge.foundation_models.spatial_acceptance import refine_with_spatial_validation

    previous, scale_audit = _family_ladder(
        batch, family=family, processed_intrinsics=processed_intrinsics,
        original_intrinsics=original_intrinsics, anchor_poses=anchor_poses,
        sparse=sparse, baseline_m=baseline_m,
    )
    refined = refine_with_spatial_validation(
        previous["hard_pair"], track_geometry=tracks, original_intrinsics=original_intrinsics,
        processed_intrinsics=processed_intrinsics,
    )
    if refined["spatial_audit"]["settings"] != spatial_protocol()["spatial_acceptance"]:
        raise ValueError("actual track acceptance differs from the frozen protocol")
    stages = {name: previous[name] for name in STAGES if name in previous}
    stages.update(track_depth_candidate=refined["candidate"], track_guarded=refined["guarded"],
                  track_spatial_guarded=refined["spatial_guarded"])
    for derived in stages.values():
        _assert_preserved(previous["learned"], derived)
    return stages, scale_audit, refined["audit"], refined["spatial_audit"]


def _dense_acceptance_outcomes(scene_result):
    """Attach dense outcomes after both decisions; never feed them into a gate."""
    rows = []
    for family in FAMILIES:
        old = scene_result["track_acceptance"][family]["views"]
        new = scene_result["spatial_acceptance"][family]["views"]
        for domain in ("anchors", "unconditioned_views"):
            cases = scene_result["comparison"][domain]["cases"]
            reports = [cases[f"{family}_{stage}_518_4v"]["residual_decomposition"]["per_view"]
                       for stage in ("hard_pair", "track_depth_candidate", "track_guarded",
                                     "track_spatial_guarded")]
            for source, candidate, legacy, selected in zip(*reports, strict=True):
                i = source["frame_index"]
                if any(value["frame_index"] != i for value in (candidate, legacy, selected)):
                    raise ValueError("dense per-view identity changed")
                row = {"family": family, "view_index": i, "domain": domain,
                       "legacy_accepted": old[i]["decision"]["accepted"],
                       "accepted": new[i]["decision"]["accepted"],
                       "decision_status": new[i]["status"],
                       "dense_values_used_to_choose_correction": False}
                if row["accepted"] and not row["legacy_accepted"]:
                    raise ValueError("spatial acceptance revived a rejected correction")
                for label, value in (("source", source), ("candidate", candidate),
                                     ("legacy_selected", legacy), ("selected", selected)):
                    for frame in ("camera", "anchor"):
                        row[f"{label}_{frame}_rmse_m"] = value[frame]["total_rmse_m"]
                rows.append(row)
    return rows


def _run_scene(scene, raw, native, paths, records, cache, output):
    from printforge.evaluation.geometric_comparison import exact_geometric_comparison
    from printforge.evaluation.model_smoke import _fuse_predictions
    from printforge.reconstruction.sparse_geometry import reconstruct_sparse_geometry
    from printforge.reconstruction.track_geometry import reconstruct_track_geometry

    scene_dir = output / "scenes" / scene
    scene_dir.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    fixture = (prepare_external_fixture(cache, scene) if scene in EXTERNAL_SCENES
               else prepare_scene_fixture(cache, scene))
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
    from printforge.evaluation.geometric_protocol import geometric_protocol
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
    track_started = perf_counter()
    tracks = reconstruct_track_geometry(
        tuple(retained_rgb_paths), camera_intrinsics=original_intrinsics, anchor_poses=anchor_poses,
        image_ids=image_ids, measurement_source=MEASUREMENT_SOURCE,
    )
    track_seconds = perf_counter() - track_started
    if tracks["audit"]["settings"] != spatial_protocol()["track_geometry"]:
        raise ValueError("actual track settings differ from the frozen protocol")
    track_inputs = tracks["audit"]["inputs"]
    if (tuple(v["sha256"] for v in track_inputs["images"]) != rgb_hashes
            or tuple(v["image_id"] for v in track_inputs["images"]) != image_ids
            or _canonical(track_inputs["camera_intrinsics"])
            != _canonical([asdict(camera) for camera in original_intrinsics])
            or _canonical(track_inputs["anchor_poses"]) != _canonical(anchor_poses)):
        raise ValueError("track inputs differ from bound RGB, K or first-pair poses")
    track_bundles = _save_track_evidence(scene_dir, tracks)
    from printforge.reconstruction.track_reliability import track_reliability_diagnostics

    reliability = track_reliability_diagnostics(tracks["audit"])
    _json_file(scene_dir / "track_reliability.json", reliability)
    scene_result = {
        "scene_id": scene, "dataset_manifest": (external_scene_manifest(scene)
                                                if scene in EXTERNAL_SCENES
                                                else scene_manifest(scene)),
        "scene_group": "external" if scene in EXTERNAL_SCENES else "regression",
        "input_directory": "inputs",
        "metric_inputs": record, "input_rgb_bundles": rgb_bundles,
        "input_pose_bundles": [_bundle_digest(input_dir / name)
                               for name in ("groundtruth.txt", "metric_inputs.json")],
        "sparse_geometry": {
            "audit": sparse["audit"], "bundles": sparse_bundles,
            "elapsed_seconds": sparse_seconds,
        },
        "track_geometry": {"audit": tracks["audit"], "bundles": track_bundles,
                           "elapsed_seconds": track_seconds},
        "track_acceptance": {}, "spatial_acceptance": {},
        "track_reliability": {"audit": reliability,
                              "bundle": _bundle_digest(scene_dir / "track_reliability.json")},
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
        stages, scale_audit, acceptance_audit, spatial_audit = _spatial_ladder(
            batch, family=family, processed_intrinsics=_processed_intrinsics(report),
            original_intrinsics=original_intrinsics, anchor_poses=anchor_poses, sparse=sparse,
            baseline_m=record["baseline_m"], tracks=tracks,
        )
        scene_result["depth_calibration"][family] = scale_audit
        scene_result["track_acceptance"][family] = acceptance_audit
        scene_result["spatial_acceptance"][family] = spatial_audit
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
            if stage in spatial_protocol()["fusion_stages"]:
                mesh_started = perf_counter()
                scene_result["meshes"][name] = {
                    **_fuse_predictions(derived, case_dir, spatial_protocol()["fusion"]),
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
        "anchors": exact_geometric_comparison(
            comparison_views, original_width=width, experiment="spatial",
        ),
        "unconditioned_views": exact_geometric_comparison(
            comparison_views, secondary=True, original_width=width, experiment="spatial",
        ),
    }
    scene_result["acceptance_evaluation"] = _dense_acceptance_outcomes(scene_result)
    scene_result["source_arrays_unchanged"] = True
    scene_result["elapsed_seconds"] = perf_counter() - started
    _json_file(scene_dir / "scene.json", scene_result)
    return scene_result


def _write_tables(output, report):
    from printforge.evaluation.geometric_comparison import scalar_geometric_metrics

    lines = ["# Phase 2.8 — spatial evidence and conservative RGB validation", "",
             f"Status: {report['status']}", ""]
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
        "are retained. Proposals fit only designated training landmarks and are selected",
        "using fixed separate RGB landmarks. This internal check is not dense accuracy",
        "acceptance. All rejected candidates, fallbacks and signed residual cross terms,",
        "macros, failures, source bindings and mesh topology remain in report.json.",
    ]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_spatial(inputs: Path, output: Path, cache: Path) -> dict:
    """Run ten scenarios on three regression and two external same-run scenes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    report = {
        "protocol_version": spatial_protocol()["protocol_version"],
        "protocol_sha256": spatial_protocol_sha256(), "protocol": spatial_protocol(),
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
        print(f"Spatial validation: {stage}", flush=True)

    try:
        checkpoint("validating_runtime_and_same_run_sources")
        actual = {name: version(name) for name in spatial_protocol()["runtime_versions"]}
        if actual != spatial_protocol()["runtime_versions"]:
            raise ValueError(f"track runtime differs from fixed versions: {actual}")
        report["runtime_versions"] = actual
        raw, native, paths, records, checks = _validate_all_sources(inputs, report["provenance"])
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
        report["comparison"] = {
            domain: {
                "aggregate": _aggregate_scenes(
                    {scene: value["comparison"][domain]
                     for scene, value in report["scenes"].items()}, domain, "all"),
                "groups": {group: _aggregate_scenes(
                    {scene: report["scenes"][scene]["comparison"][domain] for scene in names},
                    domain, group) for group, names in SCENE_GROUPS.items()},
            } for domain in ("anchors", "unconditioned_views")
        }
        report["gates"] = {
            "complete_same_run_sources": len(raw) + len(native) == 28,
            "all_scenes": set(report["scenes"]) == set(SCENE_IDS),
            "all_scenarios": all(
                set(scene["cases"]) == {spec["scenario_id"] for spec in spatial_scenarios()}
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
        report["status"] = "failed_spatial_execution"
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
    report["elapsed_seconds"] = perf_counter() - started
    report["process_peak_rss_bytes"] = int(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    _json_file(output / "report.json", report)
    _write_tables(output, report)
    return report
