"""Matched geometry, fixed scene weighting, and artifact validation regressions."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from printforge.datasets.tum_scenes import SCENE_IDS, scene_manifest
from printforge.evaluation import captured_summary as module
from printforge.evaluation.captured_protocol import captured_protocol, captured_protocol_sha256
from printforge.evaluation.captured_summary import (
    _load_case,
    _validate_report_provenance,
    aggregate_scene_comparisons,
    exact_scene_comparison,
    summarize_captured,
)
from printforge.foundation_models.pinned_runtime import model_lock

_CASES = tuple(case["case_id"] for case in captured_protocol()["cases"])


def _views():
    np = pytest.importorskip("numpy")
    result = {}
    for case in _CASES:
        result[case] = []
        for _ in range(2):
            points = np.array([[[0., 0., 1.], [1., 0., 1.], [2., 0., 1.]]])
            result[case].append({
                "raw_pixel_ids": np.array([[0, 8, 16]], dtype=np.int64),
                "reference": np.ones((1, 3)), "prediction": np.ones((1, 3)),
                "mask": np.ones((1, 3), dtype=bool), "reference_points": points.copy(),
                "prediction_points": points.copy(),
                "reference_pose": np.eye(4), "prediction_pose": np.eye(4),
            })
    return result


def test_perfect_geometry_retains_all_cases_and_all_four_factor_contrasts():
    comparison = exact_scene_comparison(_views())
    assert len(comparison["contrasts"]) == 4
    assert set(comparison["cases"]) == set(_CASES)
    for case in comparison["cases"].values():
        assert case["all_case_common_mask"]["mae_m"] == 0
        assert case["common_camera_points"]["mean_m"] == 0
        assert case["common_camera_points"]["paired_valid_pixels"] == 6
        assert case["observed_surface"]["accuracy"]["mean_m"] == 0
        assert case["observed_surface"]["thresholds"][2]["f1"] == 1


def test_learned_ray_lateral_errors_remain_visible_when_camera_depth_is_perfect():
    views = _views()
    for view in views[_CASES[1]]:
        view["prediction_points"][..., 0] += .2
    result = exact_scene_comparison(views)["cases"][_CASES[1]]
    assert result["all_case_common_mask"]["mae_m"] == 0
    assert result["common_camera_points"]["mean_m"] == pytest.approx(.2)
    assert result["observed_surface"]["accuracy"]["mean_m"] == pytest.approx(.2)
    assert result["observed_surface"]["thresholds"][2]["f1"] == 0


def test_reference_surface_recall_retains_missing_predictions_in_denominator():
    views = _views()
    for view in views[_CASES[-1]]:
        view["mask"][0, 2] = False
    comparison = exact_scene_comparison(views)
    assert comparison["frame_domains"][0]["all_case_prediction_coverage"] == pytest.approx(2 / 3)
    for result in comparison["cases"].values():
        assert result["common_camera_points"]["paired_valid_pixels"] == 4
        assert result["observed_surface"]["reference_point_count"] == 6
        assert result["observed_surface"]["prediction_point_count"] == 4
        assert result["observed_surface"]["thresholds"][2]["recall"] == pytest.approx(2 / 3)
        assert result["common_camera_points"]["thresholds"][2]["reference_recall"] == 2 / 3
    assert comparison["cases"][_CASES[0]]["individual_mask"]["prediction_coverage"] == 1
    assert comparison["cases"][_CASES[-1]]["individual_mask"]["prediction_coverage"] == 2 / 3


def test_sampling_intersection_uses_source_identity_even_when_native_order_changes():
    np = pytest.importorskip("numpy")
    views = _views()
    for view in views[_CASES[0]]:
        for key in ("raw_pixel_ids", "reference", "prediction", "mask",
                    "reference_points", "prediction_points"):
            view[key] = np.flip(view[key], axis=1).copy()
    assert exact_scene_comparison(views)["cases"][_CASES[0]]["common_camera_points"]["mean_m"] == 0
    for view in views[_CASES[1]]:
        for key in ("raw_pixel_ids", "reference", "prediction", "mask",
                    "reference_points", "prediction_points"):
            view[key] = view[key][:, :2]
    result = exact_scene_comparison(views)
    assert all(domain["common_sample_pixels"] == 2 for domain in result["frame_domains"])
    assert all(case["all_case_common_mask"]["paired_valid_pixels"] == 4
               for case in result["cases"].values())


def test_large_positive_predictions_are_errors_not_removed_by_reference_maximum():
    views = _views()
    for view in views[_CASES[-1]]:
        view["prediction"][:] = 8
        view["prediction_points"][..., 2] = 8
    result = exact_scene_comparison(views)["cases"][_CASES[-1]]
    assert result["all_case_common_mask"]["prediction_coverage"] == 1
    assert result["all_case_common_mask"]["mae_m"] == 7
    assert result["common_camera_points"]["mean_m"] == 7


def test_relative_pose_error_affects_anchor_surface_but_not_per_camera_xyz():
    views = _views()
    views[_CASES[0]][1]["prediction_pose"][0, 3] = .1
    result = exact_scene_comparison(views)["cases"][_CASES[0]]
    assert result["common_camera_points"]["mean_m"] == 0
    assert result["relative_pose"]["aggregate"]["translation_mean_error_m"] == .1
    assert result["observed_surface"]["accuracy"]["mean_m"] == pytest.approx(.05)


@pytest.mark.parametrize("corruption,message", [
    ("missing", "complete four-case"), ("missing_view", "exactly two"),
    ("duplicate_id", "injective"), ("negative_id", "nonnegative"),
    ("float_id", "integer grid"), ("shape", "identical grid"),
    ("mask", "boolean"), ("reference_depth", "inconsistent sensor"),
    ("reference_points", "inconsistent sensor"), ("reference_pose", "inconsistent sensor"),
    ("no_shared", "shared valid"),
])
def test_scene_comparison_rejects_changed_or_unusable_pairing(corruption, message):
    views = _views()
    view = views[_CASES[0]][0]
    if corruption == "missing":
        del views[_CASES[0]]
    elif corruption == "missing_view":
        views[_CASES[0]].pop()
    elif corruption == "duplicate_id":
        view["raw_pixel_ids"][0, 1] = 0
    elif corruption == "negative_id":
        view["raw_pixel_ids"][0, 0] = -1
    elif corruption == "float_id":
        view["raw_pixel_ids"] = view["raw_pixel_ids"].astype(float)
    elif corruption == "shape":
        view["prediction"] = view["prediction"][:, :2]
    elif corruption == "mask":
        view["mask"] = view["mask"].astype(int) + 1
    elif corruption == "reference_depth":
        view["reference"][0, 1] = 2
    elif corruption == "reference_points":
        view["reference_points"][0, 1, 0] = 2
    elif corruption == "reference_pose":
        view["reference_pose"][0, 3] = 1
    elif corruption == "no_shared":
        view["mask"][:] = False
    with pytest.raises(ValueError, match=message):
        exact_scene_comparison(views)


def test_macro_uses_equal_scene_weight_and_retains_scene_ranges_and_losing_contrasts():
    comparisons = {}
    for scene, offset in zip(SCENE_IDS, (0., .1, .5), strict=True):
        views = _views()
        for view in views[_CASES[1]]:
            view["prediction_points"][..., 0] += offset
        comparisons[scene] = exact_scene_comparison(views)
    result = aggregate_scene_comparisons(comparisons)
    assert result["macro_cases"][_CASES[1]]["camera_point_mean_m"] == pytest.approx(.2)
    assert result["scene_ranges"][_CASES[1]]["camera_point_mean_m"]["maximum"] == .5
    assert len(result["macro_contrasts"]) == 4
    contrast = next(c for c in result["macro_contrasts"] if c["control"] == _CASES[0]
                    and c["treatment"] == _CASES[1])
    assert contrast["treatment_minus_control"]["camera_point_mean_m"] == pytest.approx(.2)
    assert all(value == 1 / 3 for value in result["scene_weights"].values())
    del comparisons[SCENE_IDS[0]]
    with pytest.raises(ValueError, match="all three"):
        aggregate_scene_comparisons(comparisons)


def _complete_reports():
    reports, lock, protocol = {}, model_lock(), captured_protocol()
    for scene in SCENE_IDS:
        for case in protocol["cases"]:
            manifest = scene_manifest(scene)
            reports[(scene, case["case_id"])] = {
                "scene_id": scene, "case": case, "protocol": protocol,
                "protocol_version": protocol["protocol_version"],
                "protocol_sha256": captured_protocol_sha256(),
                "status": "completed", "passed": True, "model_inference_executed": True,
                "inference_seconds": 2.0, "process_peak_rss_bytes": 1024 ** 3,
                "random_seed": 0, "torch_threads": 4,
                "provenance": {
                    "source_commit": "a" * 40, "checkout_commit": "b" * 40,
                    "python_package_sha256": "c" * 64,
                    "github_run_url": "https://github.com/example/repo/actions/runs/1",
                    "working_tree_dirty": False, "platform": f"runner-{scene}-{case['case_id']}",
                },
                "dataset_manifest": manifest,
                "evaluation": {"sensor_provenance": {
                    **{key: manifest[key] for key in (
                        "protocol_version", "dataset", "sequence", "source_kind", "archive",
                        "depth_divisor_per_meter", "pose_convention", "pose_association",
                    )},
                    "selected_members": manifest["members"],
                    "source_intrinsics": manifest["camera"],
                    "stride": 1, "model_inference": False, "metric_scale_verified": False,
                    "associations": [dict(manifest["frames"][index])
                                     for index in case["frame_indices"]],
                }},
                "runtime": {
                    "sources": {
                        "mapanything": {"revision": lock["source"]["revision"],
                                        "working_tree_clean": True},
                        "dinov2": {"revision": lock["encoder_source"]["revision"],
                                   "working_tree_clean": True},
                    },
                    "versions": lock["runtime_versions"],
                    "checkpoint_repository": lock["checkpoint"]["repository"],
                    "checkpoint_revision": lock["checkpoint"]["revision"],
                    "checkpoint_files": {name: dict(spec, verified=True)
                                         for name, spec in lock["checkpoint"]["files"].items()},
                    "encoder_import_verified": True,
                },
                "model_metadata": {
                    "checkpoint": lock["checkpoint"]["repository"],
                    "checkpoint_revision": lock["checkpoint"]["revision"],
                    "adapter_source_contract_revision": lock["source"]["revision"],
                    "checkpoint_loading_strict": True, "local_files_only": True,
                    "inference_use_amp": False, "memory_efficient_inference": True,
                    "minibatch_size": 1,
                    "input_modalities": case["input_modalities"], "metric_scale_verified": False,
                    "input_sha256": [
                        manifest["members"][manifest["frames"][index]["rgb_path"]]["sha256"]
                        for index in case["frame_indices"]
                    ],
                },
            }
    return copy.deepcopy(reports)


def test_provenance_accepts_bound_protocol_runtime_and_distinct_host_observations():
    reports = _complete_reports()
    current = dict(next(iter(reports.values()))["provenance"], platform="summary-runner")
    result = _validate_report_provenance(reports, current)
    assert result["condition_count"] == 12
    assert result["all_runtimes_and_weights_pinned"] is True


@pytest.mark.parametrize("change,message", [
    ("source", "provenance differs"), ("dirty", "must be clean"),
    ("protocol", "fixed captured protocol"), ("manifest", "pinned public fixture"),
    ("input", "input hash"), ("runtime_version", "pinned sources"),
    ("runtime_weights", "pinned sources"), ("model_source", "loading or inference"),
    ("amp", "loading or inference"), ("modality", "inference/modality"),
    ("timing", "timing"), ("rss", "peak RSS"), ("seed", "seed"), ("threads", "thread"),
])
def test_provenance_rejects_stale_sources_changed_inputs_runtime_and_missing_resources(
    change, message,
):
    reports = _complete_reports()
    report = reports[(SCENE_IDS[0], _CASES[0])]
    if change == "source":
        report["provenance"]["source_commit"] = "d" * 40
    elif change == "dirty":
        report["provenance"]["working_tree_dirty"] = True
    elif change == "protocol":
        report["protocol_sha256"] = "0" * 64
    elif change == "manifest":
        path = report["dataset_manifest"]["frames"][0]["rgb_path"]
        report["dataset_manifest"]["members"][path]["sha256"] = "e" * 64
        report["model_metadata"]["input_sha256"][0] = "e" * 64
    elif change == "input":
        report["model_metadata"]["input_sha256"][0] = "e" * 64
    elif change == "runtime_version":
        report["runtime"]["versions"]["torch"] = "0.0"
    elif change == "runtime_weights":
        report["runtime"]["checkpoint_files"]["model.safetensors"]["verified"] = False
    elif change == "model_source":
        report["model_metadata"]["adapter_source_contract_revision"] = "e" * 40
    elif change == "amp":
        report["model_metadata"]["inference_use_amp"] = True
    elif change == "modality":
        report["model_metadata"]["input_modalities"] = ["rgb", "depth"]
    elif change == "timing":
        report["inference_seconds"] = float("inf")
    elif change == "rss":
        report["process_peak_rss_bytes"] = True
    elif change == "seed":
        report["random_seed"] = 42
    elif change == "threads":
        report["torch_threads"] = 5
    with pytest.raises(ValueError, match=message):
        _validate_report_provenance(reports)


def test_identically_stale_artifacts_fail_binding_to_current_summary_run():
    reports = _complete_reports()
    current = dict(next(iter(reports.values()))["provenance"], github_run_url="current-run")
    with pytest.raises(ValueError, match="current summary"):
        _validate_report_provenance(reports, current)


def _bundles(tmp_path, corruption=None, *, case_id=None):
    np = pytest.importorskip("numpy")
    from printforge.evaluation.captured_geometry import reference_camera_points
    from printforge.foundation_models.contracts import CameraIntrinsics

    report = _complete_reports()[(SCENE_IDS[0], case_id or _CASES[0])]
    report["case"]["expected_output_wh"] = [3, 1]
    camera_spec = report["dataset_manifest"]["camera"]
    camera = CameraIntrinsics(**{key: camera_spec[key]
                                 for key in ("fx", "fy", "cx", "cy", "width", "height")})
    ids = np.array([[0, 8, 16]], dtype=np.int64)
    depth = np.ones((1, 3))
    points = reference_camera_points(depth, ids, camera)
    predictions, evaluation, audits = {}, {}, []
    for index in report["case"]["frame_indices"]:
        predictions.update({
            f"view_{index}_depth": depth.copy(),
            f"view_{index}_confidence": np.ones_like(depth),
            f"view_{index}_valid_mask": np.ones_like(depth, dtype=bool),
            f"view_{index}_pointmap": points.copy(),
            f"view_{index}_world_from_camera": np.eye(4),
            f"view_{index}_intrinsics": np.eye(3),
        })
        evaluation.update({
            f"view_{index}_reference_depth": depth.copy(),
            f"view_{index}_reference_camera_points": points.copy(),
            f"view_{index}_raw_pixel_ids": ids.copy(),
            f"view_{index}_reference_world_from_camera": np.eye(4),
        })
        audits.append({"frame_index": index, "preprocessing_audit": {
            "source_pixel_count": 640 * 480, "sampled_pixel_count": 3,
            "rgb_only_and_known_k_pixels_identical": True,
            "raw_pixel_ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        }})
    if corruption == "mask_shape":
        predictions["view_0_valid_mask"] = np.ones((1, 2), dtype=bool)
    elif corruption == "float_ids":
        evaluation["view_0_raw_pixel_ids"] = ids.astype(float)
    elif corruption == "duplicate_ids":
        evaluation["view_0_raw_pixel_ids"][0, 1] = 0
    elif corruption == "point_rays":
        evaluation["view_0_reference_camera_points"][0, 1, 0] += .1
    elif corruption == "pose":
        evaluation["view_0_reference_world_from_camera"][0, 0] = 2
    elif corruption == "nonfinite_model":
        predictions["view_0_pointmap"][0, 1, 0] = float("nan")
    elif corruption == "confidence":
        predictions["view_0_confidence"][0, 1] = 2
    np.savez_compressed(tmp_path / "predictions.npz", **predictions)
    np.savez_compressed(tmp_path / "evaluation.npz", **evaluation)
    report["evaluation"] = {"views": audits}
    report["bundles"] = [{
        "file": name, "bytes": (tmp_path / name).stat().st_size,
        "sha256": hashlib.sha256((tmp_path / name).read_bytes()).hexdigest(),
    } for name in ("predictions.npz", "evaluation.npz")]
    return report


def test_npz_loader_preserves_exact_reference_and_predicted_geometry(tmp_path):
    np = pytest.importorskip("numpy")
    report = _bundles(tmp_path)
    views = _load_case(tmp_path / "report.json", report)
    assert len(views) == 2
    assert np.array_equal(views[0]["reference_points"], views[0]["prediction_points"])
    assert views[0]["raw_pixel_ids"].tolist() == [[0, 8, 16]]


@pytest.mark.parametrize("corruption,message", [
    ("mask_shape", "fixed resolution"), ("float_ids", "source pixel IDs"),
    ("duplicate_ids", "source pixel IDs"), ("point_rays", "original sensor pixel rays"),
    ("pose", "orthonormal"), ("nonfinite_model", "invalid camera-frame points"),
    ("confidence", "confidence"),
])
def test_npz_loader_rejects_geometry_identity_and_shape_changes(tmp_path, corruption, message):
    report = _bundles(tmp_path, corruption)
    with pytest.raises(ValueError, match=message):
        _load_case(tmp_path / "report.json", report)


def test_npz_checksum_and_pixel_trace_are_checked_before_comparison(tmp_path):
    report = _bundles(tmp_path)
    report["evaluation"]["views"][0]["preprocessing_audit"]["raw_pixel_ids_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="preprocessing audit"):
        _load_case(tmp_path / "report.json", report)
    (tmp_path / "predictions.npz").write_bytes(b"changed bytes")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _load_case(tmp_path / "report.json", report)


def _write_report(inputs, folder, report):
    path = inputs / folder
    path.mkdir(parents=True)
    (path / "report.json").write_text(json.dumps(report))


def test_missing_scene_conditions_remain_incomplete_with_reviewable_outputs(tmp_path):
    inputs, output = tmp_path / "inputs", tmp_path / "summary"
    report = _complete_reports()[(SCENE_IDS[0], _CASES[0])]
    _write_report(inputs, "one", report)
    result = summarize_captured(inputs, output)
    assert result["status"] == "incomplete"
    assert len(result["failure"]["missing_conditions"]) == 11
    assert result["passed"] is False
    assert json.loads((output / "report.json").read_text()) == json.loads(json.dumps(result))
    assert "No complete comparison" in (output / "comparison.md").read_text()
    assert (output / "comparison.csv").read_text().startswith("scene,case,")


def test_duplicate_scene_condition_is_a_saved_validation_failure(tmp_path):
    inputs, output = tmp_path / "inputs", tmp_path / "summary"
    report = _complete_reports()[(SCENE_IDS[0], _CASES[0])]
    _write_report(inputs, "one", report)
    _write_report(inputs, "duplicate", report)
    result = summarize_captured(inputs, output)
    assert result["status"] == "failed_summary_validation"
    assert "duplicate report" in result["failure"]["message"]


def test_failed_condition_is_not_dropped_even_with_all_twelve_reports(tmp_path):
    inputs, output = tmp_path / "inputs", tmp_path / "summary"
    reports = _complete_reports()
    for i, report in enumerate(reports.values()):
        if i == 1:
            report.update(passed=False, status="failed", stage="inference",
                          failure={"type": "TimeoutError", "message": "bounded runtime"})
        _write_report(inputs, str(i), report)
    result = summarize_captured(inputs, output)
    assert result["status"] == "incomplete"
    assert result["failure"]["missing_conditions"] == []
    assert result["failure"]["failed_conditions"] == [f"{SCENE_IDS[0]}/{_CASES[1]}"]


def test_complete_summary_exercises_validation_metrics_macro_and_all_output_formats(tmp_path,
                                                                                   monkeypatch):
    reports = _complete_reports()
    inputs, output = tmp_path / "inputs", tmp_path / "summary"
    for i, report in enumerate(reports.values()):
        _write_report(inputs, str(i), report)
    monkeypatch.setattr(module, "_provenance", lambda: next(iter(reports.values()))["provenance"])
    monkeypatch.setattr(
        module, "_load_case", lambda _path, report: _views()[report["case"]["case_id"]],
    )
    result = summarize_captured(inputs, output)
    assert result["status"] == "completed", result.get("failure")
    assert result["passed"] is True
    assert set(result["comparison"]["scenes"]) == set(SCENE_IDS)
    assert len((output / "comparison.csv").read_text().splitlines()) == 17
    assert "equal_scene_macro" in (output / "comparison.md").read_text()
    assert json.loads((output / "report.json").read_text()) == json.loads(json.dumps(result))


def test_non_anchor_views_are_validated_even_though_primary_metrics_use_first_two(tmp_path):
    np = pytest.importorskip("numpy")
    report = _bundles(tmp_path, case_id="rgb_518_4v")
    views = _load_case(tmp_path / "report.json", report)
    assert len(views) == 2
    path = tmp_path / "evaluation.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["view_3_reference_camera_points"][0, 1, 0] += .1
    np.savez_compressed(path, **arrays)
    for bundle in report["bundles"]:
        if bundle["file"] == path.name:
            bundle.update(
                bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
    with pytest.raises(ValueError, match="original sensor pixel rays"):
        _load_case(tmp_path / "report.json", report)


def test_nonfinite_json_report_is_retained_as_failure_without_breaking_summary_serialization(
    tmp_path,
):
    inputs, output = tmp_path / "inputs", tmp_path / "summary"
    report = _complete_reports()[(SCENE_IDS[0], _CASES[0])]
    report["inference_seconds"] = float("nan")
    _write_report(inputs, "nonfinite", report)
    result = summarize_captured(inputs, output)
    assert result["status"] == "failed_summary_validation"
    assert "nonfinite JSON" in result["failure"]["message"]
    assert json.loads((output / "report.json").read_text()) == result


@pytest.mark.parametrize("field,value", [
    ("sequence", "different_scene"), ("source_kind", "synthetic_rgbd"),
    ("archive", {}), ("selected_members", {}), ("source_intrinsics", {}),
    ("depth_divisor_per_meter", 1000.), ("pose_convention", "world_to_camera"),
    ("pose_association", "nearest_unbounded"), ("model_inference", True),
    ("stride", 8), ("metric_scale_verified", True),
])
def test_sensor_reference_metadata_is_bound_to_pinned_scene(field, value):
    reports = _complete_reports()
    report = reports[(SCENE_IDS[1], _CASES[0])]
    report["evaluation"]["sensor_provenance"][field] = value
    with pytest.raises(ValueError, match="sensor provenance"):
        _validate_report_provenance(reports)


@pytest.mark.parametrize("change,message", [
    ("missing", "count"), ("reorder", "timestamp order"),
    ("depth_path", "frame identities"), ("rgb_index", "frame identities"),
    ("depth_timestamp", "timestamp order"), ("reference_from_other_scene", "frame identities"),
])
def test_sensor_associations_retain_selected_frame_paths_indices_and_timestamp_order(
    change, message,
):
    reports = _complete_reports()
    report = reports[(SCENE_IDS[1], _CASES[1])]
    associations = report["evaluation"]["sensor_provenance"]["associations"]
    if change == "missing":
        associations.pop()
    elif change == "reorder":
        associations.reverse()
    elif change == "depth_path":
        associations[0]["depth_path"] = "depth/different.png"
    elif change == "rgb_index":
        associations[-1]["rgb_index"] = 240
    elif change == "depth_timestamp":
        associations[0]["depth_timestamp"] = associations[1]["depth_timestamp"]
    elif change == "reference_from_other_scene":
        associations[0] = dict(scene_manifest(SCENE_IDS[0])["frames"][0])
    with pytest.raises(ValueError, match=message):
        _validate_report_provenance(reports)


def test_sensor_pose_bracket_diagnostics_are_optional_but_consistent_when_present():
    reports = _complete_reports()
    report = reports[(SCENE_IDS[0], _CASES[0])]
    association = report["evaluation"]["sensor_provenance"]["associations"][0]
    timestamp = float(association["depth_timestamp"])
    association["pose"] = {
        "left_timestamp": timestamp, "right_timestamp": timestamp,
        "interval_seconds": 0., "interpolation_fraction": 0.,
    }
    assert _validate_report_provenance(reports)["all_sensor_reference_identities_pinned"] is True
    association["pose"]["interpolation_fraction"] = .5
    with pytest.raises(ValueError, match="selected depth time"):
        _validate_report_provenance(reports)
    association["pose"]["interpolation_fraction"] = float("nan")
    with pytest.raises(ValueError, match="must be finite"):
        _validate_report_provenance(reports)
