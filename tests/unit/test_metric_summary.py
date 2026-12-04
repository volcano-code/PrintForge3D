"""Fixed inputs, honest constraints, matched domains, and strict metric reports."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from printforge.datasets.tum_scenes import SCENE_IDS, scene_manifest
from printforge.evaluation import metric_summary as module
from printforge.evaluation.captured_protocol import (
    CASE_IDS,
    captured_case,
    captured_protocol,
    captured_protocol_sha256,
)
from printforge.evaluation.captured_summary import _load_case
from printforge.evaluation.metric_protocol import (
    NATIVE_CASE_IDS,
    metric_protocol,
    metric_protocol_sha256,
    metric_scenarios,
    native_case,
)
from printforge.evaluation.metric_summary import (
    _scaled_views,
    _validate_calibration,
    _validate_metric_inputs,
    _validate_native_reports,
    aggregate_metric_scenes,
    baseline_sensitivity,
    exact_metric_comparison,
    summarize_metric,
)
from printforge.foundation_models.pinned_runtime import model_lock


def _view(frame):
    np = pytest.importorskip("numpy")
    points = np.array([[[0., 0., 1.], [.08, 0., 1.], [.16, 0., 1.]]])
    pose = np.eye(4)
    pose[0, 3] = frame * .2
    return {
        "raw_pixel_ids": np.array([[0, 8, 16]], dtype=np.int64),
        "reference": np.ones((1, 3)), "prediction": np.ones((1, 3)),
        "mask": np.ones((1, 3), dtype=bool),
        "reference_points": points.copy(), "prediction_points": points.copy(),
        "reference_pose": pose.copy(), "prediction_pose": pose.copy(),
    }


def _scenarios(*, secondary=False):
    return {spec["scenario_id"]: [_view(i) for i in range(spec["view_count"])]
            for spec in metric_scenarios() if not secondary or spec["view_count"] == 4}


def test_primary_keeps_eight_scenarios_complete_contrasts_and_honest_annotations():
    comparison = exact_metric_comparison(_scenarios())
    assert len(comparison["cases"]) == 8
    assert len(comparison["contrasts"]) == 12
    assert comparison["evaluated_frame_indices"] == [0, 1]
    for name, result in comparison["cases"].items():
        assert result["common_camera_points"]["mean_m"] == 0
        assert result["observed_surface"]["thresholds"][2]["f1"] == 1
        corrected = name.startswith("baseline")
        for field in ("individual_mask", "all_case_common_mask", "common_camera_points"):
            assert result[field]["prediction_correction_applied"] is corrected
            assert (result[field]["scale_alignment"] != "none") is corrected
        for depth_bin in result["all_case_common_mask"]["depth_bins"]:
            assert (depth_bin["scale_alignment"] != "none") is corrected
            if "prediction_correction_applied" in depth_bin:
                assert depth_bin["prediction_correction_applied"] is corrected
        assert result["constraint"]["metric_scale_verified"] is False
        assert "not independent acceptance" in result["motion_interpretation"]


def test_secondary_camera_two_pose_error_is_not_removed_by_reanchoring():
    scenes = _scenarios(secondary=True)
    name = "pose_metric_518_4v"
    scenes[name][2]["prediction_pose"][0, 3] += .4
    scenes[name][3]["prediction_pose"][0, 3] += .4
    comparison = exact_metric_comparison(scenes, secondary=True)
    result = comparison["cases"][name]
    assert comparison["evaluated_frame_indices"] == [2, 3]
    assert comparison["origin_frame_index"] == 0
    assert comparison["frames_not_supplied_as_pose_inputs"] is True
    assert result["common_camera_points"]["mean_m"] == 0
    assert result["relative_pose"]["aggregate"]["relative_pose_count"] == 2
    assert result["relative_pose"]["aggregate"]["translation_mean_error_m"] == pytest.approx(.4)
    assert result["observed_surface"]["accuracy"]["mean_m"] > .1
    audit = result["observed_surface_sampling"]["prediction"]
    assert audit["contributing_frame_indices"] == [2, 3]
    assert audit["views"][0]["selected_points"] == 0


def test_missing_predictions_remain_in_sensor_recall_denominator():
    scenarios = _scenarios()
    for view in scenarios["pose_metric_518_4v"][:2]:
        view["mask"][0, -1] = False
    comparison = exact_metric_comparison(scenarios)
    for result in comparison["cases"].values():
        assert result["common_camera_points"]["paired_valid_pixels"] == 4
        assert result["observed_surface"]["reference_point_count"] == 6
        assert result["observed_surface"]["prediction_point_count"] == 4
        assert result["observed_surface"]["thresholds"][2]["recall"] < 1
    assert comparison["cases"]["raw_518_2v"]["individual_mask"]["prediction_coverage"] == 1


def test_positive_scaled_predictions_above_reference_cutoff_are_retained_as_errors():
    scenarios = _scenarios()
    for view in scenarios["baseline_518_2v"]:
        view["prediction"] *= 8
        view["prediction_points"] *= 8
    result = exact_metric_comparison(scenarios)["cases"]["baseline_518_2v"]
    assert result["all_case_common_mask"]["mae_m"] == 7
    assert result["all_case_common_mask"]["prediction_coverage"] == 1


@pytest.mark.parametrize("corruption,message", [
    ("missing", "inventory"), ("view_count", "view count"),
    ("reference", "inconsistent sensor"), ("reference_points", "inconsistent sensor"),
    ("reference_pose", "inconsistent sensor"), ("origin", "camera-zero"),
    ("duplicate", "injective"), ("no_pairs", "shared valid"),
])
def test_comparison_rejects_changed_inventory_and_reference_identity(corruption, message):
    scenarios = _scenarios()
    view = scenarios["raw_518_2v"][1]
    if corruption == "missing":
        del scenarios["raw_518_2v"]
    elif corruption == "view_count":
        scenarios["raw_518_2v"].pop()
    elif corruption == "reference":
        view["reference"][0, 0] = 2
    elif corruption == "reference_points":
        view["reference_points"][0, 0, 0] = 2
    elif corruption == "reference_pose":
        view["reference_pose"][0, 3] = 2
    elif corruption == "origin":
        scenarios["raw_518_2v"][0]["reference_pose"][0, 3] = 2
    elif corruption == "duplicate":
        view["raw_pixel_ids"][0, 1] = 0
    elif corruption == "no_pairs":
        view["mask"][:] = False
    with pytest.raises(ValueError, match=message):
        exact_metric_comparison(scenarios)


def test_original_pixel_ids_control_comparison_when_array_order_changes():
    np = pytest.importorskip("numpy")
    scenarios = _scenarios()
    for view in scenarios["raw_518_2v"]:
        for key in ("raw_pixel_ids", "reference", "prediction", "mask", "reference_points",
                    "prediction_points"):
            view[key] = np.flip(view[key], axis=1).copy()
    result = exact_metric_comparison(scenarios)
    assert result["cases"]["raw_518_2v"]["common_camera_points"]["mean_m"] == 0


def test_scale_summary_transforms_prediction_only_and_keeps_reference_unchanged():
    np = pytest.importorskip("numpy")
    views = [_view(i) for i in range(4)]
    before = copy.deepcopy(views)
    scaled, audit = _scaled_views(views, .4, image_ids=["rgb0", "rgb1"])
    assert audit["scale_factor"] == pytest.approx(2)
    for original, result, saved in zip(views, scaled, before, strict=True):
        for key in original:
            assert np.array_equal(original[key], saved[key])
        assert np.array_equal(result["prediction"], original["prediction"] * 2)
        assert np.array_equal(result["prediction_points"], original["prediction_points"] * 2)
        assert np.array_equal(
            result["prediction_pose"][:3, :3], original["prediction_pose"][:3, :3],
        )
        assert np.array_equal(
            result["prediction_pose"][:3, 3], original["prediction_pose"][:3, 3] * 2,
        )
        for key in ("reference", "reference_points", "reference_pose", "mask", "raw_pixel_ids"):
            assert np.array_equal(result[key], original[key])


def test_scale_operation_never_uses_reference_depth_or_reference_pose_to_choose_factor():
    views = [_view(0), _view(1)]
    first, audit = _scaled_views(views, .3, image_ids=["a", "b"])
    for view in views:
        view["reference"] *= 100
        view["reference_points"] *= 100
        view["reference_pose"][0, 3] += 100
    second, changed_audit = _scaled_views(views, .3, image_ids=["a", "b"])
    assert audit == changed_audit
    assert second[1]["prediction_pose"].tolist() == first[1]["prediction_pose"].tolist()


@pytest.mark.parametrize("secondary", [False, True])
def test_sensitivity_uses_three_fixed_factors_and_same_comparison_masks(secondary):
    scenarios = _scenarios(secondary=secondary)
    result = baseline_sensitivity(scenarios, secondary=secondary)
    assert result["measurement_multipliers"] == [.95, 1., 1.05]
    assert result["case_selection_or_parameter_fit"] is False
    assert len(result["cases"]) == (1 if secondary else 2)
    for values in result["cases"].values():
        assert [r["paired_valid_pixels"] for r in values] == [6, 6, 6]
        assert values[1]["depth_mae_m"] == 0
        assert values[0]["depth_mae_m"] == pytest.approx(.05)
        assert values[2]["depth_mae_m"] == pytest.approx(.05)


def test_sensitivity_refuses_changed_grid_or_incomplete_inventory():
    scenarios = _scenarios()
    scenarios["raw_518_2v"][0]["raw_pixel_ids"][0, 0] = 1
    with pytest.raises(ValueError, match="source-pixel grids"):
        baseline_sensitivity(scenarios)
    del scenarios["raw_518_2v"]
    with pytest.raises(ValueError, match="inventory"):
        baseline_sensitivity(scenarios)


@pytest.mark.parametrize("secondary", [False, True])
def test_macros_weight_scenes_equally_preserve_losses_and_require_full_inventory(secondary):
    comparisons = {}
    for scene, offset in zip(SCENE_IDS, (0., .1, .5), strict=True):
        scenarios = _scenarios(secondary=secondary)
        for view in scenarios["pose_metric_518_4v"]:
            view["prediction_points"][..., 0] += offset
        comparisons[scene] = exact_metric_comparison(scenarios, secondary=secondary)
    result = aggregate_metric_scenes(comparisons, secondary=secondary)
    assert result["macro_cases"]["pose_metric_518_4v"]["camera_point_mean_m"] == pytest.approx(.2)
    assert result["scene_ranges"]["pose_metric_518_4v"]["camera_point_mean_m"]["maximum"] == .5
    assert len(result["macro_contrasts"]) == (4 if secondary else 12)
    del comparisons[SCENE_IDS[-1]]
    with pytest.raises(ValueError, match="all three"):
        aggregate_metric_scenes(comparisons, secondary=secondary)


def _report(scene, case_id, *, native=False):
    case = native_case(case_id) if native else captured_case(case_id)
    manifest, lock = scene_manifest(scene), model_lock()
    protocol = metric_protocol() if native else captured_protocol()
    camera, count = manifest["camera"], len(case["frame_indices"])
    original = [[camera["fx"], 0.0, camera["cx"]],
                [0.0, camera["fy"], camera["cy"]], [0.0, 0.0, 1.0]]
    processed_camera = {
        "fx": 437.24334716796875, "fy": 440.3466796875,
        "cx": 258.989990234375, "cy": 202.11500549316406,
        "width": 518, "height": 392, "model": "PINHOLE", "distortion": [],
    }
    processed = [[processed_camera["fx"], 0.0, processed_camera["cx"]],
                 [0.0, processed_camera["fy"], processed_camera["cy"]], [0.0, 0.0, 1.0]]
    return {
        "scene_id": scene, "case": case, "protocol": protocol,
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": metric_protocol_sha256() if native else captured_protocol_sha256(),
        "status": "completed", "passed": True, "model_inference_executed": True,
        "inference_seconds": 1., "process_peak_rss_bytes": 1024,
        "random_seed": 0, "torch_threads": 4,
        "provenance": {
            "source_commit": "a" * 40, "checkout_commit": "b" * 40,
            "python_package_sha256": "c" * 64,
            "github_run_url": "https://github.com/example/repo/actions/runs/1",
            "working_tree_dirty": False,
        },
        "dataset_manifest": manifest,
        "evaluation": {"pose_input_reference_separation": {
            "input_timestamp": "rgb", "evaluation_timestamp": "depth",
            "input_view_indices": [0, 1],
            "pose_free_view_indices": list(range(2, count)),
            "sensor_depth_decoded_after_inference": True,
        }, "views": [{"preprocessing_audit": {
            "reference_intrinsics": copy.deepcopy(processed_camera),
        }} for _ in range(count)], "sensor_provenance": {
            **{key: manifest[key] for key in (
                "protocol_version", "dataset", "sequence", "source_kind", "archive",
                "depth_divisor_per_meter", "pose_convention", "pose_association",
            )},
            "selected_members": manifest["members"], "source_intrinsics": manifest["camera"],
            "stride": 1, "model_inference": False, "metric_scale_verified": False,
            "associations": [dict(manifest["frames"][i]) for i in case["frame_indices"]],
        }},
        "runtime": {
            "sources": {
                "mapanything": {"revision": lock["source"]["revision"], "working_tree_clean": True},
                "dinov2": {
                    "revision": lock["encoder_source"]["revision"], "working_tree_clean": True,
                },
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
            "minibatch_size": 1, "metric_scale_verified": False,
            "input_modalities": list(case["input_modalities"]),
            "input_sha256": [manifest["members"][manifest["frames"][i]["rgb_path"]]["sha256"]
                             for i in case["frame_indices"]],
            "resolution": 518, "resize_mode": "fixed_mapping", "size": None,
            "norm_type": "dinov2", "mask_edges": True,
            "preprocessing_function": "preprocess_inputs" if case["known_intrinsics"]
            else "load_images",
            "input_intrinsics_are_conditioning_priors": case["known_intrinsics"],
            "input_intrinsics": [copy.deepcopy(original) for _ in range(count)]
            if case["known_intrinsics"] else [],
            "input_calibration_shapes_hw": [[480, 640] for _ in range(count)]
            if case["known_intrinsics"] else [],
            "processed_shapes_hw": [[392, 518] for _ in range(count)],
            "processed_input_intrinsics": [copy.deepcopy(processed) for _ in range(count)]
            if case["known_intrinsics"] else [],
        },
        "bundles": [],
    }


def _native_reports():
    return {(scene, case): _report(scene, case, native=True)
            for scene in SCENE_IDS for case in NATIVE_CASE_IDS}


def _record(report):
    return {"views": [{"world_from_camera": _view(i)["reference_pose"].tolist()}
                      for i in (0, 1)], "baseline_m": .2,
            "frame_indices": report["case"]["frame_indices"]}


def test_native_provenance_accepts_fixed_protocol_and_identical_hint_values(monkeypatch):
    reports = _native_reports()
    paths = {key: None for key in reports}
    monkeypatch.setattr(module, "_validate_metric_inputs", lambda _path, report: _record(report))
    current = next(iter(reports.values()))["provenance"]
    assert len(_validate_native_reports(reports, paths, current)) == 12


@pytest.mark.parametrize("change,message", [
    ("missing", "all three"), ("protocol", "fixed metric protocol"),
    ("source", "provenance"), ("dirty", "provenance"), ("modality", "modalities"),
    ("metric_verified", "verification"), ("inference", "execution"),
    ("timing", "timing"), ("rss", "RSS"), ("weights", "pinned sources"),
    ("manifest", "manifest"), ("input_hash", "RGB identities"),
    ("sensor", "sensor provenance"), ("seed", "seed"),
    ("timestamp", "timestamps must remain separated"),
])
def test_native_reports_fail_closed_on_changed_sources_inputs_and_settings(
    monkeypatch, change, message,
):
    reports = _native_reports()
    paths = {key: None for key in reports}
    current = copy.deepcopy(next(iter(reports.values()))["provenance"])
    report = next(iter(reports.values()))
    monkeypatch.setattr(module, "_validate_metric_inputs", lambda _path, report: _record(report))
    if change == "missing":
        reports.pop(next(iter(reports)))
    elif change == "protocol":
        report["protocol_sha256"] = "0" * 64
    elif change == "source":
        report["provenance"]["source_commit"] = "d" * 40
    elif change == "dirty":
        report["provenance"]["working_tree_dirty"] = True
    elif change == "modality":
        report["model_metadata"]["input_modalities"].append("depth")
    elif change == "metric_verified":
        report["model_metadata"]["metric_scale_verified"] = True
    elif change == "inference":
        report["model_inference_executed"] = False
    elif change == "timing":
        report["inference_seconds"] = float("nan")
    elif change == "rss":
        report["process_peak_rss_bytes"] = True
    elif change == "weights":
        report["runtime"]["checkpoint_files"]["model.safetensors"]["verified"] = False
    elif change == "manifest":
        report["dataset_manifest"]["camera"]["fx"] = 1
    elif change == "input_hash":
        report["model_metadata"]["input_sha256"][0] = "0" * 64
    elif change == "sensor":
        report["evaluation"]["sensor_provenance"]["stride"] = 8
    elif change == "seed":
        report["random_seed"] = 1
    elif change == "timestamp":
        report["evaluation"]["pose_input_reference_separation"]["input_timestamp"] = "depth"
    with pytest.raises(ValueError, match=message):
        _validate_native_reports(reports, paths, current)


def test_same_scene_hint_values_must_match_across_native_modes(monkeypatch):
    reports = _native_reports()

    def record(_path, report):
        result = _record(report)
        if report["case"]["case_id"] == NATIVE_CASE_IDS[-1]:
            result["baseline_m"] = .3
        return result

    monkeypatch.setattr(module, "_validate_metric_inputs", record)
    with pytest.raises(ValueError, match="different pose hints"):
        _validate_native_reports(reports, {key: None for key in reports},
                                 next(iter(reports.values()))["provenance"])


@pytest.mark.parametrize("key,value", [
    ("resize_mode", "square"), ("resolution", 224), ("size", [518, 392]),
    ("norm_type", "other"), ("mask_edges", False),
    ("preprocessing_function", "load_images"),
    ("input_intrinsics_are_conditioning_priors", False),
    ("input_intrinsics", []), ("input_calibration_shapes_hw", [[640, 480]]),
    ("processed_shapes_hw", [[518, 392]]),
])
def test_calibrated_input_modes_and_original_k_cannot_change_silently(key, value):
    report = _report(SCENE_IDS[0], NATIVE_CASE_IDS[0], native=True)
    report["model_metadata"][key] = value
    with pytest.raises(ValueError, match="calibrated preprocessing"):
        _validate_calibration(report)


@pytest.mark.parametrize("change", ["count", "processed_value", "audit_size"])
def test_processed_k_must_match_evaluated_preprocessing_audit(change):
    report = _report(SCENE_IDS[0], NATIVE_CASE_IDS[0], native=True)
    if change == "count":
        report["model_metadata"]["processed_input_intrinsics"].pop()
    elif change == "processed_value":
        report["model_metadata"]["processed_input_intrinsics"][0][0][0] += 1
    elif change == "audit_size":
        audit = report["evaluation"]["views"][0]["preprocessing_audit"]
        audit["reference_intrinsics"]["width"] = 224
    with pytest.raises(ValueError, match="calibration|processed K"):
        _validate_calibration(report)


def _save_report(root, name, report):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(json.dumps(report))


def test_missing_or_failed_cases_are_saved_without_shrinking_the_protocol(tmp_path):
    report = _report(SCENE_IDS[0], CASE_IDS[0])
    report.update(passed=False, status="failed")
    _save_report(tmp_path / "inputs", "one", report)
    result = summarize_metric(tmp_path / "inputs", tmp_path / "output")
    assert result["status"] == "incomplete"
    assert len(result["failure"]["missing_conditions"]) == 23
    assert result["failure"]["failed_conditions"] == [f"{SCENE_IDS[0]}/{CASE_IDS[0]}"]
    assert "No complete comparison" in (tmp_path / "output" / "comparison.md").read_text()


@pytest.mark.parametrize("corruption", ["duplicate", "nonfinite"])
def test_invalid_input_reports_produce_reviewable_failure(tmp_path, corruption):
    report = _report(SCENE_IDS[0], CASE_IDS[0])
    if corruption == "nonfinite":
        report["inference_seconds"] = float("nan")
    _save_report(tmp_path / "inputs", "one", report)
    if corruption == "duplicate":
        _save_report(tmp_path / "inputs", "two", report)
    result = summarize_metric(tmp_path / "inputs", tmp_path / "output")
    assert result["status"] == "failed_summary_validation"
    assert corruption in result["failure"]["message"]
    assert json.loads((tmp_path / "output" / "report.json").read_text()) == result


def test_complete_summary_validates_inventory_and_writes_all_scopes(tmp_path, monkeypatch):
    reports = {(scene, case): _report(scene, case) for scene in SCENE_IDS for case in CASE_IDS}
    reports.update(_native_reports())
    for index, report in enumerate(reports.values()):
        _save_report(tmp_path / "inputs", str(index), report)
    current = next(iter(reports.values()))["provenance"]
    monkeypatch.setattr(module, "_provenance", lambda: current)
    monkeypatch.setattr(module, "_validate_metric_inputs", lambda _path, report: _record(report))
    calls = []

    def load(_path, report, *, include_all_views=False):
        assert include_all_views is True
        calls.append(report["case"]["case_id"])
        return [_view(i) for i in report["case"]["frame_indices"]]

    monkeypatch.setattr(module, "_load_case", load)
    result = summarize_metric(tmp_path / "inputs", tmp_path / "output")
    assert result["status"] == "completed", result.get("failure")
    assert result["passed"] is True
    assert len(calls) == 24
    assert len(result["comparison"]["anchors"]["aggregate"]["macro_cases"]) == 8
    assert len(result["comparison"]["unconditioned_views"]["aggregate"]["macro_cases"]) == 4
    assert len((tmp_path / "output" / "comparison.csv").read_text().splitlines()) == 49
    stored = json.loads((tmp_path / "output" / "report.json").read_text())
    assert stored == json.loads(json.dumps(result))


def _input_fixture(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    from printforge.evaluation import metric_inputs

    report = _report(SCENE_IDS[0], "pose_metric_518_4v", native=True)
    first, second = _view(0)["reference_pose"], _view(1)["reference_pose"]
    first[1, 3], second[1, 3] = .123456789, .123456789
    poses = (first.tolist(), second.tolist(), None, None)
    record = _record(report)
    record["views"] = [{"world_from_camera": pose} for pose in poses[:2]]
    source = b"test trajectory; original-source verification is independently unit tested\n"
    calls = []

    def derive(actual_source, scene_id, *, frame_indices):
        assert actual_source == source
        assert scene_id == report["scene_id"]
        assert frame_indices == tuple(report["case"]["frame_indices"])
        calls.append(True)
        return poses, copy.deepcopy(record)

    monkeypatch.setattr(metric_inputs, "metric_pose_inputs_from_source", derive)
    (tmp_path / "groundtruth.txt").write_bytes(source)
    (tmp_path / "metric_inputs.json").write_text(json.dumps(record))
    report["metric_inputs"] = copy.deepcopy(record)
    report["model_metadata"]["pose_conditioning"] = {
        "input_camera_poses": poses,
        "processed_camera_poses": [None if pose is None else np.asarray(pose, np.float32).tolist()
                                   for pose in poses],
        "pose_scale_is_metric": True, "processed_is_metric_scale": [True, True, None, None],
        "supplied_view_indices": [0, 1], "camera_convention": "OpenCV cam2world",
        "output_poses_are_predictions": True,
    }
    _rehash_inputs(tmp_path, report)
    return report, calls


def _rehash_inputs(root, report):
    report["input_bundles"] = [{
        "file": name, "bytes": (root / name).stat().st_size,
        "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
    } for name in ("metric_inputs.json", "groundtruth.txt")]


def test_native_input_validator_rederives_source_values_and_processed_float32_tensors(
    tmp_path, monkeypatch,
):
    report, calls = _input_fixture(tmp_path, monkeypatch)
    result = _validate_metric_inputs(tmp_path / "report.json", report)
    assert result == report["metric_inputs"]
    assert calls == [True]


@pytest.mark.parametrize("change,message", [
    ("missing_bundle", "must bind"), ("source_bytes", "checksum"),
    ("report_record", "input record"), ("file_record", "input record"),
    ("pose", "pose inputs"), ("processed_pose", "pose inputs"),
    ("metric_flag", "metric-scale flags"), ("processed_flag", "metric-scale flags"),
    ("extra_hint", "pose inputs"), ("replaced_output", "pose inputs"),
])
def test_native_input_validation_rejects_substituted_values_and_constraint_flags(
    tmp_path, monkeypatch, change, message,
):
    report, _ = _input_fixture(tmp_path, monkeypatch)
    metadata = report["model_metadata"]["pose_conditioning"]
    if change == "missing_bundle":
        report["input_bundles"].pop()
    elif change == "source_bytes":
        (tmp_path / "groundtruth.txt").write_bytes(b"replaced source")
    elif change == "report_record":
        report["metric_inputs"]["baseline_m"] = 2
    elif change == "file_record":
        record = copy.deepcopy(report["metric_inputs"])
        record["baseline_m"] = 2
        (tmp_path / "metric_inputs.json").write_text(json.dumps(record))
        _rehash_inputs(tmp_path, report)
    elif change == "pose":
        metadata["input_camera_poses"] = copy.deepcopy(list(metadata["input_camera_poses"]))
        metadata["input_camera_poses"][1][0][3] += .01
    elif change == "processed_pose":
        metadata["processed_camera_poses"][1][0][3] += .01
    elif change == "metric_flag":
        metadata["pose_scale_is_metric"] = False
    elif change == "processed_flag":
        metadata["processed_is_metric_scale"][1] = False
    elif change == "extra_hint":
        metadata["supplied_view_indices"].append(2)
    elif change == "replaced_output":
        metadata["output_poses_are_predictions"] = False
    with pytest.raises(ValueError, match=message):
        _validate_metric_inputs(tmp_path / "report.json", report)


def test_loader_all_views_option_preserves_default_and_checks_later_geometry(tmp_path):
    np = pytest.importorskip("numpy")
    from printforge.evaluation.captured_geometry import reference_camera_points
    from printforge.foundation_models.contracts import CameraIntrinsics

    report = _report(SCENE_IDS[0], "known_k_518_4v")
    report["case"]["expected_output_wh"] = [3, 1]
    camera_spec = report["dataset_manifest"]["camera"]
    camera = CameraIntrinsics(**{key: camera_spec[key]
                                 for key in ("fx", "fy", "cx", "cy", "width", "height")})
    ids = np.array([[0, 8, 16]], dtype=np.int64)
    predictions, evaluation, audits = {}, {}, []
    for index in range(4):
        depth = np.full((1, 3), 1. + index)
        points = reference_camera_points(depth, ids, camera)
        predictions.update({
            f"view_{index}_depth": depth,
            f"view_{index}_confidence": np.ones_like(depth),
            f"view_{index}_valid_mask": np.ones_like(depth, dtype=bool),
            f"view_{index}_pointmap": points,
            f"view_{index}_world_from_camera": np.eye(4),
            f"view_{index}_intrinsics": np.eye(3),
        })
        evaluation.update({
            f"view_{index}_reference_depth": depth,
            f"view_{index}_reference_camera_points": points.copy(),
            f"view_{index}_raw_pixel_ids": ids,
            f"view_{index}_reference_world_from_camera": np.eye(4),
        })
        audits.append({"frame_index": index, "preprocessing_audit": {
            "source_pixel_count": 640 * 480, "sampled_pixel_count": 3,
            "rgb_only_and_known_k_pixels_identical": True,
            "raw_pixel_ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        }})
    report["evaluation"]["views"] = audits

    def save():
        np.savez_compressed(tmp_path / "predictions.npz", **predictions)
        np.savez_compressed(tmp_path / "evaluation.npz", **evaluation)
        report["bundles"] = [{
            "file": name, "bytes": (tmp_path / name).stat().st_size,
            "sha256": hashlib.sha256((tmp_path / name).read_bytes()).hexdigest(),
        } for name in ("predictions.npz", "evaluation.npz")]

    save()
    path = tmp_path / "report.json"
    assert len(_load_case(path, report)) == 2
    result = _load_case(path, report, include_all_views=True)
    assert len(result) == 4
    assert result[3]["reference"].tolist() == [[4., 4., 4.]]
    evaluation["view_3_reference_camera_points"][0, 0, 0] += 1
    save()
    with pytest.raises(ValueError, match="original sensor pixel rays"):
        _load_case(path, report, include_all_views=True)
