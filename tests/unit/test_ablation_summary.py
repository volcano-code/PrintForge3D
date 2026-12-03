import hashlib
import json
from copy import deepcopy

import pytest

from printforge.datasets import tum_manifest
from printforge.evaluation.ablation_protocol import ablation_protocol, protocol_sha256
from printforge.evaluation.ablation_summary import (
    _load_case,
    _validate_report_provenance,
    exact_pixel_comparison,
    summarize_ablation,
)


def _view(ids, frame=0):
    reference = [[(0.5 if pixel < 8 else 3.0) + 0.25 * frame for pixel in row] for row in ids]
    return {
        "raw_pixel_ids": deepcopy(ids), "reference": reference,
        "prediction": deepcopy(reference), "mask": [[True for _ in row] for row in ids],
    }


def _case_views():
    cases = {}
    for case in ablation_protocol()["cases"]:
        if case["resolution_label"] == 224:
            frames = ([[0, 4], [10, 15]], [[2, 6, 12]])
        else:
            frames = ([[1, 4, 7], [10, 13, 16]], [[0, 2], [6, 12]])
        cases[case["case_id"]] = [_view(ids, i) for i, ids in enumerate(frames)]
    return cases


def _set_pixel(view, raw_id, key, value):
    for v, row in enumerate(view["raw_pixel_ids"]):
        for u, pixel in enumerate(row):
            if pixel == raw_id:
                view[key][v][u] = value
                return
    raise AssertionError(f"test fixture lacks raw pixel {raw_id}")


def test_exact_source_pixels_preserve_step_depth_across_different_native_grids():
    result = exact_pixel_comparison(_case_views())
    assert result["anchor_frame_indices"] == [0, 1]
    assert [frame["common_sample_pixels"] for frame in result["frame_domains"]] == [2, 3]
    assert result["prediction_alignment"] == "none"
    for metrics in result["cases"].values():
        for policy in ("individual_mask", "all_case_common_mask"):
            assert metrics[policy]["reference_valid_pixels"] == 5
            assert metrics[policy]["paired_valid_pixels"] == 5
            assert metrics[policy]["mae_m"] == metrics[policy]["rmse_m"] == 0
            assert metrics[policy]["abs_rel"] == 0
            assert metrics[policy]["prediction_coverage"] == 1
    assert len(result["contrasts"]) == 12
    assert all(value == 0 for edge in result["contrasts"]
               for value in edge["treatment_minus_control"].values())


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_common_comparison_requires_exactly_all_eight_fixed_conditions(change):
    cases = _case_views()
    if change == "missing":
        cases.pop("rgb_518_4v")
    else:
        cases["selected_best_case"] = deepcopy(cases["rgb_518_4v"])
    with pytest.raises(ValueError, match="eight-case"):
        exact_pixel_comparison(cases)


@pytest.mark.parametrize("count", [0, 1, 3, 4])
def test_only_two_anchor_views_are_admitted_even_for_four_view_conditions(count):
    cases = _case_views()
    cases["rgb_224_4v"] = [_view([[4]]) for _ in range(count)]
    with pytest.raises(ValueError, match="two declared anchor"):
        exact_pixel_comparison(cases)


def test_shared_mask_drops_hard_pixel_but_keeps_individual_error_and_coverage():
    cases = _case_views()
    for views in cases.values():
        _set_pixel(views[0], 4, "prediction", 2.5)  # Sensor depth is 0.5 m.
    _set_pixel(cases["rgb_224_2v"][0], 4, "mask", False)
    result = exact_pixel_comparison(cases)
    dropped = result["cases"]["rgb_224_2v"]
    retained = result["cases"]["known_k_518_4v"]
    assert dropped["individual_mask"]["prediction_coverage"] == 0.8
    assert dropped["individual_mask"]["mae_m"] == 0
    assert retained["individual_mask"]["prediction_coverage"] == 1
    assert retained["individual_mask"]["mae_m"] == pytest.approx(0.4)
    for case in result["cases"].values():
        shared = case["all_case_common_mask"]
        assert shared["reference_valid_pixels"] == 5
        assert shared["paired_valid_pixels"] == 4
        assert shared["prediction_coverage"] == 0.8
        assert shared["mae_m"] == 0
    assert result["frame_domains"][0]["all_case_prediction_coverage"] == 0.5
    assert result["frame_domains"][1]["all_case_prediction_coverage"] == 1


def test_predictions_over_reference_range_remain_errors_and_are_not_masked():
    cases = _case_views()
    _set_pixel(cases["rgb_224_2v"][0], 4, "prediction", 8.5)
    result = exact_pixel_comparison(cases)
    metrics = result["cases"]["rgb_224_2v"]["all_case_common_mask"]
    assert metrics["paired_valid_pixels"] == 5
    assert metrics["prediction_coverage"] == 1
    assert metrics["mae_m"] == pytest.approx(8 / 5)
    assert metrics["rmse_m"] == pytest.approx((64 / 5) ** 0.5)
    calibration_edge = next(edge for edge in result["contrasts"] if (
        edge["control"] == "rgb_224_2v" and edge["treatment"] == "known_k_224_2v"
    ))
    assert calibration_edge["treatment_minus_control"]["mae_m"] == pytest.approx(-8 / 5)


@pytest.mark.parametrize("failure,match", [
    ("height", "heights"), ("ragged", "rectangular"), ("empty", "nonempty"),
    ("duplicate", "injective"), ("negative_id", "nonnegative integers"),
    ("float_id", "nonnegative integers"), ("boolean_id", "nonnegative integers"),
    ("mask", "boolean or zero/one"), ("reference_nan", "finite and nonnegative"),
])
def test_malformed_native_pixel_domain_fails_closed(failure, match):
    cases = _case_views()
    view = cases["rgb_224_2v"][0]
    if failure == "height":
        view["reference"].pop()
    elif failure == "ragged":
        view["prediction"][1].pop()
    elif failure == "empty":
        view["raw_pixel_ids"] = []
    elif failure == "duplicate":
        view["raw_pixel_ids"][0][0] = 4
    elif failure == "mask":
        view["mask"][0][0] = 2
    elif failure == "reference_nan":
        view["reference"][0][0] = float("nan")
    else:
        view["raw_pixel_ids"][0][0] = {
            "negative_id": -1, "float_id": 0.5, "boolean_id": True,
        }[failure]
    with pytest.raises(ValueError, match=match):
        exact_pixel_comparison(cases)


def test_shared_pixel_id_must_refer_to_identical_sensor_measurement():
    cases = _case_views()
    _set_pixel(cases["known_k_518_4v"][0], 4, "reference", 1.0)
    with pytest.raises(ValueError, match="inconsistent sensor"):
        exact_pixel_comparison(cases)


def test_disjoint_sampling_grids_cannot_be_compared_by_array_position():
    cases = _case_views()
    cases["rgb_224_2v"][0] = _view([[100, 101]])
    with pytest.raises(ValueError, match="no common original sensor samples"):
        exact_pixel_comparison(cases)


def test_absent_shared_predictions_produce_unavailable_errors_and_zero_coverage():
    cases = _case_views()
    for view in cases["rgb_224_2v"]:
        view["mask"] = [[False for _ in row] for row in view["raw_pixel_ids"]]
    result = exact_pixel_comparison(cases)
    for metrics in result["cases"].values():
        shared = metrics["all_case_common_mask"]
        assert shared["prediction_coverage"] == 0
        assert shared["mae_m"] is shared["rmse_m"] is None
    for contrast in result["contrasts"]:
        assert contrast["treatment_minus_control"]["mae_m"] is None


def _write_report(inputs, directory, case_id, *, passed=True):
    path = inputs / directory / "report.json"
    path.parent.mkdir(parents=True)
    report = {
        "case": {"case_id": case_id}, "passed": passed,
        "status": "completed" if passed else "failed",
        "stage": "finished" if passed else "running_model_inference",
    }
    if not passed:
        report["failure"] = {"type": "TimeoutError", "message": "fixed budget exceeded"}
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def _assert_failed_summary_saved(output, result):
    assert result["passed"] is False
    assert result["status"] != "completed"
    assert "comparison" not in result
    assert json.loads((output / "report.json").read_text()) == result
    assert (output / "comparison.csv").read_text().count("\n") == 1
    assert "No complete comparison was computed" in (output / "comparison.md").read_text()


def test_summary_retains_missing_condition_list_and_does_not_shrink_protocol(tmp_path):
    inputs, output = tmp_path / "inputs", tmp_path / "summary"
    _write_report(inputs, "first", "rgb_224_2v")
    result = summarize_ablation(inputs, output)
    _assert_failed_summary_saved(output, result)
    assert result["status"] == "incomplete"
    assert len(result["failure"]["missing_conditions"]) == 7
    assert result["failure"]["failed_conditions"] == []
    assert set(result["cases"]) == {"rgb_224_2v"}


def test_summary_writes_validation_failure_for_duplicate_condition(tmp_path):
    inputs, output = tmp_path / "inputs", tmp_path / "summary"
    _write_report(inputs, "first", "rgb_224_2v")
    _write_report(inputs, "duplicate", "rgb_224_2v")
    result = summarize_ablation(inputs, output)
    _assert_failed_summary_saved(output, result)
    assert result["status"] == "failed_summary_validation"
    assert "duplicate report" in result["failure"]["message"]


def test_summary_retains_failed_condition_details_without_loading_bundles(tmp_path):
    inputs, output = tmp_path / "inputs", tmp_path / "summary"
    for case in ablation_protocol()["cases"]:
        case_id = case["case_id"]
        _write_report(inputs, case_id, case_id, passed=case_id != "known_k_518_4v")
    result = summarize_ablation(inputs, output)
    _assert_failed_summary_saved(output, result)
    assert result["status"] == "incomplete"
    assert result["failure"]["missing_conditions"] == []
    assert result["failure"]["failed_conditions"] == ["known_k_518_4v"]
    failed = result["cases"]["known_k_518_4v"]
    assert failed["stage"] == "running_model_inference"
    assert failed["failure"]["type"] == "TimeoutError"


def _complete_reports():
    reports = {}
    for i, case in enumerate(ablation_protocol()["cases"]):
        manifest = tum_manifest()
        reports[case["case_id"]] = {
            "case": case, "protocol": ablation_protocol(), "protocol_sha256": protocol_sha256(),
            "status": "completed", "passed": True, "model_inference_executed": True,
            "inference_seconds": 2.0, "process_peak_rss_bytes": 1024 ** 3,
            "provenance": {
                "source_commit": "a" * 40, "checkout_commit": "b" * 40,
                "python_package_sha256": "c" * 64,
                "github_run_url": "https://github.com/example/repo/actions/runs/1",
                "working_tree_dirty": False, "platform": f"different-runner-{i}",
            },
            "dataset_manifest": manifest,
            "model_metadata": {
                "input_modalities": case["input_modalities"], "metric_scale_verified": False,
                "input_sha256": [
                    manifest["members"][manifest["frames"][index]["rgb_path"]]["sha256"]
                    for index in case["frame_indices"]
                ],
            },
        }
    return reports


def test_provenance_binds_source_run_and_images_but_allows_observed_runner_differences():
    reports = _complete_reports()
    current = dict(reports["rgb_224_2v"]["provenance"], platform="summary-runner")
    result = _validate_report_provenance(reports, current)
    assert result["all_case_provenance_identical"] is True
    assert set(result["compared_fields"]) == {
        "source_commit", "checkout_commit", "python_package_sha256",
        "github_run_url", "working_tree_dirty",
    }


@pytest.mark.parametrize("key,value,match", [
    ("source_commit", "different-head", "provenance differs"),
    ("python_package_sha256", "different-package", "provenance differs"),
    ("github_run_url", "different-run", "provenance differs"),
    ("working_tree_dirty", True, "must be clean"),
])
def test_artifacts_from_other_sources_runs_or_dirty_checkouts_are_rejected(key, value, match):
    reports = _complete_reports()
    reports["known_k_518_4v"]["provenance"][key] = value
    with pytest.raises(ValueError, match=match):
        _validate_report_provenance(reports)


def test_all_artifacts_from_same_stale_run_still_fail_current_summary_binding():
    reports = _complete_reports()
    current = dict(reports["rgb_224_2v"]["provenance"], github_run_url="current-run")
    with pytest.raises(ValueError, match="current summary"):
        _validate_report_provenance(reports, current)


def test_manifest_cannot_be_changed_together_with_its_matching_input_hashes():
    reports = _complete_reports()
    for report in reports.values():
        manifest = report["dataset_manifest"]
        path = manifest["frames"][0]["rgb_path"]
        manifest["members"][path]["sha256"] = "d" * 64
        report["model_metadata"]["input_sha256"][0] = "d" * 64
    with pytest.raises(ValueError, match="pinned public fixture"):
        _validate_report_provenance(reports)


@pytest.mark.parametrize("field,value", [
    ("inference_seconds", None), ("inference_seconds", float("inf")),
    ("inference_seconds", 0), ("process_peak_rss_bytes", None),
    ("process_peak_rss_bytes", True),
])
def test_completed_report_requires_valid_timing_and_memory_before_table_generation(field, value):
    reports = _complete_reports()
    reports["rgb_224_2v"][field] = value
    with pytest.raises(ValueError, match="timing and positive peak RSS"):
        _validate_report_provenance(reports)


def _case_bundles(tmp_path, *, corruption=None):
    np = pytest.importorskip("numpy")
    report = _complete_reports()["rgb_224_2v"]
    width, height = report["case"]["expected_output_wh"]
    ids = np.arange(width * height, dtype=np.int64).reshape(height, width)
    mask = np.ones((height, width), dtype=bool)
    if corruption == "shape":
        mask = mask[:-1]
    elif corruption == "mask_dtype":
        mask = mask.astype(np.uint8)
    elif corruption == "out_of_bounds":
        ids[0, 0] = 640 * 480
    elif corruption == "float_ids":
        ids = ids.astype(np.float64)
    predictions, evaluation = {}, {}
    audits = []
    for index in (0, 1):
        predictions[f"view_{index}_depth"] = np.ones((height, width), dtype=np.float32)
        predictions[f"view_{index}_valid_mask"] = mask
        evaluation[f"view_{index}_reference_depth"] = np.ones((height, width), dtype=np.float64)
        evaluation[f"view_{index}_raw_pixel_ids"] = ids
        audits.append({"preprocessing_audit": {
            "source_pixel_count": 640 * 480, "sampled_pixel_count": width * height,
            "rgb_only_and_known_k_pixels_identical": True,
            "raw_pixel_ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        }})
    np.savez_compressed(tmp_path / "predictions.npz", **predictions)
    np.savez_compressed(tmp_path / "evaluation.npz", **evaluation)
    report["evaluation"] = {"views": audits}
    report["bundles"] = [{
        "file": name, "bytes": (tmp_path / name).stat().st_size,
        "sha256": hashlib.sha256((tmp_path / name).read_bytes()).hexdigest(),
    } for name in ("predictions.npz", "evaluation.npz")]
    return report


def test_case_npz_loader_accepts_bound_fixed_shape_arrays(tmp_path):
    report = _case_bundles(tmp_path)
    views = _load_case(tmp_path / "report.json", report)
    assert len(views) == 2
    assert len(views[0]["raw_pixel_ids"]) == 168
    assert len(views[0]["raw_pixel_ids"][0]) == 224
    assert views[1]["reference"][0][0] == views[1]["prediction"][0][0] == 1


@pytest.mark.parametrize("corruption,message", [
    ("shape", "fixed resolution"), ("mask_dtype", "prediction mask"),
    ("out_of_bounds", "source pixel IDs"), ("float_ids", "source pixel IDs"),
])
def test_case_npz_loader_rejects_shape_and_identity_contract_changes(tmp_path, corruption, message):
    report = _case_bundles(tmp_path, corruption=corruption)
    with pytest.raises(ValueError, match=message):
        _load_case(tmp_path / "report.json", report)


def test_case_npz_checksum_is_verified_before_deserialization(tmp_path):
    report = _case_bundles(tmp_path)
    (tmp_path / "predictions.npz").write_bytes(b"not the previously hashed archive")
    with pytest.raises(ValueError, match="checksum mismatch"):
        _load_case(tmp_path / "report.json", report)


def test_case_npz_pixel_trace_must_match_retained_preprocessing_audit(tmp_path):
    report = _case_bundles(tmp_path)
    report["evaluation"]["views"][0]["preprocessing_audit"]["raw_pixel_ids_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="preprocessing audit"):
        _load_case(tmp_path / "report.json", report)
