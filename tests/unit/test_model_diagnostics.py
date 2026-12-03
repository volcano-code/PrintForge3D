import copy
import json
import math
import subprocess
import sys

import pytest

from printforge.evaluation.model_diagnostics import (
    aggregate_depth_diagnostics,
    depth_bias_diagnostics,
    intrinsics_diagnostics,
    relative_pose_diagnostics,
)
from printforge.evaluation.model_smoke import depth_diagnostics
from printforge.foundation_models.contracts import CameraIntrinsics


def test_extended_depth_metrics_preserve_the_original_raw_metrics():
    reference = ((0.5, 1, 2, 3, 4, 0, 6, float("nan")),)
    prediction = ((1, 2, 4, 6, 8, 1, 1, 1),)
    raw = depth_diagnostics(reference, prediction)
    extended = depth_bias_diagnostics(reference, prediction)
    assert {key: extended[key] for key in raw} == raw
    assert extended["mean_signed_error_m"] == pytest.approx(2.1)
    assert extended["median_signed_error_m"] == 2
    assert extended["paired_sensor_median_m"] == 2
    assert extended["paired_prediction_median_m"] == 4
    assert extended["centered_error_rmse_m"] == pytest.approx(math.sqrt(1.64))
    assert extended["prediction_correction_applied"] is False
    assert extended["centered_error_is_descriptive_only"] is True
    assert extended["reference_pixels_outside_fixed_depth_bins"] == 0
    assert [item["reference_valid_pixels"] for item in extended["depth_bins"]] == [2, 1, 2]


def test_additive_bias_remains_a_raw_error_when_centered_spread_is_zero():
    report = depth_bias_diagnostics(((1.0, 2.0, 4.0),), ((1.5, 2.5, 4.5),))
    assert report["mean_signed_error_m"] == 0.5
    assert report["median_signed_error_m"] == 0.5
    assert report["centered_error_rmse_m"] == 0.0
    assert report["mae_m"] == 0.5
    assert report["rmse_m"] == 0.5
    assert report["scale_alignment"] == "none"


def test_bins_include_missing_predictions_and_choose_sensor_depth_not_predicted_depth():
    report = depth_bias_diagnostics(
        ((0.5, 1.0, 1.5, 2.0, 2.5, 5.0),),
        ((10.0, 0.0, 1.5, float("nan"), 0.0, 5.0),),
        ((1, True, True, True, True, False),),
    )
    near, middle, far = report["depth_bins"]
    assert near["reference_valid_pixels"] == middle["reference_valid_pixels"] == 2
    assert far["reference_valid_pixels"] == 2
    assert near["paired_valid_pixels"] == middle["paired_valid_pixels"] == 1
    assert near["mae_m"] == 9.5  # Positive 10 m prediction is not clipped.
    assert near["prediction_coverage"] == middle["prediction_coverage"] == 0.5
    assert far["prediction_coverage"] == 0.0
    assert far["mae_m"] is None
    assert report["prediction_coverage"] == pytest.approx(1 / 3)


def test_signed_bias_can_cancel_while_raw_error_remains_large():
    report = depth_bias_diagnostics(((2.0, 2.0),), ((1.0, 3.0),))
    assert report["mean_signed_error_m"] == 0.0
    assert report["median_signed_error_m"] == 0.0
    assert report["mae_m"] == report["rmse_m"] == 1.0
    assert report["centered_error_rmse_m"] == 1.0


def test_no_depth_pairs_reports_unavailable_bias_instead_of_zero_error():
    report = depth_bias_diagnostics(((0.5, 1.5, 3.0),), ((0.0, float("inf"), -1.0),))
    for item in [report, *report["depth_bins"]]:
        assert item["paired_valid_pixels"] == 0
        for field in ("mean_signed_error_m", "median_signed_error_m", "paired_sensor_median_m",
                      "paired_prediction_median_m", "centered_error_rmse_m", "mae_m", "rmse_m"):
            assert item[field] is None
    json.dumps(report, allow_nan=False)


def test_empty_sensor_bins_remain_visible_and_nonfinite_reference_is_unavailable():
    report = depth_bias_diagnostics(
        ((float("nan"), float("inf"), 0.0, -1.0, 1.0),), ((1, 1, 1, 1, 1),),
    )
    assert report["reference_valid_pixels"] == 1
    assert report["depth_bins"][1]["reference_valid_pixels"] == 0
    assert report["depth_bins"][1]["mae_m"] is None


def test_explicit_larger_reference_range_does_not_silently_drop_values_outside_fixed_bins():
    report = depth_bias_diagnostics(((6.0, 7.0),), ((12.0, 0.0),), max_reference_m=8)
    assert report["reference_valid_pixels"] == 2
    assert report["reference_pixels_outside_fixed_depth_bins"] == 2
    assert report["paired_valid_pixels"] == report["paired_pixels_outside_fixed_depth_bins"] == 1
    assert sum(item["reference_valid_pixels"] for item in report["depth_bins"]) == 0
    assert report["mae_m"] == 6.0


@pytest.mark.parametrize("mask_value", [float("nan"), float("inf"), -1, 2, "yes", None])
def test_depth_mask_rejects_invalid_values_even_on_unavailable_sensor_pixels(mask_value):
    with pytest.raises(ValueError, match="mask entries"):
        depth_bias_diagnostics(((0.0,),), ((1.0,),), ((mask_value,),))


@pytest.mark.parametrize("reference,prediction,mask", [
    ((), (), None),
    (((1,),), (), None),
    (((1,),), ((1, 2),), None),
    (((1,), (1, 2)), ((1,), (1,)), None),
    (((1,),), ((1,),), ()),
    (((1,),), ((1,),), ((True, False),)),
])
def test_extended_depth_rejects_misaligned_shapes(reference, prediction, mask):
    with pytest.raises(ValueError):
        depth_bias_diagnostics(reference, prediction, mask)


@pytest.mark.parametrize("maximum", [True, False, 0, -1, float("nan"), float("inf")])
def test_extended_depth_rejects_invalid_reference_range(maximum):
    with pytest.raises(ValueError, match="finite and positive"):
        depth_bias_diagnostics(((1,),), ((1,),), max_reference_m=maximum)


def test_pooled_metrics_weight_pixels_and_pool_squared_error_before_sqrt():
    first = depth_bias_diagnostics(((1.0,),), ((2.0,),))
    second = depth_bias_diagnostics(((4.0, 4.0, 4.0, 4.0),), ((1.0, 1.0, 1.0, 0.0),))
    pooled = aggregate_depth_diagnostics([first, second])
    assert pooled["reference_valid_pixels"] == 5
    assert pooled["paired_valid_pixels"] == 4
    assert pooled["prediction_coverage"] == 0.8
    assert pooled["mae_m"] == 2.5
    assert pooled["rmse_m"] == pytest.approx(math.sqrt(7))
    assert pooled["abs_rel"] == 0.8125
    assert pooled["mean_signed_error_m"] == -2
    assert "median_predicted_over_sensor_depth" not in pooled


def test_pooled_unavailable_reports_keep_missing_coverage_and_null_error():
    empty = depth_bias_diagnostics(((1.0,),), ((0.0,),))
    pooled = aggregate_depth_diagnostics([empty, empty])
    assert pooled["reference_valid_pixels"] == 2
    assert pooled["paired_valid_pixels"] == 0
    assert pooled["rmse_m"] is None
    assert pooled["mean_signed_error_m"] is None


@pytest.mark.parametrize("field,value", [
    ("paired_valid_pixels", 2), ("paired_valid_pixels", True),
    ("reference_valid_pixels", -1), ("mae_m", float("nan")),
    ("rmse_m", -1), ("scale_alignment", "median"),
    ("fraction_within_ratio_1p25", 1.1),
])
def test_pooling_rejects_invalid_or_aligned_reports(field, value):
    report = depth_bias_diagnostics(((1.0,),), ((1.5,),))
    report[field] = value
    with pytest.raises(ValueError):
        aggregate_depth_diagnostics([report])


def test_pooling_requires_at_least_one_report():
    with pytest.raises(ValueError):
        aggregate_depth_diagnostics([])


def test_intrinsics_errors_are_signed_and_normalized_by_reference_calibration():
    reference = CameraIntrinsics(100, 200, 49.5, 24.5, 100, 50)
    prediction = CameraIntrinsics(110, 180, 52.5, 20.5, 100, 50)
    report = intrinsics_diagnostics(reference, prediction)
    assert report["fx_relative_error"] == pytest.approx(0.1)
    assert report["fy_relative_error"] == pytest.approx(-0.1)
    assert report["cx_error_px"] == 3
    assert report["cy_error_px"] == -4
    assert report["principal_point_error_px"] == 5
    assert report["cx_error_fraction_width"] == 0.03
    assert report["cy_error_fraction_height"] == -0.08
    assert report["principal_point_error_fraction_diagonal"] == pytest.approx(
        5 / math.hypot(100, 50),
    )


@pytest.mark.parametrize("prediction", [
    CameraIntrinsics(1, 1, 0, 0, 2, 2),
    CameraIntrinsics(1, 1, 0, 0, 1, 1, model="OPENCV"),
    CameraIntrinsics(1, 1, 0, 0, 1, 1, distortion=(0.1,)),
    None,
])
def test_intrinsics_rejects_different_pixel_grids_or_distortion(prediction):
    with pytest.raises(ValueError):
        intrinsics_diagnostics(CameraIntrinsics(1, 1, 0, 0, 1, 1), prediction)


def _pose(translation=(0.0, 0.0, 0.0), angle=0.0):
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = translation
    return ((c, -s, 0, x), (s, c, 0, y), (0, 0, 1, z), (0, 0, 0, 1))


def _multiply(left, right):
    return tuple(tuple(sum(left[r][k] * right[k][c] for k in range(4))
                       for c in range(4)) for r in range(4))


def test_relative_pose_is_invariant_to_independent_rigid_world_frames():
    relative = [_pose(), _pose((1, 2, 3), math.pi / 6), _pose((-1, 3, 2), -math.pi / 4)]
    ref_world = _pose((10, -5, 3), math.pi / 2)
    pred_world = _pose((-4, 8, -2), -math.pi / 2)
    references = [_multiply(ref_world, view) for view in relative]
    predictions = [_multiply(pred_world, view) for view in relative]
    report = relative_pose_diagnostics(references, predictions)
    assert len(report["views"]) == report["aggregate"]["relative_pose_count"] == 2
    for view in report["views"]:
        assert view["view_index"] != 0
        assert view["rotation_error_deg"] == pytest.approx(0, abs=1e-5)
        assert view["translation_endpoint_error_m"] == pytest.approx(0, abs=1e-12)
        assert view["predicted_over_reference_baseline"] == pytest.approx(1)
        assert view["translation_direction_error_deg"] == pytest.approx(0, abs=1e-5)
    assert report["fitted_alignment"] is False
    assert report["scale_alignment"] == "none"


def test_pose_scale_bias_is_not_fitted_away():
    report = relative_pose_diagnostics(
        [_pose(), _pose((1, 0, 0)), _pose((0, 2, 0))],
        [_pose(), _pose((2, 0, 0)), _pose((0, 4, 0))],
    )
    assert [view["translation_endpoint_error_m"] for view in report["views"]] == [1, 2]
    assert [view["predicted_over_reference_baseline"] for view in report["views"]] == [2, 2]
    assert report["aggregate"]["translation_rmse_m"] == pytest.approx(math.sqrt(2.5))
    assert report["aggregate"]["translation_mean_error_m"] == 1.5
    assert report["aggregate"]["rotation_mean_error_deg"] == 0
    assert report["aggregate"]["translation_direction_mean_error_deg"] == 0


def test_pose_rotation_and_translation_direction_errors_are_separate():
    report = relative_pose_diagnostics(
        [_pose(), _pose((1, 0, 0))],
        [_pose(), _pose((0, 1, 0), math.pi / 3)],
    )
    view = report["views"][0]
    assert view["rotation_error_deg"] == pytest.approx(60)
    assert view["translation_direction_error_deg"] == pytest.approx(90)
    assert view["translation_endpoint_error_m"] == pytest.approx(math.sqrt(2))
    assert view["predicted_over_reference_baseline"] == 1


def test_pose_rotation_can_reach_180_degrees():
    report = relative_pose_diagnostics([_pose(), _pose()], [_pose(), _pose(angle=math.pi)])
    assert report["views"][0]["rotation_error_deg"] == pytest.approx(180)


def test_zero_baselines_expose_unavailable_direction_and_ratio_counts():
    report = relative_pose_diagnostics(
        [_pose(), _pose(), _pose((1, 0, 0)), _pose()],
        [_pose(), _pose((1, 0, 0)), _pose(), _pose()],
    )
    assert [view["translation_direction_error_deg"] for view in report["views"]] == [None] * 3
    assert [view["predicted_over_reference_baseline"] for view in report["views"]] == [
        None, 0, None,
    ]
    assert report["aggregate"]["translation_direction_available_count"] == 0
    assert report["aggregate"]["translation_direction_unavailable_count"] == 3
    assert report["aggregate"]["baseline_ratio_available_count"] == 1
    assert report["aggregate"]["baseline_ratio_unavailable_count"] == 2
    json.dumps(report, allow_nan=False)


def test_single_anchor_has_no_fabricated_pose_accuracy():
    report = relative_pose_diagnostics([_pose()], [_pose((2, 3, 4), math.pi / 2)])
    assert report["views"] == []
    assert report["aggregate"]["relative_pose_count"] == 0
    assert report["aggregate"]["rotation_mean_error_deg"] is None
    assert report["aggregate"]["translation_rmse_m"] is None


@pytest.mark.parametrize("mutate", [
    lambda matrix: matrix[0].__setitem__(0, 2),
    lambda matrix: matrix[0].__setitem__(3, float("nan")),
    lambda matrix: matrix[1].__setitem__(3, float("inf")),
    lambda matrix: matrix[3].__setitem__(3, 0),
    lambda matrix: matrix[2].__setitem__(2, -1),
])
def test_pose_diagnostics_reject_invalid_rigid_transforms_including_anchor(mutate):
    matrix = [list(row) for row in _pose()]
    mutate(matrix)
    with pytest.raises(ValueError):
        relative_pose_diagnostics([matrix, _pose()], [_pose(), _pose()])
    with pytest.raises(ValueError):
        relative_pose_diagnostics([_pose(), _pose()], [_pose(), matrix])


@pytest.mark.parametrize("references,predictions", [([], []), ([_pose()], []), ([_pose()], [[]])])
def test_pose_diagnostics_reject_missing_or_mismatched_poses(references, predictions):
    with pytest.raises(ValueError):
        relative_pose_diagnostics(references, predictions)


def test_diagnostics_do_not_mutate_inputs():
    reference = [[1, 2], [3, 4]]
    prediction = [[2, 2], [1, 0]]
    mask = [[True, False], [True, True]]
    before = copy.deepcopy((reference, prediction, mask))
    depth_bias_diagnostics(reference, prediction, mask)
    assert (reference, prediction, mask) == before


def test_diagnostics_import_without_optional_dependencies():
    subprocess.run([
        sys.executable, "-c",
        "import sys; import printforge.evaluation.model_diagnostics; "
        "assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules; "
        "assert 'mapanything' not in sys.modules; assert 'PIL' not in sys.modules",
    ], check=True)
