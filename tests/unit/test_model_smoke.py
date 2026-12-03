import math
import subprocess
import sys

import pytest

from printforge.evaluation.model_smoke import _projective_residual, depth_diagnostics
from printforge.foundation_models.contracts import CameraIntrinsics, ViewPrediction


def test_depth_errors_preserve_scale_error_and_do_not_clip_large_predictions():
    result = depth_diagnostics(
        ((1.0, 2.0, 4.0, 0.0, 6.0, float("nan")),),
        ((2.0, 4.0, 8.0, 1.0, 1.0, 1.0),),
    )
    assert result["reference_valid_pixels"] == 3
    assert result["paired_valid_pixels"] == 3  # Predicted 8m remains an error against 4m.
    assert result["prediction_coverage"] == 1.0
    assert result["mae_m"] == pytest.approx(7 / 3)
    assert result["rmse_m"] == pytest.approx(math.sqrt(7))
    assert result["abs_rel"] == 1.0
    assert result["median_predicted_over_sensor_depth"] == 2.0
    assert result["fraction_within_ratio_1p25"] == 0.0
    assert result["scale_alignment"] == "none"
    assert result["reference_is_noisy_sensor_depth"] is True


def test_good_paired_error_does_not_hide_missing_prediction_coverage():
    result = depth_diagnostics(
        ((1.0, 2.0, 3.0, 4.0),),
        ((1.0, 0.0, float("nan"), 8.0),),
        ((True, True, True, False),),
    )
    assert result["reference_valid_pixels"] == 4
    assert result["paired_valid_pixels"] == 1
    assert result["prediction_coverage"] == 0.25
    assert result["mae_m"] == 0.0


@pytest.mark.parametrize("reference,prediction,expected_reference_count", [
    (((1.0, 2.0),), ((0.0, float("inf")),), 2),
    (((0.0, float("nan")),), ((1.0, 2.0),), 0),
])
def test_unavailable_depth_pairs_have_no_fabricated_zero_error(
    reference, prediction, expected_reference_count,
):
    result = depth_diagnostics(reference, prediction)
    assert result["reference_valid_pixels"] == expected_reference_count
    assert result["paired_valid_pixels"] == 0
    assert result["prediction_coverage"] == 0.0
    for metric in ("mae_m", "rmse_m", "abs_rel", "median_predicted_over_sensor_depth",
                   "fraction_within_ratio_1p25"):
        assert result[metric] is None


@pytest.mark.parametrize("reference,prediction,mask", [
    ((), (), None),
    (((1.0,),), (), None),
    (((1.0,),), ((1.0, 2.0),), None),
    (((1.0,), (1.0, 2.0)), ((1.0,), (1.0,)), None),
    (((1.0,),), ((1.0,),), ()),
    (((1.0,),), ((1.0,),), ((True, False),)),
])
def test_depth_diagnostics_reject_misaligned_images(reference, prediction, mask):
    with pytest.raises(ValueError):
        depth_diagnostics(reference, prediction, mask)


@pytest.mark.parametrize("maximum", [0.0, -1.0, float("nan"), float("inf")])
def test_depth_reference_range_must_be_finite_positive(maximum):
    with pytest.raises(ValueError, match="finite and positive"):
        depth_diagnostics(((1.0,),), ((1.0,),), max_reference_m=maximum)


def _view(*, pointmap=None, mask=((True, True),), depth=((2.0, 2.0),)):
    return ViewPrediction(
        image_id="image", width=2, height=1, depth=depth, valid_mask=mask,
        intrinsics=CameraIntrinsics(2, 2, 0, 0, 2, 1),
        world_from_camera=(
            (0, -1, 0, 1), (1, 0, 0, 2), (0, 0, 1, 3), (0, 0, 0, 1),
        ),
        pointmap=pointmap if pointmap is not None else (((1, 2, 5), (1, 3, 5)),),
    )


def test_projective_residual_uses_camera_to_world_rotation_and_translation():
    result = _projective_residual(_view())
    assert result["valid_pixels"] == 2
    assert result["rmse_m"] == 0.0
    assert result["median_m"] == 0.0
    assert result["is_ground_truth_error"] is False


def test_projective_residual_reports_meter_distance_without_geometry_alignment():
    result = _projective_residual(_view(pointmap=(((1, 2, 5), (1, 3, 5.2)),)))
    assert result["rmse_m"] == pytest.approx(math.sqrt(0.02))
    assert result["median_m"] == pytest.approx(0.1)


def test_projective_residual_skips_masked_pointmap_but_rejects_valid_nonfinite_point():
    pointmap = (((float("nan"), 2, 5), (1, 3, 5)),)
    result = _projective_residual(_view(pointmap=pointmap, mask=((False, True),)))
    assert result["valid_pixels"] == 1
    with pytest.raises(ValueError, match="nonfinite"):
        _projective_residual(_view(pointmap=pointmap))


def test_projective_residual_without_usable_depth_is_unavailable():
    result = _projective_residual(_view(depth=((0.0, float("nan")),)))
    assert result["valid_pixels"] == 0
    assert result["rmse_m"] is None
    assert result["median_m"] is None


def test_model_smoke_import_needs_no_optional_runtime_or_unix_resource_module():
    subprocess.run([
        sys.executable, "-c",
        "import sys; sys.modules['resource'] = None; "
        "import printforge.evaluation.model_smoke; "
        "assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules; "
        "assert 'mapanything' not in sys.modules; assert 'huggingface_hub' not in sys.modules",
    ], check=True)
