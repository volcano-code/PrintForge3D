"""Analytic checks for captured-reference 3D metrics and sampling boundaries."""
import json
import math
import subprocess
import sys

import pytest

from printforge.evaluation.captured_geometry import (
    camera_points_from_world,
    observed_surface_diagnostics,
    paired_point_diagnostics,
    points_in_anchor_camera,
    reference_camera_points,
    sampled_anchor_cloud,
)
from printforge.foundation_models.contracts import CameraIntrinsics

np = pytest.importorskip("numpy")


def pose(*, x=0, y=0, z=0, angle=0):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s, 0, x), (s, c, 0, y), (0, 0, 1, z), (0, 0, 0, 1)))


def camera():
    return CameraIntrinsics(2, 4, 1, 1, 4, 3)


def test_import_does_not_require_numpy():
    result = subprocess.run([
        sys.executable, "-c",
        "import sys; sys.modules['numpy'] = None; "
        "import printforge.evaluation.captured_geometry",
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_sensor_backprojection_uses_original_pixel_ids_and_anisotropic_original_k():
    result = reference_camera_points([[1, 2, 0]], [[5, 11, 0]], camera())
    assert result.shape == (1, 3, 3)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result[0, :2], [[0, 0, 1], [2, 0.5, 2]])
    assert np.isnan(result[0, 2]).all()
    # Replacing the original ray with the processed index 1 would give X=0.
    assert result[0, 1, 0] != 0


@pytest.mark.parametrize("depth,ids", [
    ([[1, 2]], [[5, 5]]),
    ([[1]], [[12]]),
    ([[1]], [[-1]]),
    ([[1]], [[5.0]]),
    ([[1]], [[True]]),
    ([[1]], [5]),
    ([[float("nan")]], [[5]]),
    ([[float("inf")]], [[5]]),
    ([[-1]], [[5]]),
    ([], []),
    ([1], [5]),
])
def test_reference_backprojection_rejects_invalid_measurements_or_ids(depth, ids):
    with pytest.raises(ValueError):
        reference_camera_points(depth, ids, camera())


@pytest.mark.parametrize("calibration", [
    None,
    CameraIntrinsics(2, 4, 1, 1, 4, 3, model="FISHEYE"),
    CameraIntrinsics(2, 4, 1, 1, 4, 3, distortion=(0.1,)),
])
def test_reference_backprojection_rejects_unknown_or_distorted_camera(calibration):
    with pytest.raises(ValueError, match="undistorted PINHOLE"):
        reference_camera_points([[1]], [[5]], calibration)


def test_actual_world_points_are_inverted_with_predicted_pose():
    transform = pose(x=3, y=-2, z=0.5, angle=math.pi / 2)
    original = np.array([[[1, 2, 3], [-1, 0, 2]]], dtype=float)
    world = original @ transform[:3, :3].T + transform[:3, 3]
    np.testing.assert_allclose(camera_points_from_world(world, transform), original, atol=1e-14)


def test_point_transform_accepts_float32_rigid_pose_and_keeps_invalid_rows_unavailable():
    world = np.array([[1, 2, 3], [np.inf, 2, 3], [np.nan, 0, 0]])
    transform = pose(angle=0.234).astype(np.float32)
    result = camera_points_from_world(world, transform)
    assert np.isfinite(result[0]).all()
    assert np.isnan(result[1:]).all()


def test_anchor_transform_removes_world_gauge_but_preserves_relative_translation_error():
    points = np.array([[1, 2, 3], [0, 1, 2]], dtype=float)
    anchor = pose(x=4, y=-7, angle=0.6)
    second = pose(x=5, y=-6, angle=0.9)
    relative = np.linalg.inv(anchor) @ second
    expected = points @ relative[:3, :3].T + relative[:3, 3]
    np.testing.assert_allclose(points_in_anchor_camera(points, second, anchor), expected)
    # An arbitrary common world gauge cancels without fitting to reference points.
    gauge = pose(x=10, y=20, angle=-0.2)
    np.testing.assert_allclose(
        points_in_anchor_camera(points, gauge @ second, gauge @ anchor), expected,
        atol=1e-14,
    )
    offset_second = second.copy()
    offset_second[0, 3] += 0.2
    shifted = points_in_anchor_camera(points, offset_second, anchor)
    np.testing.assert_allclose(np.linalg.norm(shifted - expected, axis=-1), 0.2)


@pytest.mark.parametrize("bad_pose", [
    np.diag([2, 1, 1, 1]),
    np.diag([-1, 1, 1, 1]),
    np.eye(3),
    np.full((4, 4), np.nan),
])
def test_transform_rejects_nonrigid_or_invalid_pose(bad_pose):
    with pytest.raises(ValueError):
        camera_points_from_world([[0, 0, 1]], bad_pose)
    with pytest.raises(ValueError):
        points_in_anchor_camera([[0, 0, 1]], pose(), bad_pose)


def test_paired_point_metrics_measure_all_xyz_and_do_not_fit_scale_or_offset():
    reference = np.array([[0, 0, 1], [0, 0, 2], [0, 0, 3]], dtype=float)
    prediction = reference + [0.03, -0.04, 0]
    report = paired_point_diagnostics(reference, prediction)
    assert report["mean_m"] == pytest.approx(0.05)
    assert report["rmse_m"] == pytest.approx(0.05)
    assert report["median_m"] == pytest.approx(0.05)
    assert report["p90_m"] == pytest.approx(0.05)
    assert report["axis_signed_bias_m"] == pytest.approx([0.03, -0.04, 0])
    assert report["axis_rmse_m"] == pytest.approx([0.03, 0.04, 0])
    assert report["prediction_correction_applied"] is False
    assert report["scale_alignment"] == report["pose_alignment"] == "none"
    assert report["thresholds"][1]["reference_recall"] == 0
    assert report["thresholds"][2]["reference_recall"] == 1
    assert [part["paired_valid_pixels"] for part in report["depth_bins"]] == [1, 1, 1]
    scaled = paired_point_diagnostics(reference, reference * 2)
    assert scaled["mean_m"] == 2
    assert scaled["rmse_m"] == pytest.approx(math.sqrt(14 / 3))


def test_paired_metrics_keep_large_predictions_and_charge_missing_coverage():
    reference = np.array([[0, 0, 0.5], [0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 0, 6]])
    prediction = np.array([[0, 0, 10], [0, 0, 1], [0, np.nan, 2], [0, 0, 0], [0, 0, 6]])
    report = paired_point_diagnostics(reference, prediction, [True, False, True, True, True])
    assert report["reference_valid_pixels"] == 4
    assert report["paired_valid_pixels"] == 1
    assert report["prediction_coverage"] == 0.25
    assert report["mean_m"] == report["rmse_m"] == 9.5
    assert report["depth_bins"][0]["reference_valid_pixels"] == 2
    assert report["depth_bins"][0]["prediction_coverage"] == 0.5
    assert report["thresholds"][2]["reference_recall"] == 0


def test_reference_recall_includes_missing_predictions_and_paired_fraction_does_not():
    reference = np.array([[[0, 0, 1], [0, 0, 1], [0, 0, 1]]], dtype=float)
    prediction = reference.copy()
    prediction[0, 1, 0] += 0.1
    report = paired_point_diagnostics(reference, prediction, [[1, 1, 0]])
    assert report["prediction_coverage"] == pytest.approx(2 / 3)
    assert report["thresholds"][0]["paired_fraction_within"] == 0.5
    assert report["thresholds"][0]["reference_recall"] == pytest.approx(1 / 3)
    assert report["mean_m"] == 0.05
    assert report["rmse_m"] == pytest.approx(math.sqrt(0.005))
    assert report["p90_m"] == pytest.approx(0.09)


def test_no_pairs_has_null_errors_not_a_zero_error_win():
    report = paired_point_diagnostics([[0, 0, 1]], [[np.nan, np.nan, np.nan]])
    assert report["paired_valid_pixels"] == 0
    assert report["prediction_coverage"] == 0
    for key in ("mean_m", "rmse_m", "median_m", "p90_m", "axis_signed_bias_m", "axis_rmse_m"):
        assert report[key] is None
    assert report["thresholds"][0]["reference_recall"] == 0
    assert report["thresholds"][0]["paired_fraction_within"] is None
    json.dumps(report, allow_nan=False)


def test_reference_invalidity_does_not_erase_mask_validation_and_depth_bins_are_explicit():
    with pytest.raises(ValueError, match="mask"):
        paired_point_diagnostics([[np.nan, np.nan, np.nan]], [[0, 0, 1]], [2])
    report = paired_point_diagnostics([[0, 0, 6]], [[0, 0, 7]], max_reference_m=8)
    assert report["mean_m"] == 1
    assert report["reference_pixels_outside_fixed_depth_bins"] == 1
    assert report["paired_pixels_outside_fixed_depth_bins"] == 1
    assert sum(part["reference_valid_pixels"] for part in report["depth_bins"]) == 0


@pytest.mark.parametrize("maximum", [True, False, 0, -1, np.nan, np.inf])
def test_paired_metrics_reject_invalid_reference_range(maximum):
    with pytest.raises(ValueError, match="finite and positive"):
        paired_point_diagnostics([[0, 0, 1]], [[0, 0, 1]], max_reference_m=maximum)


@pytest.mark.parametrize("reference,prediction,mask", [
    ([], [], None),
    ([[0, 1]], [[0, 1]], None),
    ([[0, 0, 1]], [[[0, 0, 1]]], None),
    ([[0, 0, 1]], [[0, 0, 1]], [[1]]),
    ([[0, 0, 1]], [[0, 0, 1]], [None]),
    ([[0, 0, 1]], [[0, 0, 1]], [np.nan]),
    ([[0, 0, 1]], [[0, 0, 1]], ["yes"]),
])
def test_paired_metrics_reject_misaligned_shapes_and_nonboolean_masks(reference, prediction, mask):
    with pytest.raises(ValueError):
        paired_point_diagnostics(reference, prediction, mask)


def test_sampling_uses_original_lattice_and_stable_ids_and_includes_relative_pose():
    # width=16: IDs 0, 8, 128 and 136 are on the stride-8 sensor lattice.
    ids = np.array([136, 2, 8, 128, 0])
    points = np.column_stack([ids / 100, np.zeros(len(ids)), np.ones(len(ids))])
    cloud, audit = sampled_anchor_cloud(
        [points, points], [pose(x=10), pose(x=11)], [ids, ids],
        [[1, 1, 1, 0, 1], [1, 1, 1, 0, 1]], original_width=16,
    )
    expected_first = points[[4, 2, 0]]
    np.testing.assert_allclose(cloud[:3], expected_first)
    np.testing.assert_allclose(cloud[3:], expected_first + [1, 0, 0])
    assert audit["point_count"] == 6
    assert audit["views"][0]["lattice_pixels"] == 4
    assert audit["views"][0]["selected_points"] == 3
    assert audit["views"][0]["selected_raw_pixel_ids_sha256"] == (
        audit["views"][1]["selected_raw_pixel_ids_sha256"]
    )
    # Array order changes do not change the declared source-pixel sample or order.
    reordered, reordered_audit = sampled_anchor_cloud(
        [points[::-1]], [pose()], [ids[::-1]], [[1, 0, 1, 1, 1]], original_width=16,
    )
    np.testing.assert_array_equal(reordered, expected_first)
    assert reordered_audit["views"][0]["selected_raw_pixel_ids_sha256"] == (
        audit["views"][0]["selected_raw_pixel_ids_sha256"]
    )


def test_sampling_preserves_empty_result_and_rejects_work_overflow_instead_of_trimming():
    cloud, audit = sampled_anchor_cloud(
        [[[0, 0, 1]]], [pose()], [[1]], [[True]], original_width=16,
    )
    assert cloud.shape == (0, 3)
    assert audit["point_count"] == 0
    with pytest.raises(ValueError, match="work bound"):
        sampled_anchor_cloud(
            [[[0, 0, 1], [0, 0, 1]]], [pose()], [[0, 8]], [[1, 1]],
            original_width=16, max_points=1,
        )
    with pytest.raises(ValueError, match="work bound"):
        sampled_anchor_cloud([[[0, 0, 1]]], [pose()], [[0]], [[1]], max_points=8193)


@pytest.mark.parametrize("kwargs", [
    {"stride": 0}, {"stride": True}, {"original_width": -1}, {"max_points": 0},
])
def test_sampling_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError, match="positive integer"):
        sampled_anchor_cloud([[[0, 0, 1]]], [pose()], [[0]], [[1]], **kwargs)


def test_sampling_rejects_mismatched_views_ids_and_masks():
    with pytest.raises(ValueError, match="view counts"):
        sampled_anchor_cloud([[[0, 0, 1]]], [], [[0]], [[1]])
    with pytest.raises(ValueError, match="unique"):
        sampled_anchor_cloud([[[0, 0, 1], [0, 0, 1]]], [pose()], [[0, 0]], [[1, 1]])
    with pytest.raises(ValueError, match="mask"):
        sampled_anchor_cloud([[[0, 0, 1]]], [pose()], [[0]], [[2]])


def test_surface_exact_nn_includes_directed_asymmetry_and_observed_reference_recall():
    reference = np.array([[0, 0, 1], [1, 0, 1]], dtype=float)
    prediction = np.array([[0, 0, 1]], dtype=float)
    report = observed_surface_diagnostics(reference, prediction)
    assert report["accuracy"]["mean_m"] == 0
    assert report["completeness"]["mean_m"] == 0.5
    assert report["completeness"]["rmse_m"] == pytest.approx(math.sqrt(0.5))
    assert report["thresholds"][0]["precision"] == 1
    assert report["thresholds"][0]["recall"] == 0.5
    assert report["thresholds"][0]["f1"] == pytest.approx(2 / 3)
    assert report["continuous_surface_metric"] is False
    assert report["full_object_completeness_established"] is False
    reverse = observed_surface_diagnostics(prediction, reference)
    assert reverse["accuracy"] == report["completeness"]
    assert reverse["completeness"] == report["accuracy"]


def test_surface_analytic_translation_scale_and_threshold_boundary_remain_errors():
    reference = np.array([[0, 0, 1]], dtype=float)
    shifted = observed_surface_diagnostics(reference, reference + [0.03, 0.04, 0])
    assert shifted["accuracy"]["mean_m"] == pytest.approx(0.05)
    assert shifted["completeness"]["mean_m"] == pytest.approx(0.05)
    assert shifted["thresholds"][1]["f1"] == 0
    assert shifted["thresholds"][2]["f1"] == 1
    scaled = observed_surface_diagnostics(reference, reference * 2)
    assert scaled["accuracy"]["mean_m"] == scaled["completeness"]["mean_m"] == 1
    assert scaled["thresholds"][2]["f1"] == 0


def test_surface_nn_matches_independent_exhaustive_enumeration_across_chunk_boundaries():
    generator = np.random.default_rng(731)
    reference = generator.normal(size=(143, 3))
    prediction = generator.normal(size=(159, 3))
    exhaustive = np.linalg.norm(prediction[:, None] - reference[None, :], axis=2)
    report = observed_surface_diagnostics(reference, prediction)
    accuracy, completeness = exhaustive.min(axis=1), exhaustive.min(axis=0)
    assert report["accuracy"]["mean_m"] == pytest.approx(float(accuracy.mean()))
    assert report["accuracy"]["rmse_m"] == pytest.approx(float(np.sqrt((accuracy**2).mean())))
    assert report["completeness"]["mean_m"] == pytest.approx(float(completeness.mean()))
    assert report["completeness"]["p90_m"] == pytest.approx(float(np.quantile(completeness, 0.9)))
    assert report["distance_work_bound"]["maximum_two_distance_buffers_bytes"] < 96 * 2**20


@pytest.mark.parametrize(
    "empty_reference,empty_prediction", [(True, False), (False, True), (True, True)],
)
def test_surface_empty_cloud_is_unavailable_not_a_perfect_score(empty_reference, empty_prediction):
    reference = np.empty((0, 3)) if empty_reference else np.array([[0, 0, 1]])
    prediction = np.empty((0, 3)) if empty_prediction else np.array([[0, 0, 1]])
    report = observed_surface_diagnostics(reference, prediction)
    assert report["status"] == "insufficient_samples"
    assert report["accuracy"]["mean_m"] is None
    assert report["completeness"]["mean_m"] is None
    assert all(threshold["f1"] is None for threshold in report["thresholds"])
    if not empty_reference:
        assert report["thresholds"][0]["recall"] == 0
    if not empty_prediction:
        assert report["thresholds"][0]["precision"] == 0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("reference,prediction", [
    ([[np.nan, 0, 0]], [[0, 0, 0]]),
    ([[0, 0, 0]], [[np.inf, 0, 0]]),
    ([[[0, 0, 0]]], [[0, 0, 0]]),
    (np.zeros((8193, 3)), [[0, 0, 0]]),
])
def test_surface_rejects_nonfinite_malformed_or_unbounded_clouds(reference, prediction):
    with pytest.raises(ValueError):
        observed_surface_diagnostics(reference, prediction)


@pytest.mark.parametrize(
    "thresholds", [(), (0,), (-1,), (np.nan,), (True,), (0.02, 0.01), (0.01, 0.01)],
)
def test_surface_rejects_invalid_thresholds(thresholds):
    with pytest.raises(ValueError):
        observed_surface_diagnostics([[0, 0, 0]], [[0, 0, 0]], thresholds_m=thresholds)


def test_finite_overflow_fails_explicitly_without_nonfinite_report_values():
    with pytest.raises(ValueError, match="finite numerical range"):
        observed_surface_diagnostics([[1e308, 0, 0]], [[-1e308, 0, 0]])
    with pytest.raises(ValueError, match="finite numerical range"):
        paired_point_diagnostics([[0, 0, 1]], [[1e308, 0, 1]])
