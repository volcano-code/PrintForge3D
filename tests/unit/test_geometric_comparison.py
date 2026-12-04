"""Frozen observations and exact, non-causal geometry residual accounting."""
from __future__ import annotations

import copy
import json
import math

import pytest

from printforge.datasets.tum_scenes import SCENE_IDS
from printforge.evaluation.geometric_comparison import (
    aggregate_geometric_scenes,
    exact_geometric_comparison,
    residual_decomposition,
    scalar_geometric_metrics,
)
from printforge.evaluation.geometric_protocol import STAGES, geometric_scenarios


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


def _scenarios():
    return {spec["scenario_id"]: [_view(frame) for frame in range(4)]
            for spec in geometric_scenarios()}


def _residual(reference, prediction, *, prediction_pose=None, mask=None, depth=None):
    np = pytest.importorskip("numpy")
    reference, prediction = np.asarray(reference), np.asarray(prediction)
    identity = np.eye(4)
    return residual_decomposition(
        reference, prediction, identity,
        identity if prediction_pose is None else prediction_pose, identity, identity,
        np.ones(reference.shape[:-1], dtype=bool) if mask is None else mask,
        prediction_depth=depth,
    )


def test_camera_split_is_orthogonal_and_point_z_consistency_is_separate():
    result = _residual(
        [[0., 0., 2.], [0., 0., 2.]], [[.3, 0., 2.4], [-.3, 0., 1.6]],
        depth=[2.3, 1.7],
    )
    camera, anchor = result["camera"], result["anchor"]
    assert camera["total_mse_m2"] == pytest.approx(.25)
    assert camera["radial_mse_m2"] == pytest.approx(.16)
    assert camera["transverse_mse_m2"] == pytest.approx(.09)
    assert camera["radial_signed_bias_m"] == pytest.approx(0)
    assert camera["maximum_abs_radial_transverse_dot_m2"] == 0
    assert camera["energy_closure_error_m2"] == pytest.approx(0, abs=1e-15)
    assert anchor["component_mse_m2"] == pytest.approx({
        "local_shape": .25, "rotation": 0., "translation": 0.,
    })
    assert result["depth_point_z_consistency"]["rmse_m"] == pytest.approx(.1)
    assert result["scale_or_pose_fit_applied_by_evaluator"] is False
    json.dumps(result, allow_nan=False)


def test_radial_error_is_not_camera_z_error_for_off_axis_sensor_rays():
    result = _residual([[1., 0., 1.]], [[1.2, 0., 1.]], depth=[1.])
    camera = result["camera"]
    assert camera["radial_is_camera_z"] is False
    assert camera["radial_mse_m2"] == pytest.approx(.02)
    assert camera["transverse_mse_m2"] == pytest.approx(.02)
    assert result["depth_point_z_consistency"]["rmse_m"] == 0
    assert camera["radial_signed_bias_m"] == pytest.approx(.2 / math.sqrt(2))


def test_opposing_shape_and_translation_retain_negative_cross_energy():
    np = pytest.importorskip("numpy")
    pose = np.eye(4)
    pose[0, 3] = -.2
    result = _residual([[0., 0., 1.]], [[.2, 0., 1.]], prediction_pose=pose)
    anchor = result["anchor"]
    assert anchor["total_mse_m2"] == 0
    assert anchor["component_mse_m2"]["local_shape"] == pytest.approx(.04)
    assert anchor["component_mse_m2"]["translation"] == pytest.approx(.04)
    assert anchor["signed_cross_terms_m2"]["local_shape__translation"] == pytest.approx(-.08)
    assert anchor["signed_cross_energy_sum_m2"] == pytest.approx(-.08)
    assert anchor["reconstructed_mse_m2"] == pytest.approx(0, abs=1e-15)
    assert anchor["maximum_vector_closure_error_m"] == 0
    assert "not causal percentages" in result["interpretation"]


def test_relative_rotation_shape_translation_vectors_close_with_distinct_world_frames():
    np = pytest.importorskip("numpy")

    def rotation_z(angle):
        cosine, sine = math.cos(angle), math.sin(angle)
        return np.array([[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]])

    reference = np.array([[.2, .3, 1.], [-.1, .5, 2.]])
    prediction = reference + [.1, -.2, .3]
    ref_pose, pred_pose, ref_origin, pred_origin = [np.eye(4) for _ in range(4)]
    ref_pose[:3, :3], pred_pose[:3, :3] = rotation_z(.3), rotation_z(.5)
    ref_pose[:3, 3], pred_pose[:3, 3] = [.2, .1, .3], [.6, -.2, .1]
    mask = np.ones(2, dtype=bool)
    original = residual_decomposition(
        reference, prediction, ref_pose, pred_pose, ref_origin, pred_origin, mask,
    )
    expected_error = ((prediction @ pred_pose[:3, :3].T + pred_pose[:3, 3])
                      - (reference @ ref_pose[:3, :3].T + ref_pose[:3, 3]))
    assert original["anchor"]["total_mse_m2"] == pytest.approx(
        float(np.mean(np.sum(expected_error ** 2, axis=1))),
    )
    ref_gauge, pred_gauge = np.eye(4), np.eye(4)
    ref_gauge[:3, :3], pred_gauge[:3, :3] = rotation_z(-.8), rotation_z(1.1)
    ref_gauge[:3, 3], pred_gauge[:3, 3] = [1., 2., -.4], [-3., 1., .7]
    changed = residual_decomposition(
        reference, prediction, ref_gauge @ ref_pose, pred_gauge @ pred_pose,
        ref_gauge @ ref_origin, pred_gauge @ pred_origin, mask,
    )
    for result in (original, changed):
        anchor = result["anchor"]
        assert all(value > 0 for value in anchor["component_mse_m2"].values())
        assert anchor["energy_closure_error_m2"] == pytest.approx(0, abs=1e-14)
        assert anchor["maximum_vector_closure_error_m"] < 1e-14
        assert np.asarray(anchor["gram_matrix_m2"]) == pytest.approx(
            np.asarray(anchor["gram_matrix_m2"]).T,
        )
    assert changed["anchor"]["total_mse_m2"] == pytest.approx(original["anchor"]["total_mse_m2"])
    assert np.asarray(changed["anchor"]["gram_matrix_m2"]) == pytest.approx(
        np.asarray(original["anchor"]["gram_matrix_m2"]),
    )


def test_float32_retained_pose_is_not_silently_orthogonalized_or_replaced():
    np = pytest.importorskip("numpy")
    cosine, sine = np.float32(math.cos(.7)), np.float32(math.sin(.7))
    pose = np.eye(4)
    pose[:3, :3] = [[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]]
    points = np.array([[1., .3, 2.]])
    result = residual_decomposition(
        points, points, np.eye(4), pose, np.eye(4), pose, [True],
    )
    relative_rotation = pose[:3, :3].T @ pose[:3, :3]
    expected = points @ relative_rotation.T - points
    assert result["anchor"]["total_mse_m2"] == pytest.approx(
        float(np.sum(expected ** 2)), abs=1e-25,
    )
    assert result["anchor"]["component_mse_m2"]["rotation"] > 0
    assert result["anchor"]["rotation_orthogonalization_applied"] is False


def test_extreme_finite_points_cannot_produce_nonfinite_residual_reports():
    with pytest.raises(ValueError, match="finite numerical range"):
        _residual([[0., 0., 1.]], [[1e200, 0., 1.]])


def test_invalid_points_outside_frozen_mask_are_ignored_without_mutation():
    np = pytest.importorskip("numpy")
    reference = np.array([[0., 0., 1.], [np.nan, np.nan, np.nan]])
    prediction = np.array([[0., 0., 2.], [np.inf, 0., -1.]])
    before = prediction.copy()
    result = _residual(reference, prediction, mask=[True, False])
    assert result["paired_valid_pixels"] == 1
    assert result["camera"]["total_mse_m2"] == 1
    assert np.array_equal(prediction, before, equal_nan=True)
    with pytest.raises(ValueError, match="finite positive"):
        _residual(reference, prediction, mask=[True, True])


@pytest.mark.parametrize("mask", [[], [[True]], [2], [False]])
def test_residual_mask_cannot_change_or_empty_the_declared_domain(mask):
    with pytest.raises(ValueError, match="mask|valid pair"):
        _residual([[0., 0., 1.]], [[0., 0., 1.]], mask=mask)


def test_primary_inventory_contrasts_and_zero_error_residuals_are_complete():
    before = _scenarios()
    comparison = exact_geometric_comparison(before)
    assert len(comparison["cases"]) == 12
    assert len(comparison["contrasts"]) == 16
    assert sum(item["contrast_kind"] == "consecutive_stage"
               for item in comparison["contrasts"]) == 10
    assert comparison["evaluated_frame_indices"] == [0, 1]
    assert comparison["source_family_contrasts_have_equal_model_input_budget"] is False
    for name, result in comparison["cases"].items():
        assert result["common_camera_points"]["mean_m"] == 0
        assert result["observed_surface"]["thresholds"][2]["f1"] == 1
        assert result["residual_decomposition"]["pooled"]["paired_valid_pixels"] == 6
        assert result["residual_decomposition"]["pooled"]["anchor"]["total_mse_m2"] == 0
        assert [row["frame_index"]
                for row in result["residual_decomposition"]["per_view"]] == [0, 1]
        values = scalar_geometric_metrics(result)
        assert values["anchor_total_rmse_m"] == 0
        assert values["camera_radial_rmse_m"] == 0
        corrected = name.startswith("baseline")
        assert result["all_case_common_mask"]["prediction_correction_applied"] is corrected
        for depth_bin in result["all_case_common_mask"]["depth_bins"]:
            assert (depth_bin["scale_alignment"] != "none") is corrected
        assert result["constraint"]["metric_scale_verified"] is False
    json.dumps(comparison, allow_nan=False)


def test_secondary_pose_residual_keeps_original_camera_zero_as_origin():
    scenarios = _scenarios()
    name = "native_metric_learned_518_4v"
    for frame in (2, 3):
        scenarios[name][frame]["prediction_pose"][0, 3] += .4
    result = exact_geometric_comparison(scenarios, secondary=True)
    metrics = result["cases"][name]
    assert result["origin_frame_index"] == 0
    assert result["evaluated_frame_indices"] == [2, 3]
    assert result["frames_not_supplied_as_pose_inputs"] is True
    assert metrics["common_camera_points"]["mean_m"] == 0
    assert metrics["relative_pose"]["aggregate"]["translation_mean_error_m"] == pytest.approx(.4)
    residual = metrics["residual_decomposition"]["pooled"]["anchor"]
    assert residual["component_mse_m2"]["translation"] == pytest.approx(.16)
    assert residual["total_rmse_m"] == pytest.approx(.4)
    assert metrics["observed_surface"]["accuracy"]["mean_m"] > .1
    audit = metrics["observed_surface_sampling"]["prediction"]
    assert audit["views"][0]["selected_points"] == 0
    assert audit["contributing_frame_indices"] == [2, 3]


def test_refinement_cannot_hide_source_missing_pixels_from_surface_recall():
    scenarios = _scenarios()
    for name in scenarios:
        if name.startswith("native_metric"):
            for frame in (0, 1):
                scenarios[name][frame]["mask"][0, -1] = False
    result = exact_geometric_comparison(scenarios)
    for metrics in result["cases"].values():
        assert metrics["common_camera_points"]["paired_valid_pixels"] == 4
        assert metrics["residual_decomposition"]["pooled"]["paired_valid_pixels"] == 4
        assert metrics["observed_surface"]["reference_point_count"] == 6
        assert metrics["observed_surface"]["prediction_point_count"] == 4
        assert metrics["observed_surface"]["thresholds"][2]["recall"] < 1
    for domain in result["frame_domains"]:
        assert domain["refinement_stage_masks_equal_source"] is True
        assert len(domain["source_common_prediction_mask_sha256"]) == 64
    assert result["cases"]["baseline_learned_518_4v"]["individual_mask"]["prediction_coverage"] == 1


def test_residual_pooling_weights_pixels_and_does_not_average_rmse():
    scenarios = _scenarios()
    for name, views in scenarios.items():
        views[1]["mask"][0, 1:] = False
        if name.startswith("native_metric"):
            for frame, error in ((0, 2.), (1, 4.)):
                views[frame]["prediction"] += error
                views[frame]["prediction_points"][..., 2] += error
    result = exact_geometric_comparison(scenarios)["cases"]["native_metric_learned_518_4v"]
    residual = result["residual_decomposition"]
    assert [row["paired_valid_pixels"] for row in residual["per_view"]] == [3, 1]
    assert residual["pooled"]["camera"]["total_mse_m2"] == pytest.approx(7)
    assert residual["pooled"]["camera"]["total_rmse_m"] == pytest.approx(math.sqrt(7))
    assert residual["pooled"]["anchor"]["total_mse_m2"] == pytest.approx(7)
    assert result["common_camera_points"]["rmse_m"] == pytest.approx(math.sqrt(7))


def test_predictions_above_reference_depth_limit_remain_errors():
    scenarios = _scenarios()
    for view in scenarios["native_metric_sparse_depth_518_4v"]:
        view["prediction"] *= 8
        view["prediction_points"] *= 8
    result = exact_geometric_comparison(scenarios)["cases"]["native_metric_sparse_depth_518_4v"]
    assert result["all_case_common_mask"]["mae_m"] == 7
    assert result["all_case_common_mask"]["prediction_coverage"] == 1
    assert result["constraint"]["changed_from_family_learned"]["depth"] is True
    assert result["relative_pose"]["scale_alignment"] == "none"
    assert result["relative_pose"]["rgb_track_depth_scale_applied_to_poses"] is False
    for depth_bin in result["all_case_common_mask"]["depth_bins"]:
        assert "RGB-triangulated" in depth_bin["scale_alignment"]
    assert result["residual_decomposition"]["pooled"]["camera"]["radial_rmse_m"] > 7


@pytest.mark.parametrize("corruption,message", [
    ("missing", "inventory"), ("view_count", "view count"),
    ("duplicate", "injective"), ("ids", "pixel-ID set"),
    ("mask", "source validity mask"), ("depth_invalid", "changed validity"),
    ("points_invalid", "changed validity"), ("reference", "inconsistent sensor"),
    ("reference_pose", "inconsistent sensor"), ("origin", "camera-zero"),
])
def test_comparison_rejects_changed_inventory_observations_and_references(corruption, message):
    scenarios = _scenarios()
    name = "baseline_sparse_depth_518_4v"
    view = scenarios[name][1]
    if corruption == "missing":
        del scenarios[name]
    elif corruption == "view_count":
        scenarios[name].pop()
    elif corruption == "duplicate":
        view["raw_pixel_ids"][0, 1] = 0
    elif corruption == "ids":
        view["raw_pixel_ids"][0, 1] = 7
    elif corruption == "mask":
        view["mask"][0, 1] = False
    elif corruption == "depth_invalid":
        view["prediction"][0, 1] = 0
    elif corruption == "points_invalid":
        view["prediction_points"][0, 1, 2] = -1
    elif corruption == "reference":
        view["reference_points"][0, 1, 0] += .1
    elif corruption == "reference_pose":
        view["reference_pose"][0, 3] += .1
    elif corruption == "origin":
        for stage in STAGES:
            scenarios[f"baseline_{stage}_518_4v"][0]["reference_pose"][0, 3] = 1
    with pytest.raises(ValueError, match=message):
        exact_geometric_comparison(scenarios)


def test_all_four_view_stage_domains_are_validated_in_both_comparison_scopes():
    scenarios = _scenarios()
    scenarios["baseline_sparse_pose_518_4v"][3]["mask"][0, 0] = False
    with pytest.raises(ValueError, match="source validity mask"):
        exact_geometric_comparison(scenarios)
    scenarios = _scenarios()
    scenarios["baseline_sparse_pose_518_4v"][0]["mask"][0, 0] = False
    with pytest.raises(ValueError, match="source validity mask"):
        exact_geometric_comparison(scenarios, secondary=True)


def test_array_permutation_cannot_change_original_pixel_correspondence_or_mutate_sources():
    np = pytest.importorskip("numpy")
    scenarios = _scenarios()
    name = "baseline_pinhole_input_k_518_4v"
    for view in scenarios[name]:
        for key in ("raw_pixel_ids", "reference", "prediction", "mask", "reference_points",
                    "prediction_points"):
            view[key] = np.flip(view[key], axis=1).copy()
    before = copy.deepcopy(scenarios)
    result = exact_geometric_comparison(scenarios)["cases"][name]
    assert result["common_camera_points"]["mean_m"] == 0
    for key, views in scenarios.items():
        for index, view in enumerate(views):
            for field, value in view.items():
                assert np.array_equal(value, before[key][index][field], equal_nan=True)


@pytest.mark.parametrize("secondary", [False, True])
def test_macros_keep_three_equal_scene_weights_and_all_positive_and_negative_contrasts(secondary):
    scenes = {}
    name = "native_metric_sparse_depth_518_4v"
    for index, scene in enumerate(SCENE_IDS):
        scenarios = _scenarios()
        for view in scenarios[name]:
            view["prediction"] += index * .2
            view["prediction_points"][..., 2] += index * .2
        scenes[scene] = exact_geometric_comparison(scenarios, secondary=secondary)
    result = aggregate_geometric_scenes(scenes, secondary=secondary)
    assert result["scene_weights"] == {scene: 1 / 3 for scene in SCENE_IDS}
    assert result["macro_cases"][name]["depth_mae_m"] == pytest.approx(.2)
    assert result["macro_cases"][name]["anchor_total_mse_m2"] == pytest.approx((.04 + .16) / 3)
    assert result["macro_cases"][name]["anchor_total_rmse_m"] == pytest.approx(.2)
    assert len(result["macro_contrasts"]) == 16
    contrast = next(row for row in result["macro_contrasts"] if row["treatment"] == name
                    and row["contrast_kind"] == "consecutive_stage")
    assert contrast["treatment_minus_control"]["depth_mae_m"] == pytest.approx(.2)
    assert result["scene_ranges"][name]["depth_mae_m"]["minimum"] == 0
    assert result["scene_ranges"][name]["depth_mae_m"]["maximum"] == pytest.approx(.4)
    with pytest.raises(ValueError, match="all three"):
        aggregate_geometric_scenes({SCENE_IDS[0]: scenes[SCENE_IDS[0]]}, secondary=secondary)
    with pytest.raises(ValueError, match="frame scopes"):
        aggregate_geometric_scenes(scenes, secondary=not secondary)
    del scenes[SCENE_IDS[0]]["cases"][name]
    with pytest.raises(ValueError, match="every fixed scenario"):
        aggregate_geometric_scenes(scenes, secondary=secondary)
