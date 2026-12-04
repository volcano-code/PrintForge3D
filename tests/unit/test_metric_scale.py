"""Geometric invariants and invalid-input boundaries for external scale input."""
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace

import pytest

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    ReconstructionBatch,
    ViewPrediction,
)
from printforge.foundation_models.metric_scale import (
    baseline_scale_factor,
    calibrate_from_baseline,
    scale_world_from_camera,
    scale_world_points,
)

np = pytest.importorskip("numpy")


def pose(centre=(0.0, 0.0, 0.0), angle=0.0):
    result = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    result[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    result[:3, 3] = centre
    return result


def batch():
    cameras = (pose((7, -3, 5), 0.4), pose((7.2, -2.7, 5.6), -0.2),
               pose((8, -2.8, 5.9), 0.7))
    points = np.array([[[0.2, -0.1, 2], [0.1, 0.3, 3]],
                       [[-0.4, 0.2, 4], [0.3, -0.2, 5]]])
    views = tuple(ViewPrediction(
        image_id=image_id, width=2, height=2,
        depth=points[..., 2].copy(),
        pointmap=points @ camera[:3, :3].T + camera[:3, 3],
        world_from_camera=camera,
        intrinsics=CameraIntrinsics(100, 105, 0.5, 0.4, 2, 2),
        confidence=np.array([[0.1, 0.3], [0.8, 1]], dtype=np.float32),
        valid_mask=np.array([[True, False], [True, True]]),
    ) for image_id, camera in zip(("a", "b", "c"), cameras, strict=True))
    return ReconstructionBatch(
        "fixture", "world", "meter", views,
        metadata={"metric_scale_source": "model", "metric_scale_verified": True,
                  "physical_scale_verified": True,
                  "input_sha256": {"a": "identity-a", "b": "identity-b", "c": "identity-c"},
                  "input_order": ["a", "b", "c"], "checkpoint": {"revision": "fixed"}},
    )


def length(source, ids=("a", "b")):
    views = {view.image_id: view for view in source.views}
    centres = [np.asarray(views[key].world_from_camera)[:3, 3] for key in ids]
    return float(np.linalg.norm(centres[1] - centres[0]))


def calibrate(source, factor=2.75, ids=("a", "b"), **kwargs):
    return calibrate_from_baseline(
        source, baseline_m=length(source, ids) * factor, image_ids=ids,
        measurement_source="synthetic supplied physical length", **kwargs,
    )


def camera_points(view):
    camera = np.asarray(view.world_from_camera)
    return (view.pointmap - camera[:3, 3]) @ camera[:3, :3]


def test_single_external_ratio_scales_all_views_consistently():
    original = batch()
    output = calibrate(original)
    anchor = np.asarray(original.views[0].world_from_camera)[:3, 3]
    assert length(output) == pytest.approx(length(original) * 2.75)
    assert output.length_unit == original.length_unit
    assert output.coordinate_frame == original.coordinate_frame
    assert output.backend == original.backend
    for old, new in zip(original.views, output.views, strict=True):
        np.testing.assert_allclose(camera_points(new), 2.75 * camera_points(old), atol=1e-13)
        np.testing.assert_allclose(camera_points(new)[..., 2], new.depth, atol=1e-13)
        np.testing.assert_allclose(new.pointmap, anchor + 2.75 * (old.pointmap - anchor))
        np.testing.assert_array_equal(np.asarray(new.world_from_camera)[:3, :3],
                                      np.asarray(old.world_from_camera)[:3, :3])
        np.testing.assert_array_equal(new.confidence, old.confidence)
        np.testing.assert_array_equal(new.valid_mask, old.valid_mask)
        assert new.intrinsics == old.intrinsics
        assert new.image_id == old.image_id
        assert new.depth_convention == old.depth_convention
    np.testing.assert_array_equal(np.asarray(output.views[0].world_from_camera)[:3, 3], anchor)


def test_selected_first_id_is_anchor_and_view_order_is_retained():
    original = batch()
    output = calibrate(original, ids=("b", "c"))
    assert tuple(view.image_id for view in output.views) == ("a", "b", "c")
    np.testing.assert_array_equal(output.views[1].world_from_camera,
                                  original.views[1].world_from_camera)
    assert output.metadata["metric_scale_calibration"]["anchor_image_id"] == "b"
    assert length(output, ("b", "c")) == pytest.approx(length(original, ("b", "c")) * 2.75)


def test_rigid_world_gauge_change_commutes_with_calibration():
    original = batch()
    gauge = pose((100, -40, 12), 1.2)

    def transform(source):
        return replace(source, views=tuple(replace(
            view,
            pointmap=view.pointmap @ gauge[:3, :3].T + gauge[:3, 3],
            world_from_camera=gauge @ np.asarray(view.world_from_camera),
        ) for view in source.views))

    first = transform(calibrate(original))
    shifted = transform(original)
    second = calibrate_from_baseline(
        shifted, baseline_m=length(original) * 2.75, image_ids=("a", "b"),
        measurement_source="same external length under rigid gauge change",
    )
    for a, b in zip(first.views, second.views, strict=True):
        np.testing.assert_allclose(a.pointmap, b.pointmap, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.depth, b.depth, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.world_from_camera, b.world_from_camera, rtol=0, atol=1e-12)


def test_identity_factor_preserves_large_coordinates_exactly_without_aliasing():
    anchor = pose((1e16, -1e16, 0))
    points = np.array([[[1.25, -2.5, 3.5], [np.nan, np.inf, -np.inf]]])
    actual = scale_world_points(points, scale_factor=1, anchor_world_from_camera=anchor)
    np.testing.assert_array_equal(actual, points)
    assert not np.shares_memory(actual, points)
    np.testing.assert_array_equal(
        scale_world_from_camera(pose((1, 2, 3)), scale_factor=1,
                                anchor_world_from_camera=anchor), pose((1, 2, 3)),
    )


def test_original_arrays_and_nested_metadata_remain_unchanged_and_independent():
    original = batch()
    snapshot = deepcopy(original)
    output = calibrate(original)
    assert output.metadata["input_sha256"] == original.metadata["input_sha256"]
    assert output.metadata["input_order"] == original.metadata["input_order"]
    assert output.metadata["checkpoint"] == original.metadata["checkpoint"]
    output.metadata["checkpoint"]["revision"] = "changed output only"
    output.metadata["input_order"].reverse()
    for old, saved, new in zip(original.views, snapshot.views, output.views, strict=True):
        for field in ("depth", "pointmap", "confidence", "valid_mask"):
            np.testing.assert_array_equal(getattr(old, field), getattr(saved, field))
            assert not np.shares_memory(getattr(old, field), getattr(new, field))
        new.confidence[0, 0] = 0
        new.valid_mask[0, 0] = False
        new.depth[0, 0] = -100
        new.pointmap[0, 0] = -100
    assert original.metadata == snapshot.metadata
    assert "metric_scale_calibration" not in original.metadata


def test_audit_records_external_input_without_upgrading_physical_verification():
    original = batch()
    output = calibrate(original)
    audit = output.metadata["metric_scale_calibration"]
    assert output.metadata["metric_scale_verified"] is False
    assert output.metadata["physical_scale_verified"] is False
    assert output.metadata["metric_scale_source"] == "externally supplied camera-baseline length"
    assert audit["metric_scale_verified"] is False
    assert audit["physical_scale_verified"] is False
    assert audit["source_metric_scale_verified"] is True
    assert audit["source_physical_scale_verified"] is True
    assert audit["source_metric_scale_source"] == "model"
    assert audit["depth_or_pointmap_used_for_scale_estimation"] is False
    assert audit["fitted_rotation_or_translation"] is False
    assert audit["scale_factor"] == pytest.approx(2.75)
    assert audit["supplied_baseline_m"] == pytest.approx(length(original) * 2.75)
    assert audit["measurement_source"] == "synthetic supplied physical length"
    assert audit["image_ids"] == ["a", "b"]
    assert audit["length_unit"] == "meter"


def test_depth_and_point_values_do_not_influence_scale_estimation():
    original = batch()
    changed = replace(original, views=tuple(replace(
        view, depth=view.depth * 123, pointmap=view.pointmap + 789,
    ) for view in original.views))
    before, after = calibrate(original), calibrate(changed)
    assert before.metadata["metric_scale_calibration"] == after.metadata["metric_scale_calibration"]


def test_unavailable_components_zero_depth_and_source_masks_are_preserved():
    original = batch()
    first = original.views[0]
    first.depth[0, 0] = np.nan
    first.depth[0, 1] = 0
    first.depth[1, 0] = np.inf
    first.pointmap[0, 0] = np.nan
    first.pointmap[1, 0, 1] = np.inf
    output = calibrate(original).views[0]
    assert np.isnan(output.depth[0, 0])
    assert output.depth[0, 1] == 0
    assert np.isposinf(output.depth[1, 0])
    assert np.isnan(output.pointmap[0, 0]).all()
    assert np.isposinf(output.pointmap[1, 0, 1])
    np.testing.assert_array_equal(first.valid_mask, output.valid_mask)


def test_optional_confidence_masks_and_intrinsics_remain_absent():
    original = batch()
    original = replace(original, views=tuple(replace(
        view, confidence=None, valid_mask=None, intrinsics=None,
    ) for view in original.views))
    output = calibrate(original)
    assert all(view.confidence is None and view.valid_mask is None and view.intrinsics is None
               for view in output.views)


def test_depth_convention_is_retained_without_reinterpretation():
    original = batch()
    original = replace(original, views=tuple(replace(view, depth_convention="along_ray")
                                             for view in original.views))
    output = calibrate(original)
    assert all(view.depth_convention.value == "along_ray" for view in output.views)
    np.testing.assert_allclose(output.views[0].depth, original.views[0].depth * 2.75)


def test_recalibration_records_prior_constraint_and_stays_unverified():
    first = calibrate(batch())
    second = calibrate(first, factor=1)
    audit = second.metadata["metric_scale_calibration"]
    assert audit["previous_calibration"] == first.metadata["metric_scale_calibration"]
    assert audit["previous_calibration"] is not first.metadata["metric_scale_calibration"]
    assert second.metadata["metric_scale_verified"] is False


@pytest.mark.parametrize("value", [True, False, 0, -1, float("nan"), float("inf"),
                                  -float("inf"), None, "1", [1], 1 + 0j])
def test_invalid_supplied_baseline_rejected(value):
    with pytest.raises(ValueError, match="baseline_m"):
        baseline_scale_factor(pose(), pose((1, 0, 0)), baseline_m=value,
                              image_ids=("a", "b"), measurement_source="external")


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf")])
def test_invalid_predicted_baseline_minimum_rejected(value):
    with pytest.raises(ValueError, match="minimum_predicted_baseline_m"):
        baseline_scale_factor(pose(), pose((1, 0, 0)), baseline_m=1,
                              image_ids=("a", "b"), measurement_source="external",
                              minimum_predicted_baseline_m=value)


@pytest.mark.parametrize("ids", [("a", "a"), ("a",), ("a", "b", "c"), "ab",
                                ("a", " "), ("", "b"), (1, "b"), None, {"a": 1, "b": 2}])
def test_malformed_image_identity_rejected(ids):
    with pytest.raises(ValueError, match="image_ids"):
        baseline_scale_factor(pose(), pose((1, 0, 0)), baseline_m=1,
                              image_ids=ids, measurement_source="external")


@pytest.mark.parametrize("source", [None, "", " \t", 7])
def test_measurement_provenance_is_required(source):
    with pytest.raises(ValueError, match="measurement_source"):
        baseline_scale_factor(pose(), pose((1, 0, 0)), baseline_m=1,
                              image_ids=("a", "b"), measurement_source=source)


@pytest.mark.parametrize("distance", [0, 0.5e-6])
def test_degenerate_baseline_is_rejected_without_clamping(distance):
    with pytest.raises(ValueError, match="predicted baseline"):
        baseline_scale_factor(pose(), pose((distance, 0, 0)), baseline_m=1,
                              image_ids=("a", "b"), measurement_source="external")


def test_explicit_minimum_is_inclusive():
    audit = baseline_scale_factor(pose(), pose((1e-6, 0, 0)), baseline_m=1,
                                  image_ids=("a", "b"), measurement_source="external")
    assert audit["scale_factor"] == 1e6


@pytest.mark.parametrize("supplied,predicted", [(1e308, 1e-6), (5e-324, 1e100)])
def test_unrepresentable_scale_factor_is_rejected(supplied, predicted):
    with pytest.raises(ValueError, match="scale factor"):
        baseline_scale_factor(pose(), pose((predicted, 0, 0)), baseline_m=supplied,
                              image_ids=("a", "b"), measurement_source="external")


def test_overflowing_camera_distance_is_rejected():
    with pytest.raises(ValueError, match="predicted baseline"):
        baseline_scale_factor(pose((-1e308, 0, 0)), pose((1e308, 0, 0)), baseline_m=1,
                              image_ids=("a", "b"), measurement_source="external")


@pytest.mark.parametrize("malformed", [None, np.eye(3),
                                     [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                                     [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                                     [[1, 0, 0, np.nan], [0, 1, 0, 0],
                                      [0, 0, 1, 0], [0, 0, 0, 1]]])
def test_malformed_or_nonrigid_pose_rejected(malformed):
    with pytest.raises(ValueError, match="world_from_camera"):
        baseline_scale_factor(malformed, pose((1, 0, 0)), baseline_m=1,
                              image_ids=("a", "b"), measurement_source="external")


@pytest.mark.parametrize("factor", [0, -1, True, np.nan, np.inf, "2"])
def test_transform_helpers_reject_invalid_factor(factor):
    with pytest.raises(ValueError, match="scale_factor"):
        scale_world_points(np.ones((2, 3)), scale_factor=factor, anchor_world_from_camera=pose())
    with pytest.raises(ValueError, match="scale_factor"):
        scale_world_from_camera(pose(), scale_factor=factor, anchor_world_from_camera=pose())


@pytest.mark.parametrize("points", [[], [1, 2, 3], [[1, 2]], np.ones((1, 1, 1, 3)),
                                   np.array([['1', '2', '3']]), np.ones((2, 3), complex)])
def test_malformed_points_rejected(points):
    with pytest.raises(ValueError, match="world points"):
        scale_world_points(points, scale_factor=2, anchor_world_from_camera=pose())


def test_world_point_and_camera_overflow_fail_without_silent_invalid_values():
    with pytest.raises(ValueError, match="world points"):
        scale_world_points(np.array([[1e308, 1, 2]]), scale_factor=10,
                           anchor_world_from_camera=pose())
    with pytest.raises(ValueError, match="camera centre"):
        scale_world_from_camera(pose((1e308, 0, 0)), scale_factor=10,
                                anchor_world_from_camera=pose())


@pytest.mark.parametrize("unit", ["unknown", "millimeter"])
def test_nonmetre_batches_rejected(unit):
    original = replace(batch(), length_unit=unit, metadata={})
    with pytest.raises(ValueError, match="metre"):
        calibrate(original)


def test_nonworld_batch_rejected():
    with pytest.raises(ValueError, match="world-coordinate"):
        calibrate(replace(batch(), coordinate_frame="camera"))


def test_unknown_measurement_image_id_rejected():
    with pytest.raises(ValueError, match="occur"):
        calibrate_from_baseline(batch(), baseline_m=1, image_ids=("a", "absent"),
                                measurement_source="external")


@pytest.mark.parametrize("changes", [{"pointmap": None}, {"world_from_camera": None},
                                     {"depth_frame": "world"}, {"pointmap_frame": "camera"}])
def test_all_views_require_supported_geometry(changes):
    original = batch()
    original = replace(original, views=(*original.views[:2], replace(original.views[2], **changes)))
    with pytest.raises(ValueError, match="requires"):
        calibrate(original)


@pytest.mark.parametrize("field,value", [("confidence", np.nan), ("confidence", np.inf),
                                         ("confidence", -0.1), ("confidence", 1.1),
                                         ("valid_mask", -1), ("valid_mask", 0.5),
                                         ("valid_mask", np.nan)])
def test_invalid_confidence_or_masks_fail_without_repair(field, value):
    original = batch()
    original = replace(original, views=(replace(original.views[0], **{
        field: np.full((2, 2), value),
    }), *original.views[1:]))
    with pytest.raises(ValueError, match=field):
        calibrate(original)


def test_later_view_overflow_does_not_partially_mutate_input():
    original = batch()
    original.views[2].depth[0, 0] = 1e308
    snapshot = deepcopy(original)
    with pytest.raises(ValueError, match="depth"):
        calibrate(original, factor=10)
    assert original.metadata == snapshot.metadata
    for old, saved in zip(original.views, snapshot.views, strict=True):
        np.testing.assert_array_equal(old.depth, saved.depth)
        np.testing.assert_array_equal(old.pointmap, saved.pointmap)


def test_module_and_pose_solver_need_no_numpy_or_torch():
    subprocess.run([
        sys.executable, "-c",
        "import sys; from printforge.foundation_models.metric_scale import baseline_scale_factor; "
        "a=((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)); "
        "b=((1,0,0,2),(0,1,0,0),(0,0,1,0),(0,0,0,1)); "
        "r=baseline_scale_factor(a,b,baseline_m=3,image_ids=('a','b'),"
        "measurement_source='external'); assert r['scale_factor']==1.5; "
        "assert 'numpy' not in sys.modules; assert 'torch' not in sys.modules",
    ], check=True)
