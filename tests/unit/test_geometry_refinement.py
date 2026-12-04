"""Synthetic geometric invariants for explicit ray/pose/sparse-depth operations."""
import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    ReconstructionBatch,
    ViewPrediction,
)
from printforge.foundation_models.geometry_refinement import (
    calibrate_sparse_depth_scales,
    hard_pair_poses,
    reproject_batch,
)

np = pytest.importorskip("numpy")


def pose(centre=(0, 0, 0), angle=0):
    result = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    result[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    result[:3, 3] = centre
    return result


def make_batch(count=4):
    width, height = 32, 24
    y, x = np.indices((height, width))
    depth = 2 + 0.01 * x + 0.02 * y
    camera = CameraIntrinsics(30, 35, 15, 11, width, height)
    views = tuple(ViewPrediction(
        image_id=f"view-{i}", width=width, height=height, depth=depth.copy(),
        pointmap=np.ones((height, width, 3)) * (17 + i),
        intrinsics=camera, world_from_camera=pose((7 + 0.2 * i, -3, 5 + 0.3 * i), 0.2 * i),
        confidence=np.full((height, width), 0.75, dtype=np.float32),
        valid_mask=np.ones((height, width), dtype=bool),
    ) for i in range(count))
    return ReconstructionBatch(
        "synthetic-learned", "world", "meter", views,
        {"metric_scale_verified": True, "physical_scale_verified": True,
         "metric_scale_source": "synthetic", "model_inputs": {"ids": [v.image_id for v in views]}},
    )


def reproject(source, **kwargs):
    options = {"camera_intrinsics": tuple(v.intrinsics for v in source.views),
               "operation": "synthetic", "provenance": {"source": "synthetic cameras"}}
    return reproject_batch(source, **(options | kwargs))


def assert_unchanged(source, snapshot):
    assert source.metadata == snapshot.metadata
    for view, saved in zip(source.views, snapshot.views, strict=True):
        assert view.world_from_camera == saved.world_from_camera
        assert view.intrinsics == saved.intrinsics
        for name in ("depth", "pointmap", "confidence", "valid_mask"):
            np.testing.assert_array_equal(getattr(view, name), getattr(saved, name))


def sparse_fixture(count=4, factors=(2.0, 1.5, 0.75, 3.0)):
    source = make_batch(count)
    processed = tuple(v.intrinsics for v in source.views)
    original = tuple(CameraIntrinsics(60, 70, 34, 25, 80, 60) for _ in source.views)
    sparse_poses = [pose((0.2 * i, -0.1 * i, 0.3 * i), -0.1 * i) for i in range(count)]
    processed_pixels = np.array([(x, y) for y in (2.5, 9.5, 17.5)
                                for x in (2.25, 7.25, 14.25, 21.25)])
    points, observations = [], []
    for i, sparse_pose in enumerate(sparse_poses):
        p = processed_pixels
        target_z = factors[i] * (2 + 0.01 * p[:, 0] + 0.02 * p[:, 1])
        rays = np.column_stack(((p[:, 0] - 15) / 30, (p[:, 1] - 11) / 35, np.ones(len(p))))
        camera_points = rays * target_z[:, None]
        points.append(camera_points @ sparse_pose[:3, :3].T + sparse_pose[:3, 3])
        observations.append({
            "point_indices": np.arange(i * len(p), (i + 1) * len(p), dtype=np.int64),
            "pixels": p * 2 + [4, 3],
        })
    sparse = {
        "camera_poses": sparse_poses, "points_world": np.concatenate(points),
        "observations": observations,
        "audit": {"length_unit": "meter", "measurement_source": "synthetic measured pair",
                  "observations": "finalized triangulation and pose inliers"},
    }
    return source, sparse, original, processed


def calibrate(source, sparse, original, processed):
    return calibrate_sparse_depth_scales(
        source, sparse_geometry=sparse, original_intrinsics=original,
        processed_intrinsics=processed,
    )


def test_reprojection_uses_camera_z_selected_k_and_each_chosen_pose():
    source = make_batch()
    cameras = tuple(CameraIntrinsics(40 + i, 45 + i, 12, 10, 32, 24) for i in range(4))
    poses = tuple(pose((-2 + i, 4, 1), -0.3 * i) for i in range(4))
    factors = (0.5, 1, 2, 3)
    result = reproject(source, camera_intrinsics=cameras,
                       world_from_camera=poses, depth_scales=factors)
    y, x = np.indices((24, 32))
    for i, (old, new) in enumerate(zip(source.views, result.views, strict=True)):
        camera_points = (new.pointmap - poses[i][:3, 3]) @ poses[i][:3, :3]
        np.testing.assert_allclose(camera_points[..., 2], old.depth * factors[i], atol=2e-15)
        np.testing.assert_allclose(camera_points[..., 0] / camera_points[..., 2],
                                   (x - cameras[i].cx) / cameras[i].fx, atol=3e-15)
        np.testing.assert_allclose(camera_points[..., 1] / camera_points[..., 2],
                                   (y - cameras[i].cy) / cameras[i].fy, atol=3e-15)
        np.testing.assert_array_equal(new.world_from_camera, poses[i])
        np.testing.assert_array_equal(new.valid_mask, old.valid_mask)
        np.testing.assert_array_equal(new.confidence, old.confidence)
        assert new.image_id == old.image_id
        assert new.intrinsics == cameras[i]
    assert not np.array_equal(result.views[0].pointmap, source.views[0].pointmap)


def test_reprojection_copies_arrays_and_metadata_records_original_calibration():
    source = make_batch()
    saved = deepcopy(source)
    provenance = {"source": {"ids": ["first", "second"]}}
    output = reproject(source, provenance=provenance)
    audit = output.metadata["geometry_refinement"]
    assert output.metadata["metric_scale_verified"] is False
    assert output.metadata["physical_scale_verified"] is False
    assert audit["source_metric_scale_verified"] is True
    assert audit["source_physical_scale_verified"] is True
    assert audit["source_metric_scale_source"] == "synthetic"
    assert audit["reference_depth_or_xyz_fit"] is False
    assert audit["camera_centres_scaled_by_depth_factors"] is False
    for old, new, record in zip(source.views, output.views, audit["views"], strict=True):
        assert record["source_world_from_camera"] == old.world_from_camera
        assert record["source_intrinsics"]["fx"] == old.intrinsics.fx
        for name in ("depth", "pointmap", "confidence", "valid_mask"):
            assert not np.shares_memory(getattr(old, name), getattr(new, name))
        new.depth[0, 0] = -1
        new.pointmap[0, 0] = -1
        new.confidence[0, 0] = 0
        new.valid_mask[0, 0] = False
    output.metadata["model_inputs"]["ids"].reverse()
    audit["provenance"]["source"]["ids"].append("output only")
    assert provenance == {"source": {"ids": ["first", "second"]}}
    assert_unchanged(source, saved)
    json.dumps(audit, allow_nan=False)


def test_reprojection_preserves_unavailable_depth_and_masks_without_creating_geometry():
    source = make_batch(1)
    source.views[0].depth[0, :4] = [0, -1, np.nan, np.inf]
    source.views[0].valid_mask[1, 1] = False
    result = reproject(source, depth_scales=(2,))
    np.testing.assert_array_equal(result.views[0].depth[0, :4], [0, -2, np.nan, np.inf])
    assert np.isnan(result.views[0].pointmap[0, :4]).all()
    assert np.isfinite(result.views[0].pointmap[1, 1]).all()
    assert not result.views[0].valid_mask[1, 1]


@pytest.mark.parametrize("scale", [0, -1, True, "2", np.nan, np.inf])
def test_depth_factors_reject_nonpositive_nonfinite_and_coerced_inputs(scale):
    with pytest.raises(ValueError, match="positive"):
        reproject(make_batch(1), depth_scales=(scale,))


def test_reprojection_rejects_overflow_and_loss_of_positive_depth_to_underflow():
    source = make_batch(1)
    with pytest.raises(ValueError, match="finite"):
        reproject(source, depth_scales=(1e308,))
    source.views[0].depth[:] = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="positive and finite"):
        reproject(source, depth_scales=(0.25,))
    source.views[0].depth[:] = 1e308
    camera = CameraIntrinsics(1e-308, 1, 0, 0, 32, 24)
    with pytest.raises(ValueError, match="finite"):
        reproject(source, camera_intrinsics=(camera,))


@pytest.mark.parametrize("changes", [
    {"length_unit": "unknown"}, {"length_unit": "millimeter"}, {"coordinate_frame": "camera"},
])
def test_all_batch_operations_require_world_metre_contract(changes):
    source = replace(make_batch(), metadata={}, **changes)
    with pytest.raises(ValueError):
        reproject(source)
    with pytest.raises(ValueError):
        hard_pair_poses(source, (np.eye(4), pose((1, 0, 0))))


@pytest.mark.parametrize("field,value", [("depth_frame", "world"),
                                         ("depth_convention", "along_ray")])
def test_reprojection_rejects_wrong_depth_meaning(field, value):
    source = make_batch(1)
    source = replace(source, views=(replace(source.views[0], **{field: value}),))
    with pytest.raises(ValueError, match="camera-Z"):
        reproject(source)


def test_reprojection_rejects_malformed_calibration_and_metadata():
    source = make_batch(1)
    for kwargs in (
        {"camera_intrinsics": ()},
        {"camera_intrinsics": (CameraIntrinsics(3, 3, 1, 1, 2, 2),)},
        {"camera_intrinsics": (replace(source.views[0].intrinsics, distortion=(0.1,)),)},
        {"world_from_camera": (None,)},
        {"world_from_camera": (np.diag([2, 1, 1, 1]),)},
        {"world_from_camera": (np.eye(3),)},
        {"depth_scales": ()}, {"operation": " "},
        {"provenance": {"input": np.nan}},
    ):
        with pytest.raises(ValueError):
            reproject(source, **kwargs)
    source.views[0].confidence[0, 0] = 2
    with pytest.raises(ValueError, match="confidence"):
        reproject(source)


def test_hard_pair_uses_anchor_zero_gauge_and_never_transports_anchor_one_correction():
    source = make_batch()
    anchors = (pose((20, 4, -7), 0.7), pose((21, 6, -7), 0.2))
    result = hard_pair_poses(source, anchors)
    np.testing.assert_array_equal(result[0], np.eye(4))
    np.testing.assert_allclose(result[1], np.linalg.inv(anchors[0]) @ anchors[1], atol=1e-14)
    source_origin_inverse = np.linalg.inv(np.asarray(source.views[0].world_from_camera))
    for i in (2, 3):
        np.testing.assert_allclose(result[i], source_origin_inverse
                                   @ np.asarray(source.views[i].world_from_camera), atol=1e-14)
    changed = hard_pair_poses(source, (anchors[0], pose((-50, 1, 90), -1.2)))
    for i in (0, 2, 3):
        np.testing.assert_array_equal(changed[i], result[i])
    assert not np.allclose(changed[1], result[1])


def test_hard_pair_is_invariant_to_independent_rigid_world_gauges():
    source = make_batch()
    anchors = (pose((2, 4, 6), 0.3), pose((2.4, 3.7, 7), -0.2))
    gauge_source, gauge_measured = pose((-10, 8, 2), 1.1), pose((12, -3, 6), -0.9)
    transformed = replace(source, views=tuple(replace(
        view, world_from_camera=gauge_source @ np.asarray(view.world_from_camera),
    ) for view in source.views))
    expected = hard_pair_poses(source, anchors)
    actual = hard_pair_poses(transformed, tuple(gauge_measured @ p for p in anchors))
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_sparse_factor_uses_original_to_processed_k_and_resolved_sparse_camera_z():
    source, sparse, original, processed = sparse_fixture()
    saved = deepcopy(source)
    sparse_saved = deepcopy(sparse)
    factors, audit = calibrate(source, sparse, original, processed)
    np.testing.assert_allclose(factors, (2, 1.5, 0.75, 3), atol=1e-14)
    assert all(view["status"] == "calibrated" for view in audit["views"])
    assert audit["minimum_support"] == 12
    assert audit["minimum_axis_span_fraction"] == 0.1
    assert audit["physical_scale_verified"] is False
    assert audit["reference_depth_or_xyz_fit"] is False
    for i, view in enumerate(audit["views"]):
        assert view["support_count"] == 12
        assert view["bbox"]["axis_span_fraction"] == pytest.approx([19 / 32, 15 / 24])
        assert [v["point_index"] for v in view["supports"]] == list(range(12 * i, 12 * (i + 1)))
        assert view["statistics"]["log_ratio_standard_deviation"] < 1e-14
        support = view["supports"][0]
        assert support["original_pixel"] == [8.5, 8]
        assert support["processed_pixel"] == [2.25, 2.5]
        assert support["predicted_depth_m"] == pytest.approx(2.0725)
        assert support["triangulated_camera_z_m"] == pytest.approx(factors[i] * 2.0725)
        assert support["bilinear_weights"] == [0.375, 0.125, 0.375, 0.125]
    # Predicted fallback poses have a wholly different origin/rotation from the
    # sparse ones; the recovered scales would be wrong if those poses leaked in.
    assert_unchanged(source, saved)
    np.testing.assert_array_equal(sparse["points_world"], sparse_saved["points_world"])
    for before, after in zip(sparse_saved["observations"], sparse["observations"], strict=True):
        np.testing.assert_array_equal(before["pixels"], after["pixels"])
        np.testing.assert_array_equal(before["point_indices"], after["point_indices"])
    audit["sparse_geometry_audit"]["measurement_source"] = "changed output only"
    assert sparse["audit"] == sparse_saved["audit"]
    json.dumps(audit, allow_nan=False)


def test_sparse_calibration_uses_robust_log_median_without_clipping():
    source, sparse, original, processed = sparse_fixture(1, factors=(2,))
    # Five extreme but finite triangulated supports leave seven unchanged.
    sparse["points_world"][:5] *= 1000
    factors, audit = calibrate(source, sparse, original, processed)
    assert factors == pytest.approx((2,))
    assert audit["views"][0]["statistics"]["maximum_ratio"] == pytest.approx(2000)
    assert audit["views"][0]["statistics"]["log_ratio_standard_deviation"] > 3
    # Even-count median is a geometric midpoint, not an arithmetic ratio median.
    sparse["points_world"][:5] /= 1000
    sparse["points_world"][:6] *= 4
    factors, audit = calibrate(source, sparse, original, processed)
    assert factors == pytest.approx((4,))
    assert audit["views"][0]["statistics"]["median_ratio"] == pytest.approx(5)


def test_missing_pose_and_insufficient_support_are_explicit_unchanged_results():
    source, sparse, original, processed = sparse_fixture()
    sparse["camera_poses"][2] = None
    sparse["observations"][1]["pixels"] = sparse["observations"][1]["pixels"][:11]
    sparse["observations"][1]["point_indices"] = sparse["observations"][1]["point_indices"][:11]
    sparse["observations"][3]["pixels"] = np.empty((0, 2))
    sparse["observations"][3]["point_indices"] = np.empty(0, dtype=np.int64)
    factors, audit = calibrate(source, sparse, original, processed)
    assert factors == pytest.approx((2, 1, 1, 1))
    assert [v["status"] for v in audit["views"]] == [
        "calibrated", "unchanged_insufficient_support", "unchanged_pose_unavailable",
        "unchanged_insufficient_support",
    ]
    assert audit["views"][2]["support_count"] == 0
    assert all(v["reason"] == "sparse_pose_unavailable"
               for v in audit["views"][2]["rejected_supports"])
    assert audit["views"][3]["statistics"] is None


@pytest.mark.parametrize("axis", [0, 1])
def test_sparse_support_requires_spread_along_each_axis(axis):
    source, sparse, original, processed = sparse_fixture(1, factors=(2,))
    sparse["observations"][0]["pixels"][:, axis] = 20
    factors, audit = calibrate(source, sparse, original, processed)
    assert factors == (1,)
    assert audit["views"][0]["status"] == "unchanged_insufficient_coverage"
    assert audit["views"][0]["support_count"] == 12


def test_bilinear_sampling_checks_all_four_corners_even_when_weight_is_zero():
    source, sparse, original, processed = sparse_fixture(1, factors=(2,))
    # This maps exactly to (2, 2); its (3, 3) corner has zero weight but is required.
    sparse["observations"][0]["pixels"][0] = [8, 7]
    source.views[0].valid_mask[3, 3] = False
    factors, audit = calibrate(source, sparse, original, processed)
    assert factors == (1,)
    assert audit["views"][0]["support_count"] == 11
    assert audit["views"][0]["rejected_supports"][0]["reason"] == "invalid_bilinear_corner"


@pytest.mark.parametrize("bad_depth", [0, -1, np.nan, np.inf])
def test_sparse_sampling_rejects_nonpositive_or_unavailable_corner(bad_depth):
    source, sparse, original, processed = sparse_fixture(1, factors=(2,))
    source.views[0].depth[2, 2] = bad_depth
    factors, audit = calibrate(source, sparse, original, processed)
    assert factors == (1,)
    assert audit["views"][0]["support_count"] == 11


def test_sparse_sampling_logs_boundary_and_behind_camera_rejections():
    source, sparse, original, processed = sparse_fixture(1, factors=(2,))
    sparse["observations"][0]["pixels"][0] = [66, 8]  # processed x=31: no right corner
    sparse["observations"][0]["pixels"][1] = [-1, 8]
    sparse["points_world"][2, 2] = -1
    factors, audit = calibrate(source, sparse, original, processed)
    assert factors == (1,)
    assert [v["reason"] for v in audit["views"][0]["rejected_supports"]] == [
        "outside_complete_bilinear_footprint", "outside_original_image",
        "nonpositive_triangulated_camera_z",
    ]


def test_sparse_geometry_ignores_global_rigid_gauge_and_does_not_modify_geometry():
    source, sparse, original, processed = sparse_fixture()
    expected, _ = calibrate(source, sparse, original, processed)
    gauge = pose((3, -7, 9), 0.8)
    sparse["points_world"] = sparse["points_world"] @ gauge[:3, :3].T + gauge[:3, 3]
    sparse["camera_poses"] = [gauge @ p for p in sparse["camera_poses"]]
    actual, _ = calibrate(source, sparse, original, processed)
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_declared_sparse_inputs_bind_prediction_identity_order_and_original_k():
    source, sparse, original, processed = sparse_fixture()
    sparse["audit"]["inputs"] = {
        "images": [{"image_id": view.image_id} for view in source.views],
        "camera_intrinsics": [asdict(camera) for camera in original],
    }
    factors, audit = calibrate(source, sparse, original, processed)
    np.testing.assert_allclose(factors, (2, 1.5, 0.75, 3), atol=1e-14)
    assert audit["sparse_input_binding"]["declarations_present"] is True
    assert audit["sparse_input_binding"]["verified"] is True
    sparse["audit"].pop("inputs")
    _, audit = calibrate(source, sparse, original, processed)
    assert audit["sparse_input_binding"]["verified"] is False


@pytest.mark.parametrize("mutation", ["swap_images", "image_count", "changed_k", "k_count"])
def test_declared_sparse_binding_mismatch_fails_instead_of_silently_calibrating(mutation):
    source, sparse, original, processed = sparse_fixture()
    inputs = {
        "images": [{"image_id": view.image_id} for view in source.views],
        "camera_intrinsics": [asdict(camera) for camera in original],
    }
    sparse["audit"]["inputs"] = inputs
    if mutation == "swap_images":
        inputs["images"][1], inputs["images"][2] = inputs["images"][2], inputs["images"][1]
    elif mutation == "image_count":
        inputs["images"].pop()
    elif mutation == "changed_k":
        inputs["camera_intrinsics"][2]["cx"] += 1
    else:
        inputs["camera_intrinsics"].pop()
    with pytest.raises(ValueError, match="declared sparse"):
        calibrate(source, sparse, original, processed)


@pytest.mark.parametrize("mutation", ["duplicate", "negative", "out_of_range", "float_index",
                                     "nan_point", "nan_pixel", "pose_scale", "wrong_unit"])
def test_sparse_schema_rejects_malformed_or_nonfinite_geometry(mutation):
    source, sparse, original, processed = sparse_fixture(1, factors=(2,))
    if mutation == "duplicate":
        sparse["observations"][0]["point_indices"][1] = 0
    elif mutation == "negative":
        sparse["observations"][0]["point_indices"][1] = -1
    elif mutation == "out_of_range":
        sparse["observations"][0]["point_indices"][1] = 100
    elif mutation == "float_index":
        sparse["observations"][0]["point_indices"] = np.arange(12, dtype=float)
    elif mutation == "nan_point":
        sparse["points_world"][0, 0] = np.nan
    elif mutation == "nan_pixel":
        sparse["observations"][0]["pixels"][0, 0] = np.nan
    elif mutation == "pose_scale":
        sparse["camera_poses"][0][0, 0] = 2
    else:
        sparse["audit"]["length_unit"] = "millimeter"
    with pytest.raises(ValueError):
        calibrate(source, sparse, original, processed)


def test_sparse_depth_ratio_overflow_or_underflow_fails_without_clamping():
    source, sparse, original, processed = sparse_fixture(1, factors=(2,))
    source.views[0].depth[:] = 1e-308
    sparse["points_world"][:, 2] = 1e308
    with pytest.raises(ValueError, match="ratio"):
        calibrate(source, sparse, original, processed)
    source.views[0].depth[:] = 1e308
    sparse["points_world"][:, 2] = 1e-308
    with pytest.raises(ValueError, match="ratio"):
        calibrate(source, sparse, original, processed)


def test_module_import_has_no_numpy_or_evaluator_dependency():
    code = (
        "import sys; import printforge.foundation_models.geometry_refinement; "
        "assert 'numpy' not in sys.modules; "
        "assert not any(k.startswith('printforge.evaluation') for k in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
