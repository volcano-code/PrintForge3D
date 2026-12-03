import json
from dataclasses import asdict, replace
from math import hypot

import pytest

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    CoordinateFrame,
    DepthConvention,
    LengthUnit,
    ReconstructionBatch,
    ViewPrediction,
)
from printforge.foundation_models.fusion_bridge import (
    integrate_reconstruction_batch,
    prepare_fusion_batch,
)
from printforge.fusion.depth_integration import integrate_depth_frame
from printforge.fusion.weighted_tsdf import TSDFObservation, VoxelGrid, WeightedTSDF

IDENTITY = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


def view(image_id="frame", depth=None, **kwargs):
    depth = ((1.0,) * 3,) * 3 if depth is None else depth
    height, width = len(depth), len(depth[0])
    defaults = {
        "intrinsics": CameraIntrinsics(6, 6, 1, 1, width, height),
        "world_from_camera": IDENTITY,
    }
    return ViewPrediction(image_id, width, height, depth, **(defaults | kwargs))


def batch(*views, unit=LengthUnit.METER, metadata=None, **kwargs):
    return ReconstructionBatch(
        backend="test-observation",
        coordinate_frame=kwargs.pop("coordinate_frame", CoordinateFrame.WORLD),
        length_unit=unit,
        views=views or (view(),),
        metadata={} if metadata is None else metadata,
        **kwargs,
    )


def volume():
    return WeightedTSDF(.12, grid=VoxelGrid(.1))


def test_millimetres_convert_depth_and_translation_without_verifying_scale():
    source_pose = ((1, 0, 0, 200), (0, 1, 0, -50), (0, 0, 1, 1250), (0, 0, 0, 1))
    metadata = {"source": "model", "metric_scale_verified": False}
    source = batch(view(depth=[[1000.0] * 3 for _ in range(3)],
                        world_from_camera=source_pose),
                   unit=LengthUnit.MILLIMETER, metadata=metadata)
    result = prepare_fusion_batch(source)
    assert result.length_unit is LengthUnit.METER
    assert result.views[0].depth == ((1.0,) * 3,) * 3
    assert tuple(row[3] for row in result.views[0].world_from_camera) == (.2, -.05, 1.25, 1)
    assert result.metadata["metric_scale_verified"] is False
    assert result.metadata["fusion_preparation"]["unit_scale_to_metre"] == .001
    assert source.views[0].depth[0][0] == 1000.0
    assert source.views[0].world_from_camera[0][3] == 200
    assert source.metadata == metadata == {"source": "model", "metric_scale_verified": False}


def test_along_ray_conversion_precedes_range_limit_and_uses_integer_pixels():
    camera = CameraIntrinsics(1, 1, 0, 0, 3, 2)
    source = batch(view(depth=((2.0, 2.0, 2.0), (2.0, 2.0, 2.0)),
                        intrinsics=camera, depth_convention=DepthConvention.ALONG_RAY))
    result = prepare_fusion_batch(source, max_depth_m=1.5).views[0]
    assert result.depth_convention is DepthConvention.CAMERA_Z
    assert result.depth[0][0] == 0.0  # 2 m camera-Z is over the explicit range limit.
    assert result.valid_mask[0][0] is False
    assert result.depth[0][1] == pytest.approx(2 / hypot(1, 1, 0))
    assert result.depth[1][2] == pytest.approx(2 / hypot(1, 2, 1))


def test_stride_samples_existing_pixels_and_preserves_their_projective_rays():
    depths = tuple(tuple(1 + .01 * (u + 5 * v) for u in range(5)) for v in range(4))
    camera = CameraIntrinsics(4, 8, 2.25, 1.75, 5, 4)
    source = batch(view(depth=depths, intrinsics=camera))
    result = prepare_fusion_batch(source, stride=2).views[0]
    assert (result.width, result.height) == (3, 2)
    assert result.depth == (depths[0][::2], depths[2][::2])
    assert result.intrinsics == CameraIntrinsics(2, 4, 1.125, .875, 3, 2)
    for v in range(result.height):
        for u in range(result.width):
            assert (u - result.intrinsics.cx) / result.intrinsics.fx == pytest.approx(
                (2 * u - camera.cx) / camera.fx
            )
            assert (v - result.intrinsics.cy) / result.intrinsics.fy == pytest.approx(
                (2 * v - camera.cy) / camera.fy
            )


@pytest.mark.parametrize("unit", [LengthUnit.UNKNOWN])
def test_unknown_units_cannot_enter_fusion(unit):
    with pytest.raises(ValueError, match="explicit metre"):
        prepare_fusion_batch(batch(unit=unit))


@pytest.mark.parametrize("missing", ["intrinsics", "world_from_camera"])
def test_every_view_requires_a_camera_and_pose(missing):
    with pytest.raises(ValueError, match="intrinsics and world_from_camera"):
        prepare_fusion_batch(batch(view(**{missing: None})))


@pytest.mark.parametrize("field,value,message", [
    ("depth_frame", CoordinateFrame.WORLD, "camera-frame"),
    ("intrinsics", CameraIntrinsics(6, 6, 1, 1, 3, 3, distortion=(.1,)), "undistorted"),
    ("intrinsics", CameraIntrinsics(6, 6, 1, 1, 3, 3, model="FISHEYE"), "PINHOLE"),
])
def test_unsupported_camera_contracts_fail_closed(field, value, message):
    with pytest.raises(ValueError, match=message):
        prepare_fusion_batch(batch(view(**{field: value})))


def test_batch_requires_shared_world_coordinates():
    with pytest.raises(ValueError, match="world-coordinate"):
        prepare_fusion_batch(batch(coordinate_frame=CoordinateFrame.CAMERA))


@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf"), -.01, 1.01])
def test_confidence_is_checked_even_when_masked_and_removed_by_stride(bad_weight):
    confidence = [[.5] * 3 for _ in range(3)]
    confidence[1][1] = bad_weight
    source = batch(view(confidence=confidence, valid_mask=((False,) * 3,) * 3))
    with pytest.raises(ValueError, match="confidence must be finite and in"):
        prepare_fusion_batch(source, stride=2)


@pytest.mark.parametrize("bad_mask", [float("nan"), float("inf"), -.1, 2])
def test_mask_must_be_boolean_or_zero_one(bad_mask):
    mask = [[True] * 3 for _ in range(3)]
    mask[1][1] = bad_mask
    with pytest.raises(ValueError, match="valid_mask"):
        prepare_fusion_batch(batch(view(valid_mask=mask)), stride=2)


@pytest.mark.parametrize("stride", [False, 0, -1, 1.5])
def test_invalid_stride_is_rejected(stride):
    with pytest.raises(ValueError, match="stride must be a positive integer"):
        prepare_fusion_batch(batch(), stride=stride)


@pytest.mark.parametrize("limit", [True, 0, -1, float("nan"), float("inf")])
def test_range_limit_is_finite_positive_and_explicit(limit):
    with pytest.raises(ValueError, match="max_depth_m must be finite and positive"):
        prepare_fusion_batch(batch(), max_depth_m=limit)


def test_invalid_numeric_depths_become_missing_and_audit_is_json_compatible():
    source = batch(view(depth=((0, -1, float("nan")), (float("inf"), 6.0, 2.0))))
    result = prepare_fusion_batch(source)
    assert result.views[0].depth == ((0.0, 0.0, 0.0), (0.0, 0.0, 2.0))
    assert result.views[0].valid_mask == ((False, False, False), (False, False, True))
    audit = result.metadata["fusion_preparation"]["views"][0]
    assert audit["valid_pixels"] == 1
    assert audit["invalid_depth_samples"] == 4
    assert audit["depth_limit_samples"] == 1
    json.dumps(result.metadata, allow_nan=False)


def test_uniform_fusion_matches_manual_metric_depth_integration_and_ignores_confidence():
    source = batch(view(confidence=((0.0,) * 3,) * 3), metadata={"metric_scale_verified": True})
    fused, manual = volume(), volume()
    result = integrate_reconstruction_batch(fused, source)
    observations = integrate_depth_frame(manual, source.views[0].depth,
                                         source.views[0].intrinsics, IDENTITY)
    assert observations > 0
    assert fused.items() == manual.items()
    assert result.observation_counts == (observations,)
    assert result.valid_pixel_counts == (9,)
    assert result.metric_scale_verified is True
    assert result.evidence_counts == ()
    json.dumps(asdict(result), allow_nan=False)


@pytest.mark.parametrize("method", ["legacy", "consensus"])
def test_reliability_modes_use_bounded_base_weights_and_report_evidence(method):
    source = batch(view("first", confidence=((.25,) * 3,) * 3),
                   view("second", confidence=((.25,) * 3,) * 3))
    fused = volume()
    report = integrate_reconstruction_batch(fused, source, method=method)
    assert report.observation_counts[0] > 0
    assert report.observation_counts[0] == report.observation_counts[1]
    assert report.evidence_counts == ((9, 0, 0, 0), (9, 0, 0, 0))
    assert all(value.weight == .5 for _, value in fused.items())
    json.dumps(asdict(report), allow_nan=False)


@pytest.mark.parametrize("method", ["uniform", "legacy", "consensus"])
def test_later_frame_work_limit_rolls_back_every_frame(method):
    first = view("small")
    second = view("enormous", intrinsics=CameraIntrinsics(.01, .01, 1, 1, 3, 3))
    check = volume()
    assert integrate_reconstruction_batch(check, batch(first), max_voxels=500).observed_voxels > 0
    fused = volume()
    fused.integrate([TSDFObservation((10, 20, 30), .04, .7)])
    original = fused.items()
    with pytest.raises(ValueError, match="max_voxels"):
        integrate_reconstruction_batch(fused, batch(first, second), method=method, max_voxels=500)
    assert fused.items() == original


@pytest.mark.parametrize("method", ["uniform", "legacy", "consensus"])
def test_malformed_later_view_cannot_mutate_volume(method):
    source = batch(view("first"), view("missing-pose", world_from_camera=None))
    fused = volume()
    with pytest.raises(ValueError, match="world_from_camera"):
        integrate_reconstruction_batch(fused, source, method=method)
    assert len(fused) == 0


def test_unbound_volume_and_unknown_method_are_rejected():
    with pytest.raises(ValueError, match="grid-bound"):
        integrate_reconstruction_batch(WeightedTSDF(.1), batch())
    with pytest.raises(ValueError, match="method must be"):
        integrate_reconstruction_batch(volume(), batch(), method="unrecorded-policy")


def test_explicit_empty_roi_is_valid_and_does_not_create_observations():
    fused = volume()
    result = integrate_reconstruction_batch(fused, batch(), voxel_bounds=((0, 0, 0), (0, 0, 0)))
    assert result.observation_counts == (0,)
    assert result.observed_voxels == 0


def test_source_pointmap_is_not_consumed_or_mislabelled_as_fused_geometry():
    original = view(pointmap=(((1, 2, 3),) * 3,) * 3)
    result = prepare_fusion_batch(batch(original))
    assert result.views[0].pointmap is None
    assert result.metadata["fusion_preparation"]["pointmap_consumed"] is False
    assert original.pointmap[0][0] == (1, 2, 3)
    assert replace(original, pointmap=None).depth == result.views[0].depth
