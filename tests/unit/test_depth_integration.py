from dataclasses import replace

import pytest

from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.fusion import TSDFObservation, VoxelGrid, WeightedTSDF, integrate_depth_frame

IDENTITY = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
K = CameraIntrinsics(4, 4, 1.5, 1.5, 4, 4)
BOUNDS = ((-2, -2, 8), (2, 2, 12))


def image(value, size=4):
    return [[value for _ in range(size)] for _ in range(size)]


def volume():
    return WeightedTSDF(truncation=0.2, grid=VoxelGrid(0.1))


def test_plane_distance_is_evaluated_at_each_voxel_center_once():
    result = volume()
    count = integrate_depth_frame(result, image(1.0), K, IDENTITY, voxel_bounds=BOUNDS)
    assert count == len(result) == 64
    for index, value in result.items():
        assert value.signed_distance == pytest.approx(1 - result.grid.center(index)[2])
        assert value.weight == 1.0
    assert result.get((0, 0, 9)).signed_distance == pytest.approx(0.05)
    assert result.get((0, 0, 10)).signed_distance == pytest.approx(-0.05)


def test_equivalent_higher_resolution_image_does_not_inflate_confidence():
    low, high = volume(), volume()
    integrate_depth_frame(low, image(1.0), K, IDENTITY, voxel_bounds=BOUNDS)
    integrate_depth_frame(
        high, image(1.0, 8), CameraIntrinsics(8, 8, 3.5, 3.5, 8, 8),
        IDENTITY, voxel_bounds=BOUNDS,
    )
    assert low.items() == high.items()


def test_translated_camera_observes_same_world_plane():
    result = volume()
    integrate_depth_frame(result, image(1.0), K, IDENTITY, voxel_bounds=BOUNDS)
    pose = ((0, -1, 0, 0.1), (1, 0, 0, 0.1), (0, 0, 1, 0.2), (0, 0, 0, 1))
    integrate_depth_frame(result, image(0.8), K, pose, voxel_bounds=BOUNDS)
    for index, value in result.items():
        assert value.weight == 2.0
        assert value.signed_distance == pytest.approx(1 - result.grid.center(index)[2])


def test_rotated_camera_projects_world_x_plane_with_correct_sign():
    result = volume()
    pose = ((0, 0, 1, 0), (0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 0, 1))
    count = integrate_depth_frame(
        result, image(1.0), K, pose, voxel_bounds=((8, -2, -2), (12, 2, 2)),
    )
    assert count == 64
    for index, value in result.items():
        assert value.signed_distance == pytest.approx(1 - result.grid.center(index)[0])


@pytest.mark.parametrize("filter_kind", ["mask", "confidence"])
def test_mask_or_zero_confidence_leaves_projected_voxels_unknown(filter_kind):
    result = volume()
    filtering = image(True if filter_kind == "mask" else 1.0)
    filtering[2][2] = False if filter_kind == "mask" else 0.0
    kwargs = {"valid_mask" if filter_kind == "mask" else "confidence": filtering}
    integrate_depth_frame(result, image(1.0), K, IDENTITY, voxel_bounds=BOUNDS, **kwargs)
    assert result.get((0, 0, 9)) is None
    assert result.get((-1, -1, 9)).weight == 1.0


def test_confidence_affects_fused_distance_without_duplicate_pixel_updates():
    result = volume()
    integrate_depth_frame(result, image(1.0), K, IDENTITY, voxel_bounds=BOUNDS)
    integrate_depth_frame(
        result, image(1.1), K, IDENTITY, voxel_bounds=BOUNDS, confidence=image(3.0),
    )
    value = result.get((0, 0, 9))
    assert value.weight == 4.0
    assert value.signed_distance == pytest.approx((0.05 + 3 * 0.15) / 4)


def test_truncation_and_occlusion_do_not_create_free_space_observations():
    result = volume()
    integrate_depth_frame(
        result, image(1.0), K, IDENTITY, voxel_bounds=((-2, -2, 1), (2, 2, 20)),
    )
    assert result.get((0, 0, 1)) is None
    assert result.get((0, 0, 13)) is None
    assert all(abs(value.signed_distance) <= 0.2 for _, value in result.items())


def test_automatic_pixel_footprint_bounds_cover_the_explicit_roi():
    explicit, automatic = volume(), volume()
    integrate_depth_frame(explicit, image(1.0), K, IDENTITY, voxel_bounds=BOUNDS)
    integrate_depth_frame(automatic, image(1.0), K, IDENTITY)
    for index, value in explicit.items():
        assert automatic.get(index) == value
    assert all(value.weight == 1 for _, value in automatic.items())


def test_invalid_depths_are_unknown_and_never_fused():
    result = volume()
    depths = [[0, -1, float("nan"), float("inf")]] * 4
    assert integrate_depth_frame(result, depths, K, IDENTITY) == 0
    assert len(result) == 0


def test_empty_roi_does_not_allocate_its_other_dimensions():
    result = volume()
    count = integrate_depth_frame(
        result, image(1.0), K, IDENTITY,
        voxel_bounds=((0, 0, 0), (10**12, 0, 1)),
    )
    assert count == 0
    assert len(result) == 0


def test_invalid_frame_is_atomic():
    result = volume()
    result.integrate([TSDFObservation((0, 0, 9), 0.1, 2.0)])
    previous = result.items()
    bad = image(1.0)
    bad[-1][-1] = float("nan")
    with pytest.raises(ValueError, match="confidence"):
        integrate_depth_frame(result, image(1.0), K, IDENTITY, confidence=bad)
    assert result.items() == previous
    assert result.grid == VoxelGrid(0.1)


@pytest.mark.parametrize("kwargs, match", [
    ({"voxel_size": 0.2}, "grid"),
    ({"origin": (1, 0, 0)}, "grid"),
    ({"truncation": 0.1}, "truncation"),
    ({"max_voxels": 1}, "max_voxels"),
    ({"voxel_bounds": ((0, 0, 0), (-1, 1, 1))}, "upper"),
])
def test_mismatched_grid_or_unbounded_work_rejected_before_mutation(kwargs, match):
    result = volume()
    with pytest.raises(ValueError, match=match):
        integrate_depth_frame(result, image(1.0), K, IDENTITY, **kwargs)
    assert len(result) == 0


def test_unbound_volume_binds_grid_once_after_validation():
    result = WeightedTSDF(truncation=0.2)
    integrate_depth_frame(result, image(1.0), K, IDENTITY, voxel_size=0.1)
    assert result.grid == VoxelGrid(0.1)
    assert len(result) > 0


def test_non_pinhole_or_distorted_input_is_rejected():
    for intrinsics in (replace(K, model="OPENCV"), replace(K, distortion=(0.1,))):
        with pytest.raises(ValueError, match="undistorted"):
            integrate_depth_frame(volume(), image(1.0), intrinsics, IDENTITY)


def test_invalid_camera_transform_and_dimensions_are_rejected():
    with pytest.raises(ValueError, match="homogeneous"):
        integrate_depth_frame(
            volume(), image(1.0), K,
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 1)),
        )
    with pytest.raises(ValueError, match="width"):
        integrate_depth_frame(volume(), [[1.0]] * 4, K, IDENTITY)
