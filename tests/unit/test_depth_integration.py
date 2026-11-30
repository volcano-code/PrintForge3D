import pytest

from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.fusion.depth_integration import integrate_depth_frame
from printforge.fusion.weighted_tsdf import WeightedTSDF


def test_single_pixel_depth_integrates_surface_band_in_world_frame():
    volume = WeightedTSDF(truncation=0.1)
    intrinsics = CameraIntrinsics(100.0, 100.0, 0.0, 0.0, 1, 1)
    count = integrate_depth_frame(
        volume,
        [[1.0]],
        intrinsics,
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        voxel_size=0.05,
        truncation=0.1,
    )
    assert count > 0
    assert len(volume) > 0
    assert any(abs(value.signed_distance) < 1e-9 for _, value in volume.items())


def test_confidence_and_mask_filter_depth_samples():
    volume = WeightedTSDF(truncation=0.1)
    intrinsics = CameraIntrinsics(100.0, 100.0, 0.0, 0.0, 2, 1)
    count = integrate_depth_frame(
        volume,
        [[1.0, 1.0]],
        intrinsics,
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        voxel_size=0.05,
        truncation=0.1,
        confidence=[[1.0, 0.0]],
        valid_mask=[[True, True]],
    )
    assert count > 0
    assert len(volume) > 0


def test_invalid_camera_transform_is_rejected():
    volume = WeightedTSDF()
    intrinsics = CameraIntrinsics(100.0, 100.0, 0.0, 0.0, 1, 1)
    with pytest.raises(ValueError, match="homogeneous"):
        integrate_depth_frame(
            volume,
            [[1.0]],
            intrinsics,
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 1)),
            voxel_size=0.05,
            truncation=0.1,
        )


def test_depth_dimensions_must_match_intrinsics():
    volume = WeightedTSDF()
    intrinsics = CameraIntrinsics(100.0, 100.0, 0.0, 0.0, 2, 1)
    with pytest.raises(ValueError, match="width"):
        integrate_depth_frame(
            volume,
            [[1.0]],
            intrinsics,
            ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
            voxel_size=0.05,
            truncation=0.1,
        )


def test_ray_sampling_does_not_duplicate_truncation_endpoint():
    volume = WeightedTSDF(truncation=0.1)
    intrinsics = CameraIntrinsics(100.0, 100.0, 0.0, 0.0, 1, 1)
    count = integrate_depth_frame(
        volume,
        [[1.0]],
        intrinsics,
        ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        voxel_size=0.05,
        truncation=0.1,
    )
    assert count == 5
