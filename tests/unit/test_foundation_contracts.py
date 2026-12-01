import pytest

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    CoordinateFrame,
    DepthConvention,
    LengthUnit,
    ReconstructionBatch,
    ViewPrediction,
    validate_world_from_camera,
)


def make_view(image_id="view-001"):
    return ViewPrediction(
        image_id=image_id,
        width=2,
        height=2,
        depth=[[1.0, 1.0], [1.0, 1.0]],
        confidence=[[0.9, 0.8], [0.7, 0.6]],
        pointmap=[
            [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
            [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        ],
        intrinsics=CameraIntrinsics(100.0, 100.0, 1.0, 1.0, 2, 2),
    )


def test_valid_reconstruction_batch():
    batch = ReconstructionBatch(
        backend="test-backend",
        coordinate_frame=CoordinateFrame.CAMERA,
        length_unit=LengthUnit.METER,
        views=(make_view(),),
    )
    assert batch.backend == "test-backend"
    assert batch.views[0].pointmap is not None


def test_depth_shape_must_match_image_dimensions():
    with pytest.raises(ValueError, match="depth must have shape"):
        ViewPrediction("view", 2, 2, depth=[[1.0, 1.0]])


def test_confidence_shape_must_match_depth():
    with pytest.raises(ValueError, match="confidence must have shape"):
        ViewPrediction(
            "view",
            2,
            2,
            depth=[[1.0, 1.0], [1.0, 1.0]],
            confidence=[[0.5]],
        )


def test_pointmap_must_have_xyz_channels():
    with pytest.raises(ValueError, match="pointmap must have shape"):
        ViewPrediction(
            "view",
            2,
            2,
            depth=[[1.0, 1.0], [1.0, 1.0]],
            pointmap=[[1.0, 2.0], [3.0, 4.0]],
        )


def test_image_ids_must_be_unique():
    with pytest.raises(ValueError, match="unique"):
        ReconstructionBatch(
            backend="test",
            coordinate_frame=CoordinateFrame.WORLD,
            length_unit=LengthUnit.METER,
            views=(make_view("same"), make_view("same")),
        )


def test_unknown_units_cannot_claim_metric_scale():
    with pytest.raises(ValueError, match="unknown units"):
        ReconstructionBatch(
            backend="test",
            coordinate_frame=CoordinateFrame.WORLD,
            length_unit=LengthUnit.UNKNOWN,
            views=(make_view(),),
            metadata={"metric_scale_verified": True},
        )


@pytest.mark.parametrize("field", ["fx", "fy", "cx", "cy"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_intrinsics_reject_non_finite_calibration(field, value):
    arguments = dict(fx=100, fy=100, cx=1, cy=1, width=2, height=2)
    arguments[field] = value
    with pytest.raises(ValueError, match="finite"):
        CameraIntrinsics(**arguments)


@pytest.mark.parametrize("dimension", [True, 1.5, 2.0, 0, -1])
def test_intrinsics_and_views_require_positive_integral_dimensions(dimension):
    with pytest.raises(ValueError, match="positive integer"):
        CameraIntrinsics(100, 100, 0, 0, dimension, 1)
    with pytest.raises(ValueError, match="positive integer"):
        ViewPrediction("view", 1, dimension, [[1]])


def test_distortion_coefficients_must_be_finite():
    with pytest.raises(ValueError, match="distortion coefficients"):
        CameraIntrinsics(100, 100, 0, 0, 1, 1, distortion=(0, float("nan")))


def test_enum_strings_are_normalized_for_serialized_predictions():
    view = ViewPrediction(
        "view", 1, 1, [[1]], depth_frame="camera", pointmap_frame="world",
        depth_convention="camera_z",
    )
    batch = ReconstructionBatch("test", "world", "meter", (view,))
    assert view.depth_frame is CoordinateFrame.CAMERA
    assert view.pointmap_frame is CoordinateFrame.WORLD
    assert view.depth_convention is DepthConvention.CAMERA_Z
    assert batch.coordinate_frame is CoordinateFrame.WORLD
    assert batch.length_unit is LengthUnit.METER


def test_unknown_unit_string_cannot_bypass_metric_scale_validation():
    with pytest.raises(ValueError, match="unknown units"):
        ReconstructionBatch(
            "test", "world", "unknown", (make_view(),),
            {"metric_scale_verified": True},
        )


@pytest.mark.parametrize("verified", ["true", "false", 1, None])
def test_metric_scale_flag_must_be_a_boolean(verified):
    with pytest.raises(ValueError, match="boolean"):
        ReconstructionBatch(
            "test", "world", "meter", (make_view(),),
            {"metric_scale_verified": verified},
        )


def test_unrecognized_coordinate_conventions_are_rejected():
    with pytest.raises(ValueError):
        ViewPrediction("view", 1, 1, [[1]], depth_convention="depth")
    with pytest.raises(ValueError):
        ReconstructionBatch("test", "arbitrary", "meter", (make_view(),))


def test_rigid_pose_accepts_rotation_translation_and_copies_mutable_input():
    matrix = [[0, -1, 0, 2], [1, 0, 0, -3], [0, 0, 1, 4], [0, 0, 0, 1]]
    view = ViewPrediction("view", 1, 1, [[1]], world_from_camera=matrix)
    expected = ((0., -1., 0., 2.), (1., 0., 0., -3.),
                (0., 0., 1., 4.), (0., 0., 0., 1.))
    assert view.world_from_camera == expected
    assert validate_world_from_camera(matrix) == expected
    matrix[0][3] = 99
    assert view.world_from_camera == expected


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (((1, 0, 0), (0, 1, 0), (0, 0, 1)), "4x4"),
        (((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 1)), "homogeneous"),
        (((2, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), "orthonormal"),
        (((1, .2, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), "orthonormal"),
        (((-1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), "reflection"),
        (((1, 0, 0, float("nan")), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), "finite"),
    ],
)
def test_non_rigid_or_malformed_pose_is_rejected(matrix, message):
    with pytest.raises(ValueError, match=message):
        validate_world_from_camera(matrix)
    with pytest.raises(ValueError, match=message):
        ViewPrediction("view", 1, 1, [[1]], world_from_camera=matrix)
