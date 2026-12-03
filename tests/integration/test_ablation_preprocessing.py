"""Exercise the pinned upstream preprocessing without loading model weights.

Core-only environments skip these tests. The real-model CI jobs explicitly
import the installed upstream runtime before running this integration suite.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from printforge.evaluation.model_ablation import _aligned_sensor_view
from printforge.evaluation.model_smoke import depth_diagnostics
from printforge.foundation_models.contracts import CameraIntrinsics, ViewPrediction
from printforge.foundation_models.mapanything_adapter import _calibrated_inputs

RESOLUTIONS = (
    pytest.param(
        224, 168, 224, 168, 0,
        (187.3900146484375, 188.7200164794922, 111.71000671386719, 86.33500671386719),
        id="reduced-224x168",
    ),
    pytest.param(
        518, 392, 522, 392, 2,
        (437.24334716796875, 440.3466796875, 258.989990234375, 202.11500549316406),
        id="recommended-518x392",
    ),
)


@pytest.fixture(scope="module")
def upstream():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    image = pytest.importorskip("PIL.Image")
    image_utils = pytest.importorskip("mapanything.utils.image")
    return SimpleNamespace(torch=torch, np=np, image=image, image_utils=image_utils)


@pytest.fixture
def sensor_fixture(tmp_path, upstream):
    """Use abrupt depth boundaries and pixel-dependent values, all in range."""
    np = upstream.np
    y, x = np.indices((480, 640))
    raw_ids = y * 640 + x
    rgb = np.stack((x % 256, y % 256, (x >= 319) * 255), axis=-1).astype(np.uint8)
    depth = 1.0 + 2.0 * (x >= 319) + 0.5 * (y >= 241) + (raw_ids % 17) / 64.0
    path = tmp_path / "step.png"
    upstream.image.fromarray(rgb).save(path)
    camera = CameraIntrinsics(535.4, 539.2, 320.1, 247.6, 640, 480)
    reference = ViewPrediction("step", 640, 480, depth, intrinsics=camera)
    return path, reference


def _prediction(np, width, height):
    return ViewPrediction("step", width, height, np.zeros((height, width)))


@pytest.mark.parametrize("known_intrinsics", (False, True), ids=("rgb", "known-k"))
@pytest.mark.parametrize("width,height,resized_width,resized_height,left,expected_k", RESOLUTIONS)
def test_sensor_alignment_matches_exact_source_pixels_and_calibration(
    upstream, sensor_fixture, known_intrinsics,
    width, height, resized_width, resized_height, left, expected_k,
):
    np = upstream.np
    path, reference = sensor_fixture
    aligned, sampled_ids, camera, audit = _aligned_sensor_view(
        path, reference, _prediction(np, width, height), known_intrinsics=known_intrinsics,
    )

    # These integer source indices independently specify INTER_NEAREST for the
    # two fixed downscales. They include the actual 522-column intermediate
    # image and its two-column crop, rather than inferring sampling from K.
    source_x = (np.arange(width) + left) * 640 // resized_width
    source_y = np.arange(height) * 480 // resized_height
    expected_ids = source_y[:, None] * 640 + source_x[None, :]
    np.testing.assert_array_equal(sampled_ids, expected_ids)
    np.testing.assert_array_equal(aligned, reference.depth.reshape(-1)[expected_ids])
    assert sampled_ids.dtype == np.int64
    assert np.unique(sampled_ids).size == width * height
    assert (camera.width, camera.height) == (width, height)
    np.testing.assert_allclose(
        (camera.fx, camera.fy, camera.cx, camera.cy), expected_k, rtol=0, atol=2e-5,
    )
    assert audit["rgb_only_and_known_k_pixels_identical"] is True
    assert audit["source_pixel_count"] == 640 * 480
    assert audit["sampled_pixel_count"] == width * height


@pytest.mark.parametrize("width,height", ((224, 168), (518, 392)))
def test_real_adapter_preprocessing_preserves_rgb_and_matches_reference_calibration(
    upstream, sensor_fixture, width, height,
):
    np = upstream.np
    path, reference = sensor_fixture
    options = (
        {"resize_mode": "fixed_size", "size": (224, 168)}
        if width == 224 else {"resize_mode": "fixed_mapping", "resolution_set": 518}
    )
    inputs = _calibrated_inputs((path,), (reference.intrinsics,))
    original_matrix = inputs[0]["intrinsics"].copy()
    try:
        # No sensor depth, pose, or metric scale hint enters this path.
        assert set(inputs[0]) == {"img", "intrinsics", "idx", "instance"}
        calibrated = upstream.image_utils.preprocess_inputs(
            inputs, norm_type="dinov2", patch_size=14, **options,
        )
        rgb_only = upstream.image_utils.load_images(
            [str(path)], norm_type="dinov2", patch_size=14, **options,
        )
        assert len(calibrated) == len(rgb_only) == 1
        assert calibrated[0]["img"].shape == (1, 3, height, width)
        assert upstream.torch.equal(calibrated[0]["img"], rgb_only[0]["img"])
        assert calibrated[0]["idx"] == 0
        assert calibrated[0]["instance"] == "0"
        assert calibrated[0]["data_norm_type"] == ["dinov2"]
        np.testing.assert_array_equal(inputs[0]["intrinsics"], original_matrix)

        _, _, camera, _ = _aligned_sensor_view(
            path, reference, _prediction(np, width, height), known_intrinsics=True,
        )
        expected_matrix = np.array([
            [camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1],
        ], dtype=np.float32)
        np.testing.assert_array_equal(
            calibrated[0]["intrinsics"].detach().cpu().numpy()[0], expected_matrix,
        )
    finally:
        for view in inputs:
            view["img"].close()


def test_matching_raw_pixels_keeps_perfect_step_depth_predictions_exact(upstream, sensor_fixture):
    np = upstream.np
    path, reference = sensor_fixture
    aligned = [
        _aligned_sensor_view(
            path, reference, _prediction(np, width, height), known_intrinsics=False,
        )
        for width, height in ((224, 168), (518, 392))
    ]
    common_ids, reduced_indices, recommended_indices = np.intersect1d(
        aligned[0][1].reshape(-1), aligned[1][1].reshape(-1), return_indices=True,
    )
    assert common_ids.size == 182 * 152 == 27664
    common_reference = reference.depth.reshape(-1)[common_ids]

    # Each hypothetical prediction equals its own native sensor reference. A
    # comparison that pairs different raw samples would introduce errors at
    # the synthetic depth boundaries despite these perfect native results.
    for (native_depth, _, _, _), indices in zip(
        aligned, (reduced_indices, recommended_indices), strict=True,
    ):
        prediction = native_depth.reshape(-1)[indices]
        np.testing.assert_array_equal(prediction, common_reference)
        report = depth_diagnostics(common_reference[None, :], prediction[None, :])
        assert report["paired_valid_pixels"] == 27664
        assert report["prediction_coverage"] == 1.0
        assert report["mae_m"] == report["rmse_m"] == report["abs_rel"] == 0.0
        assert report["median_predicted_over_sensor_depth"] == 1.0
        assert report["scale_alignment"] == "none"
