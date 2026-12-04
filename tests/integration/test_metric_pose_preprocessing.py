"""Exercise actual pinned pose preprocessing/encoding without loading weights."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.foundation_models.mapanything_adapter import (
    _attach_pose_inputs,
    _calibrated_inputs,
    _processed_pose_prior,
)


@pytest.fixture(scope="module")
def upstream():
    return SimpleNamespace(
        torch=pytest.importorskip("torch"),
        np=pytest.importorskip("numpy"),
        image=pytest.importorskip("PIL.Image"),
        images=pytest.importorskip("mapanything.utils.image"),
        inference=pytest.importorskip("mapanything.utils.inference"),
        models=pytest.importorskip("mapanything.models"),
    )


@pytest.mark.parametrize("metric", [False, True])
@pytest.mark.parametrize("count", [2, 4])
def test_actual_preprocessing_preserves_rgb_k_partial_poses_and_explicit_flags(
    upstream, tmp_path, metric, count,
):
    np, torch = upstream.np, upstream.torch
    y, x = np.indices((480, 640))
    rgb = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    paths = []
    for index in range(count):
        path = tmp_path / f"view-{index}.png"
        upstream.image.fromarray(rgb).save(path)
        paths.append(path)
    camera = CameraIntrinsics(535.4, 539.2, 320.1, 247.6, 640, 480)
    first = np.eye(4, dtype=np.float64)
    first[:3, 3] = [1.234567890123, -0.4, 0.2]
    second = first.copy()
    second[0, 3] += 0.5
    poses = [first, second] + [None] * (count - 2)
    baseline_inputs = _calibrated_inputs(paths, [camera] * count)
    pose_inputs = _calibrated_inputs(paths, [camera] * count)
    try:
        _attach_pose_inputs(pose_inputs, poses, metric)
        options = {"resolution_set": 518, "resize_mode": "fixed_mapping",
                   "norm_type": "dinov2", "patch_size": 14}
        baseline = upstream.images.preprocess_inputs(baseline_inputs, **options)
        conditioned = upstream.images.preprocess_inputs(pose_inputs, **options)
        for index, (plain, posed) in enumerate(zip(baseline, conditioned, strict=True)):
            assert posed["img"].shape == (1, 3, 392, 518)
            assert torch.equal(plain["img"], posed["img"])
            assert torch.equal(plain["intrinsics"], posed["intrinsics"])
            actual, flag = _processed_pose_prior(posed, poses[index], metric)
            if index < 2:
                assert posed["camera_poses"].shape == (1, 4, 4)
                assert posed["camera_poses"].dtype == torch.float32
                assert posed["is_metric_scale"].shape == (1,)
                assert posed["is_metric_scale"].dtype == torch.bool
                np.testing.assert_array_equal(actual, np.asarray(poses[index], dtype=np.float32))
                assert flag is metric
                # Copying and float32 conversion must not alter caller arrays.
                assert pose_inputs[index]["camera_poses"] is not poses[index]
            else:
                assert actual is flag is None
            assert "depth_z" not in posed
        assert first[0, 3] == 1.234567890123
        internal = upstream.inference.preprocess_input_views_for_inference(
            upstream.inference.validate_input_views_for_inference(conditioned),
        )
        for index, view in enumerate(internal):
            assert "depth_along_ray" not in view
            if index < 2:
                assert view["camera_pose_quats"].shape == (1, 4)
                assert view["camera_pose_trans"].shape == (1, 3)
                assert bool(view["is_metric_scale"][0]) is metric
            else:
                assert "camera_pose_quats" not in view
                assert "camera_pose_trans" not in view
    finally:
        for view in baseline_inputs + pose_inputs:
            view["img"].close()


def test_actual_native_pose_encoder_uses_metric_flag_only_for_scale_feature(upstream):
    """Run the upstream method with small recording encoders and no checkpoint.

    Isolate the scale term by returning zero for rotation/normalized translation.
    The source's normalization, metric mask and per-view absence logic execute
    unchanged, so this catches a misleading flag that never affects conditioning.
    """
    torch = upstream.torch

    class ZeroEncoder:
        def __call__(self, value):
            return SimpleNamespace(features=torch.zeros((value.data.shape[0], 3)))

    class ScaleEncoder:
        def __call__(self, value):
            return SimpleNamespace(features=value.data.repeat(1, 3))

    model = SimpleNamespace(
        cam_rot_encoder=ZeroEncoder(), cam_trans_encoder=ZeroEncoder(),
        cam_trans_scale_encoder=ScaleEncoder(),
        geometric_input_config={"pose_scale_norm_all_prob": 0.0},
    )
    translations = torch.tensor([[0, 0, 0], [2, 0, 0], [0, 0, 0], [0, 0, 0]],
                                dtype=torch.float32)
    quaternions = torch.tensor([[0, 0, 0, 1]] * 4, dtype=torch.float32)
    supplied = torch.tensor([True, True, False, False])
    method = upstream.models.MapAnything._encode_and_fuse_cam_quats_and_trans
    outputs = []
    for metric in (False, True):
        views = [{"is_metric_scale": torch.tensor([metric])} for _ in range(2)] + [{}, {}]
        outputs.append(method(
            model, views, 4, 1, torch.zeros((4, 3, 1, 1)),
            quaternions, translations, supplied,
        ))
    assert torch.count_nonzero(outputs[0]) == 0
    torch.testing.assert_close(outputs[1][:2], torch.full((2, 3, 1, 1), 2.0).log())
    assert torch.count_nonzero(outputs[1][2:]) == 0
