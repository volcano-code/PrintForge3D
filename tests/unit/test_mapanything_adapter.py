import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from printforge.foundation_models import CameraIntrinsics, MapAnythingAdapter
from printforge.foundation_models.mapanything_adapter import (
    MAPANYTHING_CHECKPOINT,
    MAPANYTHING_CHECKPOINT_REVISION,
    _bounded_confidence,
    _pointmap_without_batch,
    _scalar_map_without_batch,
)


class ShapeTensor:
    def __init__(self, shape):
        self.shape = shape
        self.ndim = len(shape)

    def __getitem__(self, index):
        if index == 0:
            return ShapeTensor(self.shape[1:])
        if index == (Ellipsis, 0):
            return ShapeTensor(self.shape[:-1])
        raise IndexError(index)


def test_mapanything_adapter_import_does_not_load_torch_or_model():
    assert callable(MapAnythingAdapter)
    subprocess.run([
        sys.executable, "-c",
        "import sys; import printforge.foundation_models; "
        "assert 'torch' not in sys.modules; assert 'mapanything' not in sys.modules",
    ], check=True)


def test_without_batch_removes_batched_confidence_dimension():
    tensor = ShapeTensor((1, 3, 4))
    assert _scalar_map_without_batch(tensor, (3, 4)).shape == (3, 4)


def test_without_batch_removes_batch_and_singleton_depth_channel():
    tensor = ShapeTensor((1, 3, 4, 1))
    assert _scalar_map_without_batch(tensor, (3, 4)).shape == (3, 4)


@pytest.mark.parametrize("shape", [(1, 4, 3), (1, 1, 4, 3)])
def test_height_one_pointmap_preserves_both_spatial_axes(shape):
    assert _pointmap_without_batch(ShapeTensor(shape)).shape == (1, 4, 3)


@pytest.mark.parametrize("shape", [(1, 4), (1, 1, 4), (1, 4, 1), (1, 1, 4, 1)])
def test_height_one_scalar_maps_are_disambiguated_by_pointmap_shape(shape):
    assert _scalar_map_without_batch(ShapeTensor(shape), (1, 4)).shape == (1, 4)


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4, 3), (3, 4, 1), (0, 4, 3)])
def test_pointmap_rejects_malformed_shape_or_multiple_scenes(shape):
    with pytest.raises(ValueError, match="pts3d"):
        _pointmap_without_batch(ShapeTensor(shape))


@pytest.mark.parametrize("shape", [(4, 3), (2, 3, 4), (1, 3, 4, 2), ()])
def test_scalar_maps_reject_mismatch_or_multiple_scenes(shape):
    with pytest.raises(ValueError, match="spatial shape"):
        _scalar_map_without_batch(ShapeTensor(shape), (3, 4))


class Array:
    """Tiny sequence-backed array so adapter contract tests need no NumPy/Torch."""

    def __init__(self, values):
        self.values = values
        self.shape = self._shape(values)

    @classmethod
    def _shape(cls, values):
        if not isinstance(values, list):
            return ()
        return (len(values), *cls._shape(values[0])) if values else (0,)

    @staticmethod
    def _drop_last(values):
        if not isinstance(values[0], list):
            return values[0]
        return [Array._drop_last(row) for row in values]

    def __getitem__(self, index):
        if index == (Ellipsis, 0):
            result = self._drop_last(self.values)
        else:
            result = self.values[index]
        return Array(result) if isinstance(result, list) else result

    def __iter__(self):
        return (self[index] for index in range(len(self.values)))

    def __len__(self):
        return len(self.values)


class DeviceTensor:
    def __init__(self, values):
        self.array = Array(values)
        self.shape = self.array.shape
        self.calls = []
        self.dtype = "torch.float32"

    def detach(self):
        self.calls.append("detach")
        return self

    def cpu(self):
        self.calls.append("cpu")
        return self

    def numpy(self):
        assert self.calls[-2:] == ["detach", "cpu"]
        self.calls.append("numpy")
        return self.array


def _prediction():
    return {
        "pts3d": DeviceTensor([[[[0.0, 0.0, 2.0], [0.1, 0.0, 3.0]]]]),
        "depth_z": DeviceTensor([[[[2.0], [3.0]]]]),
        "conf": DeviceTensor([[[2.0, 4.0]]]),
        "mask": DeviceTensor([[[[True], [False]]]]),
        "intrinsics": DeviceTensor([[[3.0, 0.0, 0.5], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]]]),
        "camera_poses": DeviceTensor([[
            [1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0],
        ]]),
    }


@pytest.fixture
def fake_runtime(monkeypatch, tmp_path):
    state = SimpleNamespace(
        predictions=[_prediction()], calls=[], loader_calls=[], pretrained_calls=[],
        loaded=[{"idx": 0, "instance": "0", "img": ShapeTensor((1, 3, 1, 2))}],
    )
    model = SimpleNamespace(
        pred_head_config={"dpt_adaptor": {
            "confidence_type": "exp", "confidence_vmin": 1, "confidence_vmax": float("inf"),
        }},
        encoder=SimpleNamespace(data_norm_type="dinov2"),
    )

    def infer(views, **kwargs):
        state.calls.append((views, kwargs))
        return state.predictions

    def from_pretrained(checkpoint, **kwargs):
        state.pretrained_calls.append((checkpoint, kwargs))
        return model

    def load_images(**kwargs):
        state.loader_calls.append(kwargs)
        return state.loaded

    model.infer = infer
    model.to = lambda device: model
    model.eval = lambda: model
    state.model = model
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))
    monkeypatch.setitem(sys.modules, "mapanything.models", SimpleNamespace(
        MapAnything=SimpleNamespace(from_pretrained=from_pretrained),
    ))
    monkeypatch.setitem(
        sys.modules, "mapanything.utils.image", SimpleNamespace(load_images=load_images)
    )
    state.image = tmp_path / "image.png"
    state.image.write_bytes(b"fake loader fixture")
    return state


def test_pinned_cpu_inference_normalizes_pose_intrinsics_and_confidence(fake_runtime):
    adapter = MapAnythingAdapter(device="cpu", local_files_only=True)
    batch = adapter.predict([fake_runtime.image])
    view = batch.views[0]
    assert fake_runtime.pretrained_calls == [(MAPANYTHING_CHECKPOINT, {
        "revision": MAPANYTHING_CHECKPOINT_REVISION, "local_files_only": True, "strict": True,
    })]
    assert view.world_from_camera[0][3] == 5.0  # Preserve cam2world; do not invert it.
    assert (view.intrinsics.fx, view.intrinsics.fy, view.width, view.height) == (3.0, 4.0, 2, 1)
    assert view.depth[0][1] == 3.0
    assert view.confidence == ((0.5, 0.75),)
    assert not view.valid_mask[0][1]
    assert fake_runtime.calls[0][1]["use_amp"] is False
    assert fake_runtime.calls[0][1]["amp_dtype"] == "fp32"
    assert batch.metadata["metric_scale_verified"] is False
    assert batch.metadata["confidence_is_calibrated_probability"] is False
    assert batch.metadata["checkpoint_revision"] == MAPANYTHING_CHECKPOINT_REVISION
    assert batch.metadata["checkpoint_loading_strict"] is True
    assert batch.metadata["input_order"] == (str(fake_runtime.image),)
    assert len(batch.metadata["input_sha256"][0]) == 64
    for value in fake_runtime.predictions[0].values():
        assert value.calls == ["detach", "cpu", "numpy"]


def test_cuda_enables_amp_and_explicit_small_resize_is_recorded(fake_runtime):
    adapter = MapAnythingAdapter(device="cuda:0")
    batch = adapter.predict([fake_runtime.image], config={
        "resize_mode": "fixed_size", "size": (224, 168), "mask_edges": False,
    })
    assert fake_runtime.calls[0][1]["use_amp"] is True
    assert fake_runtime.calls[0][1]["amp_dtype"] == "bf16"
    assert fake_runtime.calls[0][1]["mask_edges"] is False
    assert fake_runtime.loader_calls[0]["size"] == (224, 168)
    assert batch.metadata["resize_mode"] == "fixed_size"
    assert batch.metadata["size"] == (224, 168)


def test_explicit_cache_dir_reaches_loader_even_if_hf_was_imported_before(fake_runtime, tmp_path):
    cache = tmp_path / "verified-hf-cache"
    adapter = MapAnythingAdapter(device="cpu", local_files_only=True, cache_dir=cache)
    assert fake_runtime.pretrained_calls[0][1]["cache_dir"] == str(cache.resolve())
    assert fake_runtime.pretrained_calls[0][1]["local_files_only"] is True
    batch = adapter.predict([fake_runtime.image])
    assert batch.metadata["checkpoint_cache_dir"] == str(cache.resolve())


@pytest.mark.parametrize("revision", ["main", "latest", "00f9c24", "g" * 40])
def test_mutable_or_malformed_checkpoint_revision_is_rejected_before_load(fake_runtime, revision):
    with pytest.raises(ValueError, match="immutable"):
        MapAnythingAdapter(revision=revision)
    assert fake_runtime.pretrained_calls == []


def test_custom_checkpoint_requires_explicit_revision(fake_runtime):
    with pytest.raises(ValueError, match="immutable"):
        MapAnythingAdapter(checkpoint="other/model")


def test_other_confidence_parameterization_is_rejected(fake_runtime):
    fake_runtime.model.pred_head_config["dpt_adaptor"]["confidence_type"] = "sigmoid"
    with pytest.raises(ValueError, match="parameterization"):
        MapAnythingAdapter(device="cpu")


@pytest.mark.parametrize("confidence", [0.99, -1.0, float("nan"), float("inf")])
def test_invalid_raw_confidence_is_rejected(confidence):
    with pytest.raises(ValueError, match="finite and >= 1"):
        _bounded_confidence(((confidence,),))


def test_confidence_mapping_preserves_order_and_handles_unit_baseline():
    assert _bounded_confidence(((1.0, 2.0, 4.0),)) == ((0.0, 0.5, 0.75),)
    assert 0.0 <= _bounded_confidence(((1e308,),))[0][0] <= 1.0


@pytest.mark.parametrize("kind", ["skip", "idx", "instance", "shape"])
def test_loader_contract_failure_stops_before_inference(fake_runtime, kind):
    adapter = MapAnythingAdapter(device="cpu")
    if kind == "skip":
        fake_runtime.loaded = []
    elif kind == "shape":
        fake_runtime.loaded[0]["img"] = ShapeTensor((2, 3, 1, 2))
    else:
        fake_runtime.loaded[0][kind] = "unexpected"
    with pytest.raises((RuntimeError, ValueError)):
        adapter.predict([fake_runtime.image])
    assert fake_runtime.calls == []


@pytest.mark.parametrize("key", ["pts3d", "depth_z", "conf", "mask", "intrinsics", "camera_poses"])
def test_required_model_fields_fail_closed(fake_runtime, key):
    del fake_runtime.predictions[0][key]
    with pytest.raises(RuntimeError, match="missing"):
        MapAnythingAdapter(device="cpu").predict([fake_runtime.image])


def test_ray_length_is_not_silently_reinterpreted_as_camera_z(fake_runtime):
    fake_runtime.predictions[0]["depth_along_ray"] = fake_runtime.predictions[0].pop("depth_z")
    with pytest.raises(RuntimeError, match="camera-Z"):
        MapAnythingAdapter(device="cpu").predict([fake_runtime.image])


def test_output_dimensions_must_match_preprocessed_image(fake_runtime):
    fake_runtime.loaded[0]["img"] = ShapeTensor((1, 3, 2, 2))
    with pytest.raises(ValueError, match="preprocessed image"):
        MapAnythingAdapter(device="cpu").predict([fake_runtime.image])


@pytest.mark.parametrize("field,values,error", [
    ("intrinsics", [[[3.0, 0.2, 0.5], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]]], "zero-skew"),
    ("intrinsics", [[[3.0, 0.0], [0.0, 4.0]]], "shape"),
    ("intrinsics", [[[3.0, 0.0, 0.5], [0.0, 4.0, 0.0], [0.0, 0.0, float("nan")]]], "finite"),
    ("camera_poses", [[
        [1.1, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0],
    ]], "orthonormal"),
])
def test_invalid_calibration_and_pose_are_rejected(fake_runtime, field, values, error):
    fake_runtime.predictions[0][field] = DeviceTensor(values)
    with pytest.raises(ValueError, match=error):
        MapAnythingAdapter(device="cpu").predict([fake_runtime.image])


@pytest.mark.parametrize("config", [
    {"surprise": True}, {"resolution": True}, {"resolution": 224},
    {"resize_mode": "fixed_size", "size": (224, 170)},
    {"resize_mode": "square", "size": 0}, {"resize_mode": "square", "size": 225},
    {"resize_mode": "fixed_size"}, {"norm_type": "imagenet"}, {"mask_edges": 1},
])
def test_invalid_preprocessing_configuration_is_rejected_before_load(fake_runtime, config):
    with pytest.raises(ValueError):
        MapAnythingAdapter(device="cpu").predict([fake_runtime.image], config=config)
    assert fake_runtime.loader_calls == []


def test_duplicate_input_files_rejected_before_load(fake_runtime):
    with pytest.raises(ValueError, match="unique"):
        MapAnythingAdapter(device="cpu").predict([fake_runtime.image, fake_runtime.image])
    assert fake_runtime.loader_calls == []


def test_prediction_count_mismatch_is_rejected(fake_runtime):
    fake_runtime.predictions.append(_prediction())
    with pytest.raises(RuntimeError, match="number of predictions"):
        MapAnythingAdapter(device="cpu").predict([fake_runtime.image])


@pytest.fixture
def calibrated_runtime(fake_runtime, monkeypatch):
    """Exercise calibration boundaries without importing optional image libraries."""
    state = fake_runtime
    state.decoded = []
    state.original_size = (640, 480)
    state.orientation = 1
    state.preprocessor_calls = []
    state.image_paths = [state.image]
    state.camera = CameraIntrinsics(535.4, 539.2, 320.1, 247.6, 640, 480)
    state.loaded[0]["intrinsics"] = Array([
        [[6.0, 0.0, 1.0], [0.0, 8.0, 0.5], [0.0, 0.0, 1.0]],
    ])

    class Image:
        size = state.original_size

        def __init__(self):
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.close()

        def getexif(self):
            return {274: state.orientation}

        def convert(self, mode):
            assert mode == "RGB"
            result = Image()
            state.decoded.append(result)
            return result

        def close(self):
            self.closed = True

    def open_image(path):
        assert path in state.image_paths
        image = Image()
        image.size = state.original_size
        return image

    def asarray(values, dtype):
        assert dtype == "float32"
        return Array([list(row) for row in values])

    def preprocess_inputs(inputs, **kwargs):
        state.preprocessor_calls.append((inputs, kwargs))
        assert all(not view["img"].closed for view in inputs)
        return state.loaded

    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=SimpleNamespace(open=open_image)))
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(asarray=asarray, float32="float32"))
    monkeypatch.setattr(sys.modules["mapanything.utils.image"], "preprocess_inputs",
                        preprocess_inputs, raising=False)
    return state


def test_known_intrinsics_condition_model_without_replacing_predicted_camera(calibrated_runtime):
    state = calibrated_runtime
    batch = MapAnythingAdapter(device="cpu").predict(
        [state.image], camera_intrinsics=[state.camera],
        config={"resize_mode": "fixed_size", "size": (224, 168)},
    )
    assert state.loader_calls == []
    inputs, options = state.preprocessor_calls[0]
    assert set(inputs[0]) == {"img", "intrinsics", "idx", "instance"}
    assert (inputs[0]["idx"], inputs[0]["instance"]) == (0, "0")
    assert inputs[0]["intrinsics"].values == [
        [535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0],
    ]
    assert options == {
        "resolution_set": 518, "norm_type": "dinov2", "patch_size": 14,
        "resize_mode": "fixed_size", "size": (224, 168),
    }
    assert state.calls[0][0][0]["intrinsics"].values == [
        [[6.0, 0.0, 1.0], [0.0, 8.0, 0.5], [0.0, 0.0, 1.0]],
    ]
    assert batch.views[0].intrinsics.fx == 3.0  # The model's output, not the supplied prior.
    assert batch.metadata["input_modalities"] == ("rgb", "intrinsics")
    assert batch.metadata["preprocessing_function"] == "preprocess_inputs"
    assert batch.metadata["input_intrinsics"][0][0][0] == 535.4
    assert batch.metadata["input_calibration_shapes_hw"] == ((480, 640),)
    assert batch.metadata["processed_input_intrinsics"][0][0][0] == 6.0
    assert batch.metadata["predicted_vs_input_intrinsics"] == ({
        "fx_ratio": 0.5, "fy_ratio": 0.5, "cx_delta_px": -0.5, "cy_delta_px": -0.5,
    },)
    assert batch.metadata["metric_scale_verified"] is False
    assert all(image.closed for image in state.decoded)


def test_distinct_camera_priors_follow_their_input_view_order(calibrated_runtime):
    state = calibrated_runtime
    second_path = state.image.with_name("second.png")
    second_path.write_bytes(b"second fake fixture")
    state.image_paths.append(second_path)
    second_camera = CameraIntrinsics(800, 805, 310, 240, 640, 480)
    state.loaded.append({
        "idx": 1, "instance": "1", "img": ShapeTensor((1, 3, 1, 2)),
        "intrinsics": Array([[[7, 0, 1], [0, 9, 0.5], [0, 0, 1]]]),
    })
    state.predictions.append(_prediction())
    batch = MapAnythingAdapter(device="cpu").predict(
        state.image_paths, camera_intrinsics=[state.camera, second_camera],
    )
    inputs, _ = state.preprocessor_calls[0]
    assert [view["intrinsics"][0][0] for view in inputs] == [535.4, 800]
    assert [(view["idx"], view["instance"]) for view in inputs] == [(0, "0"), (1, "1")]
    assert [view.image_id for view in batch.views] == [str(p) for p in state.image_paths]
    assert [k[0][0] for k in batch.metadata["processed_input_intrinsics"]] == [6, 7]
    assert all(image.closed for image in state.decoded)


def test_rgb_only_inputs_keep_loader_and_have_no_camera_priors(fake_runtime):
    batch = MapAnythingAdapter(device="cpu").predict([fake_runtime.image])
    assert batch.metadata["input_modalities"] == ("rgb",)
    assert batch.metadata["preprocessing_function"] == "load_images"
    assert batch.metadata["input_intrinsics"] == ()
    assert batch.metadata["processed_input_intrinsics"] == ()
    assert batch.metadata["predicted_vs_input_intrinsics"] == ()
    assert "intrinsics" not in fake_runtime.calls[0][0][0]


@pytest.mark.parametrize("cameras,message", [
    (False, "sequence"), ([], "count"), ([None], "CameraIntrinsics"),
    ([CameraIntrinsics(1, 1, 0, 0, 640, 480, model="OPENCV")], "undistorted"),
    ([CameraIntrinsics(1, 1, 0, 0, 640, 480, distortion=(0.01,))], "undistorted"),
])
def test_invalid_camera_priors_fail_before_preprocessing(fake_runtime, cameras, message):
    with pytest.raises(ValueError, match=message):
        MapAnythingAdapter(device="cpu").predict(
            [fake_runtime.image], camera_intrinsics=cameras,
        )
    assert fake_runtime.loader_calls == []
    assert fake_runtime.calls == []


@pytest.mark.parametrize("orientation", [2, 3, 6, 8])
def test_calibrated_exif_orientation_is_never_silently_applied(calibrated_runtime, orientation):
    state = calibrated_runtime
    state.orientation = orientation
    with pytest.raises(ValueError, match="EXIF"):
        MapAnythingAdapter(device="cpu").predict([state.image], camera_intrinsics=[state.camera])
    assert state.preprocessor_calls == []
    assert state.calls == []


def test_input_calibration_dimensions_must_match_decoded_image(calibrated_runtime):
    state = calibrated_runtime
    state.original_size = (1280, 960)
    with pytest.raises(ValueError, match="original image"):
        MapAnythingAdapter(device="cpu").predict([state.image], camera_intrinsics=[state.camera])
    assert state.preprocessor_calls == []
    assert state.calls == []


@pytest.mark.parametrize("kind", ["missing_k", "skew", "order", "skip"])
def test_calibrated_preprocessing_contract_checked_before_inference(calibrated_runtime, kind):
    state = calibrated_runtime
    if kind == "missing_k":
        del state.loaded[0]["intrinsics"]
    elif kind == "skew":
        state.loaded[0]["intrinsics"].values[0][0][1] = 0.1
    elif kind == "order":
        state.loaded[0]["idx"] = 1
    else:
        state.loaded = []
    with pytest.raises((RuntimeError, ValueError)):
        MapAnythingAdapter(device="cpu").predict([state.image], camera_intrinsics=[state.camera])
    assert state.calls == []
    assert all(image.closed for image in state.decoded)


def test_calibrated_preprocess_failure_closes_decoded_images(calibrated_runtime, monkeypatch):
    state = calibrated_runtime

    def failure(*_, **__):
        raise RuntimeError("preprocess failed")

    monkeypatch.setattr(sys.modules["mapanything.utils.image"], "preprocess_inputs", failure)
    with pytest.raises(RuntimeError, match="preprocess failed"):
        MapAnythingAdapter(device="cpu").predict([state.image], camera_intrinsics=[state.camera])
    assert state.calls == []
    assert all(image.closed for image in state.decoded)


def _pose(x=0.0):
    return (
        (1.0, 0.0, 0.0, x), (0.0, 1.0, 0.0, -1.0),
        (0.0, 0.0, 1.0, 0.25), (0.0, 0.0, 0.0, 1.0),
    )


@pytest.fixture
def pose_runtime(calibrated_runtime, monkeypatch):
    state = calibrated_runtime
    for index in range(1, 4):
        path = state.image.with_name(f"pose-{index}.png")
        path.write_bytes(f"pose image {index}".encode())
        state.image_paths.append(path)
        state.loaded.append({
            "idx": index, "instance": str(index), "img": ShapeTensor((1, 3, 1, 2)),
            "intrinsics": Array([[[6, 0, 1], [0, 8, 0.5], [0, 0, 1]]]),
        })
        state.predictions.append(_prediction())

    def tensor(values, *, dtype):
        assert dtype == "torch.bool"
        result = DeviceTensor(values)
        result.dtype = "torch.bool"
        return result

    monkeypatch.setattr(sys.modules["torch"], "tensor", tensor, raising=False)
    monkeypatch.setattr(sys.modules["torch"], "bool", "torch.bool", raising=False)

    def preprocess(inputs, **kwargs):
        state.preprocessor_calls.append((inputs, kwargs))
        assert all(not view["img"].closed for view in inputs)
        for supplied, view in zip(inputs, state.loaded, strict=True):
            if "camera_poses" in supplied:
                view["camera_poses"] = Array([supplied["camera_poses"].values])
                view["is_metric_scale"] = supplied["is_metric_scale"]
        return state.loaded

    monkeypatch.setattr(sys.modules["mapanything.utils.image"], "preprocess_inputs", preprocess)
    state.poses = (_pose(2), _pose(2.5), None, None)
    return state


@pytest.mark.parametrize("metric", [False, True])
@pytest.mark.parametrize("count", [2, 4])
def test_partial_poses_preserve_exact_inputs_and_model_outputs(pose_runtime, metric, count):
    state = pose_runtime
    state.loaded = state.loaded[:count]
    state.predictions = state.predictions[:count]
    batch = MapAnythingAdapter(device="cpu").predict(
        state.image_paths[:count], camera_intrinsics=[state.camera] * count,
        camera_poses=state.poses[:count], pose_scale_is_metric=metric,
    )
    inputs = state.preprocessor_calls[0][0]
    assert inputs[0]["camera_poses"].values == [list(row) for row in state.poses[0]]
    assert inputs[1]["camera_poses"].values == [list(row) for row in state.poses[1]]
    assert inputs[0]["is_metric_scale"].array.values == [metric]
    assert inputs[1]["is_metric_scale"].array.values == [metric]
    for index in range(2, count):
        assert "camera_poses" not in inputs[index]
        assert "is_metric_scale" not in inputs[index]
    assert all("depth_z" not in view for view in inputs)
    assert not any(key.startswith("ignore_") for key in state.calls[0][1])
    assert batch.views[0].world_from_camera[0][3] == 5.0
    assert batch.views[0].depth[0][1] == 3.0
    assert batch.metadata["input_modalities"] == ("rgb", "intrinsics", "camera_poses")
    assert batch.metadata["metric_scale_verified"] is False
    condition = batch.metadata["pose_conditioning"]
    assert condition == {
        "input_camera_poses": state.poses[:count],
        "processed_camera_poses": state.poses[:count],
        "pose_scale_is_metric": metric,
        "processed_is_metric_scale": (metric, metric) + (None,) * (count - 2),
        "supplied_view_indices": (0, 1),
        "camera_convention": "OpenCV cam2world",
        "output_poses_are_predictions": True,
    }
    assert all(image.closed for image in state.decoded)


def test_pose_inputs_can_be_used_without_intrinsics(pose_runtime):
    state = pose_runtime
    for view in state.loaded:
        view.pop("intrinsics")
    batch = MapAnythingAdapter(device="cpu").predict(
        state.image_paths, camera_poses=state.poses, pose_scale_is_metric=True,
    )
    assert batch.metadata["input_modalities"] == ("rgb", "camera_poses")
    assert batch.metadata["preprocessing_function"] == "preprocess_inputs"
    assert batch.metadata["input_intrinsics"] == ()
    assert all("intrinsics" not in view for view in state.preprocessor_calls[0][0])


@pytest.mark.parametrize("poses,metric,message", [
    (None, True, "requires camera_poses"),
    (False, True, "sequence"),
    ([], True, "count"),
    ([_pose()], True, "count"),
    ([None, _pose(0.5), None, None], True, "view 0"),
    ([_pose(), None, None, None], True, "nonzero"),
    ([_pose(), _pose(), None, None], True, "nonzero"),
    ([_pose(), _pose(1e-9), None, None], True, "nonzero"),
    ([_pose(), _pose(0.5), None, None], None, "explicit boolean"),
    ([_pose(), _pose(0.5), None, None], 1, "explicit boolean"),
    ([_pose(), _pose(0.5), None, None], "metric", "explicit boolean"),
    ([_pose(), _pose(float("nan")), None, None], True, "finite"),
    ([_pose(), ((1, 0), (0, 1)), None, None], True, "4x4"),
])
def test_pose_conditions_fail_closed_before_preprocessing(pose_runtime, poses, metric, message):
    state = pose_runtime
    with pytest.raises(ValueError, match=message):
        MapAnythingAdapter(device="cpu").predict(
            state.image_paths, camera_poses=poses, pose_scale_is_metric=metric,
        )
    assert state.preprocessor_calls == []
    assert state.calls == []


@pytest.mark.parametrize("mutation,message", [
    ("missing_pose", "omitted"), ("missing_flag", "omitted"),
    ("changed_pose", "changed a supplied"), ("changed_flag", "changed pose_scale"),
    ("unbatched", "shape 1x4x4"), ("integer_flag", "boolean tensor"),
    ("unexpected_pose", "introduced"),
])
def test_pose_preprocessing_must_preserve_values_and_absence(
    pose_runtime, monkeypatch, mutation, message,
):
    state = pose_runtime
    original = sys.modules["mapanything.utils.image"].preprocess_inputs

    def changed(inputs, **kwargs):
        result = original(inputs, **kwargs)
        if mutation == "missing_pose":
            result[0].pop("camera_poses")
        elif mutation == "missing_flag":
            result[0].pop("is_metric_scale")
        elif mutation == "changed_pose":
            result[0]["camera_poses"].values[0][0][3] += 0.25
        elif mutation == "changed_flag":
            result[0]["is_metric_scale"].array.values[0] = False
        elif mutation == "unbatched":
            result[0]["camera_poses"] = result[0]["camera_poses"][0]
        elif mutation == "integer_flag":
            result[0]["is_metric_scale"].dtype = "torch.int64"
        else:
            result[2]["camera_poses"] = result[0]["camera_poses"]
        return result

    monkeypatch.setattr(sys.modules["mapanything.utils.image"], "preprocess_inputs", changed)
    with pytest.raises(ValueError, match=message):
        MapAnythingAdapter(device="cpu").predict(
            state.image_paths, camera_poses=state.poses, pose_scale_is_metric=True,
        )
    assert state.calls == []
    assert all(image.closed for image in state.decoded)


def test_original_modes_do_not_gain_pose_metadata(fake_runtime):
    batch = MapAnythingAdapter(device="cpu").predict([fake_runtime.image])
    assert "pose_conditioning" not in batch.metadata


def test_already_metric_outputs_are_not_multiplied_by_learned_scale(fake_runtime):
    fake_runtime.predictions[0]["metric_scaling_factor"] = DeviceTensor([[7.0]])
    batch = MapAnythingAdapter(device="cpu").predict([fake_runtime.image])
    assert batch.views[0].world_from_camera[0][3] == 5.0
    assert batch.views[0].depth[0][1] == 3.0
    assert batch.views[0].pointmap[0][1][2] == 3.0
