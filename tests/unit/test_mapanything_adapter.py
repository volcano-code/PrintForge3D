import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from printforge.foundation_models import MapAnythingAdapter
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
