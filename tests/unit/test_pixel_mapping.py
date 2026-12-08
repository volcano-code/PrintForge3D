"""Dependency-light integrity and numerical checks; no model results are simulated as evidence."""
from __future__ import annotations

import copy
import hashlib
import json
import struct
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from printforge.foundation_models.mapanything_adapter import MapAnythingAdapter
from printforge.foundation_models.pixel_mapping import (
    MAPANYTHING_PREPROCESSING_REVISION,
    MAPANYTHING_PREPROCESSING_SOURCE_SHA256,
    apply_pixel_mapping,
    pixel_mapping_from_trace,
    validate_pixel_mapping,
)

np = pytest.importorskip("numpy")
SOURCE_HASH = hashlib.sha256(b"unit-test-source").hexdigest()


def _audit(output):
    # Explicit synthetic producer statements exercise record handling only.
    # The integration suite obtains these statements from actual upstream code.
    return {
        "source_revision": MAPANYTHING_PREPROCESSING_REVISION,
        "source_files_sha256": MAPANYTHING_PREPROCESSING_SOURCE_SHA256,
        "function": "load_images",
        "options": {"resolution_set": 518, "norm_type": "dinov2", "patch_size": 1,
                    "resize_mode": "fixed_size", "size": list(output)},
        "input_intrinsics": None, "processed_intrinsics": None,
    }, {
        "method": "upstream-nearest-id-trace+exact-normalized-rgb",
        "normalized_rgb_sha256": "0" * 64,
        "normalized_rgb_dtype": "float32-le-nchw",
        "processed_intrinsics_verified": False,
        "runtime_versions": dict.fromkeys(("numpy", "Pillow", "opencv", "torch"), "fixture"),
    }


def _record(xs=(1, 3, 5), ys=(1, 3), source=(7, 5), index=0, source_hash=SOURCE_HASH):
    ids = np.array([[y * source[0] + x for x in xs] for y in ys], dtype=np.int64)
    preprocessing, verification = _audit((len(xs), len(ys)))
    return pixel_mapping_from_trace(
        ids, source_index=index, source_sha256=source_hash, source_size_wh=source,
        source_mode="RGB", preprocessing=preprocessing, verification=verification,
    )


def _binding(record):
    return {key: record[key] for key in (
        "source_index", "source_sha256", "source_size_wh", "output_size_wh",
    )}


def _seal(record):
    payload = {k: v for k, v in record.items() if k != "mapping_sha256"}
    record["mapping_sha256"] = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode()).hexdigest()


def test_mapping_import_and_mask_application_do_not_load_torch_or_upstream():
    record = _record()
    program = (
        "import json,sys,numpy as np; "
        "from printforge.foundation_models.pixel_mapping import apply_pixel_mapping; "
        f"m=json.loads({json.dumps(record)!r}); "
        "binding={k:m[k] for k in ('source_index','source_sha256',"
        "'source_size_wh','output_size_wh')}; "
        "r=apply_pixel_mapping(np.ones((5,7),dtype=bool),m,**binding); "
        "assert r.shape==(2,3) and r.all(); "
        "assert 'torch' not in sys.modules and 'mapanything' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", program], check=True)


def test_nearest_crop_samples_explicit_original_pixels_and_preserves_binary_mask():
    record = _record()
    source = np.zeros((5, 7), dtype=np.uint8)
    source[1, 1] = source[1, 5] = source[3, 3] = 255
    original = source.copy()
    actual = apply_pixel_mapping(source, record, **_binding(record))
    np.testing.assert_array_equal(actual, [[True, False, True], [False, True, False]])
    assert actual.dtype == bool
    actual[0, 0] = False
    np.testing.assert_array_equal(source, original)
    assert record["raw_pixel_ids_sha256"] == hashlib.sha256(
        struct.pack("<6q", 8, 10, 12, 22, 24, 26)
    ).hexdigest()
    assert validate_pixel_mapping(json.loads(json.dumps(record)), **_binding(record)) == record


def test_equal_dimensions_are_not_interpreted_as_identity():
    record = _record(xs=(1, 2, 2), ys=(0, 1), source=(3, 2))
    source = np.array([[1, 0, 1], [0, 1, 0]], dtype=bool)
    actual = apply_pixel_mapping(source, record, **_binding(record))
    np.testing.assert_array_equal(actual, [[False, True, True], [True, False, False]])
    assert not np.array_equal(actual, source)


def test_nearest_upsampling_repeats_indices_and_does_not_require_injectivity():
    record = _record(xs=(0, 0, 1, 1), ys=(0, 0, 0, 1, 1, 1), source=(2, 2))
    source = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    actual = apply_pixel_mapping(source, record, **_binding(record))
    np.testing.assert_array_equal(actual, np.repeat(np.repeat(source, 3, axis=0), 2, axis=1))


def test_singleton_axes_and_cropped_away_foreground_remain_well_defined():
    record = _record(xs=(2,), ys=(1,), source=(4, 3))
    source = np.zeros((3, 4), dtype=bool)
    source[0, 0] = True
    actual = apply_pixel_mapping(source, record, **_binding(record))
    assert actual.shape == (1, 1) and not actual.any()


def test_compact_record_stores_axes_and_not_dense_ids():
    record = _record(xs=tuple(range(64)), ys=tuple(range(48)), source=(64, 48))
    assert len(record["source_x"]) + len(record["source_y"]) == 112
    assert "raw_pixel_ids" not in record
    assert len(json.dumps(record)) < 3000


@pytest.mark.parametrize("key,value,error", [
    ("source_index", 1, "input order"),
    ("source_index", True, "integer"),
    ("source_sha256", "f" * 64, "source_sha256"),
    ("source_sha256", "not-a-hash", "SHA-256"),
    ("source_size_wh", (5, 7), "source dimensions"),
    ("output_size_wh", (2, 3), "output dimensions"),
    ("source_size_wh", (True, 5), "integer"),
    ("output_size_wh", (0, 2), "integer"),
])
def test_record_is_bound_to_input_order_bytes_and_both_grid_sizes(key, value, error):
    record = _record()
    binding = _binding(record)
    binding[key] = value
    with pytest.raises(ValueError, match=error):
        validate_pixel_mapping(record, **binding)


@pytest.mark.parametrize("field,value,error", [
    ("source_x", [-1, 3, 5], "integer"),
    ("source_x", [1, 3, 7], "outside"),
    ("source_x", [True, 3, 5], "integer"),
    ("source_x", [1.0, 3, 5], "integer"),
    ("source_x", [3, 1, 5], "nondecreasing"),
    ("source_x", [1, 3], "dimension"),
    ("source_y", [1, 5], "outside"),
    ("source_y", [3, 1], "nondecreasing"),
    ("source_y", [1, -1], "integer"),
    ("source_y", "13", "dimension"),
    ("source_exif_orientation", 6, "EXIF"),
    ("source_exif_orientation", True, "EXIF"),
    ("decoded_mode", "L", "decode"),
    ("sampling", "bilinear", "sampling"),
    ("schema_version", "future-version", "schema"),
])
def test_invalid_mapping_is_not_authorized_by_a_recomputed_record_checksum(field, value, error):
    record = _record()
    binding = _binding(record)
    record[field] = value
    _seal(record)
    with pytest.raises(ValueError, match=error):
        validate_pixel_mapping(record, **binding)


def test_id_checksum_detects_an_otherwise_in_bounds_sampling_shift():
    record = _record()
    record["source_x"][0] = 0
    _seal(record)
    with pytest.raises(ValueError, match="raw pixel ID checksum"):
        validate_pixel_mapping(record, **_binding(record))


@pytest.mark.parametrize("change", [
    lambda r: r.update(source_mode="RGBA"),
    lambda r: r["preprocessing"]["options"].update(norm_type="identity"),
    lambda r: r["preprocessing"].update(function="preprocess_inputs"),
    lambda r: r["verification"]["runtime_versions"].update(Pillow="another-version"),
    lambda r: r["verification"].update(normalized_rgb_sha256="f" * 64),
])
def test_record_checksum_binds_decode_configuration_and_verification_evidence(change):
    record = _record()
    change(record)
    with pytest.raises(ValueError, match="record checksum"):
        validate_pixel_mapping(record, **_binding(record))


@pytest.mark.parametrize("change,error", [
    (lambda r: r.pop("mapping_sha256"), "missing"),
    (lambda r: r.update(extra="unrecognized"), "unknown"),
    (lambda r: r["preprocessing"].update(source_revision="0" * 40), "pinned"),
    (lambda r: r["preprocessing"].update(function=[]), "function"),
    (lambda r: r["preprocessing"]["source_files_sha256"].update(
        {"mapanything/utils/cropping.py": "0" * 64}), "pinned"),
    (lambda r: r["preprocessing"]["options"].update(size=[3, 3]), "fixed_size"),
    (lambda r: r["preprocessing"]["options"].update(patch_size=True), "integer"),
    (lambda r: r["verification"].update(method="guessed-from-K"), "actual upstream trace"),
    (lambda r: r["verification"].update(processed_intrinsics_verified=0), "intrinsics"),
    (lambda r: r["verification"]["runtime_versions"].pop("torch"), "runtime_versions"),
    (lambda r: r["preprocessing"]["options"].update(size=float("nan")), "finite JSON"),
])
def test_incomplete_or_false_audit_structure_is_rejected(change, error):
    record = _record()
    change(record)
    with pytest.raises(ValueError, match=error):
        validate_pixel_mapping(record, **_binding(record))


def test_calibrated_mapping_requires_both_actual_input_and_processed_pinhole_matrices():
    record = _record()
    record["preprocessing"].update(
        function="preprocess_inputs", input_intrinsics=[[5, 0, 3], [0, 4, 2], [0, 0, 1]],
        processed_intrinsics=[[2.5, 0, 1], [0, 2, 0.5], [0, 0, 1]],
    )
    record["verification"]["processed_intrinsics_verified"] = True
    _seal(record)
    assert validate_pixel_mapping(record, **_binding(record)) == record
    for key in ("input_intrinsics", "processed_intrinsics"):
        bad = copy.deepcopy(record)
        bad["preprocessing"][key] = None
        with pytest.raises(ValueError, match="both input and processed"):
            validate_pixel_mapping(bad, **_binding(bad))
    bad = copy.deepcopy(record)
    bad["preprocessing"]["processed_intrinsics"][0][1] = 0.1
    with pytest.raises(ValueError, match="zero-skew"):
        validate_pixel_mapping(bad, **_binding(bad))
    bad["preprocessing"]["processed_intrinsics"][0][0] = 10**400
    with pytest.raises(ValueError, match="finite"):
        validate_pixel_mapping(bad, **_binding(bad))


@pytest.mark.parametrize("trace", [
    [[-1, 0], [7, 8]], [[0.5, 1], [7, 8]], [[float("nan"), 1], [7, 8]],
    [[float("inf"), 1], [7, 8]], [[0, 1], [7, 35]], [], [0, 1],
    np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2), dtype=bool),
])
def test_trace_rejects_noninteger_invalid_or_low_precision_ids(trace):
    preprocessing, verification = _audit((2, 2))
    with pytest.raises(ValueError, match="exact, finite, in-bounds"):
        pixel_mapping_from_trace(
            trace, source_index=0, source_sha256=SOURCE_HASH, source_size_wh=(7, 5),
            source_mode="RGB", preprocessing=preprocessing, verification=verification,
        )


def test_trace_rejects_nonseparable_or_flipped_sampling():
    preprocessing, verification = _audit((2, 2))
    with pytest.raises(ValueError, match="separable"):
        pixel_mapping_from_trace(
            [[0, 1], [7, 9]], source_index=0, source_sha256=SOURCE_HASH,
            source_size_wh=(7, 5), source_mode="RGB",
            preprocessing=preprocessing, verification=verification,
        )
    with pytest.raises(ValueError, match="nondecreasing"):
        _record(xs=(4, 2), ys=(1, 3))


def test_trace_rejects_source_ids_outside_exact_float64_precision():
    preprocessing, verification = _audit((1, 1))
    with pytest.raises(ValueError, match="integer precision"):
        pixel_mapping_from_trace(
            [[0]], source_index=0, source_sha256=SOURCE_HASH, source_size_wh=(2**53, 2),
            source_mode="RGB", preprocessing=preprocessing, verification=verification,
        )


@pytest.mark.parametrize("mask,error", [
    (np.zeros((5, 7), dtype=float), "integer"),
    (np.full((5, 7), 2, dtype=np.uint8), "0/1 or 0/255"),
    (np.full((5, 7), -1, dtype=np.int16), "0/1 or 0/255"),
    (np.array([[0, 1, 255, 0, 0, 0, 0]] * 5), "0/1 or 0/255"),
    (np.zeros((7, 5), dtype=bool), "dimensions"),
    (np.zeros((5, 7, 1), dtype=bool), "dimensions"),
])
def test_mask_values_and_grid_are_checked_before_sampling(mask, error):
    record = _record()
    with pytest.raises(ValueError, match=error):
        apply_pixel_mapping(mask, record, **_binding(record))


@pytest.fixture
def adapter_runtime(monkeypatch, tmp_path):
    """Exercise adapter wiring only; upstream numerical behavior is integrated separately."""
    path = tmp_path / "source.png"
    path.write_bytes(b"adapter-wiring-fixture")
    state = SimpleNamespace(path=path, inference_calls=[], mapping_calls=[], mutate=False)
    view = {"idx": 0, "instance": "0", "img": np.zeros((1, 3, 2, 3), dtype=np.float32)}
    prediction = {
        "pts3d": np.zeros((2, 3, 3)), "depth_z": np.ones((2, 3)),
        "conf": np.full((2, 3), 2), "mask": np.ones((2, 3), dtype=bool),
        "intrinsics": np.array([[2, 0, 1], [0, 2, 0.5], [0, 0, 1]]),
        "camera_poses": np.eye(4),
    }

    def infer(views, **options):
        state.inference_calls.append(views)
        if state.mutate:
            path.write_bytes(b"changed-during-inference")
        return [prediction]

    adapter = MapAnythingAdapter.__new__(MapAnythingAdapter)
    adapter.resolution, adapter.patch_size = 518, 14
    adapter.device, adapter.cache_dir = "cpu", None
    adapter.memory_efficient, adapter.minibatch_size = True, 1
    adapter.checkpoint, adapter.revision, adapter.local_files_only = "fixture", "0" * 40, True
    adapter._torch = SimpleNamespace(no_grad=nullcontext)
    adapter.model = SimpleNamespace(encoder=SimpleNamespace(data_norm_type="dinov2"), infer=infer)
    monkeypatch.setitem(sys.modules, "mapanything.utils.image", SimpleNamespace(
        load_images=lambda **kwargs: [view],
    ))

    def record(paths, views, **kwargs):
        state.mapping_calls.append((paths, views, kwargs))
        return (_record(source_hash=kwargs["input_sha256"][0]),)

    monkeypatch.setattr(
        "printforge.foundation_models.pixel_mapping.record_mapanything_pixel_mappings", record,
    )
    state.adapter = adapter
    return state


@pytest.mark.parametrize("value", [0, 1, None, "true", [], {}])
def test_adapter_mapping_optin_requires_strict_boolean_before_preprocessing(adapter_runtime, value):
    with pytest.raises(ValueError, match="record_pixel_mapping must be boolean"):
        adapter_runtime.adapter.predict(
            [adapter_runtime.path], config={"record_pixel_mapping": value},
        )
    assert not adapter_runtime.inference_calls and not adapter_runtime.mapping_calls


@pytest.mark.parametrize("config", [None, {"record_pixel_mapping": False}])
def test_adapter_default_never_runs_trace_or_adds_mapping_metadata(adapter_runtime, config):
    batch = adapter_runtime.adapter.predict([adapter_runtime.path], config=config)
    assert not adapter_runtime.mapping_calls
    assert "pixel_grid" not in batch.metadata and "pixel_mappings" not in batch.metadata


def test_adapter_optin_binds_trace_to_actual_input_hash_order_and_preprocessing(adapter_runtime):
    state = adapter_runtime
    batch = state.adapter.predict([state.path], config={"record_pixel_mapping": True})
    paths, views, options = state.mapping_calls[0]
    assert paths == (state.path,)
    assert views is state.inference_calls[0]
    assert options["input_sha256"] == batch.metadata["input_sha256"]
    assert options["preprocessing_function"] == "load_images"
    assert options["camera_intrinsics"] is None
    assert options["preprocessing"]["resize_mode"] == "fixed_mapping"
    assert batch.metadata["pixel_grid"] == "mapanything-preprocessed"
    assert batch.metadata["pixel_mappings"][0]["source_sha256"] == hashlib.sha256(
        state.path.read_bytes()
    ).hexdigest()


def test_adapter_rejects_image_mutation_during_mapped_inference(adapter_runtime):
    adapter_runtime.mutate = True
    with pytest.raises(ValueError, match="image bytes changed"):
        adapter_runtime.adapter.predict(
            [adapter_runtime.path], config={"record_pixel_mapping": True},
        )


def test_adapter_stops_before_inference_when_input_identity_fails(adapter_runtime, monkeypatch):
    state = adapter_runtime

    def changed_source(*args, **kwargs):
        state.path.write_bytes(b"changed-during-tracing")
        return ()

    monkeypatch.setattr(
        "printforge.foundation_models.pixel_mapping.record_mapanything_pixel_mappings",
        changed_source,
    )
    with pytest.raises(ValueError, match="image bytes changed"):
        state.adapter.predict([state.path], config={"record_pixel_mapping": True})
    assert not state.inference_calls
