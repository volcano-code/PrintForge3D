"""Numerical mask alignment and recovery; these synthetic traces are not model evidence."""
import copy
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    ReconstructionBatch,
    ViewPrediction,
)
from printforge.foundation_models.pixel_mapping import (
    MAPANYTHING_PREPROCESSING_REVISION,
    MAPANYTHING_PREPROCESSING_SOURCE_SHA256,
    pixel_mapping_from_trace,
)
from printforge.object_pipeline import runner
from printforge.object_pipeline.contracts import load_object_job
from printforge.object_pipeline.runner import PipelineConfig, load_prediction_bundle, run_object_job

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

CONFIG = PipelineConfig(voxel_size_m=0.1, truncation_m=0.2,
                        voxel_bounds=((-6, -6, 5), (7, 7, 16)), max_voxels=2000)
SOURCE_X = (1, 3, 5, 7, 9)
SOURCE_Y = (0, 2, 4, 6, 8)


@pytest.fixture
def masked_job(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    for name, color in (("a", (10, 40, 60)), ("b", (90, 40, 60))):
        Image.new("RGB", (11, 9), color).save(root / f"{name}.png")
    mask = np.zeros((9, 11), dtype=np.uint8)
    mask[2:7, 2:9] = 255
    Image.fromarray(mask).save(root / "mask.png")
    manifest = root / "job.json"
    manifest.write_text(json.dumps({
        "schema_version": "printforge-object-job-v1", "job_id": "mapped-plane",
        "object_id": "analytic-plane", "mode": "rgb_only",
        "views": [{"image_id": "a", "image": "a.png", "mask": "mask.png"},
                  {"image_id": "b", "image": "b.png"}],
    }), encoding="utf-8")
    return manifest, tmp_path / "output"


def analytic_mapping(source, index, xs=SOURCE_X, ys=SOURCE_Y):
    # The audit values below are explicit fixture declarations. No upstream
    # preprocessing, model execution, or real-world validation is claimed here.
    return pixel_mapping_from_trace(
        np.asarray(ys, dtype=np.int64)[:, None] * source.image.width
        + np.asarray(xs, dtype=np.int64)[None, :],
        source_index=index, source_sha256=source.image.sha256,
        source_size_wh=(source.image.width, source.image.height), source_mode="RGB",
        preprocessing={
            "source_revision": MAPANYTHING_PREPROCESSING_REVISION,
            "source_files_sha256": MAPANYTHING_PREPROCESSING_SOURCE_SHA256,
            "function": "load_images",
            "options": {"resolution_set": 518, "norm_type": "dinov2", "patch_size": 1,
                        "resize_mode": "fixed_size", "size": [len(xs), len(ys)]},
            "input_intrinsics": None, "processed_intrinsics": None,
        },
        verification={
            "method": "upstream-nearest-id-trace+exact-normalized-rgb",
            "normalized_rgb_sha256": "0" * 64,
            "normalized_rgb_dtype": "float32-le-nchw",
            "processed_intrinsics_verified": False,
            "runtime_versions": {name: "analytic-fixture" for name in
                                 ("numpy", "Pillow", "opencv", "torch")},
        },
    )


def analytic_batch(job, *, xs=SOURCE_X, ys=SOURCE_Y):
    width, height = len(xs), len(ys)
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    camera = np.stack(((u - (width - 1) / 2) / 8,
                       (v - (height - 1) / 2) / 8, np.ones((height, width))), axis=-1)
    views = []
    for index, source in enumerate(job.views):
        pose = np.eye(4)
        pose[0, 3] = index * 0.05
        valid = np.ones((height, width), dtype=bool)
        if index == 0:
            valid[0, 0] = valid[2, 2] = False
        views.append(ViewPrediction(
            str(source.image.path), width, height, np.ones((height, width)),
            confidence=np.full((height, width), 0.75), valid_mask=valid,
            pointmap=camera + pose[:3, 3],
            intrinsics=CameraIntrinsics(8, 8, (width - 1) / 2, (height - 1) / 2, width, height),
            world_from_camera=pose,
        ))
    return ReconstructionBatch("analytic-mask-plane", "world", "meter", tuple(views), metadata={
        "fixture_kind": "analytic_trace_not_model_output",
        "pixel_grid": "mapanything-preprocessed",
        "input_order": [str(view.image.path) for view in job.views],
        "input_sha256": [view.image.sha256 for view in job.views],
        "pixel_mappings": [analytic_mapping(view, index, xs, ys)
                           for index, view in enumerate(job.views)],
    })


def test_processed_mask_preserves_model_invalid_and_raw_predictions_through_recovery(masked_job):
    manifest, output = masked_job
    job = load_object_job(manifest)
    source = analytic_batch(job)
    original_fingerprint = runner._batch_fingerprint(source)
    report = run_object_job(job, output, predictions=source, config=CONFIG)
    assert report["fusion"]["fusion"]["valid_pixel_counts"] == [8, 25]
    preparation = report["fusion"]["object_preparation"]
    alignment = preparation["mask_alignment"]
    assert alignment["recorded_mapping_identity_checked"] is True
    assert alignment["validated_pixel_mappings"] == source.metadata["pixel_mappings"]
    assert alignment["independent_transform_verification"] is False
    assert alignment["raw_predictions_mutated"] is False
    audit = preparation["object_masks"][0]
    for field, expected in {
        "source_foreground_pixels": 35, "sampled_source_pixels": 25,
        "sampled_source_foreground_pixels": 9, "mapped_foreground_pixels": 9,
        "model_valid_pixels": 23, "retained_valid_pixels": 8,
        "model_invalid_foreground_pixels": 1, "excluded_model_valid_pixels": 15,
    }.items():
        assert audit[field] == expected
    assert audit["mapping_sha256"] == source.metadata["pixel_mappings"][0]["mapping_sha256"]
    assert audit["source_mask_sha256"] == job.views[0].mask.sha256
    assert not audit["empty_after_mapping"] and not audit["empty_after_model_intersection"]
    stored = load_prediction_bundle(output / "predictions.npz")
    assert stored.metadata == source.metadata
    for original, raw in zip(source.views, stored.views, strict=True):
        for field in ("depth", "pointmap", "confidence", "valid_mask", "world_from_camera"):
            np.testing.assert_array_equal(getattr(original, field), getattr(raw, field))
    prepared, _ = runner._prepare_object_batch(stored, job)
    with Image.open(job.views[0].mask.path) as image:
        expected = (np.asarray(image) != 0)[np.ix_(SOURCE_Y, SOURCE_X)]
    expected &= source.views[0].valid_mask
    np.testing.assert_array_equal(prepared.views[0].valid_mask, expected)
    assert audit["retained_valid_sha256"] == hashlib.sha256(
        expected.astype(np.uint8).tobytes()
    ).hexdigest()
    raw_bytes = (output / "predictions.npz").read_bytes()
    resumed = run_object_job(job, output, predictions=source, config=CONFIG)
    assert resumed["cache"]["reused_stages"] == ["prediction", "fusion", "mesh", "report"]
    (output / "fusion.npz").unlink()
    recovered = run_object_job(job, output, predictions=source, config=CONFIG)
    assert recovered["cache"]["reused_stages"] == ["prediction"]
    assert recovered["fusion"]["object_preparation"] == preparation
    assert (output / "predictions.npz").read_bytes() == raw_bytes
    assert runner._batch_fingerprint(source) == original_fingerprint
    for field in ("physical_scale_verified", "whole_object_coverage_verified",
                  "surface_accuracy_verified", "printability_verified"):
        assert report[field] is False


@pytest.mark.parametrize("kind,message", [
    ("wrong_index", "source_index"),
    ("wrong_hash", "source_sha256"),
    ("source_size", "source dimensions"),
    ("output_size", "output dimensions"),
    ("out_of_bounds", "index is outside"),
    ("reordered", "source_index"),
    ("unmasked_view_wrong_hash", "source_sha256"),
    ("bad_checksum", "record checksum"),
    ("missing_entry", "one ordered mapping"),
    ("null_mappings", "one ordered mapping"),
])
def test_wrong_processed_mapping_never_falls_back_to_original_grid(masked_job, kind, message):
    manifest, output = masked_job
    source = analytic_batch(load_object_job(manifest))
    metadata = copy.deepcopy(source.metadata)
    # Even an explicit identity label cannot override a malformed supplied map.
    metadata["pixel_grid"] = "original"
    maps = metadata["pixel_mappings"]
    if kind == "wrong_index":
        maps[0]["source_index"] = 1
    elif kind == "wrong_hash":
        maps[0]["source_sha256"] = "0" * 64
    elif kind == "source_size":
        maps[0]["source_size_wh"] = [12, 9]
    elif kind == "output_size":
        maps[0]["output_size_wh"] = [4, 5]
    elif kind == "out_of_bounds":
        maps[0]["source_x"][-1] = 11
    elif kind == "reordered":
        maps.reverse()
    elif kind == "unmasked_view_wrong_hash":
        maps[1]["source_sha256"] = "0" * 64
    elif kind == "bad_checksum":
        maps[0]["mapping_sha256"] = "0" * 64
    elif kind == "missing_entry":
        maps.pop()
    else:
        metadata["pixel_mappings"] = None
    source = replace(source, metadata=metadata)
    with pytest.raises(ValueError, match=message):
        run_object_job(manifest, output, predictions=source, config=CONFIG)
    state = json.loads((output / "state.json").read_text())
    assert state["failed_stage"] == "fusion"
    assert state["stages"]["prediction"]["status"] == "completed"
    assert not (output / "fusion.npz").exists()
    assert not (output / "mesh.npz").exists()


def test_processed_mapping_does_not_override_the_outer_image_order(masked_job):
    manifest, output = masked_job
    source = analytic_batch(load_object_job(manifest))
    metadata = copy.deepcopy(source.metadata)
    metadata["input_order"].reverse()
    with pytest.raises(ValueError, match="input_order"):
        run_object_job(manifest, output, predictions=replace(source, metadata=metadata),
                       config=CONFIG)
    state = json.loads((output / "state.json").read_text())
    assert state["failed_stage"] == "prediction"
    assert "fusion" not in state["stages"]


def test_changed_mask_invalidates_fusion_but_reuses_raw_predictions(masked_job):
    manifest, output = masked_job
    source = analytic_batch(load_object_job(manifest))
    first = run_object_job(manifest, output, predictions=source, config=CONFIG)
    raw_bytes = (output / "predictions.npz").read_bytes()
    Image.new("L", (11, 9), 255).save(manifest.parent / "mask.png")
    second = run_object_job(manifest, output, predictions=source, config=CONFIG)
    assert second["cache"]["reused_stages"] == ["prediction"]
    assert second["cache"]["executed_stages"] == ["fusion", "mesh", "report"]
    assert second["fusion"]["fusion"]["valid_pixel_counts"] == [23, 25]
    assert first["job"]["fingerprint"] != second["job"]["fingerprint"]
    assert (output / "predictions.npz").read_bytes() == raw_bytes


@pytest.mark.parametrize("empty_stage", ["mapping", "intersection"])
def test_empty_foreground_is_reported_without_restoring_model_points(masked_job, empty_stage):
    manifest, output = masked_job
    if empty_stage == "mapping":
        mask = np.zeros((9, 11), dtype=np.uint8)
        mask[8, 10] = 255  # Outside every sampled original x coordinate.
        Image.fromarray(mask).save(manifest.parent / "mask.png")
    source = analytic_batch(load_object_job(manifest))
    if empty_stage == "intersection":
        source = replace(source, views=(replace(source.views[0], valid_mask=np.zeros((5, 5),
                                                                                dtype=bool)),
                                       source.views[1]))
    report = run_object_job(manifest, output, predictions=source, config=CONFIG)
    audit = report["fusion"]["object_preparation"]["object_masks"][0]
    assert audit["source_foreground_pixels"] > 0
    assert audit["empty_after_mapping"] is (empty_stage == "mapping")
    assert audit["empty_after_model_intersection"] is True
    assert report["fusion"]["fusion"]["valid_pixel_counts"] == [0, 25]
    assert report["whole_object_coverage_verified"] is False


def test_preprocessing_config_change_invalidates_prediction_and_downstream(masked_job):
    manifest, output = masked_job
    job = load_object_job(manifest)

    class TraceAdapter:
        def __init__(self):
            self.calls = []

        def predict(self, paths, *, config):
            assert tuple(paths) == tuple(view.image.path for view in job.views)
            self.calls.append(copy.deepcopy(config))
            xs = SOURCE_X if config["fixture_crop"] == 0 else (0, 2, 4, 6, 8)
            return analytic_batch(job, xs=xs)

    adapter = TraceAdapter()
    kwargs = {"adapter": adapter, "adapter_identity": {"backend": "analytic-trace", "rev": 1},
              "config": CONFIG}
    options = {"record_pixel_mapping": True, "fixture_crop": 0}
    first = run_object_job(manifest, output, adapter_config=options, **kwargs)
    same = run_object_job(manifest, output, adapter_config=options, **kwargs)
    changed = run_object_job(manifest, output, adapter_config={**options, "fixture_crop": 1},
                             **kwargs)
    assert len(adapter.calls) == 2
    assert same["cache"]["reused_stages"] == ["prediction", "fusion", "mesh", "report"]
    assert changed["cache"]["reused_stages"] == []
    assert first["prediction"]["model_metadata"]["pixel_mappings"] != (
        changed["prediction"]["model_metadata"]["pixel_mappings"]
    )


def test_pixel_mapping_implementation_is_bound_to_engine_identity():
    identity = runner._engine_identity()
    module = Path(runner.__file__).resolve().parent.parent / "foundation_models/pixel_mapping.py"
    assert identity["source_sha256"]["foundation_models/pixel_mapping.py"] == (
        hashlib.sha256(module.read_bytes()).hexdigest()
    )


def test_model_cli_mapping_cache_reuses_predictions_without_model_runtime(
    masked_job, tmp_path, monkeypatch, capsys,
):
    from printforge.cli import build_parser
    from printforge.foundation_models import pinned_runtime
    from printforge.object_pipeline import cli

    manifest, output = masked_job
    job = load_object_job(manifest)
    config_path = manifest.parent / "fusion.json"
    config_path.write_text(json.dumps(asdict(CONFIG)), encoding="utf-8")
    arguments = ["object-run", "--manifest", str(manifest), "--output", str(output),
                 "--config", str(config_path), "--backend", "mapanything"]
    runtime_paths = [tmp_path / f"absent-{name}" for name in ("source", "torch", "hf")]
    for option, path in zip(("source-dir", "torch-home", "hf-home"), runtime_paths, strict=True):
        arguments.extend([f"--{option}", str(path)])
    parser = build_parser()
    args = parser.parse_args(arguments)
    original_predict = cli._LazyPinnedCPU.predict
    calls = []

    def synthetic_predict(self, paths, *, config, **kwargs):
        # Only the learned model boundary is substituted with an analytic plane.
        # Validation, cache identity, mask application, fusion and mesh are real.
        calls.append(config)
        assert config == {"record_pixel_mapping": True}
        assert tuple(paths) == tuple(view.image.path for view in job.views)
        return analytic_batch(job)

    monkeypatch.setattr(cli._LazyPinnedCPU, "predict", synthetic_predict)
    assert cli.run_object_command(args, parser) == 0
    assert len(calls) == 1
    raw_bytes = (output / "predictions.npz").read_bytes()

    def forbidden_runtime(*args, **kwargs):
        raise AssertionError("a recorded prediction cache must not prepare model assets")

    monkeypatch.setattr(cli._LazyPinnedCPU, "predict", original_predict)
    monkeypatch.setattr(pinned_runtime, "prepare_model_runtime", forbidden_runtime)
    assert cli.run_object_command(args, parser) == 0
    state = json.loads((output / "state.json").read_text())
    assert all(record["attempts"] == 1 for record in state["stages"].values())
    (output / "fusion.npz").unlink()
    assert cli.run_object_command(args, parser) == 0
    state = json.loads((output / "state.json").read_text())
    assert state["stages"]["prediction"]["attempts"] == 1
    assert state["stages"]["fusion"]["attempts"] == 2
    report = json.loads((output / "report.json").read_text())
    assert report["fusion"]["fusion"]["valid_pixel_counts"] == [8, 25]
    assert (output / "predictions.npz").read_bytes() == raw_bytes
    assert not any(path.exists() for path in runtime_paths)
    assert "completed" in capsys.readouterr().out
