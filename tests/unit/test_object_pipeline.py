"""Array-to-surface and recovery tests; fixtures are analytic, not model benchmarks."""
import json
from dataclasses import replace
from itertools import product
from math import dist

import pytest

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    ReconstructionBatch,
    ViewPrediction,
)
from printforge.fusion.weighted_tsdf import TSDFObservation, VoxelGrid, WeightedTSDF
from printforge.object_pipeline import runner
from printforge.object_pipeline.contracts import load_object_job
from printforge.object_pipeline.runner import (
    PipelineConfig,
    load_prediction_bundle,
    run_object_job,
    save_prediction_bundle,
)

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")

CONFIG = PipelineConfig(voxel_size_m=0.1, truncation_m=0.2,
                        voxel_bounds=((-6, -6, 5), (7, 7, 16)), max_voxels=2000)


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    for name, color in (("a", (10, 40, 60)), ("b", (90, 40, 60))):
        Image.new("RGB", (9, 9), color).save(root / f"{name}.png")
    document = {
        "schema_version": "printforge-object-job-v1", "job_id": "plane-01",
        "object_id": "analytic-plane", "mode": "rgb_only",
        "views": [{"image_id": name, "image": f"{name}.png"} for name in ("a", "b")],
    }
    path = root / "job.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path, tmp_path / "output"


def analytic_batch(*, depth=1.0, translation=0.05, unit="meter", size=9, ids=("a", "b")):
    views = []
    for index, image_id in enumerate(ids):
        pose = np.eye(4)
        pose[0, 3] = index * translation
        views.append(ViewPrediction(
            image_id, size, size, np.full((size, size), depth, dtype=np.float64),
            confidence=np.full((size, size), 0.75), valid_mask=np.ones((size, size), dtype=bool),
            intrinsics=CameraIntrinsics(8, 8, (size - 1) / 2, (size - 1) / 2, size, size),
            world_from_camera=pose,
        ))
    return ReconstructionBatch(
        "analytic-test-plane", "world", unit, tuple(views),
        metadata={"fixture_kind": "analytic", "metric_scale_verified": False},
    )


class CountingAdapter:
    """Produces an analytic plane to test adapter routing, not model quality."""

    def __init__(self):
        self.calls = 0
        self.cameras = None

    def predict(self, paths, *, config, camera_intrinsics=None):
        self.calls += 1
        self.cameras = camera_intrinsics
        return analytic_batch(ids=tuple(str(path) for path in paths))


def invoke_adapter(inputs, adapter, **kwargs):
    manifest, output = inputs
    return run_object_job(manifest, output, adapter=adapter,
                          adapter_identity={"name": "analytic-test", "revision": "1"},
                          config=kwargs.pop("config", CONFIG), **kwargs)


def read_state(output):
    return json.loads((output / "state.json").read_text())


def edit_manifest(path, update):
    document = json.loads(path.read_text())
    update(document)
    path.write_text(json.dumps(document), encoding="utf-8")


def test_numeric_batch_reaches_actual_plane_mesh_and_keeps_quality_unverified(inputs):
    manifest, output = inputs
    report = run_object_job(manifest, output, predictions=analytic_batch(), config=CONFIG)
    assert report["status"] == "completed" and report["usable_mesh"]
    assert report["mesh"]["topology"]["face_count"] > 0
    assert not report["mesh"]["topology"]["watertight"]
    with np.load(output / "mesh.npz", allow_pickle=False) as mesh:
        assert np.allclose(mesh["vertices"][:, 2], 1.0, rtol=0, atol=1e-12)
        assert len(mesh["faces"]) > 0
    assert (output / "mesh.obj").read_text().count("\nf ") > 0
    assert report["physical_scale_verified"] is False
    assert report["printability_verified"] is False
    assert report["surface_accuracy_verified"] is False
    assert report["prediction"]["adapter_predict_executed"] is False
    assert report["engine"]["runtime"]["numpy"] == np.__version__
    assert "object_pipeline/runner.py" in report["engine"]["source_sha256"]
    assert all(value["status"] == "completed" for value in read_state(output)["stages"].values())


def test_bundle_roundtrip_preserves_array_values_units_frames_and_metadata(tmp_path):
    source = analytic_batch(depth=1000, translation=50, unit="millimeter")
    path = save_prediction_bundle(source, tmp_path / "prediction.npz")
    loaded = load_prediction_bundle(path)
    assert loaded.backend == source.backend
    assert loaded.length_unit == source.length_unit
    assert loaded.metadata == source.metadata
    for original, recovered in zip(source.views, loaded.views, strict=True):
        assert recovered.intrinsics == original.intrinsics
        assert recovered.world_from_camera == original.world_from_camera
        assert recovered.depth_convention == original.depth_convention
        assert np.array_equal(recovered.depth, original.depth)
        assert np.array_equal(recovered.valid_mask, original.valid_mask)


def test_legacy_npz_needs_explicit_metadata_and_can_replay_existing_model_format(inputs):
    manifest, output = inputs
    source = analytic_batch()
    arrays = runner._prediction_values(source)
    arrays.pop("metadata_json")
    path = manifest.parent / "legacy.npz"
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="explicit metadata"):
        load_prediction_bundle(path)
    metadata = {"backend": source.backend, "coordinate_frame": "world", "length_unit": "meter",
                "depth_convention": "camera_z", "image_ids": ["a", "b"],
                "metadata": {"source": "analytic_test_legacy_format"}}
    report = run_object_job(manifest, output, prediction_npz=path,
                            prediction_metadata=metadata, config=CONFIG)
    assert report["usable_mesh"]
    assert report["prediction"]["source"]["kind"] == "external_npz"


def test_numpy_object_payloads_are_never_unpickled(tmp_path):
    path = tmp_path / "object.npz"
    np.savez(path, malicious=np.asarray([{"unexpected": "python_object"}], dtype=object))
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        load_prediction_bundle(path)


def test_resuming_completed_task_avoids_adapter_and_preserves_artifacts(inputs):
    adapter = CountingAdapter()
    invoke_adapter(inputs, adapter)
    before = {path.name: path.read_bytes() for path in inputs[1].glob("*.npz")}
    resumed = invoke_adapter(inputs, adapter)
    assert adapter.calls == 1
    assert resumed["cache"]["reused_stages"] == ["prediction", "fusion", "mesh", "report"]
    assert before == {path.name: path.read_bytes() for path in inputs[1].glob("*.npz")}
    assert all(value["attempts"] == 1 for value in read_state(inputs[1])["stages"].values())


def test_fusion_and_mesh_configuration_changes_reuse_only_compatible_stages(inputs):
    adapter = CountingAdapter()
    invoke_adapter(inputs, adapter)
    changed = replace(CONFIG, max_depth_m=2.0)
    fused = invoke_adapter(inputs, adapter, config=changed)
    assert fused["cache"]["reused_stages"] == ["prediction"]
    mesh = invoke_adapter(inputs, adapter, config=replace(changed, min_weight=0.5))
    assert mesh["cache"]["reused_stages"] == ["prediction", "fusion"]
    assert adapter.calls == 1


@pytest.mark.parametrize("name,stage", [
    ("predictions.npz", "prediction"), ("prediction.json", "prediction"),
    ("fusion.npz", "fusion"), ("fusion.json", "fusion"),
    ("raw_mesh.npz", "mesh"), ("mesh.npz", "mesh"), ("mesh.json", "mesh"), ("mesh.obj", "mesh"),
    ("report.json", "report"),
])
def test_every_missing_required_or_exported_artifact_invalidates_its_stage(inputs, name, stage):
    adapter = CountingAdapter()
    invoke_adapter(inputs, adapter)
    (inputs[1] / name).unlink()
    resumed = invoke_adapter(inputs, adapter)
    stages = ["prediction", "fusion", "mesh", "report"]
    assert resumed["cache"]["executed_stages"] == stages[stages.index(stage):]
    assert (inputs[1] / name).is_file()
    assert adapter.calls == (2 if stage == "prediction" else 1)


def test_same_size_artifact_corruption_recomputes_fusion_and_downstream(inputs):
    adapter = CountingAdapter()
    invoke_adapter(inputs, adapter)
    path = inputs[1] / "fusion.npz"
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    path.write_bytes(content)
    resumed = invoke_adapter(inputs, adapter)
    assert resumed["cache"]["reused_stages"] == ["prediction"]
    assert adapter.calls == 1
    assert resumed["usable_mesh"]


def test_failed_mesh_is_checkpointed_and_retry_reuses_completed_fusion(inputs, monkeypatch):
    adapter = CountingAdapter()
    extract = runner.extract_surface

    def interrupt(*args, **kwargs):
        raise RuntimeError("simulated extraction interruption")

    monkeypatch.setattr(runner, "extract_surface", interrupt)
    with pytest.raises(RuntimeError, match="interruption"):
        invoke_adapter(inputs, adapter)
    state = read_state(inputs[1])
    assert state["status"] == "failed" and state["failed_stage"] == "mesh"
    assert state["stages"]["fusion"]["status"] == "completed"
    failure = json.loads((inputs[1] / "report.json").read_text())
    assert failure["status"] == "failed" and failure["usable_mesh"] is False
    monkeypatch.setattr(runner, "extract_surface", extract)
    report = invoke_adapter(inputs, adapter)
    assert report["cache"]["reused_stages"] == ["prediction", "fusion"]
    assert adapter.calls == 1
    assert read_state(inputs[1])["stages"]["mesh"]["attempts"] == 2


def test_running_checkpoint_after_process_death_is_retried(inputs):
    adapter = CountingAdapter()
    invoke_adapter(inputs, adapter)
    state = read_state(inputs[1])
    state["status"] = "running"
    state["stages"]["mesh"]["status"] = "running"
    (inputs[1] / "state.json").write_text(json.dumps(state))
    report = invoke_adapter(inputs, adapter)
    assert report["cache"]["reused_stages"] == ["prediction", "fusion"]
    assert adapter.calls == 1


def test_engine_source_or_runtime_identity_change_invalidates_all_stages(inputs, monkeypatch):
    adapter = CountingAdapter()
    invoke_adapter(inputs, adapter)
    identity = runner._engine_identity()
    identity["sha256"] = "different_engine_digest"
    monkeypatch.setattr(runner, "_engine_identity", lambda: identity)
    report = invoke_adapter(inputs, adapter)
    assert report["cache"]["reused_stages"] == []
    assert adapter.calls == 2


def test_changed_prediction_bytes_invalidate_source_and_actual_geometry(inputs):
    manifest, output = inputs
    path = manifest.parent / "predictions.npz"
    save_prediction_bundle(analytic_batch(), path)
    run_object_job(manifest, output, prediction_npz=path, config=CONFIG)
    save_prediction_bundle(analytic_batch(depth=1.2), path)
    report = run_object_job(manifest, output, prediction_npz=path, config=CONFIG)
    assert report["cache"]["reused_stages"] == []
    with np.load(output / "mesh.npz") as mesh:
        assert np.allclose(mesh["vertices"][:, 2], 1.2, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", ["measured_baseline", "reference_assisted_benchmark"])
def test_baseline_scaling_changes_depth_and_poses_but_does_not_certify_scale(inputs, mode):
    manifest, output = inputs
    edit_manifest(manifest, lambda d: d.update(
        mode=mode, scale={"image_ids": ["a", "b"], "baseline_m": 0.05,
                         "measurement_source": "analytic-test supplied camera baseline"},
    ))
    batch = analytic_batch(depth=2, translation=0.1, unit="unknown")
    report = run_object_job(manifest, output, predictions=batch, config=CONFIG)
    alignment = report["fusion"]["object_preparation"]["baseline_alignment"]
    assert alignment["scale_to_metre"] == 0.5
    assert report["physical_scale_verified"] is False
    assert report["reference_assisted_benchmark"] is (mode == "reference_assisted_benchmark")
    assert report["fusion"]["fusion"]["metric_scale_verified"] is False
    with np.load(output / "mesh.npz") as mesh:
        assert np.allclose(mesh["vertices"][:, 2], 1.0, rtol=0, atol=1e-12)
    assert batch.views[0].depth[0, 0] == 2.0
    assert batch.views[1].world_from_camera[0][3] == 0.1


def test_millimetre_input_has_metre_surface_without_scale_promotion(inputs):
    manifest, output = inputs
    report = run_object_job(
        manifest, output, config=CONFIG,
        predictions=analytic_batch(depth=1000, translation=50, unit="millimeter"),
    )
    assert report["fusion"]["fusion"]["normalization"]["unit_scale_to_metre"] == 0.001
    with np.load(output / "mesh.npz") as mesh:
        assert np.allclose(mesh["vertices"][:, 2], 1.0, rtol=0, atol=1e-12)
    assert not report["physical_scale_verified"]


def test_unknown_unit_without_baseline_fails_and_is_recoverable(inputs):
    manifest, output = inputs
    with pytest.raises(ValueError, match="explicit metre"):
        run_object_job(manifest, output, predictions=analytic_batch(unit="unknown"), config=CONFIG)
    assert read_state(output)["failed_stage"] == "fusion"
    report = run_object_job(manifest, output, predictions=analytic_batch(), config=CONFIG)
    assert report["usable_mesh"]


def test_source_mask_is_applied_and_unknown_model_resize_is_rejected(inputs):
    manifest, output = inputs
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[2:7, 2:7] = 255
    Image.fromarray(mask).save(manifest.parent / "mask.png")
    edit_manifest(manifest, lambda d: d["views"][0].update(mask="mask.png"))
    source = replace(analytic_batch(), metadata={"pixel_grid": "original"})
    report = run_object_job(manifest, output, predictions=source, config=CONFIG)
    assert report["fusion"]["fusion"]["valid_pixel_counts"] == [25, 81]
    audit = report["fusion"]["object_preparation"]["mask_alignment"]
    assert audit["original_dimensions_checked"] is True
    assert audit["identity_transform_source"] == "prediction_metadata_declaration"
    assert audit["independent_transform_verification"] is False
    with pytest.raises(ValueError, match="unknown model resize/crop"):
        run_object_job(manifest, output, config=CONFIG,
                       predictions=replace(analytic_batch(size=5), metadata=source.metadata))


@pytest.mark.parametrize("pixel_grid", [None, "shifted"])
def test_equal_dimensions_do_not_authorize_mask_alignment(inputs, pixel_grid):
    manifest, output = inputs
    Image.new("L", (9, 9), 255).save(manifest.parent / "mask.png")
    edit_manifest(manifest, lambda d: d["views"][0].update(mask="mask.png"))
    source = replace(analytic_batch(), metadata={"pixel_grid": pixel_grid})
    with pytest.raises(ValueError, match="equal image dimensions alone"):
        run_object_job(manifest, output, predictions=source, config=CONFIG)
    assert read_state(output)["failed_stage"] == "fusion"


def test_raw_and_split_meshes_retain_identical_ordered_triangles(tmp_path):
    # Two analytic tangent spheres have a real disconnected vertex fan at x=0.
    # This exercises actual TSDF extraction and index splitting, without model inference.
    config = PipelineConfig(voxel_size_m=0.25, truncation_m=0.75,
                            origin_m=(-0.125,) * 3, split_vertex_fans=True)
    grid = VoxelGrid(config.voxel_size_m, config.origin_m)
    volume = WeightedTSDF(config.truncation_m, grid=grid)
    volume.integrate(TSDFObservation(
        index, min(dist(grid.center(index), (-1, 0, 0)),
                   dist(grid.center(index), (1, 0, 0))) - 1, 1,
    ) for index in product(range(-10, 11), repeat=3))
    runner._save_volume(volume, tmp_path / "fusion.npz")
    artifacts = runner._mesh_stage(tmp_path, config)
    assert {"raw_mesh.npz", "mesh.npz", "mesh.json", "mesh.obj"} == artifacts
    with (np.load(tmp_path / "raw_mesh.npz") as raw,
          np.load(tmp_path / "mesh.npz") as derived):
        assert len(derived["vertices"]) == len(raw["vertices"]) + 1
        assert not np.array_equal(raw["faces"], derived["faces"])
        assert np.array_equal(raw["vertices"][raw["faces"]],
                              derived["vertices"][derived["faces"]])
    report = json.loads((tmp_path / "mesh.json").read_text())
    assert report["raw_topology"]["non_manifold_vertex_count"] == 1
    assert report["topology"]["non_manifold_vertex_count"] == 0
    assert report["vertex_fan_split"]["added_vertex_count"] == 1
    assert report["printability_verified"] is False


def test_prediction_order_and_input_hashes_must_match_declared_images(inputs):
    manifest, output = inputs
    with pytest.raises(ValueError, match="identities and ordering"):
        run_object_job(manifest, output, predictions=analytic_batch(ids=("b", "a")), config=CONFIG)
    source = replace(analytic_batch(), metadata={"input_sha256": ["wrong", "wrong"]})
    with pytest.raises(ValueError, match="input_sha256"):
        run_object_job(manifest, output, predictions=source, config=CONFIG)


def test_calibration_reaches_adapter_as_separate_keyword_and_is_hashed(inputs):
    manifest, _ = inputs
    calibration = {"fx": 8, "fy": 8, "cx": 4, "cy": 4, "width": 9, "height": 9}
    edit_manifest(manifest, lambda d: [view.update(intrinsics=calibration) for view in d["views"]])
    adapter = CountingAdapter()
    invoke_adapter(inputs, adapter)
    assert adapter.cameras == (CameraIntrinsics(**calibration),) * 2
    calibration["fx"] = 9
    edit_manifest(manifest, lambda d: [view.update(intrinsics=calibration) for view in d["views"]])
    invoke_adapter(inputs, adapter)
    assert adapter.calls == 2


def test_changed_inputs_cannot_be_used_through_a_previously_loaded_job(inputs):
    manifest, output = inputs
    job = load_object_job(manifest)
    Image.new("RGB", (9, 9), (11, 40, 60)).save(job.views[0].image.path)
    with pytest.raises(ValueError, match="input changed"):
        run_object_job(job, output, predictions=analytic_batch(), config=CONFIG)
    assert not (output / "state.json").exists()


def test_empty_surface_is_reported_without_obj_or_false_geometry_acceptance(inputs):
    manifest, output = inputs
    report = run_object_job(manifest, output, predictions=analytic_batch(depth=0), config=CONFIG)
    assert report["status"] == "completed"
    assert report["usable_mesh"] is False and report["mesh"]["topology"]["face_count"] == 0
    assert not (output / "mesh.obj").exists()
    assert report["mesh"]["export_rejection"] == "empty_or_nonmanifold_surface"


def test_concurrent_writer_is_rejected_without_overwriting_state(inputs):
    manifest, output = inputs
    output.mkdir()
    with runner._task_lock(output), pytest.raises(RuntimeError, match="another process"):
        run_object_job(manifest, output, predictions=analytic_batch(), config=CONFIG)
    assert not (output / "state.json").exists()


@pytest.mark.parametrize("filename", ["state.json", "report.json", "predictions.npz", "mesh.obj"])
def test_output_symlinks_never_overwrite_external_files(inputs, tmp_path, filename):
    manifest, output = inputs
    output.mkdir()
    victim = tmp_path / "external-file"
    victim.write_text("keep me", encoding="utf-8")
    (output / filename).symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        run_object_job(manifest, output, predictions=analytic_batch(), config=CONFIG)
    assert victim.read_text() == "keep me"


def test_corrupt_state_cannot_follow_traversal_artifact_paths(inputs):
    adapter = CountingAdapter()
    invoke_adapter(inputs, adapter)
    state = read_state(inputs[1])
    state["stages"]["prediction"]["artifacts"]["../outside"] = {"sha256": "bad", "size_bytes": 0}
    (inputs[1] / "state.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="unsafe artifact"):
        invoke_adapter(inputs, adapter)
    assert adapter.calls == 1


def test_existing_artifacts_without_state_are_not_overwritten(inputs):
    manifest, output = inputs
    output.mkdir()
    (output / "mesh.obj").write_text("user data", encoding="utf-8")
    with pytest.raises(ValueError, match="without a state"):
        run_object_job(manifest, output, predictions=analytic_batch(), config=CONFIG)
    assert (output / "mesh.obj").read_text() == "user data"


@pytest.mark.parametrize("kwargs", [
    {"voxel_size_m": 0}, {"truncation_m": float("inf")}, {"min_weight": -1},
    {"fusion_stride": True}, {"max_voxels": 1.5}, {"method": "unrecorded"},
    {"origin_m": (0, 0, float("nan"))}, {"voxel_bounds": ((0, 0, 0), (0, 1, 1))},
    {"voxel_bounds": ((0, 0, 0), (1.5, 1, 1))}, {"max_depth_m": "1"},
])
def test_invalid_pipeline_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PipelineConfig(**kwargs)
