"""External sources keep input boundaries and fail closed on changed provenance."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from printforge.datasets import tum_external, tum_manifest
from printforge.evaluation import model_external as module
from printforge.foundation_models import mapanything_adapter
from printforge.foundation_models.contracts import CameraIntrinsics

SCENE = tum_external.EXTERNAL_SCENE_IDS[0]


def _runtime(monkeypatch, tmp_path, family, *, fail=False, extra_pose=False):
    events = []
    manifest = tum_manifest()
    (tmp_path / "groundtruth.txt").write_bytes(b"original metadata only")
    fixture = SimpleNamespace(
        root=tmp_path, manifest=manifest,
        rgb_paths=tuple(tmp_path / f"{i}.png" for i in range(4)),
    )
    monkeypatch.setattr(module, "external_scene_manifest", lambda scene: manifest)
    monkeypatch.setattr(module, "prepare_external_fixture", lambda *a, **k: fixture)
    identity = ((1., 0., 0., 0.), (0., 1., 0., 0.),
                (0., 0., 1., 0.), (0., 0., 0., 1.))
    second = ((1., 0., 0., 1.), (0., 1., 0., 0.),
              (0., 0., 1., 0.), (0., 0., 0., 1.))
    poses = (identity, second, None, None)

    def metric_inputs(source, scene, *, frame_indices):
        assert source == b"original metadata only" and frame_indices == (0, 1, 2, 3)
        events.append("metadata_only")
        return poses, {"baseline_m": 1., "reference_depth_decoded": False}

    monkeypatch.setattr(module, "external_metric_pose_inputs_from_source", metric_inputs)
    monkeypatch.setattr(module, "_provenance", lambda: {
        "working_tree_dirty": False, "source_commit": "a" * 40,
        "checkout_commit": "b" * 40, "python_package_sha256": "c" * 64,
    })
    monkeypatch.setattr(module, "prepare_model_runtime", lambda *a: {})
    monkeypatch.setattr(module, "_projective_residual", lambda view: {})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        hub=SimpleNamespace(set_dir=lambda path: None), manual_seed=lambda seed: None,
        set_num_threads=lambda count: None, set_num_interop_threads=lambda count: None,
        get_num_threads=lambda: 1,
    ))
    encoder = module.model_lock()["encoder_source"]["hub_cache_name"]
    monkeypatch.setitem(sys.modules, "dinov2", SimpleNamespace(
        __file__=str(tmp_path / "torch" / "hub" / encoder / "dinov2" / "__init__.py"),
    ))

    class Adapter:
        model = SimpleNamespace(parameters=lambda: ())

        def __init__(self, **kwargs):
            assert kwargs["device"] == "cpu" and kwargs["local_files_only"] is True

        def predict(self, paths, *, config, camera_intrinsics, **kwargs):
            assert len(paths) == len(camera_intrinsics) == 4
            assert config == {"resize_mode": "fixed_mapping"}
            assert all(k.width == 640 and k.height == 480 for k in camera_intrinsics)
            expected = {"camera_poses": poses, "pose_scale_is_metric": True}
            assert kwargs == (expected if family == "pose_metric" else {})
            events.append("predict")
            if fail:
                raise RuntimeError("deliberate external inference failure")
            conditioning = {"pose_conditioning": {
                "supplied_view_indices": [0, 1], "pose_scale_is_metric": True,
            }}
            return SimpleNamespace(views=tuple(SimpleNamespace(
                image_id=f"image-{i}", width=518, height=392,
                intrinsics=CameraIntrinsics(400, 400, 259, 196, 518, 392),
                world_from_camera=identity,
            ) for i in range(4)), metadata=(
                conditioning if family == "pose_metric" or extra_pose else {}
            ))

    monkeypatch.setattr(mapanything_adapter, "MapAnythingAdapter", Adapter)

    def write(batch, path):
        events.append("save_raw_predictions")
        path.write_bytes(b"raw external model predictions")

    def evaluate(cache, scene, paths, batch, case, output):
        assert events[-1] == "save_raw_predictions"
        events.append("decode_sensor_reference")
        (output / "evaluation.npz").write_bytes(b"sensor reference")
        return {"views": [{
            "depth": {"paired_valid_pixels": 1}, "camera_points": {"paired_valid_pixels": 1},
            "preprocessing_audit": {"rgb_only_and_known_k_pixels_identical": True},
        } for _ in range(4)]}

    monkeypatch.setattr(module, "_write_prediction_bundle", write)
    monkeypatch.setattr(module, "_evaluate_external", evaluate)
    return events


@pytest.mark.parametrize("family", module.EXTERNAL_FAMILIES)
def test_external_sources_only_pass_declared_inputs_and_decode_sensor_after_prediction(
    monkeypatch, tmp_path, family,
):
    events = _runtime(monkeypatch, tmp_path, family)
    report = module.run_external_case(
        tmp_path / "out", tmp_path / "cache", scene_id=SCENE, family=family,
        source_dir=tmp_path, torch_home=tmp_path / "torch", hf_home=tmp_path / "hf",
    )
    assert events == ["metadata_only", "predict", "save_raw_predictions", "decode_sensor_reference"]
    assert report["passed"] is True and report["source_fusion_executed"] is False
    assert report["source_identity_verified_before_fixture"] is True
    assert "github_run_url" not in report["provenance"]
    assert "reconstruction" not in report
    assert report["case"]["case_id"] == f"{family}_518_4v"
    assert {item["file"] for item in report["input_bundles"]} == {
        "metric_inputs.json", "groundtruth.txt",
    }
    separation = report["evaluation"]["pose_input_reference_separation"]
    assert separation["input_view_indices"] == ([0, 1] if family == "pose_metric" else [])
    assert separation["baseline_applied_to_source"] is False


def test_external_failed_prediction_retains_input_metadata_without_sensor_decode(
    monkeypatch, tmp_path,
):
    events = _runtime(monkeypatch, tmp_path, "known_k", fail=True)
    with pytest.raises(RuntimeError, match="deliberate external"):
        module.run_external_case(
            tmp_path / "out", tmp_path, scene_id=SCENE, source_dir=tmp_path,
            torch_home=tmp_path / "torch", hf_home=tmp_path / "hf",
        )
    assert events == ["metadata_only", "predict"]
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["status"] == "failed" and report["model_inference_executed"] is False
    assert (tmp_path / "out" / "groundtruth.txt").is_file()
    assert not (tmp_path / "out" / "evaluation.npz").exists()


def test_external_known_k_rejects_silent_pose_conditioning(monkeypatch, tmp_path):
    _runtime(monkeypatch, tmp_path, "known_k", extra_pose=True)
    report = module.run_external_case(
        tmp_path / "out", tmp_path, scene_id=SCENE, source_dir=tmp_path,
        torch_home=tmp_path / "torch", hf_home=tmp_path / "hf",
    )
    assert report["passed"] is False
    assert report["gates"]["declared_pose_input_scope"] is False


@pytest.mark.parametrize("scene,family", [("cabinet", "known_k"), (SCENE, "rgb")])
def test_external_runner_rejects_other_scopes_before_creating_output(tmp_path, scene, family):
    with pytest.raises(ValueError):
        module.run_external_case(
            tmp_path / "out", tmp_path, scene_id=scene, family=family,
            source_dir=tmp_path, torch_home=tmp_path, hf_home=tmp_path,
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("field,value", [
    ("working_tree_dirty", True), ("working_tree_dirty", None),
    ("working_tree_dirty", 0), ("source_commit", None),
    ("source_commit", "a" * 39), ("source_commit", "g" * 40),
    ("checkout_commit", None), ("checkout_commit", "b" * 41),
    ("python_package_sha256", None), ("python_package_sha256", "c" * 63),
    ("python_package_sha256", "z" * 64),
])
def test_unfrozen_source_identity_fails_before_fixture_runtime_or_inference(
    tmp_path, monkeypatch, field, value,
):
    events = _runtime(monkeypatch, tmp_path, "known_k")
    provenance = module._provenance()
    if value is None:
        del provenance[field]
    else:
        provenance[field] = value
    monkeypatch.setattr(module, "_provenance", lambda: provenance)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid source identity reached fixture/runtime or image work")

    for name in ("prepare_external_fixture", "prepare_model_runtime",
                 "external_metric_pose_inputs_from_source", "_evaluate_external"):
        monkeypatch.setattr(module, name, forbidden)
    with pytest.raises(ValueError, match=field):
        module.run_external_case(
            tmp_path / "out", tmp_path, scene_id=SCENE, source_dir=tmp_path,
            torch_home=tmp_path / "torch", hf_home=tmp_path / "hf",
        )
    assert events == []
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["status"] == "failed" and report["passed"] is False
    assert report["model_inference_executed"] is False
    assert report["source_identity_verified_before_fixture"] is False
    assert report["failure"]["type"] == "ValueError"
    assert field in report["failure"]["message"]
    assert set(path.name for path in (tmp_path / "out").iterdir()) == {"report.json"}


def _sources(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    lock = module.model_lock()
    source = b"".join(f"{1000 + i}.0 {i} 0 0 0 0 0 1\n".encode() for i in range(4))
    manifests = {}
    for scene in tum_external.EXTERNAL_SCENE_IDS:
        manifest = copy.deepcopy(tum_manifest())
        manifest["scene_id"], manifest["sequence"] = scene, f"freiburg3_{scene}"
        for i, frame in enumerate(manifest["frames"]):
            frame["rgb_timestamp"] = frame["depth_timestamp"] = f"{1000 + i}.0"
        manifest["members"]["groundtruth.txt"] = {
            "size_bytes": len(source), "sha256": hashlib.sha256(source).hexdigest(),
        }
        manifests[scene] = manifest
    monkeypatch.setattr(module, "external_scene_manifest", lambda scene: manifests[scene])
    monkeypatch.setattr(tum_external, "external_scene_manifest", lambda scene: manifests[scene])
    provenance = {
        "source_commit": "a" * 40, "checkout_commit": "b" * 40,
        "python_package_sha256": "c" * 64,
        "github_run_url": "https://github.com/example/repo/actions/runs/1",
        "working_tree_dirty": False,
    }
    reports, paths, checked = {}, {}, []
    for scene, manifest in manifests.items():
        camera = manifest["camera"]
        original = [[camera["fx"], 0., camera["cx"]],
                    [0., camera["fy"], camera["cy"]], [0., 0., 1.]]
        calibration = {"fx": 437., "fy": 440., "cx": 259., "cy": 202.,
                       "width": 518, "height": 392, "model": "PINHOLE", "distortion": []}
        processed = [[437., 0., 259.], [0., 440., 202.], [0., 0., 1.]]
        poses, record = tum_external.external_metric_pose_inputs_from_source(source, scene)
        for family in module.EXTERNAL_FAMILIES:
            case = module.external_source_case(family)
            report = {
                "scene_id": scene, "family": family, "case": case,
                "protocol_version": module.EXTERNAL_SOURCE_VERSION,
                "protocol": module.external_source_protocol(),
                "protocol_sha256": module.external_source_protocol_sha256(),
                "provenance": copy.deepcopy(provenance), "dataset_manifest": manifest,
                "status": "completed", "passed": True, "model_inference_executed": True,
                "source_fusion_executed": False, "inference_seconds": 1.,
                "process_peak_rss_bytes": 1024, "random_seed": 0, "torch_threads": 4,
                "metric_inputs": copy.deepcopy(record),
                "runtime": {
                    "sources": {
                        "mapanything": {"revision": lock["source"]["revision"],
                                        "working_tree_clean": True},
                        "dinov2": {"revision": lock["encoder_source"]["revision"],
                                   "working_tree_clean": True},
                    },
                    "versions": lock["runtime_versions"],
                    "checkpoint_repository": lock["checkpoint"]["repository"],
                    "checkpoint_revision": lock["checkpoint"]["revision"],
                    "checkpoint_files": {name: dict(spec, verified=True)
                                         for name, spec in lock["checkpoint"]["files"].items()},
                    "encoder_import_verified": True,
                },
                "evaluation": {
                    "pose_input_reference_separation": module._input_separation(family),
                    "views": [{"preprocessing_audit": {"reference_intrinsics": calibration}}
                              for _ in range(4)],
                    "sensor_provenance": {
                        **{key: manifest[key] for key in (
                            "protocol_version", "dataset", "sequence", "source_kind", "archive",
                            "depth_divisor_per_meter", "pose_convention", "pose_association",
                        )},
                        "selected_members": manifest["members"],
                        "source_intrinsics": camera, "stride": 1, "model_inference": False,
                        "metric_scale_verified": False, "associations": manifest["frames"],
                    },
                },
                "model_metadata": {
                    "checkpoint": lock["checkpoint"]["repository"],
                    "checkpoint_revision": lock["checkpoint"]["revision"],
                    "adapter_source_contract_revision": lock["source"]["revision"],
                    "checkpoint_loading_strict": True, "local_files_only": True,
                    "inference_use_amp": False, "memory_efficient_inference": True,
                    "minibatch_size": 1, "metric_scale_verified": False,
                    "input_modalities": list(case["input_modalities"]),
                    "input_order": [f"image-{i}" for i in range(4)],
                    "input_sha256": [manifest["members"][frame["rgb_path"]]["sha256"]
                                     for frame in manifest["frames"]],
                    "resolution": 518, "resize_mode": "fixed_mapping", "size": None,
                    "norm_type": "dinov2", "mask_edges": True,
                    "preprocessing_function": "preprocess_inputs",
                    "input_intrinsics_are_conditioning_priors": True,
                    "input_intrinsics": [original for _ in range(4)],
                    "input_calibration_shapes_hw": [[480, 640] for _ in range(4)],
                    "processed_shapes_hw": [[392, 518] for _ in range(4)],
                    "processed_input_intrinsics": [processed for _ in range(4)],
                },
                "output_views": [{"image_id": f"image-{i}", "width": 518, "height": 392}
                                 for i in range(4)],
            }
            if family == "pose_metric":
                report["model_metadata"]["pose_conditioning"] = {
                    "input_camera_poses": poses,
                    "processed_camera_poses": [
                        None if pose is None else np.asarray(pose, np.float32).tolist()
                        for pose in poses
                    ],
                    "pose_scale_is_metric": True,
                    "processed_is_metric_scale": [True, True, None, None],
                    "supplied_view_indices": [0, 1], "camera_convention": "OpenCV cam2world",
                    "output_poses_are_predictions": True,
                }
            path = tmp_path / scene / family / "report.json"
            path.parent.mkdir(parents=True)
            (path.parent / "groundtruth.txt").write_bytes(source)
            (path.parent / "metric_inputs.json").write_text(json.dumps(record))
            report["input_bundles"] = [module._bundle_digest(path.parent / name)
                                       for name in ("metric_inputs.json", "groundtruth.txt")]
            key = scene, case["case_id"]
            reports[key], paths[key] = report, path
            path.write_text(json.dumps(report))

    def check_bundle(path, report, *, include_all_views):
        assert include_all_views is True
        checked.append((report["scene_id"], report["case"]["case_id"]))
        return []

    monkeypatch.setattr(module, "_load_case", check_bundle)
    return reports, paths, provenance, checked


def test_validator_requires_all_four_sources_and_verifies_every_bundle(tmp_path, monkeypatch):
    reports, paths, provenance, checked = _sources(tmp_path, monkeypatch)
    raw, native, actual_paths, records, checks = module.validate_external_sources(
        tmp_path, provenance,
    )
    assert len(raw) == len(native) == 2 and actual_paths == paths
    assert set(records) == set(reports) == set(checked)
    assert checks["validated_prediction_reference_npz_count"] == 8
    assert checks["training_holdout_established"] is False
    for scene in tum_external.EXTERNAL_SCENE_IDS:
        assert records[(scene, "known_k_518_4v")] == records[(scene, "pose_metric_518_4v")]


@pytest.mark.parametrize("corruption,message", [
    ("missing", "incomplete"), ("duplicate", "duplicate"), ("unknown_case", "unexpected"),
    ("family", "fixed protocol"), ("protocol", "fixed protocol"),
    ("source", "source/package/checkout/run"), ("failed", "inference"),
    ("runtime", "pinned sources"), ("manifest", "committed scene"),
    ("rgb_hash", "RGB input identities"), ("calibration", "processed K"),
    ("output_identity", "image identity"), ("metric_input", "checksum mismatch"),
    ("trajectory", "checksum mismatch"), ("pose_flag", "metric flags"),
    ("later_pose", "metric flags"), ("known_k_pose", "must not receive"),
    ("separation", "stay separated"), ("source_fusion", "unmodified-source"),
])
def test_external_validator_rejects_changed_inventory_identity_or_inputs(
    tmp_path, monkeypatch, corruption, message,
):
    reports, paths, provenance, _ = _sources(tmp_path, monkeypatch)
    key = (SCENE, "known_k_518_4v" if corruption == "known_k_pose" else "pose_metric_518_4v")
    report, path = reports[key], paths[key]
    if corruption == "missing":
        path.unlink()
    elif corruption == "duplicate":
        (tmp_path / "report.json").write_bytes(path.read_bytes())
    elif corruption == "unknown_case":
        report["case"]["case_id"] = "rgb_518_4v"
    elif corruption == "family":
        report["family"] = "known_k"
    elif corruption == "protocol":
        report["protocol"]["source_fusion_executed"] = True
    elif corruption == "source":
        report["provenance"]["checkout_commit"] = "d" * 40
    elif corruption == "failed":
        report["passed"] = False
    elif corruption == "runtime":
        report["runtime"]["encoder_import_verified"] = False
    elif corruption == "manifest":
        report["dataset_manifest"] = dict(report["dataset_manifest"], sequence="changed")
    elif corruption == "rgb_hash":
        report["model_metadata"]["input_sha256"][0] = "0" * 64
    elif corruption == "calibration":
        report["model_metadata"]["processed_input_intrinsics"][0][0][0] += 1
    elif corruption == "output_identity":
        report["output_views"][3]["image_id"] = "substituted"
    elif corruption == "metric_input":
        (path.parent / "metric_inputs.json").write_text("{}")
    elif corruption == "trajectory":
        (path.parent / "groundtruth.txt").write_bytes(b"substituted trajectory")
    elif corruption == "pose_flag":
        report["model_metadata"]["pose_conditioning"]["pose_scale_is_metric"] = False
    elif corruption == "later_pose":
        conditioning = report["model_metadata"]["pose_conditioning"]
        conditioning["processed_camera_poses"][2] = conditioning["processed_camera_poses"][0]
    elif corruption == "known_k_pose":
        report["model_metadata"]["pose_conditioning"] = {}
    elif corruption == "separation":
        report["evaluation"]["pose_input_reference_separation"]["evaluation_timestamp"] = "rgb"
    elif corruption == "source_fusion":
        report["source_fusion_executed"] = True
    if corruption != "missing":
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=message):
        module.validate_external_sources(tmp_path, provenance)


def test_external_validator_rederives_record_even_when_sidecar_hash_is_updated(
    tmp_path, monkeypatch,
):
    reports, paths, provenance, _ = _sources(tmp_path, monkeypatch)
    key = SCENE, "known_k_518_4v"
    report, path = reports[key], paths[key]
    report["metric_inputs"]["baseline_m"] *= 2
    (path.parent / "metric_inputs.json").write_text(json.dumps(report["metric_inputs"]))
    report["input_bundles"] = [module._bundle_digest(path.parent / name)
                               for name in ("metric_inputs.json", "groundtruth.txt")]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="pinned RGB-time trajectory"):
        module.validate_external_sources(tmp_path, provenance)
