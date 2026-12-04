import json
import sys
from types import SimpleNamespace

import pytest

from printforge.datasets import tum_manifest
from printforge.evaluation import model_metric
from printforge.foundation_models import mapanything_adapter
from printforge.foundation_models.contracts import CameraIntrinsics


def _runtime(monkeypatch, tmp_path, *, prediction_error=False, wrong_priors=False):
    from printforge.datasets import tum_scenes
    from printforge.evaluation import metric_inputs

    events = []
    manifest = tum_manifest()
    (tmp_path / "groundtruth.txt").write_bytes(b"test original pose metadata")
    fixture = SimpleNamespace(
        root=tmp_path, manifest=manifest,
        rgb_paths=tuple(tmp_path / f"{i}.png" for i in range(4)),
    )
    monkeypatch.setattr(tum_scenes, "prepare_scene_fixture", lambda *a, **kw: fixture)
    identity = ((1., 0., 0., 0.), (0., 1., 0., 0.),
                (0., 0., 1., 0.), (0., 0., 0., 1.))
    second = ((1., 0., 0., 1.), (0., 1., 0., 0.),
              (0., 0., 1., 0.), (0., 0., 0., 1.))

    def pose_inputs(cache, scene, *, frame_indices, download):
        assert download is False
        events.append(("pose_metadata_only",))
        poses = (identity, second) + (None,) * (len(frame_indices) - 2)
        if wrong_priors:
            poses = (None,) * len(frame_indices)
        return poses, {"depth_decoded": False, "pose_timestamp": "rgb", "baseline_m": 1.}

    monkeypatch.setattr(metric_inputs, "load_metric_pose_inputs", pose_inputs)
    monkeypatch.setattr(model_metric, "_provenance", lambda: {"testing": True})
    monkeypatch.setattr(model_metric, "prepare_model_runtime", lambda *a: {})
    monkeypatch.setattr(model_metric, "_projective_residual", lambda view: {})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        hub=SimpleNamespace(set_dir=lambda path: None), manual_seed=lambda seed: None,
        set_num_threads=lambda count: None, set_num_interop_threads=lambda count: None,
        get_num_threads=lambda: 1,
    ))
    encoder = model_metric.model_lock()["encoder_source"]["hub_cache_name"]
    monkeypatch.setitem(sys.modules, "dinov2", SimpleNamespace(
        __file__=str(tmp_path / "torch" / "hub" / encoder / "dinov2" / "__init__.py"),
    ))

    class Adapter:
        model = SimpleNamespace(parameters=lambda: ())

        def __init__(self, **kwargs):
            assert kwargs["device"] == "cpu" and kwargs["local_files_only"] is True

        def predict(self, paths, *, config, camera_intrinsics, camera_poses,
                    pose_scale_is_metric):
            assert config == {"resize_mode": "fixed_mapping"}
            assert len(camera_intrinsics) == len(paths) == len(camera_poses)
            assert camera_poses[:2] == (identity, second)
            assert all(pose is None for pose in camera_poses[2:])
            assert all(k.width == 640 and k.height == 480 for k in camera_intrinsics)
            events.append(("predict", len(paths), pose_scale_is_metric))
            if prediction_error:
                raise RuntimeError("deliberate native inference failure")
            view = SimpleNamespace(
                image_id="test", width=518, height=392,
                intrinsics=CameraIntrinsics(400, 400, 259, 196, 518, 392),
                world_from_camera=identity,
            )
            return SimpleNamespace(views=(view,) * len(paths), metadata={
                "pose_conditioning": {"supplied_view_indices": (0, 1),
                                      "pose_scale_is_metric": pose_scale_is_metric},
            })

    monkeypatch.setattr(mapanything_adapter, "MapAnythingAdapter", Adapter)

    def write(batch, path):
        events.append(("save_raw_predictions",))
        path.write_bytes(b"raw native prediction bundle")

    def evaluate(cache, scene_id, paths, batch, case, output):
        assert any(event[0] == "predict" for event in events)
        events.append(("decode_sensor_reference",))
        (output / "evaluation.npz").write_bytes(b"sensor references")
        return {"views": [{
            "depth": {"paired_valid_pixels": 1},
            "camera_points": {"paired_valid_pixels": 1},
            "preprocessing_audit": {"rgb_only_and_known_k_pixels_identical": True},
        }] * len(paths)}

    monkeypatch.setattr(model_metric, "_write_prediction_bundle", write)
    monkeypatch.setattr(model_metric, "_evaluate_captured", evaluate)
    # Empty geometry is a retained outcome rather than a new quality gate.
    monkeypatch.setattr(model_metric, "_fuse_predictions", lambda *a: {
        "raw_topology": {"face_count": 0},
    })
    return events


@pytest.mark.parametrize("count", [2, 4])
@pytest.mark.parametrize("mode,metric", [("pose_geometry_only", False), ("pose_metric", True)])
def test_only_declared_pose_inputs_precede_inference_depth_stays_after(
    monkeypatch, tmp_path, count, mode, metric,
):
    events = _runtime(monkeypatch, tmp_path)
    report = model_metric.run_metric_case(
        tmp_path / "out", tmp_path / "cache", scene_id="cabinet",
        case_id=f"{mode}_518_{count}v", source_dir=tmp_path,
        torch_home=tmp_path / "torch", hf_home=tmp_path / "hf",
    )
    assert events == [
        ("pose_metadata_only",), ("predict", count, metric),
        ("save_raw_predictions",), ("decode_sensor_reference",),
    ]
    assert report["passed"] is True and report["status"] == "completed"
    assert report["reconstruction"]["raw_topology"]["face_count"] == 0
    assert {b["file"] for b in report["input_bundles"]} == {
        "metric_inputs.json", "groundtruth.txt",
    }
    assert (tmp_path / "out" / "groundtruth.txt").read_bytes() == (
        tmp_path / "groundtruth.txt"
    ).read_bytes()
    separation = report["evaluation"]["pose_input_reference_separation"]
    assert separation["pose_free_view_indices"] == ([] if count == 2 else [2, 3])
    assert separation["sensor_depth_decoded_after_inference"] is True


def test_failed_inference_retains_inputs_and_never_decodes_reference(monkeypatch, tmp_path):
    events = _runtime(monkeypatch, tmp_path, prediction_error=True)
    with pytest.raises(RuntimeError, match="deliberate native"):
        model_metric.run_metric_case(
            tmp_path / "out", tmp_path / "cache", scene_id="cabinet",
            case_id="pose_metric_518_4v", source_dir=tmp_path,
            torch_home=tmp_path / "torch", hf_home=tmp_path / "hf",
        )
    assert events == [("pose_metadata_only",), ("predict", 4, True)]
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["status"] == "failed" and report["model_inference_executed"] is False
    assert (tmp_path / "out" / "metric_inputs.json").is_file()
    assert not (tmp_path / "out" / "evaluation.npz").exists()


def test_malformed_input_scope_rejected_before_loading_model(monkeypatch, tmp_path):
    events = _runtime(monkeypatch, tmp_path, wrong_priors=True)
    with pytest.raises(ValueError, match="exactly first-pair"):
        model_metric.run_metric_case(
            tmp_path / "out", tmp_path / "cache", scene_id="cabinet",
            case_id="pose_metric_518_4v", source_dir=tmp_path,
            torch_home=tmp_path / "torch", hf_home=tmp_path / "hf",
        )
    assert events == [("pose_metadata_only",)]
