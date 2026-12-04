import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from printforge.datasets import tum_manifest
from printforge.evaluation import model_captured
from printforge.evaluation.captured_protocol import captured_case
from printforge.foundation_models import mapanything_adapter
from printforge.foundation_models.contracts import CameraIntrinsics


def _runtime(monkeypatch, tmp_path, *, predict_error=False):
    events = []
    manifest = tum_manifest()
    fixture = SimpleNamespace(
        manifest=manifest, rgb_paths=tuple(tmp_path / f"{i}.png" for i in range(4)),
    )
    import printforge.datasets.tum_scenes as scenes

    monkeypatch.setattr(scenes, "prepare_scene_fixture", lambda *a, **kw: fixture)
    monkeypatch.setattr(model_captured, "_provenance", lambda: {"testing": True})
    monkeypatch.setattr(model_captured, "prepare_model_runtime", lambda *a: {})
    monkeypatch.setattr(model_captured, "_projective_residual", lambda view: {})
    torch = SimpleNamespace(
        hub=SimpleNamespace(set_dir=lambda path: None), manual_seed=lambda seed: None,
        set_num_threads=lambda count: None, set_num_interop_threads=lambda count: None,
        get_num_threads=lambda: 1,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    encoder = model_captured.model_lock()["encoder_source"]["hub_cache_name"]
    monkeypatch.setitem(sys.modules, "dinov2", SimpleNamespace(
        __file__=str(tmp_path / "torch" / "hub" / encoder / "dinov2" / "__init__.py"),
    ))

    class Adapter:
        model = SimpleNamespace(parameters=lambda: ())

        def __init__(self, **kwargs):
            assert kwargs["device"] == "cpu"
            assert kwargs["local_files_only"] is True

        def predict(self, paths, *, config, camera_intrinsics):
            events.append(("predict", len(paths), camera_intrinsics))
            assert config == {"resize_mode": "fixed_mapping"}
            if predict_error:
                raise RuntimeError("deliberate inference failure")
            view = SimpleNamespace(
                image_id="test", width=518, height=392,
                intrinsics=CameraIntrinsics(400, 400, 259, 196, 518, 392),
                world_from_camera=((1, 0, 0, 0), (0, 1, 0, 0),
                                   (0, 0, 1, 0), (0, 0, 0, 1)),
            )
            return SimpleNamespace(views=(view,) * len(paths), metadata={})

    monkeypatch.setattr(mapanything_adapter, "MapAnythingAdapter", Adapter)

    def write(batch, path):
        events.append(("save_prediction",))
        path.write_bytes(b"test prediction bundle")

    def evaluate(cache, scene_id, paths, batch, case, output):
        assert events[0][0] == "predict"
        events.append(("decode_reference_and_evaluate",))
        (output / "evaluation.npz").write_bytes(b"test reference bundle")
        return {"views": [{
            "depth": {"paired_valid_pixels": 1},
            "camera_points": {"paired_valid_pixels": 1},
            "preprocessing_audit": {"rgb_only_and_known_k_pixels_identical": True},
        }] * len(paths)}

    def fuse(*args):
        events.append(("fuse",))
        return {"raw_topology": {"face_count": 1}}

    monkeypatch.setattr(model_captured, "_write_prediction_bundle", write)
    monkeypatch.setattr(model_captured, "_evaluate_captured", evaluate)
    monkeypatch.setattr(model_captured, "_fuse_predictions", fuse)
    return events


@pytest.mark.parametrize("case_id,count,calibrated", [
    ("rgb_518_2v", 2, False), ("known_k_518_4v", 4, True),
])
def test_reference_evaluation_follows_inference_and_model_only_gets_rgb_optional_k(
    monkeypatch, tmp_path, case_id, count, calibrated,
):
    events = _runtime(monkeypatch, tmp_path)
    report = model_captured.run_captured_case(
        tmp_path / "out", tmp_path / "cache", scene_id="cabinet", case_id=case_id,
        source_dir=tmp_path, torch_home=tmp_path / "torch", hf_home=tmp_path / "hf",
    )
    assert [e[0] for e in events] == [
        "predict", "save_prediction", "decode_reference_and_evaluate", "fuse",
    ]
    assert events[0][1] == count
    calibration = events[0][2]
    assert (calibration is not None) is calibrated
    if calibrated:
        assert len(calibration) == count
        assert all(isinstance(k, CameraIntrinsics) and k.width == 640 for k in calibration)
    assert report["status"] == "completed" and report["passed"] is True
    assert report["model_inference_executed"] is True
    assert {b["file"] for b in report["bundles"]} == {"predictions.npz", "evaluation.npz"}


def test_inference_failure_retains_failed_stage_and_never_evaluates_reference(
    monkeypatch, tmp_path,
):
    events = _runtime(monkeypatch, tmp_path, predict_error=True)
    with pytest.raises(RuntimeError, match="deliberate inference failure"):
        model_captured.run_captured_case(
            tmp_path / "out", tmp_path / "cache", scene_id="cabinet", case_id="rgb_518_2v",
            source_dir=tmp_path, torch_home=tmp_path / "torch", hf_home=tmp_path / "hf",
        )
    assert [e[0] for e in events] == ["predict"]
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["status"] == "failed" and report["passed"] is False
    assert report["model_inference_executed"] is False
    assert report["failure"]["type"] == "RuntimeError"
    assert not (tmp_path / "out" / "evaluation.npz").exists()


def test_camera_point_evaluation_uses_original_sensor_rays_and_true_learned_points(
    monkeypatch, tmp_path,
):
    np = pytest.importorskip("numpy")
    import printforge.datasets.tum_scenes as scenes

    original_k = CameraIntrinsics(2, 2, 0, 0, 4, 2)
    processed_k = CameraIntrinsics(1, 1, 0, 0, 2, 1)
    pose = np.eye(4)
    ref = SimpleNamespace(intrinsics=original_k, world_from_camera=pose, image_id="reference")
    sensor = SimpleNamespace(views=(ref, ref), metadata={"source_kind": "captured_rgbd"})
    monkeypatch.setattr(scenes, "load_scene_batch", lambda *a, **kw: sensor)
    monkeypatch.setattr(model_captured, "_aligned_sensor_view", lambda *a, **kw: (
        np.array([[2., 2.]]), np.array([[0, 3]]), processed_k, {},
    ))
    prediction = SimpleNamespace(
        image_id="prediction", depth=np.array([[2., 2.]]), valid_mask=np.ones((1, 2), bool),
        pointmap=np.array([[[1., 0., 2.], [4., 0., 2.]]]),
        world_from_camera=pose, intrinsics=processed_k,
    )
    report = model_captured._evaluate_captured(
        tmp_path, "cabinet", (Path("a"), Path("b")),
        SimpleNamespace(views=(prediction, prediction)), captured_case("rgb_518_2v"), tmp_path,
    )
    assert report["native_anchor_depth"]["mae_m"] == 0
    assert report["native_anchor_camera_points"]["paired_valid_pixels"] == 4
    with np.load(tmp_path / "evaluation.npz", allow_pickle=False) as bundle:
        np.testing.assert_array_equal(
            bundle["view_0_reference_camera_points"], [[[0., 0., 2.], [3., 0., 2.]]],
        )
        np.testing.assert_array_equal(bundle["view_0_reference_world_from_camera"], pose)
    # Exact depth can coexist with a one-metre lateral point error. Reconstructed
    # pinhole points on the resized grid would incorrectly hide this discrepancy.
    metrics = report["native_anchor_camera_points"]
    assert metrics["mean_m"] == pytest.approx(1)
