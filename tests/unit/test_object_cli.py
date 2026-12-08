"""Real subprocess CLI checks using numerical geometry, without model downloads."""
import importlib.util
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "synthetic_object_cli_smoke", ROOT / "scripts/research/phase29/synthetic_object_smoke.py",
)
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


@pytest.fixture
def plane(tmp_path):
    inputs, output = tmp_path / "inputs", tmp_path / "pipeline"
    smoke.prepare_plane(inputs)
    command = smoke.cli_command(inputs / "manifest.json", inputs / "predictions.npz",
                                inputs / "config.json", output, inputs / "metadata.json")
    return inputs, output, command


def test_cli_actual_numeric_plane_fresh_exact_resume_and_missing_raw_mesh(plane, tmp_path):
    inputs, output, command = plane
    source_hash = smoke.digest(inputs / "predictions.npz")
    evidence = tmp_path / "evidence"
    result = smoke.run_cycle(command, output, evidence)
    assert result["status"] == "passed"
    assert [run["executed_stages"] for run in result["runs"]] == [
        ["prediction", "fusion", "mesh", "report"], [], ["mesh", "report"],
    ]
    assert result["runs"][-1]["attempts"] == {
        "prediction": 1, "fusion": 1, "mesh": 2, "report": 2,
    }
    assert smoke.digest(inputs / "predictions.npz") == source_hash
    with np.load(output / "mesh.npz", allow_pickle=False) as mesh:
        assert len(mesh["faces"]) > 0
        np.testing.assert_allclose(mesh["vertices"][:, 2], 1.0, rtol=0, atol=1e-12)
        assert (output / "mesh.obj").read_text().count("\nf ") == len(mesh["faces"])
    assert result["mesh"]["topology"]["boundary_edge_count"] > 0
    assert result["mesh"]["topology"]["watertight"] is False
    assert result["physical_scale_verified"] is False
    assert result["printability_verified"] is False
    stdout = json.loads(smoke.read_json(evidence / "fresh_process.json")["stdout"])
    assert stdout["status"] == "completed" and stdout["mesh_exported"] is True
    assert Path(stdout["report"]) == output / "report.json"


def test_cli_rejects_missing_prediction_source_before_creating_task(plane):
    _, output, command = plane
    index = command.index("--predictions")
    del command[index:index + 2]
    result = smoke.invoke_cli(command)
    assert result["returncode"] == 2
    assert "npz backend requires --predictions" in result["stderr"]
    assert not output.exists()


def test_cli_rejects_unknown_pipeline_config_before_creating_task(plane):
    inputs, output, command = plane
    config = smoke.read_json(inputs / "config.json")
    config["unrecognized_voxel_knob"] = 1
    smoke.write_json(inputs / "config.json", config)
    result = smoke.invoke_cli(command)
    assert result["returncode"] == 2
    assert "invalid pipeline configuration" in result["stderr"]
    assert not output.exists()


def test_cli_wrong_image_order_fails_prediction_and_never_fuses(plane):
    inputs, output, command = plane
    metadata = smoke.read_json(inputs / "metadata.json")
    metadata["image_ids"].reverse()
    smoke.write_json(inputs / "metadata.json", metadata)
    result = smoke.invoke_cli(command)
    assert result["returncode"] == 2
    assert "prediction image identities and ordering" in result["stderr"]
    state = smoke.read_json(output / "state.json")
    assert state["status"] == "failed" and state["failed_stage"] == "prediction"
    assert "fusion" not in state["stages"]
    assert not (output / "fusion.npz").exists()


def test_cli_wrong_rgb_hash_fails_prediction_and_never_fuses(plane):
    inputs, output, command = plane
    metadata = smoke.read_json(inputs / "metadata.json")
    metadata["metadata"]["input_sha256"][0] = "0" * 64
    smoke.write_json(inputs / "metadata.json", metadata)
    result = smoke.invoke_cli(command)
    assert result["returncode"] == 2
    assert "input_sha256 does not match" in result["stderr"]
    assert smoke.read_json(output / "state.json")["failed_stage"] == "prediction"
    assert not (output / "fusion.npz").exists()


def test_cli_rejects_duplicate_image_content_before_creating_task(plane):
    inputs, output, command = plane
    (inputs / "view_1.png").write_bytes((inputs / "view_0.png").read_bytes())
    result = smoke.invoke_cli(command)
    assert result["returncode"] == 2
    assert "distinct image files and image contents" in result["stderr"]
    assert not output.exists()


def model_command(plane, tmp_path):
    inputs, output, command = plane
    command = [command[0], "-m", "printforge", "object-run",
               "--manifest", str(inputs / "manifest.json"),
               "--output", str(output), "--backend", "mapanything"]
    runtimes = [tmp_path / name for name in ("absent-source", "absent-torch", "absent-hf")]
    for option, path in zip(("source-dir", "torch-home", "hf-home"), runtimes, strict=True):
        command.extend([f"--{option}", str(path)])
    return command, runtimes


@pytest.mark.parametrize("invalid", [
    {"unexpected_preprocessing": True},
    {"resize_mode": "fixed_size", "size": [13, 28]},
    {"resize_mode": []},
])
def test_cli_invalid_model_options_fail_before_runtime_or_task_creation(plane, tmp_path, invalid):
    inputs, output, _ = plane
    command, runtimes = model_command(plane, tmp_path)
    path = inputs / "model.json"
    smoke.write_json(path, invalid)
    command.extend(["--model-config", str(path)])
    result = smoke.invoke_cli(command)
    assert result["returncode"] == 2
    assert any(message in result["stderr"] for message in (
        "model config", "model size", "resize_mode",
    ))
    assert "Traceback" not in result["stderr"]
    assert not output.exists()
    assert not any(path.exists() for path in runtimes)


@pytest.mark.parametrize("with_mask", [False, True])
def test_cli_enables_model_mapping_only_when_source_masks_require_it(
    plane, tmp_path, monkeypatch, capsys, with_mask,
):
    from printforge.cli import build_parser
    from printforge.object_pipeline import cli, runner

    inputs, output, _ = plane
    if with_mask:
        mask = np.zeros((9, 9), dtype=np.uint8)
        mask[1:8, 1:8] = 255
        Image.fromarray(mask).save(inputs / "mask.png")
        manifest = smoke.read_json(inputs / "manifest.json")
        manifest["views"][0]["mask"] = "mask.png"
        smoke.write_json(inputs / "manifest.json", manifest)
    command, runtimes = model_command(plane, tmp_path)
    model_options = {"resize_mode": "fixed_size", "size": [28, 14], "mask_edges": False}
    smoke.write_json(inputs / "model.json", model_options)
    command.extend(["--model-config", str(inputs / "model.json")])
    captured = []

    def capture_task(job, destination, **kwargs):
        # Inspect command routing only. Numerical execution and cache recovery
        # are covered by the real runner tests, without a model download.
        captured.append(kwargs)
        assert destination == output
        assert (job.views[0].mask is not None) is with_mask
        assert isinstance(kwargs["adapter"], cli._LazyPinnedCPU)
        return {"status": "completed", "physical_scale_verified": False,
                "printability_verified": False, "usable_mesh": False}

    monkeypatch.setattr(runner, "run_object_job", capture_task)
    parser = build_parser()
    assert cli.run_object_command(parser.parse_args(command[3:]), parser) == 0
    assert len(captured) == 1
    expected = {**model_options, "record_pixel_mapping": True} if with_mask else model_options
    assert captured[0]["adapter_config"] == expected
    assert json.loads(capsys.readouterr().out)["printability_verified"] is False
    assert not output.exists()
    assert not any(path.exists() for path in runtimes)


def test_cli_completed_empty_surface_reports_no_export_without_certifying_quality(plane):
    inputs, output, command = plane
    config = smoke.read_json(inputs / "config.json")
    config["max_depth_m"] = 0.5
    smoke.write_json(inputs / "config.json", config)
    result = smoke.invoke_cli(command)
    assert result["returncode"] == 0
    stdout = json.loads(result["stdout"])
    assert stdout["status"] == "completed" and stdout["mesh_exported"] is False
    assert stdout["printability_verified"] is False
    assert (output / "raw_mesh.npz").is_file() and (output / "mesh.npz").is_file()
    assert not (output / "mesh.obj").exists()
    assert smoke.read_json(output / "report.json")["mesh"]["topology"]["face_count"] == 0
