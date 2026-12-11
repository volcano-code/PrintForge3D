"""Protocol and failure-preservation checks without model invocation."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PIL.Image")


@pytest.fixture
def driver():
    path = Path(__file__).resolve().parents[2] / "scripts/research/phase31/run_paired_study.py"
    spec = importlib.util.spec_from_file_location("paired_study_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _protocol(tmp_path):
    (tmp_path / "source.json").write_text('{}\n')
    value = {
        "schema_version": "printforge-paired-object-study-v1",
        "status": "frozen_before_model_inference",
        "conditions": ["full_frame", "mask_roi"], "execution": {"device": "cpu"},
        "cases": {"example": {"dataset": "co3d", "source_protocol_path": "source.json",
                              "source_protocol_sha256": hashlib.sha256(b'{}\n').hexdigest(),
                              "prepared_plan_sha256": "bound-plan"}},
    }
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(value))
    return path


def test_inference_requires_exact_frozen_bytes(driver, tmp_path, monkeypatch):
    path = _protocol(tmp_path)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "FROZEN_PROTOCOL_SHA256", driver.OBS.digest(path))
    driver.protocol_case(path, "example", inference=True)
    # Even a benign appended byte is a different predeclared identity.
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="exact published frozen"):
        driver.protocol_case(path, "example", inference=True)


def test_unfrozen_protocol_cannot_start_inference(driver, tmp_path, monkeypatch):
    path = _protocol(tmp_path)
    value = json.loads(path.read_text())
    value["status"] = "preflight"
    path.write_text(json.dumps(value))
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "FROZEN_PROTOCOL_SHA256", driver.OBS.digest(path))
    with pytest.raises(ValueError, match="exact published frozen"):
        driver.protocol_case(path, "example", inference=True)


def test_changed_source_protocol_is_rejected(driver, tmp_path, monkeypatch):
    path = _protocol(tmp_path)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    (tmp_path / "source.json").write_text('{"changed":true}\n')
    with pytest.raises(ValueError, match="source protocol identity"):
        driver.protocol_case(path, "example")


@pytest.mark.parametrize("name", ["../example", "EXAMPLE", "missing"])
def test_unlisted_cases_cannot_create_outputs(driver, tmp_path, monkeypatch, name):
    path = _protocol(tmp_path)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    output = tmp_path / "attempt"
    with pytest.raises(ValueError, match="case is not part"):
        driver.prepare_case(path, name, tmp_path / "cache", output)
    assert not output.exists()


@pytest.mark.parametrize("distortion", [[], ()], ids=["json-list", "snapshot-tuple"])
def test_failed_first_condition_preserves_second_and_failed_case(
        driver, tmp_path, monkeypatch, distortion):
    path = _protocol(tmp_path)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "FROZEN_PROTOCOL_SHA256", driver.OBS.digest(path))
    root = tmp_path / "inputs"
    root.mkdir()
    plan = {"plan_sha256": "bound-plan", "source_job": {
        "views": [{"intrinsics": {"distortion": distortion}}],
    }}
    (root / "preparation_plan.json").write_text(json.dumps(plan))
    monkeypatch.setattr(driver, "preparation_plan", lambda *_: plan)
    monkeypatch.setattr(driver, "research_sources", lambda: {})
    monkeypatch.setattr(driver.OBS, "execution_source", lambda: {
        "git_status_porcelain": "", "git_head": "1" * 40, "github": {"GITHUB_SHA": None},
    })
    calls = []

    def condition(root, name, *_):
        calls.append(name)
        directory = root / name
        directory.mkdir()
        result = {"status": "failed" if name == "full_frame" else "completed",
                  "review": {"status": "unavailable", "reason": "failure_or_empty"}}
        (directory / "summary.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(driver, "run_condition", condition)
    result = driver.run_case(path, "example", root, tmp_path / "source",
                             tmp_path / "torch", tmp_path / "hf")
    assert calls == ["full_frame", "mask_roi"]
    assert result["status"] == "failed"
    assert result["conditions"]["mask_roi"]["status"] == "completed"
    assert result["reference_evaluation"]["reason"] == "condition_execution_failed"
    assert json.loads((root / "case_summary.json").read_text()) == result
    assert (root / "full_frame/summary.json").exists()


def test_duplicate_json_keys_cannot_override_a_frozen_choice(driver, tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"case":"a","case":"b"}')
    with pytest.raises(ValueError, match="duplicate JSON"):
        driver.read_json(path)
