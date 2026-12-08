"""Exercise actual child failures and CLI recovery, without learned model execution."""

import importlib.util
import json
import signal
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_script(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = load_script("phase30_study", "scripts/research/phase30/run_object_study.py")
smoke = load_script("phase29_plane", "scripts/research/phase29/synthetic_object_smoke.py")
pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the research driver uses Linux wait4 RSS accounting",
)


@pytest.mark.parametrize("returncode", [0, 7])
def test_process_preserves_both_streams_returncode_and_per_command_peak_rss(tmp_path, returncode):
    directory = tmp_path / "invocation"
    code = (
        "import sys; allocation=bytearray(8*1024*1024); "
        "print('stdout evidence',flush=True); print('stderr evidence',file=sys.stderr,flush=True); "
        f"sys.exit({returncode})"
    )
    result = study.invoke_process([sys.executable, "-c", code], directory, timeout_seconds=10)
    assert result["returncode"] == returncode and result["timed_out"] is False
    assert (directory / "stdout.txt").read_text().strip() == "stdout evidence"
    assert (directory / "stderr.txt").read_text().strip() == "stderr evidence"
    assert study.read_json(directory / "process.json") == result
    assert result["resources"]["accounting_available"] is True
    assert result["resources"]["peak_process_rss_kib"] > 8 * 1024
    assert result["resources"]["peak_process_rss_bytes"] == (
        result["resources"]["peak_process_rss_kib"] * 1024
    )
    before = (directory / "stdout.txt").read_bytes()
    with pytest.raises(FileExistsError):
        study.invoke_process(
            [sys.executable, "-c", "print('overwrite')"], directory, timeout_seconds=10
        )
    assert (directory / "stdout.txt").read_bytes() == before


def test_timeout_kills_descendants_and_preserves_partial_output_and_resource_accounting(tmp_path):
    child = "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"
    code = (
        "import subprocess,sys,time; "
        f"p=subprocess.Popen([sys.executable,'-c',{child!r}]); "
        "print('child='+str(p.pid),flush=True); "
        "print('partial stderr',file=sys.stderr,flush=True); time.sleep(60)"
    )
    directory = tmp_path / "timed-out"
    result = study.invoke_process([sys.executable, "-c", code], directory, timeout_seconds=1)
    assert result["timed_out"] is True
    assert result["returncode"] in (-signal.SIGTERM, -signal.SIGKILL)
    assert result["resources"]["accounting_available"] is True
    assert "SIGTERM" in result["termination_signals"] and "SIGKILL" in result["termination_signals"]
    assert "partial stderr" in (directory / "stderr.txt").read_text()
    descendant = int((directory / "stdout.txt").read_text().strip().split("=")[1])
    for _ in range(40):
        stat = Path(f"/proc/{descendant}/stat")
        if not stat.exists() or stat.read_text().split(")", 1)[1].split()[0] == "Z":
            break
        time.sleep(0.05)
    else:
        pytest.fail("timed-out descendant is still running")
    assert study.read_json(directory / "process.json")["timed_out"] is True


def test_study_failure_is_retained_and_an_existing_experiment_is_never_overwritten(tmp_path):
    output = tmp_path / "study"
    protocol = tmp_path / "changed-protocol.json"
    protocol.write_text("{}")
    arguments = {
        "inputs": tmp_path / "absent-inputs",
        "protocol_path": protocol,
        "output": output,
        "source_dir": tmp_path / "absent-source",
        "torch_home": tmp_path / "absent-torch",
        "hf_home": tmp_path / "absent-hf",
    }
    with pytest.raises(ValueError, match="frozen protocol"):
        study.run_study(**arguments)
    assert study.read_json(output / "study_summary.json")["status"] == "failed"
    failure = study.read_json(output / "failure.json")
    assert failure["type"] == "ValueError" and "frozen protocol" in failure["message"]
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    with pytest.raises(ValueError, match="never overwritten"):
        study.run_study(**arguments)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before


def test_real_analytic_cli_attempts_and_upstream_hashes_support_the_three_invocations(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    inputs, task = tmp_path / "inputs", tmp_path / "task"
    smoke.prepare_plane(inputs)
    command = smoke.cli_command(
        inputs / "manifest.json",
        inputs / "predictions.npz",
        inputs / "config.json",
        task,
        inputs / "metadata.json",
    )
    previous, records = None, []
    raw_prediction = None
    for label, expected in (
        ("fresh", study.STAGES),
        ("exact_resume", ()),
        ("missing_raw_mesh_resume", ("mesh", "report")),
    ):
        if label == "missing_raw_mesh_resume":
            (task / "raw_mesh.npz").unlink()
        evidence = tmp_path / "runs" / label
        process = study.invoke_process(command, evidence, timeout_seconds=30)
        assert process["returncode"] == 0
        study.preserve_checkpoint(task, evidence)
        current = study.snapshot(task)
        records.append(study.transition(current, previous, expected))
        if raw_prediction is None:
            raw_prediction = (task / "predictions.npz").read_bytes()
        else:
            assert (task / "predictions.npz").read_bytes() == raw_prediction
        assert json.loads((evidence / "state.json").read_text()) == current["state"]
        # Open geometry is an observed result, not a software-check failure.
        assert current["report"]["mesh"]["topology"]["watertight"] is False
        assert current["report"]["printability_verified"] is False
        previous = current
    assert [record["executed_stages"] for record in records] == [
        ["prediction", "fusion", "mesh", "report"],
        [],
        ["mesh", "report"],
    ]
    assert records[-1]["attempts"] == {"prediction": 1, "fusion": 1, "mesh": 2, "report": 2}
