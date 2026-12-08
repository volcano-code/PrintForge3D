"""Execute the frozen eight-view object case and retain every recovery observation.

This Linux cloud experiment performs a new pinned CPU model invocation. Its
software checks do not require a nonempty, closed, accurate or printable mesh.
Each invocation's wall time includes all work performed by that CLI command;
it is not isolated model-forward latency. Independent numerical/mesh auditing
is a separate workflow step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_SHA256 = "17f3dccc396ed68090ded719afee6fae4f41baf58d64ae495b1a0181cd181c53"
STAGES = ("prediction", "fusion", "mesh", "report")
REQUIRED = {
    "prediction": {"predictions.npz", "prediction.json"},
    "fusion": {"fusion.npz", "fusion.json"},
    "mesh": {"raw_mesh.npz", "mesh.npz", "mesh.json"},
    "report": {"report.json"},
}
TERMINATION_GRACE_SECONDS = 5.0
PROCESS_POLL_SECONDS = 0.05


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def file_identity(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"expected a regular file: {path}")
    return {"sha256": digest(path), "size_bytes": path.stat().st_size}


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"expected a JSON object: {path}")
    return value


def write_json(path, value):
    path = Path(path)
    require(not path.is_symlink(), f"refusing a symlink output: {path}")
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def source_files():
    paths = {Path(__file__).resolve(), ROOT / "src/printforge/__main__.py"}
    paths.update(
        path
        for path in (ROOT / "src/printforge").rglob("*")
        if path.is_file() and path.suffix in {".py", ".json"}
    )
    return {path.relative_to(ROOT).as_posix(): file_identity(path) for path in sorted(paths)}


def execution_source():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    github = {
        name: os.environ.get(name)
        for name in (
            "GITHUB_REPOSITORY",
            "GITHUB_SERVER_URL",
            "GITHUB_RUN_ID",
            "GITHUB_RUN_ATTEMPT",
            "GITHUB_SHA",
            "GITHUB_REF",
            "GITHUB_WORKFLOW",
            "GITHUB_EVENT_NAME",
        )
    }
    server, repository, run_id = (
        github[key] for key in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")
    )
    return {
        "git_head": git("rev-parse", "HEAD"),
        "git_head_tree": git("rev-parse", "HEAD^{tree}"),
        "git_status_porcelain": git("status", "--porcelain", "--untracked-files=normal"),
        "source_files": source_files(),
        "github": github,
        "github_run_url": f"{server}/{repository}/actions/runs/{run_id}"
        if all((server, repository, run_id))
        else None,
        "source_binding": "actual file SHA-256 values bind any uncommitted workspace changes",
        "interpreter": sys.executable,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def _signal_group(pid, signum):
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        pass


def invoke_process(command, evidence, *, timeout_seconds):
    """Capture a real command with per-invocation Linux wait4 resource accounting.

    No pipe can fill while the model runs: both streams go directly to files.
    wait4 supplies that command's ru_maxrss, including waited children according
    to Linux semantics; this is not a simultaneous sum of process-tree RSS.
    A timeout terminates the isolated process group, including descendants.
    """
    require(
        sys.platform.startswith("linux") and hasattr(os, "wait4"),
        "this cloud study requires Linux wait4 for per-command peak RSS accounting",
    )
    require(
        isinstance(timeout_seconds, (int, float))
        and not isinstance(timeout_seconds, bool)
        and 0 < timeout_seconds < float("inf"),
        "timeout must be finite and positive",
    )
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=False)
    stdout_path, stderr_path = evidence / "stdout.txt", evidence / "stderr.txt"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            (
                str(ROOT / "src"),
                environment.get("PYTHONPATH"),
            ),
        )
    )
    environment["PYTHONUNBUFFERED"] = "1"
    record = {
        "command": list(command),
        "cwd": str(ROOT),
        "started_at_utc": utc_now(),
        "timeout_seconds": timeout_seconds,
        "timed_out": False,
        "returncode": None,
        "environment_binding": {"PYTHONPATH_first": str(ROOT / "src"), "PYTHONUNBUFFERED": "1"},
        "termination_signals": [],
    }
    started = time.perf_counter()
    process, usage, interrupted, term_at = None, None, None, None
    try:
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            process = subprocess.Popen(
                list(command),
                cwd=ROOT,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            record["pid"] = process.pid
            write_json(evidence / "process_started.json", record)
            while True:
                waited, status, found_usage = os.wait4(process.pid, os.WNOHANG)
                if waited:
                    process.returncode = os.waitstatus_to_exitcode(status)
                    usage = found_usage
                    break
                now = time.perf_counter()
                if term_at is None and now - started >= timeout_seconds:
                    record["timed_out"] = True
                    term_at = now
                    _signal_group(process.pid, signal.SIGTERM)
                    record["termination_signals"].append("SIGTERM")
                elif term_at is not None and now - term_at >= TERMINATION_GRACE_SECONDS:
                    _signal_group(process.pid, signal.SIGKILL)
                    if "SIGKILL" not in record["termination_signals"]:
                        record["termination_signals"].append("SIGKILL")
                time.sleep(PROCESS_POLL_SECONDS)
    except BaseException as exc:
        interrupted = exc
        record["orchestration_error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if process is not None:
            if process.returncode is None:
                _signal_group(process.pid, signal.SIGKILL)
                record["termination_signals"].append("SIGKILL")
                _, status, usage = os.wait4(process.pid, 0)
                process.returncode = os.waitstatus_to_exitcode(status)
            # A descendant can outlive the process-group leader after SIGTERM.
            if record["timed_out"] or interrupted is not None:
                _signal_group(process.pid, signal.SIGKILL)
                if "SIGKILL" not in record["termination_signals"]:
                    record["termination_signals"].append("SIGKILL")
            record["returncode"] = process.returncode
        record["elapsed_seconds"] = time.perf_counter() - started
        record["finished_at_utc"] = utc_now()
        resources = {
            "method": "Linux os.wait4 rusage for this CLI invocation",
            "peak_process_rss_kib": None if usage is None else int(usage.ru_maxrss),
            "peak_process_rss_bytes": None if usage is None else int(usage.ru_maxrss) * 1024,
            "user_cpu_seconds": None if usage is None else usage.ru_utime,
            "system_cpu_seconds": None if usage is None else usage.ru_stime,
            "rss_scope": "OS command high-water mark; not concurrent aggregate process-tree RSS",
            "wall_scope": (
                "observer wall for the entire CLI, including process-monitor overhead; "
                "excludes orchestration artifact checks"
            ),
            "exit_observation_poll_interval_seconds": PROCESS_POLL_SECONDS,
            "accounting_available": usage is not None,
        }
        record["resources"] = resources
        for name, path in (("stdout", stdout_path), ("stderr", stderr_path)):
            if path.exists():
                record[name] = {"file": path.name, **file_identity(path)}
        write_json(evidence / "resource_usage.json", resources)
        write_json(evidence / "process.json", record)
    if interrupted is not None:
        raise interrupted
    return record


def preserve_checkpoint(task, evidence):
    """Retain whatever the actual CLI left, including a failed/running checkpoint."""
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    for name in ("state.json", "report.json"):
        path = Path(task) / name
        if path.is_file() and not path.is_symlink():
            target = evidence / name
            require(
                not target.exists() and not target.is_symlink(),
                f"checkpoint evidence already exists: {target}",
            )
            shutil.copyfile(path, target)


def snapshot(task):
    task = Path(task).resolve(strict=True)
    state, report = read_json(task / "state.json"), read_json(task / "report.json")
    require(state["status"] == report["status"] == "completed", "CLI task is not completed")
    artifacts = {}
    for stage in STAGES:
        record = state["stages"][stage]
        require(record["status"] == "completed", f"incomplete {stage} checkpoint")
        require(
            type(record["attempts"]) is int and record["attempts"] >= 1,
            f"invalid {stage} attempt count",
        )
        names = set(record["artifacts"])
        allowed = REQUIRED[stage] | ({"mesh.obj"} if stage == "mesh" else set())
        require(REQUIRED[stage] <= names <= allowed, f"unexpected {stage} artifact set")
        for name, saved in record["artifacts"].items():
            require(
                Path(name).name == name and name not in {".", ".."},
                "artifact names must remain inside the task directory",
            )
            actual = file_identity(task / name)
            require(actual == saved, f"checkpoint disagrees with actual artifact: {name}")
            artifacts[name] = actual
    return {"state": state, "report": report, "artifacts": artifacts}


def transition(current, previous, expected_executed):
    """Classify actual attempts and require byte-identical reused-stage artifacts."""
    attempts = {stage: current["state"]["stages"][stage]["attempts"] for stage in STAGES}
    if previous is None:
        require(all(value == 1 for value in attempts.values()), "fresh attempts must all be one")
        executed, reused = list(STAGES), []
    else:
        require(
            current["state"]["engine"] == previous["state"]["engine"],
            "numerical source/runtime changed between invocations",
        )
        before = previous["state"]["stages"]
        executed = [stage for stage in STAGES if attempts[stage] != before[stage]["attempts"]]
        reused = [stage for stage in STAGES if stage not in executed]
        for stage in STAGES:
            require(
                attempts[stage] == before[stage]["attempts"] + (stage in executed),
                f"unexpected attempt increment in {stage}",
            )
        for stage in reused:
            require(
                current["state"]["stages"][stage]["key"] == before[stage]["key"],
                f"reused {stage} identity changed",
            )
            for name, identity in before[stage]["artifacts"].items():
                require(
                    current["artifacts"].get(name) == identity,
                    f"reused {stage} artifact changed: {name}",
                )
    require(executed == list(expected_executed), f"unexpected executed stages: {executed}")
    return {
        "attempts": attempts,
        "executed_stages": executed,
        "reused_stages": reused,
        "artifact_hashes": current["artifacts"],
    }


def validate_inputs(inputs, protocol):
    from printforge.object_pipeline.contracts import load_object_job

    inputs = Path(inputs).resolve(strict=True)
    job = load_object_job(inputs / "job.json")
    provenance = read_json(inputs / "input_provenance.json")
    require(
        provenance["schema_version"] == "printforge-co3d-object-inputs-v1"
        and provenance["status"] == "prepared",
        "inputs must come from the CO3D preparation",
    )
    require(
        provenance["protocol_sha256"] == PROTOCOL_SHA256
        and provenance["study_id"] == protocol["study_id"],
        "input protocol identity differs",
    )
    require(
        provenance["job_sha256"] == job.manifest_sha256
        and provenance["job_fingerprint"] == job.fingerprint,
        "input job identity differs",
    )
    for name in ("job_id", "object_id", "mode"):
        require(getattr(job, name) == protocol["job"][name], f"wrong job {name}")
    require(job.scale is None and job.mode == "rgb_only", "no scale constraint is allowed")
    selected = protocol["dataset"]["selection"]
    require(
        len(job.views) == selected["model_count"] == 8, "exactly eight model views are required"
    )
    require(
        [view["frame_number"] for view in provenance["model_views"]]
        == selected["model_frame_numbers"],
        "model view selection/order differs from protocol",
    )
    require(
        provenance["model_input_modalities"] == protocol["model"]["input_modalities"],
        "prepared model modalities differ from protocol",
    )
    for flag in (
        "reference_R_T_supplied_to_model",
        "reference_depth_supplied_to_model",
        "reference_pointcloud_supplied_to_model",
        "metric_baseline_supplied",
        "foundation_model_inference_executed",
    ):
        require(provenance[flag] is False, f"unexpected prepared-input claim: {flag}")
    for source, view in zip(provenance["model_views"], job.views, strict=True):
        require(source["image_id"] == view.image_id, "prepared image ordering differs")
        require(
            view.mask is not None and view.intrinsics is not None,
            "this fixed case requires each original mask and estimated intrinsics",
        )
        require(
            source["pixel_intrinsics"] == json.loads(json.dumps(asdict(view.intrinsics))),
            "prepared calibration differs from the input manifest",
        )
        for key, item in (("image", view.image), ("binary_mask", view.mask)):
            require(
                source[key]["path"] == item.relative_path
                and source[key]["sha256"] == item.sha256
                and source[key]["size_bytes"] == item.size_bytes,
                f"prepared {key} differs from the input manifest",
            )
    job.verify_inputs()
    return job, provenance


def validate_fresh_prediction(report, job, protocol, model_options):
    from printforge.foundation_models.pinned_runtime import model_lock

    prediction = report["prediction"]
    require(
        prediction["adapter_predict_executed"] is True,
        "the fresh study must execute the actual adapter",
    )
    require(
        prediction["backend"] == "mapanything" and prediction["view_count"] == 8,
        "unexpected fresh backend or view count",
    )
    source, metadata = prediction["source"], prediction["model_metadata"]
    require(source["kind"] == "adapter", "fresh inference cannot import retained predictions")
    require(
        source["config"] == {**model_options, "record_pixel_mapping": True},
        "effective adapter configuration differs from the frozen options",
    )
    lock = model_lock()
    require(
        source["identity"]["runtime"] == "pinned_cpu" and source["identity"]["lock"] == lock,
        "fresh inference is not the pinned CPU runtime",
    )
    require(
        metadata["input_modalities"] == protocol["model"]["input_modalities"]
        and "pose_conditioning" not in metadata,
        "unexpected reference modalities in model input",
    )
    require(
        metadata["input_sha256"] == [view.image.sha256 for view in job.views]
        and metadata["input_order"] == [str(view.image.path) for view in job.views],
        "model input image identity/order differs from prepared inputs",
    )
    for key, expected in (
        ("checkpoint", protocol["model"]["checkpoint"]),
        ("checkpoint_revision", protocol["model"]["checkpoint_revision"]),
        ("adapter_source_contract_revision", protocol["model"]["source_revision"]),
        ("inference_use_amp", False),
        ("metric_scale_verified", False),
    ):
        require(metadata[key] == expected, f"unexpected model metadata {key}")
    runtime = metadata["object_inference_runtime"]
    require(runtime["versions"] == lock["runtime_versions"], "runtime version pins differ")
    for name, spec in (("mapanything", lock["source"]), ("dinov2", lock["encoder_source"])):
        require(
            runtime["sources"][name] == {"revision": spec["revision"], "working_tree_clean": True},
            f"unpinned or dirty upstream source: {name}",
        )
    require(
        runtime["checkpoint_repository"] == lock["checkpoint"]["repository"]
        and runtime["checkpoint_revision"] == lock["checkpoint"]["revision"],
        "runtime checkpoint identity differs",
    )
    for name, expected in lock["checkpoint"]["files"].items():
        require(
            runtime["checkpoint_files"][name]
            == {"bytes": expected["bytes"], "sha256": expected["sha256"], "verified": True},
            f"checkpoint file was not verified: {name}",
        )
    mappings = metadata.get("pixel_mappings")
    require(
        isinstance(mappings, list) and len(mappings) == 8,
        "fresh inference must retain all eight pixel mappings",
    )
    preparation = report["fusion"]["object_preparation"]
    require(
        preparation["mask_alignment"]["recorded_mapping_identity_checked"] is True
        and preparation["mask_alignment"]["validated_pixel_mappings"] == mappings,
        "fusion did not validate every recorded mapping",
    )
    require(len(preparation["object_masks"]) == 8, "all eight foreground masks must be applied")
    for field in (
        "physical_scale_verified",
        "whole_object_coverage_verified",
        "surface_accuracy_verified",
        "printability_verified",
    ):
        require(report[field] is False, f"software execution cannot certify {field}")
    require(
        report["reference_assisted_benchmark"] is False and "baseline_alignment" not in preparation,
        "reference scale entered the object task",
    )
    return {
        "backend": prediction["backend"],
        "input_modalities": metadata["input_modalities"],
        "checkpoint": metadata["checkpoint"],
        "checkpoint_revision": metadata["checkpoint_revision"],
        "source_revision": metadata["adapter_source_contract_revision"],
        "processed_shapes_hw": metadata["processed_shapes_hw"],
        "mapping_sha256": [mapping["mapping_sha256"] for mapping in mappings],
        "object_inference_identity": metadata["object_inference_identity"],
        "object_inference_runtime": runtime,
    }


def run_study(*, inputs, protocol_path, output, source_dir, torch_home, hf_home):
    from printforge.object_pipeline.runner import PipelineConfig

    output = Path(output).absolute()
    require(
        not output.exists() and not output.is_symlink(),
        "use a new study output directory; existing experiments are never overwritten",
    )
    output.mkdir(parents=True, exist_ok=False)
    output = output.resolve()
    started = time.perf_counter()
    summary = {
        "schema_version": "printforge-object-study-execution-v1",
        "status": "running",
        "started_at_utc": utc_now(),
        "runs": [],
        "execution_checks_passed": False,
        "independent_array_audit": "separate_workflow_step",
        "physical_scale_verified": False,
        "printability_verified": False,
    }
    task, current_evidence = output / "task", None
    try:
        protocol_path = Path(protocol_path).resolve(strict=True)
        require(digest(protocol_path) == PROTOCOL_SHA256, "the frozen protocol bytes differ")
        protocol = read_json(protocol_path)
        require(protocol["execution"]["device"] == "cpu", "this study is fixed to CPU")
        inputs = Path(inputs).resolve(strict=True)
        job, input_provenance = validate_inputs(inputs, protocol)
        source = execution_source()
        summary.update(
            study_id=protocol["study_id"],
            source=source,
            protocol={"sha256": PROTOCOL_SHA256, "snapshot": "protocol.json"},
            inputs={
                "root": str(inputs),
                "manifest": file_identity(inputs / "job.json"),
                "provenance": file_identity(inputs / "input_provenance.json"),
                "job_fingerprint": job.fingerprint,
                "job": job.to_dict(),
            },
        )
        shutil.copyfile(protocol_path, output / "protocol.json")
        shutil.copyfile(inputs / "job.json", output / "input_manifest.json")
        shutil.copyfile(inputs / "input_provenance.json", output / "input_provenance.json")
        write_json(output / "source_provenance.json", source)
        write_json(output / "study_summary.json", summary)
        model_options = {
            name: protocol["model"][name]
            for name in ("resolution", "norm_type", "resize_mode", "size", "mask_edges")
            if name in protocol["model"]
        }
        expected_config = json.loads(json.dumps(asdict(PipelineConfig(**protocol["pipeline"]))))
        write_json(output / "model_config.json", model_options)
        write_json(output / "pipeline_config.json", protocol["pipeline"])
        initial_runtime = tuple(Path(path).absolute() for path in (source_dir, torch_home, hf_home))
        absent_runtime = tuple(
            output / "runtime_unavailable" / name for name in ("mapanything", "torch", "hf")
        )
        summary["runtime_directory_probe"] = {
            "fresh_paths": [str(path) for path in initial_runtime],
            "resume_paths": [str(path) for path in absent_runtime],
            "meaning": (
                "successful reuse with absent source/cache paths cannot prepare the model runtime"
            ),
            "real_model_caches_removed": False,
        }
        summary["timing_scope"] = (
            "Each invocation measures the full object CLI. Fresh includes asset preparation "
            "(downloads only if needed), model loading/inference, mask mapping, fusion, "
            "mesh and report; it excludes environment/dataset setup, orchestration hashes "
            "and the independent audit. "
            "It is not pure forward latency. Model asset caches may already be populated."
        )
        previous = None
        for label, expected_stages in (
            ("fresh", STAGES),
            ("exact_resume", ()),
            ("missing_raw_mesh_resume", ("mesh", "report")),
        ):
            require(
                source_files() == source["source_files"], "source files changed during the study"
            )
            require(digest(protocol_path) == PROTOCOL_SHA256, "protocol changed during the study")
            require(
                file_identity(inputs / "input_provenance.json") == summary["inputs"]["provenance"],
                "prepared input provenance changed during the study",
            )
            job.verify_inputs()
            current_evidence = output / "runs" / label
            if label == "missing_raw_mesh_resume":
                path = task / "raw_mesh.npz"
                require(
                    file_identity(path) == previous["artifacts"]["raw_mesh.npz"],
                    "raw mesh changed before controlled recovery",
                )
                write_json(
                    output / "recovery_mutation.json",
                    {
                        "removed_file": "task/raw_mesh.npz",
                        "at_utc": utc_now(),
                        "identity_before_removal": previous["artifacts"]["raw_mesh.npz"],
                        "purpose": (
                            "exercise mesh/report recovery without model or fusion recomputation"
                        ),
                    },
                )
                path.unlink()
            runtime_paths = initial_runtime if label == "fresh" else absent_runtime
            if label != "fresh":
                require(
                    not any(path.exists() or path.is_symlink() for path in runtime_paths),
                    "resume runtime-probe directories must not exist",
                )
            command = [
                sys.executable,
                "-m",
                "printforge",
                "object-run",
                "--backend",
                "mapanything",
                "--manifest",
                str(inputs / "job.json"),
                "--output",
                str(task),
                "--config",
                str(output / "pipeline_config.json"),
                "--model-config",
                str(output / "model_config.json"),
            ]
            for name, path in zip(
                ("source-dir", "torch-home", "hf-home"), runtime_paths, strict=True
            ):
                command.extend([f"--{name}", str(path)])
            timeout = protocol["execution"][
                "fresh_timeout_seconds" if label == "fresh" else "resume_timeout_seconds"
            ]
            print(
                json.dumps({"step": label, "status": "starting", "timeout_seconds": timeout}),
                flush=True,
            )
            process = invoke_process(command, current_evidence, timeout_seconds=timeout)
            preserve_checkpoint(task, current_evidence)
            entry = {
                "step": label,
                "evidence": current_evidence.relative_to(output).as_posix(),
                "process": process,
                "runtime_directories_deliberately_absent": label != "fresh",
            }
            summary["runs"].append(entry)
            require(
                not process["timed_out"] and process["returncode"] == 0,
                f"{label} CLI failed: returncode={process['returncode']}, "
                f"timeout={process['timed_out']}",
            )
            current = snapshot(task)
            require(
                current["report"]["config"] == expected_config,
                "effective pipeline configuration differs",
            )
            entry.update(transition(current, previous, expected_stages))
            if label == "fresh":
                summary["model"] = validate_fresh_prediction(
                    current["report"], job, protocol, model_options
                )
                summary["new_model_inference_executed"] = True
            else:
                require(
                    not any(path.exists() or path.is_symlink() for path in runtime_paths),
                    "resume unexpectedly created a model runtime directory",
                )
            require(
                source_files() == source["source_files"],
                "source files changed during CLI execution",
            )
            job.verify_inputs()
            previous = current
            write_json(output / "study_summary.json", summary)
            print(
                json.dumps(
                    {
                        "step": label,
                        "status": "completed",
                        **{key: entry[key] for key in ("executed_stages", "reused_stages")},
                        "elapsed_seconds": process["elapsed_seconds"],
                        "peak_process_rss_bytes": process["resources"]["peak_process_rss_bytes"],
                    }
                ),
                flush=True,
            )
        report = previous["report"]
        masks = report["fusion"]["object_preparation"]["object_masks"]
        summary.update(
            status="completed",
            execution_checks_passed=True,
            finished_at_utc=utc_now(),
            study_elapsed_seconds=time.perf_counter() - started,
            quality={
                "object_masks": masks,
                "empty_supported_views": [
                    item["image_id"] for item in masks if item["retained_valid_pixels"] == 0
                ],
                "fusion_valid_pixel_counts": report["fusion"]["fusion"]["valid_pixel_counts"],
                "observed_voxels": report["fusion"]["fusion"]["observed_voxels"],
                "model_declared_length_unit": report["fusion"]["fusion"]["normalization"][
                    "source_length_unit"
                ],
                "mesh_length_unit": report["mesh"]["length_unit"],
                "raw_mesh_topology": report["mesh"]["raw_topology"],
                "mesh_topology": report["mesh"]["topology"],
                "obj_exported": report["mesh"]["obj_exported"],
                "export_rejection": report["mesh"]["export_rejection"],
                "whole_object_coverage_verified": False,
                "surface_accuracy_verified": False,
                "physical_scale_verified": False,
                "printability_verified": False,
                "limitations": protocol["evaluation"]["quality_limitations"],
            },
            default_policy_promoted=False,
            reference_poses_supplied=False,
            reference_depth_supplied=False,
            independent_scale_measurement_supplied=False,
            input_preparation_model_inference_executed=input_provenance[
                "foundation_model_inference_executed"
            ],
        )
        write_json(output / "study_summary.json", summary)
        return summary
    except BaseException as exc:
        if current_evidence is not None:
            # A signal/startup failure can leave logs before the normal snapshot.
            for name in ("state.json", "report.json"):
                src, dst = task / name, current_evidence / name
                if src.is_file() and not src.is_symlink() and not dst.exists():
                    current_evidence.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
            process_path = current_evidence / "process.json"
            if process_path.is_file() and not any(
                entry["step"] == current_evidence.name for entry in summary["runs"]
            ):
                summary["runs"].append(
                    {
                        "step": current_evidence.name,
                        "evidence": current_evidence.relative_to(output).as_posix(),
                        "process": read_json(process_path),
                    }
                )
        failure = {
            "type": type(exc).__name__,
            "message": str(exc),
            "at_utc": utc_now(),
            "last_step": None if current_evidence is None else current_evidence.name,
            "task_artifacts_preserved": True,
            "partial_state_present": (task / "state.json").is_file(),
        }
        write_json(output / "failure.json", failure)
        summary.update(
            status="failed",
            failure=failure,
            finished_at_utc=utc_now(),
            study_elapsed_seconds=time.perf_counter() - started,
        )
        write_json(output / "study_summary.json", summary)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "protocol", "output", "source-dir", "torch-home", "hf-home"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    def interrupted(signum, frame):
        raise RuntimeError(f"study received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = run_study(
            inputs=args.inputs,
            protocol_path=args.protocol,
            output=args.output,
            source_dir=args.source_dir,
            torch_home=args.torch_home,
            hf_home=args.hf_home,
        )
    except (Exception, KeyboardInterrupt) as exc:
        print(f"object study failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    print(
        json.dumps(
            {
                "status": result["status"],
                "study_summary": str(args.output / "study_summary.json"),
                "execution_checks_passed": True,
                "printability_verified": False,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
