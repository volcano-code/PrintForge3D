"""Run the frozen, paired full-frame/ROI object study on cloud CPU.

Preparation can be inspected before protocol publication. Model execution
requires the exact frozen protocol and its precomputed input-plan identity.
Unsuccessful conditions retain their process logs and task checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from printforge.evaluation.object_support import diagnose_object_support
from printforge.object_pipeline.contracts import load_object_job
from printforge.object_pipeline.roi import (
    compose_original_pixel_mappings,
    prepare_object_sampling,
    validate_sampling_record,
)
from printforge.object_pipeline.runner import PipelineConfig, load_prediction_bundle

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ("full_frame", "mask_roi")
# Filled only after source bytes, input choices and all numerical rules are frozen.
FROZEN_PROTOCOL_SHA256 = "0e10e89cdeb0a58cdf5c32986958361056661c43c74ba2199089492e5795f5c0"


def _legacy(name):
    path = ROOT / "scripts/research/phase30" / (name + ".py")
    spec = importlib.util.spec_from_file_location("phase31_reuse_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OBS = _legacy("run_object_study")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode()


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError("nonfinite JSON value: " + value)

    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=constant)


def protocol_case(protocol_path, case_id, *, inference=False):
    path = Path(protocol_path).resolve(strict=True)
    protocol = read_json(path)
    OBS.require(protocol["schema_version"] == "printforge-paired-object-study-v1",
                "unsupported paired study protocol")
    OBS.require(re.fullmatch(r"[a-z0-9_]+", case_id) and case_id in protocol["cases"],
                "case is not part of the fixed protocol")
    OBS.require(protocol["conditions"] == list(CONDITIONS), "condition order differs")
    OBS.require(protocol["execution"]["device"] == "cpu", "this study requires CPU")
    if inference:
        OBS.require(protocol["status"] == "frozen_before_model_inference"
                    and OBS.digest(path) == FROZEN_PROTOCOL_SHA256,
                    "model execution requires the exact published frozen protocol")
    case = protocol["cases"][case_id]
    source_protocol = (ROOT / case["source_protocol_path"]).resolve(strict=True)
    OBS.require(source_protocol.is_relative_to(ROOT)
                and OBS.digest(source_protocol) == case["source_protocol_sha256"],
                "source protocol identity differs")
    return protocol, case, source_protocol


def preparation_plan(root, protocol, case):
    root = Path(root)
    source = load_object_job(root / "original/job.json")
    OBS.require(len(source.views) == 8 and source.mode == "rgb_only" and source.scale is None,
                "exactly eight RGB/K views and no scale constraint are required")
    plan = {
        "schema_version": "printforge-paired-input-plan-v1",
        "source_job": source.to_dict(),
        "source_protocol_sha256": case["source_protocol_sha256"],
        "model_output_size_wh": case["model_output_size_wh"],
        "conditions": {},
    }
    if case["dataset"] == "navi":
        # This manifest contains byte identities of the encoded depths and
        # source annotations, as well as the independently declared cameras.
        # Do not freeze runtime-version fields from input_provenance.json.
        plan["reference_manifest"] = OBS.file_identity(root / "original/references.json")
    for condition in CONDITIONS:
        inputs = root / condition / "inputs"
        job = load_object_job(inputs / "job.json")
        record = read_json(inputs / "sampling.json")
        validate_sampling_record(source, job, record)
        OBS.require(record["condition"] == condition
                    and record["model_output_size_wh"] == case["model_output_size_wh"],
                    "sampling condition or grid differs")
        OBS.require(record["crop_policy"]["padding_fraction"]
                    == protocol["sampling"]["padding_fraction"]
                    and record["crop_policy"]["min_side"] == protocol["sampling"]["min_side"],
                    "sampling policy differs")
        plan["conditions"][condition] = {
            "job": job.to_dict(), "sampling_record_sha256": record["record_sha256"],
            "sampling_file": OBS.file_identity(inputs / "sampling.json"),
        }
    plan["plan_sha256"] = hashlib.sha256(canonical(plan)).hexdigest()
    return plan


def prepare_case(protocol_path, case_id, cache, output):
    protocol, case, source_protocol = protocol_case(protocol_path, case_id)
    output = Path(output).absolute()
    OBS.require(not output.exists() and not output.is_symlink(), "use a new preparation directory")
    output.mkdir(parents=True)
    result = {"schema_version": "printforge-paired-input-preparation-v1",
              "status": "running", "case_id": case_id, "model_inference_executed": False}
    try:
        if case["dataset"] == "co3d":
            from printforge.datasets.co3d_object import prepare_co3d_object

            prepare_co3d_object(source_protocol, Path(cache) / "co3d", output / "original")
        elif case["dataset"] == "navi":
            from printforge.datasets.navi_object import prepare_navi_object

            prepare_navi_object(source_protocol, Path(cache) / "navi", output / "original")
        else:
            raise ValueError("unsupported fixed dataset")
        for condition in CONDITIONS:
            prepare_object_sampling(
                output / "original/job.json", output / condition / "inputs",
                condition=condition, output_size_wh=tuple(case["model_output_size_wh"]),
                **protocol["sampling"],
            )
        plan = preparation_plan(output, protocol, case)
        expected = case.get("prepared_plan_sha256")
        if expected is not None:
            OBS.require(plan["plan_sha256"] == expected,
                        "prepared inputs differ from the pre-inference plan")
        OBS.write_json(output / "preparation_plan.json", plan)
        result.update(status="prepared", plan_sha256=plan["plan_sha256"],
                      frozen_plan_checked=expected is not None)
    except BaseException as exc:
        result.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        OBS.write_json(output / "preparation_summary.json", result)
    return result


def research_sources():
    return {p.relative_to(ROOT).as_posix(): OBS.file_identity(p)
            for p in sorted((ROOT / "scripts/research/phase31").glob("*"))
            if p.is_file() and p.suffix in {".py", ".html"}}


def support_records(batch, job, config):
    rows = []
    for view, item, mapping in zip(batch.views, job.views,
                                   batch.metadata["pixel_mappings"], strict=True):
        with Image.open(item.mask.path) as image:
            original = np.asarray(image) > 0
        mapped = original[np.ix_(mapping["source_y"], mapping["source_x"])]
        valid = np.asarray(view.valid_mask, dtype=bool)
        z = np.asarray(view.depth)
        stride = config.fusion_stride
        sampled = (mapped & valid)[::stride, ::stride]
        depth = z[::stride, ::stride]
        finite_positive = np.isfinite(depth) & (depth > 0)
        final = sampled & finite_positive & (depth <= config.max_depth_m)
        rows.append({
            "image_id": item.image_id, "model_grid_pixels": int(z.size),
            "prepared_foreground_pixels": int(original.sum()),
            "mapped_foreground_pixels": int(mapped.sum()),
            "raw_model_valid_pixels": int(valid.sum()),
            "foreground_and_model_valid_pixels": int((mapped & valid).sum()),
            "stride_supported_samples": int(sampled.sum()),
            "excluded_nonfinite_or_nonpositive_depth": int((sampled & ~finite_positive).sum()),
            "excluded_maximum_depth": int((sampled & finite_positive
                                            & (depth > config.max_depth_m)).sum()),
            "final_fusion_input_samples": int(final.sum()),
        })
    return rows


def run_condition(root, condition, protocol, case, runtime_paths, source):
    output = root / condition
    inputs, task = output / "inputs", output / "task"
    OBS.require(not (output / "summary.json").exists() and not task.exists(),
                "use a new condition; prior model attempts are not overwritten")
    job = load_object_job(inputs / "job.json")
    original = load_object_job(root / "original/job.json")
    sampling = read_json(inputs / "sampling.json")
    config = PipelineConfig(**protocol["pipeline"])
    options = {key: protocol["model"][key] for key in ("resolution", "norm_type", "mask_edges")}
    options.update(resize_mode="fixed_size", size=case["model_output_size_wh"])
    OBS.write_json(output / "model_config.json", options)
    OBS.write_json(output / "pipeline_config.json", protocol["pipeline"])
    summary = {
        "schema_version": "printforge-paired-object-condition-v1", "status": "running",
        "condition": condition, "job_manifest_sha256": job.manifest_sha256,
        "job_fingerprint": job.fingerprint, "runs": [], "new_model_inference_executed": False,
        "new_model_inference_attempted": False,
        "review": {"status": "unavailable", "reason": "condition_not_completed"},
    }
    previous = fresh = None
    started = time.perf_counter()
    absent_runtime = tuple(output / "runtime_unavailable" / key
                           for key in ("source", "torch", "hf"))
    try:
        for label, expected in (("fresh", OBS.STAGES), ("exact_resume", ()),
                                ("missing_raw_mesh_resume", ("mesh", "report"))):
            OBS.require(OBS.digest(root / "protocol.json") == FROZEN_PROTOCOL_SHA256,
                        "retained frozen protocol changed")
            OBS.require(OBS.source_files() == source["source_files"]
                        and research_sources() == source["phase31_files"],
                        "execution source bytes changed")
            validate_sampling_record(original, job, sampling)
            paths = runtime_paths if label == "fresh" else absent_runtime
            if label != "fresh":
                OBS.require(not any(p.exists() or p.is_symlink() for p in paths),
                            "resume runtime-probe paths must remain absent")
            if label == "missing_raw_mesh_resume":
                removed = OBS.file_identity(task / "raw_mesh.npz")
                OBS.require(removed == previous["artifacts"]["raw_mesh.npz"],
                            "raw mesh changed before controlled recovery")
                OBS.write_json(output / "recovery_mutation.json", {
                    "removed_file": "task/raw_mesh.npz", "identity_before_removal": removed,
                    "at_utc": OBS.utc_now(), "prediction_or_fusion_removed": False,
                })
                (task / "raw_mesh.npz").unlink()
            command = [sys.executable, "-m", "printforge", "object-run", "--backend", "mapanything",
                       "--manifest", str(inputs / "job.json"), "--output", str(task),
                       "--config", str(output / "pipeline_config.json"),
                       "--model-config", str(output / "model_config.json")]
            for flag, path in zip(("source-dir", "torch-home", "hf-home"), paths, strict=True):
                command.extend(["--" + flag, str(path)])
            print(json.dumps({"condition": condition, "step": label, "status": "starting"}),
                  flush=True)
            timeout = protocol["execution"]["fresh_timeout_seconds" if label == "fresh"
                                             else "resume_timeout_seconds"]
            if label == "fresh":
                summary["new_model_inference_attempted"] = True
                # A failed CLI may already have performed inference before a
                # later stage failed; its execution must not be called false.
                summary["new_model_inference_executed"] = None
                OBS.write_json(output / "summary.json", summary)
            process = OBS.invoke_process(command, output / "runs" / label, timeout_seconds=timeout)
            OBS.preserve_checkpoint(task, output / "runs" / label)
            entry = {"step": label, "process": process,
                     "runtime_directories_deliberately_absent": label != "fresh"}
            summary["runs"].append(entry)
            OBS.require(process["returncode"] == 0 and not process["timed_out"],
                        f"{condition}/{label} CLI failed; logs and checkpoint retained")
            current = OBS.snapshot(task)
            OBS.require(current["report"]["config"] == json.loads(json.dumps(asdict(config))),
                        "effective fusion configuration differs")
            entry.update(OBS.transition(current, previous, expected))
            if label == "fresh":
                summary["model"] = OBS.validate_fresh_prediction(
                    current["report"], job, protocol, options)
                summary["new_model_inference_executed"] = True
                fresh = current
            else:
                OBS.require(not any(p.exists() or p.is_symlink() for p in paths),
                            "resume created a model runtime path")
                OBS.require(current["artifacts"] == fresh["artifacts"],
                            "recovery output bytes differ from the fresh artifacts")
            OBS.require(OBS.source_files() == source["source_files"]
                        and research_sources() == source["phase31_files"],
                        "execution source changed during the CLI")
            validate_sampling_record(original, job, sampling)
            previous = current
            OBS.write_json(output / "summary.json", summary)
        batch = load_prediction_bundle(task / "predictions.npz")
        expected_wh = tuple(case["model_output_size_wh"])
        OBS.require(all((v.width, v.height) == expected_wh for v in batch.views),
                    "actual model tensor budget differs from the fixed case")
        chains = compose_original_pixel_mappings(original, job, sampling,
                                                  batch.metadata["pixel_mappings"])
        OBS.write_json(output / "pixel_chains.json", list(chains))
        with np.load(task / "fusion.npz", allow_pickle=False) as volume, \
                np.load(task / "raw_mesh.npz", allow_pickle=False) as mesh:
            support = diagnose_object_support(
                volume["indices"], volume["distances"], volume["weights"],
                mesh["vertices"], mesh["faces"], voxel_size_m=config.voxel_size_m,
                origin_m=config.origin_m, min_weight=config.min_weight,
                grid_tolerance=protocol["evaluation"]["boundary_midpoint_tolerance_voxels"],
            )
        topology = previous["report"]["mesh"]["raw_topology"]
        OBS.require(support["boundary_edges"] == topology["boundary_edge_count"]
                    and support["face_count"] == topology["face_count"],
                    "support diagnostic topology differs from the task")
        support["per_view_sampling"] = support_records(batch, job, config)
        OBS.write_json(output / "support_diagnostics.json", support)
        if topology["face_count"]:
            review = _legacy("render_review").build_review(inputs, task, output / "review.html")
            summary["review"] = {"status": "ready", "file": "review.html",
                                 "size_bytes": review["bytes"], "sha256": review["sha256"],
                                 "views": review["views"], "faces": review["faces"]}
        else:
            summary["review"] = {"status": "unavailable", "reason": "empty_mesh"}
        summary.update(status="completed", artifacts=previous["artifacts"],
                       support_file=OBS.file_identity(output / "support_diagnostics.json"),
                       pixel_chains_file=OBS.file_identity(output / "pixel_chains.json"),
                       raw_topology=topology, topology=previous["report"]["mesh"]["topology"],
                       physical_scale_verified=False, printability_verified=False)
    except Exception as exc:
        summary.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - started
        OBS.write_json(output / "summary.json", summary)
    return summary


def run_case(protocol_path, case_id, inputs, source_dir, torch_home, hf_home):
    protocol, case, _ = protocol_case(protocol_path, case_id, inference=True)
    root = Path(inputs).resolve(strict=True)
    OBS.require(not (root / "case_summary.json").exists(), "a prior study must not be overwritten")
    plan = preparation_plan(root, protocol, case)
    # ObjectJob snapshots contain tuples (for example camera distortion).
    # JSON round-trips them as lists; compare the same canonical bytes used
    # by the frozen identity rather than Python container implementations.
    OBS.require(canonical(plan) == canonical(read_json(root / "preparation_plan.json"))
                and plan["plan_sha256"] == case["prepared_plan_sha256"],
                "input plan differs from its pre-inference frozen identity")
    source = OBS.execution_source()
    OBS.require(source["git_status_porcelain"] == "", "model study requires a clean source tree")
    if source["github"]["GITHUB_SHA"] is not None:
        OBS.require(source["github"]["GITHUB_SHA"] == source["git_head"],
                    "actual checkout differs from the declared GitHub source")
    source["phase31_files"] = research_sources()
    OBS.write_json(root / "source_provenance.json", source)
    shutil.copyfile(protocol_path, root / "protocol.json")
    summary = {
        "schema_version": "printforge-paired-object-case-v1", "status": "running",
        "case_id": case_id, "protocol_sha256": FROZEN_PROTOCOL_SHA256,
        "source_provenance": OBS.file_identity(root / "source_provenance.json"),
        "preparation_plan": OBS.file_identity(root / "preparation_plan.json"),
        "conditions": {}, "reference_evaluation": {"status": "not_run"},
        "geometry_quality_required_for_software_success": False,
        "default_policy_promoted": False,
    }
    started = time.perf_counter()
    runtime = tuple(Path(p).absolute() for p in (source_dir, torch_home, hf_home))
    try:
        for name in CONDITIONS:
            result = run_condition(root, name, protocol, case, runtime, source)
            summary["conditions"][name] = {
                "status": result["status"], "summary_file": name + "/summary.json",
                "summary_identity": OBS.file_identity(root / name / "summary.json"),
                "review": result["review"],
            }
            OBS.write_json(root / "case_summary.json", summary)
        complete = all(value["status"] == "completed" for value in summary["conditions"].values())
        OBS.require(preparation_plan(root, protocol, case) == plan,
                    "source inputs or evaluation reference manifest changed during the study")
        if complete and case["dataset"] == "navi":
            from printforge.datasets.navi_object import load_navi_reference_views
            from printforge.evaluation.object_reference import evaluate_paired_object_reference

            references = load_navi_reference_views(root / "original")
            evaluation = evaluate_paired_object_reference(
                references,
                {name: load_prediction_bundle(root / name / "task/predictions.npz")
                 for name in CONDITIONS},
                {name: read_json(root / name / "pixel_chains.json") for name in CONDITIONS},
                reference_unit="millimeter", meters_per_reference_unit=0.001,
                unit_evidence=protocol["evaluation"]["navi_unit_evidence"],
                block_size_px=protocol["evaluation"]["fit_block_size_px"],
                min_fit_per_view=protocol["evaluation"]["minimum_joint_fit_samples_per_view"],
                samples_output=root / "reference_samples.npz",
            )
            OBS.write_json(root / "reference_evaluation.json", evaluation)
            summary["reference_evaluation"] = {
                "status": "evaluated", "file": "reference_evaluation.json",
                **OBS.file_identity(root / "reference_evaluation.json"),
            }
        else:
            summary["reference_evaluation"] = {
                "status": "unavailable", "reason": "condition_execution_failed" if not complete
                else "no_independent_reference_depth_or_physical_scale_for_this_case",
            }
        summary["status"] = "completed" if complete else "failed"
    except Exception as exc:
        summary.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    finally:
        summary["elapsed_seconds"] = time.perf_counter() - started
        OBS.write_json(root / "case_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    run = sub.add_parser("run")
    for command in (prepare, run):
        command.add_argument("--protocol", type=Path, required=True)
        command.add_argument("--case", required=True)
    prepare.add_argument("--cache", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    run.add_argument("--inputs", type=Path, required=True)
    for key in ("source-dir", "torch-home", "hf-home"):
        run.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare_case(args.protocol, args.case, args.cache, args.output)
    else:
        result = run_case(args.protocol, args.case, args.inputs, args.source_dir,
                          args.torch_home, args.hf_home)
    print(json.dumps({"status": result["status"], "case_id": args.case}, allow_nan=False))
    return 0 if result["status"] in ("prepared", "completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
