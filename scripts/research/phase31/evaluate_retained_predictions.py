#!/usr/bin/env python3
"""Supplementary POST-FAILURE diagnostics of the two retained NAVI predictions.

The original paired case remains failed and its planned reference endpoint
remains unavailable. This entry point applies the already frozen metric rules
to completed prediction checkpoints after observing the ROI fusion failure.
It never invokes a model or fusion, changes a budget, or writes into the source
artifact tree. Independent verification uses the exact producer's standalone
NumPy auditor, not the production evaluator a second time.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np

PRODUCER_SHA = "8cbfbf1a3d339a162024ca556158a477884af989"
PROTOCOL_SHA = "0e10e89cdeb0a58cdf5c32986958361056661c43c74ba2199089492e5795f5c0"
RUN_ID = "48784077545"
CONDITIONS = ("full_frame", "mask_roi")
SCHEMA = "printforge-post-failure-retained-prediction-diagnostic-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "symlinks are not accepted in retained evidence")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = identity(path)
    return result


def write_json(path, value):
    require(not path.exists() and not path.is_symlink(), "diagnostic output must be new")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load_auditor(producer):
    revision = subprocess.check_output(
        ["git", "-C", str(producer), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    require(revision == PRODUCER_SHA, "an exact isolated producer checkout is required")
    require(
        not subprocess.check_output(
            ["git", "-C", str(producer), "status", "--porcelain"],
            text=True,
        ).strip(),
        "the isolated producer checkout must remain clean",
    )
    path = producer / "scripts/research/phase31/audit_paired_study.py"
    spec = importlib.util.spec_from_file_location("exact_phase31_reference_auditor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def production_modules(producer):
    require(
        not any(name == "printforge" or name.startswith("printforge.") for name in sys.modules),
        "start a fresh process for exact production imports",
    )
    sys.path.insert(0, str(producer / "src"))
    names = {
        "contracts": "printforge.object_pipeline.contracts",
        "runner": "printforge.object_pipeline.runner",
        "roi": "printforge.object_pipeline.roi",
        "reference": "printforge.evaluation.object_reference",
        "navi": "printforge.datasets.navi_object",
        "runtime": "printforge.foundation_models.pinned_runtime",
    }
    modules = {key: importlib.import_module(name) for key, name in names.items()}
    for name, module in list(sys.modules.items()):
        if name == "printforge" or name.startswith("printforge."):
            filename = getattr(module, "__file__", None)
            if filename:
                require(
                    Path(filename).resolve().is_relative_to(producer / "src"),
                    "a production import escaped the exact producer checkout",
                )
    require("torch" not in sys.modules, "the supplementary diagnostic must not load Torch")
    return modules


def validate_checkpoint(root, condition, job, batch, protocol, case, modules, audit):
    task = root / condition / "task"
    state, prediction = (
        audit.read_json(task, "state.json"),
        audit.read_json(task, "prediction.json"),
    )
    stage = state["stages"]["prediction"]
    require(
        stage["status"] == "completed" and stage["attempts"] == 1,
        "exactly one completed retained prediction invocation is required",
    )
    require(
        set(stage["artifacts"]) == {"prediction.json", "predictions.npz"},
        "retained prediction stage artifact inventory differs",
    )
    for name, expected in stage["artifacts"].items():
        audit.same(identity(audit.safe_file(task, name)), expected, "completed prediction bytes")
    audit.same(state["job_fingerprint"], job.fingerprint, "checkpoint prepared job")
    require(
        prediction["adapter_predict_executed"] is True
        and prediction["backend"] == batch.backend == "mapanything"
        and prediction["view_count"] == len(batch.views) == 8,
        "retained checkpoints do not attest the expected model invocation",
    )
    require(
        batch.length_unit.value == "meter" and batch.coordinate_frame.value == "world",
        "retained geometry units/frame differ",
    )
    metadata, source = prediction["model_metadata"], prediction["source"]
    audit.same(batch.metadata, metadata, "NPZ/JSON model metadata")
    require(
        source["kind"] == "adapter" and "pose_conditioning" not in metadata,
        "unsupported model source or reference-pose conditioning",
    )
    options = {key: protocol["model"][key] for key in ("resolution", "norm_type", "mask_edges")}
    options.update(
        resize_mode="fixed_size", size=case["model_output_size_wh"], record_pixel_mapping=True
    )
    audit.same(source["config"], options, "frozen model options")
    expected = {
        "checkpoint": protocol["model"]["checkpoint"],
        "checkpoint_revision": protocol["model"]["checkpoint_revision"],
        "adapter_source_contract_revision": protocol["model"]["source_revision"],
        "input_modalities": ["rgb", "intrinsics"],
        "inference_use_amp": False,
        "metric_scale_verified": False,
        "pixel_grid": "mapanything-preprocessed",
        "preprocessing_function": "preprocess_inputs",
        "resize_mode": "fixed_size",
        "size": case["model_output_size_wh"],
        "resolution": protocol["model"]["resolution"],
        "norm_type": protocol["model"]["norm_type"],
        "mask_edges": True,
        "input_sha256": [view.image.sha256 for view in job.views],
        "processed_shapes_hw": [list(reversed(case["model_output_size_wh"]))] * 8,
    }
    for key, value in expected.items():
        audit.same(metadata[key], value, "retained model " + key)
    order = metadata["input_order"]
    require(isinstance(order, list) and len(order) == 8, "retained input order is incomplete")
    parents = []
    for path, item, view in zip(order, job.views, batch.views, strict=True):
        recorded = PurePosixPath(path)
        suffix = (condition, "inputs", *PurePosixPath(item.image.relative_path).parts)
        require(
            recorded.is_absolute()
            and ".." not in recorded.parts
            and tuple(recorded.parts[-len(suffix) :]) == suffix,
            "retained absolute input path has a different condition/order",
        )
        parents.append(str(recorded.parent.parent.parent.parent))
        require(
            view.image_id == item.image_id
            and [view.width, view.height] == case["model_output_size_wh"]
            and view.depth_frame.value == "camera"
            and view.depth_convention.value == "camera_z",
            "retained view identity/grid/depth convention differs",
        )
    require(len(set(parents)) == 1, "retained model input paths have mixed case roots")
    lock = modules["runtime"].model_lock()
    require(source["identity"]["runtime"] == "pinned_cpu", "retained runtime is not pinned CPU")
    audit.same(source["identity"]["lock"], lock, "retained model runtime lock")
    audit.same(
        metadata["object_inference_identity"], source["identity"], "model invocation identity"
    )
    runtime = metadata["object_inference_runtime"]
    audit.same(runtime["versions"], lock["runtime_versions"], "retained runtime versions")
    for name, spec in (("mapanything", lock["source"]), ("dinov2", lock["encoder_source"])):
        audit.same(
            runtime["sources"][name],
            {"revision": spec["revision"], "working_tree_clean": True},
            "retained upstream source",
        )
    audit.same(
        runtime["checkpoint_repository"], lock["checkpoint"]["repository"], "checkpoint repository"
    )
    audit.same(
        runtime["checkpoint_revision"], lock["checkpoint"]["revision"], "checkpoint revision"
    )
    for name, value in lock["checkpoint"]["files"].items():
        audit.same(
            runtime["checkpoint_files"][name],
            {"bytes": value["bytes"], "sha256": value["sha256"], "verified": True},
            "retained verified checkpoint file",
        )
    return {
        "stage": stage,
        "model_identity": source["identity"],
        "ordered_input_sha256": metadata["input_sha256"],
        "runtime_evidence": runtime,
        "state_identity": identity(task / "state.json"),
    }


def independent_data(root, condition, prepared, chains, protocol, case, audit):
    width, height = case["model_output_size_wh"]
    shapes = {
        "depth": (height, width),
        "confidence": (height, width),
        "valid_mask": (height, width),
        "pointmap": (height, width, 3),
        "world_from_camera": (4, 4),
        "intrinsics": (3, 3),
    }
    arrays = audit.LEGACY.read_npz(
        root / condition / "task/predictions.npz",
        {"metadata_json": ()}
        | {f"view_{i}_{key}": shape for i in range(8) for key, shape in shapes.items()},
    )
    metadata = audit.LEGACY.read_json_bytes(str(arrays.pop("metadata_json").item()).encode())
    data = []
    original, inputs = prepared["source_rows"], prepared["conditions"][condition]
    for i, (source, row, mapping, chain) in enumerate(
        zip(original, inputs["rows"], metadata["metadata"]["pixel_mappings"], chains, strict=True)
    ):
        _, _, ids = audit.audit_mapping(
            mapping,
            chain,
            source,
            row,
            inputs["sampling"],
            i,
            protocol,
            case["model_output_size_wh"],
        )
        values = {key: arrays[f"view_{i}_{key}"] for key in shapes}
        require(np.isin(values["valid_mask"], (0, 1)).all(), "retained model mask is not 0/1")
        data.append(
            {
                "image_id": source["view"]["image_id"],
                "depth": values["depth"],
                "valid": values["valid_mask"].astype(bool),
                "k": values["intrinsics"],
                "pose": values["world_from_camera"],
                "ids": ids,
                "chain": chain,
                "source": source,
            }
        )
    return data


def run(case_dir, producer_dir, output_dir):
    root, producer = Path(case_dir).resolve(strict=True), Path(producer_dir).resolve(strict=True)
    output = Path(output_dir).absolute()
    require(
        not output.exists() and not output.is_symlink() and output.parent.is_dir(),
        "use a new diagnostic directory under an existing parent",
    )
    require(
        not output.is_relative_to(root) and not output.is_relative_to(producer),
        "diagnostic outputs must remain outside retained artifacts and the producer checkout",
    )
    before = inventory(root)
    output.mkdir()
    audit = load_auditor(producer)
    record = {
        "schema_version": SCHEMA,
        "status": "running",
        "classification": "SUPPLEMENTARY POST-FAILURE RETAINED-PREDICTION DIAGNOSTIC",
        "analysis_decision_after_observing_fusion_failure": True,
        "original_planned_successful_endpoint": False,
        "producer_commit": PRODUCER_SHA,
        "frozen_protocol_sha256": PROTOCOL_SHA,
        "original_workflow_run_id": RUN_ID,
        "case_directory": str(root),
        "new_model_inference_executed": False,
        "fusion_executed": False,
        "voxel_budget_changed": False,
        "model_or_geometry_scale_changed": False,
        "model_validity_filter_changed": False,
        "thresholds_or_fit_rules_changed": False,
        "input_files_before": before,
        "entry_script": identity(Path(__file__)),
        "analysis_runtime": {
            "python": sys.version,
            "numpy": np.__version__,
            "Pillow": importlib.metadata.version("Pillow"),
        },
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        protocol = audit.read_json(root, "protocol.json")
        require(
            identity(root / "protocol.json")["sha256"] == PROTOCOL_SHA, "frozen protocol differs"
        )
        original_case = audit.read_json(root, "case_summary.json")
        source = audit.read_json(root, "source_provenance.json")
        require(
            original_case["case_id"] == "navi_rhino" and original_case["status"] == "failed",
            "this supplement requires the retained failed NAVI case",
        )
        audit.same(
            original_case["reference_evaluation"],
            {"status": "unavailable", "reason": "condition_execution_failed"},
            "original planned reference endpoint",
        )
        require(
            source["git_head"] == source["github"]["GITHUB_SHA"] == PRODUCER_SHA
            and source["github"]["GITHUB_RUN_ID"] == RUN_ID,
            "retained source/run differs",
        )
        base_audit = audit.audit_case(
            root, expected_protocol_sha256=PROTOCOL_SHA, expected_case_id="navi_rhino"
        )
        write_json(output / "original_case_audit.json", base_audit)
        record.update(
            original_case_summary=original_case,
            original_case_status="failed",
            original_reference_endpoint="unavailable",
        )
        failure = audit.read_json(root / "mask_roi/task", "state.json")["stages"]["fusion"]
        require(
            failure["status"] == "failed"
            and failure["error"]["message"]
            == "candidate volume exceeds max_voxels; supply tighter voxel_bounds",
            "original fixed-budget fusion failure differs",
        )
        record["original_fusion_failure"] = failure
        case = protocol["cases"]["navi_rhino"]
        require(
            protocol["evaluation"]["fit_block_size_px"] == 32
            and protocol["evaluation"]["minimum_joint_fit_samples_per_view"] == 16
            and protocol["pipeline"]["max_voxels"] == 2_000_000,
            "frozen numeric rules differ",
        )
        prepared = audit.audit_preparation(root, protocol, case)
        modules = production_modules(producer)
        original_job = modules["contracts"].load_object_job(root / "original/job.json")
        batches, chains, independently_loaded, validated = {}, {}, {}, {}
        for name in CONDITIONS:
            job = modules["contracts"].load_object_job(root / name / "inputs/job.json")
            batch = modules["runner"].load_prediction_bundle(root / name / "task/predictions.npz")
            validated[name] = validate_checkpoint(
                root, name, job, batch, protocol, case, modules, audit
            )
            sampling = audit.read_json(root / name / "inputs", "sampling.json")
            chains[name] = modules["roi"].compose_original_pixel_mappings(
                original_job, job, sampling, batch.metadata["pixel_mappings"]
            )
            write_json(output / f"pixel_chains_{name}.json", list(chains[name]))
            batches[name] = batch
            independently_loaded[name] = independent_data(
                root, name, prepared, chains[name], protocol, case, audit
            )
        record["retained_prediction_validation"] = validated
        shutil.copytree(root / "original", output / "original")
        require(
            inventory(output / "original") == inventory(root / "original"),
            "analysis reference copy differs from bound originals",
        )
        shutil.copyfile(root / "protocol.json", output / "frozen_protocol.json")
        references = modules["navi"].load_navi_reference_views(output / "original")
        evaluation = modules["reference"].evaluate_paired_object_reference(
            references,
            batches,
            chains,
            reference_unit="millimeter",
            meters_per_reference_unit=0.001,
            unit_evidence=protocol["evaluation"]["navi_unit_evidence"],
            block_size_px=32,
            min_fit_per_view=16,
            samples_output=output / "reference_samples.npz",
        )
        evaluation["analysis_context"] = {
            "classification": record["classification"],
            "original_case_status": "failed",
            "original_reference_endpoint": "unavailable",
            "decision_after_observing_fusion_failure": True,
            "new_model_inference_executed": False,
            "original_planned_successful_endpoint": False,
            "frozen_metric_rules_reused_without_changes": True,
        }
        write_json(output / "reference_evaluation.json", evaluation)
        independent = audit.audit_reference(output, prepared, independently_loaded, protocol, case)
        independent["analysis_context"] = evaluation["analysis_context"]
        write_json(output / "independent_reference_audit.json", independent)
        record["independent_reference_audit"] = identity(
            output / "independent_reference_audit.json"
        )
        record["evaluation_report"] = identity(output / "reference_evaluation.json")
        record["reference_samples"] = identity(output / "reference_samples.npz")
        record["production_source_files"] = source["source_files"]
        record["production_research_files"] = source["phase31_files"]
        record["analysis_imports"] = {
            key: {
                "path": str(Path(module.__file__).resolve()),
                **identity(Path(module.__file__).resolve()),
            }
            for key, module in modules.items()
        }
        record["independent_auditor"] = {
            "path": str(Path(audit.__file__).resolve()),
            **identity(Path(audit.__file__).resolve()),
        }
        require("torch" not in sys.modules, "this diagnostic unexpectedly imported Torch")
        record.update(status="completed", torch_loaded=False)
        return evaluation
    except Exception as exc:
        record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        after = inventory(root)
        record["input_files_after"] = after
        record["original_artifact_bytes_unchanged"] = before == after
        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if before != after:
            record["status"] = "failed"
            record["error"] = {
                "type": "InputMutation",
                "message": "retained artifact bytes changed",
            }
        write_json(output / "analysis_record.json", record)
        require(
            before == after, "original retained artifacts changed during supplementary analysis"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--producer-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run(args.case_dir, args.producer_dir, args.output)
    primary = {
        name: {
            "native_joint_macro": result["conditions"][name]["native"]["joint_valid_shared_domain"][
                "equal_view_macro"
            ],
            "aligned_joint": result["conditions"][name]["scale_aligned"][
                "joint_valid_shared_domain"
            ],
            "alignment": result["conditions"][name]["evaluation_only_alignment"],
        }
        for name in CONDITIONS
    }
    print(
        json.dumps(
            {
                "classification": "SUPPLEMENTARY POST-FAILURE",
                "results": primary,
                "shared_domains": result["shared_domains"],
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
