"""Summarize retained Phase 3.1 results without inference or metric recomputation.

Producer summaries and their referenced JSON files are byte-bound first. The
exact producing Git objects supply the code/protocol identity, so this later
analysis script need not belong to that producing checkout. Software audit and
browser outcomes remain separate from geometric quality. JSON preserves metric
values in metres; Markdown explicitly converts dimensional errors to mm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from functools import cache
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[3]
PRODUCER = "8cbfbf1a3d339a162024ca556158a477884af989"
PROTOCOL_PATH = "docs/research/phase31/paired_protocol.json"
CONDITIONS = ("full_frame", "mask_roi")
DOMAINS = ("own_domain", "shared_domain", "joint_valid_shared_domain")
STEPS = ("fresh", "exact_resume", "missing_raw_mesh_resume")
MAX_JSON_BYTES = 16 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def identity(path):
    require(path.is_file() and not path.is_symlink(), f"expected regular evidence file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def safe_file(root, relative):
    name = PurePosixPath(relative)
    require(
        str(name) == relative
        and not name.is_absolute()
        and all(part not in {".", ".."} for part in name.parts),
        "unsafe evidence path",
    )
    path = root
    for part in name.parts:
        path = path / part
        require(not path.is_symlink(), "evidence path contains a symlink")
    require(
        path.is_file() and path.resolve().is_relative_to(root.resolve()),
        f"missing evidence: {relative}",
    )
    return path


def read_json(path):
    require(path.stat().st_size <= MAX_JSON_BYTES, "JSON evidence exceeds the summary budget")

    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("nonfinite JSON constant: " + value)

    return json.loads(path.read_bytes(), object_pairs_hook=pairs, parse_constant=invalid)


def bound_json(root, relative, expected, evidence):
    path = safe_file(root, relative)
    actual = identity(path)
    require(
        actual == {key: expected[key] for key in ("sha256", "size_bytes")},
        "retained identity differs: " + relative,
    )
    evidence[relative] = actual
    return read_json(path)


@cache
def git_blob(source, relative):
    name = PurePosixPath(relative)
    require(
        not name.is_absolute() and str(name) == relative and ".." not in name.parts,
        "invalid Git source path",
    )
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{source}:{relative}"])


@cache
def git_tree(source):
    tree = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", source + "^{tree}"],
        text=True,
    ).strip()
    names = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", source],
        text=True,
    ).splitlines()
    numerical = {
        name
        for name in names
        if name.startswith("src/printforge/") and PurePosixPath(name).suffix in (".py", ".json")
    }
    numerical.update(("scripts/research/phase30/run_object_study.py", "src/printforge/__main__.py"))
    research = {
        name
        for name in names
        if PurePosixPath(name).parent == PurePosixPath("scripts/research/phase31")
        and PurePosixPath(name).suffix in (".py", ".html")
    }
    return tree, {"source_files": numerical, "phase31_files": research}


def validate_source(source, expected):
    tree, inventories = git_tree(expected)
    require(
        source["git_head"] == expected
        and source["git_head_tree"] == tree
        and source["git_status_porcelain"] == "",
        "producing Git identity differs",
    )
    for inventory, names in inventories.items():
        require(set(source[inventory]) == names, "producing file inventory differs")
        for name, declared in source[inventory].items():
            raw = git_blob(expected, name)
            require(
                declared == {"size_bytes": len(raw), "sha256": sha(raw)},
                "producing file bytes differ: " + name,
            )
    github = source["github"]
    require(github["GITHUB_SHA"] == expected, "producing GitHub SHA differs")
    for key in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"):
        require(
            isinstance(github[key], str) and github[key].isdigit(), "missing GitHub run identity"
        )
    expected_url = (
        f"{github['GITHUB_SERVER_URL']}/{github['GITHUB_REPOSITORY']}"
        f"/actions/runs/{github['GITHUB_RUN_ID']}"
    )
    require(source["github_run_url"] == expected_url, "producing run URL differs")
    return {
        "commit": expected,
        "tree": tree,
        "repository": github["GITHUB_REPOSITORY"],
        "run_id": github["GITHUB_RUN_ID"],
        "run_attempt": github["GITHUB_RUN_ATTEMPT"],
        "run_url": expected_url,
        "file_inventory_verified_against_git": True,
    }


def software_outcomes(root, case_id, case_summary, provenance, protocol_sha, expected, evidence):
    result = {}
    for name, relative, schema in (
        ("independent_audit", "independent_audit.json", "printforge-paired-object-audit-v1"),
        ("browser", "browser/browser_validation.json", "printforge-phase31-browser-review-v1"),
    ):
        if not (root / relative).exists():
            result[name] = {"status": "not_retained", "quality_claim": False}
            continue
        path = safe_file(root, relative)
        document = read_json(path)
        evidence[relative] = identity(path)
        require(document["schema_version"] == schema, "unexpected software evidence schema")
        if name == "independent_audit":
            require(document.get("case_id") in (None, case_id), "audit case identity differs")
            declared = document.get("protocol_sha256", document.get("expected_protocol_sha256"))
            require(declared == protocol_sha, "audit protocol identity differs")
            require(
                document["auditor_sha256"]
                == sha(git_blob(expected, "scripts/research/phase31/audit_paired_study.py")),
                "audit implementation differs from the producing commit",
            )
            if document.get("correctness_passed") is True:
                require(
                    document["prepared_plan_sha256"] == case_summary["_prepared_plan_sha256"],
                    "audit input-plan identity differs",
                )
        else:
            require(
                document["script"]["sha256"]
                == sha(git_blob(expected, "scripts/research/phase31/verify_reviews.py")),
                "browser validator implementation differs",
            )
            binding = document.get("case_identity")
            if binding is not None:
                require(
                    binding["case_id"] == case_id
                    and binding["production_commit"] == expected
                    and binding["production_run_id"] == provenance["run_id"]
                    and binding["production_run_attempt"] == provenance["run_attempt"]
                    and binding["case_summary"] == evidence["case_summary.json"]
                    and binding["source_provenance"] == evidence["source_provenance.json"]
                    and binding["protocol"] == evidence["protocol.json"],
                    "browser evidence belongs to different retained results",
                )
            elif document["status"] != "failed":
                raise ValueError("successful browser evidence lacks its source/case binding")
        result[name] = {
            "status": document["status"],
            "quality_claim": False,
            "retained_file": relative,
            "record": document,
        }
    return result


def failed_checkpoint(root, name, summary, evidence):
    """Retain observed partial progress without changing the producer's verdict."""
    relative = f"{name}/task/state.json"
    if not (root / relative).exists():
        return {"status": "not_retained"}
    path = safe_file(root, relative)
    state = read_json(path)
    evidence[relative] = identity(path)
    require(
        state["schema_version"] == "printforge-object-pipeline-v1"
        and state["job_fingerprint"] == summary["job_fingerprint"],
        "failed checkpoint belongs to a different job",
    )
    for stage in state["stages"].values():
        for artifact, expected in stage["artifacts"].items():
            artifact_path = safe_file(root, f"{name}/task/{artifact}")
            actual = identity(artifact_path)
            require(actual == expected, "retained partial artifact identity differs")
            evidence[artifact_path.relative_to(root).as_posix()] = actual
    result = {
        "status": state["status"],
        "active_stage": state.get("active_stage"),
        "failed_stage": state.get("failed_stage"),
        "stages": state["stages"],
        "producer_condition_verdict_modified": False,
    }
    relative = f"{name}/task/prediction.json"
    prediction = state["stages"].get("prediction", {})
    if prediction.get("status") == "completed" and "prediction.json" in prediction["artifacts"]:
        result["retained_adapter_predict_executed"] = read_json(safe_file(root, relative))[
            "adapter_predict_executed"
        ]
    relative = f"{name}/task/report.json"
    if (root / relative).exists():
        path = safe_file(root, relative)
        report = read_json(path)
        evidence[relative] = identity(path)
        require(report["job_id"] == state["job_id"], "partial report job differs")
        result["retained_task_report"] = report
    return result


def condition_results(root, name, entry, evidence):
    if entry is None:
        return {"status": "not_recorded", "reason": "terminal failed case has no condition record"}
    require(entry["summary_file"] == f"{name}/summary.json", "condition path differs")
    summary = bound_json(root, entry["summary_file"], entry["summary_identity"], evidence)
    require(
        summary["schema_version"] == "printforge-paired-object-condition-v1"
        and summary["condition"] == name
        and summary["status"] == entry["status"]
        and summary["status"] in ("completed", "failed")
        and summary["review"] == entry["review"],
        "condition summary identity/status differs",
    )
    runs = summary["runs"]
    require([run["step"] for run in runs] == list(STEPS[: len(runs)]), "run sequence differs")
    resources = []
    for run in runs:
        relative = f"{name}/runs/{run['step']}/process.json"
        path = safe_file(root, relative)
        process = read_json(path)
        require(process == run["process"], "process record differs from condition summary")
        evidence[relative] = identity(path)
        resource_path = safe_file(root, f"{name}/runs/{run['step']}/resource_usage.json")
        require(read_json(resource_path) == process["resources"], "resource record differs")
        evidence[resource_path.relative_to(root).as_posix()] = identity(resource_path)
        resources.append(
            {
                "step": run["step"],
                "elapsed_seconds": process["elapsed_seconds"],
                "returncode": process["returncode"],
                "timed_out": process["timed_out"],
                "executed_stages": run.get("executed_stages"),
                "reused_stages": run.get("reused_stages"),
                "resources": process["resources"],
            }
        )
    result = {
        "status": summary["status"],
        "error": summary.get("error"),
        "new_model_inference_attempted": summary["new_model_inference_attempted"],
        "new_model_inference_executed": summary["new_model_inference_executed"],
        "condition_elapsed_seconds": summary["elapsed_seconds"],
        "review": summary["review"],
        "invocations": resources,
    }
    if summary["status"] == "completed":
        require(
            len(runs) == 3 and all(r["returncode"] == 0 and not r["timed_out"] for r in resources),
            "completed condition lacks successful runs",
        )
        report = bound_json(
            root, f"{name}/task/report.json", summary["artifacts"]["report.json"], evidence
        )
        support = bound_json(
            root, f"{name}/support_diagnostics.json", summary["support_file"], evidence
        )
        bound_json(root, f"{name}/pixel_chains.json", summary["pixel_chains_file"], evidence)
        for key in ("raw_topology", "topology"):
            require(summary[key] == report["mesh"][key], "topology record differs from task report")
        require(
            support["schema_version"] == "printforge-object-support-diagnostics-v1"
            and support["boundary_edges"] == summary["raw_topology"]["boundary_edge_count"]
            and support["face_count"] == summary["raw_topology"]["face_count"],
            "support and raw topology disagree",
        )
        views = support["per_view_sampling"]
        require(
            len(views) == 8 and len({row["image_id"] for row in views}) == 8,
            "support must retain eight distinct views",
        )
        fields = set(views[0]) - {"image_id"}
        require(all(set(row) == fields | {"image_id"} for row in views), "support columns differ")
        for row in views:
            require(
                all(type(row[key]) is int and row[key] >= 0 for key in fields),
                "support counts must be nonnegative integers",
            )
        result.update(
            support=support,
            support_totals={key: sum(row[key] for row in views) for key in sorted(fields)},
            raw_topology=summary["raw_topology"],
            topology=summary["topology"],
            model=summary["model"],
            physical_scale_verified=False,
            printability_verified=False,
        )
    else:
        result["failure_checkpoint"] = failed_checkpoint(root, name, summary, evidence)
    return result


def reference_results(root, summary, case, evidence):
    declaration = summary["reference_evaluation"]
    if declaration["status"] != "evaluated":
        return declaration
    require(
        case["dataset"] == "navi" and case["independent_reference_accuracy_available"] is True,
        "accuracy results cannot be assigned to a support-only case",
    )
    require(declaration["file"] == "reference_evaluation.json", "reference report path differs")
    report = bound_json(root, "reference_evaluation.json", declaration, evidence)
    require(
        report["schema_version"] == "printforge-paired-object-reference-v1"
        and report["status"] == "evaluated"
        and report["error_length_unit"] == "meter"
        and report["meters_per_reference_unit"] == 0.001
        and report["predictions_modified"] is False,
        "reference report contract differs",
    )
    order, shared = report["view_order"], report["shared_domains"]
    require(
        len(order) == len(shared) == 8 and [row["image_id"] for row in shared] == order,
        "reference view order differs",
    )
    for name in CONDITIONS:
        value = report["conditions"][name]
        require(len(value["domains"]) == 8, "reference domain count differs")
        for mode in ("native", "scale_aligned"):
            for domain in DOMAINS:
                statistics = value[mode][domain]
                if statistics["status"] != "evaluated":
                    continue
                per_view = statistics["per_view"]
                require(len(per_view) == 8, "reference statistics lost a view")
                count = sum(row["count"] for row in per_view)
                require(
                    statistics["pooled"]["count"] == count
                    and statistics["equal_view_macro"]["total_views"] == 8
                    and statistics["equal_view_macro"]["views_with_samples"]
                    == sum(row["status"] == "evaluated" for row in per_view),
                    "reference sample or macro denominators differ",
                )
                denominators = domain_counts(report, name, domain)
                require(
                    count == denominators["valid_evaluation_count"],
                    "reference statistics disagree with their coverage record",
                )
    # Keep all reported per-view/pooled/macro statistics unchanged. Array byte
    # hashes belong to the original evaluation report and independent audit.
    return {key: value for key, value in report.items() if key != "sample_array_identities"}


def domain_counts(report, condition, domain):
    shared, own = report["shared_domains"], report["conditions"][condition]["domains"]
    if domain == "own_domain":
        reference = sum(row["own_eval_reference_count"] for row in own)
        valid = sum(row["own_eval_prediction_valid_count"] for row in own)
    else:
        reference = sum(row["shared_eval_reference_count"] for row in shared)
        key = (
            "joint_valid_eval_count"
            if domain == "joint_valid_shared_domain"
            else (f"{condition}_valid_eval_count")
        )
        valid = sum(row[key] for row in shared)
    return {"reference_evaluation_count": reference, "valid_evaluation_count": valid}


def summarize_case(directory, protocol, protocol_sha, expected):
    root = Path(directory).resolve(strict=True)
    evidence = {}
    path = safe_file(root, "case_summary.json")
    summary = read_json(path)
    evidence["case_summary.json"] = identity(path)
    require(
        summary["schema_version"] == "printforge-paired-object-case-v1"
        and summary["status"] in ("completed", "failed")
        and summary["protocol_sha256"] == protocol_sha
        and summary["default_policy_promoted"] is False,
        "invalid terminal case summary",
    )
    case_id = summary["case_id"]
    require(case_id in protocol["cases"], "unlisted case")
    case = protocol["cases"][case_id]
    retained = safe_file(root, "protocol.json")
    require(identity(retained)["sha256"] == protocol_sha, "retained protocol differs")
    evidence["protocol.json"] = identity(retained)
    source = bound_json(root, "source_provenance.json", summary["source_provenance"], evidence)
    provenance = validate_source(source, expected)
    plan = bound_json(root, "preparation_plan.json", summary["preparation_plan"], evidence)
    require(
        evidence["preparation_plan.json"]["sha256"] == case["prepared_plan_file_sha256"]
        and plan["plan_sha256"] == case["prepared_plan_sha256"]
        and sha(canonical({k: v for k, v in plan.items() if k != "plan_sha256"}))
        == plan["plan_sha256"],
        "prepared input-plan identity differs",
    )
    summary["_prepared_plan_sha256"] = plan["plan_sha256"]
    require(set(summary["conditions"]) <= set(CONDITIONS), "unknown condition")
    if summary["status"] == "completed":
        require(set(summary["conditions"]) == set(CONDITIONS), "completed case lacks a condition")
    conditions = {
        name: condition_results(root, name, summary["conditions"].get(name), evidence)
        for name in CONDITIONS
    }
    if summary["status"] == "completed":
        require(
            all(row["status"] == "completed" for row in conditions.values()),
            "completed case contains a failed condition",
        )
    reference = reference_results(root, summary, case, evidence)
    software = software_outcomes(
        root, case_id, summary, provenance, protocol_sha, expected, evidence
    )
    return case_id, {
        "status": summary["status"],
        "error": summary.get("error"),
        "role": case["role"],
        "dataset": case["dataset"],
        "model_output_size_wh": case["model_output_size_wh"],
        "producer": provenance,
        "conditions": conditions,
        "reference_evaluation": reference,
        "software_validation": software,
        "retained_evidence_identities": evidence,
    }


def summarize(protocol_path, case_roots, expected_source):
    require(
        expected_source == PRODUCER, "this results summary requires the specified production SHA"
    )
    path = Path(protocol_path)
    protocol = read_json(path)
    raw = path.read_bytes()
    require(raw == git_blob(expected_source, PROTOCOL_PATH), "protocol differs from producing Git")
    require(
        protocol["schema_version"] == "printforge-paired-object-study-v1"
        and protocol["status"] == "frozen_before_model_inference"
        and protocol["conditions"] == list(CONDITIONS),
        "invalid frozen protocol",
    )
    for case in protocol["cases"].values():
        require(
            sha(git_blob(expected_source, case["source_protocol_path"]))
            == case["source_protocol_sha256"],
            "source subprotocol pin differs",
        )
    results = {}
    for directory in case_roots:
        case_id, value = summarize_case(directory, protocol, sha(raw), expected_source)
        require(case_id not in results, "duplicate case artifact input")
        results[case_id] = value
    require(set(results) == set(protocol["cases"]), "supply exactly every fixed case artifact root")
    producing_runs = {canonical(value["producer"]) for value in results.values()}
    require(len(producing_runs) == 1, "case artifacts are from different producing runs/attempts")
    return {
        "schema_version": "printforge-phase31-results-summary-v1",
        "status": "summarized",
        "source_protocol_sha256": sha(raw),
        "expected_production_source": expected_source,
        "frozen_pipeline": protocol["pipeline"],
        "producer": next(iter(results.values()))["producer"],
        "summarizer_sha256": sha(Path(__file__).read_bytes()),
        "cases": dict(sorted(results.items())),
        "raw_error_length_unit": "meter",
        "markdown_error_length_unit": "millimeter",
        "markdown_meter_to_millimeter_factor": 1000,
        "accuracy_averaged_across_cases": False,
        "new_metrics_or_thresholds_introduced": False,
        "model_inference_executed_by_summarizer": False,
        "physical_scale_certified": False,
        "printability_verified": False,
        "interpretation": [
            "Software/audit/browser outcomes are distinct from geometric quality.",
            "Completed execution can retain an empty mesh; unavailable error metrics are not zero.",
            "CO3D cases have no independent reference accuracy and enter no accuracy average.",
            "NAVI scan/manual alignment is an uncertain reference for one object/scene.",
            "Shared joint-valid errors require the reported reference denominators and coverage.",
            "Macro averages include only views with samples; pooled metrics weight pixels.",
            "Scale alignment is evaluation-only; native outputs/meshes remain unchanged.",
            "Nearest original pixel IDs differ from continuous rays; quantization is retained.",
            "Source masks provide extra ROI input information, including NAVI scan-derived labels.",
            "CLI wall time/RSS include loading, inference, fusion and reports, not forward only.",
            "This summary binds retained JSON and producing Git bytes; independent numerical "
            "verification is reported separately, not rerun by this script.",
        ],
    }


def cell(value, *, factor=1.0, digits=3):
    if value is None:
        return "unavailable"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        require(math.isfinite(value), "cannot render nonfinite summary values")
        if isinstance(value, int) and factor == 1:
            return str(value)
        return f"{value * factor:.{digits}f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(cell(v) for v in row) + " |" for row in rows],
        "",
    ]


def markdown(summary):
    cases = summary["cases"]
    lines = [
        "# Phase 3.1 retained paired results",
        "",
        f"Production commit: `{summary['expected_production_source']}`. "
        f"[GitHub run]({summary['producer']['run_url']}), "
        f"attempt {summary['producer']['run_attempt']}.",
        "",
        "The tables summarize the frozen full-frame/ROI comparison. "
        "Software validation is separate from geometric quality. "
        "No accuracy average combines CO3D with NAVI.",
        "",
        "## Execution and validation",
        "",
    ]
    rows = []
    for case_id, case in cases.items():
        rows.append(
            [
                case_id,
                case["status"],
                case["conditions"]["full_frame"]["status"],
                case["conditions"]["mask_roi"]["status"],
                case["software_validation"]["independent_audit"]["status"],
                case["software_validation"]["browser"]["status"],
                case["reference_evaluation"]["status"],
            ]
        )
    lines += table(
        [
            "Case",
            "Case execution",
            "Full frame",
            "ROI",
            "Independent audit",
            "Browser",
            "Reference evaluation",
        ],
        rows,
    )
    lines += [
        "## Foreground and fusion support",
        "",
        "Counts sum the eight views. Raw model validity includes background pixels; "
        "foreground intersection and final fusion support are separate counts. "
        f"The frozen maximum depth is {summary['frozen_pipeline']['max_depth_m']} model metres.",
        "",
    ]
    rows = []
    for case_id, case in cases.items():
        for name, condition in case["conditions"].items():
            counts = condition.get("support_totals", {})
            rows.append(
                [
                    case_id,
                    name,
                    counts.get("model_grid_pixels"),
                    *[
                        counts.get(key)
                        for key in (
                            "mapped_foreground_pixels",
                            "raw_model_valid_pixels",
                            "foreground_and_model_valid_pixels",
                            "stride_supported_samples",
                            "excluded_maximum_depth",
                            "final_fusion_input_samples",
                        )
                    ],
                ]
            )
    lines += table(
        [
            "Case",
            "Condition",
            "Model pixels",
            "Mapped FG",
            "Raw model valid",
            "FG & model valid",
            "Stride supported",
            "Excluded: depth limit",
            "Final fusion samples",
        ],
        rows,
    )
    lines += [
        "## Mesh topology and retained support",
        "",
        "Raw and derived topology are retained separately. Components and boundary support "
        "describe the raw mesh; they are not accuracy or independent-view counts.",
        "",
    ]
    rows, adjacency = [], []
    for case_id, case in cases.items():
        for name, condition in case["conditions"].items():
            support = condition.get("support", {})
            for stage, key in (("raw", "raw_topology"), ("derived", "topology")):
                topology = condition.get(key, {})
                rows.append(
                    [
                        case_id,
                        name,
                        stage,
                        *[
                            topology.get(k)
                            for k in (
                                "vertex_count",
                                "face_count",
                                "boundary_edge_count",
                                "non_manifold_edge_count",
                                "non_manifold_vertex_count",
                                "watertight",
                            )
                        ],
                    ]
                )
            borders = support.get("boundary_midpoint_adjacency", {})
            adjacency.append(
                [
                    case_id,
                    name,
                    support.get("retained_voxels"),
                    support.get("complete_eight_corner_cells"),
                    support.get("indexed_face_components"),
                    support.get("largest_component_faces"),
                    *[
                        borders.get(k)
                        for k in (
                            "all_incident_cells_complete",
                            "complete_and_incomplete_incident_cells",
                            "no_incident_cell_complete",
                        )
                    ],
                ]
            )
    lines += table(
        [
            "Case",
            "Condition",
            "Mesh",
            "Vertices",
            "Faces",
            "Boundary edges",
            "Nonmanifold edges",
            "Nonmanifold vertices",
            "Watertight",
        ],
        rows,
    )
    lines += table(
        [
            "Case",
            "Condition",
            "Voxels",
            "Complete cells",
            "Face components",
            "Largest component faces",
            "Boundary: all complete",
            "Boundary: mixed",
            "Boundary: none complete",
        ],
        adjacency,
    )
    lines += [
        "## Invocation resources",
        "",
        "Fresh/resume wall time covers the complete CLI. RSS is its OS process high-water "
        "mark, not a simultaneous sum of all process-tree memory. GiB = bytes / 2^30.",
        "",
    ]
    rows = []
    for case_id, case in cases.items():
        for name, condition in case["conditions"].items():
            for run in condition.get("invocations", []):
                resources = run["resources"]
                rows.append(
                    [
                        case_id,
                        name,
                        run["step"],
                        run["returncode"],
                        run["timed_out"],
                        cell(run["elapsed_seconds"]),
                        cell(resources.get("peak_process_rss_bytes"), factor=1 / 1024**3),
                        cell(resources.get("user_cpu_seconds")),
                        cell(resources.get("system_cpu_seconds")),
                    ]
                )
    lines += table(
        [
            "Case",
            "Condition",
            "Invocation",
            "Exit",
            "Timed out",
            "Wall s",
            "Peak RSS GiB",
            "User CPU s",
            "System CPU s",
        ],
        rows,
    )
    for case_id, case in cases.items():
        reference = case["reference_evaluation"]
        if reference["status"] != "evaluated":
            continue
        lines += [
            f"## {case_id}: reference accuracy",
            "",
            "All dimensional errors below are **mm**, converted from retained metre values "
            "by ×1000. AbsRel is shown as percent. JSON retains all original metre-valued "
            "MAE/RMSE/p90 and normalized/camera/anchor metrics, including every view.",
            "",
            "Own/shared/joint-valid are different domains. Counts are evaluation pixels only. "
            "For joint-valid scores the denominator remains the shared reference domain "
            "before either prediction-valid filter. Macro results disclose sampled views.",
            "",
        ]
        for aggregation, title in (
            ("pooled", "Pooled pixels"),
            ("equal_view_macro", "Equal-view macro"),
        ):
            lines += [f"### {title}", ""]
            rows = []
            for mode in ("native", "scale_aligned"):
                for domain in DOMAINS:
                    for name in CONDITIONS:
                        stats = reference["conditions"][name][mode][domain]
                        count = domain_counts(reference, name, domain)
                        value = stats.get(aggregation, {})
                        macro = stats.get("equal_view_macro", {})
                        rows.append(
                            [
                                mode,
                                domain,
                                name,
                                count["reference_evaluation_count"],
                                stats.get("pooled", {}).get("count"),
                                f"{macro.get('views_with_samples', 'unavailable')}/8",
                                cell(value.get("depth_rmse"), factor=1000),
                                cell(value.get("anchor_xyz_rmse"), factor=1000),
                                cell(value.get("depth_absrel_mean"), factor=100),
                                stats.get("reason", value.get("status", stats["status"])),
                            ]
                        )
            lines += table(
                [
                    "Mode",
                    "Domain",
                    "Condition",
                    "Reference eval N",
                    "Used N",
                    "Views",
                    "Z RMSE mm",
                    "Anchor XYZ RMSE mm",
                    "AbsRel %",
                    "Status",
                ],
                rows,
            )
        lines += ["### Shared-domain coverage and fitting", ""]
        rows = []
        for index, shared in enumerate(reference["shared_domains"]):
            rows.append(
                [
                    index,
                    shared["shared_fit_reference_count"],
                    shared["joint_valid_fit_count"],
                    shared["fit_support_sufficient"],
                    shared["shared_eval_reference_count"],
                    shared["full_frame_valid_eval_count"],
                    cell(shared["full_frame_shared_eval_coverage"], factor=100),
                    shared["mask_roi_valid_eval_count"],
                    cell(shared["mask_roi_shared_eval_coverage"], factor=100),
                    shared["joint_valid_eval_count"],
                ]
            )
        lines += table(
            [
                "View",
                "Shared fit ref N",
                "Joint fit N",
                "Fit sufficient",
                "Shared eval ref N",
                "Full valid N",
                "Full coverage %",
                "ROI valid N",
                "ROI coverage %",
                "Joint eval N",
            ],
            rows,
        )
        lines += ["### Single evaluation-only scales", ""]
        lines += table(
            ["Condition", "Status", "Scale", "Reason"],
            [
                [
                    name,
                    value["evaluation_only_alignment"]["status"],
                    cell(value["evaluation_only_alignment"]["scale"], digits=8),
                    value["evaluation_only_alignment"]["reason"] or "none",
                ]
                for name, value in reference["conditions"].items()
            ],
        )
        lines += ["### Native joint-valid primary metric by view", ""]
        rows = []
        for index, image_id in enumerate(reference["view_order"]):
            metrics = [
                reference["conditions"][name]["native"]["joint_valid_shared_domain"].get(
                    "per_view", [{}] * 8
                )[index]
                for name in CONDITIONS
            ]
            rows.append(
                [
                    index,
                    image_id,
                    metrics[0].get("count"),
                    cell(metrics[0].get("anchor_xyz_rmse"), factor=1000),
                    cell(metrics[1].get("anchor_xyz_rmse"), factor=1000),
                ]
            )
        lines += table(
            [
                "View",
                "Original image ID",
                "Joint eval N",
                "Full anchor RMSE mm",
                "ROI anchor RMSE mm",
            ],
            rows,
        )
    partial = []
    failures = []
    for case_id, case in cases.items():
        if case.get("error"):
            failures.append([case_id, "case", case["error"].get("message")])
        for name, condition in case["conditions"].items():
            if condition.get("error"):
                failures.append([case_id, name, condition["error"].get("message")])
            checkpoint = condition.get("failure_checkpoint", {})
            if "stages" in checkpoint:
                partial.append(
                    [
                        case_id,
                        name,
                        condition["new_model_inference_executed"],
                        checkpoint["stages"].get("prediction", {}).get("status"),
                        checkpoint.get("retained_adapter_predict_executed"),
                        checkpoint.get("failed_stage"),
                    ]
                )
                for stage_name, stage in checkpoint["stages"].items():
                    if stage.get("error"):
                        failures.append(
                            [
                                case_id,
                                f"{name}/{stage_name}",
                                stage["error"]["message"],
                            ]
                        )
        for name, outcome in case["software_validation"].items():
            error = outcome.get("record", {}).get("error")
            if error:
                failures.append([case_id, name, error.get("message")])
    if partial:
        lines += [
            "## Failed-condition checkpoints",
            "",
            "The failed CLI leaves the producer's model-execution confirmation unavailable. "
            "Separately retained, hash-checked checkpoints can still record completed prediction "
            "before a later fusion failure. Neither record changes the failed condition verdict.",
            "",
        ]
        lines += table(
            [
                "Case",
                "Condition",
                "Producer model-executed flag",
                "Prediction checkpoint",
                "Retained adapter-executed flag",
                "Failed stage",
            ],
            partial,
        )
    if failures:
        lines += ["## Retained failure reasons", ""]
        lines += table(["Case", "Scope", "Recorded reason"], failures)
    lines += ["## Interpretation limits", ""]
    lines += ["- " + value for value in summary["interpretation"]]
    lines += [
        "",
        "Physical-scale certification, printability verification and default-policy "
        "promotion remain false.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--case-root", type=Path, action="append", required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()
    require(
        re.fullmatch(r"[0-9a-f]{40}", args.expected_source) is not None,
        "expected source must be a complete Git SHA",
    )
    targets = (args.output_json, args.output_markdown)
    require(
        len({path.absolute() for path in targets}) == 2
        and all(not path.exists() and not path.is_symlink() for path in targets),
        "use two distinct new output files",
    )
    result = summarize(args.protocol, args.case_root, args.expected_source)
    rendered = markdown(result)
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    args.output_markdown.write_text(rendered)
    print(
        json.dumps(
            {
                "status": "summarized",
                "cases": sorted(result["cases"]),
                "json": identity(args.output_json),
                "markdown": identity(args.output_markdown),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
