"""Fixed three-method experiments and explicit vertex-fan audit artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from printforge.evaluation.phase20_fingerprints import (
    BASELINE_INPUT_SHA256,
    BASELINE_PYTHON,
    BASELINE_RUN_URL,
    BASELINE_SOURCE_COMMIT,
)
from printforge.evaluation.stress_scenes import build_stress_case, reference_mesh
from printforge.evaluation.visibility_benchmark import (
    Experiment,
    _connected_components,
    _difference,
    _evidence_summary,
    _hash_payload,
    _inputs,
    _provenance,
    _quality_gate,
    _save_mesh,
    _scenario_checks,
    evaluate_surface,
    experiments,
)
from printforge.fusion import (
    WeightedTSDF,
    integrate_consensus_views,
    integrate_depth_frame,
    integrate_visibility_aware_views,
)
from printforge.mesh import extract_surface, split_vertex_fans
from printforge.reliability.consensus import CONSENSUS_POLICY_VERSION, ConsensusPolicy

PROTOCOL_VERSION = "consensus-stress-v1"
HELDOUT_SEEDS = (31, 47, 59)
METHODS = ("uniform", "visibility", "consensus")


def consensus_experiments() -> tuple[Experiment, ...]:
    """Retain the previous matrix and add three predeclared mixed-depth seeds."""
    return experiments() + tuple(
        Experiment(f"heldout_mixed_seed_{seed}", "mixed", {"corruption": "mixed", "seed": seed})
        for seed in HELDOUT_SEEDS
    )


def triangle_geometry_sha256(mesh) -> str:
    """Hash the ordered coordinates of every oriented triangle, ignoring indices."""
    return _hash_payload(tuple(tuple(mesh.vertices[i] for i in face) for face in mesh.faces))


def _derive_mesh(mesh, output, name):
    raw_geometry = triangle_geometry_sha256(mesh)
    try:
        result = split_vertex_fans(mesh)
    except ValueError as exc:
        return {
            "supported": False,
            "passed": False,
            "reason": str(exc),
            "raw_triangle_geometry_sha256": raw_geometry,
        }, None
    artifact = _save_mesh(result.mesh, output, f"{name}_fan_split")
    derived_geometry = triangle_geometry_sha256(result.mesh)
    audit = asdict(result.report)
    summary = {key: value for key, value in audit.items() if key != "vertex_sources"}
    summary.update(
        {
            "supported": True,
            "raw_triangle_geometry_sha256": raw_geometry,
            "derived_triangle_geometry_sha256": derived_geometry,
            "triangle_geometry_unchanged": raw_geometry == derived_geometry,
            "derived_connected_component_count": _connected_components(result.mesh),
            "artifact": artifact,
            "passed": (
                raw_geometry == derived_geometry
                and result.report.face_coordinates_preserved
                and result.report.boundary_edges_preserved
                and result.report.before.face_count == result.report.after.face_count
                and result.report.after.non_manifold_vertex_count == 0
                and artifact["obj_export_status"] == "exported"
            ),
        }
    )
    return summary, audit


def _method(case, views, spec, method, output, input_hash, policy):
    started = perf_counter()
    volume = WeightedTSDF(case.truncation, max_weight=100.0, grid=case.grid)
    evidence = None
    if method == "uniform":
        counts = tuple(
            integrate_depth_frame(
                volume,
                view.depth,
                view.intrinsics,
                view.world_from_camera,
                confidence=view.confidence,
                valid_mask=view.valid_mask,
                voxel_bounds=case.voxel_bounds,
            )
            for view in views
        )
    else:
        options = {
            "voxel_bounds": case.voxel_bounds,
            "absolute_tolerance": spec.absolute_tolerance,
            "relative_tolerance": spec.relative_tolerance,
        }
        if method == "consensus":
            fusion = integrate_consensus_views(volume, views, **options, **asdict(policy))
        elif method == "visibility":
            fusion = integrate_visibility_aware_views(volume, views, **options)
        else:
            raise ValueError("unknown benchmark method")
        counts = fusion.observation_counts
        evidence = _evidence_summary(fusion.evidence)
        # The consensus policy downweights O-only evidence; it is not neutral.
        evidence["no_visible_support_pixels"] = evidence.pop(
            "neutral_without_visible_support_pixels"
        )
    mesh = extract_surface(volume)
    name = f"{spec.name}_{method}"
    artifact = _save_mesh(mesh, output, f"{name}_raw")
    metrics = evaluate_surface(mesh, case)
    derived, audit = _derive_mesh(mesh, output, name)
    return {
        "method": method,
        "input_sha256": input_hash,
        "observed_voxels": len(volume),
        "observations_per_frame": counts,
        "voxel_indices_sha256": _hash_payload(tuple(index for index, _ in volume.items())),
        "visibility_evidence": evidence,
        **metrics,
        "artifact": artifact,
        "vertex_fan_split": derived,
        "runtime_seconds": perf_counter() - started,
    }, audit


def _strict_baseline_check(input_hash, expected, required):
    return {
        "expected_input_sha256": expected,
        "exact_match": input_hash == expected if expected is not None else None,
        "required": bool(required and expected is not None),
        "passed": not required or expected is None or input_hash == expected,
    }


def run_consensus_benchmark(output: Path, *, require_baseline_hashes=False) -> dict:
    """Evaluate fixed policies; strict replay is enabled on the pinned CI runtime.

    The original 14 cases are not retuned. Additional seeds test the same scene
    family, not new geometry generalization. Quality deltas are retained without
    a universal-improvement requirement. All raw meshes/metrics remain separate
    from explicitly derived meshes with identical triangle geometry.
    """
    if not isinstance(require_baseline_hashes, bool):
        raise ValueError("require_baseline_hashes must be boolean")
    specs = consensus_experiments()
    if not set(BASELINE_INPUT_SHA256).issubset(spec.name for spec in specs):
        raise ValueError("the frozen baseline case set must remain present")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    policy = ConsensusPolicy()
    started = perf_counter()
    cases, audits = [], []
    ground_truth = None
    for spec in specs:
        case = build_stress_case(spec.fixture, **spec.options)
        if ground_truth is None:
            ground_truth = _save_mesh(reference_mesh(case.spheres), output, "reference_scene")
        views = tuple(reversed(case.views)) if spec.reverse_order else case.views
        input_hash = _hash_payload(_inputs(case, views))
        results = {}
        for method in METHODS:
            result, audit = _method(case, views, spec, method, output, input_hash, policy)
            results[method] = result
            audits.append({"case": spec.name, "method": method, "audit": audit})
        unchanged = input_hash == _hash_payload(_inputs(case, views))
        uniform, consensus = results["uniform"], results["consensus"]
        support_preserved = (
            consensus["voxel_indices_sha256"] == uniform["voxel_indices_sha256"]
            and consensus["observations_per_frame"] == uniform["observations_per_frame"]
        )
        expected = BASELINE_INPUT_SHA256.get(spec.name)
        baseline = _strict_baseline_check(input_hash, expected, require_baseline_hashes)
        scenario = _scenario_checks(case, spec, results)
        clean = (
            all(_quality_gate(result, case.grid.voxel_size) for result in results.values())
            if spec.clean_acceptance
            else None
        )
        passed = (
            unchanged
            and support_preserved
            and baseline["passed"]
            and scenario["passed"]
            and clean is not False
            and all(
                result["geometry_valid"] and result["vertex_fan_split"]["passed"]
                for result in results.values()
            )
        )
        cases.append(
            {
                "name": spec.name,
                "role": "frozen_phase2_0" if expected is not None else "additional_seed",
                "fixture_metadata": case.metadata,
                "configuration": {
                    "voxel_size_m": case.grid.voxel_size,
                    "voxel_bounds": case.voxel_bounds,
                    "truncation_m": case.truncation,
                    "max_weight": 100.0,
                    "absolute_tolerance_m": spec.absolute_tolerance,
                    "relative_tolerance": spec.relative_tolerance,
                    "image_ids_in_order": [view.image_id for view in views],
                },
                "input_sha256": input_hash,
                "inputs_unchanged": unchanged,
                "baseline_replay": baseline,
                "scenario_validation": scenario,
                "consensus_voxel_support_preserved": support_preserved,
                "methods": results,
                "consensus_minus_uniform": _difference(consensus, uniform),
                "consensus_minus_visibility": _difference(consensus, results["visibility"]),
                "clean_acceptance_passed": clean,
                "passed": passed,
            }
        )
    audit_path = output / "topology_audit.json"
    audit_path.write_text(json.dumps(audits, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    method_results = [result for case in cases for result in case["methods"].values()]
    report = {
        "schema_version": 1,
        "protocol_version": PROTOCOL_VERSION,
        **_provenance(),
        "policy": {
            "version": CONSENSUS_POLICY_VERSION,
            **asdict(policy),
            "parameters_fixed_before_first_run": True,
        },
        "baseline": {
            "source_commit": BASELINE_SOURCE_COMMIT,
            "run_url": BASELINE_RUN_URL,
            "python": BASELINE_PYTHON,
            "require_exact_input_hashes": require_baseline_hashes,
            "hash_scope": "runtime-specific observation values, not only scene settings",
        },
        "evaluation": {
            "length_unit": "meter",
            "surface_metrics_on": "raw_meshes",
            "accuracy": "256 area samples to exact analytic sphere surfaces",
            "completeness": "256 full-scene area-allocated reference points to raw triangles",
            "sample_seed": 31,
            "thresholds_m": [0.04, 0.08],
            "registration_or_scale_fitting": False,
        },
        "acceptance": {
            "all_cases": [
                "same sensor inputs for all methods, unchanged after evaluation",
                "requested scenario active; valid nondegenerate metric geometry",
                "consensus retains uniform voxel index set and per-frame observation counts",
                "explicit fan split preserves every ordered triangle and boundary-edge count",
                "derived meshes pass strict OBJ export with zero non-manifold vertices",
            ],
            "clean_8_views": {
                "accuracy_rmse_max_voxels": 1.0,
                "completeness_rmse_max_voxels": 2.0,
                "recall_at_one_voxel_min": 0.80,
                "nonempty": True,
            },
            "stress_quality": "diagnostic; no universal improvement requirement",
        },
        "cases": cases,
        "reference_artifact": ground_truth,
        "topology_audit_artifact": {
            "file": audit_path.name,
            "sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        },
        "summary": {
            "case_count": len(cases),
            "method_mesh_count": len(method_results),
            "raw_obj_count": sum(
                r["artifact"]["obj_export_status"] == "exported" for r in method_results
            ),
            "raw_diagnostic_mesh_count": sum(
                r["artifact"]["obj_export_status"] != "exported" for r in method_results
            ),
            "derived_obj_count": sum(r["vertex_fan_split"]["passed"] for r in method_results),
            "split_mesh_count": sum(
                r["vertex_fan_split"].get("status") == "split" for r in method_results
            ),
            "added_vertex_count": sum(
                r["vertex_fan_split"].get("added_vertex_count", 0) for r in method_results
            ),
        },
        "passed": all(case["passed"] for case in cases),
        "runtime_seconds": perf_counter() - started,
        "limitations": [
            "A positive-support heuristic, not calibrated confidence or proof of correct depth",
            "Two disagreeing views remain ambiguous; correlated bad depths may agree",
            "Occluded views enter the denominator; valid hidden surfaces may receive less weight",
            "Positive voxel support does not guarantee completeness, topology or improved geometry",
            "Fan splitting changes index connectivity only; geometric self-contact remains",
            "Boundary holes remain; successful OBJ export does not certify a printable solid",
            "Same analytic sphere family and fixed ROI; out-of-ROI false surfaces are unevaluated",
            "Additional seeds are not independent geometry/dataset generalization evidence",
            "Exact historical input hashes depend on Python and platform floating-point behavior",
            "Coarse 80 mm voxels; no real RGB inference, GPU timing or physical print evidence",
        ],
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case",
                "role",
                "method",
                "accuracy_rmse_m",
                "completeness_rmse_m",
                "fscore_at_80mm",
                "raw_boundary_edges",
                "raw_nonmanifold_vertices",
                "derived_nonmanifold_vertices",
                "added_vertices",
                "raw_artifact",
                "derived_artifact",
            ]
        )
        for case in cases:
            for method, result in case["methods"].items():
                derived = result["vertex_fan_split"]
                writer.writerow(
                    [
                        case["name"],
                        case["role"],
                        method,
                        result["accuracy"]["rmse_m"] if result["accuracy"] else None,
                        (
                            result["full_scene_completeness"]["rmse_m"]
                            if result["full_scene_completeness"]
                            else None
                        ),
                        result["scores"][1]["fscore"],
                        result["topology"]["boundary_edge_count"],
                        result["topology"]["non_manifold_vertex_count"],
                        derived.get("after", {}).get("non_manifold_vertex_count"),
                        derived.get("added_vertex_count"),
                        result["artifact"]["file"],
                        derived.get("artifact", {}).get("file"),
                    ]
                )
    return report
