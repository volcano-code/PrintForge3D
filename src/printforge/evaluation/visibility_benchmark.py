"""Paired, dependency-free visibility/fusion stress experiments.

The fixtures deliberately include situations in which the visibility heuristic
can lose geometry. CI checks reproducibility and coarse clean-scene regressions;
it does not require the heuristic to win on corrupted observations.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from printforge.evaluation.stress_scenes import (
    StressCase,
    build_stress_case,
    distance_to_scene,
    reference_mesh,
    reference_points,
)
from printforge.evaluation.surface import point_mesh_distances
from printforge.evaluation.synthetic import _error_stats, _mesh_samples
from printforge.fusion import WeightedTSDF, integrate_depth_frame, integrate_visibility_aware_views
from printforge.mesh import TriangleMesh, analyze_triangle_mesh, extract_surface, write_obj

PROTOCOL_VERSION = "visibility-stress-v1"
SAMPLE_COUNT = 256
SAMPLE_SEED = 31


@dataclass(frozen=True)
class Experiment:
    name: str
    fixture: str
    options: dict
    absolute_tolerance: float = 0.01
    relative_tolerance: float = 0.01
    reverse_order: bool = False
    clean_acceptance: bool = False


def experiments() -> tuple[Experiment, ...]:
    """Fixed protocol, declared before observing benchmark results."""
    rotation = {"pose_rotation_degrees": 1.5}
    return (
        Experiment("clean_8_views", "clean", {}, clean_acceptance=True),
        Experiment("clean_4_views", "clean", {"view_count": 4}),
        Experiment("clean_12_views", "clean", {"view_count": 12}),
        Experiment("missing_depth", "missing", {"corruption": "missing"}),
        Experiment("invalid_depth", "invalid", {"corruption": "invalid"}),
        Experiment("near_outliers", "near", {"corruption": "near_outliers"}),
        Experiment("far_outliers", "far", {"corruption": "far_outliers"}),
        Experiment("mixed_depth", "mixed", {"corruption": "mixed"}),
        Experiment("partial_120_degrees", "partial", {"partial_arc_degrees": 120.0}),
        Experiment("pose_translation_25mm", "translation", {"pose_translation_m": 0.025}),
        Experiment("pose_rotation_1p5deg", "rotation", rotation),
        Experiment("rotation_tight_tolerance", "rotation", rotation, 0.002, 0.0),
        Experiment("rotation_loose_tolerance", "rotation", rotation, 0.05, 0.02),
        Experiment("mixed_reverse_order", "mixed", {"corruption": "mixed"}, reverse_order=True),
    )


def _json_safe(value):
    # Invalid sensor depths are intentional inputs. Give them explicit tokens
    # for hashing instead of producing non-standard JSON NaN/Infinity numbers.
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_float": value.hex()}
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _hash_payload(value) -> str:
    encoded = json.dumps(
        _json_safe(value), sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _inputs(case: StressCase, views) -> dict:
    """Hash inference inputs only; analytic surfaces are evaluation-only data."""
    return {
        "views": [asdict(view) for view in views],
        "grid": asdict(case.grid),
        "voxel_bounds": case.voxel_bounds,
        "truncation": case.truncation,
        "max_weight": 100.0,
    }


def _connected_components(mesh: TriangleMesh) -> int:
    parents = list(range(len(mesh.vertices)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    used = set()
    for a, b, c in mesh.faces:
        used.update((a, b, c))
        parents[root(b)] = root(a)
        parents[root(c)] = root(a)
    return len({root(index) for index in used})


def _threshold_score(accuracy, completeness, threshold):
    precision = sum(value <= threshold for value in accuracy) / len(accuracy) if accuracy else 0.0
    recall = (
        sum(value <= threshold for value in completeness) / len(completeness)
        if completeness
        else 0.0
    )
    fscore = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold_m": threshold, "precision": precision, "recall": recall, "fscore": fscore}


def evaluate_surface(mesh: TriangleMesh, case: StressCase) -> dict:
    """Analytic accuracy and full-scene, area-allocated reference completeness.

    Unseen reference surfaces stay in the completeness denominator. An empty
    reconstruction has null distances and zero precision/recall, never zero
    error. Sampling is deterministic but is not an exact Hausdorff bound.
    """
    topology = asdict(analyze_triangle_mesh(mesh.vertices, mesh.faces, area_epsilon=0.0))
    geometry_valid = not topology["degenerate_face_count"]
    nonempty = bool(mesh.faces)
    reference = reference_points(case.spheres, count=SAMPLE_COUNT)
    accuracy = completeness = ()
    if nonempty and geometry_valid:
        samples = tuple(_mesh_samples(mesh, count=SAMPLE_COUNT, seed=SAMPLE_SEED))
        accuracy = tuple(distance_to_scene(point, case.spheres) for point in samples)
        completeness = point_mesh_distances(reference, mesh)
    per_object = []
    for index, sphere in enumerate(case.spheres):
        members = [
            i
            for i, point in enumerate(reference)
            if index
            == min(
                range(len(case.spheres)), key=lambda j: distance_to_scene(point, (case.spheres[j],))
            )
        ]
        errors = tuple(completeness[i] for i in members) if completeness else ()
        per_object.append(
            {
                "object_index": index,
                "sphere": asdict(sphere),
                "reference_samples": len(members),
                "completeness": _error_stats(errors) if errors else None,
                "recall_at_one_voxel": (
                    sum(value <= case.grid.voxel_size for value in errors) / len(errors)
                    if errors
                    else 0.0
                ),
            }
        )
    return {
        "nonempty": nonempty,
        "geometry_valid": geometry_valid,
        "accuracy": _error_stats(accuracy) if accuracy else None,
        "all_vertex_surface_error": _error_stats(
            tuple(distance_to_scene(point, case.spheres) for point in mesh.vertices)
        )
        if mesh.vertices
        else None,
        "full_scene_completeness": _error_stats(completeness) if completeness else None,
        "symmetric_mean_distance_m": (
            (sum(accuracy) / len(accuracy) + sum(completeness) / len(completeness)) / 2
            if accuracy and completeness
            else None
        ),
        "symmetric_rms_distance_m": (
            math.sqrt(
                (
                    sum(x * x for x in accuracy) / len(accuracy)
                    + sum(x * x for x in completeness) / len(completeness)
                )
                / 2
            )
            if accuracy and completeness
            else None
        ),
        "scores": [
            _threshold_score(accuracy, completeness, case.grid.voxel_size * scale)
            for scale in (0.5, 1.0)
        ],
        "per_object": per_object,
        "topology": topology,
        "connected_component_count": _connected_components(mesh),
    }


def _evidence_summary(evidences) -> dict:
    counts = [0, 0, 0, 0]
    weights = []
    neutral = 0
    for evidence in evidences:
        for y, row in enumerate(evidence.valid_mask):
            for x, valid in enumerate(row):
                if not valid:
                    continue
                values = evidence.counts[y][x]
                for i, count in enumerate(values):
                    counts[i] += count
                weights.append(evidence.confidence[y][x])
                neutral += int(values[0] + values[2] == 0)
    return {
        "valid_reference_pixels": len(weights),
        "pair_counts": dict(
            zip(("consistent", "occluded", "contradicted", "unobserved"), counts, strict=True)
        ),
        "zero_weight_valid_pixels": sum(weight == 0 for weight in weights),
        "mean_weight_valid_pixels": sum(weights) / len(weights) if weights else None,
        "neutral_without_visible_support_pixels": neutral,
    }


def _save_mesh(mesh, output, name):
    try:
        path = write_obj(mesh, output / f"{name}.obj")
        status, reason = "exported", None
    except ValueError as exc:
        # Retain diagnostic geometry without weakening the production exporter
        # or repairing/drop-filtering stress failures into apparently valid OBJ.
        path = output / f"{name}.mesh.json"
        path.write_text(json.dumps(asdict(mesh), allow_nan=False) + "\n", encoding="utf-8")
        status, reason = "diagnostic_json", str(exc)
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "obj_export_status": status,
        "reason": reason,
    }


def _fuse(case, views, method, spec, output, input_hash):
    started = perf_counter()
    volume = WeightedTSDF(case.truncation, max_weight=100.0, grid=case.grid)
    evidence = None
    if method == "visibility":
        result = integrate_visibility_aware_views(
            volume,
            views,
            voxel_bounds=case.voxel_bounds,
            absolute_tolerance=spec.absolute_tolerance,
            relative_tolerance=spec.relative_tolerance,
        )
        counts = result.observation_counts
        evidence = _evidence_summary(result.evidence)
    else:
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
    mesh = extract_surface(volume)
    artifact = _save_mesh(mesh, output, f"{spec.name}_{method}")
    metrics = evaluate_surface(mesh, case)
    return {
        "method": method,
        "input_sha256": input_hash,
        "observed_voxels": len(volume),
        "observations_per_frame": counts,
        "visibility_evidence": evidence,
        **metrics,
        "artifact": artifact,
        "runtime_seconds": perf_counter() - started,
    }


def _quality_gate(result, voxel_size):
    return bool(
        result["nonempty"]
        and result["geometry_valid"]
        and result["accuracy"]["rmse_m"] <= voxel_size
        and result["full_scene_completeness"]["rmse_m"] <= 2 * voxel_size
        and result["scores"][1]["recall"] >= 0.80
    )


def _scenario_checks(case, spec, methods):
    counts = {
        key: sum(frame[key] for frame in case.metadata["per_view_pixel_counts"])
        for key in ("foreground", "missing", "invalid", "near_outliers", "far_outliers")
    }
    requested = {
        "clean": (), "missing": ("missing",), "invalid": ("invalid",),
        "near_outliers": ("near_outliers",), "far_outliers": ("far_outliers",),
        "mixed": ("missing", "invalid", "near_outliers", "far_outliers"),
    }[case.metadata["corruption"]]
    checks = {
        "foreground_present": counts["foreground"] > 0,
        "requested_corruptions_present": all(counts[key] > 0 for key in requested),
        "requested_view_count": len(case.views) == spec.options.get("view_count", 8),
    }
    if case.metadata["pose_translation_m"] or case.metadata["pose_rotation_degrees"]:
        checks["supplied_poses_perturbed"] = all(
            view.world_from_camera != truth for view, truth in zip(
                case.views, case.metadata["world_from_camera_true"], strict=True,
            )
        )
    if spec.clean_acceptance:
        checks["actual_occlusion_evidence"] = (
            methods["visibility"]["visibility_evidence"]["pair_counts"]["occluded"] > 0
        )
    return {"checks": checks, "pixel_totals": counts, "passed": all(checks.values())}


def _difference(visibility, uniform):
    # Distances are lower-is-better, while recall and F-score are higher-is-better.
    def distance(field):
        a, b = visibility[field], uniform[field]
        return a["rmse_m"] - b["rmse_m"] if a is not None and b is not None else None

    return {
        "accuracy_rmse_m": distance("accuracy"),
        "full_scene_completeness_rmse_m": distance("full_scene_completeness"),
        "fscore_at_one_voxel": visibility["scores"][1]["fscore"] - uniform["scores"][1]["fscore"],
        "boundary_edges": (
            visibility["topology"]["boundary_edge_count"]
            - uniform["topology"]["boundary_edge_count"]
        ),
    }


def _provenance():
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    package_root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package_root.rglob("*.py")):
        digest.update(path.relative_to(package_root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return {
        "source_commit": os.environ.get("PRINTFORGE_SOURCE_SHA", revision),
        "checkout_commit": revision,
        "working_tree_dirty": dirty,
        "github_run_url": os.environ.get("PRINTFORGE_RUN_URL"),
        "python_package_sha256": digest.hexdigest(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
    }


def run_visibility_benchmark(output: Path) -> dict:
    """Run the fixed paired protocol and retain every scenario, including losses."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    cases = []
    ground_truth = None
    for spec in experiments():
        case = build_stress_case(spec.fixture, **spec.options)
        if ground_truth is None:
            ground_truth = _save_mesh(reference_mesh(case.spheres), output, "reference_scene")
        views = tuple(reversed(case.views)) if spec.reverse_order else case.views
        payload = _inputs(case, views)
        input_hash = _hash_payload(payload)
        methods = {
            method: _fuse(case, views, method, spec, output, input_hash)
            for method in ("uniform", "visibility")
        }
        unchanged = _hash_payload(_inputs(case, views)) == input_hash
        geometry_valid = all(result["geometry_valid"] for result in methods.values())
        scenario = _scenario_checks(case, spec, methods)
        clean_passed = (
            all(_quality_gate(result, case.grid.voxel_size) for result in methods.values())
            if spec.clean_acceptance
            else None
        )
        cases.append(
            {
                "name": spec.name,
                "fixture": spec.fixture,
                "fixture_metadata": case.metadata,
                "configuration": {
                    "image_size": views[0].width,
                    "view_count": len(views),
                    "image_ids_in_order": [view.image_id for view in views],
                    "voxel_size_m": case.grid.voxel_size,
                    "voxel_bounds": case.voxel_bounds,
                    "truncation_m": case.truncation,
                    "max_weight": 100.0,
                    "absolute_tolerance_m": spec.absolute_tolerance,
                    "relative_tolerance": spec.relative_tolerance,
                    "reverse_order": spec.reverse_order,
                },
                "input_sha256": input_hash,
                "inputs_unchanged": unchanged,
                "scenario_validation": scenario,
                "methods": methods,
                "visibility_minus_uniform": _difference(
                    methods["visibility"],
                    methods["uniform"],
                ),
                "clean_acceptance_required": spec.clean_acceptance,
                "clean_acceptance_passed": clean_passed,
                "passed": (
                    unchanged and geometry_valid and scenario["passed"]
                    and clean_passed is not False
                ),
            }
        )
    report = {
        "schema_version": 1,
        "protocol_version": PROTOCOL_VERSION,
        **_provenance(),
        "validation_type": "analytic_occlusion_stress_cpu",
        "conventions": {
            "length_unit": "meter",
            "depth": "camera_z",
            "pose": "world_from_camera",
            "unknown_space": "unmeshed",
        },
        "evaluation": {
            "accuracy": "area-sampled mesh points to exact analytic sphere surfaces",
            "completeness": (
                "entire ground-truth surfaces to reconstructed triangles, including unseen parts"
            ),
            "reference_allocation": "per-sphere sample counts proportional to surface area",
            "reference_samples": SAMPLE_COUNT,
            "predicted_samples": SAMPLE_COUNT,
            "predicted_sample_seed": SAMPLE_SEED,
            "thresholds_m": [0.04, 0.08],
            "registration_or_scale_fitting": False,
        },
        "acceptance": {
            "all_cases": (
                "active stress conditions, unchanged inputs, nondegenerate geometry, finite JSON"
            ),
            "clean_8_views_only": {
                "accuracy_rmse_max_voxels": 1.0,
                "completeness_rmse_max_voxels": 2.0,
                "recall_at_one_voxel_min": 0.80,
                "nonempty_both_methods": True,
            },
            "stress_quality": "diagnostic, no universal improvement or watertightness gate",
            "limits_fixed_before_first_run": True,
        },
        "cases": cases,
        "reference_artifact": ground_truth,
        "passed": all(case["passed"] for case in cases),
        "runtime_seconds": perf_counter() - started,
        "limitations": [
            "Analytic spheres, known cameras, coarse 80 mm voxels; no RGB model or real dataset",
            "False far depth may appear occluded, retain weight, and suppress a true nearer view",
            "Nearest-pixel reprojection and pose error can suppress valid curved-boundary data",
            "Full-scene completeness includes invisible surfaces, not only observed regions",
            "Fixed truth-derived ROI is shared; out-of-ROI false geometry is unevaluated",
            "Finite samples are not Hausdorff bounds; topology does not establish printability",
            "Max weight 100 exceeds view count; the order ablation does not test saturation",
            "Timings include Python evaluation and are not production performance evidence",
        ],
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case",
                "method",
                "accuracy_rmse_m",
                "full_scene_completeness_rmse_m",
                "precision_at_80mm",
                "recall_at_80mm",
                "fscore_at_80mm",
                "boundary_edges",
                "connected_components",
                "watertight",
                "clean_gate_passed",
            ]
        )
        for case in cases:
            for method, result in case["methods"].items():
                writer.writerow(
                    [
                        case["name"],
                        method,
                        result["accuracy"]["rmse_m"] if result["accuracy"] else None,
                        result["full_scene_completeness"]["rmse_m"]
                        if result["full_scene_completeness"]
                        else None,
                        *(result["scores"][1][key] for key in ("precision", "recall", "fscore")),
                        result["topology"]["boundary_edge_count"],
                        result["connected_component_count"],
                        result["topology"]["watertight"],
                        case["clean_acceptance_passed"],
                    ]
                )
    return report
