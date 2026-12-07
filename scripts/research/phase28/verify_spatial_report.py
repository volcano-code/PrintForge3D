#!/usr/bin/env python3
"""Audit the immutable Phase 2.8 *review report*, without project imports.

This is a report-consistency audit, not an independent raw-array experiment.
It checks review ZIP bytes against the published GitHub artifact digest,
recomputes spatial rules from retained landmark rows, and reaggregates scene
metrics and dense-outcome records. It does NOT read prediction/reference NPZs,
rerun SIFT/PnP, recompute dense distances, or parse retained meshes.

The fixed expectations below come from reviewed GitHub run/artifact metadata
and the frozen source, rather than from the report being checked. Full-array
auditors must independently establish the inputs to these report calculations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import stat
import sys
import zipfile
import xml.etree.ElementTree as ET

SOURCE = "bad9c0cad0729788b60961c2f7c1fcf37133b7af"
CHECKOUT = "59636a0bd0d6acd28752a32c5a449c4e10fd034d"
RUN_ID = 47330137099
RUN_URL = f"https://github.com/volcano-code/PrintForge3D/actions/runs/{RUN_ID}"
PACKAGE_SHA256 = "aa113ad9eabea76c9091a483f41b7d50f0476f6d687a028d51d086c34427630f"
PROTOCOL_SHA256 = "ea8034ee6bc45946602e6ffcae2f741dcc8969dee0b82cd9e5bcc96d6725c2d8"
ARTIFACT_ID = 15841209249
ARTIFACT_NAME = f"spatial-review-{CHECKOUT}"
ARTIFACT_BYTES = 5732862
ARTIFACT_SHA256 = "a2de907823e94eaea8f7942d949673cb6209c75dfe5332b8d0ca1ac07429942e"
REPORT_SHA256 = "854ecc829683956e95b2bf6929b566609331156ec42dc70d328d3e5f488177f1"
SCENES = ("cabinet", "structure_texture_far", "nostructure_texture_far",
          "long_office_household", "nostructure_notexture_far")
GROUPS = {"regression": SCENES[:3], "external": SCENES[3:], "all": SCENES}
FAMILIES = ("baseline", "native_metric")
STAGES = ("learned", "hard_pair", "track_depth_candidate", "track_guarded",
          "track_spatial_guarded")
SCENARIOS = tuple(f"{family}_{stage}_518_4v" for family in FAMILIES for stage in STAGES)
SCOPES = {"anchors": (0, 1), "unconditioned_views": (2, 3)}
MEMBERS = {
    "spatial-summary/report.json", "spatial-summary/comparison.csv",
    "spatial-summary/comparison.md", "spatial-transport/manifest.json",
    "spatial-environment.txt", "spatial-tests.xml",
}


class AuditFailure(ValueError):
    pass


def require(value, label):
    if not value:
        raise AuditFailure(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def strict_json(data):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, f"duplicate JSON key: {key}")
            out[key] = value
        return out

    def bad_constant(value):
        raise AuditFailure(f"nonfinite JSON value: {value}")

    return json.loads(data, object_pairs_hook=pairs, parse_constant=bad_constant)


class Audit:
    def __init__(self):
        self.checks = Counter()

    def same(self, actual, expected, label, category):
        if isinstance(expected, dict):
            require(isinstance(actual, dict), f"{label}: expected object")
            require(set(actual) == set(expected), f"{label}: object keys differ")
            for key in expected:
                self.same(actual[key], expected[key], f"{label}.{key}", category)
        elif isinstance(expected, (list, tuple)):
            require(isinstance(actual, (list, tuple)) and len(actual) == len(expected),
                    f"{label}: sequence length differs")
            for i, (left, right) in enumerate(zip(actual, expected, strict=True)):
                self.same(left, right, f"{label}[{i}]", category)
        elif isinstance(expected, float):
            require(type(actual) in (int, float) and math.isfinite(actual)
                    and math.isfinite(expected), f"{label}: invalid numeric value")
            require(math.isclose(actual, expected, rel_tol=2e-12, abs_tol=1e-12),
                    f"{label}: {actual!r} != {expected!r}")
            self.checks[category] += 1
        else:
            require(type(actual) is type(expected) and actual == expected,
                    f"{label}: {actual!r} != {expected!r}")
            self.checks[category] += 1


def cell_index(pixel, width, height):
    require(type(width) is int and type(height) is int and width > 0 and height > 0,
            "invalid image dimensions")
    require(isinstance(pixel, list) and len(pixel) == 2, "invalid processed pixel")
    x, y = pixel
    require(all(type(v) in (int, float) and math.isfinite(v) for v in pixel),
            "nonfinite processed pixel")
    require(0 <= x < width and 0 <= y < height, "processed pixel outside image")
    return 4 * math.floor(4 * y / height) + math.floor(4 * x / width)


def spatial_from_rows(rows, width, height, audit, label):
    """Rebuild 4x4 evidence from report coordinates, never from stored cells."""
    bins = [[] for _ in range(16)]
    seen = set()
    checked = []
    for row in rows:
        point = row["point_index"]
        require(type(point) is int and point >= 0 and point not in seen,
                f"{label}: duplicate or invalid landmark identity")
        seen.add(point)
        cell = cell_index(row["processed_pixel"], width, height)
        truth = row["triangulated_world_point_m"]
        require(all(isinstance(row[key], list) and len(row[key]) == 3 for key in
                    ("triangulated_world_point_m", "source_world_point_m",
                     "candidate_world_point_m")), f"{label}: world point shape")
        before = math.dist(row["source_world_point_m"], truth)
        after = math.dist(row["candidate_world_point_m"], truth)
        audit.same(row["source_world_residual_m"], before, label + ".source_residual", "row_distances")
        audit.same(row["candidate_world_residual_m"], after, label + ".candidate_residual", "row_distances")
        bins[cell].append((point, before, after))
        checked.append((point, cell))
    cells = []
    for i, values in enumerate(bins):
        row, column = divmod(i, 4)
        count = len(values)
        before = math.fsum(v[1] for v in values) / count if count else None
        after = math.fsum(v[2] for v in values) / count if count else None
        cells.append({
            "cell_index": i, "row": row, "column": column,
            "quadrant": 2 * (row // 2) + column // 2,
            "bounds_processed_pixels": [[column * width / 4, row * height / 4],
                                        [(column + 1) * width / 4, (row + 1) * height / 4]],
            "support_count": count, "point_indices": [v[0] for v in values],
            "qualified": count >= 2, "source_mean_world_m": before,
            "candidate_mean_world_m": after,
            "mean_world_not_worse": after <= before if count else None,
        })
    qualified = [c for c in cells if c["qualified"]]
    quadrants = sorted({c["quadrant"] for c in qualified})
    source = math.fsum(c["source_mean_world_m"] for c in qualified) / len(qualified) if qualified else None
    candidate = math.fsum(c["candidate_mean_world_m"] for c in qualified) / len(qualified) if qualified else None
    gates = {
        "spatial_validation_coverage": len(qualified) >= 4 and quadrants == [0, 1, 2, 3],
        "cell_equal_mean_world_improves": source is not None and candidate is not None
            and candidate <= 0.9 * source and source - candidate >= 1e-6,
        "every_qualified_cell_mean_world_not_worse": bool(qualified)
            and all(c["mean_world_not_worse"] for c in qualified),
    }
    return {
        "image_width": width, "image_height": height, "validation_support_count": len(rows),
        "cells": cells, "occupied_validation_cell_count": sum(bool(v) for v in bins),
        "qualified_validation_cell_indices": [c["cell_index"] for c in qualified],
        "qualified_validation_cell_count": len(qualified), "qualified_quadrants": quadrants,
        "unqualified_validation_point_indices": [p for p, c in checked if not cells[c]["qualified"]],
        "source_cell_equal_mean_world_m": source, "candidate_cell_equal_mean_world_m": candidate,
        "cell_equal_absolute_improvement_m": source - candidate if source is not None else None,
        "cell_equal_candidate_over_source": candidate / source if source is not None and source > 0 else None,
        "gates": gates, "passed": all(gates.values()),
    }


def scalar_metrics(result):
    """Map retained per-scene summaries, NOT raw point arrays, to 39 scalar fields."""
    d, x = result["all_case_common_mask"], result["common_camera_points"]
    p, s = result["relative_pose"]["aggregate"], result["observed_surface"]
    out = {"depth_mae_m": d["mae_m"], "depth_rmse_m": d["rmse_m"],
           "depth_signed_bias_m": d["mean_signed_error_m"], "camera_point_mean_m": x["mean_m"],
           "camera_point_rmse_m": x["rmse_m"],
           "individual_prediction_coverage": result["individual_mask"]["prediction_coverage"],
           "common_prediction_coverage": d["prediction_coverage"],
           "relative_rotation_error_deg": p["rotation_mean_error_deg"],
           "relative_translation_error_m": p["translation_mean_error_m"],
           "observed_accuracy_mean_m": s["accuracy"]["mean_m"],
           "observed_completeness_mean_m": s["completeness"]["mean_m"]}
    for row in s["thresholds"]:
        for metric in ("precision", "recall", "f1"):
            out[f"observed_{metric}_{round(row['threshold_m'] * 100)}cm"] = row[metric]
    residual = result["residual_decomposition"]["pooled"]
    c, a = residual["camera"], residual["anchor"]
    out.update({
        "camera_radial_rmse_m": c["radial_rmse_m"], "camera_transverse_rmse_m": c["transverse_rmse_m"],
        "camera_radial_mse_m2": c["radial_mse_m2"], "camera_transverse_mse_m2": c["transverse_mse_m2"],
        "camera_radial_signed_bias_m": c["radial_signed_bias_m"],
        "anchor_total_rmse_m": a["total_rmse_m"], "anchor_total_mse_m2": a["total_mse_m2"],
        "anchor_cross_energy_sum_m2": a["signed_cross_energy_sum_m2"],
        "camera_energy_closure_error_m2": c["energy_closure_error_m2"],
        "anchor_energy_closure_error_m2": a["energy_closure_error_m2"],
    })
    for name in ("local_shape", "rotation", "translation"):
        out[f"anchor_{name}_rmse_m"] = a["component_rmse_m"][name]
        out[f"anchor_{name}_mse_m2"] = a["component_mse_m2"][name]
    out.update({f"anchor_cross_{k}_m2": v for k, v in a["signed_cross_terms_m2"].items()})
    require(len(out) == 39, "unexpected scalar metric inventory")
    return out


def verify_contrasts(actual, values, protocol, audit, label):
    expected = []
    for contrast in protocol:
        left, right = contrast["control"], contrast["treatment"]
        expected.append({"contrast_kind": contrast["kind"], "control": left, "treatment": right,
                         "treatment_minus_control": {k: values[right][k] - v for k, v in values[left].items()}})
    audit.same(actual, expected, label, "contrast_arithmetic")


def audit_report(report, audit):
    audit.same(report["protocol_version"], "mapanything-spatial-validation-v1", "protocol_version", "identity")
    audit.same(report["protocol_sha256"], PROTOCOL_SHA256, "protocol_sha256", "identity")
    audit.same(digest(canonical(report["protocol"])), PROTOCOL_SHA256, "canonical_protocol", "identity")
    expected = {"source_commit": SOURCE, "checkout_commit": CHECKOUT, "working_tree_dirty": False,
                "github_run_url": RUN_URL, "python_package_sha256": PACKAGE_SHA256}
    for key, value in expected.items():
        audit.same(report["provenance"][key], value, f"provenance.{key}", "identity")
    for key, value in (("status", "completed"), ("passed", True),
                       ("model_inference_executed_in_this_job", False),
                       ("metric_scale_verified", False), ("physical_scale_verified", False)):
        audit.same(report[key], value, key, "identity")
    audit.same(sorted(report["scenes"]), sorted(SCENES), "scenes", "inventory")
    audit.same(len(report["source_inventory"]), 28, "source_inventory", "inventory")
    decisions, values, pose_coverage, mesh_records = [], {}, {}, []
    for scene_name in SCENES:
        scene = report["scenes"][scene_name]
        group = "regression" if scene_name in GROUPS["regression"] else "external"
        audit.same(scene["scene_group"], group, scene_name + ".group", "inventory")
        audit.same(sorted(scene["cases"]), sorted(SCENARIOS), scene_name + ".cases", "inventory")
        for family in FAMILIES:
            legacy = scene["track_acceptance"][family]
            spatial = scene["spatial_acceptance"][family]
            audit.same(spatial["settings"], report["protocol"]["spatial_acceptance"],
                       f"{scene_name}.{family}.settings", "spatial_settings")
            audit.same(len(legacy["views"]), 4, "legacy_views", "inventory")
            audit.same(len(spatial["views"]), 4, "spatial_views", "inventory")
            source_views = scene["cases"][f"{family}_hard_pair_518_4v"]["output_views"]
            for i, (old, new, view) in enumerate(zip(legacy["views"], spatial["views"], source_views, strict=True)):
                label = f"{scene_name}.{family}.{i}"
                require(type(old["accepted"]) is bool, label + ": invalid old decision")
                audit.same(old["accepted"], old["decision"]["accepted"], label + ".old_alias", "decisions")
                audit.same(old["accepted"], all(old["decision"]["gates"].values()), label + ".old_conjunction", "decisions")
                k = view["intrinsics"]
                calculated = spatial_from_rows(old["validation"]["world_residuals"]["rows"],
                                               k["width"], k["height"], audit, label)
                audit.same({key: new["spatial"][key] for key in calculated}, calculated,
                           label + ".spatial", "spatial_arithmetic")
                occupancy = [0] * 16
                for support in old["fit"]["supports"]:
                    occupancy[cell_index(support["processed_pixel"], k["width"], k["height"])] += 1
                audit.same(new["spatial"]["fit_depth_support_occupancy"], occupancy,
                           label + ".fit_occupancy", "spatial_arithmetic")
                gates = {"legacy_acceptance": old["accepted"], **calculated["gates"]}
                accepted = all(gates.values())
                audit.same(new["view_index"], i, label + ".index", "decisions")
                audit.same(new["image_id"], view["image_id"], label + ".image", "decisions")
                audit.same(new["legacy_accepted"], old["accepted"], label + ".legacy", "decisions")
                audit.same(new["accepted"], accepted, label + ".accepted", "decisions")
                audit.same(new["decision"], {
                    "accepted": accepted, "gates": gates,
                    "rejection_reasons": [key for key, value in gates.items() if not value],
                    "legacy_rejection_reasons": old["decision"]["rejection_reasons"],
                }, label + ".decision", "decisions")
                audit.same(new["selected_view"], "legacy_candidate" if accepted else "hard_pair_source",
                           label + ".selected", "decisions")
                audit.same(new["status"], "accepted_spatial_joint_correction" if accepted else "retained_source",
                           label + ".status", "decisions")
                audit.same(new["candidate_scale_factor"], old["candidate_scale_factor"], label + ".factor", "decisions")
                audit.same(new["spatial_guarded_scale_factor"], old["candidate_scale_factor"] if accepted else 1.0,
                           label + ".selected_factor", "decisions")
        audit.same(len(scene["acceptance_evaluation"]), 8, scene_name + ".dense_outcomes", "inventory")
        dense_ids = set()
        for row in scene["acceptance_evaluation"]:
            family, index = row["family"], row["view_index"]
            require(family in FAMILIES and type(index) is int and index in range(4), "invalid decision identity")
            require((family, index) not in dense_ids, "duplicate decision identity")
            dense_ids.add((family, index))
            old = scene["track_acceptance"][family]["views"][index]["accepted"]
            new = scene["spatial_acceptance"][family]["views"][index]["accepted"]
            scope = "anchors" if index < 2 else "unconditioned_views"
            expected_row = {"family": family, "view_index": index, "domain": scope,
                            "legacy_accepted": old, "accepted": new,
                            "decision_status": "accepted_spatial_joint_correction" if new else "retained_source",
                            "dense_values_used_to_choose_correction": False}
            prefix_stage = {"source": "hard_pair", "candidate": "track_depth_candidate",
                            "legacy_selected": "track_guarded", "selected": "track_spatial_guarded"}
            for prefix, stage in prefix_stage.items():
                case = scene["comparison"][scope]["cases"][f"{family}_{stage}_518_4v"]
                per_view = case["residual_decomposition"]["per_view"][index % 2]
                audit.same(per_view["frame_index"], index, "dense_frame", "dense_scalar_binding")
                for domain in ("camera", "anchor"):
                    expected_row[f"{prefix}_{domain}_rmse_m"] = per_view[domain]["total_rmse_m"]
            audit.same(row, expected_row, f"{scene_name}.{family}.{index}.dense", "dense_scalar_binding")
            for accepted, prefix in ((old, "legacy_selected"), (new, "selected")):
                for domain in ("camera", "anchor"):
                    audit.same(row[f"{prefix}_{domain}_rmse_m"],
                               row[f"{'candidate' if accepted else 'source'}_{domain}_rmse_m"],
                               "selected_scalar", "dense_scalar_binding")
            delta = row["candidate_camera_rmse_m"] - row["source_camera_rmse_m"]
            effect = "unchanged_reported_rmse" if abs(delta) <= 1e-12 else "beneficial" if delta < 0 else "harmful"
            decisions.append({"scene": scene_name, "group": group, **row, "reported_rmse_effect": effect})
        values[scene_name] = {}
        for scope in SCOPES:
            comparison = scene["comparison"][scope]
            audit.same(comparison["evaluated_frame_indices"], list(SCOPES[scope]), "frames", "inventory")
            audit.same(sorted(comparison["cases"]), sorted(SCENARIOS), "comparison_cases", "inventory")
            values[scene_name][scope] = {name: scalar_metrics(comparison["cases"][name]) for name in SCENARIOS}
            verify_contrasts(comparison["contrasts"], values[scene_name][scope], report["protocol"]["contrasts"],
                             audit, scene_name + "." + scope + ".contrasts")
        poses = scene["track_geometry"]["audit"]["views"]
        audit.same([p["view_index"] for p in poses], list(range(4)), "pose_views", "inventory")
        pose_coverage[scene_name] = {"landmarks": scene["track_geometry"]["audit"]["output"]["landmark_count"],
                                   "later_pose_estimated": sum(p["status"] == "estimated" for p in poses[2:]),
                                   "later_view_count": 2,
                                   "status_is_reported_not_replayed": True}
        audit.same(sorted(scene["meshes"]), sorted(f"{f}_{s}_518_4v" for f in FAMILIES
                   for s in ("hard_pair", "track_spatial_guarded")), "mesh_inventory", "inventory")
        for name, mesh in scene["meshes"].items():
            raw, fan = mesh["raw_topology"], mesh["vertex_fan_split"]["report"]["after"]
            mesh_records.append({"scene": scene_name, "scenario": name,
                                 "raw_watertight": raw["watertight"], "fan_watertight": fan["watertight"],
                                 "raw_boundary_edges": raw["boundary_edge_count"],
                                 "fan_boundary_edges": fan["boundary_edge_count"],
                                 "fan_non_manifold_vertices": fan["non_manifold_vertex_count"]})
    macro_summary = []
    for scope in SCOPES:
        for group, names in GROUPS.items():
            macro = report["comparison"][scope]["aggregate"] if group == "all" else report["comparison"][scope]["groups"][group]
            audit.same(macro["group"], group, "macro_group", "macro_arithmetic")
            audit.same(macro["scene_count"], len(names), "macro_count", "macro_arithmetic")
            audit.same(macro["scene_weights"], {name: 1 / len(names) for name in names}, "macro_weights", "macro_arithmetic")
            computed, ranges = {}, {}
            for scenario in SCENARIOS:
                computed[scenario], ranges[scenario] = {}, {}
                for metric in values[names[0]][scope][scenario]:
                    by_scene = {name: values[name][scope][scenario][metric] for name in names}
                    computed[scenario][metric] = math.fsum(by_scene.values()) / len(names)
                    ranges[scenario][metric] = {"minimum": min(by_scene.values()), "maximum": max(by_scene.values()),
                                                "values_by_scene": by_scene}
            audit.same(macro["macro_cases"], computed, f"{scope}.{group}.macro", "macro_arithmetic")
            audit.same(macro["scene_ranges"], ranges, f"{scope}.{group}.ranges", "macro_arithmetic")
            verify_contrasts(macro["macro_contrasts"], computed, report["protocol"]["contrasts"],
                             audit, f"{scope}.{group}.contrasts")
            for family in FAMILIES:
                old = computed[f"{family}_track_guarded_518_4v"]
                new = computed[f"{family}_track_spatial_guarded_518_4v"]
                macro_summary.append({"group": group, "scope": scope, "family": family,
                                      "old_mean_camera_xyz_cm": old["camera_point_mean_m"] * 100,
                                      "new_mean_camera_xyz_cm": new["camera_point_mean_m"] * 100,
                                      "old_observed_f1_5cm_percent": old["observed_f1_5cm"] * 100,
                                      "new_observed_f1_5cm_percent": new["observed_f1_5cm"] * 100})
    counts = {}
    for group, names in GROUPS.items():
        rows = [r for r in decisions if r["scene"] in names]
        counts[group] = {"decision_count": len(rows)}
        for key, acceptance in (("legacy", "legacy_accepted"), ("spatial", "accepted")):
            classes = Counter(("accepted_" if r[acceptance] else "rejected_") + r["reported_rmse_effect"] for r in rows)
            counts[group][key] = {"accepted": sum(r[acceptance] for r in rows), "classification": dict(sorted(classes.items()))}
    return {
        "decision_counts": counts, "macro_metrics": macro_summary,
        "decisions": decisions, "reported_pose_coverage": pose_coverage,
        "reported_mesh_topology": {"case_count": len(mesh_records),
                                   "raw_open_cases": sum(not m["raw_watertight"] for m in mesh_records),
                                   "fan_open_cases": sum(not m["fan_watertight"] for m in mesh_records),
                                   "records": mesh_records, "independently_recomputed_from_meshes": False},
        "reported_resources": {"elapsed_seconds": report["elapsed_seconds"],
                               "process_peak_rss_bytes": report["process_peak_rss_bytes"],
                               "process_peak_rss_gib": report["process_peak_rss_bytes"] / 1024**3,
                               "model_inference_executed_in_this_job": report["model_inference_executed_in_this_job"]},
    }


def corruption_checks(report):
    """Mutate and restore four report fields; each inconsistent report must fail."""
    samples = [
        (report["provenance"], "source_commit", "0" * 40, "wrong_source_identity"),
        (report["scenes"]["structure_texture_far"]["spatial_acceptance"]["baseline"]["views"][0],
         "accepted", False, "wrong_spatial_decision"),
        (report["comparison"]["anchors"]["groups"]["external"]["macro_cases"]["baseline_track_guarded_518_4v"],
         "camera_point_mean_m", 999.0, "wrong_external_macro"),
        (report["scenes"]["structure_texture_far"]["acceptance_evaluation"][0],
         "selected_camera_rmse_m", 999.0, "wrong_selected_dense_scalar"),
    ]
    detected = []
    for container, key, value, label in samples:
        original = container[key]
        container[key] = value
        try:
            audit_report(report, Audit())
        except AuditFailure:
            detected.append(label)
        finally:
            container[key] = original
    require(len(detected) == len(samples), "corrupted report was accepted")
    return {"passed": True, "detected_cases": detected,
            "purpose": "verify fail-closed report checks; not model quality evidence"}


def verify_zip(path, artifact_metadata=None):
    payload = path.read_bytes()
    require(len(payload) == ARTIFACT_BYTES, "review ZIP size differs from GitHub metadata")
    require(digest(payload) == ARTIFACT_SHA256, "review ZIP digest differs from GitHub metadata")
    metadata_checked = False
    if artifact_metadata is not None:
        metadata = strict_json(artifact_metadata.read_bytes())
        require(metadata["id"] == ARTIFACT_ID and metadata["name"] == ARTIFACT_NAME
                and metadata["size_in_bytes"] == ARTIFACT_BYTES
                and metadata["digest"] == "sha256:" + ARTIFACT_SHA256
                and metadata["workflow_run"]["id"] == RUN_ID
                and metadata["workflow_run"]["head_sha"] == SOURCE, "GitHub artifact identity mismatch")
        metadata_checked = True
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        require(len(entries) == len(MEMBERS) and {i.filename for i in entries} == MEMBERS,
                "review ZIP member inventory differs")
        require(sum(i.file_size for i in entries) <= 100 * 1024**2, "review ZIP expanded size limit")
        for entry in entries:
            name = PurePosixPath(entry.filename)
            require(not name.is_absolute() and ".." not in name.parts and "\\" not in entry.filename,
                    "unsafe ZIP member path")
            require(not stat.S_ISLNK(entry.external_attr >> 16), "ZIP symlink rejected")
        files = {entry.filename: archive.read(entry) for entry in entries}
    require(digest(files["spatial-summary/report.json"]) == REPORT_SHA256, "report hash mismatch")
    report = strict_json(files["spatial-summary/report.json"])
    manifest = strict_json(files["spatial-transport/manifest.json"])
    require(manifest["source_report"]["sha256"] == REPORT_SHA256
            and manifest["source_report"]["protocol_sha256"] == PROTOCOL_SHA256
            and manifest["source_report"]["provenance"] == report["provenance"], "manifest source binding differs")
    inventory = {entry["path"]: entry for entry in manifest["files"]}
    require(len(inventory) == len(manifest["files"]) == manifest["archive"]["file_count"] == 233,
            "raw manifest file inventory differs")
    for name in ("report.json", "comparison.csv", "comparison.md"):
        raw = files["spatial-summary/" + name]
        require(inventory[name]["size_bytes"] == len(raw) and inventory[name]["sha256"] == digest(raw),
                "review file differs from full-archive manifest: " + name)
    offset = 0
    require(len(manifest["parts"]) == manifest["split"]["part_count"] == 6, "raw manifest part count differs")
    for index, part in enumerate(manifest["parts"]):
        require(part["index"] == index and part["offset"] == offset and part["size_bytes"] > 0,
                "raw manifest part offsets differ")
        offset += part["size_bytes"]
    require(offset == manifest["archive"]["size_bytes"], "raw manifest archive length differs")
    tests = ET.fromstring(files["spatial-tests.xml"])
    cases = tests.findall(".//testcase")
    test_evidence = {"testcases": len(cases), "failures": len(tests.findall(".//failure")),
                     "errors": len(tests.findall(".//error")), "skipped": len(tests.findall(".//skipped")),
                     "scope": "retained CI XML, not tests rerun by this auditor"}
    require(test_evidence["failures"] == test_evidence["errors"] == 0, "retained tests report failure")
    audit = Audit()
    outcomes = audit_report(report, audit)
    self_checks = corruption_checks(report)
    return {
        "schema_version": "printforge-phase28-review-report-audit-v1",
        "status": "report_consistency_verified",
        "passed": True,
        "scope": "review ZIP bytes and report arithmetic only; full raw-array/mesh audit is separate",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "auditor_sha256": digest(Path(__file__).read_bytes()),
        "auditor_imports_project_implementation": False,
        "source": {"commit": SOURCE, "checkout_commit": CHECKOUT, "run_id": RUN_ID,
                   "run_url": RUN_URL, "python_package_sha256": PACKAGE_SHA256,
                   "protocol_sha256": PROTOCOL_SHA256},
        "review_artifact": {"id": ARTIFACT_ID, "name": ARTIFACT_NAME, "size_bytes": ARTIFACT_BYTES,
                            "sha256": ARTIFACT_SHA256, "github_metadata_file_checked": metadata_checked,
                            "members": {name: {"bytes": len(data), "sha256": digest(data)}
                                        for name, data in sorted(files.items())}},
        "full_raw_archive_manifest": {**manifest["archive"], "part_count": len(manifest["parts"]),
                                      "raw_parts_downloaded_or_verified_by_this_audit": False},
        "checks": dict(sorted(audit.checks.items())), "scalar_checks_total": sum(audit.checks.values()),
        "check_count_is_not_independent_samples_or_tests": True,
        "corruption_detection": self_checks, "retained_ci_test_xml": test_evidence,
        "evidence_limits": {"new_spatial_rule_recomputed_from_report_rows": True,
                            "scene_macros_recomputed_from_report_metrics": True,
                            "legacy_fit_and_acceptance_geometry_recomputed": False,
                            "raw_prediction_reference_arrays_verified": False,
                            "dense_distances_independently_recomputed": False,
                            "exact_fallback_arrays_verified": False,
                            "rgb_features_or_pnp_replayed": False,
                            "mesh_topology_or_triangles_independently_recomputed": False,
                            "physical_scale_verified": False, "printability_certified": False},
        "outcomes": outcomes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-zip", type=Path, required=True)
    parser.add_argument("--artifact-metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = verify_zip(args.review_zip, args.artifact_metadata)
    except Exception as error:
        result = {"schema_version": "printforge-phase28-review-report-audit-v1", "status": "failed",
                  "passed": False, "scope": "review report consistency only",
                  "error": f"{type(error).__name__}: {error}"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "passed": result["passed"],
                      "checks": result.get("scalar_checks_total"), "error": result.get("error"),
                      "output": str(args.output)}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
