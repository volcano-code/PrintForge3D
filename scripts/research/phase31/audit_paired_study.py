#!/usr/bin/env python3
"""Independent NumPy/Pillow audit of the frozen Phase 3.1 paired study.

This script does not import the production sampler, reference evaluator, support
diagnostics, model, Torch or upstream preprocessing. It reuses only the earlier
independent auditor's bounded artifact readers and topology/triangle checks.
Correctly recorded poor geometry is a valid scientific result, not an audit
failure. TSDF integration and neural inference are not recomputed here.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import math
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from PIL import __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "phase30_independent_audit", Path(__file__).parents[1] / "phase30/audit_object_study.py"
)
LEGACY = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LEGACY)
require, same, canonical = LEGACY.require, LEGACY.same, LEGACY.canonical
safe_file, bound_file, read_json = LEGACY.safe_file, LEGACY.bound_file, LEGACY.read_json
digest, file_digest = LEGACY.digest_bytes, LEGACY.file_digest
CONDITIONS = ("full_frame", "mask_roi")
STAGES = ("prediction", "fusion", "mesh", "report")
DOMAINS = ("own_domain", "shared_domain", "joint_valid_shared_domain")
SCHEMA = "printforge-paired-object-audit-v1"
RTOL, ATOL = 1e-10, 1e-10


def close(actual, expected, name):
    """Compare finite metric scalars while keeping None, counts and structure exact."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), f"{name}: keys differ")
        for key, value in expected.items():
            close(actual[key], value, f"{name}.{key}")
    elif isinstance(expected, (list, tuple)):
        require(
            isinstance(actual, (list, tuple)) and len(actual) == len(expected),
            f"{name}: length differs",
        )
        for index, value in enumerate(expected):
            close(actual[index], value, f"{name}[{index}]")
    elif isinstance(expected, float):
        require(
            type(actual) in (int, float)
            and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL),
            f"{name}: numeric value differs ({actual!r} vs {expected!r})",
        )
    else:
        same(actual, expected, name)


def seal(record, field):
    same(record[field], digest(canonical({k: v for k, v in record.items() if k != field})), field)


def identity(path):
    return {"size_bytes": path.stat().st_size, "sha256": file_digest(path)}


def image_pixels(path, *, kind):
    require(path.stat().st_size <= 16 * 1024**2, "image exceeds audit member budget")
    with Image.open(path) as opened:
        require(
            getattr(opened, "n_frames", 1) == 1 and opened.getexif().get(274, 1) == 1,
            "one frame and identity EXIF orientation are required",
        )
        require(0 < opened.width * opened.height <= 16_000_000, "image dimensions exceed budget")
        mode = opened.mode
        values = np.array(opened.convert("RGB") if kind == "rgb" else opened)
    if kind == "mask":
        require(values.ndim == 2 and np.isin(values, (0, 255)).all(), "mask is not binary 0/255")
        values = values != 0
    elif kind == "depth":
        require(
            values.ndim == 2
            and values.dtype.kind in "ui"
            and values.min() >= 0
            and values.max() <= 65535,
            "depth is not uint16 data",
        )
    return values, mode


def camera(camera_dict):
    require(
        set(camera_dict) == {"fx", "fy", "cx", "cy", "width", "height", "model", "distortion"},
        "complete pinhole camera is required",
    )
    require(
        camera_dict["model"] == "PINHOLE" and camera_dict["distortion"] == [],
        "only undistorted pinhole cameras are accepted",
    )
    params = np.asarray([camera_dict[k] for k in ("fx", "fy", "cx", "cy")], dtype=np.float64)
    require(np.isfinite(params).all() and (params[:2] > 0).all(), "invalid intrinsic values")
    return np.array([[params[0], 0.0, params[2]], [0.0, params[1], params[3]], [0.0, 0.0, 1.0]])


def job_snapshot(root):
    manifest = read_json(root, "job.json")
    require(
        set(manifest) == {"schema_version", "job_id", "object_id", "mode", "views"}
        and manifest["schema_version"] == "printforge-object-job-v1"
        and manifest["mode"] == "rgb_only"
        and len(manifest["views"]) == 8,
        "job must contain exactly eight RGB/K/mask views without reference modalities",
    )
    snapshot = {k: manifest[k] for k in ("schema_version", "job_id", "object_id", "mode")}
    rows, snapshots = [], []
    for view in manifest["views"]:
        require(set(view) == {"image_id", "image", "mask", "intrinsics"}, "unexpected view inputs")
        k = camera(view["intrinsics"])
        rgb_path, mask_path = (safe_file(root, view[key]) for key in ("image", "mask"))
        rgb, mode = image_pixels(rgb_path, kind="rgb")
        mask, _ = image_pixels(mask_path, kind="mask")
        height, width = mask.shape
        require(
            rgb.shape == (height, width, 3)
            and [width, height] == [view["intrinsics"]["width"], view["intrinsics"]["height"]],
            "RGB, mask and camera grid disagree",
        )
        intrinsic = dict(view["intrinsics"])
        for key in ("fx", "fy", "cx", "cy"):
            intrinsic[key] = float(intrinsic[key])
        snap = {"image_id": view["image_id"], "intrinsics": intrinsic}
        for key, path in (("image", rgb_path), ("mask", mask_path)):
            snap[key] = {"path": view[key], **identity(path), "width": width, "height": height}
        snapshots.append(snap)
        rows.append(
            {
                "view": snap,
                "mask": mask,
                "rgb_path": rgb_path,
                "source_mode": mode,
                "k": k,
                "wh": [width, height],
            }
        )
    require(len({v["image_id"] for v in snapshots}) == 8, "duplicate view identity")
    snapshot.update(
        views=snapshots,
        scale=None,
        provenance_assertion="declared_by_manifest_not_independently_verified",
        metric_scale_verified=False,
        physical_scale_verified=False,
    )
    snapshot["fingerprint"] = digest(canonical(snapshot))
    snapshot["manifest_sha256"] = file_digest(safe_file(root, "job.json"))
    return snapshot, rows


def crop_selection(mask, output_wh, condition, padding_fraction=0.25, min_side=32):
    """Derive the published half-open integer rectangle from foreground only."""
    yy, xx = np.nonzero(mask)
    require(len(xx) > 0, "empty original foreground")
    height, width = mask.shape
    box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
    bw, bh = box[2] - box[0], box[3] - box[1]
    pad = Fraction(str(padding_fraction))
    px, py = math.ceil(bw * pad), math.ceil(bh * pad)
    cw, ch = max(min_side, bw + 2 * px), max(min_side, bh + 2 * py)
    tw, th = output_wh
    if cw * th >= ch * tw:
        ch = -(-cw * th // tw)
    else:
        cw = -(-ch * tw // th)
    fallback = cw > width or ch > height
    if fallback:
        bounds = [0, 0, width, height]
    else:
        left = max(0, min(width - cw, (box[0] + box[2] - cw) // 2))
        top = max(0, min(height - ch, (box[1] + box[3] - ch) // 2))
        bounds = [left, top, left + cw, top + ch]
    selection = {
        "foreground_bbox_xyxy": box,
        "padding_each_side_xy": [px, py],
        "requested_crop_size_wh": [cw, ch],
        "crop_bounds_xyxy": bounds,
        "used_full_frame_fallback": fallback,
        "decision": "requested_roi_exceeds_image_bounds" if fallback else "mask_roi",
        "foreground_pixels_original": int(mask.sum()),
    }
    if condition == "full_frame":
        selection.update(
            padding_each_side_xy=[0, 0],
            requested_crop_size_wh=[width, height],
            crop_bounds_xyxy=[0, 0, width, height],
            used_full_frame_fallback=False,
            decision="full_frame_control",
        )
    return selection


def known_k_sampling(source_wh, target_wh, k):
    """Independent pinned known-K fixed-size half-pixel and integer-NN formula."""
    source, target = np.asarray(source_wh, dtype=np.int64), np.asarray(target_wh, dtype=np.int64)
    scale = np.max(target / source) + 1e-8
    resized = np.floor(source * scale).astype(np.int64)
    raw = np.asarray(k, dtype=np.float32)
    scaled = raw.copy()
    scaled[:2, 2] += 0.5
    scaled[:2, :] *= scale
    scaled[:2, 2] -= (source * scale - resized) / 2
    scaled[:2, 2] -= 0.5
    centered = scaled.copy()
    centered[:2, 2] += 0.5
    centered[:2, 2] -= (resized - target) / 2
    centered[:2, 2] -= 0.5
    offset = np.rint(scaled[:2, 2] - centered[:2, 2]).astype(np.int64)
    processed = scaled.copy()
    processed[:2, 2] -= offset
    # OpenCV 4.10.0 resize.cpp first obtains fx = double(dst) / src, then
    # cvFloor(position * (1. / fx)). A rational integer division can differ
    # by one at an exact boundary after binary floating-point rounding.
    axes = [
        np.floor(
            (np.arange(target[a], dtype=np.float64) + offset[a])
            * (1.0 / (int(resized[a]) / int(source[a])))
        ).astype(np.int64)
        for a in range(2)
    ]
    require(
        all((axis >= 0).all() and (axis < source[a]).all() for a, axis in enumerate(axes)),
        "known-K crop leaves source image",
    )
    return *axes, raw, processed


def audit_source(root, case, source_protocol, rows, snapshot):
    provenance = read_json(root, "input_provenance.json")
    same(provenance["protocol_sha256"], case["source_protocol_sha256"], "source protocol")
    same(provenance["job_sha256"], snapshot["manifest_sha256"], "source job bytes")
    same(provenance["job_fingerprint"], snapshot["fingerprint"], "source job fingerprint")
    require(provenance["status"] == "prepared", "source preparation incomplete")
    for flag in (
        "reference_R_T_supplied_to_model",
        "reference_depth_supplied_to_model",
        "reference_pointcloud_supplied_to_model",
        "metric_baseline_supplied",
        "foundation_model_inference_executed",
        "physical_scale_verified",
    ):
        require(provenance[flag] is False, f"unsupported source assertion: {flag}")
    same(provenance["model_input_modalities"], ["rgb", "intrinsics"], "source modalities")
    same(provenance["source_commit"], source_protocol["dataset"]["source_commit"], "dataset pin")
    if case["dataset"] == "co3d":
        frames_record = provenance["source_metadata"]["frame_annotations"]
        expected = source_protocol["dataset"]["metadata"]["frame_annotations"]
        same(frames_record["sha256"], expected["sha256"], "CO3D annotation pin")
        with gzip.open(bound_file(root, frames_record), "rb") as stream:
            annotations = LEGACY.read_json_bytes(
                stream.read(LEGACY._MAX_JSON + 1), source_annotations=True
            )
        indexed = {(a["sequence_name"], a["frame_number"]): a for a in annotations}
        same(
            [v["frame_number"] for v in provenance["model_views"]],
            source_protocol["dataset"]["selection"]["model_frame_numbers"],
            "fixed source order",
        )
    else:
        same(provenance["prefix"], source_protocol["dataset"]["prefix"], "NAVI prefix identity")
        same(
            provenance["selection"]["model_filenames"],
            source_protocol["dataset"]["selection"]["model_filenames"],
            "NAVI fixed order",
        )
    for row, info in zip(rows, provenance["model_views"], strict=True):
        snap = row["view"]
        same(snap["image_id"], info["image_id"], "source image order")
        for key, prop in (("image", "image"), ("mask", "binary_mask")):
            bound_file(root, info[prop])
            same(
                {k: snap[key][k] for k in ("path", "sha256", "size_bytes")},
                {k: info[prop][k] for k in ("path", "sha256", "size_bytes")},
                "source bytes",
            )
        require(np.array_equal(camera(info["pixel_intrinsics"]), row["k"]), "source K identity")
        if case["dataset"] == "co3d":
            annotation = indexed[(info["sequence_name"], info["frame_number"])]
            same(info["source_image"], annotation["image"]["path"], "annotation RGB")
            same(info["source_mask"], annotation["mask"]["path"], "annotation mask")
            soft, _ = image_pixels(bound_file(root, info["source_soft_mask"]), kind="palette")
            require(np.array_equal(row["mask"], soft >= 128), "independent CO3D threshold differs")
            ndc = annotation["viewpoint"]
            require(ndc["intrinsics_format"] == "ndc_isotropic", "unsupported CO3D K convention")
            w, h = row["wh"]
            s = min(w, h) / 2
            expected_k = np.array(
                [
                    [ndc["focal_length"][0] * s, 0, w / 2 - ndc["principal_point"][0] * s],
                    [0, ndc["focal_length"][1] * s, h / 2 - ndc["principal_point"][1] * s],
                    [0, 0, 1],
                ]
            )
            require(np.array_equal(row["k"], expected_k), "independent CO3D K differs")
        else:
            palette, _ = image_pixels(bound_file(root, info["source_palette_mask"]), kind="palette")
            require(
                np.array_equal(row["mask"], palette > 0), "independent NAVI palette mask differs"
            )
    return provenance


def audit_preparation(root, protocol, case):
    root = LEGACY.root_directory(root)
    source_protocol_path = safe_file(ROOT, case["source_protocol_path"])
    same(file_digest(source_protocol_path), case["source_protocol_sha256"], "source protocol pin")
    source_protocol = LEGACY.read_json_bytes(source_protocol_path.read_bytes())
    original = root / "original"
    source, source_rows = job_snapshot(original)
    provenance = audit_source(original, case, source_protocol, source_rows, source)
    plan = read_json(root, "preparation_plan.json")
    seal(plan, "plan_sha256")
    if case.get("prepared_plan_sha256") is not None:
        same(plan["plan_sha256"], case["prepared_plan_sha256"], "pre-inference input plan")
    same(plan["source_job"], source, "frozen source snapshot")
    same(plan["source_protocol_sha256"], case["source_protocol_sha256"], "plan source pin")
    same(plan["model_output_size_wh"], case["model_output_size_wh"], "planned model budget")
    if case["dataset"] == "navi":
        same(
            plan["reference_manifest"],
            identity(safe_file(original, "references.json")),
            "frozen reference manifest",
        )
    conditions = {}
    for name in CONDITIONS:
        inputs = root / name / "inputs"
        prepared, rows = job_snapshot(inputs)
        record = read_json(inputs, "sampling.json")
        seal(record, "record_sha256")
        same(record["source_job"], source, "sampling source snapshot")
        same(record["prepared_job"], prepared, "sampling prepared snapshot")
        same(record["condition"], name, "sampling condition")
        same(record["model_output_size_wh"], case["model_output_size_wh"], "model tensor grid")
        for key in ("padding_fraction", "min_side"):
            same(record["crop_policy"][key], protocol["sampling"][key], "crop policy")
        same(
            plan["conditions"][name],
            {
                "job": prepared,
                "sampling_record_sha256": record["record_sha256"],
                "sampling_file": identity(safe_file(inputs, "sampling.json")),
            },
            "planned inputs",
        )
        for index, (src, out, rec) in enumerate(
            zip(source_rows, rows, record["views"], strict=True)
        ):
            same(rec["source_index"], index, "crop source index")
            same(rec["source_view"], src["view"], "crop source identity")
            same(rec["prepared_view"], out["view"], "crop output identity")
            selection = crop_selection(
                src["mask"], case["model_output_size_wh"], name, **protocol["sampling"]
            )
            for key, value in selection.items():
                same(rec[key], value, f"independent crop {key}")
            left, top, right, bottom = selection["crop_bounds_xyxy"]
            expected_k = src["k"].copy()
            expected_k[0, 2] -= left
            expected_k[1, 2] -= top
            require(np.array_equal(out["k"], expected_k), "crop calibration translation differs")
            require(
                np.array_equal(out["mask"], src["mask"][top:bottom, left:right]),
                "crop mask pixels differ",
            )
            rgb, _ = image_pixels(src["rgb_path"], kind="rgb")
            cropped, _ = image_pixels(out["rgb_path"], kind="rgb")
            require(np.array_equal(cropped, rgb[top:bottom, left:right]), "crop RGB pixels differ")
            same(rec["foreground_pixels_prepared"], int(out["mask"].sum()), "crop foreground")
            require(out["mask"].sum() == src["mask"].sum(), "crop removed foreground")
            same(rec["prepared_size_wh"], out["wh"], "crop dimensions")
            affine = [[1, 0, -left], [0, 1, -top], [0, 0, 1]]
            same(rec["prepared_from_original_pixel_affine"], affine, "crop pixel affine")
            out["crop"] = selection["crop_bounds_xyxy"]
            out["affine"] = affine
        conditions[name] = {"snapshot": prepared, "rows": rows, "sampling": record}
    return {
        "source": source,
        "source_rows": source_rows,
        "source_protocol": source_protocol,
        "source_provenance": provenance,
        "conditions": conditions,
        "plan": plan,
    }


def audit_mapping(mapping, chain, original, prepared, sampling, index, protocol, target_wh):
    seal(mapping, "mapping_sha256")
    seal(chain, "chain_sha256")
    require(
        mapping["schema_version"] == "printforge-pixel-mapping-v1"
        and chain["schema_version"] == "printforge-original-pixel-chain-v1",
        "unsupported pixel mapping schemas",
    )
    image = prepared["view"]["image"]
    for key, value in {
        "source_index": index,
        "source_sha256": image["sha256"],
        "source_size_wh": prepared["wh"],
        "output_size_wh": target_wh,
        "source_mode": prepared["source_mode"],
        "source_exif_orientation": 1,
        "decoded_mode": "RGB",
        "sampling": "opencv-inter-nearest",
    }.items():
        same(mapping[key], value, f"upstream mapping {key}")
    x, y, raw_k, processed_k = known_k_sampling(prepared["wh"], target_wh, prepared["k"])
    for key, axis in (("source_x", x), ("source_y", y)):
        same(mapping[key], axis.tolist(), f"independent upstream {key}")
    ids = y[:, None] * prepared["wh"][0] + x[None, :]
    same(mapping["raw_pixel_ids_sha256"], digest(ids.astype("<i8").tobytes()), "upstream IDs")
    preprocess = mapping["preprocessing"]
    same(preprocess["source_revision"], protocol["model"]["source_revision"], "upstream pin")
    same(preprocess["source_files_sha256"], LEGACY._SOURCE_HASHES, "upstream file pins")
    same(preprocess["function"], "preprocess_inputs", "known-K preprocessing")
    same(
        preprocess["options"],
        {
            "resolution_set": protocol["model"]["resolution"],
            "norm_type": protocol["model"]["norm_type"],
            "patch_size": 14,
            "resize_mode": "fixed_size",
            "size": target_wh,
        },
        "fixed-size options",
    )
    require(np.array_equal(preprocess["input_intrinsics"], raw_k), "upstream input K differs")
    require(
        np.array_equal(preprocess["processed_intrinsics"], processed_k),
        "independent processed K differs",
    )
    verification = mapping["verification"]
    require(verification["processed_intrinsics_verified"] is True, "producer K trace missing")
    same(verification["method"], "upstream-nearest-id-trace+exact-normalized-rgb", "trace method")
    LEGACY.sha(verification["normalized_rgb_sha256"])
    ox, oy = x + prepared["crop"][0], y + prepared["crop"][1]
    original_ids = oy[:, None] * original["wh"][0] + ox[None, :]
    bindings = {
        "source_index": index,
        "image_id": original["view"]["image_id"],
        "source_sha256": original["view"]["image"]["sha256"],
        "source_mask_sha256": original["view"]["mask"]["sha256"],
        "source_size_wh": original["wh"],
        "output_size_wh": target_wh,
        "source_x": ox.tolist(),
        "source_y": oy.tolist(),
        "raw_pixel_ids_sha256": digest(original_ids.astype("<i8").tobytes()),
        "prepared_source_sha256": image["sha256"],
        "prepared_size_wh": prepared["wh"],
        "crop_bounds_xyxy": prepared["crop"],
        "sampling_record_sha256": sampling["record_sha256"],
        "upstream_mapping_sha256": mapping["mapping_sha256"],
        "prepared_from_original_pixel_affine": prepared["affine"],
    }
    for key, expected in bindings.items():
        same(chain[key], expected, f"composed original pixel chain {key}")
    for key, expected in (
        ("original_intrinsics", original["k"]),
        ("prepared_intrinsics", prepared["k"]),
        ("processed_intrinsics", processed_k),
    ):
        require(np.array_equal(chain[key], expected), f"chain {key} differs")
    return x, y, original_ids


def support_diagnostics(volume, mesh, config, tolerance):
    """Recompute support with independent sparse lookup and graph traversal."""
    idx, values, weights = (volume[k] for k in ("indices", "distances", "weights"))
    vertices, faces = mesh["vertices"], mesh["faces"]
    keep = weights >= config["min_weight"]
    voxels = {tuple(map(int, i)): float(v) for i, v in zip(idx[keep], values[keep], strict=True)}
    corners = np.asarray(list(product((0, 1), repeat=3)), dtype=np.int64)
    complete, crossing = set(), 0
    for index in voxels:
        cube = [tuple(int(x) for x in row) for row in np.asarray(index) + corners]
        if all(corner in voxels for corner in cube):
            complete.add(index)
            z = [voxels[corner] for corner in cube]
            crossing += min(z) < 0 <= max(z)
    edges = Counter(
        tuple(sorted((int(face[a]), int(face[b]))))
        for face in faces
        for a, b in ((0, 1), (1, 2), (2, 0))
    )
    boundary = [edge for edge, count in edges.items() if count == 1]
    adjacency, incidence = Counter(), Counter()
    for edge in boundary:
        midpoint = vertices[list(edge)].astype(np.float64).mean(axis=0)
        position = (midpoint - np.asarray(config["origin_m"])) / config["voxel_size_m"] - 0.5
        choices = []
        for value in position:
            nearest = round(float(value))
            choices.append(
                (nearest - 1, nearest)
                if abs(float(value) - nearest) <= tolerance
                else (math.floor(float(value)),)
            )
        candidates = list(product(*choices))
        count = sum(cell in complete for cell in candidates)
        incidence[len(candidates)] += 1
        label = (
            "all_incident_cells_complete"
            if count == len(candidates)
            else "no_incident_cell_complete"
            if count == 0
            else "complete_and_incomplete_incident_cells"
        )
        adjacency[label] += 1
    # Traverse faces connected by shared indexed vertices; no fan-split producer reused.
    incident = {}
    for number, face in enumerate(faces):
        for vertex in face:
            incident.setdefault(int(vertex), []).append(number)
    unseen, sizes = set(range(len(faces))), []
    while unseen:
        stack, count = [unseen.pop()], 0
        while stack:
            number = stack.pop()
            count += 1
            for vertex in faces[number]:
                for neighbour in incident.pop(int(vertex), ()):
                    if neighbour in unseen:
                        unseen.remove(neighbour)
                        stack.append(neighbour)
        sizes.append(count)
    sizes.sort(reverse=True)
    weight_values, counts = np.unique(weights, return_counts=True)
    return {
        "voxel_grid": {
            "voxel_size_m": float(config["voxel_size_m"]),
            "origin_m": [float(v) for v in config["origin_m"]],
            "minimum_extraction_weight": float(config["min_weight"]),
            "boundary_midpoint_tolerance_voxels": float(tolerance),
        },
        "retained_voxels": len(idx),
        "extraction_eligible_voxels": len(voxels),
        "complete_eight_corner_cells": len(complete),
        "complete_cells_with_negative_and_nonnegative_corners": crossing,
        "uniform_integration_weight_distribution": [
            {"weight": float(w), "voxels": int(c)}
            for w, c in zip(weight_values, counts, strict=True)
        ],
        "boundary_edges": len(boundary),
        "boundary_midpoint_adjacency": {
            name: adjacency[name]
            for name in (
                "all_incident_cells_complete",
                "complete_and_incomplete_incident_cells",
                "no_incident_cell_complete",
            )
        },
        "incident_cell_count_histogram": {str(k): v for k, v in sorted(incidence.items())},
        "indexed_face_components": len(sizes),
        "largest_component_faces": sizes[0] if sizes else 0,
        "largest_component_face_fraction": sizes[0] / len(faces) if sizes else None,
        "top_ten_component_face_counts": sizes[:10],
        "face_count": len(faces),
        "geometry_modified": False,
        "physical_scale_verified": False,
    }


def audit_recovery(root, summary, final_artifacts):
    require(
        [run["step"] for run in summary["runs"]]
        == ["fresh", "exact_resume", "missing_raw_mesh_resume"],
        "recovery sequence differs",
    )
    flat = {name: ident for stage in final_artifacts.values() for name, ident in stage.items()}
    states, reports = [], []
    for index, run in enumerate(summary["runs"]):
        directory = root / "runs" / run["step"]
        process = read_json(directory, "process.json")
        same(process, run["process"], "retained process record")
        require(
            process["returncode"] == 0 and process["timed_out"] is False, "CLI did not complete"
        )
        for stream in ("stdout", "stderr"):
            info = process[stream]
            same(
                identity(safe_file(directory, info["file"])),
                {k: info[k] for k in ("size_bytes", "sha256")},
                "process stream identity",
            )
        same(read_json(directory, "resource_usage.json"), process["resources"], "CLI resources")
        state, report = read_json(directory, "state.json"), read_json(directory, "report.json")
        require(
            state["status"] == report["status"] == "completed", "retained checkpoint incomplete"
        )
        attempts = {stage: state["stages"][stage]["attempts"] for stage in STAGES}
        expected_attempts = {
            stage: 1 + (index == 2 and stage in ("mesh", "report")) for stage in STAGES
        }
        same(attempts, expected_attempts, "recovery attempt counts")
        recorded = {
            name: ident
            for stage in STAGES
            for name, ident in state["stages"][stage]["artifacts"].items()
        }
        same(recorded, flat, "recovery byte-identical artifacts")
        same(run["attempts"], expected_attempts, "summary recovery attempts")
        expected_run = list(STAGES) if index == 0 else [] if index == 1 else ["mesh", "report"]
        same(run["executed_stages"], expected_run, "recovery executed stages")
        require(
            run["runtime_directories_deliberately_absent"] is (index != 0),
            "recovery runtime evidence differs",
        )
        if index:
            same(state["engine"], states[0]["engine"], "recovery engine identity")
            same(report, reports[0], "recovery report identity")
        states.append(state)
        reports.append(report)
    mutation = read_json(root, "recovery_mutation.json")
    same(mutation["removed_file"], "task/raw_mesh.npz", "controlled recovery deletion")
    same(mutation["identity_before_removal"], flat["raw_mesh.npz"], "removed raw mesh identity")
    require(mutation["prediction_or_fusion_removed"] is False, "unexpected recovery mutation")
    return {
        "all_three_cli_invocations_succeeded": True,
        "attempt_transitions_verified": True,
        "all_artifact_bytes_equal_to_fresh": True,
        "raw_mesh_only_deletion_recorded": True,
    }


def audit_condition(root, name, prepared, protocol, case):
    directory, task = root / name, root / name / "task"
    summary = read_json(directory, "summary.json")
    require(
        summary["schema_version"] == "printforge-paired-object-condition-v1"
        and summary["condition"] == name
        and summary["status"] in ("completed", "failed"),
        "condition summary identity/status is incomplete or invalid",
    )
    snapshot = prepared["conditions"][name]["snapshot"]
    same(summary["job_manifest_sha256"], snapshot["manifest_sha256"], "condition job bytes")
    same(summary["job_fingerprint"], snapshot["fingerprint"], "condition job fingerprint")
    if summary["status"] == "failed":
        require(isinstance(summary.get("error"), dict), "failed condition lacks error evidence")
        steps = [run["step"] for run in summary["runs"]]
        expected_steps = ["fresh", "exact_resume", "missing_raw_mesh_resume"]
        require(steps == expected_steps[: len(steps)], "failed condition recovery prefix differs")
        for run in summary["runs"]:
            evidence = directory / "runs" / run["step"]
            process = read_json(evidence, "process.json")
            same(process, run["process"], "failed condition process evidence")
            for stream in ("stdout", "stderr"):
                if stream in process:
                    info = process[stream]
                    same(
                        identity(safe_file(evidence, info["file"])),
                        {k: info[k] for k in ("size_bytes", "sha256")},
                        "failed process stream identity",
                    )
        return {
            "status": "unavailable",
            "reason": "condition_execution_failed",
            "retained_condition_summary": summary,
        }, None
    require(
        summary["new_model_inference_attempted"] is True
        and summary["new_model_inference_executed"] is True,
        "completed condition does not retain a fresh inference execution",
    )
    state, artifacts = LEGACY.audit_stage_artifacts(task)
    report = read_json(task, "report.json")
    prediction, fusion, mesh_report = (
        read_json(task, f"{stage}.json") for stage in ("prediction", "fusion", "mesh")
    )
    for key, value in (("prediction", prediction), ("fusion", fusion), ("mesh", mesh_report)):
        same(report[key], value, "report embedded stage")
    same(report["job"], prepared["conditions"][name]["snapshot"], "reported prepared job")
    same(state["job_fingerprint"], report["job"]["fingerprint"], "pipeline job fingerprint")
    same(report["artifacts"], {key: artifacts[key] for key in STAGES[:-1]}, "reported artifacts")
    config = {
        "voxel_size_m": 0.01,
        "truncation_m": 0.03,
        "origin_m": [0.0, 0.0, 0.0],
        "voxel_bounds": None,
        "method": "uniform",
        "fusion_stride": 1,
        "max_depth_m": 5.0,
        "max_voxels": 2_000_000,
        "max_weight": 100.0,
        "absolute_tolerance_m": 0.01,
        "relative_tolerance": 0.01,
        "min_weight": 0.0,
        "split_vertex_fans": False,
        **protocol["pipeline"],
    }
    same(report["config"], config, "frozen effective fusion parameters")
    same(state["config_sha256"], digest(canonical(config) + b"\n"), "state fusion config")
    for flag in (
        "physical_scale_verified",
        "printability_verified",
        "whole_object_coverage_verified",
        "surface_accuracy_verified",
        "reference_assisted_benchmark",
    ):
        require(report[flag] is False, f"unsupported task quality claim: {flag}")
    w, h = case["model_output_size_wh"]
    field_shapes = {
        "depth": (h, w),
        "confidence": (h, w),
        "valid_mask": (h, w),
        "pointmap": (h, w, 3),
        "world_from_camera": (4, 4),
        "intrinsics": (3, 3),
    }
    shapes = {"metadata_json": ()} | {
        f"view_{i}_{key}": shape for i in range(8) for key, shape in field_shapes.items()
    }
    arrays = LEGACY.read_npz(safe_file(task, "predictions.npz"), shapes)
    metadata = LEGACY.read_json_bytes(str(arrays.pop("metadata_json").item()).encode())
    for key, value in {
        "schema_version": "printforge-predictions-v1",
        "backend": "mapanything",
        "coordinate_frame": "world",
        "length_unit": "meter",
    }.items():
        same(metadata[key], value, "prediction bundle contract")
    model = metadata["metadata"]
    same(prediction["model_metadata"], model, "prediction metadata identity")
    require(
        prediction["adapter_predict_executed"] is True
        and prediction["source"]["kind"] == "adapter",
        "fresh model invocation evidence is required",
    )
    require(
        "pose_conditioning" not in model and model["metric_scale_verified"] is False,
        "unsupported reference conditioning or scale claim",
    )
    expected_model = {
        "checkpoint": protocol["model"]["checkpoint"],
        "checkpoint_revision": protocol["model"]["checkpoint_revision"],
        "adapter_source_contract_revision": protocol["model"]["source_revision"],
        "input_modalities": ["rgb", "intrinsics"],
        "pixel_grid": "mapanything-preprocessed",
        "preprocessing_function": "preprocess_inputs",
        "resolution": protocol["model"]["resolution"],
        "resize_mode": "fixed_size",
        "size": [w, h],
        "norm_type": "dinov2",
        "mask_edges": True,
        "inference_use_amp": False,
        "processed_shapes_hw": [[h, w]] * 8,
    }
    for key, value in expected_model.items():
        same(model[key], value, f"model metadata {key}")
    condition = prepared["conditions"][name]
    same(
        model["input_sha256"],
        [row["view"]["image"]["sha256"] for row in condition["rows"]],
        "prediction input byte order",
    )
    chains = read_json(directory, "pixel_chains.json")
    require(
        len(chains) == len(metadata["views"]) == len(model["pixel_mappings"]) == 8,
        "prediction/mapping view count differs",
    )
    preparation = fusion["object_preparation"]
    require(
        preparation["mode"] == "rgb_only"
        and "baseline_alignment" not in preparation
        and preparation["metric_scale_verified"] is False,
        "fusion has reference conditioning",
    )
    same(
        preparation["mask_alignment"]["validated_pixel_mappings"],
        model["pixel_mappings"],
        "fusion actual pixel mapping",
    )
    per_view, data, valid_counts = [], [], []
    for i, (source, row, mapping, chain, info) in enumerate(
        zip(
            prepared["source_rows"],
            condition["rows"],
            model["pixel_mappings"],
            chains,
            metadata["views"],
            strict=True,
        )
    ):
        same(info["image_id"], source["view"]["image_id"], "prediction image order")
        for key, expected in {
            "width": w,
            "height": h,
            "depth_frame": "camera",
            "pointmap_frame": "world",
            "depth_convention": "camera_z",
        }.items():
            same(info[key], expected, "prediction view coordinates")
        xs, ys, ids = audit_mapping(
            mapping,
            chain,
            source,
            row,
            condition["sampling"],
            i,
            protocol,
            case["model_output_size_wh"],
        )
        values = {key: arrays[f"view_{i}_{key}"] for key in field_shapes}
        mask = values["valid_mask"]
        require(np.isin(mask, (0, 1)).all(), "raw model validity must be boolean or 0/1")
        model_valid = mask.astype(bool)
        require(
            np.isfinite(values["confidence"]).all()
            and ((values["confidence"] >= 0) & (values["confidence"] <= 1)).all(),
            "invalid model confidence",
        )
        k, pose = values["intrinsics"], values["world_from_camera"]
        require(
            np.isfinite(k).all()
            and k[0, 0] > 0
            and k[1, 1] > 0
            and k[0, 1] == k[1, 0] == 0
            and np.array_equal(k[2], [0, 0, 1]),
            "invalid predicted intrinsic matrix",
        )
        require(
            np.isfinite(pose).all()
            and np.array_equal(pose[3], [0, 0, 0, 1])
            and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            and abs(np.linalg.det(pose[:3, :3]) - 1) < 1e-5,
            "invalid predicted rigid pose",
        )
        mapped = row["mask"][ys[:, None], xs[None, :]]
        retained = mapped & model_valid
        unique_x, unique_y = np.unique(xs), np.unique(ys)
        counts = {
            "source_foreground_pixels": int(row["mask"].sum()),
            "sampled_source_pixels": len(unique_x) * len(unique_y),
            "sampled_source_foreground_pixels": int(row["mask"][np.ix_(unique_y, unique_x)].sum()),
            "mapped_foreground_pixels": int(mapped.sum()),
            "model_valid_pixels": int(model_valid.sum()),
            "retained_valid_pixels": int(retained.sum()),
            "model_invalid_foreground_pixels": int((mapped & ~model_valid).sum()),
            "excluded_model_valid_pixels": int((model_valid & ~mapped).sum()),
            "mapped_foreground_sha256": digest(mapped.astype(np.uint8).tobytes()),
            "retained_valid_sha256": digest(retained.astype(np.uint8).tobytes()),
            "empty_after_mapping": not bool(mapped.any()),
            "empty_after_model_intersection": not bool(retained.any()),
        }
        for key, value in counts.items():
            same(preparation["object_masks"][i][key], value, f"independent foreground AND {key}")
        stride = config["fusion_stride"]
        depth, support = values["depth"][::stride, ::stride], retained[::stride, ::stride]
        invalid, beyond = (
            ~np.isfinite(depth) | (depth <= 0),
            np.isfinite(depth) & (depth > config["max_depth_m"]),
        )
        valid = support & ~invalid & ~beyond
        normalization = {
            "image_id": info["image_id"],
            "source_size": [w, h],
            "fusion_size": [depth.shape[1], depth.shape[0]],
            "source_depth_convention": "camera_z",
            "sampled_pixels": depth.size,
            "valid_pixels": int(valid.sum()),
            "invalid_depth_samples": int(invalid.sum()),
            "source_masked_samples": int((~support).sum()),
            "depth_limit_samples": int(beyond.sum()),
        }
        same(
            fusion["fusion"]["normalization"]["views"][i],
            normalization,
            "fusion sample normalization",
        )
        valid_counts.append(int(valid.sum()))
        per_view.append(
            {
                "image_id": info["image_id"],
                "model_grid_pixels": w * h,
                "prepared_foreground_pixels": int(row["mask"].sum()),
                "mapped_foreground_pixels": int(mapped.sum()),
                "raw_model_valid_pixels": int(model_valid.sum()),
                "foreground_and_model_valid_pixels": int(retained.sum()),
                "stride_supported_samples": int(support.sum()),
                "excluded_nonfinite_or_nonpositive_depth": int((support & invalid).sum()),
                "excluded_maximum_depth": int((support & ~invalid & beyond).sum()),
                "final_fusion_input_samples": int(valid.sum()),
            }
        )
        data.append(
            {
                "image_id": info["image_id"],
                "depth": values["depth"],
                "valid": model_valid,
                "k": k,
                "pose": pose,
                "ids": ids,
                "chain": chain,
                "source": source,
            }
        )
    same(fusion["fusion"]["valid_pixel_counts"], valid_counts, "fusion counts")
    volume = LEGACY.read_npz(
        safe_file(task, "fusion.npz"),
        {"indices": (None, 3), "distances": (None,), "weights": (None,)},
    )
    idx, distances, weights = (volume[key] for key in ("indices", "distances", "weights"))
    require(
        idx.dtype.kind in "iu"
        and len(idx) == len(distances) == len(weights)
        and len(np.unique(idx, axis=0)) == len(idx),
        "invalid sparse voxel indices",
    )
    require(
        np.isfinite(distances).all()
        and np.isfinite(weights).all()
        and (np.abs(distances) <= config["truncation_m"]).all()
        and ((weights > 0) & (weights <= config["max_weight"])).all(),
        "invalid TSDF arrays",
    )
    same(fusion["fusion"]["observed_voxels"], len(idx), "observed voxel count")
    mesh_shapes = {"vertices": (None, 3), "faces": (None, 3)}
    raw = LEGACY.read_npz(safe_file(task, "raw_mesh.npz"), mesh_shapes)
    derived = LEGACY.read_npz(safe_file(task, "mesh.npz"), mesh_shapes)
    mesh = LEGACY.audit_mesh(raw, derived, mesh_report)
    support = read_json(directory, "support_diagnostics.json")
    expected = support_diagnostics(
        volume, raw, config, protocol["evaluation"]["boundary_midpoint_tolerance_voxels"]
    )
    for key, value in expected.items():
        close(support[key], value, f"independent voxel/boundary support {key}")
    same(support["per_view_sampling"], per_view, "independent per-view support")
    same(
        summary["support_file"],
        identity(safe_file(directory, "support_diagnostics.json")),
        "support file",
    )
    same(
        summary["pixel_chains_file"],
        identity(safe_file(directory, "pixel_chains.json")),
        "chain file",
    )
    same(
        summary["artifacts"],
        {name: ident for stage in artifacts.values() for name, ident in stage.items()},
        "condition artifact identities",
    )
    recovery = audit_recovery(directory, summary, artifacts)
    _, final = LEGACY.audit_stage_artifacts(task)
    same(final, artifacts, "artifacts stable during audit")
    return {
        "status": "passed",
        "stage_artifacts": artifacts,
        "mesh": mesh,
        "support_diagnostics": expected,
        "per_view_sampling": per_view,
        "recovery": recovery,
        "quality_defects_do_not_fail_correctness": True,
    }, data


def quaternion_pose(annotation):
    q = np.asarray(annotation["camera"]["q"], dtype=np.float64)
    t = np.asarray(annotation["camera"]["t"], dtype=np.float64)
    require(
        q.shape == (4,)
        and t.shape == (3,)
        and np.isfinite(q).all()
        and np.isfinite(t).all()
        and np.linalg.norm(q) > 0,
        "invalid reference q/t",
    )
    q = q / np.linalg.norm(q)
    w, vector = q[0], q[1:]
    x, y, z = vector
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    rotation = (w * w - vector @ vector) * np.eye(3) + 2 * np.outer(vector, vector) + 2 * w * skew
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, t
    return result


def native_depth(encoded):
    """Retain the official float32 roundings; convert to metres only after decode."""
    inverse = encoded.astype(np.float32) / np.float32(655350)
    inverse[inverse == 0] = np.inf
    return np.reciprocal(inverse).astype(np.float64) * 0.001


def pinhole_points(k, x, y, z):
    ray = np.stack(
        (
            (x - float(k[0, 2])) / float(k[0, 0]),
            (y - float(k[1, 2])) / float(k[1, 1]),
            np.ones(len(z)),
        ),
        axis=1,
    )
    return ray * z[:, None]


def anchored(points, first_pose, pose, translation_factor):
    first, current = np.asarray(first_pose, dtype=np.float64), np.asarray(pose, dtype=np.float64)
    rotation = first[:3, :3].T @ current[:3, :3]
    translation = first[:3, :3].T @ (current[:3, 3] - first[:3, 3])
    return points @ rotation.T + translation * translation_factor


def reference_samples(
    prediction,
    depth_m,
    mask,
    reference_k,
    reference_pose,
    reference_first,
    predicted_first,
    view_index,
    block,
):
    """Rebuild all original-pixel representatives before examining model validity."""
    grid_ids = prediction["ids"].reshape(-1)
    ids, indices = np.unique(grid_ids, return_index=True)
    width = mask.shape[1]
    ref_valid = mask & np.isfinite(depth_m) & (depth_m > 0)
    keep = ref_valid.reshape(-1)[ids]
    ids, indices = ids[keep].astype("<i8"), indices[keep].astype("<i8")
    pred = prediction["depth"].reshape(-1)[indices].astype(np.float64)
    ref = depth_m.reshape(-1)[ids]
    declared = prediction["valid"].reshape(-1)[indices]
    valid = declared & np.isfinite(pred) & (pred > 0)
    x, y = ids % width, ids // width
    model_width = prediction["depth"].shape[1]
    pred_points = pinhole_points(
        prediction["k"], indices % model_width, indices // model_width, pred
    )
    ref_points = pinhole_points(reference_k, x, y, ref)
    fit = ((x // block + y // block + view_index) % 2) == 0
    samples = {
        "original_pixel_ids": ids,
        "model_flat_indices": indices,
        "declared_model_valid": declared,
        "prediction_valid": valid,
        "fit_partition": fit,
        "prediction_depth": pred,
        "reference_depth": ref,
        "prediction_camera_xyz": pred_points,
        "reference_camera_xyz": ref_points,
        "prediction_anchor_xyz": anchored(pred_points, predicted_first, prediction["pose"], 1.0),
        "reference_anchor_xyz": anchored(ref_points, reference_first, reference_pose, 0.001),
    }
    info = {
        "model_grid_pixels": len(grid_ids),
        "original_pixel_ids_before_reference_validity": len(np.unique(grid_ids)),
        "duplicate_original_ids_not_counted_again": len(grid_ids) - len(np.unique(grid_ids)),
        "reference_foreground_pixels": int(mask.sum()),
        "reference_valid_foreground_pixels": int(ref_valid.sum()),
        "own_reference_domain_count": len(ids),
        "own_reference_domain_ids_sha256": digest(ids.tobytes()),
        "own_fit_reference_count": int(fit.sum()),
        "own_eval_reference_count": int((~fit).sum()),
        "own_eval_prediction_valid_count": int((~fit & valid).sum()),
        "declared_invalid_representatives": int((~declared).sum()),
        "nonfinite_or_nonpositive_depth_representatives": int((declared & ~valid).sum()),
        "sampling_fraction_of_reference_valid_foreground": len(ids) / int(ref_valid.sum())
        if ref_valid.any()
        else None,
        "anchor_xyz_available": True,
    }
    return samples, info


def metric_stats(rows, positions, scale):
    count = len(positions)
    if not count:
        return {"status": "unavailable", "reason": "no_valid_evaluation_samples", "count": 0}
    truth = rows["reference_depth"][positions]
    error = scale * rows["prediction_depth"][positions] - truth
    absolute = np.abs(error)
    relative = absolute / truth
    rmse = math.sqrt(float(error @ error) / count)
    result = {
        "status": "evaluated",
        "count": count,
        "depth_mae": float(np.sum(absolute) / count),
        "depth_rmse": rmse,
        "depth_absrel_mean": float(np.sum(relative) / count),
        "depth_absrel_p90": float(np.quantile(relative, 0.9)),
        "depth_nrmse_by_median_reference_z": rmse / float(np.quantile(truth, 0.5)),
    }
    for frame in ("camera", "anchor"):
        delta = (
            scale * rows[f"prediction_{frame}_xyz"][positions]
            - rows[f"reference_{frame}_xyz"][positions]
        )
        squared = np.einsum("ij,ij->i", delta, delta)
        distance = np.sqrt(squared)
        result.update(
            {
                f"{frame}_xyz_mae": float(np.sum(distance) / count),
                f"{frame}_xyz_rmse": math.sqrt(float(np.sum(squared) / count)),
                f"{frame}_xyz_p90": float(np.quantile(distance, 0.9)),
            }
        )
    return result


def metric_aggregate(samples, selections, scale):
    individual = [
        metric_stats(rows, select, scale) for rows, select in zip(samples, selections, strict=True)
    ]
    pooled = {
        key: np.concatenate(
            [rows[key][select] for rows, select in zip(samples, selections, strict=True)]
        )
        for key in samples[0]
    }
    pooled_metrics = metric_stats(pooled, np.arange(len(pooled["original_pixel_ids"])), scale)
    available = [item for item in individual if item["status"] == "evaluated"]
    macro = {"views_with_samples": len(available), "total_views": len(samples)}
    if available:
        for key in sorted(set(available[0]) - {"status", "count"}):
            values = [item[key] for item in available]
            macro[key] = (
                math.fsum(values) / len(values) if all(v is not None for v in values) else None
            )
    return {
        "status": "evaluated",
        "per_view": individual,
        "pooled": pooled_metrics,
        "equal_view_macro": macro,
    }


def recompute_statistics(samples, image_ids, block, minimum):
    """Independent paired joins, frozen fit domain, one scale and heldout statistics."""
    shared, medians = [], {name: [] for name in CONDITIONS}
    selected = {name: {domain: [] for domain in DOMAINS} for name in CONDITIONS}
    for index, image_id in enumerate(image_ids):
        a, b = samples["full_frame"][index], samples["mask_roi"][index]
        ids = np.intersect1d(a["original_pixel_ids"], b["original_pixel_ids"], assume_unique=True)
        positions = {
            name: np.searchsorted(samples[name][index]["original_pixel_ids"], ids)
            for name in CONDITIONS
        }
        ia, ib = positions["full_frame"], positions["mask_roi"]
        require(
            np.array_equal(a["fit_partition"][ia], b["fit_partition"][ib]), "paired split mismatch"
        )
        require(
            np.array_equal(a["reference_depth"][ia], b["reference_depth"][ib]),
            "paired reference mismatch",
        )
        fitting_blocks = a["fit_partition"][ia]
        joint = a["prediction_valid"][ia] & b["prediction_valid"][ib]
        fitting, evaluation = joint & fitting_blocks, joint & ~fitting_blocks
        row = {
            "image_id": image_id,
            "shared_reference_count": len(ids),
            "shared_reference_ids_sha256": digest(ids.astype("<i8").tobytes()),
            "shared_fit_reference_count": int(fitting_blocks.sum()),
            "shared_eval_reference_count": int((~fitting_blocks).sum()),
            "joint_valid_fit_count": int(fitting.sum()),
            "joint_valid_eval_count": int(evaluation.sum()),
            "fit_ids_sha256": digest(ids[fitting].astype("<i8").tobytes()),
            "evaluation_ids_sha256": digest(ids[evaluation].astype("<i8").tobytes()),
            "fit_support_sufficient": int(fitting.sum()) >= minimum,
        }
        require(not np.intersect1d(ids[fitting], ids[evaluation]).size, "fit/evaluation ID overlap")
        for name in CONDITIONS:
            values, pos = samples[name][index], positions[name]
            fit_pos = pos[fitting]
            logs = np.log(values["reference_depth"][fit_pos]) - np.log(
                values["prediction_depth"][fit_pos]
            )
            medians[name].append(float(np.quantile(logs, 0.5)) if len(logs) else None)
            own = ~values["fit_partition"] & values["prediction_valid"]
            shared_valid = ~fitting_blocks & values["prediction_valid"][pos]
            selected[name]["own_domain"].append(np.where(own)[0])
            selected[name]["shared_domain"].append(pos[shared_valid])
            selected[name]["joint_valid_shared_domain"].append(pos[evaluation])
            row[f"{name}_valid_eval_count"] = int(shared_valid.sum())
            row[f"{name}_shared_eval_coverage"] = (
                int(shared_valid.sum()) / int((~fitting_blocks).sum())
                if (~fitting_blocks).any()
                else None
            )
        shared.append(row)
    fitting_ok = all(row["fit_support_sufficient"] for row in shared)
    conditions = {}
    for name in CONDITIONS:
        scale = math.exp(float(np.quantile(medians[name], 0.5))) if fitting_ok else None
        alignment = {
            "status": "fitted" if fitting_ok else "unavailable",
            "reason": None if fitting_ok else "insufficient_joint_fit_support_in_a_view",
            "scale": scale,
            "scale_units": "dimensionless",
            "per_view_median_log_ratios": medians[name],
            "predictions_or_mesh_modified": False,
            "physical_scale_verified": False,
        }
        result = {"evaluation_only_alignment": alignment, "native": {}, "scale_aligned": {}}
        for label, multiplier in (("native", 1.0), ("scale_aligned", scale)):
            for domain in DOMAINS:
                result[label][domain] = (
                    metric_aggregate(samples[name], selected[name][domain], multiplier)
                    if multiplier is not None
                    else {
                        "status": "unavailable",
                        "reason": "insufficient_joint_fit_support_in_a_view",
                    }
                )
        conditions[name] = result
    return shared, conditions


def audit_reference(root, prepared, data, protocol, case):
    original = root / "original"
    refs = read_json(original, "references.json")
    require(
        refs["schema_version"] == "printforge-navi-references-v1"
        and refs["evaluation_only"] is True
        and refs["native_metric_reference_available"] is True
        and refs["physical_scale_certified"] is False,
        "unsupported reference contract",
    )
    same(refs["protocol_sha256"], case["source_protocol_sha256"], "reference source pin")
    source = prepared["source_protocol"]["dataset"]
    same(refs["unit_evidence"], source["unit_evidence"], "physical unit source evidence")
    require(
        source["meters_per_native_unit"] == 0.001 and source["depth_native_units"] == "millimetres",
        "this audit supports the frozen NAVI millimetre reference only",
    )
    encoding = refs["depth_encoding"]
    for key, expected in {
        "storage_dtype": "uint16",
        "inverse_depth_scale_factor": 10,
        "max_uint16": 65535,
        "native_units": "millimetres",
        "meters_per_native_unit": 0.001,
        "zero_is_invalid": True,
        "depth_quantity": "camera_z",
    }.items():
        same(encoding[key], expected, "reference depth encoding")
    annotations = LEGACY.read_json_bytes(
        bound_file(original, refs["annotation_source"]).read_bytes()
    )
    index = {row["filename"]: row for row in annotations}
    members = {row["path"]: row for row in source["scene_members"]}
    same(
        refs["annotation_source"]["sha256"],
        members[source["scene_prefix"] + "annotations.json"]["sha256"],
        "original annotation source bytes",
    )
    poses, cameras = [], []
    for info, row in zip(refs["views"], prepared["source_rows"], strict=True):
        annotation = index[info["source_filename"]]
        same(info["image_id"], row["view"]["image_id"], "reference image order")
        same(info["source_quaternion_wxyz"], annotation["camera"]["q"], "reference raw quaternion")
        same(
            info["source_translation_native"],
            annotation["camera"]["t"],
            "reference raw translation",
        )
        same(info["image_size_hw"], annotation["image_size"], "reference annotated dimensions")
        camera_from_object = quaternion_pose(annotation)
        require(
            np.allclose(
                info["camera_from_object_native"], camera_from_object, rtol=RTOL, atol=ATOL
            ),
            "independent quaternion transform differs",
        )
        poses.append(np.linalg.inv(camera_from_object))
        h, w = annotation["image_size"]
        f = annotation["camera"]["focal_length"]
        k = np.array([[f, 0.0, w // 2], [0.0, f, h // 2], [0.0, 0.0, 1.0]])
        require(
            np.array_equal(k, row["k"]) and np.array_equal(k, camera(info["intrinsics"])),
            "independent NAVI calibration differs",
        )
        cameras.append(k)
        for key in ("image", "mask"):
            bound_file(original, info[key])
            same(
                {k: info[key][k] for k in ("path", "size_bytes", "sha256")},
                {k: row["view"][key][k] for k in ("path", "size_bytes", "sha256")},
                "reference input identity",
            )
        filename = info["source_filename"]
        for key, source_name in (
            ("image", "images/" + filename),
            ("depth", "depth/" + filename.replace(".jpg", ".png")),
        ):
            member = members[source["scene_prefix"] + source_name]
            same(info[key]["sha256"], member["sha256"], "frozen NAVI member SHA")
            same(info[key]["size_bytes"], member["size_bytes"], "frozen NAVI member size")
    report = read_json(root, "reference_evaluation.json")
    require(
        report["schema_version"] == "printforge-paired-object-reference-v1"
        and report["status"] == "evaluated",
        "reference evaluation incomplete",
    )
    image_ids = [row["view"]["image_id"] for row in prepared["source_rows"]]
    same(report["view_order"], image_ids, "evaluation image order")
    for key, value in {
        "error_length_unit": "meter",
        "reference_unit": "millimeter",
        "meters_per_reference_unit": 0.001,
        "predictions_modified": False,
        "physical_scale_certified": False,
        "printability_verified": False,
        "reference_unit_evidence": protocol["evaluation"]["navi_unit_evidence"],
    }.items():
        same(report[key], value, "evaluation unit or boundary claim")
    block, minimum = (
        protocol["evaluation"]["fit_block_size_px"],
        protocol["evaluation"]["minimum_joint_fit_samples_per_view"],
    )
    same(report["protocol"]["block_size_px"], block, "predeclared fit block")
    same(
        report["protocol"]["minimum_joint_fit_samples_per_view"], minimum, "predeclared fit support"
    )
    require(
        report["protocol"]["number_of_fitted_parameters_per_condition"] == 1
        and report["protocol"]["pointmap_consumed"] is False,
        "reference metric degrees of freedom differ",
    )
    samples, identities = {name: [] for name in CONDITIONS}, {name: [] for name in CONDITIONS}
    for i, (ref, row) in enumerate(zip(refs["views"], prepared["source_rows"], strict=True)):
        encoded, _ = image_pixels(bound_file(original, ref["depth"]), kind="depth")
        depth = native_depth(encoded)
        for name in CONDITIONS:
            current, info = reference_samples(
                data[name][i],
                depth,
                row["mask"],
                cameras[i],
                poses[i],
                poses[0],
                data[name][0]["pose"],
                i,
                block,
            )
            close(report["conditions"][name]["domains"][i], info, "independent reference domain")
            samples[name].append(current)
            identities[name].append(
                {
                    "image_id": ref["image_id"],
                    "chain_sha256": data[name][i]["chain"]["chain_sha256"],
                    "source_image_sha256": ref["image"]["sha256"],
                    "source_mask_sha256": ref["mask"]["sha256"],
                    "reference_depth_sha256": ref["depth"]["sha256"],
                    "prediction_length_unit": "meter",
                }
            )
    rebuilt = {
        f"view_{i}_{name}_{key}": values
        for name in CONDITIONS
        for i, rows in enumerate(samples[name])
        for key, values in rows.items()
    }
    shapes = {key: array.shape for key, array in rebuilt.items()} | {"metadata_json": ()}
    artifact = report["sample_artifact"]
    same(artifact["file"], "reference_samples.npz", "reference sample artifact name")
    same(
        {k: artifact[k] for k in ("sha256", "size_bytes")},
        identity(safe_file(root, "reference_samples.npz")),
        "reference sample artifact bytes",
    )
    retained = LEGACY.read_npz(safe_file(root, "reference_samples.npz"), shapes)
    metadata = LEGACY.read_json_bytes(str(retained.pop("metadata_json").item()).encode())
    same(
        metadata,
        {
            "schema_version": "printforge-paired-object-reference-v1-samples",
            "view_order": image_ids,
            "conditions": list(CONDITIONS),
            "reference_unit": "millimeter",
            "metric_conversion_available": True,
            "reference_values_in_artifact_unit": "meter",
            "prediction_values_in_artifact_unit": "meter",
            "meters_per_reference_unit": 0.001,
            "unit_evidence": protocol["evaluation"]["navi_unit_evidence"],
            "identities": identities,
            "block_size_px": block,
            "min_fit_per_view": minimum,
        },
        "sample metadata",
    )
    require(
        set(report["sample_array_identities"]) == set(rebuilt), "sample identity inventory differs"
    )
    scalars = 0
    for key, expected in rebuilt.items():
        actual = retained[key]
        require(
            actual.dtype == expected.dtype and actual.shape == expected.shape,
            f"sample dtype/shape: {key}",
        )
        same(
            report["sample_array_identities"][key],
            {
                "dtype": actual.dtype.str,
                "shape": list(actual.shape),
                "sha256": digest(np.ascontiguousarray(actual).tobytes()),
            },
            f"sample bytes {key}",
        )
        equal = (
            np.allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True)
            if expected.dtype.kind == "f"
            else np.array_equal(actual, expected)
        )
        require(equal, f"independent source/prediction sample reconstruction: {key}")
        scalars += expected.size
    shared, computed = recompute_statistics(samples, image_ids, block, minimum)
    close(report["shared_domains"], shared, "independent shared-domain join")
    for name in CONDITIONS:
        require(
            report["conditions"][name]["native_metric_available"] is True
            and report["conditions"][name]["native_metric_unavailable_reason"] is None,
            "native metric availability differs",
        )
        for key, value in computed[name].items():
            close(
                report["conditions"][name][key],
                value,
                f"independent reference statistics {name}.{key}",
            )
    return {
        "status": "passed",
        "reference_manifest_sha256": file_digest(safe_file(original, "references.json")),
        "sample_scalar_values_recomputed": int(scalars),
        "sample_arrays_recomputed": len(rebuilt),
        "fit_eval_original_ids_disjoint": True,
        "shared_reference_domains": shared,
        "numeric_tolerance": {"relative": RTOL, "absolute": ATOL},
        "native_and_scale_aligned_statistics_recomputed": True,
        "scan_alignment_uncertainty_measured": False,
        "physical_scale_certified": False,
    }


def audit_case(case_dir, *, expected_protocol_sha256, expected_case_id=None):
    root = LEGACY.root_directory(case_dir)
    protocol_path = safe_file(root, "protocol.json")
    same(
        file_digest(protocol_path),
        LEGACY.sha(expected_protocol_sha256),
        "externally pinned protocol",
    )
    protocol = read_json(root, "protocol.json")
    require(
        protocol["schema_version"] == "printforge-paired-object-study-v1"
        and protocol["status"] == "frozen_before_model_inference",
        "study protocol is not frozen",
    )
    same(protocol["conditions"], list(CONDITIONS), "paired condition order")
    case_summary = read_json(root, "case_summary.json")
    require(
        case_summary["schema_version"] == "printforge-paired-object-case-v1"
        and case_summary["status"] in ("completed", "failed"),
        "case summary is not a completed or failed terminal record",
    )
    case_id = case_summary["case_id"]
    require(
        case_id in protocol["cases"] and (expected_case_id is None or expected_case_id == case_id),
        "case identity differs",
    )
    same(case_summary["protocol_sha256"], expected_protocol_sha256, "case protocol identity")
    require(case_summary["default_policy_promoted"] is False, "study must not promote a default")
    case = protocol["cases"][case_id]
    prepared = audit_preparation(root, protocol, case)
    same(
        case_summary["preparation_plan"],
        identity(safe_file(root, "preparation_plan.json")),
        "case preparation plan bytes",
    )
    source = read_json(root, "source_provenance.json")
    same(
        case_summary["source_provenance"],
        identity(safe_file(root, "source_provenance.json")),
        "source provenance bytes",
    )
    require(source["git_status_porcelain"] == "", "inference source was not clean")
    declared_sha = source["github"]["GITHUB_SHA"]
    require(declared_sha is None or declared_sha == source["git_head"],
            "declared GitHub source differs from the recorded checkout")
    numerical_paths = {
        ROOT / "scripts/research/phase30/run_object_study.py",
        ROOT / "src/printforge/__main__.py",
    }
    numerical_paths.update(
        path for path in (ROOT / "src/printforge").rglob("*")
        if path.is_file() and path.suffix in (".py", ".json")
    )
    research_paths = {
        path for path in (ROOT / "scripts/research/phase31").glob("*")
        if path.is_file() and path.suffix in (".py", ".html")
    }
    for key, paths in (("source_files", numerical_paths), ("phase31_files", research_paths)):
        same(sorted(source[key]), sorted(p.relative_to(ROOT).as_posix() for p in paths),
             "complete execution source inventory")
    # Verify the numerical source snapshot against this auditor's checkout. This
    # binds review to recorded bytes, without importing any production functions.
    for inventory in ("source_files", "phase31_files"):
        for relative, expected in source[inventory].items():
            same(identity(safe_file(ROOT, relative)), expected, f"execution source {relative}")
    conditions, data = {}, {}
    for name in CONDITIONS:
        record = case_summary["conditions"][name]
        same(record["summary_file"], f"{name}/summary.json", "condition summary path")
        same(
            record["summary_identity"],
            identity(safe_file(root, record["summary_file"])),
            "condition summary bytes",
        )
        same(
            record["status"],
            read_json(root, record["summary_file"])["status"],
            "case and condition status consistency",
        )
        result, values = audit_condition(root, name, prepared, protocol, case)
        conditions[name], data[name] = result, values
    complete = all(data[name] is not None for name in CONDITIONS)
    same(case_summary["status"], "completed" if complete else "failed", "case execution status")
    if complete and case["dataset"] == "navi":
        declaration = case_summary["reference_evaluation"]
        same(declaration["status"], "evaluated", "case reference evaluation status")
        same(
            {k: declaration[k] for k in ("sha256", "size_bytes")},
            identity(safe_file(root, "reference_evaluation.json")),
            "case evaluation bytes",
        )
        reference = audit_reference(root, prepared, data, protocol, case)
    else:
        reason = (
            "condition_execution_failed"
            if not complete
            else "no_independent_reference_depth_or_physical_scale_for_this_case"
        )
        same(
            case_summary["reference_evaluation"],
            {"status": "unavailable", "reason": reason},
            "unavailable reference evidence",
        )
        reference = {"status": "unavailable", "reason": reason}
    same(file_digest(protocol_path), expected_protocol_sha256, "stable frozen protocol")
    return {
        "schema_version": SCHEMA,
        "status": "passed" if complete else "passed_with_unavailable_condition",
        "correctness_passed": True,
        "case_id": case_id,
        "protocol_sha256": expected_protocol_sha256,
        "prepared_plan_sha256": prepared["plan"]["plan_sha256"],
        "conditions": conditions,
        "reference_evaluation": reference,
        "auditor_sha256": file_digest(Path(__file__)),
        "legacy_independent_auditor_sha256": file_digest(Path(LEGACY.__file__)),
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "Pillow": pillow_version,
            "torch_loaded": "torch" in sys.modules,
        },
        "verification_scope": {
            "crop_rgb_mask_and_K": "independent original pixel crop and calibration translation",
            "nearest_pixel_mapping": (
                "independent pinned known-K fixed_size OpenCV reciprocal-scale nearest formula"
            ),
            "normalized_rgb_tensor": (
                "producer exact-match trace retained, not independently recomputed"
            ),
            "reference": (
                "original uint16 depth, q/t, K and unit pins; "
                "independent NumPy sample/metric reconstruction"
            ),
            "mesh": (
                "independent topology and ordered triangle coordinates; no surface-accuracy claim"
            ),
            "support": (
                "independent retained-cell and boundary-midpoint incidence; "
                "not independent-view counts"
            ),
            "tsdf_integration_recomputed": False,
            "model_inference_recomputed": False,
            "source_archive_complete_bytes_rechecked": False,
        },
        "physical_scale_certified": False,
        "printability_verified": False,
        "default_policy_promoted": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--expected-protocol-sha256", required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = audit_case(
            args.case_dir,
            expected_protocol_sha256=args.expected_protocol_sha256,
            expected_case_id=args.case_id,
        )
    except Exception as exc:
        report = {
            "schema_version": SCHEMA,
            "status": "failed",
            "correctness_passed": False,
            "case_id": args.case_id,
            "case_directory": str(args.case_dir),
            "expected_protocol_sha256": args.expected_protocol_sha256,
            "auditor_sha256": file_digest(Path(__file__)),
            "audited_at_utc": datetime.now(timezone.utc).isoformat(),
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
        LEGACY.write_fresh(args.output, report)
        print(canonical(report).decode(), file=sys.stderr)
        return 1
    LEGACY.write_fresh(args.output, report)
    print(
        canonical(
            {"status": report["status"], "case_id": report["case_id"], "output": str(args.output)}
        ).decode()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
