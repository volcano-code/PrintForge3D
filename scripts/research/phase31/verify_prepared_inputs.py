"""Replay actual upstream preprocessing on all frozen paired inputs, without a model.

The retained ROI and model-grid choices are read-only. Integer nearest samples
are checked against a separate arithmetic formula; continuous camera transforms
are checked separately. Counts describe input support, not reconstruction quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from mapanything.utils import image as upstream
from PIL import Image
from PIL import __version__ as pillow_version

from printforge.foundation_models.mapanything_adapter import _calibrated_inputs
from printforge.foundation_models.pixel_mapping import (
    MAPANYTHING_PREPROCESSING_SOURCE_SHA256,
    record_mapanything_pixel_mappings,
)
from printforge.object_pipeline.contracts import load_object_job
from printforge.object_pipeline.roi import (
    compose_original_pixel_mappings,
    validate_sampling_record,
)

ROOT = Path(__file__).resolve().parents[3]
CONDITIONS = ("full_frame", "mask_roi")


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode()


def identity(path):
    raw = path.read_bytes()
    return {"size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key: " + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError("nonfinite JSON value: " + value)

    return json.loads(path.read_text(), object_pairs_hook=pairs, parse_constant=constant)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def matrix(camera):
    require(camera is not None, "the fixed study requires supplied intrinsics")
    return np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])


def actual_preprocess(job, options):
    job.verify_inputs()
    paths = tuple(view.image.path for view in job.views)
    cameras = tuple(view.intrinsics for view in job.views)
    require(all(camera is not None for camera in cameras), "missing prepared camera")
    inputs = _calibrated_inputs(paths, cameras)
    try:
        actual = upstream.preprocess_inputs(inputs, **options)
    finally:
        for item in inputs:
            item["img"].close()
    mappings = record_mapanything_pixel_mappings(
        paths, actual, input_sha256=tuple(view.image.sha256 for view in job.views),
        preprocessing=options, camera_intrinsics=cameras,
        preprocessing_function="preprocess_inputs",
    )
    job.verify_inputs()
    return actual, mappings


def verify_view(original, prepared, sampled, actual, mapping, chain, target):
    width, height = prepared.image.width, prepared.image.height
    out_w, out_h = target
    require(tuple(actual["img"].shape) == (1, 3, out_h, out_w), "actual grid differs")
    require(actual["idx"] == sampled["source_index"] == chain["source_index"],
            "actual input order differs")
    left, top, right, bottom = sampled["crop_bounds_xyxy"]
    require((right - left, bottom - top) == (width, height), "prepared crop dimensions differ")
    # Independent arithmetic for OpenCV's INTER_NEAREST path: resize with an
    # explicit dsize computes output/input in double, takes its reciprocal and
    # floors the product. An exact integer ratio can differ by one on boundary
    # pixels. Calibrated centre-crop uses ties-to-even rounding separately.
    scale = max(out_w / width, out_h / height) + 1e-8
    resized_w, resized_h = int(width * scale), int(height * scale)
    crop_x, crop_y = round((resized_w - out_w) / 2), round((resized_h - out_h) / 2)
    output_x = np.arange(out_w, dtype=np.int64) + crop_x
    output_y = np.arange(out_h, dtype=np.int64) + crop_y
    xs = np.floor(output_x * (1.0 / (resized_w / width))).astype(np.int64) + left
    ys = np.floor(output_y * (1.0 / (resized_h / height))).astype(np.int64) + top
    rational_x = output_x * width // resized_w + left
    rational_y = output_y * height // resized_h + top
    np.testing.assert_array_equal(chain["source_x"], xs)
    np.testing.assert_array_equal(chain["source_y"], ys)
    raw_ids = ys[:, None] * original.image.width + xs[None, :]
    require(hashlib.sha256(raw_ids.astype("<i8").tobytes()).hexdigest()
            == chain["raw_pixel_ids_sha256"], "chained original IDs digest differs")
    normalized_rgb_sha = hashlib.sha256(
        actual["img"].numpy().astype("<f4").tobytes(),
    ).hexdigest()
    require(normalized_rgb_sha == mapping["verification"]["normalized_rgb_sha256"],
            "normalized RGB trace differs")
    original_k = matrix(original.intrinsics)
    prepared_k = original_k.copy()
    prepared_k[:2, 2] -= [left, top]
    np.testing.assert_array_equal(matrix(prepared.intrinsics), prepared_k)
    np.testing.assert_array_equal(chain["prepared_intrinsics"], prepared_k)
    processed_k = actual["intrinsics"].numpy()[0]
    np.testing.assert_array_equal(chain["processed_intrinsics"], processed_k)
    residual_x, residual_y = (width * scale - resized_w) / 2, (height * scale - resized_h) / 2
    affine = np.array([
        [scale, 0, (0.5 - left) * scale - 0.5 - residual_x - crop_x],
        [0, scale, (0.5 - top) * scale - 0.5 - residual_y - crop_y], [0, 0, 1],
    ])
    expected_k = affine @ original_k
    np.testing.assert_allclose(processed_k, expected_k, rtol=2e-7, atol=1e-4)
    ray_errors = []
    for axis, length in ((0, out_w), (1, out_h)):
        pixels = np.arange(length, dtype=np.float64)
        from_processed = (pixels - processed_k[axis, 2]) / processed_k[axis, axis]
        continuous_original = (pixels - affine[axis, 2]) / scale
        from_original = (continuous_original - original_k[axis, 2]) / original_k[axis, axis]
        np.testing.assert_allclose(from_processed, from_original, rtol=2e-6, atol=1e-6)
        ray_errors.append(float(np.max(np.abs(from_processed - from_original))))
    with Image.open(original.mask.path) as opened:
        original_mask = np.asarray(opened) > 0
    with Image.open(prepared.mask.path) as opened:
        prepared_mask = np.asarray(opened) > 0
    mapped = original_mask[np.ix_(ys, xs)]
    np.testing.assert_array_equal(mapped, prepared_mask[np.ix_(
        mapping["source_y"], mapping["source_x"],
    )])
    require(int(original_mask.sum()) == int(prepared_mask.sum())
            == sampled["foreground_pixels_original"], "integer crop lost mask support")
    return {
        "image_id": original.image_id, "source_index": chain["source_index"],
        "original_size_wh": [original.image.width, original.image.height],
        "prepared_size_wh": [width, height], "output_size_wh": list(target),
        "original_rgb_sha256": original.image.sha256,
        "original_mask_sha256": original.mask.sha256,
        "prepared_rgb_sha256": prepared.image.sha256,
        "prepared_mask_sha256": prepared.mask.sha256,
        "crop_bounds_xyxy": sampled["crop_bounds_xyxy"],
        "crop_decision": sampled["decision"],
        "used_full_frame_fallback": sampled["used_full_frame_fallback"],
        "upstream_resized_size_wh": [resized_w, resized_h],
        "upstream_crop_origin_xy": [crop_x, crop_y],
        "original_intrinsics": original_k.tolist(), "prepared_intrinsics": prepared_k.tolist(),
        "actual_processed_intrinsics": processed_k.tolist(),
        "maximum_K_absolute_difference": float(np.max(np.abs(processed_k - expected_k))),
        "maximum_continuous_ray_difference_xy": ray_errors,
        "integer_axis_formula_exact_equal": True, "continuous_K_and_rays_consistent": True,
        "opencv_vs_exact_rational_axis_difference_counts_xy": [
            int(np.count_nonzero(xs != rational_x)), int(np.count_nonzero(ys != rational_y)),
        ],
        "mapped_mask_exact_equal_from_original_and_prepared": True,
        "source_x_sha256": hashlib.sha256(xs.astype("<i8").tobytes()).hexdigest(),
        "source_y_sha256": hashlib.sha256(ys.astype("<i8").tobytes()).hexdigest(),
        "original_pixel_ids_sha256": chain["raw_pixel_ids_sha256"],
        "normalized_rgb_sha256": normalized_rgb_sha, "mapping_sha256": mapping["mapping_sha256"],
        "chain_sha256": chain["chain_sha256"],
        "model_grid_pixels": out_w * out_h,
        "original_foreground_pixels": int(original_mask.sum()),
        "mapped_foreground_pixels": int(mapped.sum()),
        "unique_original_pixel_ids": int(np.unique(xs).size * np.unique(ys).size),
        "unique_mapped_foreground_ids": int(original_mask[np.ix_(
            np.unique(ys), np.unique(xs),
        )].sum()),
    }


def verify_case(root, case_id, protocol, result):
    case = protocol["cases"][case_id]
    plan_path = root / "preparation_plan.json"
    plan = read_json(plan_path)
    unsigned_plan = {key: value for key, value in plan.items() if key != "plan_sha256"}
    require(plan["plan_sha256"] == case["prepared_plan_sha256"]
            == hashlib.sha256(canonical(unsigned_plan)).hexdigest(), "input plan digest differs")
    source_protocol = (ROOT / case["source_protocol_path"]).resolve(strict=True)
    require(source_protocol.is_relative_to(ROOT)
            and identity(source_protocol)["sha256"] == case["source_protocol_sha256"]
            == plan["source_protocol_sha256"], "source protocol identity differs")
    source = load_object_job(root / "original/job.json")
    require(canonical(plan["source_job"]) == canonical(source.to_dict()),
            "original plan job differs")
    require(len(source.views) == 8 and source.mode == "rgb_only" and source.scale is None,
            "the fixed case must contain eight RGB/K views without a scale constraint")
    if "reference_manifest" in plan:
        require(plan["reference_manifest"] == identity(root / "original/references.json"),
                "reference manifest changed")
    target = tuple(case["model_output_size_wh"])
    require(list(target) == plan["model_output_size_wh"], "planned model grid differs")
    options = {"resolution_set": protocol["model"]["resolution"],
               "norm_type": protocol["model"]["norm_type"], "patch_size": 14,
               "resize_mode": "fixed_size", "size": list(target)}
    result.update(preparation_plan=identity(plan_path), plan_sha256=plan["plan_sha256"],
                  original_job_fingerprint=source.fingerprint, output_size_wh=list(target),
                  preprocessing_options=options, conditions={})
    for condition in CONDITIONS:
        inputs = root / condition / "inputs"
        job = load_object_job(inputs / "job.json")
        sampling = read_json(inputs / "sampling.json")
        validate_sampling_record(source, job, sampling)
        require(sampling["condition"] == condition
                and sampling["model_output_size_wh"] == list(target)
                and sampling["crop_policy"]["padding_fraction"]
                == protocol["sampling"]["padding_fraction"]
                and sampling["crop_policy"]["min_side"] == protocol["sampling"]["min_side"],
                "prepared sampling choices differ from protocol")
        planned = plan["conditions"][condition]
        require(canonical(planned["job"]) == canonical(job.to_dict())
                and planned["sampling_record_sha256"] == sampling["record_sha256"]
                and planned["sampling_file"] == identity(inputs / "sampling.json"),
                "prepared input plan differs")
        actual, mappings = actual_preprocess(job, options)
        chains = compose_original_pixel_mappings(source, job, sampling, mappings)
        views = [verify_view(*items, target) for items in zip(
            source.views, job.views, sampling["views"], actual, mappings, chains, strict=True,
        )]
        item = {"status": "passed", "job_fingerprint": job.fingerprint,
                "job_manifest_sha256": job.manifest_sha256,
                "sampling_file": identity(inputs / "sampling.json"), "views": views,
                "model_grid_pixels_total": sum(view["model_grid_pixels"] for view in views),
                "mapped_foreground_pixels_total": sum(view["mapped_foreground_pixels"]
                                                       for view in views),
                "unique_mapped_foreground_ids_total": sum(view["unique_mapped_foreground_ids"]
                                                           for view in views)}
        result["conditions"][condition] = item
        if case_id == "toyplane" and condition == "full_frame":
            prior_options = {**options, "resize_mode": "fixed_mapping", "size": None}
            prior, prior_mappings = actual_preprocess(source, prior_options)
            for old, new, old_map, new_map in zip(prior, actual, prior_mappings, mappings,
                                                 strict=True):
                require(torch.equal(old["img"], new["img"])
                        and torch.equal(old["intrinsics"], new["intrinsics"]),
                        "real toyplane input differs from historical fixed_mapping")
                for key in ("source_x", "source_y", "raw_pixel_ids_sha256"):
                    require(old_map[key] == new_map[key], "real toyplane nearest IDs differ")
                require(old_map["verification"]["normalized_rgb_sha256"]
                        == new_map["verification"]["normalized_rgb_sha256"],
                        "real toyplane normalized RGB hash differs")
            item["historical_fixed_mapping_continuity"] = {
                "actual_views_checked": len(prior), "RGB_tensor_exact_equal": True,
                "K_tensor_exact_equal": True, "NN_axes_and_pixel_ids_exact_equal": True,
                "normalized_RGB_hash_exact_equal": True,
                "mapping_record_hash_expected_equal": False,
                "reason": "The options records intentionally identify different resize modes.",
            }
        validate_sampling_record(source, job, sampling)
        print(json.dumps({"case": case_id, "condition": condition, "status": "passed",
                          "views": len(views), "mapped_foreground_pixels":
                          item["mapped_foreground_pixels_total"]}), flush=True)
    counts = [result["conditions"][name]["model_grid_pixels_total"] for name in CONDITIONS]
    require(counts[0] == counts[1] == 8 * target[0] * target[1], "paired tensor budget differs")
    result.update(status="passed", views_checked=16, equal_paired_grid_budget=True,
                  model_grid_pixels_per_condition=counts[0],
                  model_grid_pixels_pair_total=sum(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--case", help="Check only this fixed protocol case; default: all cases")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists() and not args.output.is_symlink(), "use a fresh output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = {
        "schema_version": "printforge-phase31-prepared-transforms-v1", "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "cases": {},
        "model_weights_loaded": False, "model_inference_executed": False,
        "prepared_inputs_modified": False, "script": identity(Path(__file__)),
        "protocol": identity(args.protocol),
        "source": {"git_head": git(ROOT, "rev-parse", "HEAD"),
                   "git_status_porcelain": git(ROOT, "status", "--porcelain"),
                   "roi": identity(ROOT / "src/printforge/object_pipeline/roi.py"),
                   "pixel_mapping": identity(
                       ROOT / "src/printforge/foundation_models/pixel_mapping.py")},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                    "torch": str(torch.__version__), "Pillow": pillow_version,
                    "opencv": cv2.__version__, "torch_cpu_threads": 1},
        "tolerances": {"K_rtol": 2e-7, "K_atol": 1e-4, "ray_rtol": 2e-6, "ray_atol": 1e-6},
        "NN_formula": "floor((output_index + crop_offset) * "
                      "(1.0 / (resized_size / input_size))) + ROI_offset; double arithmetic",
        "NN_source": "OpenCV 4.10.0 modules/imgproc/src/resize.cpp: "
                     "resize dsize scale computation, resizeNN reciprocal, floor in row/column",
        "verification_revision_note": "The first verifier used exact rational integer floor. "
                                      "Its failing report is retained separately; this verifier "
                                      "matches pinned OpenCV floating operations. No input, crop, "
                                      "upstream mapping or numerical protocol was changed.",
        "scope": [
            "Actual pinned upstream preprocess_inputs and its nearest-ID/RGB/K trace, no model",
            "Independent arithmetic check of integer source axes and continuous pinhole transforms",
            "Nearest mask samples and continuous rays are distinct coordinate conventions",
            "Equal grids establish tensor pixel budgets, not equal runtime or input information",
            "Support counts are not model accuracy or independent physical calibration",
            "Checksums bind bytes; they are not signatures or independent source authentication",
        ],
    }
    try:
        torch.set_num_threads(1)
        protocol = read_json(args.protocol)
        require(protocol["schema_version"] == "printforge-paired-object-study-v1"
                and protocol["conditions"] == list(CONDITIONS), "unsupported fixed protocol")
        require(args.case is None or args.case in protocol["cases"],
                "selected case is not part of the fixed protocol")
        selected_cases = list(protocol["cases"]) if args.case is None else [args.case]
        result["selected_cases"] = selected_cases
        upstream_root = Path(upstream.__file__).resolve().parents[2]
        upstream_commit = git(upstream_root, "rev-parse", "HEAD")
        require(upstream_commit == protocol["model"]["source_revision"],
                "upstream revision differs")
        upstream_files = {name: identity(upstream_root / name)
                          for name in MAPANYTHING_PREPROCESSING_SOURCE_SHA256}
        require(all(upstream_files[name]["sha256"] == digest for name, digest
                    in MAPANYTHING_PREPROCESSING_SOURCE_SHA256.items()), "upstream source changed")
        result["upstream"] = {"git_head": upstream_commit, "files": upstream_files}
        for case_id in selected_cases:
            require(Path(case_id).name == case_id and case_id not in (".", ".."), "unsafe case ID")
            item = {"status": "running"}
            result["cases"][case_id] = item
            try:
                verify_case(args.prepared_root / case_id, case_id, protocol, item)
            except Exception as exc:
                item.update(status="failed", error={"type": type(exc).__name__, "message": str(exc),
                                                    "traceback": traceback.format_exc()})
        result["status"] = ("passed" if result["cases"] and all(
            case["status"] == "passed" for case in result["cases"].values()) else "failed")
        result["prepared_views_checked"] = sum(case.get("views_checked", 0)
                                               for case in result["cases"].values())
        require(identity(args.protocol) == result["protocol"],
                "protocol changed during verification")
    except Exception as exc:
        result.update(status="failed", error={"type": type(exc).__name__, "message": str(exc),
                                              "traceback": traceback.format_exc()})
    result.update(elapsed_seconds=time.perf_counter() - started,
                  finished_at_utc=datetime.now(timezone.utc).isoformat())
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "output": str(args.output),
                      "prepared_views_checked": result.get("prepared_views_checked", 0)}))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
