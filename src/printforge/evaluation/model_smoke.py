"""Bounded real RGB inference and sensor diagnostics; not a quality benchmark.

The public sensor depth/poses are loaded only after RGB-only prediction. Model
metric scale is never fitted to the sensor or marked independently verified.
"""
from __future__ import annotations

import gc
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

from printforge.evaluation.visibility_benchmark import _provenance, _save_mesh
from printforge.foundation_models.pinned_runtime import model_lock, prepare_model_runtime
from printforge.fusion import VoxelGrid, WeightedTSDF
from printforge.mesh import analyze_triangle_mesh, extract_surface, split_vertex_fans, write_obj


def depth_diagnostics(reference, prediction, prediction_mask=None, *, max_reference_m=5.0):
    """Unaligned camera-Z errors, explicitly retaining missing prediction coverage.

    Reference zero/invalid/out-of-range pixels are unavailable. Positive finite
    predictions above the reference range remain errors, not discarded samples.
    """
    if not math.isfinite(max_reference_m) or max_reference_m <= 0:
        raise ValueError("max_reference_m must be finite and positive")
    if len(reference) != len(prediction) or not len(reference):
        raise ValueError("reference/prediction heights must match and be nonempty")
    if prediction_mask is not None and len(prediction_mask) != len(reference):
        raise ValueError("prediction mask height must match")
    errors, relative, ratios = [], [], []
    reference_count = 0
    width = len(reference[0])
    for v, (ref_row, pred_row) in enumerate(zip(reference, prediction, strict=True)):
        if len(ref_row) != width or len(pred_row) != width or not width:
            raise ValueError("reference/prediction widths must match and be nonempty")
        if prediction_mask is not None and len(prediction_mask[v]) != width:
            raise ValueError("prediction mask width must match")
        for u, (ref, pred) in enumerate(zip(ref_row, pred_row, strict=True)):
            ref, pred = float(ref), float(pred)
            if not math.isfinite(ref) or not 0 < ref <= max_reference_m:
                continue
            reference_count += 1
            valid = prediction_mask is None or bool(prediction_mask[v][u])
            if not valid or not math.isfinite(pred) or pred <= 0:
                continue
            errors.append(abs(pred - ref))
            relative.append(abs(pred - ref) / ref)
            ratios.append(pred / ref)
    count = len(errors)
    return {
        "reference_valid_pixels": reference_count,
        "paired_valid_pixels": count,
        "prediction_coverage": count / reference_count if reference_count else 0.0,
        "mae_m": sum(errors) / count if count else None,
        "rmse_m": math.sqrt(sum(x * x for x in errors) / count) if count else None,
        "abs_rel": sum(relative) / count if count else None,
        "median_predicted_over_sensor_depth": median(ratios) if count else None,
        "fraction_within_ratio_1p25": (
            sum(1 / 1.25 < ratio < 1.25 for ratio in ratios) / count if count else None
        ),
        "scale_alignment": "none",
        "reference_is_noisy_sensor_depth": True,
        "reference_max_depth_m": max_reference_m,
    }


def _projective_residual(view):
    """Diagnose approximating learned rays by recovered pinhole intrinsics."""
    k, pose = view.intrinsics, view.world_from_camera
    errors = []
    for v in range(view.height):
        for u in range(view.width):
            z = float(view.depth[v][u])
            if not view.valid_mask[v][u] or not math.isfinite(z) or z <= 0:
                continue
            camera = ((u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z)
            world = tuple(sum(pose[r][c] * camera[c] for c in range(3)) + pose[r][3]
                          for r in range(3))
            point = tuple(float(x) for x in view.pointmap[v][u])
            if not all(math.isfinite(x) for x in point):
                raise ValueError("valid model pointmap has nonfinite coordinates")
            errors.append(math.dist(world, point))
    return {
        "valid_pixels": len(errors),
        "rmse_m": math.sqrt(sum(x * x for x in errors) / len(errors)) if errors else None,
        "median_m": median(errors) if errors else None,
        "meaning": "pinhole depth/pose backprojection versus model learned-ray world pointmap",
        "is_ground_truth_error": False,
    }


def _write_prediction_bundle(batch, path):
    import numpy as np

    values = {}
    for i, view in enumerate(batch.views):
        for key in ("depth", "confidence", "pointmap", "world_from_camera"):
            values[f"view_{i}_{key}"] = np.asarray(getattr(view, key), dtype=np.float32)
        values[f"view_{i}_valid_mask"] = np.asarray(view.valid_mask, dtype=bool)
        k = view.intrinsics
        values[f"view_{i}_intrinsics"] = np.array(
            [[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]], dtype=np.float64,
        )
    np.savez_compressed(path, **values)


def _sensor_comparison(cache, rgb_paths, batch):
    import numpy as np
    from mapanything.utils.cropping import crop_resize_if_necessary
    from PIL import Image

    from printforge.datasets import load_tum_batch

    sensor = load_tum_batch(cache, frame_indices=(0, 1), stride=1, download=False)
    results = []
    for path, reference, prediction in zip(rgb_paths, sensor.views, batch.views, strict=True):
        with Image.open(path) as original:
            # Same pinned function and RGB-only centered crop as load_images.
            _, aligned_depth = crop_resize_if_necessary(
                original.convert("RGB"), resolution=(prediction.width, prediction.height),
                depthmap=np.asarray(reference.depth, dtype=np.float64),
            )
        results.append({
            "image_id": prediction.image_id,
            "sensor_image_id": reference.image_id,
            "pixel_alignment": "pinned upstream RGB resize/crop; depth nearest neighbor",
            **depth_diagnostics(aligned_depth, prediction.depth, prediction.valid_mask),
        })
    return {"views": results, "sensor_provenance": dict(sensor.metadata)}


def _fuse_predictions(batch, output, protocol):
    from printforge.foundation_models.fusion_bridge import integrate_reconstruction_batch

    volume = WeightedTSDF(
        protocol["truncation_m"], grid=VoxelGrid(protocol["voxel_size_m"]),
    )
    fusion = integrate_reconstruction_batch(
        volume, batch, method="uniform", stride=protocol["fusion_stride"],
        max_depth_m=protocol["max_depth_m"], max_voxels=protocol["max_voxels_per_view"],
    )
    mesh = extract_surface(volume)
    topology = asdict(analyze_triangle_mesh(mesh.vertices, mesh.faces, area_epsilon=0.0))
    result = {
        "fusion": asdict(fusion), "raw_topology": topology,
        "raw_mesh": _save_mesh(mesh, output, "model_raw"),
    }
    try:
        derived = split_vertex_fans(mesh)
        path = write_obj(derived.mesh, output / "model_vertex_fans.obj")
        result["vertex_fan_split"] = {
            "file": path.name, "report": asdict(derived.report),
            "geometry_or_holes_repaired": False,
        }
    except ValueError as exc:
        result["vertex_fan_split"] = {"status": "unsupported", "reason": str(exc)}
    return result


def run_mapanything_smoke(
    output: Path, cache: Path, *, source_dir: Path, torch_home: Path, hf_home: Path,
) -> dict:
    """Execute actual pinned weights on two fixed public RGB images on CPU."""
    from printforge.datasets import prepare_tum_fixture, tum_manifest

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    lock = model_lock()
    report = {
        "protocol_version": "mapanything-real-rgb-cpu-smoke-v1",
        "status": "started", "passed": False,
        "model_inference_executed": False,
        "protocol": lock["experiment"], "provenance": _provenance(),
        "limitations": [
            "Two fixed frames from one real sequence; not a held-out multi-scene benchmark.",
            "Training overlap is unknown; the public sequence may occur in upstream training.",
            "Low-resolution CPU smoke does not establish recommended-resolution/GPU performance.",
            "Sensor depth is a noisy reference, not a watertight ground-truth surface.",
            "Predicted physical scale is not independently certified; no scale fitting is applied.",
            "Open meshes and vertex-fan splitting do not establish printability.",
        ],
    }

    def checkpoint(stage):
        report["stage"] = stage
        report["elapsed_seconds"] = perf_counter() - started
        (output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        print(f"Model smoke stage: {stage}", flush=True)

    try:
        checkpoint("preparing_public_rgb")
        fixture = prepare_tum_fixture(cache)
        rgb_paths = fixture.rgb_paths[:lock["experiment"]["view_count"]]
        report["dataset_manifest"] = tum_manifest()
        checkpoint("preparing_pinned_runtime")
        report["runtime"] = prepare_model_runtime(source_dir, torch_home, hf_home)
        import torch

        from printforge.foundation_models.mapanything_adapter import MapAnythingAdapter

        torch.hub.set_dir(str(Path(torch_home).resolve() / "hub"))
        torch.manual_seed(0)
        torch.set_num_threads(min(os.cpu_count() or 1, 4))
        torch.set_num_interop_threads(1)
        report["torch_threads"] = torch.get_num_threads()
        report["random_seed"] = 0
        checkpoint("loading_model")
        load_started = perf_counter()
        adapter = MapAnythingAdapter(
            device="cpu", local_files_only=True, cache_dir=Path(hf_home).resolve() / "hub",
        )
        import dinov2

        encoder_source = (
            Path(torch_home).resolve() / "hub" / lock["encoder_source"]["hub_cache_name"]
        )
        if Path(dinov2.__file__).resolve().parents[1] != encoder_source:
            raise ValueError("imported DINOv2 does not come from the audited checkout")
        report["runtime"]["encoder_import_verified"] = True
        report["model_load_seconds"] = perf_counter() - load_started
        report["model_parameter_count"] = sum(p.numel() for p in adapter.model.parameters())
        checkpoint("running_rgb_only_inference")
        inference_started = perf_counter()
        batch = adapter.predict(rgb_paths, config={
            "resize_mode": "fixed_size", "size": tuple(lock["experiment"]["size_wh"]),
        })
        report["inference_seconds"] = perf_counter() - inference_started
        report["model_inference_executed"] = True
        report["model_metadata"] = dict(batch.metadata)
        report["output_views"] = [{
            "image_id": v.image_id, "width": v.width, "height": v.height,
            "intrinsics": asdict(v.intrinsics), "world_from_camera": v.world_from_camera,
            "projective_approximation": _projective_residual(v),
        } for v in batch.views]
        del adapter
        gc.collect()
        checkpoint("saving_predictions_and_comparing_sensor")
        _write_prediction_bundle(batch, output / "predictions.npz")
        report["sensor_depth_comparison"] = _sensor_comparison(cache, rgb_paths, batch)
        checkpoint("fusing_model_predictions")
        report["reconstruction"] = _fuse_predictions(batch, output, lock["experiment"])
        # These are integration gates, not a model-quality threshold or a license
        # to ignore missing/poor predictions in the retained sensor diagnostics.
        report["gates"] = {
            "actual_model_inference": report["model_inference_executed"],
            "two_output_views": len(batch.views) == 2,
            "every_view_has_sensor_pairs": all(
                v["paired_valid_pixels"] > 0 for v in report["sensor_depth_comparison"]["views"]
            ),
            "nonempty_fused_surface": report["reconstruction"]["raw_topology"]["face_count"] > 0,
        }
        report["passed"] = all(report["gates"].values())
        report["status"] = "completed" if report["passed"] else "failed_integration_gate"
        # Linux ru_maxrss is KiB, and covers the process high-water mark including
        # loading, forward inference and subsequent CPU fusion, not GPU VRAM.
        import resource

        report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        checkpoint("finished")
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        checkpoint("failed")
        raise
