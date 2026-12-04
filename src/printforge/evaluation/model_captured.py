"""One fixed real-model condition with captured 3D diagnostics and retained bundles."""
from __future__ import annotations

import gc
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from printforge.evaluation.captured_protocol import (
    captured_case,
    captured_protocol,
    captured_protocol_sha256,
)
from printforge.evaluation.model_ablation import (
    _aligned_sensor_view,
    _bundle_digest,
    _camera_from_manifest,
    _camera_matrix,
)
from printforge.evaluation.model_smoke import (
    _fuse_predictions,
    _projective_residual,
    _write_prediction_bundle,
)
from printforge.evaluation.visibility_benchmark import _provenance
from printforge.foundation_models.pinned_runtime import model_lock, prepare_model_runtime


def _evaluate_captured(cache, scene_id, paths, batch, case, output):
    import numpy as np

    from printforge.datasets.tum_scenes import load_scene_batch
    from printforge.evaluation.captured_geometry import (
        camera_points_from_world,
        paired_point_diagnostics,
        reference_camera_points,
    )
    from printforge.evaluation.model_diagnostics import (
        aggregate_depth_diagnostics,
        depth_bias_diagnostics,
        intrinsics_diagnostics,
        relative_pose_diagnostics,
    )

    # Reference depth and mocap pose are decoded only after RGB(+K) inference.
    sensor = load_scene_batch(
        cache, scene_id, frame_indices=tuple(case["frame_indices"]), stride=1, download=False,
    )
    views, arrays, refs, preds, masks = [], {}, [], [], []
    for i, (path, reference, prediction) in enumerate(
        zip(paths, sensor.views, batch.views, strict=True)
    ):
        aligned, pixel_ids, reference_k, audit = _aligned_sensor_view(
            path, reference, prediction, known_intrinsics=case["known_intrinsics"],
        )
        ref_points = reference_camera_points(aligned, pixel_ids, reference.intrinsics)
        pred_points = camera_points_from_world(prediction.pointmap, prediction.world_from_camera)
        mask = np.asarray(prediction.valid_mask, dtype=bool)
        arrays[f"view_{i}_reference_depth"] = aligned
        arrays[f"view_{i}_raw_pixel_ids"] = pixel_ids
        arrays[f"view_{i}_reference_camera_points"] = ref_points
        arrays[f"view_{i}_reference_world_from_camera"] = np.asarray(
            reference.world_from_camera, dtype=np.float64,
        )
        refs.append(ref_points)
        preds.append(pred_points)
        masks.append(mask)
        if case["known_intrinsics"]:
            processed = np.asarray(batch.metadata["processed_input_intrinsics"][i])
            if not np.array_equal(processed.astype(np.float32), _camera_matrix(reference_k)):
                raise ValueError("reference calibration differs from model input calibration")
        valid_z = mask & np.isfinite(pred_points).all(axis=-1)
        residual = np.abs(pred_points[..., 2] - np.asarray(prediction.depth))[valid_z]
        views.append({
            "frame_index": case["frame_indices"][i], "image_id": prediction.image_id,
            "sensor_image_id": reference.image_id, "preprocessing_audit": audit,
            "depth": depth_bias_diagnostics(aligned, prediction.depth, mask),
            "camera_points": paired_point_diagnostics(ref_points, pred_points, mask),
            "camera_z_consistency": {
                "valid_pixels": int(residual.size),
                "max_absolute_m": float(residual.max()) if residual.size else None,
                "meaning": "learned world pointmap inverse pose Z minus predicted camera depth",
            },
            "intrinsics": intrinsics_diagnostics(reference_k, prediction.intrinsics),
        })
    np.savez_compressed(output / "evaluation.npz", **arrays)
    return {
        "views": views,
        "native_anchor_depth": aggregate_depth_diagnostics([v["depth"] for v in views[:2]]),
        "native_all_view_depth": aggregate_depth_diagnostics([v["depth"] for v in views]),
        "native_anchor_camera_points": paired_point_diagnostics(
            np.concatenate(refs[:2]), np.concatenate(preds[:2]), np.concatenate(masks[:2]),
        ),
        "native_all_view_camera_points": paired_point_diagnostics(
            np.concatenate(refs), np.concatenate(preds), np.concatenate(masks),
        ),
        "relative_pose": relative_pose_diagnostics(
            [v.world_from_camera for v in sensor.views],
            [v.world_from_camera for v in batch.views],
        ),
        "sensor_provenance": dict(sensor.metadata),
        "reference_3d_definition": "original source pixel centres and original calibrated K",
        "predicted_3d_definition": "actual learned world pointmap inverse predicted camera pose",
        "pose_reference_timestamp": "sensor depth timestamps; RGB differences retained in manifest",
    }


def run_captured_case(
    output: Path, cache: Path, *, scene_id: str, case_id: str,
    source_dir: Path, torch_home: Path, hf_home: Path,
) -> dict:
    """Run one immutable CPU condition; every condition uses a fresh process."""
    from printforge.datasets.tum_scenes import prepare_scene_fixture, scene_manifest

    case, protocol = captured_case(case_id), captured_protocol()
    if scene_id not in protocol["scenes"]:
        raise ValueError(f"unknown fixed captured scene: {scene_id}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    lock = model_lock()
    report = {
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": captured_protocol_sha256(), "protocol": protocol, "case": case,
        "scene_id": scene_id,
        "status": "started", "passed": False, "model_inference_executed": False,
        "provenance": _provenance(),
        "limitations": [
            "Three fixed public captured scenes; training overlap unknown; no held-out claim.",
            "Known intrinsics are a conditioning input; output calibration remains predicted.",
            "Sensor depth and mocap poses are never supplied to the model.",
            "Depth is unaligned camera-Z in metres; physical scale is not certified.",
            "Reference 3D uses original pixel rays; prediction uses actual learned pointmaps.",
            "Observed-point nearest-neighbour recall is not full-object completeness.",
            "Shared prediction masks can omit difficult pixels; individual coverage is retained.",
            "Topology and fan splitting do not establish geometric accuracy or printability.",
        ],
    }

    def checkpoint(stage):
        report["stage"] = stage
        report["elapsed_seconds"] = perf_counter() - started
        (output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        print(f"Captured {scene_id}/{case_id}: {stage}", flush=True)

    try:
        checkpoint("preparing_public_rgb")
        fixture = prepare_scene_fixture(cache, scene_id)
        paths = tuple(fixture.rgb_paths[i] for i in case["frame_indices"])
        report["dataset_manifest"] = scene_manifest(scene_id)
        checkpoint("preparing_pinned_runtime")
        report["runtime"] = prepare_model_runtime(source_dir, torch_home, hf_home)
        import torch

        from printforge.foundation_models.mapanything_adapter import MapAnythingAdapter

        torch.hub.set_dir(str(Path(torch_home).resolve() / "hub"))
        torch.manual_seed(protocol["random_seed"])
        torch.set_num_threads(min(os.cpu_count() or 1, protocol["maximum_intraop_threads"]))
        torch.set_num_interop_threads(protocol["interop_threads"])
        report["torch_threads"] = torch.get_num_threads()
        report["random_seed"] = protocol["random_seed"]
        checkpoint("loading_model")
        load_started = perf_counter()
        adapter = MapAnythingAdapter(
            device="cpu", local_files_only=True, cache_dir=Path(hf_home).resolve() / "hub",
        )
        import dinov2

        expected_encoder = (
            Path(torch_home).resolve() / "hub" / lock["encoder_source"]["hub_cache_name"]
        )
        if Path(dinov2.__file__).resolve().parents[1] != expected_encoder:
            raise ValueError("imported DINOv2 does not come from the audited checkout")
        report["runtime"]["encoder_import_verified"] = True
        report["model_load_seconds"] = perf_counter() - load_started
        report["model_parameter_count"] = sum(p.numel() for p in adapter.model.parameters())
        config = {"resize_mode": case["resize_mode"]}
        if case["size_wh"] is not None:
            config["size"] = tuple(case["size_wh"])
        camera = _camera_from_manifest(fixture.manifest)
        camera_inputs = tuple(camera for _ in paths) if case["known_intrinsics"] else None
        checkpoint("running_model_inference")
        inference_started = perf_counter()
        batch = adapter.predict(paths, config=config, camera_intrinsics=camera_inputs)
        report["inference_seconds"] = perf_counter() - inference_started
        report["model_inference_executed"] = True
        report["model_metadata"] = dict(batch.metadata)
        if any([v.width, v.height] != case["expected_output_wh"] for v in batch.views):
            raise ValueError("fixed condition returned an unexpected output resolution")
        report["output_views"] = [{
            "image_id": v.image_id, "width": v.width, "height": v.height,
            "intrinsics": asdict(v.intrinsics), "world_from_camera": v.world_from_camera,
            "projective_approximation": _projective_residual(v),
        } for v in batch.views]
        del adapter
        gc.collect()
        checkpoint("saving_predictions_and_comparing_sensor")
        _write_prediction_bundle(batch, output / "predictions.npz")
        report["evaluation"] = _evaluate_captured(
            cache, scene_id, paths, batch, case, output,
        )
        report["bundles"] = [
            _bundle_digest(output / name) for name in ("predictions.npz", "evaluation.npz")
        ]
        checkpoint("fusing_model_predictions")
        report["reconstruction"] = _fuse_predictions(batch, output, protocol["fusion"])
        report["gates"] = {
            "actual_model_inference": report["model_inference_executed"],
            "expected_view_count": len(batch.views) == len(case["frame_indices"]),
            "every_view_has_sensor_pairs": all(
                v["depth"]["paired_valid_pixels"] > 0 for v in report["evaluation"]["views"]
            ),
            "every_view_has_camera_point_pairs": all(
                v["camera_points"]["paired_valid_pixels"] > 0
                for v in report["evaluation"]["views"]
            ),
            "preprocessing_equivalence": all(
                v["preprocessing_audit"]["rgb_only_and_known_k_pixels_identical"]
                for v in report["evaluation"]["views"]
            ),
            "nonempty_fused_surface": report["reconstruction"]["raw_topology"]["face_count"] > 0,
        }
        report["passed"] = all(report["gates"].values())
        report["status"] = "completed" if report["passed"] else "failed_integration_gate"
        import resource

        report["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        checkpoint("finished")
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        checkpoint("failed")
        raise
