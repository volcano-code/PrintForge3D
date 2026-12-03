"""One isolated real-model condition of the fixed Phase 2.3 experiment."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from printforge.evaluation.ablation_protocol import (
    ablation_case,
    ablation_protocol,
    protocol_sha256,
)
from printforge.evaluation.model_smoke import (
    _fuse_predictions,
    _projective_residual,
    _write_prediction_bundle,
)
from printforge.evaluation.visibility_benchmark import _provenance
from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.foundation_models.pinned_runtime import model_lock, prepare_model_runtime


def _camera_from_manifest(manifest):
    camera = manifest["camera"]
    return CameraIntrinsics(**{name: camera[name] for name in (
        "fx", "fy", "cx", "cy", "width", "height",
    )})


def _camera_matrix(camera):
    import numpy as np

    # Match the known-intrinsics adapter's raw input dtype exactly.
    return np.array([
        [camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1],
    ], dtype=np.float32)


def _aligned_sensor_view(path, reference, prediction, *, known_intrinsics):
    """Trace original sensor pixel IDs alongside depth through actual preprocessing.

    Recovering pixel indices from K alone is insufficient: upstream uses an
    integer image size but a nominal uniform intrinsic scale. Exact nearest
    resampling here is the same operation applied to sensor depth.
    """
    import numpy as np
    from mapanything.utils.cropping import crop_resize_if_necessary
    from PIL import Image

    resolution = (prediction.width, prediction.height)
    depth = np.asarray(reference.depth, dtype=np.float64)
    raw_ids = np.arange(depth.size, dtype=np.float64).reshape(depth.shape)
    with Image.open(path) as opened:
        original = opened.convert("RGB")
        rgb, rgb_depth, rgb_extra = crop_resize_if_necessary(
            original, resolution=resolution, depthmap=depth,
            additional_quantities=[raw_ids],
        )
        calibrated, calibrated_depth, matrix, calibrated_extra = crop_resize_if_necessary(
            original, resolution=resolution, depthmap=depth,
            intrinsics=_camera_matrix(reference.intrinsics), additional_quantities=[raw_ids],
        )
    # This assertion is specific to the fixed TUM fixture and these two sizes.
    # Upstream RGB/K crops can differ for arbitrary images with odd crop margins.
    identical = (
        np.array_equal(np.asarray(rgb), np.asarray(calibrated))
        and np.array_equal(rgb_depth, calibrated_depth)
        and np.array_equal(rgb_extra[0], calibrated_extra[0])
    )
    if not identical:
        raise ValueError("fixed fixture RGB-only and calibrated preprocessing must agree")
    aligned_depth = calibrated_depth if known_intrinsics else rgb_depth
    sampled_ids = calibrated_extra[0] if known_intrinsics else rgb_extra[0]
    if (sampled_ids.shape != (prediction.height, prediction.width)
            or not np.all(np.isfinite(sampled_ids))
            or not np.all(sampled_ids == np.floor(sampled_ids))):
        raise ValueError("preprocessing did not preserve integer source pixel identities")
    sampled_ids = sampled_ids.astype(np.int64)
    if (np.unique(sampled_ids).size != sampled_ids.size or sampled_ids.min() < 0
            or sampled_ids.max() >= depth.size):
        raise ValueError("fixed downsampled pixel map must be injective and in bounds")
    if not np.array_equal(aligned_depth, depth.reshape(-1)[sampled_ids]):
        raise ValueError("aligned reference depth does not match its raw pixel IDs")
    k = CameraIntrinsics(
        float(matrix[0, 0]), float(matrix[1, 1]),
        float(matrix[0, 2]), float(matrix[1, 2]), *resolution,
    )
    return aligned_depth, sampled_ids, k, {
        "rgb_only_and_known_k_pixels_identical": identical,
        "raw_pixel_ids_sha256": hashlib.sha256(sampled_ids.astype("<i8").tobytes()).hexdigest(),
        "source_pixel_count": depth.size,
        "sampled_pixel_count": sampled_ids.size,
        "source_sampling": "pinned crop_resize_if_necessary; exact INTER_NEAREST ID trace",
        "reference_intrinsics": asdict(k),
    }


def _evaluate_predictions(cache, paths, batch, case, output):
    import numpy as np

    from printforge.datasets import load_tum_batch
    from printforge.evaluation.model_diagnostics import (
        aggregate_depth_diagnostics,
        depth_bias_diagnostics,
        intrinsics_diagnostics,
        relative_pose_diagnostics,
    )

    # No sensor depth or mocap pose is decoded before model inference returns.
    sensor = load_tum_batch(
        cache, frame_indices=tuple(case["frame_indices"]), stride=1, download=False,
    )
    views, evaluation_arrays = [], {}
    for i, (path, reference, prediction) in enumerate(
        zip(paths, sensor.views, batch.views, strict=True)
    ):
        aligned, pixel_ids, reference_k, audit = _aligned_sensor_view(
            path, reference, prediction, known_intrinsics=case["known_intrinsics"],
        )
        evaluation_arrays[f"view_{i}_reference_depth"] = aligned
        evaluation_arrays[f"view_{i}_raw_pixel_ids"] = pixel_ids
        if case["known_intrinsics"]:
            processed = np.asarray(batch.metadata["processed_input_intrinsics"][i])
            expected = _camera_matrix(reference_k)
            if not np.array_equal(processed.astype(np.float32), expected):
                raise ValueError(
                    "reference calibration differs from actual model input calibration"
                )
        views.append({
            "frame_index": case["frame_indices"][i], "image_id": prediction.image_id,
            "sensor_image_id": reference.image_id,
            "preprocessing_audit": audit,
            "depth": depth_bias_diagnostics(aligned, prediction.depth, prediction.valid_mask),
            "intrinsics": intrinsics_diagnostics(reference_k, prediction.intrinsics),
        })
    np.savez_compressed(output / "evaluation.npz", **evaluation_arrays)
    return {
        "views": views,
        "native_anchor_depth": aggregate_depth_diagnostics([v["depth"] for v in views[:2]]),
        "native_all_view_depth": aggregate_depth_diagnostics([v["depth"] for v in views]),
        "relative_pose": relative_pose_diagnostics(
            [v.world_from_camera for v in sensor.views],
            [v.world_from_camera for v in batch.views],
        ),
        "sensor_provenance": dict(sensor.metadata),
        "pose_reference_timestamp": "sensor depth timestamps; RGB differences retained in manifest",
    }


def _bundle_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def run_mapanything_ablation(
    output: Path, cache: Path, *, case_id: str,
    source_dir: Path, torch_home: Path, hf_home: Path,
) -> dict:
    """Run one immutable CPU condition; every condition uses a fresh process."""
    from printforge.datasets import prepare_tum_fixture, tum_manifest

    case, protocol = ablation_case(case_id), ablation_protocol()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    lock = model_lock()
    report = {
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": protocol_sha256(), "protocol": protocol, "case": case,
        "status": "started", "passed": False, "model_inference_executed": False,
        "provenance": _provenance(),
        "limitations": [
            "One captured sequence; training overlap unknown; not held-out generalization.",
            "Known intrinsics are a conditioning input; output calibration remains predicted.",
            "Sensor depth and mocap poses are never supplied to the model.",
            "Depth is unaligned camera-Z in metres; physical scale is not certified.",
            "Native sampling grids differ; cross-case comparison requires exact raw-pixel IDs.",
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
        print(f"Ablation {case_id}: {stage}", flush=True)

    try:
        checkpoint("preparing_public_rgb")
        fixture = prepare_tum_fixture(cache)
        paths = tuple(fixture.rgb_paths[i] for i in case["frame_indices"])
        report["dataset_manifest"] = tum_manifest()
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
        report["evaluation"] = _evaluate_predictions(cache, paths, batch, case, output)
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
