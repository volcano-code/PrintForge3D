"""Isolated real-model inference with declared, reference-derived pose inputs."""
from __future__ import annotations

import gc
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from printforge.evaluation.metric_protocol import (
    metric_protocol,
    metric_protocol_sha256,
    native_case,
)
from printforge.evaluation.model_ablation import _bundle_digest, _camera_from_manifest
from printforge.evaluation.model_captured import _evaluate_captured
from printforge.evaluation.model_smoke import (
    _fuse_predictions,
    _projective_residual,
    _write_prediction_bundle,
)
from printforge.evaluation.visibility_benchmark import _provenance
from printforge.foundation_models.pinned_runtime import model_lock, prepare_model_runtime


def run_metric_case(
    output: Path, cache: Path, *, scene_id: str, case_id: str,
    source_dir: Path, torch_home: Path, hf_home: Path,
) -> dict:
    """Run a fixed K+pose arm; sensor depth is decoded only after inference.

    First-pair RGB-time mocap poses are simulated external measurements. The
    4-view arms receive no poses for frames 2/3. All model outputs stay raw;
    the separately reported baseline operation is computed by the summary.
    """
    from printforge.datasets.tum_scenes import prepare_scene_fixture, scene_manifest
    from printforge.evaluation.metric_inputs import load_metric_pose_inputs

    case, protocol = native_case(case_id), metric_protocol()
    if scene_id not in protocol["scenes"]:
        raise ValueError(f"unknown fixed metric scene: {scene_id}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    lock = model_lock()
    report = {
        "protocol_version": protocol["protocol_version"], "protocol": protocol,
        "protocol_sha256": metric_protocol_sha256(), "case": case, "scene_id": scene_id,
        "status": "started", "passed": False, "model_inference_executed": False,
        "provenance": _provenance(),
        "limitations": [
            "Pose inputs are reference-derived simulated external measurements, not RGB-only.",
            "First-pair poses use RGB timestamps; sensor references use depth timestamps.",
            "All input poses are soft conditions; output poses and K remain predictions.",
            "The two native arms differ only in the explicit pose metric-scale flag.",
            "No sensor depth or pointmap is supplied to inference.",
            "Frames 2/3 lack pose hints; this does not certify a held-out training split.",
            "Observed point correspondence is not full-object or fused-mesh accuracy.",
            "Physical scale, closed surfaces and printability remain unverified.",
        ],
    }

    def checkpoint(stage):
        report["stage"] = stage
        report["elapsed_seconds"] = perf_counter() - started
        (output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        print(f"Metric {scene_id}/{case_id}: {stage}", flush=True)

    try:
        checkpoint("preparing_public_rgb_and_declared_pose_metadata")
        fixture = prepare_scene_fixture(cache, scene_id)
        paths = tuple(fixture.rgb_paths[i] for i in case["frame_indices"])
        report["dataset_manifest"] = scene_manifest(scene_id)
        poses, inputs = load_metric_pose_inputs(
            cache, scene_id, frame_indices=tuple(case["frame_indices"]), download=False,
        )
        if ([i for i, pose in enumerate(poses) if pose is not None] != [0, 1]
                or len(poses) != len(paths)):
            raise ValueError("native experiment requires exactly first-pair pose inputs")
        report["metric_inputs"] = inputs
        (output / "metric_inputs.json").write_text(
            json.dumps(inputs, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        shutil.copyfile(fixture.root / "groundtruth.txt", output / "groundtruth.txt")
        report["input_bundles"] = [
            _bundle_digest(output / name) for name in ("metric_inputs.json", "groundtruth.txt")
        ]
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
        camera = _camera_from_manifest(fixture.manifest)
        checkpoint("running_model_with_first_pair_pose_inputs")
        inference_started = perf_counter()
        batch = adapter.predict(
            paths, config={"resize_mode": case["resize_mode"]},
            camera_intrinsics=tuple(camera for _ in paths), camera_poses=poses,
            pose_scale_is_metric=case["pose_scale_is_metric"],
        )
        report["inference_seconds"] = perf_counter() - inference_started
        report["model_inference_executed"] = True
        report["model_metadata"] = dict(batch.metadata)
        if any([v.width, v.height] != case["expected_output_wh"] for v in batch.views):
            raise ValueError("fixed metric condition returned an unexpected output resolution")
        report["output_views"] = [{
            "image_id": v.image_id, "width": v.width, "height": v.height,
            "intrinsics": asdict(v.intrinsics), "world_from_camera": v.world_from_camera,
            "projective_approximation": _projective_residual(v),
        } for v in batch.views]
        del adapter
        gc.collect()
        checkpoint("saving_raw_predictions_then_decoding_sensor_reference")
        _write_prediction_bundle(batch, output / "predictions.npz")
        report["evaluation"] = _evaluate_captured(cache, scene_id, paths, batch, case, output)
        report["evaluation"]["pose_input_reference_separation"] = {
            "input_timestamp": "rgb", "evaluation_timestamp": "depth",
            "input_view_indices": [0, 1],
            "pose_free_view_indices": [i for i in range(len(paths)) if i not in (0, 1)],
            "sensor_depth_decoded_after_inference": True,
        }
        report["bundles"] = [
            _bundle_digest(output / name) for name in ("predictions.npz", "evaluation.npz")
        ]
        checkpoint("fusing_raw_model_predictions")
        report["reconstruction"] = _fuse_predictions(batch, output, protocol["fusion"])
        pose_metadata = batch.metadata.get("pose_conditioning", {})
        report["gates"] = {
            "actual_model_inference": report["model_inference_executed"],
            "expected_view_count": len(batch.views) == len(case["frame_indices"]),
            "first_pair_only_conditioned": (
                tuple(pose_metadata.get("supplied_view_indices", ())) == (0, 1)
            ),
            "explicit_metric_flag": (
                pose_metadata.get("pose_scale_is_metric") is case["pose_scale_is_metric"]
            ),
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
        }
        # Empty/poor geometry is retained. The new stage tests constraints and
        # does not impose an unannounced quality or fused-face acceptance gate.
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
