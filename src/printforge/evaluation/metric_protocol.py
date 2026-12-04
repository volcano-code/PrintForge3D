"""Fixed Phase 2.5 metric constraints, with explicit reference-derived inputs."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

from printforge.evaluation.captured_protocol import (
    SCENE_IDS,
    captured_case,
    captured_protocol,
    captured_protocol_sha256,
)

METRIC_PROTOCOL_VERSION = "mapanything-metric-constraints-v1"
BASE_CASE_IDS = ("known_k_518_2v", "known_k_518_4v")
NATIVE_CASE_IDS = (
    "pose_geometry_only_518_2v", "pose_geometry_only_518_4v",
    "pose_metric_518_2v", "pose_metric_518_4v",
)
MEASUREMENT_SOURCE = "tum_mocap_rgb_time_simulated_measurement"


def native_case(case_id: str) -> dict:
    if case_id not in NATIVE_CASE_IDS:
        raise ValueError(f"unknown fixed metric constraint case: {case_id}")
    count = 2 if case_id.endswith("2v") else 4
    base = captured_case(f"known_k_518_{count}v")
    return dict(
        base, case_id=case_id, base_case_id=base["case_id"],
        constraint_mode="pose_metric" if case_id.startswith("pose_metric")
        else "pose_geometry_only",
        input_modalities=["rgb", "intrinsics", "camera_poses"],
        pose_frame_indices=[0, 1],
        pose_scale_is_metric=case_id.startswith("pose_metric"),
    )


def metric_scenarios() -> list[dict]:
    result = []
    for mode in ("raw", "baseline", "pose_geometry_only", "pose_metric"):
        for count in (2, 4):
            result.append({
                "scenario_id": f"{mode}_518_{count}v", "mode": mode,
                "view_count": count,
                "source_case_id": (f"known_k_518_{count}v" if mode in {"raw", "baseline"}
                                   else f"{mode}_518_{count}v"),
                "pose_input_frame_indices": [0, 1] if mode.startswith("pose_") else [],
                "baseline_calibration_frame_indices": [0, 1] if mode == "baseline" else [],
                "reference_derived_input": mode != "raw",
            })
    return result


def metric_protocol() -> dict:
    captured = captured_protocol()
    return deepcopy({
        "protocol_version": METRIC_PROTOCOL_VERSION,
        "scenes": list(SCENE_IDS),
        "captured_protocol_sha256": captured_protocol_sha256(),
        "base_case_ids": list(BASE_CASE_IDS),
        "cases": [native_case(case_id) for case_id in NATIVE_CASE_IDS],
        "scenarios": metric_scenarios(),
        "random_seed": captured["random_seed"], "device": "cpu", "use_amp": False,
        "maximum_intraop_threads": captured["maximum_intraop_threads"],
        "interop_threads": captured["interop_threads"],
        "reference_max_depth_m": captured["reference_max_depth_m"],
        "input_constraint": {
            "measurement_source": MEASUREMENT_SOURCE,
            "source_kind": "reference-derived simulated external measurement",
            "physical_deployment_validation": False,
            "pose_frames": [0, 1], "timestamp_kind": "rgb",
            "pose_convention": "OpenCV camera-to-world, metres",
            "pose_association": "linear translation and shortest-path quaternion SLERP",
            "max_pose_bracket_seconds": 0.05,
            "native_geometry_control": (
                "identical input pose values; is_metric_scale=False disables pose-scale encoding"
            ),
            "native_metric_treatment": (
                "identical input pose values; is_metric_scale=True enables pose-scale encoding"
            ),
            "native_output_pose": "learned soft conditioning, no replacement with input poses",
            "depth_or_pointmap_inputs": False,
            "sensor_reference_pose_timestamp_kind": "depth",
            "timestamp_difference": "RGB-time priors and depth-time references remain distinct",
        },
        "baseline_calibration": {
            "frames": [0, 1], "minimum_predicted_baseline_m": 1e-6,
            "factor": "supplied RGB-time baseline length / predicted baseline length",
            "transform": "scale all depths, world points and translations about camera 0",
            "unchanged": ["rotations", "intrinsics", "confidence", "valid_mask", "image_ids"],
            "reference_depth_or_xyz_fit": False,
            "rotation_or_translation_direction_fit": False,
            "clipping": False,
            "sensitivity_measurement_multipliers": [0.95, 1.0, 1.05],
            "sensitivity_metrics": ["depth_mae_m", "camera_xyz_mean_m"],
        },
        "comparison": {
            "anchor_frames": [0, 1],
            "anchor_mask": (
                "common original sensor IDs and valid predictions across all 8 scenarios"
            ),
            "secondary_frames": [2, 3],
            "secondary_mask": (
                "common original sensor IDs and validity across all 4 four-view modes"
            ),
            "secondary_pose_origin": 0,
            "secondary_meaning": "not supplied pose hints; not held-out training data",
            "reference_cloud": "all sensor-valid lattice samples, including missing predictions",
            "registration": "own original camera 0 origin; no fitted rotation or translation",
            "raw_scale_alignment": "none",
            "baseline_scale_alignment": "one declared supplied length only",
            "native_scale_alignment": "none after inference",
            "anchor_baseline_accuracy": "constraint-pair diagnostic, not independent acceptance",
            "independent_motion": "four-view output cameras 2/3 relative to original camera 0",
            "aggregation": "equal scene macro means, all three scenes and scenarios required",
            "quality_threshold": None,
            "input_budget": (
                "baseline mode adds one length; native modes also add relative rotation "
                "and direction"
            ),
        },
        "observed_surface": captured["observed_surface"],
        "fusion": captured["fusion"],
        "selection_changed_from_phase24": False,
        "result_driven_case_selection": False,
    })


def metric_protocol_sha256() -> str:
    encoded = json.dumps(metric_protocol(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
