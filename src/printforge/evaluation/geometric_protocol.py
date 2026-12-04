"""Frozen Phase 2.6 image-geometric refinement and residual attribution."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

from printforge.datasets.tum_scenes import SCENE_IDS
from printforge.evaluation.metric_protocol import (
    MEASUREMENT_SOURCE,
    metric_protocol,
    metric_protocol_sha256,
)

GEOMETRIC_PROTOCOL_VERSION = "mapanything-image-geometric-refinement-v1"
FAMILIES = ("baseline", "native_metric")
STAGES = (
    "learned", "pinhole_output_k", "pinhole_input_k", "hard_pair",
    "sparse_pose", "sparse_depth",
)


def geometric_scenarios() -> list[dict]:
    return [{
        "scenario_id": f"{family}_{stage}_518_4v",
        "family": family, "stage": stage, "view_count": 4,
        "source_case_id": ("known_k_518_4v" if family == "baseline"
                           else "pose_metric_518_4v"),
        "pose_input_frame_indices": [0, 1] if (
            family == "native_metric" or stage in {"hard_pair", "sparse_pose", "sparse_depth"}
        ) else [],
        "baseline_calibration_frame_indices": [0, 1] if family == "baseline" else [],
        "reference_derived_input": True,
    } for family in FAMILIES for stage in STAGES]


def geometric_protocol() -> dict:
    previous = metric_protocol()
    return deepcopy({
        "protocol_version": GEOMETRIC_PROTOCOL_VERSION,
        "metric_protocol_sha256": metric_protocol_sha256(),
        "scenes": list(SCENE_IDS), "families": list(FAMILIES), "stages": list(STAGES),
        "scenarios": geometric_scenarios(), "view_count": 4,
        "source_condition_count": 24,
        "selected_source_condition_count": 6,
        "primary_comparison_count": 36, "secondary_comparison_count": 36,
        "device": "cpu", "new_model_inference": False,
        "runtime_versions": {
            "numpy": "2.2.6", "opencv-python-headless": "4.10.0.84", "Pillow": "12.2.0",
        },
        "input_constraint": {
            "measurement_source": MEASUREMENT_SOURCE,
            "source_kind": "reference-derived simulated external measurement",
            "physical_deployment_validation": False,
            "pose_frames": [0, 1], "timestamp_kind": "rgb",
            "sensor_reference_pose_timestamp_kind": "depth",
            "reference_depth_or_xyz_inputs": False,
            "additional_view_reference_pose_inputs": False,
        },
        "sparse_geometry": {
            "image_domain": "original RGB images and original undistorted K",
            "feature_method": "SIFT", "maximum_features": 4000,
            "sift_octave_layers": 3, "sift_contrast_threshold": 0.04,
            "sift_edge_threshold": 10.0, "sift_sigma": 1.6,
            "sift_enable_precise_upscale": True,
            "matching": "reciprocal brute-force L2 two-neighbour ratio",
            "ratio_threshold": 0.75,
            "epipolar_max_error_pixels": 2.0,
            "minimum_triangulation_angle_degrees": 1.0,
            "maximum_reprojection_error_pixels": 2.0,
            "triangulation": "linear DLT; positive depth in both anchor cameras",
            "world_frame": "supplied camera 0",
            "pose_method": "EPNP RANSAC then inlier LM refinement",
            "random_seed": 260071,
            "ransac_iterations": 1000, "ransac_confidence": 0.999,
            "minimum_pose_inliers": 12,
            "refinement_max_iterations": 30, "refinement_epsilon": 1e-8,
            "opencv_threads": 1,
            "pose_failure": "explicit unavailable estimate; retain hard-pair source pose",
            "feature_inputs_shared_between_families": True,
        },
        "depth_calibration": {
            "source": "RGB-triangulated landmarks and supplied/estimated camera poses",
            "estimator": "exp(median(log(triangulated_camera_z / sampled_predicted_camera_z)))",
            "minimum_support": 12,
            "minimum_axis_span_fraction": 0.1,
            "pixel_mapping": "processed K @ inverse(original K), homogeneous pixels",
            "sampling": "bilinear predicted depth; all four corners valid and positive",
            "scope": "one positive scalar per view; fixed camera poses; no offset",
            "reference_depth_or_xyz_fit": False,
            "silent_clamping": False,
            "failure": "explicit unchanged depth with factor 1; retain scene and view",
            "calibration_support_is_independent_acceptance": False,
        },
        "representation": {
            "learned": "family source: baseline-scaled raw-K or original native-metric output",
            "pinhole_output_k": "retained camera-Z and predicted K/poses; fusion representation",
            "pinhole_input_k": "retained camera-Z and supplied processed K; predicted poses",
            "hard_pair": "input K; exact first pair; remaining poses keep predicted camera0 frame",
            "sparse_pose": "hard pair plus image-derived additional-view poses where available",
            "sparse_depth": "sparse pose plus independently logged per-view landmark scales",
            "projective_depth": "camera-Z; pinhole rays are not unit-normalized",
            "source_arrays_preserved": True,
            "invalid_mask_and_confidence_preserved": True,
            "physical_scale_verified": False,
        },
        "comparison": {
            "anchor_frames": [0, 1], "secondary_frames": [2, 3], "origin_frame_index": 0,
            "domain": "shared original sensor IDs and validity across all 12 scenarios",
            "reference_cloud": "all sensor-valid lattice samples in the common ID domain",
            "secondary_meaning": "RGB inputs with no externally supplied pose; not unseen images",
            "calibration_vs_evaluation": (
                "dense reference depth/XYZ and later reference poses are evaluation-only; "
                "first-pair poses/length are reference-derived simulated inputs"
            ),
            "registration": "own camera 0 origin; no reference-fitted alignment",
            "aggregation": "equal scene means; every fixed scene and fallback retained",
            "quality_threshold": None,
            "two_view_scope": "retained Phase 2.5 jobs; new study fixes four views for propagation",
        },
        "residual_attribution": {
            "camera": "orthogonal along-reference-ray and transverse squared-error components",
            "anchor": "local shape, rotation, translation, all signed cross terms",
            "energy_unit": "square metres",
            "reference_use": "evaluation-only decomposition; no oracle correction candidate",
            "causal_percentage_claim": False,
        },
        "reference_max_depth_m": previous["reference_max_depth_m"],
        "observed_surface": previous["observed_surface"],
        "fusion": previous["fusion"],
        "mesh_scope": "paired source-pinhole and final sparse-depth fusion; topology diagnostic",
        "selection_changed_from_phase25": False,
        "result_driven_case_selection": False,
    })


def geometric_protocol_sha256() -> str:
    payload = json.dumps(geometric_protocol(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
