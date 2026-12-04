"""Fixed Phase 2.4 captured-scene geometry protocol, independent of model extras."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

from printforge.evaluation.ablation_protocol import ablation_case

CAPTURED_PROTOCOL_VERSION = "mapanything-captured-geometry-v1"
SCENE_IDS = ("cabinet", "structure_texture_far", "nostructure_texture_far")
CASE_IDS = ("rgb_518_2v", "rgb_518_4v", "known_k_518_2v", "known_k_518_4v")


def captured_case(case_id: str) -> dict:
    if case_id not in CASE_IDS:
        raise ValueError(f"unknown fixed captured-scene case: {case_id}")
    return ablation_case(case_id)


def captured_contrasts() -> list[dict]:
    return [
        {"factor": "frame_indices", "control": "rgb_518_2v", "treatment": "rgb_518_4v"},
        {"factor": "frame_indices", "control": "known_k_518_2v",
         "treatment": "known_k_518_4v"},
        {"factor": "known_intrinsics", "control": "rgb_518_2v",
         "treatment": "known_k_518_2v"},
        {"factor": "known_intrinsics", "control": "rgb_518_4v",
         "treatment": "known_k_518_4v"},
    ]


def captured_protocol() -> dict:
    """Return a new copy; dataset selection and thresholds precede model results."""
    return deepcopy({
        "protocol_version": CAPTURED_PROTOCOL_VERSION,
        "scenes": list(SCENE_IDS),
        "scene_roles": {
            "cabinet": "development scene retained from Phases 2.2 and 2.3",
            "structure_texture_far": "fixed additional captured structured scene",
            "nostructure_texture_far": "fixed additional captured planar scene",
        },
        "selection": {
            "target_rgb_metadata_indices_zero_based": [60, 120, 180, 240],
            "new_scene_selection_rule": (
                "first RGB row at/after target within five rows satisfying existing "
                "20ms depth association and 50ms pose bracket; metadata only, before inference"
            ),
            "reason": "same predeclared temporal indices in three bounded static fr3 sequences",
            "training_overlap": "unknown; additional scenes are not certified held-out data",
            "result_driven_selection": False,
            "selected_rgb_metadata_indices_zero_based": {
                "cabinet": [60, 120, 180, 240],
                "structure_texture_far": [60, 120, 180, 241],
                "nostructure_texture_far": [60, 120, 180, 240],
            },
        },
        "cases": [captured_case(case_id) for case_id in CASE_IDS],
        "anchor_frame_indices": [0, 1],
        "random_seed": 0, "device": "cpu", "use_amp": False,
        "maximum_intraop_threads": 4, "interop_threads": 1,
        "reference_max_depth_m": 5.0,
        "comparison": {
            "primary": "per-scene identical original sensor pixels in anchor frames 0/1",
            "sampling": "exact pinned upstream nearest-neighbor original pixel-ID trace",
            "mask_policy": "individual coverage plus all-four-case common valid prediction mask",
            "reference_camera_points": "original sensor K and original source pixel centres",
            "prediction_camera_points": "actual learned world pointmap transformed to its camera",
            "scale_or_offset_alignment": "none",
            "pose_alignment": (
                "own first camera is origin; no fitted rotation, translation or scale"
            ),
            "aggregation": "equal scene macro means; all three scenes required; per-scene retained",
            "quality_threshold": None,
            "contrasts": captured_contrasts(),
        },
        "observed_surface": {
            "frame_indices": [0, 1], "raw_pixel_stride": 8,
            "original_width": 640, "maximum_points_per_cloud": 8192,
            "thresholds_m": [0.01, 0.02, 0.05],
            "sampling": (
                "source row and column both divisible by stride; all valid sensor references; "
                "predictions restricted to the shared-valid subset of that sensor domain"
            ),
            "distance": "exact Euclidean nearest observed point sample, both directions",
            "reference": "captured sensor point samples in the first sensor camera frame",
            "prediction": "learned point samples in the first predicted camera frame",
            "meaning": (
                "observed-point correspondence, not continuous surface or full-object recall"
            ),
        },
        "fusion": {
            "fusion_stride": 4, "max_depth_m": 5.0, "voxel_size_m": 0.05,
            "truncation_m": 0.15, "max_voxels_per_view": 2_000_000,
            "method": "uniform",
        },
    })


def captured_protocol_sha256() -> str:
    encoded = json.dumps(captured_protocol(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
