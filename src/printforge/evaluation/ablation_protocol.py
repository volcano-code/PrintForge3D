"""Predeclared Phase 2.3 factorial; independent of optional model packages."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

ABLATION_PROTOCOL_VERSION = "mapanything-calibration-resolution-views-v1"

_CASES = tuple(
    {
        "case_id": f"{modality}_{resolution}_{views}v",
        "resolution_label": resolution,
        "input_modalities": ["rgb", "intrinsics"] if modality == "known_k" else ["rgb"],
        "known_intrinsics": modality == "known_k",
        "frame_indices": list(range(views)),
        "resize_mode": "fixed_size" if resolution == 224 else "fixed_mapping",
        "size_wh": [224, 168] if resolution == 224 else None,
        "expected_output_wh": [224, 168] if resolution == 224 else [518, 392],
    }
    for resolution in (224, 518)
    for modality in ("rgb", "known_k")
    for views in (2, 4)
)


def ablation_protocol() -> dict:
    """Return a fresh fixed protocol, with no result-driven configuration knobs."""
    return {
        "protocol_version": ABLATION_PROTOCOL_VERSION,
        "cases": deepcopy(list(_CASES)),
        "anchor_frame_indices": [0, 1],
        "random_seed": 0,
        "device": "cpu",
        "use_amp": False,
        "maximum_intraop_threads": 4,
        "interop_threads": 1,
        "reference_max_depth_m": 5.0,
        "comparison": {
            "native_metrics": "all views, plus first-two-view aggregate",
            "primary": "first two frames; identical original sensor pixel IDs across all cases",
            "sampling": "exact pinned upstream nearest-neighbor pixel-ID trace",
            "mask_policy": "report individual coverage and all-case common valid mask",
            "scale_or_offset_alignment": "none",
            "pose_alignment": "relative to first camera only; no fitted rotation or scale",
            "quality_threshold": None,
            "one_factor_contrasts": "all 12 edges of the 2x2x2 factorial",
        },
        "fusion": {
            "fusion_stride": 4, "max_depth_m": 5.0,
            "voxel_size_m": 0.05, "truncation_m": 0.15,
            "max_voxels_per_view": 2_000_000,
        },
    }


def protocol_sha256() -> str:
    encoded = json.dumps(ablation_protocol(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def ablation_case(case_id: str) -> dict:
    for case in _CASES:
        if case["case_id"] == case_id:
            return deepcopy(case)
    raise ValueError(f"unknown fixed ablation case: {case_id}")


def factorial_contrasts() -> list[dict]:
    """List every edge once, consistently oriented toward the added input."""
    result = []
    for control in _CASES:
        for treatment in _CASES:
            differences = [
                name for name in ("resolution_label", "known_intrinsics", "frame_indices")
                if control[name] != treatment[name]
            ]
            if len(differences) != 1:
                continue
            factor = differences[0]
            if factor == "resolution_label" and control[factor] >= treatment[factor]:
                continue
            if factor == "known_intrinsics" and control[factor]:
                continue
            if factor == "frame_indices" and len(control[factor]) >= len(treatment[factor]):
                continue
            result.append({
                "factor": factor, "control": control["case_id"],
                "treatment": treatment["case_id"],
            })
    return result
