"""Frozen Phase 2.7 track coverage and RGB validation experiment."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

from printforge.evaluation.geometric_protocol import (
    FAMILIES,
    geometric_protocol,
    geometric_protocol_sha256,
)

TRACK_PROTOCOL_VERSION = "mapanything-track-validation-v1"
STAGES = (
    "learned", "hard_pair", "sparse_pose", "sparse_depth", "track_pose",
    "track_depth_candidate", "track_guarded",
)


def track_scenarios():
    return [{
        "scenario_id": f"{family}_{stage}_518_4v", "family": family,
        "stage": stage, "view_count": 4,
        "source_case_id": ("known_k_518_4v" if family == "baseline"
                           else "pose_metric_518_4v"),
        "pose_input_frame_indices": [0, 1] if (
            family == "native_metric" or stage != "learned"
        ) else [],
        "baseline_calibration_frame_indices": [0, 1] if family == "baseline" else [],
        "reference_derived_input": True,
        "pose_replacement": stage != "learned",
        "depth_calibration_configured": stage in {
            "sparse_depth", "track_depth_candidate", "track_guarded",
        },
    } for family in FAMILIES for stage in STAGES]


def _contrasts():
    transitions = (
        ("supplied_geometry", "learned", "hard_pair"),
        ("prior_direct_pose", "hard_pair", "sparse_pose"),
        ("prior_direct_depth", "sparse_pose", "sparse_depth"),
        ("graph_and_fit_partition_pose", "sparse_pose", "track_pose"),
        ("fit_only_depth", "track_pose", "track_depth_candidate"),
        ("validation_policy", "track_depth_candidate", "track_guarded"),
        ("guarded_vs_source", "hard_pair", "track_guarded"),
        ("guarded_vs_prior", "sparse_depth", "track_guarded"),
    )
    pairs = [{"kind": kind, "control": f"{family}_{control}_518_4v",
              "treatment": f"{family}_{treatment}_518_4v"}
             for family in FAMILIES for kind, control, treatment in transitions]
    return pairs + [{"kind": "source_family", "control": f"baseline_{stage}_518_4v",
                     "treatment": f"native_metric_{stage}_518_4v"} for stage in STAGES]


def track_protocol():
    from printforge.foundation_models.track_acceptance import track_acceptance_settings
    from printforge.reconstruction.track_geometry import track_geometry_settings

    previous = geometric_protocol()
    return deepcopy({
        "protocol_version": TRACK_PROTOCOL_VERSION,
        "geometric_protocol_sha256": geometric_protocol_sha256(),
        "scenes": previous["scenes"], "families": list(FAMILIES), "stages": list(STAGES),
        "scenarios": track_scenarios(), "contrasts": _contrasts(), "view_count": 4,
        "source_condition_count": 24, "selected_source_condition_count": 6,
        "primary_comparison_count": 42, "secondary_comparison_count": 42,
        "device": "cpu", "new_model_inference": False,
        "runtime_versions": previous["runtime_versions"],
        "input_constraint": previous["input_constraint"],
        "track_geometry": track_geometry_settings(),
        "acceptance": track_acceptance_settings(),
        "prior_controls": {
            "source": "same-run Phase 2.6 learned, hard_pair, sparse_pose and sparse_depth",
            "settings": previous["sparse_geometry"],
            "depth_calibration": previous["depth_calibration"],
            "previous_ci_jobs_unchanged": True,
        },
        "comparison": {
            **previous["comparison"],
            "domain": "shared original sensor IDs and source validity across all 14 scenarios",
            "validation_scope": "landmark-disjoint RGB internal validation; not dense truth",
            "validation_images_unseen": False,
            "shared_anchor_pose_uncertainty_removed": False,
            "graph_and_partition_are_a_combined_intervention": True,
            "accepted_but_dense_degraded_cases_retained": True,
        },
        "reference_max_depth_m": previous["reference_max_depth_m"],
        "observed_surface": previous["observed_surface"],
        "residual_attribution": previous["residual_attribution"],
        "fusion": previous["fusion"],
        "fusion_stages": ["hard_pair", "track_guarded"],
        "mesh_scope": "12 paired topology diagnostics; no mesh accuracy or printability claim",
        "representation": {
            "camera_z_pinhole": True, "source_arrays_preserved": True,
            "invalid_mask_and_confidence_preserved": True,
            "physical_scale_verified": False, "metric_scale_verified": False,
        },
        "result_driven_case_selection": False,
        "result_driven_threshold_changes": False,
        "default_model_path_changed": False,
    })


def track_protocol_sha256():
    payload = json.dumps(track_protocol(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
