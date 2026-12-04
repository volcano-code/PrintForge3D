"""Frozen, conservative spatial acceptance experiment on regression/external scenes."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

from printforge.datasets.tum_scenes import SCENE_IDS as REGRESSION_SCENES
from printforge.evaluation.track_protocol import FAMILIES, track_protocol, track_protocol_sha256

SPATIAL_PROTOCOL_VERSION = "mapanything-spatial-validation-v1"
EXTERNAL_SCENES = ("long_office_household", "nostructure_notexture_far")
SCENE_IDS = REGRESSION_SCENES + EXTERNAL_SCENES
STAGES = (
    "learned", "hard_pair", "track_depth_candidate", "track_guarded", "track_spatial_guarded",
)
SCENE_GROUPS = {"regression": REGRESSION_SCENES, "external": EXTERNAL_SCENES}


def spatial_scenarios():
    return [{
        "scenario_id": f"{family}_{stage}_518_4v", "family": family,
        "stage": stage, "view_count": 4,
        "source_case_id": "known_k_518_4v" if family == "baseline" else "pose_metric_518_4v",
        "pose_input_frame_indices": [0, 1] if family == "native_metric" or stage != "learned"
        else [],
        "baseline_calibration_frame_indices": [0, 1] if family == "baseline" else [],
        "reference_derived_input": True, "pose_replacement": stage != "learned",
        "depth_calibration_configured": stage in {
            "track_depth_candidate", "track_guarded", "track_spatial_guarded",
        },
    } for family in FAMILIES for stage in STAGES]


def _contrasts():
    transitions = (
        ("supplied_geometry", "learned", "hard_pair"),
        ("unchanged_track_proposal", "hard_pair", "track_depth_candidate"),
        ("prior_rgb_policy", "track_depth_candidate", "track_guarded"),
        ("spatial_rgb_policy", "track_depth_candidate", "track_spatial_guarded"),
        ("spatial_policy_only", "track_guarded", "track_spatial_guarded"),
        ("spatial_guarded_vs_source", "hard_pair", "track_spatial_guarded"),
    )
    return [{
        "kind": kind, "control": f"{family}_{control}_518_4v",
        "treatment": f"{family}_{treatment}_518_4v",
    } for family in FAMILIES for kind, control, treatment in transitions] + [{
        "kind": "source_family", "control": f"baseline_{stage}_518_4v",
        "treatment": f"native_metric_{stage}_518_4v",
    } for stage in STAGES]


def spatial_protocol():
    from printforge.datasets.tum_external import external_scene_manifest
    from printforge.evaluation.model_external import external_source_protocol_sha256
    from printforge.foundation_models.spatial_acceptance import spatial_acceptance_settings
    from printforge.reconstruction.track_reliability import track_reliability_settings

    previous = track_protocol()
    external = {name: external_scene_manifest(name) for name in EXTERNAL_SCENES}
    return deepcopy({
        "protocol_version": SPATIAL_PROTOCOL_VERSION,
        "track_protocol_sha256": track_protocol_sha256(),
        "scenes": list(SCENE_IDS), "scene_groups": {
            key: list(values) for key, values in SCENE_GROUPS.items()
        },
        "primary_group": "external", "regression_results_are_not_external_validation": True,
        "external_dataset_manifests": external,
        "external_source_protocol_sha256": external_source_protocol_sha256(),
        "families": list(FAMILIES), "stages": list(STAGES),
        "scenarios": spatial_scenarios(), "contrasts": _contrasts(), "view_count": 4,
        "source_condition_count": 28, "selected_source_condition_count": 10,
        "primary_comparison_count": 50, "secondary_comparison_count": 50,
        "external_comparison_count": 40, "regression_comparison_count": 60,
        "device": "cpu", "new_model_inference": False,
        "runtime_versions": previous["runtime_versions"],
        "input_constraint": previous["input_constraint"],
        "track_geometry": previous["track_geometry"],
        "prior_acceptance": previous["acceptance"],
        "spatial_acceptance": spatial_acceptance_settings(),
        "track_reliability": track_reliability_settings(),
        "prior_controls": {
            "same_candidate_same_partition_same_source": True,
            "previous_ci_jobs_unchanged": True,
            "new_acceptance_is_subset_of_old": True,
            "cannot_recover_previously_rejected_corrections": True,
            "no_matching_or_pose_coverage_change_expected": True,
        },
        "comparison": {
            **previous["comparison"],
            "domain": "shared original sensor IDs and source validity across all 10 scenarios",
            "graph_and_partition_are_a_combined_intervention": False,
            "policy_contrast_has_identical_candidate_and_partition": True,
            "spatial_cells_are_not_independent_sensors": True,
            "empty_or_sparse_cells_remain_unvalidated": True,
        },
        "reference_max_depth_m": previous["reference_max_depth_m"],
        "observed_surface": previous["observed_surface"],
        "residual_attribution": previous["residual_attribution"],
        "fusion": previous["fusion"],
        "fusion_stages": ["hard_pair", "track_spatial_guarded"],
        "mesh_scope": "20 topology diagnostics; no mesh accuracy or printability certification",
        "representation": previous["representation"],
        "result_driven_case_selection": False,
        "result_driven_threshold_changes": False,
        "default_model_path_changed": False,
    })


def spatial_protocol_sha256():
    payload = json.dumps(spatial_protocol(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
