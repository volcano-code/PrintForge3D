"""The geometry study freezes scope and the production-only information budget."""
from __future__ import annotations

import hashlib
import json

from printforge.evaluation.geometric_protocol import (
    FAMILIES,
    STAGES,
    geometric_protocol,
    geometric_protocol_sha256,
    geometric_scenarios,
)
from printforge.evaluation.metric_protocol import metric_protocol_sha256


def test_fixed_complete_four_view_ladder_keeps_both_sources_and_all_scenes():
    protocol = geometric_protocol()
    scenarios = geometric_scenarios()
    assert len(scenarios) == 12
    assert {s["scenario_id"] for s in scenarios} == {
        f"{family}_{stage}_518_4v" for family in FAMILIES for stage in STAGES
    }
    assert {s["view_count"] for s in scenarios} == {4}
    assert len(protocol["scenes"]) == 3
    assert protocol["primary_comparison_count"] == 36
    assert protocol["secondary_comparison_count"] == 36
    assert protocol["source_condition_count"] == 24
    assert protocol["selected_source_condition_count"] == 6
    assert protocol["metric_protocol_sha256"] == metric_protocol_sha256()
    assert protocol["comparison"]["quality_threshold"] is None
    assert protocol["selection_changed_from_phase25"] is False
    assert protocol["result_driven_case_selection"] is False


def test_protocol_is_a_fresh_hash_bound_value():
    protocol = geometric_protocol()
    payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    assert geometric_protocol_sha256() == hashlib.sha256(payload).hexdigest()
    protocol["scenes"].clear()
    protocol["sparse_geometry"]["ratio_threshold"] = .99
    assert len(geometric_protocol()["scenes"]) == 3
    assert geometric_protocol()["sparse_geometry"]["ratio_threshold"] == .75


def test_production_constraints_are_declared_without_sensor_depth_or_later_pose_inputs():
    protocol = geometric_protocol()
    inputs = protocol["input_constraint"]
    assert inputs["pose_frames"] == [0, 1]
    assert inputs["reference_depth_or_xyz_inputs"] is False
    assert inputs["additional_view_reference_pose_inputs"] is False
    assert inputs["physical_deployment_validation"] is False
    assert protocol["depth_calibration"]["reference_depth_or_xyz_fit"] is False
    assert protocol["depth_calibration"]["silent_clamping"] is False
    assert protocol["comparison"]["origin_frame_index"] == 0
    assert protocol["representation"]["invalid_mask_and_confidence_preserved"] is True
    assert protocol["representation"]["physical_scale_verified"] is False
    assert protocol["residual_attribution"]["causal_percentage_claim"] is False


def test_production_feature_settings_match_frozen_experiment():
    from printforge.reconstruction.sparse_geometry import sparse_geometry_settings

    assert sparse_geometry_settings() == geometric_protocol()["sparse_geometry"]


def test_no_extra_pose_information_in_baseline_before_hard_pair():
    for case in geometric_scenarios():
        if case["family"] == "baseline":
            assert case["source_case_id"] == "known_k_518_4v"
            assert case["baseline_calibration_frame_indices"] == [0, 1]
            if case["stage"] in STAGES[:3]:
                assert case["pose_input_frame_indices"] == []
            else:
                assert case["pose_input_frame_indices"] == [0, 1]
        else:
            assert case["source_case_id"] == "pose_metric_518_4v"
            assert case["pose_input_frame_indices"] == [0, 1]
            assert case["baseline_calibration_frame_indices"] == []
