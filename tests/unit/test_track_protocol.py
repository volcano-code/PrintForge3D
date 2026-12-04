"""Keep the preregistered information budget and complete inventory immutable."""
import hashlib
import json
from pathlib import Path

from printforge.evaluation.geometric_protocol import geometric_protocol_sha256
from printforge.evaluation.track_protocol import (
    FAMILIES,
    STAGES,
    track_protocol,
    track_protocol_sha256,
    track_scenarios,
)


def test_protocol_matches_committed_pre_evaluation_snapshot():
    path = Path(__file__).resolve().parents[2] / "docs/research/phase27/frozen_protocol.json"
    snapshot = json.loads(path.read_text())
    actual = track_protocol()
    assert actual == snapshot["protocol"]
    payload = json.dumps(actual, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == snapshot["sha256"]
    assert track_protocol_sha256() == snapshot["sha256"]
    assert geometric_protocol_sha256() == (
        "792f5c0a455c31ce48aa10578a93817b42bd5314fa9c538591cd576b5dc677ad"
    )


def test_complete_fixed_inventory_and_explicit_combined_intervention():
    p = track_protocol()
    assert len(track_scenarios()) == 14
    assert {case["scenario_id"] for case in track_scenarios()} == {
        f"{family}_{stage}_518_4v" for family in FAMILIES for stage in STAGES
    }
    assert p["primary_comparison_count"] == p["secondary_comparison_count"] == 42
    assert p["source_condition_count"] == 24
    assert p["selected_source_condition_count"] == 6
    assert p["fusion_stages"] == ["hard_pair", "track_guarded"]
    assert len(p["contrasts"]) == 23
    assert p["comparison"]["graph_and_partition_are_a_combined_intervention"]
    assert not p["comparison"]["validation_images_unseen"]
    assert p["comparison"]["accepted_but_dense_degraded_cases_retained"]
    assert not p["result_driven_threshold_changes"]
    assert not p["default_model_path_changed"]


def test_settings_do_not_share_mutable_state_and_no_sensor_enters_corrections():
    p = track_protocol()
    p["track_geometry"]["graph_pairs"].clear()
    p["acceptance"]["minimum_fit_support"] = 0
    fresh = track_protocol()
    assert len(fresh["track_geometry"]["graph_pairs"]) == 6
    assert fresh["acceptance"]["minimum_fit_support"] == 12
    assert fresh["acceptance"]["minimum_validation_support"] == 6
    assert not fresh["input_constraint"]["reference_depth_or_xyz_inputs"]
    assert not fresh["input_constraint"]["additional_view_reference_pose_inputs"]
    assert not fresh["acceptance"]["validation_refit"]
    assert not fresh["acceptance"]["dense_accuracy_certified"]
