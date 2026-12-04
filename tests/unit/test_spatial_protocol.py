"""The spatial policy is named, deterministic and separate from frozen controls."""
import hashlib
import json
from pathlib import Path

from printforge.evaluation.geometric_protocol import geometric_protocol_sha256
from printforge.evaluation.spatial_protocol import (
    SCENE_GROUPS,
    SCENE_IDS,
    spatial_protocol,
    spatial_protocol_sha256,
    spatial_scenarios,
)
from printforge.evaluation.track_protocol import track_protocol_sha256


def test_previous_protocols_are_unchanged():
    assert geometric_protocol_sha256() == (
        "792f5c0a455c31ce48aa10578a93817b42bd5314fa9c538591cd576b5dc677ad"
    )
    assert track_protocol_sha256() == (
        "1b0e0e3f934c0c4ccf415626ac3d7df2fee6b5dc66f1257dba25551b59cc45aa"
    )


def test_protocol_covers_two_external_and_three_regression_scenes():
    protocol = spatial_protocol()
    assert len(SCENE_IDS) == 5
    assert len(SCENE_GROUPS["regression"]) == 3
    assert len(SCENE_GROUPS["external"]) == 2
    assert not set(SCENE_GROUPS["regression"]) & set(SCENE_GROUPS["external"])
    assert protocol["primary_group"] == "external"
    assert protocol["source_condition_count"] == 28
    assert len(spatial_scenarios()) == 10
    assert len(protocol["contrasts"]) == 17
    assert protocol["prior_controls"]["new_acceptance_is_subset_of_old"]
    assert protocol["prior_controls"]["cannot_recover_previously_rejected_corrections"]
    protocol["spatial_acceptance"]["changed_in_test"] = True
    assert "changed_in_test" not in spatial_protocol()["spatial_acceptance"]


def test_committed_spatial_snapshot_matches_all_nested_rules():
    path = Path(__file__).resolve().parents[2] / "docs/research/phase28/frozen_protocol.json"
    frozen = json.loads(path.read_text())
    canonical = json.dumps(spatial_protocol(), sort_keys=True, separators=(",", ":"))
    assert frozen["protocol"] == spatial_protocol()
    assert frozen["sha256"] == spatial_protocol_sha256()
    assert hashlib.sha256(canonical.encode()).hexdigest() == frozen["sha256"]
