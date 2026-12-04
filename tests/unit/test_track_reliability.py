"""Pure graph redundancy labels are evidence, never correction filters."""
import json
import subprocess
import sys
from copy import deepcopy
from itertools import combinations

import pytest

from printforge.reconstruction.track_reliability import (
    track_reliability_diagnostics,
    track_reliability_settings,
)


def _audit(edges, *, role="validation"):
    edges = sorted(tuple(sorted(pair)) for pair in edges)
    nodes = sorted({view for pair in edges for view in pair})
    return {
        "pair_matches": [{"view_indices": [i, j], "matches": [[0, 0]] if (i, j) in edges else []}
                         for i, j in combinations(range(4), 2)],
        "graph": {"components": [{
            "component_index": 0, "status": "anchor_candidate",
            "nodes": [[view, 0] for view in nodes],
            "edges": [[[i, 0], [j, 0]] for i, j in edges],
        }]},
        "accepted_tracks": [{"point_index": 0, "component_index": 0,
                             "nodes": [[view, 0] for view in nodes]}],
        "partition": {"entries": [{"point_index": 0, "role": role}]},
    }


def test_triangle_is_redundant_but_does_not_certify_correctness():
    audit = _audit([(0, 1), (0, 2), (1, 2)])
    before = deepcopy(audit)
    result = track_reliability_diagnostics(audit)
    assert audit == before
    assert result["tracks"][0]["bridge_edges"] == []
    assert result["observation_count"] == 3
    for row in result["tracks"][0]["nodes"]:
        assert row["degree"] == 2
        assert row["triangle_count"] == 1
        assert row["on_any_cycle"]
        assert row["two_edge_connected_to_both_anchors"]
    assert not result["correspondence_correctness_certified"]
    assert not result["used_for_acceptance"]
    assert not result["observations_filtered"]


def test_four_cycle_is_detected_without_a_triangle():
    result = track_reliability_diagnostics(_audit([(0, 2), (2, 1), (1, 3), (3, 0)]))
    for row in result["tracks"][0]["nodes"]:
        assert row["degree"] == 2
        assert row["triangle_count"] == 0
        assert row["on_any_cycle"]
        assert row["two_edge_connected_to_both_anchors"]
    assert result["tracks"][0]["bridge_edges"] == []


def test_leaf_has_unavoidable_bridge_to_both_anchors_and_is_retained():
    result = track_reliability_diagnostics(_audit([(0, 1), (0, 2), (1, 2), (2, 3)]))
    rows = result["tracks"][0]["nodes"]
    leaf = rows[3]
    assert result["observation_count"] == 4
    assert leaf["degree"] == 1
    assert leaf["triangle_count"] == 0
    assert not leaf["on_any_cycle"]
    assert not leaf["two_edge_connected_to_both_anchors"]
    assert leaf["unavoidable_bridges_to_anchor"] == {
        "0": [[[2, 0], [3, 0]]], "1": [[[2, 0], [3, 0]]],
    }
    assert result["views"][3]["validation"]["degree_one_count"] == 1
    assert result["views"][3]["validation"]["observation_count"] == 1
    assert all(row["two_edge_connected_to_both_anchors"] for row in rows[:3])


def test_node_on_cycle_may_still_depend_on_an_anchor_bridge():
    result = track_reliability_diagnostics(_audit([(0, 2), (2, 3), (3, 0), (0, 1)]))
    rows = result["tracks"][0]["nodes"]
    assert rows[2]["on_any_cycle"]
    assert not rows[2]["two_edge_connected_to_both_anchors"]
    assert rows[2]["unavoidable_bridges_to_anchor"]["0"] == []
    assert rows[2]["unavoidable_bridges_to_anchor"]["1"] == [[[0, 0], [1, 0]]]


def test_chain_records_every_unavoidable_bridge_not_one_arbitrary_path():
    result = track_reliability_diagnostics(_audit([(0, 1), (1, 2), (2, 3)], role="fit"))
    assert len(result["tracks"][0]["bridge_edges"]) == 3
    row = result["tracks"][0]["nodes"][3]
    assert len(row["unavoidable_bridges_to_anchor"]["0"]) == 3
    assert len(row["unavoidable_bridges_to_anchor"]["1"]) == 2
    assert all(not node["on_any_cycle"] for node in result["tracks"][0]["nodes"])
    assert result["views"][3]["fit"]["degree_one_count"] == 1
    assert result["views"][3]["validation"]["observation_count"] == 0


def test_direct_two_view_track_is_a_valid_diagnostic_case_without_a_cycle():
    result = track_reliability_diagnostics(_audit([(0, 1)]))
    assert result["track_count"] == 1
    assert result["observation_count"] == 2
    assert len(result["tracks"][0]["bridge_edges"]) == 1
    assert result["views"][2]["validation"]["observation_count"] == 0


def test_pair_order_and_duplicate_match_edges_do_not_change_connectivity():
    first = _audit([(0, 1), (0, 2), (1, 2)])
    second = deepcopy(first)
    second["pair_matches"].reverse()
    second["pair_matches"].append(first["pair_matches"][0])
    a, b = track_reliability_diagnostics(first), track_reliability_diagnostics(second)
    assert a["tracks"] == b["tracks"]
    assert a["views"] == b["views"]
    assert a["track_audit_sha256"] != b["track_audit_sha256"]


def test_recorded_edge_cannot_manufacture_a_cycle_absent_from_matches():
    audit = _audit([(0, 1), (1, 2)])
    audit["graph"]["components"][0]["edges"].append([[0, 0], [2, 0]])
    with pytest.raises(ValueError, match="edges differ"):
        track_reliability_diagnostics(audit)


def test_omitted_external_node_cannot_hide_component_conflicts():
    audit = _audit([(0, 1), (1, 2)])
    audit["pair_matches"].append({"view_indices": [2, 3], "matches": [[0, 9]]})
    with pytest.raises(ValueError, match="complete descriptor graph"):
        track_reliability_diagnostics(audit)


@pytest.mark.parametrize("mutation", ["repeated_view", "bad_role", "bad_point", "bad_match"])
def test_invalid_graph_identity_fails_explicitly(mutation):
    audit = _audit([(0, 1), (1, 2)])
    if mutation == "repeated_view":
        audit["accepted_tracks"][0]["nodes"].append([0, 7])
    elif mutation == "bad_role":
        audit["partition"]["entries"][0]["role"] = "new-validation"
    elif mutation == "bad_point":
        audit["accepted_tracks"][0]["point_index"] = True
    else:
        audit["pair_matches"][0]["matches"] = [[True, 0]]
    with pytest.raises(ValueError):
        track_reliability_diagnostics(audit)


def test_empty_track_set_is_retained_without_inventing_reliable_observations():
    result = track_reliability_diagnostics({"pair_matches": [], "graph": {"components": []},
                                            "accepted_tracks": [], "partition": {"entries": []}})
    assert result["track_count"] == result["observation_count"] == 0
    assert result["tracks"] == []
    assert len(result["views"]) == 4
    json.dumps(result, allow_nan=False)


def test_settings_and_import_remain_dependency_light_and_diagnostic_only():
    first = track_reliability_settings()
    first["used_for_acceptance"] = True
    assert not track_reliability_settings()["used_for_acceptance"]
    assert not track_reliability_settings()["candidate_pose_or_depth_used"]
    json.dumps(track_reliability_settings(), allow_nan=False)
    subprocess.run([sys.executable, "-c", (
        "import sys; import printforge.reconstruction.track_reliability; "
        "assert 'numpy' not in sys.modules and 'cv2' not in sys.modules; "
        "assert not any(k.startswith('printforge.evaluation') for k in sys.modules)"
    )], check=True)
