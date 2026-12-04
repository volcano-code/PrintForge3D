"""Descriptor-graph topology diagnostics with no effect on geometric selection.

Labels are computed from the retained reciprocal-match graph, without depth,
poses or residuals. A cycle is redundant graph connectivity, not proof that a
correspondence is correct. No observation is removed or reassigned here.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from itertools import combinations


def track_reliability_settings() -> dict:
    return {
        "method": "rgb-track-connectivity-diagnostics-v1",
        "input": "retained Phase 2.7 descriptor pair matches and accepted-track components",
        "degree": "number of distinct adjacent descriptor nodes in the whole component",
        "triangle_count": "number of adjacent-node pairs joined by a descriptor edge",
        "bridge": "an edge whose removal disconnects its two endpoints",
        "node_on_cycle": "at least one incident edge is not a bridge",
        "anchor_bridge_paths": (
            "sorted unavoidable bridge edges separating the node from each anchor; "
            "not an arbitrarily chosen shortest path"
        ),
        "two_edge_connected_to_both_anchors": (
            "no bridge separates the node from either anchor in its connected component"
        ),
        "candidate_pose_or_depth_used": False,
        "reference_arrays_used": False,
        "observation_filtering": False,
        "partition_reassignment": False,
        "used_for_acceptance": False,
        "correspondence_correctness_certified": False,
    }


def _node(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(v) is not int for v in value)
            or not 0 <= value[0] < 4 or value[1] < 0):
        raise ValueError("descriptor node must be an integer (view, keypoint) pair")
    return tuple(value)


def _edge(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("descriptor edge must contain two nodes")
    first, second = (_node(v) for v in value)
    if first[0] == second[0]:
        raise ValueError("descriptor edge must join different views")
    return tuple(sorted((first, second)))


def _edge_json(edge):
    return [list(node) for node in edge]


def _reachable(adjacency, start, removed=None):
    seen, pending = set(), [start]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        pending.extend(other for other in adjacency[current]
                       if tuple(sorted((current, other))) != removed and other not in seen)
    return seen


def _pair_graph(records):
    if not isinstance(records, list):
        raise ValueError("track audit must retain descriptor pair records")
    edges = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("descriptor pair record must be a mapping")
        views = record.get("view_indices")
        if (not isinstance(views, list) or len(views) != 2
                or any(type(v) is not int for v in views)
                or not 0 <= views[0] < views[1] < 4):
            raise ValueError("descriptor pair view indices must be increasing and in [0,4)")
        matches = record.get("matches")
        if not isinstance(matches, list):
            raise ValueError("descriptor pair matches must be a list")
        for pair in matches:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(v) is not int or v < 0 for v in pair)):
                raise ValueError("descriptor match must contain two nonnegative keypoint indices")
            edges.add(((views[0], pair[0]), (views[1], pair[1])))
    adjacency = {}
    for first, second in edges:
        adjacency.setdefault(first, set()).add(second)
        adjacency.setdefault(second, set()).add(first)
    return edges, adjacency


def track_reliability_diagnostics(track_audit) -> dict:
    """Diagnose every accepted-track observation from its complete RGB graph.

    The caller supplies the already validated track audit. This function also
    cross-checks accepted component nodes/edges against the original pair lists,
    so an unrecorded edge cannot manufacture redundancy. Returned records do not
    alter fitting, validation or any correction decision.
    """
    if not isinstance(track_audit, Mapping):
        raise ValueError("track audit must be a mapping")
    edges, adjacency = _pair_graph(track_audit.get("pair_matches"))
    graph = track_audit.get("graph")
    components = graph.get("components") if isinstance(graph, Mapping) else None
    tracks = track_audit.get("accepted_tracks")
    partition = track_audit.get("partition")
    entries = partition.get("entries") if isinstance(partition, Mapping) else None
    if (not isinstance(components, list) or not isinstance(tracks, list)
            or not isinstance(entries, list) or len(entries) != len(tracks)):
        raise ValueError("track audit must retain components, tracks and partition entries")
    output = []
    used_components = set()
    view_rows = [[] for _ in range(4)]
    for index, (track, entry) in enumerate(zip(tracks, entries, strict=True)):
        if (not isinstance(track, Mapping) or not isinstance(entry, Mapping)
                or type(track.get("point_index")) is not int or track["point_index"] != index
                or type(entry.get("point_index")) is not int or entry["point_index"] != index
                or entry.get("role") not in {"fit", "validation"}):
            raise ValueError(
                "accepted tracks and partition rows must share canonical point identity"
            )
        component_index = track.get("component_index")
        if (type(component_index) is not int or not 0 <= component_index < len(components)
                or component_index in used_components):
            raise ValueError("accepted tracks must bind distinct retained graph components")
        used_components.add(component_index)
        component = components[component_index]
        if (not isinstance(component, Mapping)
                or type(component.get("component_index")) is not int
                or component.get("component_index") != component_index
                or component.get("status") != "anchor_candidate"):
            raise ValueError("accepted track component is not an anchor candidate")
        raw_nodes = track.get("nodes")
        if not isinstance(raw_nodes, list):
            raise ValueError("accepted track must retain descriptor nodes")
        nodes = sorted(_node(node) for node in raw_nodes)
        if (len(nodes) != len(set(nodes)) or len({node[0] for node in nodes}) != len(nodes)
                or not {0, 1}.issubset(node[0] for node in nodes)):
            raise ValueError("accepted track must have unique views and both anchors")
        stored_nodes = component.get("nodes")
        if (not isinstance(stored_nodes, list)
                or sorted(_node(node) for node in stored_nodes) != nodes):
            raise ValueError("accepted track nodes differ from its component")
        if (any(node not in adjacency for node in nodes)
                or _reachable(adjacency, nodes[0]) != set(nodes)):
            raise ValueError("accepted component differs from the complete descriptor graph")
        component_edges = sorted({tuple(sorted((node, other)))
                                  for node in nodes for other in adjacency[node]})
        recorded_edges = component.get("edges")
        if (not isinstance(recorded_edges, list)
                or sorted(_edge(edge) for edge in recorded_edges) != component_edges):
            raise ValueError("recorded component edges differ from original descriptor matches")
        bridges = [edge for edge in component_edges
                   if edge[1] not in _reachable(adjacency, edge[0], removed=edge)]
        anchors = {node[0]: node for node in nodes if node[0] < 2}
        node_rows = []
        for node in nodes:
            neighbours = sorted(adjacency[node])
            incident = [edge for edge in component_edges if node in edge]
            triangle_count = sum(tuple(sorted(pair)) in edges
                                 for pair in combinations(neighbours, 2))
            separating = {
                str(anchor): [edge for edge in bridges
                              if anchors[anchor] not in _reachable(adjacency, node, removed=edge)]
                for anchor in (0, 1)
            }
            row = {
                "point_index": index, "partition_role": entry["role"],
                "node": list(node), "degree": len(neighbours),
                "neighbours": [list(other) for other in neighbours],
                "triangle_count": triangle_count,
                "on_any_cycle": any(edge not in bridges for edge in incident),
                "incident_bridge_count": sum(edge in bridges for edge in incident),
                "unavoidable_bridges_to_anchor": {
                    key: [_edge_json(edge) for edge in values] for key, values in separating.items()
                },
                "two_edge_connected_to_both_anchors": not any(separating.values()),
            }
            node_rows.append(row)
            view_rows[node[0]].append(row)
        output.append({
            "point_index": index, "component_index": component_index,
            "partition_role": entry["role"], "node_count": len(nodes),
            "edge_count": len(component_edges),
            "bridge_edges": [_edge_json(edge) for edge in bridges],
            "nodes": node_rows,
        })
    views = []
    for index, rows in enumerate(view_rows):
        roles = {}
        for role in ("fit", "validation"):
            selected = [row for row in rows if row["partition_role"] == role]
            roles[role] = {
                "observation_count": len(selected),
                "degree_one_count": sum(row["degree"] == 1 for row in selected),
                "on_any_cycle_count": sum(row["on_any_cycle"] for row in selected),
                "on_triangle_count": sum(row["triangle_count"] > 0 for row in selected),
                "two_edge_connected_to_both_anchors_count": sum(
                    row["two_edge_connected_to_both_anchors"] for row in selected
                ),
            }
        views.append({"view_index": index, **roles})
    encoded = json.dumps(track_audit, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "method": track_reliability_settings()["method"],
        "settings": track_reliability_settings(),
        "track_audit_sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
        "track_count": len(output), "observation_count": sum(len(row["nodes"]) for row in output),
        "tracks": output, "views": views,
        "used_for_acceptance": False, "observations_filtered": False,
        "partition_reassigned": False, "candidate_pose_or_depth_used": False,
        "reference_arrays_used": False, "correspondence_correctness_certified": False,
    }
