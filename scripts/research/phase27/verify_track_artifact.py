#!/usr/bin/env python3
"""Independently audit a retained Phase 2.7 track-refinement artifact.

This standalone program imports no PrintForge implementation.  NumPy is its
only third-party dependency.  It reconstructs graph components, deterministic
track partitions, anchor triangulation, source/derived geometry, bilinear
samples, fit-only scales and held-out acceptance decisions from retained input
arrays.  It deliberately does not use sensor depth, sensor XYZ or later
reference camera poses.  Camera/point accuracy against those references is a
separate evaluation, not something this internal-consistency audit certifies.

Run with ``--root /path/to/track-summary --output /path/to/audit.json``.  A
nonzero return code and an explicit failed report result from every mismatch.
``--self-check`` exercises analytic geometry and corruption detection only;
it does not claim that a real artifact has passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from collections import Counter
from dataclasses import dataclass, field
from math import exp
from pathlib import Path
from time import perf_counter

import numpy as np

FAMILIES = ("baseline", "native_metric")
STAGES = (
    "learned",
    "hard_pair",
    "sparse_pose",
    "sparse_depth",
    "track_pose",
    "track_depth_candidate",
    "track_guarded",
)
SCENES = ("cabinet", "structure_texture_far", "nostructure_texture_far")
GEOMETRY_ATOL = 1e-9
GEOMETRY_RTOL = 1e-10


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON value {value}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Audit:
    checks: Counter = field(default_factory=Counter)
    failures: list = field(default_factory=list)
    numerical_bounds: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)
    scenes: dict = field(default_factory=dict)

    def check(self, condition, label, category="integrity", detail=None):
        self.checks[category] += 1
        if not bool(condition):
            self.failures.append({"check": label, "category": category, "detail": detail})
        return bool(condition)

    def equal(self, actual, expected, label, category="identity"):
        return self.check(
            actual == expected,
            label,
            category,
            None
            if actual == expected
            else {
                "actual": repr(actual)[:4000],
                "expected": repr(expected)[:4000],
            },
        )

    def close(
        self,
        actual,
        expected,
        label,
        category="geometry",
        atol=GEOMETRY_ATOL,
        rtol=GEOMETRY_RTOL,
        bound="geometry_m",
    ):
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape:
            return self.check(
                False,
                label,
                category,
                {"actual_shape": list(a.shape), "expected_shape": list(b.shape)},
            )
        if a.size:
            finite = np.isfinite(a) & np.isfinite(b)
            maximum = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0
        else:
            maximum = 0.0
        self.numerical_bounds[bound] = max(self.numerical_bounds.get(bound, 0.0), maximum)
        same = np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True)
        return self.check(
            same,
            label,
            category,
            None if same else {"maximum_absolute_difference": maximum, "atol": atol, "rtol": rtol},
        )

    def exact_array(self, actual, expected, label, category="identity"):
        a, b = np.asarray(actual), np.asarray(expected)
        same = a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
        return self.check(
            same,
            label,
            category,
            None if same else {"actual_shape": list(a.shape), "expected_shape": list(b.shape)},
        )

    def bundle(self, path, record=None):
        path = Path(path)
        digest = sha256(path)
        size = path.stat().st_size
        if record is not None:
            self.equal(record["file"], path.name, f"{path.name}: bundle filename", "byte_binding")
            self.equal(record["bytes"], size, f"{path.name}: bundle bytes", "byte_binding")
            self.equal(record["sha256"], digest, f"{path.name}: bundle digest", "byte_binding")
        self.files[str(path)] = {"bytes": size, "sha256": digest}
        return digest


def matrix(camera):
    return np.array(
        [[camera["fx"], 0.0, camera["cx"]], [0.0, camera["fy"], camera["cy"]], [0.0, 0.0, 1.0]]
    )


def relative_pose(camera, origin):
    camera, origin = np.asarray(camera, dtype=np.float64), np.asarray(origin, dtype=np.float64)
    result = np.eye(4)
    result[:3, :3] = origin[:3, :3].T @ camera[:3, :3]
    result[:3, 3] = origin[:3, :3].T @ (camera[:3, 3] - origin[:3, 3])
    return result


def inverse_pose(camera):
    camera = np.asarray(camera, dtype=np.float64)
    result = np.eye(4)
    result[:3, :3] = camera[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ camera[:3, 3]
    return result


def project(points, camera, k):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    camera = np.asarray(camera, dtype=np.float64)
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    pixels = np.full((len(points), 2), np.nan)
    valid = np.isfinite(local).all(axis=1) & (local[:, 2] > 0)
    uvw = local[valid] @ np.asarray(k).T
    pixels[valid] = uvw[:, :2] / uvw[:, 2, None]
    return pixels, local[:, 2]


def pinhole_world(depth, k, camera):
    depth, k, camera = (np.asarray(value, dtype=np.float64) for value in (depth, k, camera))
    y, x = np.indices(depth.shape, dtype=np.float64)
    valid = np.isfinite(depth) & (depth > 0)
    result = np.full((*depth.shape, 3), np.nan)
    local = np.column_stack(
        (
            (x[valid] - k[0, 2]) * depth[valid] / k[0, 0],
            (y[valid] - k[1, 2]) * depth[valid] / k[1, 1],
            depth[valid],
        )
    )
    result[valid] = local @ camera[:3, :3].T + camera[:3, 3]
    return result


def connected_components(edges):
    """Connected components by a separate adjacency traversal, not union-find."""
    neighbours = {}
    for first, second in edges:
        first, second = tuple(first), tuple(second)
        neighbours.setdefault(first, set()).add(second)
        neighbours.setdefault(second, set()).add(first)
    unseen = set(neighbours)
    components = []
    while unseen:
        seed = min(unseen)
        reached, pending = {seed}, [seed]
        while pending:
            current = pending.pop()
            for other in sorted(neighbours[current]):
                if other not in reached:
                    reached.add(other)
                    pending.append(other)
        unseen.difference_update(reached)
        components.append(sorted(reached))
    return sorted(components)


def triangulate(uv0, uv1, k0, k1, pose0, pose1):
    """Four-row homogeneous DLT computed with NumPy SVD, not OpenCV."""
    p0 = np.asarray(k0) @ inverse_pose(pose0)[:3]
    p1 = np.asarray(k1) @ inverse_pose(pose1)[:3]
    rows = np.stack(
        (
            uv0[0] * p0[2] - p0[0],
            uv0[1] * p0[2] - p0[1],
            uv1[0] * p1[2] - p1[0],
            uv1[1] * p1[2] - p1[1],
        )
    )
    _, _, vh = np.linalg.svd(rows)
    q = vh[-1]
    if not np.isfinite(q).all() or abs(q[3]) <= np.finfo(np.float64).eps:
        return None
    return q[:3] / q[3]


def anchor_gate(uv0, uv1, k0, k1, pose0, pose1):
    rel = inverse_pose(pose1) @ pose0
    tx, ty, tz = rel[:3, 3]
    cross = np.array([[0.0, -tz, ty], [tz, 0.0, -tx], [-ty, tx, 0.0]])
    f = np.linalg.inv(k1).T @ cross @ rel[:3, :3] @ np.linalg.inv(k0)
    h0, h1 = np.append(uv0, 1.0), np.append(uv1, 1.0)
    l0, l1 = f.T @ h1, f @ h0
    denominators = np.array([np.linalg.norm(l0[:2]), np.linalg.norm(l1[:2])])
    errors = np.repeat(np.inf, 2) if np.any(denominators <= 0) else abs(h1 @ f @ h0) / denominators
    if not np.all(errors <= 2.0):
        return None, "epipolar"
    point = triangulate(uv0, uv1, k0, k1, pose0, pose1)
    if point is None or not np.isfinite(point).all():
        return None, "dlt"
    pixels0, depth0 = project([point], pose0, k0)
    pixels1, depth1 = project([point], pose1, k1)
    if depth0[0] <= 0 or depth1[0] <= 0:
        return None, "positive_depth"
    rays = [point - np.asarray(pose)[:3, 3] for pose in (pose0, pose1)]
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(*rays)), np.dot(*rays)))
    if angle < 1.0:
        return None, "angle"
    reprojection = np.array([np.linalg.norm(pixels0[0] - uv0), np.linalg.norm(pixels1[0] - uv1)])
    if np.any(reprojection > 2.0):
        return None, "reprojection"
    return point, {
        "epipolar_errors_pixels": errors,
        "angle_degrees": float(angle),
        "reprojection_errors_pixels": reprojection,
    }


def sample_depth(depth, mask, pixel, original_k, processed_k):
    """Bilinear footprint chosen once from the original source depth/mask."""
    depth, mask = np.asarray(depth), np.asarray(mask, dtype=bool)
    uvw = processed_k @ np.linalg.solve(original_k, np.append(pixel, 1.0))
    pixel_out = uvw[:2] / uvw[2]
    x, y = pixel_out
    height, width = depth.shape
    if not (0 <= x < width - 1 and 0 <= y < height - 1):
        return None, "outside_complete_bilinear_footprint", pixel_out
    ix, iy = int(x), int(y)
    corners = np.array([[ix, iy], [ix + 1, iy], [ix, iy + 1], [ix + 1, iy + 1]])
    values = depth[corners[:, 1], corners[:, 0]]
    usable = mask[corners[:, 1], corners[:, 0]] & np.isfinite(values) & (values > 0)
    if not usable.all():
        return None, "invalid_bilinear_corner", pixel_out
    dx, dy = x - ix, y - iy
    weights = np.array([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
    return (
        {
            "processed_pixel": pixel_out,
            "bilinear_corner_pixels": corners,
            "bilinear_corner_depths_m": values,
            "bilinear_weights": weights,
            "predicted_depth_m": float(np.sum(weights * values)),
        },
        None,
        pixel_out,
    )


def bbox(positions, width, height):
    if not len(positions):
        return None
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
    lower, upper = positions.min(axis=0), positions.max(axis=0)
    return {
        "minimum_pixel": lower.tolist(),
        "maximum_pixel": upper.tolist(),
        "axis_span_fraction": ((upper - lower) / [width, height]).tolist(),
        "fraction_denominator": [width, height],
    }


def losses(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return None
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "maximum": float(np.max(values)),
    }


def compare_record(audit, actual, expected, label, category, *, exact=False):
    """Check every expected field; independently computed fields define scope."""
    if isinstance(expected, dict):
        if not audit.check(isinstance(actual, dict), label + ": mapping", category):
            return
        for key, value in expected.items():
            if audit.check(key in actual, f"{label}.{key}: present", category):
                compare_record(audit, actual[key], value, f"{label}.{key}", category, exact=exact)
    elif isinstance(expected, (list, tuple, np.ndarray)):
        expected_array = np.asarray(expected)
        if expected_array.dtype.kind in "biuf" and not expected_array.dtype.hasobject:
            if exact or expected_array.dtype.kind in "biu":
                audit.exact_array(actual, expected, label, category)
            else:
                audit.close(actual, expected, label, category, bound=f"{category}_mixed_numeric")
        elif audit.check(
            isinstance(actual, (list, tuple)) and len(actual) == len(expected),
            label + ": sequence length",
            category,
        ):
            for i, value in enumerate(expected):
                compare_record(audit, actual[i], value, f"{label}[{i}]", category, exact=exact)
    elif isinstance(expected, (float, np.floating)) and not exact:
        audit.close(actual, expected, label, category, bound=f"{category}_mixed_numeric")
    else:
        audit.equal(actual, expected, label, category)


def check_pose(audit, pose, label):
    pose = np.asarray(pose, dtype=np.float64)
    audit.check(pose.shape == (4, 4) and np.isfinite(pose).all(), label + ": finite shape", "poses")
    audit.exact_array(pose[3], [0, 0, 0, 1], label + ": homogeneous row", "poses")
    audit.close(
        pose[:3, :3].T @ pose[:3, :3],
        np.eye(3),
        label + ": rotation orthogonality",
        "poses",
        atol=1e-6,
        rtol=0,
        bound="pose_orthogonality_matrix",
    )
    audit.close(
        np.linalg.det(pose[:3, :3]),
        1.0,
        label + ": rotation determinant",
        "poses",
        atol=1e-6,
        rtol=0,
        bound="pose_determinant",
    )


def load_geometry(directory, prefix):
    value = read_json(directory / f"{prefix}_audit.json")
    with np.load(directory / f"{prefix}_geometry.npz", allow_pickle=False) as arrays:
        retained = {key: arrays[key].copy() for key in arrays.files}
    points = np.asarray(retained["points_world"], dtype=np.float64)
    poses, observations = [], []
    for i in range(4):
        available = bool(retained[f"view_{i}_pose_available"])
        poses.append(retained[f"view_{i}_world_from_camera"] if available else None)
        observations.append((retained[f"view_{i}_point_indices"], retained[f"view_{i}_pixels"]))
    return {
        "audit": value,
        "points": points,
        "poses": poses,
        "observations": observations,
        "arrays": retained,
    }


def verify_graph(audit, directory, scene, geometry):
    data = geometry["audit"]
    points, poses = geometry["points"], geometry["poses"]
    label = directory.name + "/tracks"
    audit.equal(data["schema_version"], "rgb-track-geometry-v1", label + ": schema")
    compare_record(
        audit,
        data["settings"],
        {
            "maximum_features": 4000,
            "ratio_threshold": 0.75,
            "epipolar_max_error_pixels": 2.0,
            "minimum_triangulation_angle_degrees": 1.0,
            "maximum_reprojection_error_pixels": 2.0,
            "random_seed": 270071,
            "ransac_iterations": 1000,
            "ransac_confidence": 0.999,
            "minimum_pose_inliers": 12,
            "refinement_max_iterations": 30,
            "refinement_epsilon": 1e-8,
            "opencv_threads": 1,
            "partition": {
                "schema": "printforge-track-split-v1",
                "rebalancing": False,
                "assignment_before_pose_or_depth_fitting": True,
            },
        },
        label + "/settings",
        "frozen_settings",
        exact=True,
    )
    for policy_name in (
        "reference_depth_or_xyz_used",
        "additional_view_pose_inputs",
        "metric_scale_verified",
        "physical_scale_verified",
    ):
        audit.equal(data[policy_name], False, label + ": " + policy_name)
    audit.equal(len(data["features"]), 4, label + ": four feature sets", "graph")
    features = [
        np.asarray(value["pixels"], dtype=np.float64).reshape(-1, 2) for value in data["features"]
    ]
    images = data["inputs"]["images"]
    cameras = data["inputs"]["camera_intrinsics"]
    matrices = [matrix(camera) for camera in cameras]
    expected_anchor = [
        np.eye(4),
        relative_pose(data["inputs"]["anchor_poses"][1], data["inputs"]["anchor_poses"][0]),
    ]
    for i in range(4):
        image = images[i]
        path = directory / "inputs" / f"rgb_{i}.png"
        audit.equal(audit.bundle(path), image["sha256"], f"{label}: RGB {i} SHA", "byte_binding")
        audit.equal(
            path.stat().st_size, image["size_bytes"], f"{label}: RGB {i} bytes", "byte_binding"
        )
        audit.equal(
            data["features"][i]["feature_count"],
            len(features[i]),
            f"{label}: feature {i} count",
            "graph",
        )
        audit.check(np.isfinite(features[i]).all(), f"{label}: feature {i} finite", "graph")
        audit.check(
            np.all(
                (features[i][:, 0] >= 0)
                & (features[i][:, 0] < cameras[i]["width"])
                & (features[i][:, 1] >= 0)
                & (features[i][:, 1] < cameras[i]["height"])
            ),
            f"{label}: feature {i} image bounds",
            "graph",
        )
        if poses[i] is not None:
            check_pose(audit, poses[i], f"{label}: pose {i}")
            audit.close(
                poses[i],
                data["output"]["camera_poses"][i],
                f"{label}: pose {i} NPZ/JSON",
                "poses",
                bound="pose_matrix",
            )
        else:
            audit.equal(
                data["output"]["camera_poses"][i],
                None,
                f"{label}: pose {i} unavailable NPZ/JSON",
                "poses",
            )
        if i < 2:
            audit.close(
                poses[i],
                expected_anchor[i],
                f"{label}: normalized anchor {i}",
                "poses",
                bound="pose_matrix",
            )
            audit.close(
                data["normalized_anchor_poses"][i],
                expected_anchor[i],
                f"{label}: normalized anchor {i} audit",
                "poses",
                bound="pose_matrix",
            )
    audit.close(
        data["anchor_baseline_m"],
        np.linalg.norm(expected_anchor[1][:3, 3]),
        label + ": supplied metric baseline",
        "poses",
        bound="baseline_m",
    )
    pair_order = [[i, j] for i in range(4) for j in range(i + 1, 4)]
    audit.equal(
        [row["view_indices"] for row in data["pair_matches"]],
        pair_order,
        label + ": exactly six pairs",
        "graph",
    )
    edges = []
    for record in data["pair_matches"]:
        i, j = record["view_indices"]
        pairs = np.asarray(record["matches"], dtype=np.int64).reshape(-1, 2)
        audit.equal(
            record["reciprocal_match_count"], len(pairs), f"{label}: pair {i}/{j} count", "graph"
        )
        audit.equal(
            record["first_descriptor_count"],
            len(features[i]),
            f"{label}: pair {i}/{j} full first features",
            "graph",
        )
        audit.equal(
            record["second_descriptor_count"],
            len(features[j]),
            f"{label}: pair {i}/{j} full second features",
            "graph",
        )
        audit.equal(
            len(record["distances"]), len(pairs), f"{label}: pair {i}/{j} distances", "graph"
        )
        audit.check(
            np.all(
                (pairs[:, 0] >= 0)
                & (pairs[:, 0] < len(features[i]))
                & (pairs[:, 1] >= 0)
                & (pairs[:, 1] < len(features[j]))
            ),
            f"{label}: pair {i}/{j} feature indices",
            "graph",
        )
        audit.equal(
            len(np.unique(pairs[:, 0])),
            len(pairs),
            f"{label}: pair {i}/{j} reciprocal first uniqueness",
            "graph",
        )
        audit.equal(
            len(np.unique(pairs[:, 1])),
            len(pairs),
            f"{label}: pair {i}/{j} reciprocal second uniqueness",
            "graph",
        )
        edges.extend([((i, int(a)), (j, int(b))) for a, b in pairs])
    components = connected_components(edges)
    edge_set = set(edges)
    records, candidates = [], []
    for component_index, nodes in enumerate(components):
        present = Counter(view for view, _ in nodes)
        repeated = sorted(view for view, count in present.items() if count > 1)
        mapping = dict(nodes)
        has_anchors = not repeated and 0 in mapping and 1 in mapping
        direct = has_anchors and ((0, mapping[0]), (1, mapping[1])) in edge_set
        status = (
            "rejected_repeated_view"
            if repeated
            else "anchor_candidate"
            if has_anchors
            else "no_anchor_pair"
        )
        component_edges = sorted(edge for edge in edge_set if edge[0] in nodes)
        records.append(
            {
                "component_index": component_index,
                "nodes": [list(node) for node in nodes],
                "edges": [[list(a), list(b)] for a, b in component_edges],
                "status": status,
                "repeated_views": repeated,
                "direct_anchor_edge": bool(direct),
            }
        )
        if has_anchors:
            candidates.append(
                {
                    "component_index": component_index,
                    "nodes": nodes,
                    "mapping": mapping,
                    "direct_anchor_edge": bool(direct),
                }
            )
    candidates.sort(key=lambda row: (row["mapping"][0], row["mapping"][1]))
    graph_record = {
        "node_count": len({node for edge in edge_set for node in edge}),
        "edge_count": len(edge_set),
        "component_count": len(records),
        "conflicting_component_count": sum(bool(row["repeated_views"]) for row in records),
        "anchor_candidate_count": len(candidates),
        "transitive_anchor_candidate_count": sum(
            not row["direct_anchor_edge"] for row in candidates
        ),
        "components": records,
    }
    compare_record(audit, data["graph"], graph_record, label + "/graph", "graph", exact=True)
    accepted, reconstructed, triangulation_rows = [], [], []
    counts = {
        name: 0
        for name in (
            "epipolar_pass_count",
            "finite_dlt_count",
            "positive_depth_count",
            "triangulation_angle_pass_count",
        )
    }
    epipolar_indices, candidate_indices = [], []
    for n, track in enumerate(candidates):
        pair = [track["mapping"][i] for i in range(2)]
        point, result = anchor_gate(
            features[0][pair[0]],
            features[1][pair[1]],
            matrices[0],
            matrices[1],
            expected_anchor[0],
            expected_anchor[1],
        )
        if result == "epipolar":
            continue
        counts["epipolar_pass_count"] += 1
        epipolar_indices.append(n)
        if result == "dlt":
            continue
        counts["finite_dlt_count"] += 1
        if result == "positive_depth":
            continue
        counts["positive_depth_count"] += 1
        if result == "angle":
            continue
        counts["triangulation_angle_pass_count"] += 1
        if result == "reprojection":
            continue
        accepted.append(track)
        reconstructed.append(point)
        triangulation_rows.append(result)
        candidate_indices.append(n)
    reconstructed = np.asarray(reconstructed, dtype=np.float64).reshape(-1, 3)
    audit.close(
        points,
        reconstructed,
        label + ": all retained landmarks independently triangulated",
        "triangulation",
        atol=1e-8,
        rtol=1e-10,
        bound="independent_dlt_m",
    )
    compare_record(
        audit,
        data["triangulation"],
        {
            "candidate_count": len(candidates),
            **counts,
            "landmark_count": len(accepted),
            "candidate_anchor_keypoint_indices": [
                [row["mapping"][i] for i in range(2)] for row in candidates
            ],
            "candidate_component_indices": [row["component_index"] for row in candidates],
            "epipolar_pass_candidate_indices": epipolar_indices,
            "accepted_candidate_indices": candidate_indices,
            "accepted_component_indices": [row["component_index"] for row in accepted],
            "accepted_anchor_keypoint_indices": [
                [row["mapping"][i] for i in range(2)] for row in accepted
            ],
            "accepted_triangulation_angles_degrees": [
                row["angle_degrees"] for row in triangulation_rows
            ],
            "accepted_reprojection_errors_pixels": [
                row["reprojection_errors_pixels"].tolist() for row in triangulation_rows
            ],
        },
        label + "/triangulation",
        "triangulation",
    )
    track_records, partition_records = [], []
    for point_index, track in enumerate(accepted):
        track_records.append(
            {
                "point_index": point_index,
                "component_index": track["component_index"],
                "nodes": [list(node) for node in track["nodes"]],
                "direct_anchor_edge": track["direct_anchor_edge"],
            }
        )
        payload = {
            "schema": "printforge-track-split-v1",
            "anchor_image_ids": [row["image_id"] for row in images[:2]],
            "anchor_image_sha256": [row["sha256"] for row in images[:2]],
            "anchor_keypoint_indices": [track["mapping"][i] for i in range(2)],
        }
        digest = hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()
        role = "validation" if int(digest[:8], 16) % 3 == 0 else "fit"
        partition_records.append(
            {"point_index": point_index, "payload": payload, "sha256": digest, "role": role}
        )
    compare_record(
        audit,
        data["accepted_tracks"],
        track_records,
        label + "/accepted_tracks",
        "graph",
        exact=True,
    )
    fit = np.asarray([row["role"] == "fit" for row in partition_records], dtype=bool)
    audit.exact_array(
        geometry["arrays"]["fit_mask"], fit, label + ": NPZ frozen fit mask", "partition"
    )
    partition = {
        "schema": "printforge-track-split-v1",
        "entries": partition_records,
        "sha256": hashlib.sha256(canonical(partition_records).encode("utf-8")).hexdigest(),
        "fit_point_indices": np.flatnonzero(fit).tolist(),
        "validation_point_indices": np.flatnonzero(~fit).tolist(),
        "fit_count": int(fit.sum()),
        "validation_count": int((~fit).sum()),
        "rebalanced": False,
    }
    compare_record(
        audit, data["partition"], partition, label + "/partition", "partition", exact=True
    )
    for i in range(4):
        indices = np.array(
            [p for p, track in enumerate(accepted) if i in track["mapping"]], dtype=int
        )
        keypoints = np.array([accepted[p]["mapping"][i] for p in indices], dtype=int)
        pixels = features[i][keypoints]
        stored_indices, stored_pixels = geometry["observations"][i]
        audit.exact_array(
            stored_indices, indices, f"{label}: view {i} complete observation IDs", "partition"
        )
        audit.exact_array(
            stored_pixels, pixels, f"{label}: view {i} exact observation pixels", "partition"
        )
        view = data["views"][i]
        fit_indices = indices[fit[indices]]
        heldout_indices = indices[~fit[indices]]
        compare_record(
            audit,
            view,
            {
                "observation_count": len(indices),
                "observation_point_indices": indices.tolist(),
                "observation_keypoint_indices": keypoints.tolist(),
                "fit_candidate_point_indices": fit_indices.tolist(),
                "validation_point_indices": heldout_indices.tolist(),
                "pose_fit_partition": "supplied_anchor" if i < 2 else "fit_only",
                "returned_observation_selection": "all_descriptor_tracks",
            },
            f"{label}/view{i}",
            "partition",
            exact=True,
        )
        inliers = np.asarray(view["accepted_point_indices"], dtype=int)
        audit.check(
            set(inliers) <= set(fit_indices),
            f"{label}: view {i} inliers strictly fit-only",
            "partition",
        )
        audit.check(
            not (set(inliers) & set(heldout_indices)),
            f"{label}: view {i} inlier/heldout disjoint",
            "partition",
        )
        if i >= 2:
            audit.equal(
                view["candidate_correspondence_count"],
                len(fit_indices),
                f"{label}: view {i} exact PnP training count",
                "poses",
            )
            if poses[i] is not None:
                observation_lookup = {
                    int(p): pixel for p, pixel in zip(indices, pixels, strict=True)
                }
                inlier_pixels = np.asarray([observation_lookup[int(p)] for p in inliers]).reshape(
                    -1, 2
                )
                predicted, z = project(points[inliers], poses[i], matrices[i])
                errors = np.linalg.norm(predicted - inlier_pixels, axis=1)
                audit.check(
                    len(inliers) >= 12 and np.all(z > 0) and np.all(errors <= 2.0),
                    f"{label}: view {i} actual finalized PnP support",
                    "poses",
                )
                audit.close(
                    view["reprojection_errors_pixels"],
                    errors,
                    f"{label}: view {i} finalized PnP errors",
                    "poses",
                    bound="pose_reprojection_px",
                )
                audit.equal(
                    view["validated_inlier_count"],
                    len(inliers),
                    f"{label}: view {i} finalized PnP count",
                    "poses",
                )
            else:
                audit.equal(
                    view["status"], "unavailable", f"{label}: view {i} missing pose status", "poses"
                )
                audit.equal(
                    len(inliers), 0, f"{label}: view {i} unavailable pose has no inliers", "poses"
                )
    geometry["fit"] = fit
    geometry["cameras"] = cameras
    geometry["matrices"] = matrices
    return {
        "features": [len(row) for row in features],
        "pair_matches": len(edges),
        "graph_components": len(components),
        "conflicting_components": graph_record["conflicting_component_count"],
        "anchor_candidates": len(candidates),
        "landmarks": len(accepted),
        "transitive_landmarks": sum(not row["direct_anchor_edge"] for row in accepted),
        "fit_landmarks": int(fit.sum()),
        "validation_landmarks": int((~fit).sum()),
        "additional_poses_available": sum(pose is not None for pose in poses[2:]),
        "pose_solver_independently_rerun": False,
        "feature_detector_and_descriptor_matches_independently_rerun": False,
    }


def support_statistics(supports):
    if not supports:
        return None
    ratios = np.asarray([row["ratio"] for row in supports], dtype=np.float64)
    logs = np.asarray([row["log_ratio"] for row in supports], dtype=np.float64)
    return {
        "mean_ratio": float(np.mean(ratios)),
        "median_ratio": float(np.median(ratios)),
        "mean_log_ratio": float(np.mean(logs)),
        "median_log_ratio": float(np.median(logs)),
        "log_ratio_standard_deviation": float(np.std(logs)),
        "log_ratio_median_absolute_deviation": float(np.median(np.abs(logs - np.median(logs)))),
        "minimum_ratio": float(np.min(ratios)),
        "maximum_ratio": float(np.max(ratios)),
    }


def independent_samples(view, indices, pixels, original, processed, *, points=None, pose=None):
    supports, rejected = [], []
    original_k, processed_k = matrix(original), matrix(processed)
    for point_index, pixel in zip(indices, pixels, strict=True):
        base = {"point_index": int(point_index), "original_pixel": np.asarray(pixel).tolist()}
        if not (0 <= pixel[0] < original["width"] and 0 <= pixel[1] < original["height"]):
            rejected.append({**base, "reason": "outside_original_image"})
            continue
        sample, reason, mapped = sample_depth(
            view["depth"], view["valid_mask"], pixel, original_k, processed_k
        )
        base["processed_pixel"] = mapped.tolist()
        # The production fit's geometric positivity gate precedes corner
        # validity, but follows the fixed footprint-bounds gate.
        target_z = None
        if points is not None:
            target_z = float((np.asarray(points[point_index]) - pose[:3, 3]) @ pose[:3, 2])
            if reason != "outside_complete_bilinear_footprint" and target_z <= 0:
                rejected.append({**base, "reason": "nonpositive_triangulated_camera_z"})
                continue
        if reason is not None:
            rejected.append({**base, "reason": reason})
            continue
        value = {
            **base,
            **{
                key: val.tolist() if isinstance(val, np.ndarray) else val
                for key, val in sample.items()
            },
        }
        if target_z is not None:
            predicted = sample["predicted_depth_m"]
            value.update(
                triangulated_camera_z_m=target_z,
                ratio=target_z / predicted,
                log_ratio=float(np.log(target_z) - np.log(predicted)),
            )
        supports.append(value)
    return supports, rejected


def independent_fit(view, indices, pixels, original, processed, points, pose, *, legacy=False):
    record = {
        "candidate_point_indices": indices.tolist(),
        "candidate_count": len(indices),
        "support_count": 0,
        "supports": [],
        "rejected_supports": [],
        "bbox": None,
        "statistics": None,
        "scale_factor": 1.0,
    }
    if pose is None:
        record["status"] = "unchanged_pose_unavailable" if legacy else "unavailable_pose"
        record["rejected_supports"] = [
            {
                "point_index": int(point),
                "original_pixel": pixel.tolist(),
                "reason": "sparse_pose_unavailable" if legacy else "track_pose_unavailable",
            }
            for point, pixel in zip(indices, pixels, strict=True)
        ]
        return record
    supports, rejected = independent_samples(
        view, indices, pixels, original, processed, points=points, pose=np.asarray(pose)
    )
    positions = [row["processed_pixel"] for row in supports]
    coverage = bbox(positions, processed["width"], processed["height"])
    statistics = support_statistics(supports)
    record.update(
        support_count=len(supports),
        supports=supports,
        rejected_supports=rejected,
        bbox=coverage,
        statistics=statistics,
    )
    if len(supports) < 12:
        record["status"] = (
            "unchanged_insufficient_support" if legacy else "insufficient_fit_support"
        )
    elif min(coverage["axis_span_fraction"]) < 0.1:
        record["status"] = (
            "unchanged_insufficient_coverage" if legacy else "insufficient_fit_coverage"
        )
    else:
        record["status"] = "calibrated"
        record["scale_factor"] = exp(statistics["median_log_ratio"])
    return record


def independent_projection(points, indices, pixels, pose, camera):
    projected, depths = project(points[indices], pose, matrix(camera))
    rows, errors = [], []
    for point, observed, xy, z in zip(indices, pixels, projected, depths, strict=True):
        positive = bool(z > 0)
        value = None if not positive else float(np.linalg.norm(xy - observed))
        if positive:
            errors.append(value)
        rows.append(
            {
                "point_index": int(point),
                "original_pixel": observed.tolist(),
                "triangulated_camera_z_m": float(z),
                "positive": positive,
                "projected_pixel": xy.tolist() if positive else None,
                "reprojection_error_pixels": value,
            }
        )
    all_positive = bool(len(indices) and len(errors) == len(indices))
    return {
        "observation_count": len(indices),
        "positive_count": len(errors),
        "all_positive": all_positive,
        "rows": rows,
        "errors_pixels": losses(errors) if all_positive else None,
    }


def independent_validation(
    view, indices, pixels, original, processed, points, source_pose, candidate_pose, factor
):
    samples, rejected = independent_samples(view, indices, pixels, original, processed)
    source_errors, candidate_errors, rows = [], [], []
    k_inv = np.linalg.inv(matrix(processed))
    for sample in samples:
        ray = k_inv @ np.append(sample["processed_pixel"], 1.0)
        local = ray * sample["predicted_depth_m"]
        before = source_pose[:3, :3] @ local + source_pose[:3, 3]
        after = candidate_pose[:3, :3] @ (local * factor) + candidate_pose[:3, 3]
        target = points[sample["point_index"]]
        before_error, after_error = (
            float(np.linalg.norm(value - target)) for value in (before, after)
        )
        rows.append(
            {
                **sample,
                "triangulated_world_point_m": target.tolist(),
                "source_world_point_m": before.tolist(),
                "candidate_world_point_m": after.tolist(),
                "source_world_residual_m": before_error,
                "candidate_world_residual_m": after_error,
            }
        )
        source_errors.append(before_error)
        candidate_errors.append(after_error)
    return {
        "candidate_point_indices": indices.tolist(),
        "candidate_count": len(indices),
        "support_count": len(samples),
        "rejected_supports": rejected,
        "bbox": bbox(
            [row["processed_pixel"] for row in samples], processed["width"], processed["height"]
        ),
        "world_residuals": {
            "rows": rows,
            "source": losses(source_errors),
            "candidate": losses(candidate_errors),
        },
        "source_landmark_projection": independent_projection(
            points, indices, pixels, source_pose, original
        ),
        "candidate_landmark_projection": independent_projection(
            points, indices, pixels, candidate_pose, original
        ),
    }


def independent_decision(fit, validation, pose_available):
    """Evaluate the frozen rule directly; no evaluator fields enter here."""
    old = validation["world_residuals"]["source"]
    new = validation["world_residuals"]["candidate"]
    old_projection = validation["source_landmark_projection"]
    new_projection = validation["candidate_landmark_projection"]
    old_reprojection = old_projection["errors_pixels"]
    new_reprojection = new_projection["errors_pixels"]
    comparable = old_projection["all_positive"]
    sufficient_coverage = (
        validation["bbox"] is not None and min(validation["bbox"]["axis_span_fraction"]) >= 0.1
    )

    def improves(statistic):
        if old is None or new is None:
            return False
        return new[statistic] <= 0.9 * old[statistic] and old[statistic] - new[statistic] >= 1e-6

    gates = {
        "pose_available": pose_available,
        "fit_support_and_coverage": fit["status"] == "calibrated",
        "validation_support_sufficient": validation["support_count"] >= 6,
        "validation_coverage_sufficient": sufficient_coverage,
        "candidate_all_validation_landmarks_positive": new_projection["all_positive"],
        "candidate_validation_reprojection_bounded": (
            new_reprojection is not None and new_reprojection["p90"] <= 2.0
        ),
        "validation_reprojection_not_worse": (
            new_reprojection is not None
            and (not comparable or new_reprojection["p90"] <= old_reprojection["p90"])
        ),
        "validation_mean_world_improves": improves("mean"),
        "validation_median_world_improves": improves("median"),
        "validation_p90_world_not_worse": (
            old is not None and new is not None and new["p90"] <= old["p90"]
        ),
    }
    return {
        "accepted": all(gates.values()),
        "gates": gates,
        "rejection_reasons": [key for key, value in gates.items() if not value],
        "source_reprojection_comparison_applied": comparable,
    }


def verify_acceptance(audit, scene_label, family, source_views, processed, geometry, record):
    label = f"{scene_label}/{family}/acceptance"
    compare_record(
        audit,
        record,
        {
            "method": "rgb-track-heldout-joint-correction-v1",
            "length_unit": "meter",
            "fit_only_candidate": True,
            "validation_refit": False,
            "reference_depth_or_xyz_used": False,
            "dense_accuracy_certified": False,
            "metric_scale_verified": False,
            "physical_scale_verified": False,
            "track_partition": geometry["audit"]["partition"],
            "track_audit_sha256": hashlib.sha256(
                canonical(geometry["audit"]).encode("utf-8")
            ).hexdigest(),
        },
        label,
        "acceptance_binding",
        exact=True,
    )
    compare_record(
        audit,
        record["settings"],
        {
            "minimum_fit_support": 12,
            "minimum_validation_support": 6,
            "minimum_axis_span_fraction": 0.1,
            "required_mean_world_residual_ratio": 0.9,
            "required_median_world_residual_ratio": 0.9,
            "minimum_absolute_world_improvement_m": 1e-6,
            "world_p90_must_not_increase": True,
            "percentile_method": "linear",
            "maximum_validation_reprojection_p90_pixels": 2.0,
            "all_validation_landmarks_must_have_positive_candidate_camera_z": True,
            "reprojection_not_worse_when_all_source_projections_positive": True,
            "validation_candidate_filtering": False,
            "validation_refit": False,
            "scale_deadband": None,
            "silent_clamping": False,
            "reference_depth_or_xyz_used": False,
            "dense_accuracy_certified": False,
            "metric_scale_verified": False,
            "physical_scale_verified": False,
        },
        label + "/settings",
        "acceptance_binding",
        exact=True,
    )
    results = []
    for i in range(4):
        view = source_views[i]
        old_pose = view["world_from_camera"]
        available = geometry["poses"][i] is not None
        proposed_pose = geometry["poses"][i] if available else old_pose
        indices, pixels = geometry["observations"][i]
        fit_mask = geometry["fit"][indices]
        fit_indices, heldout_indices = indices[fit_mask], indices[~fit_mask]
        fit = independent_fit(
            view,
            fit_indices,
            pixels[fit_mask],
            geometry["cameras"][i],
            processed[i],
            geometry["points"],
            geometry["poses"][i],
        )
        validation = independent_validation(
            view,
            heldout_indices,
            pixels[~fit_mask],
            geometry["cameras"][i],
            processed[i],
            geometry["points"],
            old_pose,
            proposed_pose,
            fit["scale_factor"],
        )
        decision = independent_decision(fit, validation, available)
        actual_view = record["views"][i]
        expected_view = {
            "view_index": i,
            "image_id": view["image_id"],
            "source_world_from_camera": old_pose.tolist(),
            "proposed_world_from_camera": proposed_pose.tolist(),
            "pose_available": available,
            "fit": fit,
            "validation": validation,
            "decision": decision,
            "accepted": decision["accepted"],
            "candidate_scale_factor": fit["scale_factor"],
            "guarded_scale_factor": fit["scale_factor"] if decision["accepted"] else 1.0,
            "status": "accepted_joint_correction" if decision["accepted"] else "retained_source",
        }
        compare_record(audit, actual_view, expected_view, f"{label}/view{i}", "acceptance")
        audit.equal(
            actual_view["decision"],
            decision,
            f"{label}: view {i} exact independent decision",
            "decisions",
        )
        sampled_fit = {row["point_index"] for row in fit["supports"]}
        sampled_validation = {row["point_index"] for row in validation["world_residuals"]["rows"]}
        audit.check(
            not (sampled_fit & sampled_validation),
            f"{label}: view {i} sampled partitions disjoint",
            "partition",
        )
        audit.check(
            sampled_fit <= set(fit_indices) and sampled_validation <= set(heldout_indices),
            f"{label}: view {i} sample roles never reassigned",
            "partition",
        )
        results.append(
            {
                "view_index": i,
                "pose_available": available,
                "fit_status": fit["status"],
                "fit_count": fit["support_count"],
                "heldout_count": validation["support_count"],
                "heldout_pose_count": len(heldout_indices),
                "candidate_factor": fit["scale_factor"],
                "accepted": decision["accepted"],
                "rejection_reasons": decision["rejection_reasons"],
                "source_world_residual_m": validation["world_residuals"]["source"],
                "candidate_world_residual_m": validation["world_residuals"]["candidate"],
                "proposed_pose": proposed_pose,
            }
        )
    return results


def read_source_views(path, report):
    result = []
    with np.load(path, allow_pickle=False) as arrays:
        for i, view in enumerate(report["output_views"]):
            result.append(
                {
                    "image_id": view["image_id"],
                    **{
                        name: arrays[f"view_{i}_{name}"].copy()
                        for name in (
                            "depth",
                            "pointmap",
                            "confidence",
                            "valid_mask",
                            "intrinsics",
                            "world_from_camera",
                        )
                    },
                }
            )
    return result


def scaled_family(raw, factor):
    result = []
    centre = np.asarray(raw[0]["world_from_camera"][:3, 3], dtype=np.float64)
    for view in raw:
        copied = {
            key: np.asarray(value, dtype=np.float64).copy()
            if isinstance(value, np.ndarray)
            else value
            for key, value in view.items()
        }
        if factor != 1.0:
            copied["depth"] *= factor
            copied["pointmap"] = centre + factor * (copied["pointmap"] - centre)
            copied["world_from_camera"][:3, 3] = centre + factor * (
                copied["world_from_camera"][:3, 3] - centre
            )
        result.append(copied)
    return result


def verify_family(audit, directory, scene, family, geometry, sparse, expected_provenance=None):
    label = f"{directory.name}/{family}"
    source_record = scene["source_cases"][family]
    original_path = directory / f"{family}_source_predictions.npz"
    report_path = directory / f"{family}_source_report.json"
    source_digest = audit.bundle(original_path, source_record["retained_prediction_bundle"])
    audit.bundle(report_path, source_record["source_report_bundle"])
    audit.bundle(
        directory / f"{family}_source_evaluation.npz", source_record["retained_evaluation_bundle"]
    )
    report = read_json(report_path)
    if expected_provenance is not None:
        for key in ("source_commit", "checkout_commit", "python_package_sha256", "github_run_url"):
            audit.equal(
                report["provenance"][key],
                expected_provenance[key],
                f"{label}: same-run source provenance {key}",
                "byte_binding",
            )
        audit.equal(
            report["model_metadata"]["input_sha256"],
            [image["sha256"] for image in geometry["audit"]["inputs"]["images"]],
            f"{label}: same exact RGB bytes used for model and geometry",
            "byte_binding",
        )
        audit.equal(
            [view["image_id"] for view in report["output_views"]],
            [image["image_id"] for image in geometry["audit"]["inputs"]["images"]],
            f"{label}: same ordered image identities",
            "byte_binding",
        )
    raw = read_source_views(original_path, report)
    source_baseline = float(
        np.linalg.norm(
            np.asarray(raw[1]["world_from_camera"][:3, 3], dtype=np.float64)
            - np.asarray(raw[0]["world_from_camera"][:3, 3], dtype=np.float64)
        )
    )
    factor = scene["metric_inputs"]["baseline_m"] / source_baseline if family == "baseline" else 1.0
    source = scaled_family(raw, factor)
    processed = []
    for k, view in zip(
        report["model_metadata"]["processed_input_intrinsics"], report["output_views"], strict=True
    ):
        k = np.asarray(k, dtype=np.float64)
        processed.append(
            {
                "fx": k[0, 0],
                "fy": k[1, 1],
                "cx": k[0, 2],
                "cy": k[1, 2],
                "width": view["width"],
                "height": view["height"],
                "model": "PINHOLE",
                "distortion": [],
            }
        )
    external = geometry["audit"]["inputs"]["anchor_poses"]
    hard_poses = [
        np.eye(4),
        relative_pose(external[1], external[0]),
        relative_pose(source[2]["world_from_camera"], source[0]["world_from_camera"]),
        relative_pose(source[3]["world_from_camera"], source[0]["world_from_camera"]),
    ]
    hard_views = [
        {
            **view,
            "world_from_camera": hard_poses[i],
            "intrinsics": matrix(processed[i]),
            "pointmap": pinhole_world(view["depth"], matrix(processed[i]), hard_poses[i]),
        }
        for i, view in enumerate(source)
    ]
    decisions = verify_acceptance(
        audit,
        directory.name,
        family,
        hard_views,
        processed,
        geometry,
        scene["track_acceptance"][family],
    )
    sparse_factors = []
    for i in range(4):
        indices, pixels = sparse["observations"][i]
        fitted = independent_fit(
            source[i],
            indices,
            pixels,
            geometry["cameras"][i],
            processed[i],
            sparse["points"],
            sparse["poses"][i],
            legacy=True,
        )
        expected_fit = {
            key: value for key, value in fitted.items() if key != "candidate_point_indices"
        }
        compare_record(
            audit,
            scene["depth_calibration"][family]["views"][i],
            expected_fit,
            f"{label}/legacy_sparse_fit/view{i}",
            "legacy_calibration",
        )
        sparse_factors.append(fitted["scale_factor"])
    cases_checked = 0
    for stage in STAGES:
        scenario = f"{family}_{stage}_518_4v"
        case_dir = directory / scenario
        case = scene["cases"][scenario]
        audit.equal(
            read_json(case_dir / "case.json"),
            case,
            f"{label}/{stage}: case JSON binding",
            "byte_binding",
        )
        audit.bundle(case_dir / "case.json")
        audit.bundle(case_dir / "predictions.npz", case["bundle"])
        audit.equal(
            case["source_prediction_sha256"],
            source_digest,
            f"{label}/{stage}: source SHA binding",
            "byte_binding",
        )
        metadata = case["metadata"]
        for verification in ("metric_scale_verified", "physical_scale_verified"):
            audit.equal(
                metadata.get(verification, False),
                False,
                f"{label}/{stage}: {verification}",
                "derived",
            )
        if family == "baseline":
            audit.close(
                metadata["metric_scale_calibration"]["scale_factor"],
                factor,
                f"{label}/{stage}: baseline factor",
                "derived",
                bound="baseline_scale_factor",
            )
        if stage.startswith("track_"):
            audit.equal(
                metadata["geometry_refinement"]["provenance"]["track_acceptance"],
                scene["track_acceptance"][family],
                f"{label}/{stage}: acceptance provenance binding",
                "byte_binding",
            )
        with np.load(case_dir / "predictions.npz", allow_pickle=False) as arrays:
            for i in range(4):
                row = decisions[i]
                if stage == "learned":
                    expected = source[i]
                else:
                    pose, scale = hard_poses[i], 1.0
                    if stage in ("sparse_pose", "sparse_depth"):
                        pose = sparse["poses"][i] if sparse["poses"][i] is not None else pose
                        scale = sparse_factors[i] if stage == "sparse_depth" else 1.0
                    elif stage in ("track_pose", "track_depth_candidate", "track_guarded"):
                        selected = stage != "track_guarded" or row["accepted"]
                        if selected:
                            pose = row["proposed_pose"]
                            scale = row["candidate_factor"] if stage != "track_pose" else 1.0
                    k = matrix(processed[i])
                    depth = source[i]["depth"] * scale
                    expected = {
                        **source[i],
                        "world_from_camera": pose,
                        "intrinsics": k,
                        "depth": depth,
                        "pointmap": pinhole_world(depth, k, pose),
                    }
                for key in ("confidence", "valid_mask"):
                    audit.exact_array(
                        arrays[f"view_{i}_{key}"],
                        raw[i][key],
                        f"{label}/{stage}/view{i}: exact {key}",
                        "derived",
                    )
                for key in ("depth", "pointmap", "world_from_camera", "intrinsics"):
                    audit.close(
                        arrays[f"view_{i}_{key}"],
                        expected[key],
                        f"{label}/{stage}/view{i}: independent {key}",
                        "derived",
                        bound=f"derived_{key}",
                    )
                audit.equal(
                    case["output_views"][i]["image_id"],
                    raw[i]["image_id"],
                    f"{label}/{stage}/view{i}: source identity",
                    "derived",
                )
                audit.close(
                    case["output_views"][i]["world_from_camera"],
                    expected["world_from_camera"],
                    f"{label}/{stage}/view{i}: declared pose",
                    "derived",
                    bound="derived_pose_metadata",
                )
                audit.close(
                    matrix(case["output_views"][i]["intrinsics"]),
                    expected["intrinsics"],
                    f"{label}/{stage}/view{i}: declared K",
                    "derived",
                    bound="derived_intrinsics_metadata",
                )
                if stage == "track_guarded" and not row["accepted"]:
                    with np.load(
                        directory / f"{family}_hard_pair_518_4v" / "predictions.npz",
                        allow_pickle=False,
                    ) as original_arrays:
                        for key in (
                            "depth",
                            "pointmap",
                            "world_from_camera",
                            "intrinsics",
                            "confidence",
                            "valid_mask",
                        ):
                            audit.exact_array(
                                arrays[f"view_{i}_{key}"],
                                original_arrays[f"view_{i}_{key}"],
                                f"{label}/guarded/view{i}: exact rejected source {key}",
                                "fallback",
                            )
        cases_checked += 1
    return {
        "baseline_factor": factor,
        "derived_cases": cases_checked,
        "views": [
            {key: value for key, value in row.items() if key != "proposed_pose"}
            for row in decisions
        ],
    }


def verify_artifact(root, expected_source_commit=None, expected_run_id=None):
    started = perf_counter()
    root = Path(root).resolve()
    audit = Audit()
    result = {
        "schema_version": "printforge-phase27-independent-track-audit-v1",
        "root": str(root),
        "project_implementation_imported": False,
        "sensor_depth_or_xyz_arrays_loaded": False,
        "feature_matching_and_pose_solver_independently_rerun": False,
        "dense_geometry_accuracy_certified": False,
    }
    try:
        report_path = root / "report.json"
        audit.bundle(report_path)
        report = read_json(report_path)
        result["source_commit"] = report["provenance"]["source_commit"]
        result["checkout_commit"] = report["provenance"]["checkout_commit"]
        result["github_run_url"] = report["provenance"]["github_run_url"]
        result["protocol_sha256"] = report["protocol_sha256"]
        audit.equal(report["passed"], True, "complete original run")
        audit.equal(
            report["model_inference_executed_in_this_job"], False, "no new foundation inference"
        )
        audit.equal(
            hashlib.sha256(canonical(report["protocol"]).encode("utf-8")).hexdigest(),
            report["protocol_sha256"],
            "canonical frozen protocol digest",
            "byte_binding",
        )
        audit.equal(set(report["scenes"]), set(SCENES), "complete scene inventory")
        audit.equal(len(report["source_inventory"]), 24, "complete inherited source inventory")
        compare_record(
            audit,
            report["source_validation"],
            {
                "validated_source_conditions": 24,
                "validated_prediction_reference_npz_count": 48,
                "all_sources_match_current_package_commit_checkout_and_run": True,
                "all_native_rgb_time_pose_inputs_and_tensors_verified": True,
                "all_original_sensor_bundles_verified": True,
            },
            "inherited source validation declarations",
            "source_validation",
            exact=True,
        )
        if expected_source_commit is not None:
            audit.equal(
                result["source_commit"], expected_source_commit, "expected production source"
            )
        if expected_run_id is not None:
            audit.equal(
                result["github_run_url"].rstrip("/").split("/")[-1],
                str(expected_run_id),
                "expected current workflow run",
            )
        for scene_id in SCENES:
            directory = root / "scenes" / scene_id
            audit.bundle(directory / "scene.json")
            scene = read_json(directory / "scene.json")
            audit.equal(
                scene,
                report["scenes"][scene_id],
                f"{scene_id}: report/scene identity",
                "byte_binding",
            )
            expected_cases = {f"{family}_{stage}_518_4v" for family in FAMILIES for stage in STAGES}
            audit.equal(
                set(scene["cases"]), expected_cases, f"{scene_id}: exact seven-stage families"
            )
            geometry, sparse = load_geometry(directory, "track"), load_geometry(directory, "sparse")
            for prefix, value in (("track", geometry), ("sparse", sparse)):
                audit.equal(
                    scene[f"{prefix}_geometry"]["audit"],
                    value["audit"],
                    f"{scene_id}: {prefix} audit binding",
                    "byte_binding",
                )
                for record in scene[f"{prefix}_geometry"]["bundles"]:
                    audit.bundle(directory / record["file"], record)
            graph = verify_graph(audit, directory, scene, geometry)
            families = {
                family: verify_family(
                    audit,
                    directory,
                    scene,
                    family,
                    geometry,
                    sparse,
                    expected_provenance=report["provenance"],
                )
                for family in FAMILIES
            }
            audit.scenes[scene_id] = {"graph": graph, "families": families}
    except Exception as exc:
        audit.failures.append(
            {
                "check": "uncaught audit/structural failure",
                "category": "execution",
                "detail": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        )
    result.update(
        passed=not audit.failures,
        checks=dict(sorted(audit.checks.items())),
        total_checks=sum(audit.checks.values()),
        failures=audit.failures,
        numerical_bounds=audit.numerical_bounds,
        byte_hashed_files=audit.files,
        byte_hashed_file_count=len(audit.files),
        scenes=audit.scenes,
        elapsed_seconds=perf_counter() - started,
    )
    return result


def self_check():
    audit = Audit()
    edges = [((0, 1), (2, 3)), ((2, 3), (1, 4)), ((3, 0), (2, 8)), ((3, 1), (2, 8))]
    audit.equal(
        connected_components(edges),
        [[(0, 1), (1, 4), (2, 3)], [(2, 8), (3, 0), (3, 1)]],
        "graph traversal",
    )
    audit.equal(connected_components(edges[::-1]), connected_components(edges), "edge order")
    k = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    pose0, pose1 = np.eye(4), np.eye(4)
    pose1[0, 3] = 0.3
    point = np.array([0.17, -0.06, 2.5])
    uv0 = project([point], pose0, k)[0][0]
    uv1 = project([point], pose1, k)[0][0]
    found, gate = anchor_gate(uv0, uv1, k, k, pose0, pose1)
    audit.close(found, point, "analytic DLT")
    audit.check(isinstance(gate, dict), "analytic geometric acceptance")
    audit.equal(
        anchor_gate(uv0, uv1 + [0, 10], k, k, pose0, pose1)[1],
        "epipolar",
        "epipolar corrupted pixel",
    )
    depth = np.arange(16, dtype=float).reshape(4, 4) + 1
    identity = np.eye(3)
    sampled, reason, _ = sample_depth(depth, np.ones_like(depth), [1.25, 1.5], identity, identity)
    audit.equal(reason, None, "bilinear analytic validity")
    audit.close(sampled["predicted_depth_m"], 8.25, "bilinear analytic value")
    mask = np.ones_like(depth)
    mask[2, 2] = 0
    audit.equal(
        sample_depth(depth, mask, [1.0, 1.0], identity, identity)[1],
        "invalid_bilinear_corner",
        "zero-weight corner remains mandatory",
    )
    points = pinhole_world(np.array([[2.0, np.nan], [3.0, 4.0]]), identity, pose1)
    audit.close(points[1, 1], [4.3, 4.0, 4.0], "camera-Z pinhole construction")
    audit.check(np.isnan(points[0, 1]).all(), "invalid depth stays unavailable")
    probe = Audit()
    probe.close([1.0, 2.0], [1.0, 2.1], "deliberate corruption")
    audit.equal(len(probe.failures), 1, "mismatch detector")
    return {
        "schema_version": "printforge-phase27-audit-self-check-v1",
        "passed": not audit.failures,
        "checks": dict(audit.checks),
        "failures": audit.failures,
        "real_artifact_verified": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-source-commit")
    parser.add_argument("--expected-run-id")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)
    if args.self_check:
        result = self_check()
    else:
        if args.root is None or args.output is None:
            parser.error("--root and --output are required unless --self-check is used")
        result = verify_artifact(args.root, args.expected_source_commit, args.expected_run_id)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "schema_version",
                    "passed",
                    "checks",
                    "failures",
                )
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
