"""Analytic curved-scene fixtures and bidirectional surface evaluation."""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict
from itertools import product
from pathlib import Path

from printforge.foundation_models.contracts import CameraIntrinsics, validate_world_from_camera
from printforge.fusion import VoxelGrid, WeightedTSDF, integrate_depth_frame
from printforge.mesh import TriangleMesh, analyze_triangle_mesh, extract_surface, write_obj


def _radii3(radii) -> tuple[float, float, float]:
    try:
        if len(radii) != 3:
            raise ValueError
        values = tuple(float(value) for value in radii)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("ellipsoid radii must contain three finite positive values") from exc
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("ellipsoid radii must contain three finite positive values")
    return values


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(vector):
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("camera direction must be finite and nonzero")
    return tuple(value / norm for value in vector)


def _look_at(eye, target=(0.0, 0.0, 0.0)):
    forward = _normalize(tuple(target[i] - eye[i] for i in range(3)))
    up = (0.0, 1.0, 0.0) if abs(forward[1]) < 0.9 else (0.0, 0.0, 1.0)
    right = _normalize(_cross(forward, up))
    down = _cross(forward, right)
    pose = tuple(
        (right[i], down[i], forward[i], eye[i]) for i in range(3)
    ) + ((0.0, 0.0, 0.0, 1.0),)
    return validate_world_from_camera(pose)


def render_ellipsoid(
    intrinsics: CameraIntrinsics,
    world_from_camera,
    *,
    radii=(0.6, 0.45, 0.35),
):
    """Render exact camera-Z depth for an axis-aligned ellipsoid at the origin.

    Each camera pixel is the ray ((u-cx)/fx, (v-cy)/fy, 1). Its parameter is
    camera Z, not unit-ray distance. The ray is transformed into world space
    and intersected with the ellipsoid quadratic. Background remains zero.
    """
    axes = _radii3(radii)
    pose = validate_world_from_camera(world_from_camera)
    eye = tuple(pose[i][3] for i in range(3))
    inverse_squared = tuple(1.0 / (axis * axis) for axis in axes)
    constant = sum(eye[i] * eye[i] * inverse_squared[i] for i in range(3)) - 1.0
    depth = []
    for v in range(intrinsics.height):
        row = []
        for u in range(intrinsics.width):
            ray = (
                (u - intrinsics.cx) / intrinsics.fx,
                (v - intrinsics.cy) / intrinsics.fy,
                1.0,
            )
            direction = tuple(
                sum(pose[r][c] * ray[c] for c in range(3)) for r in range(3)
            )
            a = sum(direction[i] * direction[i] * inverse_squared[i] for i in range(3))
            b = 2.0 * sum(
                eye[i] * direction[i] * inverse_squared[i] for i in range(3)
            )
            discriminant = b * b - 4.0 * a * constant
            if discriminant < 0:
                row.append(0.0)
                continue
            root = math.sqrt(discriminant)
            candidates = (
                (-b - root) / (2.0 * a),
                (-b + root) / (2.0 * a),
            )
            positive = [value for value in candidates if value > 0]
            row.append(min(positive) if positive else 0.0)
        depth.append(row)
    return depth


def ellipsoid_reference_points(radii=(0.6, 0.45, 0.35), count=512):
    """Deterministic approximately uniform parameter samples on an ellipsoid."""
    axes = _radii3(radii)
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("reference sample count must be a positive integer")
    golden = math.pi * (3.0 - math.sqrt(5.0))
    points = []
    for index in range(count):
        y = 1.0 - 2.0 * (index + 0.5) / count
        radial = math.sqrt(max(0.0, 1.0 - y * y))
        x = radial * math.cos(index * golden)
        z = radial * math.sin(index * golden)
        points.append((axes[0] * x, axes[1] * y, axes[2] * z))
    return tuple(points)


def ellipsoid_reference_mesh(
    radii=(0.6, 0.45, 0.35),
    *,
    latitude_segments=24,
    longitude_segments=48,
) -> TriangleMesh:
    """Create a deterministic triangulated analytic reference ellipsoid."""
    axes = _radii3(radii)
    if (
        isinstance(latitude_segments, bool)
        or not isinstance(latitude_segments, int)
        or latitude_segments < 4
        or isinstance(longitude_segments, bool)
        or not isinstance(longitude_segments, int)
        or longitude_segments < 8
    ):
        raise ValueError("reference mesh resolution is too small")
    vertices = [(0.0, 0.0, axes[2])]
    for latitude in range(1, latitude_segments):
        theta = math.pi * latitude / latitude_segments
        sin_theta, cos_theta = math.sin(theta), math.cos(theta)
        for longitude in range(longitude_segments):
            phi = 2.0 * math.pi * longitude / longitude_segments
            vertices.append(
                (
                    axes[0] * sin_theta * math.cos(phi),
                    axes[1] * sin_theta * math.sin(phi),
                    axes[2] * cos_theta,
                )
            )
    south = len(vertices)
    vertices.append((0.0, 0.0, -axes[2]))

    def ring_vertex(ring, longitude):
        return 1 + ring * longitude_segments + (longitude % longitude_segments)

    faces = []
    for longitude in range(longitude_segments):
        faces.append(
            (0, ring_vertex(0, longitude), ring_vertex(0, longitude + 1))
        )
    for ring in range(latitude_segments - 2):
        for longitude in range(longitude_segments):
            top = ring_vertex(ring, longitude)
            top_next = ring_vertex(ring, longitude + 1)
            bottom = ring_vertex(ring + 1, longitude)
            bottom_next = ring_vertex(ring + 1, longitude + 1)
            faces.append((top, bottom, bottom_next))
            faces.append((top, bottom_next, top_next))
    last_ring = latitude_segments - 2
    for longitude in range(longitude_segments):
        faces.append(
            (
                ring_vertex(last_ring, longitude),
                south,
                ring_vertex(last_ring, longitude + 1),
            )
        )
    return TriangleMesh(tuple(vertices), tuple(faces))


def _surface_samples(mesh, count=256, seed=19):
    if not mesh.faces:
        return ()
    generator = random.Random(seed)
    areas = []
    for face in mesh.faces:
        a, b, c = (mesh.vertices[index] for index in face)
        ab = tuple(b[i] - a[i] for i in range(3))
        ac = tuple(c[i] - a[i] for i in range(3))
        areas.append(math.hypot(*_cross(ab, ac)) / 2.0)
    samples = []
    for face in generator.choices(mesh.faces, weights=areas, k=count):
        a, b, c = (mesh.vertices[index] for index in face)
        root, second = math.sqrt(generator.random()), generator.random()
        samples.append(
            tuple(
                (1.0 - root) * a[i]
                + root * (1.0 - second) * b[i]
                + root * second * c[i]
                for i in range(3)
            )
        )
    return tuple(samples)


def _error_stats(errors):
    if not errors:
        raise ValueError("cannot report geometry error for an empty surface")
    return {
        "rmse_m": math.sqrt(sum(value * value for value in errors) / len(errors)),
        "mean_m": sum(errors) / len(errors),
        "max_m": max(errors),
        "samples": len(errors),
    }


def run_ellipsoid_benchmark(output: Path, *, voxel_size=0.08, image_size=48) -> dict:
    """Run a 14-view ellipsoid depth-to-mesh case with bidirectional metrics."""
    from printforge.evaluation.surface import point_mesh_distances

    axes = (0.6, 0.45, 0.35)
    truncation = 3.0 * voxel_size
    grid = VoxelGrid(voxel_size)
    intrinsics = CameraIntrinsics(
        image_size,
        image_size,
        (image_size - 1) / 2.0,
        (image_size - 1) / 2.0,
        image_size,
        image_size,
    )
    directions = [
        tuple(sign if axis == index else 0 for axis in range(3))
        for index in range(3)
        for sign in (-1, 1)
    ] + list(product((-1, 1), repeat=3))
    poses = [
        _look_at(tuple(2.0 * value for value in _normalize(direction)))
        for direction in directions
    ]
    bound = math.ceil((max(axes) + truncation + voxel_size) / voxel_size)
    bounds = ((-bound, -bound, -bound), (bound, bound, bound))
    volume = WeightedTSDF(truncation, grid=grid)
    observation_counts = []
    input_hash = hashlib.sha256()
    for pose in poses:
        depth = render_ellipsoid(intrinsics, pose, radii=axes)
        input_hash.update(
            json.dumps({"pose": pose, "depth": depth}, sort_keys=True).encode()
        )
        observation_counts.append(
            integrate_depth_frame(
                volume,
                depth,
                intrinsics,
                pose,
                voxel_bounds=bounds,
            )
        )

    mesh = extract_surface(volume)
    topology = analyze_triangle_mesh(mesh.vertices, mesh.faces)
    reference_mesh = ellipsoid_reference_mesh(axes)
    reference_points = ellipsoid_reference_points(axes, count=512)
    predicted_points = _surface_samples(mesh, count=256)
    if not mesh.faces or not predicted_points:
        accuracy_distances = ()
        completeness_distances = ()
    else:
        accuracy_distances = point_mesh_distances(predicted_points, reference_mesh)
        completeness_distances = point_mesh_distances(reference_points, mesh)

    if not accuracy_distances or not completeness_distances:
        accuracy = None
        completeness = None
        chamfer = None
        precision = recall = fscore = 0.0
    else:
        accuracy = _error_stats(accuracy_distances)
        completeness = _error_stats(completeness_distances)
        chamfer = {
            "l1_m": (accuracy["mean_m"] + completeness["mean_m"]) / 2.0,
            "l2_m": math.sqrt(
                (
                    accuracy["rmse_m"] ** 2
                    + completeness["rmse_m"] ** 2
                )
                / 2.0
            ),
        }
        threshold = 2.0 * voxel_size
        precision = sum(value <= threshold for value in accuracy_distances) / len(
            accuracy_distances
        )
        recall = sum(value <= threshold for value in completeness_distances) / len(
            completeness_distances
        )
        fscore = (
            0.0
            if precision + recall == 0
            else 2.0 * precision * recall / (precision + recall)
        )

    output.mkdir(parents=True, exist_ok=True)
    mesh_path = write_obj(mesh, output / "ellipsoid.obj")
    report = {
        "name": "fourteen_view_ellipsoid",
        "shape": "axis_aligned_ellipsoid",
        "radii_m": axes,
        "view_count": len(poses),
        "image_size": image_size,
        "voxel_size_m": voxel_size,
        "truncation_m": truncation,
        "intrinsics": asdict(intrinsics),
        "world_from_camera": poses,
        "input_sha256": input_hash.hexdigest(),
        "voxel_bounds": bounds,
        "observations_per_frame": observation_counts,
        "observed_voxels": len(volume),
        "vertex_count": len(mesh.vertices),
        "face_count": len(mesh.faces),
        "accuracy": accuracy,
        "completeness": completeness,
        "chamfer_distance": chamfer,
        "surface_fscore": {
            "threshold_m": 2.0 * voxel_size,
            "precision": precision,
            "recall": recall,
            "fscore": fscore,
            "predicted_samples": len(accuracy_distances),
            "reference_samples": len(completeness_distances),
            "seed": 19,
        },
        "topology": asdict(topology),
        "watertight": topology.watertight,
        "artifact": {
            "file": mesh_path.name,
            "sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
        },
        "passed": bool(
            accuracy is not None
            and completeness is not None
            and accuracy["rmse_m"] <= 2.0 * voxel_size
            and completeness["rmse_m"] <= 2.0 * voxel_size
            and fscore >= 0.80
        ),
        "interpretation": (
            "Accuracy is reconstructed-to-reference distance; completeness is "
            "reference-to-reconstruction distance. Topology is reported separately."
        ),
    }
    return report
