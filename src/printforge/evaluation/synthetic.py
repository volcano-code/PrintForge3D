"""Deterministic analytic camera/depth fixtures and CPU geometry benchmark.

This evaluates software geometry, not RGB reconstruction or learned-model
accuracy. All depth and camera truth are generated analytically in metres.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter

from printforge.evaluation.curved import run_ellipsoid_benchmark
from printforge.foundation_models.contracts import CameraIntrinsics, validate_world_from_camera
from printforge.fusion import VoxelGrid, WeightedTSDF, integrate_depth_frame
from printforge.mesh import analyze_triangle_mesh, extract_surface, write_obj


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _normalize(vector):
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("camera direction must be finite and nonzero")
    return tuple(value / norm for value in vector)


def look_at(eye, target=(0.0, 0.0, 0.0)):
    """OpenCV cam2world pose, with camera +Z towards target."""
    forward = _normalize(tuple(target[i] - eye[i] for i in range(3)))
    up = (0.0, 1.0, 0.0) if abs(forward[1]) < 0.9 else (0.0, 0.0, 1.0)
    right = _normalize(_cross(forward, up))
    down = _cross(forward, right)
    return validate_world_from_camera(tuple(
        (right[i], down[i], forward[i], eye[i]) for i in range(3)
    ) + ((0.0, 0.0, 0.0, 1.0),))


def render_sphere(intrinsics, pose, *, radius=0.6):
    """Exact camera-Z intersection with a sphere centred at the world origin."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("sphere radius must be finite and positive")
    pose = validate_world_from_camera(pose)
    eye = tuple(pose[i][3] for i in range(3))
    c = _dot(eye, eye) - radius**2
    depth = []
    for v in range(intrinsics.height):
        row = []
        for u in range(intrinsics.width):
            ray = ((u - intrinsics.cx) / intrinsics.fx, (v - intrinsics.cy) / intrinsics.fy, 1.0)
            direction = tuple(_dot(pose[r][:3], ray) for r in range(3))
            a, b = _dot(direction, direction), 2 * _dot(eye, direction)
            discriminant = b * b - 4 * a * c
            roots = () if discriminant < 0 else (
                (-b - math.sqrt(discriminant)) / (2 * a),
                (-b + math.sqrt(discriminant)) / (2 * a),
            )
            positive = [root for root in roots if root > 0]
            row.append(min(positive) if positive else 0.0)
        depth.append(row)
    return depth


def sphere_reference_points(radius, count=128):
    """Approximately uniform Fibonacci samples, independent of extracted mesh."""
    golden = math.pi * (3 - math.sqrt(5))
    return tuple(
        (
            radius * math.sqrt(1 - (1 - 2 * (i + 0.5) / count) ** 2) * math.cos(i * golden),
            radius * (1 - 2 * (i + 0.5) / count),
            radius * math.sqrt(1 - (1 - 2 * (i + 0.5) / count) ** 2) * math.sin(i * golden),
        )
        for i in range(count)
    )


def _mesh_samples(mesh, count=512, seed=0):
    """Area-weighted surface samples; avoids bias from uneven triangle density."""
    generator = random.Random(seed)
    areas = []
    for face in mesh.faces:
        a, b, c = (mesh.vertices[i] for i in face)
        ab, ac = tuple(b[i] - a[i] for i in range(3)), tuple(c[i] - a[i] for i in range(3))
        areas.append(math.hypot(*_cross(ab, ac)) / 2)
    for face in generator.choices(mesh.faces, weights=areas, k=count):
        a, b, c = (mesh.vertices[i] for i in face)
        root, second = math.sqrt(generator.random()), generator.random()
        yield tuple((1 - root) * a[i] + root * (1 - second) * b[i] + root * second * c[i]
                    for i in range(3))


def _error_stats(errors):
    if not errors:
        raise ValueError("cannot report geometry error for an empty surface")
    return {"rmse_m": math.sqrt(sum(value * value for value in errors) / len(errors)),
            "mean_m": sum(errors) / len(errors), "max_m": max(errors), "samples": len(errors)}


def _write_mesh(output, name, mesh):
    path = write_obj(mesh, output / f"{name}.obj")
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _plane_case(output):
    grid, mu = VoxelGrid(0.05), 0.15
    intrinsics = CameraIntrinsics(24, 24, 11.5, 11.5, 24, 24)
    poses = [
        ((1, 0, 0, -0.1), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
        ((0, -1, 0, 0.1), (1, 0, 0, 0), (0, 0, 1, 0.1), (0, 0, 0, 1)),
        ((1, 0, 0, 0), (0, 1, 0, 0.1), (0, 0, 1, -0.1), (0, 0, 0, 1)),
    ]
    volume = WeightedTSDF(mu, grid=grid)
    for pose in poses:
        depth = [[1.0 - pose[2][3]] * 24 for _ in range(24)]
        integrate_depth_frame(
            volume, depth, intrinsics, pose, voxel_bounds=((-6, -6, 16), (6, 6, 24)),
        )
    mesh = extract_surface(volume)
    errors = [abs(point[2] - 1) for point in mesh.vertices]
    report = {"name": "three_view_plane", "view_count": 3,
              "voxel_size_m": grid.voxel_size, "truncation_m": mu,
              "observed_voxels": len(volume), "error": _error_stats(errors),
              "topology": asdict(analyze_triangle_mesh(mesh.vertices, mesh.faces)),
              "artifact": _write_mesh(output, "plane", mesh)}
    report["passed"] = report["error"]["max_m"] < 1e-10 and len(mesh.faces) > 0
    return report


def _sphere_case(output, voxel_size, image_size, *, truncation_voxels=3):
    from printforge.evaluation.surface import point_mesh_distances

    radius, mu = 0.6, truncation_voxels * voxel_size
    grid = VoxelGrid(voxel_size)
    intrinsics = CameraIntrinsics(
        image_size, image_size, (image_size - 1) / 2, (image_size - 1) / 2,
        image_size, image_size,
    )
    directions = [tuple(sign if j == i else 0 for j in range(3))
                  for i in range(3) for sign in (-1, 1)] + list(product((-1, 1), repeat=3))
    poses = [look_at(tuple(2 * value for value in _normalize(direction)))
             for direction in directions]
    bound = math.ceil((radius + mu + voxel_size) / voxel_size)
    bounds = ((-bound, -bound, -bound), (bound, bound, bound))
    volume = WeightedTSDF(mu, grid=grid)
    counts, input_hash = [], hashlib.sha256()
    for pose in poses:
        depth = render_sphere(intrinsics, pose, radius=radius)
        input_hash.update(json.dumps({"pose": pose, "depth": depth}, sort_keys=True).encode())
        counts.append(integrate_depth_frame(
            volume, depth, intrinsics, pose, voxel_bounds=bounds,
        ))
    mesh = extract_surface(volume)
    topology = analyze_triangle_mesh(mesh.vertices, mesh.faces)
    errors = [abs(math.hypot(*point) - radius) for point in mesh.vertices]
    sample_errors = [abs(math.hypot(*point) - radius) for point in _mesh_samples(mesh)]
    reference = sphere_reference_points(radius)
    distances = point_mesh_distances(reference, mesh)
    threshold = voxel_size
    precision = sum(error <= threshold for error in sample_errors) / len(sample_errors)
    recall = sum(error <= threshold for error in distances) / len(distances)
    fscore = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    report = {
        "name": f"fourteen_view_sphere_band_{truncation_voxels}",
        "radius_m": radius, "view_count": len(poses),
        "image_size": image_size, "voxel_size_m": voxel_size, "truncation_m": mu,
        "intrinsics": asdict(intrinsics), "world_from_camera": poses,
        "input_sha256": input_hash.hexdigest(), "voxel_bounds": bounds,
        "observations_per_frame": counts, "observed_voxels": len(volume),
        "vertex_radius_error": _error_stats(errors),
        "area_sampled_surface_error": _error_stats(sample_errors),
        "reference_to_mesh_error": _error_stats(distances),
        "sampled_surface_fscore": {"threshold_m": threshold, "precision": precision,
                                   "recall": recall, "fscore": fscore,
                                   "mesh_samples": len(sample_errors),
                                   "reference_samples": len(reference), "seed": 0},
        "topology": asdict(topology),
        "artifact": _write_mesh(output, f"sphere_band_{truncation_voxels}", mesh),
    }
    report["passed"] = (topology.watertight and report["vertex_radius_error"]["max_m"] < voxel_size
                        and fscore >= 0.95)
    return report


def run_benchmark(output: Path, *, voxel_size=0.08, image_size=48):
    """Run plane, sphere, and ellipsoid cases and write reviewable artifacts."""
    if not math.isfinite(voxel_size) or not 0.02 <= voxel_size <= 0.15:
        raise ValueError("benchmark voxel_size must lie in [0.02, 0.15] metres")
    if (isinstance(image_size, bool) or not isinstance(image_size, int)
            or not 16 <= image_size <= 128):
        raise ValueError("benchmark image_size must be an integer from 16 to 128")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    cases = [_plane_case(output), _sphere_case(output, voxel_size, image_size)]
    cases.append(run_ellipsoid_benchmark(output, voxel_size=voxel_size, image_size=image_size))
    # Retain the narrow-band failure: more support can close holes while also
    # increasing error. Do not replace unknown samples or silently seal gaps.
    narrow_band = _sphere_case(output, voxel_size, image_size, truncation_voxels=2)
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL,
        ).strip())
    except (FileNotFoundError, subprocess.CalledProcessError):
        revision, dirty = "unavailable", None
    package_root = Path(__file__).resolve().parents[1]
    source_hash = hashlib.sha256()
    for source in sorted(package_root.rglob("*.py")):
        source_hash.update(source.relative_to(package_root).as_posix().encode() + b"\0")
        source_hash.update(source.read_bytes() + b"\0")
    report = {
        "schema_version": 1, "validation_type": "analytic_synthetic_cpu",
        "source_commit": os.environ.get("PRINTFORGE_SOURCE_SHA", revision),
        "checkout_commit": revision, "github_run_url": os.environ.get("PRINTFORGE_RUN_URL"),
        "working_tree_dirty": dirty, "python_package_sha256": source_hash.hexdigest(),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "conventions": {"length_unit": "meter", "depth": "camera_z",
                        "pose": "world_from_camera", "grid_samples": "voxel_centers",
                        "unknown_space": "unmeshed", "free_space_carving": False},
        "acceptance": {
            "plane_max_error_m": 1e-10,
            "sphere_max_vertex_error": "less than one voxel",
            "sphere_sampled_fscore_min": 0.95,
            "sphere_watertight": True,
            "ellipsoid_accuracy_and_completeness_rmse_max_voxels": 2.0,
            "ellipsoid_surface_fscore_min": 0.80,
        },
        "cases": cases, "passed": all(case["passed"] for case in cases),
        "diagnostics": {"narrow_band": narrow_band,
                        "purpose": "Non-gating support ablation; closure is not assumed",
                        "interpretation": "Compare accuracy, completeness, topology and coverage"},
        "runtime_seconds": perf_counter() - started,
        "limitations": [
            "Analytic geometry and known cameras; no RGB model or real dataset",
            "Small CPU reference; no GPU performance evidence",
            "Topology does not establish printability or detect self intersections",
            "Ellipsoid surface samples are finite and do not form an exact Hausdorff bound",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
