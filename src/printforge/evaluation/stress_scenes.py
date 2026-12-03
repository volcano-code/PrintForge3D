"""Deterministic multi-object fixtures for visibility and geometry stress tests.

Only ``StressCase.views`` enter fusion. Analytic spheres, true poses, and the
full-scene reference samples are evaluation data, never reliability inputs.
All distances use metres and all rendered depth is camera Z.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from printforge.evaluation.curved import ellipsoid_reference_mesh
from printforge.evaluation.synthetic import look_at
from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    ViewPrediction,
    validate_world_from_camera,
)
from printforge.fusion.depth_integration import VoxelBounds
from printforge.fusion.weighted_tsdf import VoxelGrid
from printforge.mesh.surface import TriangleMesh


def _finite(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if isinstance(value, bool) or not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


@dataclass(frozen=True)
class Sphere:
    center: tuple[float, float, float]
    radius: float

    def __post_init__(self):
        if len(self.center) != 3:
            raise ValueError("sphere center must contain three coordinates")
        center = tuple(_finite(value, "sphere center") for value in self.center)
        radius = _finite(self.radius, "sphere radius")
        if radius <= 0:
            raise ValueError("sphere radius must be positive")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "radius", radius)


# The 0.11 m gap makes these disjoint surfaces, while the projected silhouettes
# overlap from cameras near the world X axis. Both objects belong to the truth.
DEFAULT_SPHERES = (
    Sphere((-0.32, 0.0, 0.0), 0.38),
    Sphere((0.42, 0.0, 0.12), 0.26),
)


@dataclass(frozen=True)
class StressCase:
    name: str
    views: tuple[ViewPrediction, ...]
    spheres: tuple[Sphere, ...]
    grid: VoxelGrid
    voxel_bounds: VoxelBounds
    truncation: float
    metadata: dict


def _validate_scene(spheres):
    result = tuple(spheres)
    if not result or any(not isinstance(sphere, Sphere) for sphere in result):
        raise ValueError("scene requires at least one Sphere")
    for index, first in enumerate(result):
        for second in result[index + 1:]:
            separation = math.dist(first.center, second.center)
            if separation <= first.radius + second.radius:
                raise ValueError("stress-scene spheres must be disjoint")
    return result


def render_scene(
    intrinsics: CameraIntrinsics,
    world_from_camera,
    *,
    spheres: Sequence[Sphere] = DEFAULT_SPHERES,
) -> tuple[tuple[float, ...], ...]:
    """Intersect every pixel ray with every sphere and return the nearest hit.

    The ray direction has camera Z equal to one; its parameter therefore is
    camera-Z depth rather than Euclidean ray distance. Background is zero.
    This performs actual object-to-object occlusion, not masked depth overlays.
    """
    objects = _validate_scene(spheres)
    if intrinsics.model != "PINHOLE" or any(intrinsics.distortion):
        raise ValueError("renderer requires undistorted PINHOLE intrinsics")
    pose = validate_world_from_camera(world_from_camera)
    eye = tuple(pose[axis][3] for axis in range(3))
    rows = []
    for v in range(intrinsics.height):
        row = []
        for u in range(intrinsics.width):
            ray = (
                (u - intrinsics.cx) / intrinsics.fx,
                (v - intrinsics.cy) / intrinsics.fy,
                1.0,
            )
            direction = tuple(
                sum(pose[axis][j] * ray[j] for j in range(3)) for axis in range(3)
            )
            a = sum(value * value for value in direction)
            closest = math.inf
            for sphere in objects:
                offset = tuple(eye[axis] - sphere.center[axis] for axis in range(3))
                half_b = sum(offset[axis] * direction[axis] for axis in range(3))
                constant = sum(value * value for value in offset) - sphere.radius**2
                discriminant = half_b * half_b - a * constant
                if discriminant < 0:
                    continue
                root = math.sqrt(discriminant)
                for depth in ((-half_b - root) / a, (-half_b + root) / a):
                    if 0 < depth < closest:
                        closest = depth
            row.append(closest if math.isfinite(closest) else 0.0)
        rows.append(tuple(row))
    return tuple(rows)


def reference_sample_counts(spheres=DEFAULT_SPHERES, count=256) -> tuple[int, ...]:
    """Allocate samples by exact sphere area using largest-remainder rounding."""
    objects = _validate_scene(spheres)
    if isinstance(count, bool) or not isinstance(count, int) or count < len(objects):
        raise ValueError("sample count must be an integer at least the object count")
    area_weights = tuple(sphere.radius**2 for sphere in objects)
    total = sum(area_weights)
    quotas = tuple(count * weight / total for weight in area_weights)
    counts = [math.floor(quota) for quota in quotas]
    order = sorted(range(len(objects)), key=lambda i: (-(quotas[i] - counts[i]), i))
    for index in order[:count - sum(counts)]:
        counts[index] += 1
    return tuple(counts)


def reference_points(spheres=DEFAULT_SPHERES, count=256) -> tuple[tuple[float, ...], ...]:
    """Area-proportional Fibonacci samples over the entire analytic scene.

    Hidden and never-observed parts remain in this reference for all cases,
    including partial-camera trajectories. Completeness must penalize them.
    """
    objects = _validate_scene(spheres)
    counts = reference_sample_counts(objects, count)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    result = []
    for sphere, allocated in zip(objects, counts, strict=True):
        for index in range(allocated):
            y = 1.0 - 2.0 * (index + 0.5) / allocated
            radial = math.sqrt(max(0.0, 1.0 - y * y))
            unit = (radial * math.cos(index * golden), y, radial * math.sin(index * golden))
            result.append(tuple(
                sphere.center[axis] + sphere.radius * unit[axis] for axis in range(3)
            ))
    return tuple(result)


def distance_to_scene(point, spheres=DEFAULT_SPHERES) -> float:
    """Exact unsigned distance to the surface of disjoint analytic spheres."""
    objects = _validate_scene(spheres)
    if len(point) != 3:
        raise ValueError("point must have three coordinates")
    point = tuple(_finite(value, "point coordinate") for value in point)
    return min(abs(math.dist(point, sphere.center) - sphere.radius) for sphere in objects)


def reference_mesh(
    spheres=DEFAULT_SPHERES, *, latitude_steps=16, longitude_steps=32,
) -> TriangleMesh:
    """A reviewable triangulation; accuracy uses the analytic distance instead."""
    objects = _validate_scene(spheres)
    vertices, faces = [], []
    for sphere in objects:
        mesh = ellipsoid_reference_mesh(
            (sphere.radius,) * 3,
            latitude_segments=latitude_steps,
            longitude_segments=longitude_steps,
        )
        base = len(vertices)
        vertices.extend(tuple(
            point[axis] + sphere.center[axis] for axis in range(3)
        ) for point in mesh.vertices)
        faces.extend(tuple(index + base for index in face) for face in mesh.faces)
    return TriangleMesh(tuple(vertices), tuple(faces))


def _perturbed_pose(pose, index, translation, rotation_degrees):
    # Alternating per-camera errors cannot be absorbed into a single rigid
    # transform of the complete reconstruction. Depth still uses the true pose.
    sign = 1 if index % 2 == 0 else -1
    angle = math.radians(sign * rotation_degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    yaw = ((cosine, 0.0, sine), (0.0, 1.0, 0.0), (-sine, 0.0, cosine))
    result = tuple(
        tuple(sum(pose[row][k] * yaw[k][column] for k in range(3)) for column in range(3))
        + (pose[row][3] + (sign * translation if row == 0 else 0.0),)
        for row in range(3)
    ) + ((0.0, 0.0, 0.0, 1.0),)
    return validate_world_from_camera(result)


def build_stress_case(
    name: str,
    *,
    image_size=32,
    voxel_size=0.08,
    view_count=8,
    corruption="clean",
    partial_arc_degrees=None,
    pose_translation_m=0.0,
    pose_rotation_degrees=0.0,
    seed=23,
) -> StressCase:
    """Create one fixed two-sphere scene with controlled observations.

    Missing data removes 35% of foreground pixels (seeded Bernoulli). Invalid
    data replaces 20% with cycling zero/NaN/+Inf/negative depths. Near/far
    outliers shift foreground pixels in the central half-image patch by
    -/+0.24 m in every third camera. ``mixed`` combines 20% missing pixels,
    10% invalid pixels, and alternating near/far patches. These are independent
    of any fusion result. All observations have base confidence one.

    Camera translation and local yaw perturbations change only supplied poses,
    never the true rendering poses. The same world ROI and full truth surfaces
    are used by every case at a given voxel size.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("case name must be nonempty")
    if (
        isinstance(image_size, bool)
        or not isinstance(image_size, int)
        or not 16 <= image_size <= 128
    ):
        raise ValueError("image_size must be an integer in [16, 128]")
    if isinstance(view_count, bool) or not isinstance(view_count, int) or not 2 <= view_count <= 24:
        raise ValueError("view_count must be an integer in [2, 24]")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    voxel_size = _finite(voxel_size, "voxel_size")
    if not 0.04 <= voxel_size <= 0.12:
        raise ValueError("voxel_size must lie in [0.04, 0.12] metres")
    if corruption not in {"clean", "missing", "invalid", "near_outliers", "far_outliers", "mixed"}:
        raise ValueError("unknown corruption kind")
    translation = _finite(pose_translation_m, "pose_translation_m")
    rotation = _finite(pose_rotation_degrees, "pose_rotation_degrees")
    if not 0 <= translation <= 0.25 or not 0 <= rotation <= 15:
        raise ValueError("pose errors must lie in [0, 0.25] m and [0, 15] degrees")
    arc = None if partial_arc_degrees is None else _finite(partial_arc_degrees, "partial arc")
    if arc is not None and not 0 < arc < 360:
        raise ValueError("partial arc must lie strictly between 0 and 360 degrees")
    intrinsics = CameraIntrinsics(
        0.9 * image_size, 0.9 * image_size, (image_size - 1) / 2,
        (image_size - 1) / 2, image_size, image_size,
    )
    spheres = DEFAULT_SPHERES
    grid = VoxelGrid(voxel_size)
    truncation = 3.0 * voxel_size
    padding = truncation + voxel_size
    lower = tuple(math.floor(min(
        sphere.center[axis] - sphere.radius for sphere in spheres
    ) / voxel_size - padding / voxel_size) for axis in range(3))
    upper = tuple(math.ceil(max(
        sphere.center[axis] + sphere.radius for sphere in spheres
    ) / voxel_size + padding / voxel_size) for axis in range(3))
    generator = random.Random(seed)
    views, true_poses, per_view = [], [], []
    missing_rate = 0.35 if corruption == "missing" else 0.20 if corruption == "mixed" else 0.0
    invalid_rate = 0.20 if corruption == "invalid" else 0.10 if corruption == "mixed" else 0.0
    for index in range(view_count):
        angle = (
            2.0 * math.pi * index / view_count
            if arc is None
            else math.radians(-arc / 2.0 + arc * index / (view_count - 1))
        )
        # Elevation depends on angle, so the four-view orbit is a subset of
        # both the eight- and twelve-view orbits rather than a changed path.
        elevation = 0.35 * math.cos(2.0 * angle)
        eye = (1.8 * math.cos(angle), elevation, 1.8 * math.sin(angle))
        true_pose = look_at(eye)
        true_poses.append(true_pose)
        clean_depth = render_scene(intrinsics, true_pose, spheres=spheres)
        counts = {"foreground": 0, "missing": 0, "invalid": 0, "near_outliers": 0,
                  "far_outliers": 0}
        depth = []
        for v, clean_row in enumerate(clean_depth):
            row = []
            for u, value in enumerate(clean_row):
                if value <= 0:
                    row.append(value)
                    continue
                counts["foreground"] += 1
                draw = generator.random()
                if draw < missing_rate:
                    value = 0.0
                    counts["missing"] += 1
                elif draw < missing_rate + invalid_rate:
                    # Nonfinite values intentionally test invalid-depth handling;
                    # JSON reporting should use aggregate counts, not raw NaN.
                    value = (0.0, math.nan, math.inf, -1.0)[counts["invalid"] % 4]
                    counts["invalid"] += 1
                elif (
                    corruption in {"near_outliers", "far_outliers", "mixed"}
                    and index % 3 == 0
                    and image_size / 4 <= u < 3 * image_size / 4
                    and image_size / 4 <= v < 3 * image_size / 4
                ):
                    near = corruption == "near_outliers" or (
                        corruption == "mixed" and (index // 3) % 2 == 0
                    )
                    value += -0.24 if near else 0.24
                    counts["near_outliers" if near else "far_outliers"] += 1
                row.append(value)
            depth.append(tuple(row))
        views.append(ViewPrediction(
            image_id=f"view_{index:03d}", width=image_size, height=image_size,
            depth=tuple(depth), confidence=tuple((1.0,) * image_size for _ in range(image_size)),
            intrinsics=intrinsics,
            world_from_camera=_perturbed_pose(true_pose, index, translation, rotation),
        ))
        per_view.append(counts)
    metadata = {
        "fixture_version": 1, "seed": seed, "length_unit": "meter",
        "image_size": image_size, "view_count": view_count, "corruption": corruption,
        "partial_arc_degrees": arc, "camera_radius_m": 1.8,
        "camera_elevation_amplitude_m": 0.35, "missing_probability": missing_rate,
        "invalid_probability": invalid_rate, "outlier_offset_magnitude_m": 0.24,
        "outlier_camera_pattern": "index divisible by 3",
        "outlier_patch": "middle half of image width and height",
        "pose_translation_m": translation, "pose_rotation_degrees": rotation,
        "world_from_camera_true": tuple(true_poses), "per_view_pixel_counts": tuple(per_view),
        "sphere_centers_m": tuple(sphere.center for sphere in spheres),
        "sphere_radii_m": tuple(sphere.radius for sphere in spheres),
    }
    return StressCase(name, tuple(views), spheres, grid, (lower, upper), truncation, metadata)
