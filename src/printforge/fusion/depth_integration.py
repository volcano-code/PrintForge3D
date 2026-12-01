"""Bounded, voxel-centred camera-Z TSDF reference with one update per frame.

Nearest-neighbour depth lookup deliberately avoids interpolation across depth
edges. Only the truncation band is integrated; unknown space is never filled.
"""
from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from math import floor, isclose, isfinite, prod
from numbers import Integral

from printforge.foundation_models.contracts import CameraIntrinsics, validate_world_from_camera
from printforge.fusion.weighted_tsdf import TSDFObservation, VoxelGrid, VoxelIndex, WeightedTSDF

Matrix4 = Sequence[Sequence[float]]
VoxelBounds = tuple[VoxelIndex, VoxelIndex]


def _prepare_images(depth, intrinsics, confidence, valid_mask):
    height, width = intrinsics.height, intrinsics.width
    if len(depth) != height:
        raise ValueError("depth height must match camera intrinsics")
    if any(len(row) != width for row in depth):
        raise ValueError("depth width must match camera intrinsics; image must be rectangular")
    for name, image in (("confidence", confidence), ("valid_mask", valid_mask)):
        if image is not None and (
            len(image) != height or any(len(row) != width for row in image)
        ):
            raise ValueError(f"{name} dimensions must match depth image")
    depths, weights = [], []
    for v in range(height):
        depth_row, weight_row = [], []
        for u in range(width):
            z = float(depth[v][u])
            weight = 1.0 if confidence is None else float(confidence[v][u])
            if not isfinite(weight) or weight < 0:
                raise ValueError("confidence values must be finite and non-negative")
            valid = valid_mask is None or bool(valid_mask[v][u])
            depth_row.append(z if isfinite(z) and z > 0 else 0.0)
            weight_row.append(weight if valid and isfinite(z) and z > 0 else 0.0)
        depths.append(depth_row)
        weights.append(weight_row)
    return depths, weights


def _automatic_bounds(depths, weights, intrinsics, pose, grid, truncation):
    # Pixel footprints, not just their central rays, conservatively bound all
    # voxel centres that can project to a valid nearest-neighbour depth sample.
    lower, upper = [float("inf")] * 3, [-float("inf")] * 3
    for v, row in enumerate(depths):
        for u, z_surface in enumerate(row):
            if weights[v][u] == 0:
                continue
            for z, du, dv in product(
                (max(0.0, z_surface - truncation), z_surface + truncation),
                (-0.5, 0.5),
                (-0.5, 0.5),
            ):
                camera = (
                    (u + du - intrinsics.cx) * z / intrinsics.fx,
                    (v + dv - intrinsics.cy) * z / intrinsics.fy,
                    z,
                )
                world = tuple(
                    sum(pose[r][c] * camera[c] for c in range(3)) + pose[r][3]
                    for r in range(3)
                )
                if any(not isfinite(value) for value in world):
                    raise ValueError("depth and pose exceed finite coordinate range")
                for axis in range(3):
                    lower[axis] = min(lower[axis], world[axis])
                    upper[axis] = max(upper[axis], world[axis])
    if lower[0] == float("inf"):
        return (0, 0, 0), (0, 0, 0)
    return grid.index(lower), tuple(index + 1 for index in grid.index(upper))


def _validate_bounds(bounds: VoxelBounds, max_voxels: int) -> VoxelBounds:
    from printforge.fusion.weighted_tsdf import voxel_index

    if len(bounds) != 2:
        raise ValueError("voxel_bounds must contain lower and exclusive upper indices")
    lower, upper = (voxel_index(bound) for bound in bounds)
    spans = tuple(upper[i] - lower[i] for i in range(3))
    if any(span < 0 for span in spans):
        raise ValueError("voxel_bounds upper indices must be at least lower indices")
    if prod(spans) > max_voxels:
        raise ValueError("candidate volume exceeds max_voxels; supply tighter voxel_bounds")
    return lower, upper


def integrate_depth_frame(
    volume: WeightedTSDF,
    depth: Sequence[Sequence[float]],
    intrinsics: CameraIntrinsics,
    world_from_camera: Matrix4,
    *,
    voxel_size: float | None = None,
    truncation: float | None = None,
    origin: tuple[float, float, float] | None = None,
    confidence: Sequence[Sequence[float]] | None = None,
    valid_mask: Sequence[Sequence[bool]] | None = None,
    voxel_bounds: VoxelBounds | None = None,
    max_voxels: int = 2_000_000,
) -> int:
    """Integrate camera-Z depth at fixed world-space voxel centres.

    Returns the number of unique voxel observations submitted for this frame.
    A centre p uses sdf = observed_depth(project(p)) - camera_z(p), in the
    physical unit shared by depth, translation, grid spacing and truncation.
    Confidence is counted once per frame/voxel, independent of ray sampling.

    voxel_bounds are integer lower-inclusive/upper-exclusive limits. Without
    them a conservative bounding box of valid pixel footprints is used. The
    max_voxels guard bounds work before iterating that box. A malformed frame
    leaves values and grid binding unchanged. Inputs must be undistorted.
    """
    pose = validate_world_from_camera(world_from_camera)
    if intrinsics.model != "PINHOLE" or any(value != 0 for value in intrinsics.distortion):
        raise ValueError("depth integration requires undistorted PINHOLE intrinsics")
    depths, weights = _prepare_images(depth, intrinsics, confidence, valid_mask)
    if not isinstance(max_voxels, Integral) or isinstance(max_voxels, bool) or max_voxels <= 0:
        raise ValueError("max_voxels must be a positive integer")
    mu = volume.truncation if truncation is None else float(truncation)
    if not isfinite(mu) or mu <= 0:
        raise ValueError("truncation must be finite and positive")
    if mu != volume.truncation:
        raise ValueError("truncation must match the volume's truncation")
    if voxel_size is None:
        if volume.grid is None:
            raise ValueError("voxel_size or an explicitly bound volume grid is required")
        voxel_size = volume.grid.voxel_size
    if origin is None:
        origin = volume.grid.origin if volume.grid is not None else (0.0, 0.0, 0.0)
    grid = VoxelGrid(voxel_size, origin)
    if volume.grid is not None and volume.grid != grid:
        raise ValueError("grid must match the volume's voxel_size and origin")
    if volume.grid is None and len(volume):
        raise ValueError("cannot spatially integrate pre-existing unbound observations")
    bounds = voxel_bounds
    if bounds is None:
        bounds = _automatic_bounds(depths, weights, intrinsics, pose, grid, mu)
    lower, upper = _validate_bounds(bounds, max_voxels)
    observations = []
    # itertools.product materializes each input range even if another is empty.
    # Return first so an empty ROI with one enormous dimension cannot allocate it.
    if any(lower[i] == upper[i] for i in range(3)):
        volume.bind_grid(grid)
        return 0
    for index in product(*(range(lower[i], upper[i]) for i in range(3))):
        center = grid.center(index)
        delta = tuple(center[i] - pose[i][3] for i in range(3))
        # R is rigid: camera_from_world(p) = R^T (p - t).
        x, y, z = (sum(pose[r][c] * delta[r] for r in range(3)) for c in range(3))
        if not all(isfinite(value) for value in (x, y, z)):
            raise ValueError("voxel projection exceeds finite coordinate range")
        if z <= 0:
            continue
        px, py = intrinsics.fx * (x / z) + intrinsics.cx, intrinsics.fy * (y / z) + intrinsics.cy
        if not (-0.5 <= px < intrinsics.width - 0.5 and -0.5 <= py < intrinsics.height - 0.5):
            continue
        u, v = floor(px + 0.5), floor(py + 0.5)
        weight = weights[v][u]
        if weight == 0:
            continue
        distance = depths[v][u] - z
        if abs(distance) > mu and not isclose(abs(distance), mu, rel_tol=1e-12):
            continue
        observations.append(TSDFObservation(index, max(-mu, min(mu, distance)), weight))
    volume.bind_grid(grid)
    volume.integrate(observations)
    return len(observations)
