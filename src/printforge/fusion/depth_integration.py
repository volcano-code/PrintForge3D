"""Camera-aware projective TSDF integration reference.

This is a deterministic CPU reference, not a high-performance voxel hashing
kernel. Distances are stored in the same physical unit as depth and voxel size.
"""
# ruff: noqa: I001
from __future__ import annotations

from collections.abc import Sequence
from math import ceil, floor, isfinite

from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.fusion.weighted_tsdf import TSDFObservation, WeightedTSDF


Matrix4 = Sequence[Sequence[float]]


def _validate_transform(matrix: Matrix4) -> None:
    if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
        raise ValueError("world_from_camera must be a 4x4 matrix")
    if any(not isfinite(float(value)) for row in matrix for value in row):
        raise ValueError("world_from_camera must contain only finite values")
    expected = (0.0, 0.0, 0.0, 1.0)
    if any(abs(float(matrix[3][i]) - expected[i]) > 1e-6 for i in range(4)):
        raise ValueError("world_from_camera must have homogeneous last row [0,0,0,1]")


def integrate_depth_frame(
    volume: WeightedTSDF,
    depth: Sequence[Sequence[float]],
    intrinsics: CameraIntrinsics,
    world_from_camera: Matrix4,
    *,
    voxel_size: float,
    truncation: float,
    confidence: Sequence[Sequence[float]] | None = None,
    valid_mask: Sequence[Sequence[bool]] | None = None,
    samples_per_voxel: float = 1.0,
) -> int:
    """Unproject a camera-Z depth image and integrate projective TSDF samples.

    The function samples each valid camera ray in the truncation band around
    its observed surface. Voxel coordinates are integer indices in the world
    frame. It returns the number of observations submitted to the accumulator.
    """
    if not isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be finite and positive")
    if not isfinite(truncation) or truncation <= 0:
        raise ValueError("truncation must be finite and positive")
    if not isfinite(samples_per_voxel) or samples_per_voxel <= 0:
        raise ValueError("samples_per_voxel must be finite and positive")
    _validate_transform(world_from_camera)

    height = len(depth)
    if height != intrinsics.height or height == 0:
        raise ValueError("depth height must match camera intrinsics")
    width = len(depth[0])
    if width != intrinsics.width or width == 0:
        raise ValueError("depth width must match camera intrinsics")
    if any(len(row) != width for row in depth):
        raise ValueError("depth image must be rectangular")
    for name, image in (("confidence", confidence), ("valid_mask", valid_mask)):
        if image is not None:
            if len(image) != height or any(len(row) != width for row in image):
                raise ValueError(f"{name} dimensions must match depth image")

    rotation = tuple(tuple(float(world_from_camera[r][c]) for c in range(3)) for r in range(3))
    translation = tuple(float(world_from_camera[r][3]) for r in range(3))
    step = voxel_size / samples_per_voxel
    observations: list[TSDFObservation] = []

    for v, row in enumerate(depth):
        for u, raw_depth in enumerate(row):
            z_surface = float(raw_depth)
            if not isfinite(z_surface) or z_surface <= 0:
                continue
            if valid_mask is not None and not bool(valid_mask[v][u]):
                continue
            pixel_weight = 1.0 if confidence is None else float(confidence[v][u])
            if not isfinite(pixel_weight) or pixel_weight < 0:
                raise ValueError("confidence values must be finite and non-negative")
            if pixel_weight == 0:
                continue

            ray_x = (u - intrinsics.cx) / intrinsics.fx
            ray_y = (v - intrinsics.cy) / intrinsics.fy
            start = max(1e-8, z_surface - truncation)
            end = z_surface + truncation
            sample_count = ceil((end - start) / step - 1e-9)

            for sample_index in range(sample_count + 1):
                z = min(end, start + sample_index * step)
                camera_point = (ray_x * z, ray_y * z, z)
                world_point = tuple(
                    sum(rotation[r][c] * camera_point[c] for c in range(3))
                    + translation[r]
                    for r in range(3)
                )
                voxel = tuple(floor(component / voxel_size) for component in world_point)
                signed_distance = max(-truncation, min(truncation, z_surface - z))
                observations.append(
                    TSDFObservation(voxel, signed_distance, pixel_weight)
                )

    volume.integrate(observations)
    return len(observations)
