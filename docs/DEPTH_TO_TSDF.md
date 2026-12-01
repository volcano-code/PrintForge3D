# Depth to TSDF: voxel-centre CPU reference

## Coordinate and distance contract

Inputs are undistorted pinhole images with integer pixel centres `(u, v)`. Scalar
depth means **camera Z**, not Euclidean range along a normalized ray. The pose is
`world_from_camera` in the OpenCV camera convention; its 3x3 block must be a proper
rotation (orthonormal, determinant +1), with homogeneous last row `[0,0,0,1]`.

A `VoxelGrid(h, origin)` stores samples at `origin + (index + 0.5) * h`.
The grid origin is a cell corner, not a sample centre. Convert a world centre p
back to the camera with `R.T @ (p - t)`. Project it, select the nearest image pixel
(`floor(projected_pixel + 0.5)`), and calculate:

```
signed_distance = observed_camera_z - voxel_center_camera_z
```

Positive values are in front of the measured surface; negative values are behind
it. A frame contributes at most **one observation per voxel**, regardless of image
resolution or how many pixel rays cross a voxel. Confidence is a nonnegative
weight, not a calibrated probability requirement. Invalid/nonpositive depth,
masked pixels and zero confidence contribute nothing. Malformed/nonfinite
confidence is rejected before any frame update.

Depth, pose translation, grid size/origin and truncation must share a physical
unit. The numeric low-level API does not infer or convert units. Predicted metres
are not proof that a model's metric scale is correct. Foundation model contracts
keep declared units and independently verified scale distinct.

## Grid binding and work bounds

```python
from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.fusion import VoxelGrid, WeightedTSDF, integrate_depth_frame

volume = WeightedTSDF(truncation=0.15, grid=VoxelGrid(0.05))
k = CameraIntrinsics(4, 4, 1.5, 1.5, 4, 4)
identity = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
count = integrate_depth_frame(
    volume, [[1.0] * 4 for _ in range(4)], k, identity,
    voxel_bounds=((-2, -2, 17), (2, 2, 23)),
)
```

Integer ROI bounds are lower inclusive and upper exclusive. Without an explicit
ROI, a conservative world AABB is built from valid pixel footprints and their
truncation bands. `max_voxels` caps candidate work before iteration. An empty ROI
returns without allocating its other dimensions. Impossible floating-point grid
resolution is rejected when centres are evaluated.

An initially empty, grid-free accumulator can bind its grid on the first spatial
integration using `voxel_size` and optional `origin`. Changing origin, resolution,
or truncation between frames is rejected. Unbound existing scalar observations
cannot silently acquire a spatial meaning.

## Weight accumulation

The scalar accumulator validates an entire observation batch before applying it.
Each incoming confidence is capped at `max_weight`; the new distance is the mean
weighted by old stored confidence and incoming confidence. The stored sum is then
capped. New evidence continues to update a saturated voxel. Once saturation is
reached this bounded running mean is order-dependent; benchmark view order is
therefore part of the protocol. Unknown voxels return `None`, never a fabricated
zero distance.

## Changes from Phase 1.7

The old implementation assigned distances at ray samples to voxel bins and
could count one frame repeatedly inside a voxel. Phase 1.8 evaluates each actual
voxel centre once. `samples_per_voxel` was removed; returned counts now describe
unique frame/voxel observations. Old tests of the number of ray endpoints are
replaced by analytic distance, camera-transform, masking, image-resolution and
weight tests. The file-wide import-lint suppression has been removed.

## Limits and reference context

This implementation integrates only `abs(sdf) <= truncation`, does not carve free
space, and does not fuse RGB. Nearest lookup avoids blending depth edges but
introduces sampling error. Complete support is required for surface extraction;
unknown space is not sealed. Larger truncation bands may improve support while
increasing geometric bias. It remains a bounded Python CPU reference, with a
future native implementation subject to parity tests and profiling.

The voxel-centre/projective integration design is consistent with the established
volume integration family; see the primary
[Open3D integration implementation](https://github.com/isl-org/Open3D/blob/main/cpp/open3d/pipelines/integration/UniformTSDFVolume.cpp)
and [RGB-D integration documentation](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html).
PrintForge3D's band-only camera-Z distances and bounded confidence rules are
specified above; they are not asserted to be bitwise equivalent to Open3D.
