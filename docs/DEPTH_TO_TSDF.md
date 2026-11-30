# Camera depth to sparse TSDF reference

## Scope

`integrate_depth_frame` is a deterministic CPU reference that unprojects a camera-Z depth image using pinhole intrinsics, transforms samples into a declared world frame, and accumulates signed-distance samples in a sparse voxel dictionary.

It is deliberately not a production TSDF implementation:
- It samples only the truncation band around observed surfaces.
- It does not carve free space in front of surfaces.
- It does not model depth uncertainty beyond an optional per-pixel scalar weight.
- It uses Python loops and is not suitable for large images or high-resolution volumes.
- It does not extract a surface mesh.

## Conventions

- Depth is camera-axis Z depth, not Euclidean distance along the ray.
- `world_from_camera` maps camera coordinates into world coordinates.
- Voxel indices are `floor(world_xyz / voxel_size)`.
- Depth, voxel size and truncation must use the same physical unit.
- Positive signed distance is in front of the observed surface; negative is behind it.
- Confidence is a non-negative scalar multiplier; zero skips a pixel.
- A false validity mask skips a pixel.

## Example

```python
from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.fusion.depth_integration import integrate_depth_frame
from printforge.fusion.weighted_tsdf import WeightedTSDF

volume = WeightedTSDF(truncation=0.02)
intrinsics = CameraIntrinsics(
    fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480
)
identity = (
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)
integrate_depth_frame(
    volume, depth_image, intrinsics, identity,
    voxel_size=0.005, truncation=0.02
)
```

For large frames, replace this reference with the C++/CUDA implementation while retaining these tests as the numerical contract.
