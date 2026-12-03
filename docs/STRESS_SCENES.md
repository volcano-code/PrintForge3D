# Analytic two-object stress fixtures

`printforge.evaluation.stress_scenes` provides observation fixtures for comparing
fusion methods. It does not decide that one method must outperform another.
Everything uses metres, undistorted pinhole images, camera-Z depth, and
camera-to-world rigid transforms.

## Scene and observations

The scene contains two disjoint spheres:

| Object | Centre in world coordinates (m) | Radius (m) |
| --- | --- | --- |
| Large | (-0.32, 0, 0) | 0.38 |
| Small | (0.42, 0, 0.12) | 0.26 |

Each pixel ray is intersected with both spheres. The closest positive
camera-Z intersection is the observed depth; background is zero. Consequently,
the foreground object can hide the rear object where silhouettes overlap.
This is actual ray-based occlusion, not an image mask standing in for occlusion.
Both objects remain part of the reference geometry.

Defaults are 32 x 32 pixels, focal lengths 28.8 pixels, eight camera locations,
0.08 m voxels, and a truncation distance of three voxels. Cameras follow a
1.8 m radius orbit in the world XZ plane, with height
`0.35 * cos(2 * azimuth)` metres, looking at the origin. Four cameras form a
subset of both the eight- and twelve-camera trajectories. The eight-camera
trajectory is not itself a subset of the twelve-camera trajectory. A partial
trajectory spans the requested arc around the positive X direction.

The world voxel ROI is fixed from the two spheres' bounds, padded by the
truncation distance plus one voxel. It is shared by all corruptions, camera
counts, and pose perturbations at the same voxel size. This truth-derived ROI
is an explicit synthetic evaluation assumption, not an object-detection
capability. It may clip sufficiently remote false surfaces.

## Corruptions

The fixture seed defaults to 23. Corruptions are specified before evaluating
fusion and never depend on any reconstruction result. Every observation has
base confidence one, including corrupted pixels; reliability must use the
observed views to infer its own weights.

| Corruption | Rule |
| --- | --- |
| Clean | Exact camera-Z intersections |
| Missing | Independently remove 35% of foreground pixels using a seeded draw |
| Invalid | Replace 20% of foreground pixels, cycling through zero, NaN, positive infinity, and -1 |
| Near outliers | Subtract 0.24 m within the central half-image patch in camera indices divisible by three |
| Far outliers | Add 0.24 m within the same patch and camera selection |
| Mixed | 20% missing, 10% invalid, then near/far patches alternating across selected cameras |

Missing and invalid selection use disjoint intervals of a single uniform draw
per foreground pixel. In the mixed case, patch corruption is applied only to
the remaining pixels. Counts recorded in `metadata.per_view_pixel_counts`
separate missing, invalid, near, and far pixels. Background is never corrupted.
Near and far outliers remain separate cases because the visibility rule can
correctly reject a near free-space contradiction while preserving a far error
as apparently occluded. Improvement in both directions is not assumed.

Pose perturbation changes the calibration supplied to fusion while preserving
the exact original rendering. Translation alternates by camera index along
world X. Rotation alternates as a local-camera yaw. These are per-camera errors
and cannot generally be explained by one rigid transform of the entire scene.
True poses are recorded only for evaluation and audit.

## Reference geometry and separation from inference

Only `StressCase.views` should be passed into fusion. Its spheres and metadata
are evaluation information. Every method receives the same observations,
camera transforms, ROI, voxel size, truncation, and base confidence.

Reconstructed-to-reference accuracy can use `distance_to_scene`: the exact
minimum unsigned distance to either analytic sphere surface. It does not need
a triangulated approximation of the reference geometry. For completeness,
`reference_points` generates full-sphere Fibonacci samples, allocated by sphere
surface area with largest-remainder integer rounding. At 256 samples the large
and small objects receive 174 and 82 samples. Each sphere is sampled uniformly
in its own surface-area parameterization.

The full reference is unchanged for partial-view cases. Hidden and never-seen
regions therefore remain in the completeness calculation. A partial scan is
not credited with complete geometry merely because it reconstructs its visible
portion accurately. These finite samples are estimates, not a Hausdorff bound.

`reference_mesh` provides an optional two-component triangulation for review in
an OBJ viewer. This mesh is not used by the analytic accuracy calculation.
The small analytic scene does not establish real-image reconstruction,
generalization to arbitrary objects, physical printability, or GPU performance.
