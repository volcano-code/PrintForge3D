# Visibility stress evaluation — Phase 2.0

This milestone connects the visibility rule to actual depth integration,
surface extraction and geometry measurements. It is a CPU synthetic robustness
evaluation, not real RGB reconstruction. The older ellipsoid benchmark still
uses uniform weights and does not measure a visibility improvement.

Run the fixed protocol in a cloud checkout:

```bash
printforge visibility-benchmark --output artifacts/visibility-stress
```

The output directory must not already exist. GitHub Actions runs this command
in the `visibility-benchmark` job and retains its artifacts for 30 days. The
user's GPU is not required.

## Inputs and paired comparison

The scene contains two disjoint spheres, with radii 0.38 m and 0.26 m. A true
nearest-intersection renderer produces mutual occlusion. Camera-Z depth is
rendered at 32 by 32 pixels; the default orbit has eight calibrated views.
The grid has 0.08 m voxels and a 0.24 m truncation distance. Both methods use
the same fixed world ROI, view order, masks, depth, calibration and initial
confidence of one. The maximum TSDF weight is 100, above the maximum view
count. Ground-truth geometry and true poses are evaluation data, not inputs
to the confidence rule. Fixture details are in [STRESS_SCENES.md](STRESS_SCENES.md).

The two methods are:

- **Uniform:** integrate each original depth observation with weight one.
- **Visibility:** compute cross-view agreement using the Phase 1.9 rule,
  then integrate the same depth observations with the resulting confidence.

Every pair records an input SHA-256, integration counts, observed voxel counts,
configuration, and an after-evaluation input-mutation check. Intentional NaN
and infinity sensor values receive explicit tokens when hashing; the JSON
report itself never contains non-standard floating-point numbers. Scenario
checks require requested corruption categories to be present, real foreground
data to exist, and the clean scene to contain actual occlusion evidence.

## Fixed experiment matrix

| Case | Change from the default clean eight-view input |
|---|---|
| Clean 8 views | Reference engineering acceptance case |
| Clean 4 views | Sparse camera subset |
| Clean 12 views | Denser orbit; includes the four-view subset |
| Missing depth | Seeded removal of 35% of foreground pixels |
| Invalid depth | 20% invalid samples, cycling zero, NaN, infinity and negative values |
| Near outliers | Structured depth patches shifted towards the camera by 0.24 m |
| Far outliers | The same patch pattern shifted away by 0.24 m |
| Mixed depth | Missing/invalid pixels plus alternating near/far patches |
| Partial 120 degrees | Eight views over a restricted orbit; full reference retained |
| Pose translation | Alternating 25 mm camera translation errors |
| Pose rotation | Alternating 1.5 degree camera yaw errors |
| Rotation, tight tolerance | Same rotation input, 2 mm absolute and zero relative tolerance |
| Rotation, loose tolerance | Same rotation input, 50 mm absolute and 0.02 relative tolerance |
| Mixed, reverse order | Same mixed input in reverse integration order |

Nominal visibility tolerance is `max(0.01 m, 0.01 * max(z_projected, z_observed))`.
The three rotation experiments share identical input hashes; only the rule's
tolerance changes. The reverse-order case changes ordering, not sensor values.
It checks the unsaturated regime; saturated order dependence remains covered
by TSDF unit tests. No tolerance is selected by maximizing these results.

## Measurements

Accuracy uses 256 area-weighted samples from the reconstructed mesh and exact
distance to the analytic sphere surfaces. Completeness uses 256 independent
Fibonacci reference samples allocated by sphere area (174 and 82 by default)
and distance to actual reconstructed triangles. Unseen surfaces remain in the
completeness denominator, including in the partial-view case. This is full
scene completeness, not recall restricted to visible or reconstructed regions.

Both directions report mean, RMSE and maximum sampled distance. Precision,
recall and F-score are reported at fixed 40 mm and 80 mm thresholds. Per-object
completeness and recall expose loss of the smaller object. All-vertex analytic
error is a separate diagnostic that can reveal small components missed by
random area sampling. Neither sampled nor vertex maxima are an exact
Hausdorff bound. The random seed is 31; identical seeds on different meshes do
not create point correspondences.

`symmetric_mean_distance_m` is the mean of the two directional means.
`symmetric_rms_distance_m` is the square root of the mean of the two directional
mean squared distances. These are explicitly named surface-distance summaries;
they must not be confused with the point-cloud squared Chamfer helper.

Topology reports boundary edges, degeneracies, non-manifold edges and vertices,
duplicate faces, winding inconsistencies, watertightness and connected
component count. Components are not automatically labelled false objects.
A lower distance does not imply closure, completeness or printability.

Empty outputs receive null distance summaries and zero precision/recall/F-score,
never zero error. The production OBJ exporter remains strict. If a stress mesh
has non-manifold topology, its unmodified vertices and faces are retained in a
diagnostic `.mesh.json` with an export rejection reason in the report; faces
are not dropped or repaired to make export succeed.

## Acceptance and interpretation

Before the first benchmark run, the clean eight-view acceptance limits were
fixed at accuracy RMSE no greater than one voxel, full-scene completeness RMSE
no greater than two voxels, and recall at one voxel at least 0.80. Both methods
must produce nonempty meshes. These are coarse engineering regression limits.
They are not a claim of millimetre reconstruction quality.

Every case must retain paired inputs, activate the requested scenario and
produce valid nondegenerate geometry/finite JSON metrics. Stress quality,
boundary closure and superiority of one weighting method are diagnostic, not
pass conditions. Consequently, a successful CI run can contain a large,
explicit geometry regression in the visibility method.

The report retains every result and visibility-minus-uniform delta. Negative
distance deltas mean lower error; positive F-score deltas mean higher F-score.
No averaging hides a failing scene. In particular, inspect:

- **False-far ambiguity:** two identical cameras with observed depths 2.0 m
  and 2.2 m can assign weights zero and one respectively. The nearer observation
  is treated as contradicted, while the farther observation appears occluded.
  The rule cannot identify which input is wrong from that comparison alone.
- **Accuracy/completeness tradeoff:** deleting difficult observations may lower
  accuracy error while removing useful geometry. Reverse distances, object
  recall and topology must be read together.
- **Tolerance sensitivity:** nearest-pixel reprojection on curved boundaries
  introduces disagreement even with perfect analytic depths. Pose perturbation
  compounds it; tighter tolerance is not necessarily more accurate.

## Evidence and limits

Artifacts contain `report.json`, `summary.csv`, one reference OBJ and 28 method
mesh exports (OBJ or explicitly identified diagnostic JSON). Provenance records
the source and checkout commits, package source hash, run URL, dirty state,
Python/platform, seed and all experiment settings. Actual CI results belong to
the exact run linked from the PR; a prior run is not evidence for newer code.

The fixed ROI is derived from the known synthetic scene. It is identical for
both methods, but out-of-ROI false geometry is not evaluated. The scene family,
voxel scale, sampling density and deterministic error patterns are limited.
Runtime includes Python evaluation and is not a native/GPU throughput result.
No foundation-model inference, real dataset reconstruction, automatic mesh
repair, geometric self-intersection certification or print trial is established.
