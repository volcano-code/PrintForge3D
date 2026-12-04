# Phase 2.7 — cross-view tracks and correction acceptance

## Question and frozen scope

[Phase 2.6](GEOMETRIC_REFINEMENT_PROTOCOL.md) recovered only two of six additional
camera poses. Its sparse depth corrections also worsened some already good
outputs. This stage asks whether a complete RGB correspondence graph provides
more support, and whether a correction fitted on one set of landmarks is worth
adopting when checked on a separate fixed set.

The protocol was frozen before this stage's real-scene evaluation. Its complete
machine-readable snapshot is [frozen_protocol.json](research/phase27/frozen_protocol.json).
Canonical protocol SHA-256:

`1b0e0e3f934c0c4ccf415626ac3d7df2fee6b5dc66f1257dba25551b59cc45aa`

All three public scenes, four selected RGB images, 518 × 392 model grids, model
weights, runtime pins and existing source conditions stay fixed. Every stage
retains both baseline-scaled `known_k_518_4v` and native `pose_metric_518_4v`.
All 24 same-run conditions and 48 source prediction/reference bundles are
validated, including the unused RGB-only and two-view controls.

First-pair poses and their baseline are still **reference-derived simulated
external inputs at RGB timestamps**. Dense sensor depth/XYZ and later reference
poses are evaluator-only. No later reference pose, reference-depth scale fit,
ICP, oracle alignment or sensor-driven scene selection enters a correction.

## Fixed stage inventory

| Stage | Depth and camera behavior |
|---|---|
| `learned` | Same family source as Phase 2.6; baseline family already has its supplied-baseline scalar |
| `hard_pair` | Supplied processed K and exact first-pair poses; later source poses in camera-0 coordinates |
| `sparse_pose` | Unchanged Phase 2.6 direct-landmark PnP with all its available supports |
| `sparse_depth` | Unchanged Phase 2.6 direct-landmark pose and depth-scale control |
| `track_pose` | New full-image track graph; PnP uses only the fit partition; source depth remains fixed |
| `track_depth_candidate` | New pose proposal plus one fit-only per-view median-log depth scalar |
| `track_guarded` | Accept or reject the entire proposed per-view pose/depth update using fixed RGB validation |

This gives 14 scenarios per scene, 42 anchor comparisons and 42 later-view
comparisons. Both scopes use original camera 0 as their origin. All source
pixel IDs, masks and confidence are preserved. The comparator keeps the same
source-common pixel domain and sensor-only recall support as Phase 2.6.

The old direct control fits all its supports, whereas the new pose fits only
its partition. Their contrast is therefore a **combined graph and partition
intervention**, not an isolated estimate of graph matching's effect. Graph
coverage, fitting support and validation support are reported separately.

## RGB track graph

The image extractor and descriptor thresholds are unchanged: original RGB and
original undistorted K, SIFT at most 4,000 features, three octave layers,
contrast 0.04, edge 10, sigma 1.6, precise upscaling, and reciprocal L2
two-neighbour ratio 0.75. OpenCV runs one CPU thread with OpenCL disabled.

All six image pairs are matched over their full feature sets. A graph node is
`(view_index, canonical_keypoint_index)` and each reciprocal match is an edge.
Undirected connected components are formed deterministically. Any component
containing two different keypoints in the same view is rejected in its entirety;
there is no residual-based greedy repair.

A consistent component containing views 0 and 1 is a candidate anchor track.
The anchor connection may be direct or transitive through another input image.
Only its two anchor pixels, original K and supplied first-pair poses enter
metric triangulation. The previous gates remain: symmetric epipolar distance
at most 2 px, finite DLT, positive depth in both anchors, angle at least 1 degree,
and reprojection error at most 2 px in both anchors. Extra image observations
do not refine the triangulated world point.

Every accepted point and every associated observation are retained. Later-view
observations are not removed by a candidate pose residual, and unavailable
poses do not erase tracks. Evidence includes all feature pixels, all six pair
match lists and distances, components and rejected conflicts, triangulation
identities, observations, fitted inliers and failure reasons.

## Fixed landmark partition

For each accepted landmark, serialize the following payload as UTF-8 canonical
JSON with sorted keys and separators `(',', ':')`:

```json
{
  "schema": "printforge-track-split-v1",
  "anchor_image_ids": ["image0-id", "image1-id"],
  "anchor_image_sha256": ["image0-digest", "image1-digest"],
  "anchor_keypoint_indices": [0, 1]
}
```

The example keypoint indices are placeholders. Actual indices and RGB digests
are retained for every point. Convert the first eight hexadecimal characters of
the payload SHA-256 to an integer: remainder zero modulo three means validation;
the other two remainders mean fit. Assignment occurs before pose or depth
fitting. There is no balancing, reassignment, validation-driven retry or refit.
Payloads, full digests, roles, aggregate digest, counts and masks are cross-checked.

Additional poses use only fit tracks: EPNP RANSAC with 1,000 iterations, 2 px,
confidence 0.999 and seed `270071 + view_index`, then LM with 30 iterations and
epsilon `1e-8`. At least 12 final positive-depth, 2 px fit inliers are required.
Rejected fit tracks never become validation tracks. An unavailable estimate
retains the separately labelled hard-pair source pose.

Depth fitting uses **all observations in the fit partition** for that view,
including fit tracks outside the final PnP inlier set. This differs from the
Phase 2.6 control. Source depth is bilinearly sampled after original-K to
processed-K coordinate mapping; all four corners must be valid, finite and
positive. The target camera-Z is derived from an RGB landmark and the supplied
or fit-only proposed pose. There must be at least 12 valid supports and a
bounding-box span of at least 10% of each processed image axis. The factor is
`exp(median(log(target_camera_z / sampled_source_depth)))`; there is no offset,
clamp or sensor fit. Failed support keeps factor one and an explicit reason.

## Heldout RGB acceptance

Acceptance compares the joint candidate against the `hard_pair` source,
independently for each view. It never chooses the best dense-evaluation stage.
Candidate poses and depth factors are fitted once and are never refitted after
looking at validation. Every proposed output remains in the final evaluation,
whether accepted, rejected or unavailable.

Two fixed validation domains are retained:

1. **World-point domain:** validation observations whose source depth footprints
   are complete and valid, selected using only source depth/mask and pixel
   coordinates before any candidate geometry. At least six supports and at
   least 10% span along both processed image axes are required.
2. **Pose domain:** all validation track observations, including those without
   a valid depth footprint. No candidate-dependent trimming is allowed.

For each world-point support, reconstruct the source and candidate point from
the same bilinear source depth, observed pixel ray, processed K and respective
pose; apply the candidate scalar only to its depth. Measure Euclidean distance
to the separately triangulated anchor-RGB world landmark. Both the mean and
median candidate residual must be at most 90% of the source residual, and each
must improve by at least `1e-6` m. The 90th percentile must not increase.
Percentiles use NumPy's `linear` convention.

Every pose-domain landmark must have positive candidate camera-Z. Project the
RGB landmark through the candidate pose and original K and compare it to its
retained observed pixel. The 90th-percentile reprojection error must be at most
2 px, and must not exceed the source value when all source projections have
positive depth. This checks a separate RGB landmark, not the identity obtained
by projecting a reconstructed depth ray back to itself.

All conditions, plus available pose and sufficient fit support/coverage, must
pass. Otherwise the guarded output is an exact independent copy of the original
hard-pair view. Masks, confidence, IDs and pointmaps are not changed by fallback.
The `1e-6` m improvement rule is a numerical deadband, **not a measurement-noise
or statistical-significance estimate**.

## Interpretation and failure analysis

The partition separates landmark fitting and validation. It does not make the
validation a new image, an independent sensor, a training-disjoint scene, or an
independent estimate of the supplied anchor-pose uncertainty. Shared image
systematics, spatially unrepresentative texture and cancellation between pose
and depth errors can pass these checks while dense accuracy worsens.

The report therefore keeps all 24 family/view decisions and their reasons,
candidate/source/selected residuals, coverage and exact support IDs. Dense
camera and camera-0 RMSE are attached afterwards to every decision, including
accepted corrections that degrade. These outcomes describe the fixed rule;
they cannot change the rule, partition or returned output in this experiment.

All point/surface metrics and signed residual cross terms use the inherited
evaluator. Equal-scene macro averages remain descriptive over three public
scenes. Uniform TSDF fusion compares `hard_pair` with `track_guarded` in both
families, giving 12 topology diagnostics. Open boundaries and non-manifold raw
meshes remain failures to report; vertex-fan output does not establish closure,
mesh accuracy or printability. The default model path stays unchanged.

## Cloud execution and retained evidence

```bash
python -m pip install -e ".[dev,image-geometry]"
printforge mapanything-track-summary \
  --inputs artifacts/track-input \
  --cache artifacts/public-rgbd-cache \
  --output artifacts/track-summary
```

The new CPU job uses only the current run's captured/native source artifacts,
with commit, checkout, package, weights, runtime, RGB, K and first-pair input
bindings. All original 31 expanded jobs remain and one track job is added.
No extra foundation-model inference occurs inside that job.

The artifact retains original selected RGB, original source predictions and
sensor-evaluation bundles, all 42 derived batches, old sparse and new track
evidence, full acceptance rows, all 84 comparisons and 12 mesh diagnostics.
The original source predictions are checked for mutation after the study.

`scripts/package_research_artifacts.py` creates a byte-preserving archive and
up to eight 300 MiB transport parts. Every original file, archive and part has
a SHA-256/size inventory, with ordered offsets and report provenance. Each
part carries the identical manifest. A small review artifact is also uploaded.
Full reassembly and file verification are required before independent audits;
transport success is distinct from experiment integrity or geometric quality.
