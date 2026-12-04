# Phase 2.6 — calibrated geometry and RGB-supported refinement

## Question

Phase 2.5 established that one supplied camera-centre distance corrects much of
the structured scene's scale error, but can worsen cabinet geometry, and leaves
large planar residuals. Native metric poses also depend strongly on view count.
The observed results are recorded in [PR #10](https://github.com/volcano-code/PrintForge3D/pull/10).

This stage separates the model's learned pointmap from the depth/K/pose
representation consumed by fusion. It tests explicit calibrated rays, hard
first-pair camera poses, image-derived later poses and image-supported per-view
depth calibration. A low camera-pair error after enforcing that pair is a
construction result; accuracy on independent reference depth and later camera
motion remains an evaluated outcome.

The first-pair poses are still **reference-derived simulated external inputs**.
They use RGB timestamps. Sensor reference depth/XYZ and depth-time poses are
evaluation-only; no reference pose for camera 2/3 enters the production path.
This study does not establish RGB-only metric reconstruction or independent
measurement-device performance.

## Fixed scope and causal ladder

All three captured scenes, selected four RGB images, 518 x 392 model grid,
pretrained model and earlier protocols remain fixed. The new study uses four
views to test propagation beyond the supplied pair. All earlier two-view jobs,
failures and comparisons continue to run in their original protocols.

The two source families are:

- `baseline`: raw `known_k_518_4v` with the Phase 2.5 single camera-baseline scalar.
- `native_metric`: original `pose_metric_518_4v`, with no extra global scaling.

Each family receives all six stages, without choosing a scene-specific winner:

| Stage | Depth | Rays/K | Cameras 0/1 | Cameras 2/3 |
|---|---|---|---|---|
| `learned` | Source | Actual learned pointmap; output K | Source | Source |
| `pinhole_output_k` | Source | Predicted pinhole K | Source | Source |
| `pinhole_input_k` | Source | Supplied processed K | Source | Source |
| `hard_pair` | Source | Supplied processed K | Exact supplied pair | Source relative to camera 0 |
| `sparse_pose` | Source | Supplied processed K | Exact supplied pair | RGB landmark PnP, explicit fallback |
| `sparse_depth` | Per-view RGB-landmark scalar | Supplied processed K | Exact supplied pair | Same PnP/fallback as preceding stage |

There are 12 scenarios per scene, 36 primary comparisons on frames 0/1 and 36
secondary comparisons on frames 2/3. Both domains retain original camera 0 as
the world origin. Frames 2/3 are RGB inputs with no external pose hints; they
are not unseen images or an established training holdout.

The machine-readable inventory, numerical thresholds and provenance schema are
`evaluation/geometric_protocol.py`. Its canonical JSON SHA-256 is retained in
the report. No runtime flags select a different scene, stage or threshold.

## Production operations

### Pinhole geometry

For camera-Z depth `d`, a processed input/output pinhole camera supplies

```math
P_c(u,v)=d(u,v) [(u-c_x)/f_x, (v-c_y)/f_y, 1]^T,
\qquad P_w=R P_c+t.
```

The ray is not unit-normalized. Reprojection returns a separate batch with both
intrinsics and actual pointmaps updated; changing K metadata alone would leave
two inconsistent geometries in one batch. Depth, confidence, mask and image
identity remain fixed until the explicitly named final depth stage.

The predicted-K pinhole stage measures the representation already consumed by
the existing fusion bridge. The supplied-K stage isolates additional calibration
information. Near-zero projective self-residual is guaranteed by construction
and is not reference accuracy evidence.

### Hard first pair

Given external poses `T0,T1`, use `A0=I` and `A1=T0^-1 T1`. Additional source
cameras keep `A_i=Tpred0^-1 Tpred_i`. No camera-1 correction is silently propagated
to later views. Pinhole points are rebuilt in this declared camera-0 frame.
Only the separate image-geometry stage estimates new additional-view poses.

### RGB sparse metric geometry

Features are extracted from the **original RGB images**, using their original
undistorted intrinsics. This avoids substituting sensor-nearest sampling for
actual image feature positions. The fixed CPU implementation uses OpenCV
4.10.0.84, NumPy 2.2.6 and Pillow 12.2.0:

- SIFT, at most 4,000 features; three octave layers, contrast 0.04, edge 10,
  sigma 1.6 and precise upscaling enabled.
- Brute-force L2, two-neighbour ratio 0.75 in both directions and mutual matches.
- Supplied first-pair epipolar geometry, maximum symmetric line distance 2 px.
- Linear DLT triangulation, positive depth in both cameras, at least 1 degree
  ray angle, at most 2 px reprojection error in either camera.
- Match accepted landmark descriptors from the anchor pair to each later view.
  Deterministic deduplication prevents one landmark/target feature from counting
  multiple times.
- EPNP RANSAC with 1,000 iterations, 2 px threshold, confidence 0.999 and seed
  `260071 + view_index`. Refine the inlier pose with LM, at most 30 iterations,
  epsilon `1e-8`; recheck positive depth and 2 px errors after refinement.
- Require at least 12 final pose inliers. OpenCV uses one CPU thread. PnP's
  world-to-camera output is inverted for the package's camera-to-world contract.

Inputs are exactly RGB, K and the first-pair poses. Triangulation never accesses
predicted depth, sensor depth or later reference poses. The same sparse result
is reused across the two source families. Original RGB bytes, known poses,
landmark positions, support IDs/pixels, final estimated poses, rejected counts,
runtime and settings are retained for independent reconstruction.

### Per-view image-geometric depth scale

For each accepted landmark observation, map its original RGB coordinate to the
prediction grid with `K_processed @ inverse(K_original)`. Bilinearly sample
the model's camera-Z only when all four corners are valid, finite and positive.
The target camera-Z comes from the RGB-triangulated landmark and the supplied
or image-estimated pose. Fit only

```math
s_i=\exp\left(\operatorname{median}_j\log(z^{RGB}_{ij}/d^{model}_{ij})\right).
```

At least 12 valid supports and a bounding-box span of at least 10% of processed
image width and height are required. A missing PnP estimate does not use the
fallback pose to fabricate calibration support. There is no offset, silent
clamp or reference-depth fit. The per-view scalar changes that view's dense
depth; the shared metric cameras stay fixed.

The audit records accepted/rejected support counts, original and processed
pixels, bilinear corners/weights, sampled predicted depth, triangulated depth,
ratios, dispersion, coverage, final factor and status. Calibration support is
not independent quality acceptance, and sparse texture coverage does not
guarantee dense shape accuracy.

### Explicit fallback and data preservation

Too few features, degenerate triangulation or failed PnP produces an unavailable
estimate with a reason. The ladder retains its declared hard-pair source pose;
insufficient depth support leaves depth unchanged with factor 1 and an explicit
status. Every scene and view stays in the evaluation and macro average.
Unexpected execution/data errors fail the job instead of becoming a fallback.

All derived batches copy input arrays and metadata, preserve confidence and
valid masks, retain original K/pose provenance and leave physical/metric
verification false. Invalid units, camera-Z conventions, poses or numerical
overflow fail. Dense pointmaps are derived explicitly and retained separately
from original model outputs. The default model path is unchanged.

## Evaluation and residual attribution

The complete same-run 12 raw and 12 native reports must pass existing source,
checkout, package, runtime, RGB, source-trajectory, actual pose-input and
prediction/reference NPZ validation. All unused RGB-only and two-view bundles
are checked too. Every stage preserves its family's source pixel IDs, valid
mask and available positive predictions; common masks therefore do not shrink
because a difficult new stage failed. Sensor-only reference support is retained
for visible-point recall. All positive predictions above the 5 m reference
cutoff remain errors in point/depth evaluation.

Primary/secondary depth, paired camera XYZ, relative pose and exact sampled
visible-point 1/2/5 cm metrics retain each scene and every adjacent-stage contrast.
Equal-scene macro means are descriptive; no training-disjoint claim or population
confidence interval is made. Comparison domains differ from Phase 2.5, so
cross-phase headline values are not interchangeable.

Camera-point error is decomposed into an orthogonal component along the unit
reference ray and a transverse component. Their squared errors add; their RMSEs
do not. Anchor-frame error is decomposed as

```math
e=\widehat R(\widehat p-p)+(\widehat R-R)p+(\widehat t-t).
```

These are local shape, rotation and translation terms using poses relative to
camera 0. The evaluator reports their Gram matrix, all signed `2 dot(e_i,e_j)`
cross terms, total squared error and numerical closure. Cross terms can be
negative, so term magnitudes are not additive causal percentages. Reference
points/poses are used only for these diagnostics, never for a correction arm.

Processed pinhole rays and nearest sampled original sensor rays differ slightly
because of image resampling. Production uses declared processed K; it never
uses reference point directions as perfect replacement rays.

## Fusion, artifacts and CI

Uniform TSDF fusion is repeated for `pinhole_output_k` and `sparse_depth` in both
families, yielding 12 meshes across three scenes. The fixed historical voxel,
truncation, stride, maximum-depth and work-limit settings are retained. Fusion
observation counts, raw topology, vertex-fan derivatives and boundaries remain
visible. Point-cloud metrics do not become fused-mesh accuracy scores, and fan
splitting does not fill holes or establish printability.

All 30 earlier expanded jobs are unchanged. A new 45-minute CPU job installs the
pinned image geometry runtime, runs actual OpenCV and numerical tests, downloads
the current run's captured/native artifacts, validates the complete inventory,
then executes all stages. This adds no new foundation-model inference. The
inherited jobs rerun their actual models under the current source commit.

The geometry artifact contains original selected RGB bytes, source pose records,
source model and sensor arrays, all 36 derived prediction NPZ files, sparse
geometry evidence, per-case transformation records, all metrics/residuals,
12 fusion outputs, JSON/CSV/Markdown summaries, environment and JUnit reports.
Partial failures remain available but cannot be reported as a complete study.
Artifacts are retained for 30 days; exact outcomes belong in the corresponding
PR/run. The user's local GPU remains a last fallback.

## Algorithm references

- [OpenCV SIFT 4.10](https://docs.opencv.org/4.10.0/d7/d60/classcv_1_1SIFT.html)
- [OpenCV feature matching](https://docs.opencv.org/4.10.0/dc/dc3/tutorial_py_matcher.html)
- [OpenCV PnP and pose refinement](https://docs.opencv.org/4.10.0/d5/d1f/calib3d_solvePnP.html)
- [OpenCV camera geometry and triangulation](https://docs.opencv.org/4.10.0/d9/d0c/group__calib3d.html)
