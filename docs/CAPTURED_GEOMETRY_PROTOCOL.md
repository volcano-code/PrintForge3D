# Phase 2.4: fixed captured-scene geometry evaluation

Phase 2.3 found strong resolution effects on one captured sequence, with
nonmonotonic calibration and view-count effects. This stage freezes the upstream
518 mapping and retains all four RGB/known-K × two/four-view conditions. It adds
two real scenes and measures camera-frame geometry and observed-point agreement
before drawing conclusions about a fusion policy.

This document specifies the experiment. The exact pull request and GitHub run
record its actual completion, failures, measurements and artifact hashes.

## Fixed inputs and conditions

| Scene | Role | Zero-based RGB metadata rows |
|---|---|---|
| Freiburg3 cabinet | Existing development scene | 60, 120, 180, 240 |
| Freiburg3 structure_texture_far | Added textured 3D panels | 60, 120, 180, 241 |
| Freiburg3 nostructure_texture_far | Added textured planar panels | 60, 120, 180, 240 |

The additional scenes were selected from the official TUM catalog for static
captured geometry and bounded download size, before model execution. The target
rows were 60/120/180/240. For a new scene the first row at or after each target,
at most five rows later, must satisfy the existing 20 ms RGB/depth association
and 50 ms motion-capture bracket limits. Structure row 240 failed with a
24.991 ms RGB/depth gap; row 241 passed with about 40 microseconds. The manifests
retain this metadata-only decision. No quality measurement selected a frame.

All inputs are captured Asus Xtion RGB-D, with published Freiburg3 undistorted
intrinsics and registered depth. The sensor is a noisy reference, not an exact
surface mesh. See [data provenance and selection](PUBLIC_RGBD_SCENES.md),
[official sequence descriptions](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)
and [official formats/calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).
Cabinet was used for earlier development. Training overlap of all three public
scenes with the pretrained model is unknown; these are not certified held-out
scenes or a broad object benchmark.

| Case | Model inputs | Input views | Output grid |
|---|---|---:|---|
| `rgb_518_2v` | RGB | First 2 | 518 × 392 |
| `rgb_518_4v` | RGB | All 4 | 518 × 392 |
| `known_k_518_2v` | RGB and original-image K | First 2 | 518 × 392 |
| `known_k_518_4v` | RGB and original-image K | All 4 | 518 × 392 |

Every scene runs every case, for twelve actual model conditions. The pinned
MapAnything Apache checkpoint, encoder/source revisions and critical runtime
versions remain those of [the original model protocol](REAL_MODEL_CPU_PROTOCOL.md).
CPU FP32, seed 0, at most four intra-op threads, one inter-op thread and the
adapter's bounded memory settings are fixed. A fresh process loads the model for
each case. Four cases on one scene share dependency installation and verified
public caches, without sharing model state.

Reference depth and poses are decoded only after inference. Original K is the
only extra input in calibrated cases. Output K remains predicted. No fitted
scale, offset, pose alignment or substitute calibration is applied.

## Exact correspondences and denominators

All primary comparisons use only selected frames 0 and 1. Thus four-view cases
are evaluated on the same anchors as two-view cases; views 2 and 3 are additional
inference context. All-view native diagnostics remain secondary outputs.

Original 640 × 480 pixel IDs are carried through the exact pinned upstream
nearest-neighbor depth crop/resize. The summary intersects source IDs across
all four cases of a scene before considering predictions. It verifies that the
same ID carries the same reference depth and 3D point. Reference camera-Z must
be finite and in (0, 5] metres. Positive predicted depths above 5 m remain errors.

Each case retains its own validity coverage. The primary paired metrics use the
all-four-case intersection of finite positive predictions and model masks, so
every case is evaluated on identical reference pixels. The report gives the
number and fraction removed by this mask. Missing predictions cannot appear as
zero error; paired threshold recall also uses the full valid-reference count.

## Geometry measurements

**Camera-Z depth:** unaligned MAE, RMSE, signed bias, ratios and fixed depth bins.

**Camera-frame 3D correspondence:** reconstruct each reference point from its
original source pixel centre, original camera K and sensor camera-Z. Do not use
the resized K to assign a new ray to the nearest original depth sample. Transform
the actual learned world pointmap into its predicted camera frame. Compare the
corresponding XYZ vectors directly, without replacing the model's learned rays
by a fitted pinhole approximation. Retain mean/RMSE/median/90th-percentile
Euclidean error, axis bias/RMSE, coverage and 1/2/5 cm threshold fractions and
reference-denominator recall. Synthetic regression tests include exact depth
with a large lateral 3D error, which a depth-only score would miss.

**Relative camera pose:** compare frame 1 relative to frame 0 through
`T_0^-1 T_1`, using their respective sensor and predicted poses. Report rotation,
translation endpoint and baseline errors. All-view pose diagnostics remain in
each case. There is no fitted trajectory alignment.

**Observed-point correspondence:** use a fixed source-pixel lattice where both
original row and column are divisible by 8. Include all sensor-valid lattice
samples in the reference cloud. Include the common prediction-valid subset of
that sensor domain in the predicted cloud. Each cloud is expressed in its own
first camera frame using `T_0^-1 T_i`. No additional registration is fitted.
The reference denominator is independent of missing predictions. Preserve both
point counts and source-ID sampling hashes.

Compute exact nearest observed-point distances in both directions using bounded
NumPy blocks, at most 8192 samples per cloud. Report predicted-to-reference
accuracy and reference-to-predicted coverage distances, plus precision, recall
and F1 at fixed 1/2/5 cm thresholds. These depend on sample density, sensor noise,
view coverage, pose error and geometric ambiguity. A wrong correspondence can
find a nearby sample on a repeated or broad planar surface. They are **sampled
observed-point metrics**, not continuous mesh distances, hidden-surface recall,
object completeness or physical printability. Paired 3D errors remain visible
alongside these nearest-neighbor measurements.

## Aggregation and contrasts

Keep every scene and condition. Macro results are the arithmetic mean of the
three scene-level metrics, giving each scene equal weight rather than pooling
all pixels. A macro RMSE is the mean of scene RMSE values, not a pooled RMSE.
No scene is dropped for an unfavorable result. All three scenes must be complete
before macro results are emitted.

Four directed contrasts per scene and in the macro report compare two to four
views for each modality, and adding K at each view count. Both improvements and
regressions are retained. No accuracy-improvement requirement gates CI.

## Uniform fusion and evidence boundaries

Each case retains the historical uniform fusion baseline: sampling stride 4,
5 cm voxels, 15 cm TSDF truncation, a 5 m integration limit and two million
candidate voxels per view. The pipeline retains the raw mesh and a separate
vertex-fan-split derivative with source-index audit. Topology and pinhole versus
learned-ray residuals remain diagnostics. The geometry scores above evaluate
model observations; they do not silently label the fused mesh with those scores.

Comparing uniform, visibility, consensus and learned reliability on identical
retained real-model observations is subsequent work. This stage supplies the
fixed multi-scene observations and common evaluation needed for that comparison.
It does not validate a complete object, watertight reconstruction, surface
self-intersections, CUDA performance or an actual print.

## Execution, integrity and replay

```bash
printforge mapanything-captured --scene structure_texture_far --case rgb_518_2v \
  --output artifacts/captured/structure_texture_far/rgb_518_2v \
  --cache artifacts/public-rgbd-cache --source-dir artifacts/dependencies/map-anything \
  --torch-home artifacts/torch --hf-home artifacts/hf

printforge mapanything-captured-summary --inputs artifacts/captured \
  --output artifacts/captured-summary
```

The twelve conditions are grouped into three GitHub scene jobs, at most two
concurrent, with a 50-minute job bound and 10-minute per-process bound. The shell
continues to all four cases after a failure and records a failing job. All 22
previous jobs remain; three scene jobs and one summary make 26 expanded jobs.
The summary runs after failed scene jobs unless the workflow is cancelled.

Every case checkpoints its stage and retains actual inference status, the full
fixed protocol and its SHA-256, source/checkout/package/run provenance, complete
scene manifest, model input hashes, runtime/source/checkpoint verification,
native metrics, predictions, reference depth/point/pose bundles, meshes, elapsed
time and process high-water RSS. RSS covers loading, inference and evaluation;
it is not GPU VRAM. Inference timing excludes setup and fusion. Different
GitHub hosts and one observation per condition do not establish a hardware speed
ranking.

The summary verifies complete case inventory, exact source/package/run identity,
fixed protocol and manifest, runtime pins, input hashes, bundle sizes and hashes,
array shapes/dtypes, source-ID traces and source-ray reference consistency.
Missing, stale, duplicate or malformed artifacts fail closed. It reads NPZ with
`allow_pickle=False`, recomputes paired metrics from retained arrays and writes
JSON/CSV/Markdown. Artifact names distinguish cases from summaries across retries.
All data/model artifacts have 30-day retention; the PR preserves principal
measurements and their evidence bindings. No user-local GPU is required.
