# Phase 2.5 — explicit metric constraints

## Question and evidence boundary

Phase 2.4 established substantial raw depth and camera-translation underprediction
on two additional captured scenes. It also found that lower depth error does not
necessarily give lower camera-XYZ error. Its observed outcomes remain in
[PR #9](https://github.com/volcano-code/PrintForge3D/pull/9) and
[run 68](https://github.com/volcano-code/PrintForge3D/actions/runs/47258538696).

This stage asks whether one supplied camera-baseline length or the model's native
pose conditioning improves those errors. It implements an explicit baseline
calibration API and native partial-pose inputs. It does not assume either method
will improve every scene. All losing conditions remain in the report.

The benchmark inputs are derived from the public TUM motion-capture reference.
They are **simulated external measurements**. These experiments do not establish
RGB-only metric reconstruction or the performance of a real measurement device.
The three sequences retain their original roles and unknown training overlap.

## Fixed experiment

All three existing scenes and selected frames are retained. The resolution,
pretrained checkpoint, upstream source/encoder revisions, dependency pins,
random seed, CPU thread limits and masking settings are unchanged. K is supplied
in all new comparisons. The six RGB-only captured conditions remain validated
and available in the historical captured comparison; the new constraint study
uses the six known-K baselines, avoiding a new calibration factorial.

| Mode | Additional information | Model execution |
|---|---|---|
| `raw` | RGB plus original-image K | Same-run captured K2/K4 outputs |
| `baseline` | One camera-center distance between frames 0/1 | Deterministic transformation of the raw output |
| `pose_geometry_only` | Poses for frames 0/1, metric scale encoding disabled | New isolated inference |
| `pose_metric` | Identical first-pair poses, metric scale encoding enabled | New isolated inference |

Each mode runs with two and four images, yielding eight scenarios per scene and
24 primary comparisons. Twelve new inference processes produce the native pose
arms. Four-view cases receive **no pose input for frames 2/3**. Both native arms
receive exactly the same pose matrices and differ only in `is_metric_scale`.
The scalar arm receives less information than the native arms: it has no supplied
rotation or translation direction. Their results must retain this distinction.

The machine-readable protocol is `evaluation/metric_protocol.py`; its canonical
JSON SHA-256 is retained with every case. Runtime flags cannot change the scene
inventory, input pair, view counts, resolution, thresholds or perturbations.

## Timestamp-specific input evidence

Pose inputs are interpolated at the selected **RGB timestamps**, using the pinned
`groundtruth.txt`, linear translation and shortest-path quaternion SLERP. The
existing 50 ms interpolation-bracket limit applies. The input module verifies
the complete source member's size and SHA-256 before decoding its records.

Only poses for the first two selected images are passed to the model. The input
record and model metadata retain image hashes, RGB/depth times, interpolation diagnostics,
camera-to-world matrices, baseline length, metre units and source provenance.
The original `groundtruth.txt` and `metric_inputs.json` are retained and hashed
in each case artifact, enabling the summary to reconstruct the supplied values.
The file contains additional reference records, but those records are not model
inputs. The adapter receives only the declared first pair.

Sensor depth is decoded **after** model inference. The established sensor-XYZ
evaluation continues using depth-time poses. The RGB/depth association offset
is retained; these timestamps are not silently treated as identical. No sensor
depth, reference pointmap or fitted depth scale enters either inference arm.

## Model contract

The pinned [upstream README](https://github.com/facebookresearch/map-anything/blob/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9/README.md),
[input utilities](https://github.com/facebookresearch/map-anything/blob/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9/mapanything/utils/inference.py)
and [model implementation](https://github.com/facebookresearch/map-anything/blob/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9/mapanything/models/mapanything/model.py)
support partial OpenCV camera-to-world pose inputs, provided view 0 has a pose.
They normalize relative translations before encoding pose structure and retain
the metric translation-scale feature only when its metric flag is enabled.

MapAnything already applies its predicted global metric scale to output points,
depth and camera translations. The adapter reads these final outputs without
applying the factor again. Supplied poses are soft conditions; predicted poses
and K remain model outputs. The upstream author confirms this behavior in
[issue #150](https://github.com/facebookresearch/map-anything/issues/150#issuecomment-4107297554).

`MapAnythingAdapter.predict` accepts explicit `camera_poses` and
`pose_scale_is_metric` arguments. Poses are rigid, finite matrices, with optional
missing entries for unconditioned views. Counts, first-view presence, a nonzero
baseline and explicit scale semantics are checked before inference. Preprocessed
float32 pose matrices and boolean flags are retained in metadata. The original
RGB-only and K-only paths keep their prior behavior.

## One measured-baseline operation

For predicted camera centers `C0`, `C1` and supplied length `b`, use

```math
s = b / \|C_1-C_0\|,\qquad
X' = C_0+s(X-C_0),\qquad
C_i'=C_0+s(C_i-C_0),\qquad d_i'=s d_i.
```

The same positive scalar changes every depth, world point and camera translation.
Rotations, intrinsics, confidence, validity, image identities and ordering remain
unchanged. The original batch is not mutated. This preserves camera rays and the
consistency between world pointmaps, camera poses and camera-Z depths.

The production operation accepts a batch, two image identities, a positive metre
length and a measurement-source label. It does not accept reference depth/XYZ or
fit any orientation, offset or translation direction. Nonfinite, nonpositive,
duplicate, missing and near-zero-baseline inputs are rejected; scales are not
clamped or replaced by identity. The benchmark fixes the minimum predicted
baseline to `1e-6` m.

```python
from printforge.foundation_models.metric_scale import calibrate_from_baseline

calibrated = calibrate_from_baseline(
    batch,
    baseline_m=measured_distance_m,
    image_ids=(batch.views[0].image_id, batch.views[1].image_id),
    measurement_source="capture_rig_measurement_001",
)
```

This operation enforces one supplied length; it does not certify the remaining
geometry. Metadata retains the factor, original and supplied baseline, image
identities, transformation convention and `metric_scale_verified=False`.
The benchmark explicitly uses `tum_mocap_rgb_time_simulated_measurement` as the
source label and retains the original prediction bundle bindings.

## Fair comparisons and secondary views

The primary comparison uses anchor frames 0/1, identical original sensor pixel
IDs and a common prediction-valid mask across all eight scenarios in each scene.
Each scenario's individual coverage also remains visible. This denominator can
differ from Phase 2.4's four-condition mask; the old comparison is produced
separately from the same-run raw artifacts.

For the four-view arms, a secondary comparison uses only frames 2/3, with common
support across the four modes. Both point clouds and camera-motion diagnostics
remain anchored at the **original camera 0**. Re-anchoring at camera 2 could hide
its error and is not allowed. These views were not supplied as pose inputs;
they are not described as held-out training data.

Metrics retain raw camera-Z errors, actual camera-XYZ errors, per-view relative
poses and exact sampled observed-point nearest-neighbor distances. References
use original sensor rays. A source-pixel stride of eight and thresholds of
1/2/5 cm retain the earlier definitions. Reference point samples use the full
sensor-valid domain, so missing predictions remain in the recall denominator.
Reference depth is in `(0,5]` m; larger positive predictions remain evaluated.

Each scenario reports its constraint state. A post-scaled array must not inherit
an annotation claiming no prediction correction. The calibrated pair's enforced
baseline length is a construction property, not independent accuracy evidence.
Native input-pair pose agreement is also reported as a conditioned diagnostic.
Four-view cameras 2/3 relative to camera 0 provide additional motion evidence.

Baseline sensitivity uses the same raw predictions and fixed length multipliers
`0.95`, `1.00` and `1.05`, retaining every resulting depth/XYZ error. This is a
controlled perturbation, not a statistical model of a real measurement device.
Scene metrics receive equal weight in macros; pixel pooling and averages of
per-scene RMSE must not be confused. No favorable-quality gate selects a winner.

## Cloud execution and artifacts

All 26 earlier GitHub jobs remain. Three new scene jobs run four fresh native
inference processes each, sharing the pinned installation and verified data and
checkpoint caches. Two scene jobs may run concurrently; each scene has a
50-minute limit and each command a 10-minute limit. Failures are retained while
the other declared cases continue.

The new summary requires both the twelve same-run captured cases and twelve
native cases, with matching source commit, checkout, package SHA, run URL,
protocol, source/weight locks, data identities and checked NPZ bundles. It
reconstructs pose inputs from the retained byte-pinned source, checks the native
input metadata and recomputes deterministic baseline transformations. Missing,
duplicate, stale or inconsistent evidence fails closed. The 20-minute summary
job emits JSON, CSV, Markdown and test evidence with 30-day retention.

```bash
printforge mapanything-metric --scene cabinet --case pose_metric_518_4v \
  --output artifacts/metric-cases/cabinet/pose_metric_518_4v \
  --cache artifacts/public-rgbd-cache \
  --source-dir artifacts/dependencies/map-anything \
  --torch-home artifacts/torch --hf-home artifacts/hf

printforge mapanything-metric-summary --inputs artifacts/metric-input \
  --output artifacts/metric-summary
```

These commands require the pinned runtime and the full declared artifact set;
GitHub Actions performs that setup. The user's local GPU remains the last
fallback. Native raw meshes retain their uniform-fusion and topology diagnostics.
Point-observation metrics do not score those meshes or establish closed surfaces,
full-object completeness, physical-size certification or printability.
