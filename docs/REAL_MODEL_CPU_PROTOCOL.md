# Real RGB model integration — Phase 2.2

This experiment exercises actual pretrained weights and real captured images on
a GitHub-hosted CPU runner. It is bounded integration evidence, separate from
the sensor-depth experiment and all analytic benchmarks. The report distinguishes
started, failed and completed execution; merely installing the adapter is not
reported as model inference.

## Fixed inputs and runtime

- First two RGB frames from the four-frame [TUM cabinet selection](PUBLIC_RGBD.md),
  approximately two seconds apart. The full archive and selected members have
  exact byte counts and SHA-256 hashes. The selection was fixed before model use.
- RGB only enters the model. Sensor depth and mocap pose are not supplied as model
  inputs. Sensor depth is decoded for comparison after prediction returns.
- MapAnything source `3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9` and DINOv2 source
  `7764ea0f912e53c92e82eb78a2a1631e92725fc8` are checked out and verified clean.
- Apache checkpoint `00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a`; its safetensors
  file is 4,914,062,480 bytes with SHA-256
  `fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201`.
  Config and model-card hashes are also checked before execution.
- CPU PyTorch 2.9.1, torchvision 0.24.1, torchaudio 2.9.1, UniCeption 0.1.7,
  Hugging Face Hub 0.36.0 and critical dependencies are explicitly constrained.
  Constraints are not a full transitive lock; `pip freeze` and `pip check` are
  retained so the exact resolved environment is visible.
- CPU FP32, AMP disabled, at most four intra-op threads, one inter-op thread,
  seed 0, memory-efficient inference with minibatch size 1.
- Pinned upstream RGB preprocessing uses `fixed_size=(224,168)`, patch size 14.
  This reduced resolution bounds CPU cost and is not the default 518-pixel
  quality configuration.

The complete machine-readable settings are in
[`mapanything_lock.json`](../src/printforge/foundation_models/mapanything_lock.json).
The adapter's strict state-dict load rejects missing or unexpected checkpoint
keys. An explicit cache path binds inference to the verified HF files; DINOv2 is
loaded from a pinned, prepopulated Torch Hub cache and its import path is checked.
No separate encoder checkpoint is downloaded by the pinned MapAnything loader.

## Output contract and fusion

The adapter requires camera-Z depth, world pointmaps, recovered pinhole intrinsics,
camera-to-world poses, masks and raw confidence. It checks input identity/count,
processed image dimensions, matrix shape and rigid poses, then transfers tensors
to CPU. Predicted metres remain marked `metric_scale_verified=False`.

The pinned model's `1 + exp(logit)` confidence is mapped to `1 - 1/confidence`.
This is an uncalibrated relative weight, not a probability. The current actual
model smoke uses uniform integration to establish the data path independently
of reliability policy; the other policies remain available through the bridge.

Fusion samples every fourth prediction pixel without interpolation and divides
the four intrinsic parameters by four. It uses 50 mm voxels, 150 mm truncation,
camera-Z range up to 5 m, a conservative observation-derived region, and at most
two million candidate voxels per view. The complete multi-view update is atomic.
These settings are coarse engineering limits, not print resolution.

The model also predicts learned rays. Recovered pinhole intrinsics approximate
those rays, so the report measures backprojection-versus-pointmap residuals.
That residual is an internal representation diagnostic, not ground-truth error.

## Sensor comparison and acceptance

The exact pinned upstream RGB crop/resize function aligns the sensor depth map to
each output image, using nearest-neighbor depth sampling. No scale, offset or
pose is fitted to improve depth errors. Per-view reports retain:

- Valid reference pixels and paired prediction coverage, including missing masks.
- MAE/RMSE in metres, absolute relative error and median prediction/sensor ratio.
- Fraction within a depth ratio of 1.25; predictions beyond 5 m remain errors
  against valid reference pixels rather than being dropped from the comparison.

The sensor reference is noisy and registered with finite calibration/timing
accuracy. It is not a ground-truth surface mesh. One public sequence may overlap
upstream training; no held-out/generalization claim is made.

Success requires actual model execution, two output views, nonzero sensor pairing
for every view and a nonempty fused surface. Quality metrics and topology remain
diagnostic; there is no post hoc threshold requiring an apparent improvement.
Raw meshes are retained even when OBJ export rejects their index topology. An
explicit vertex-fan split may provide an additional OBJ and full before/after
audit, without filling holes or changing triangle coordinates.

## Execution and artifacts

The `mapanything-cpu` GitHub job waits for the captured-data integration job,
checks out the pinned source repositories, installs the isolated CPU runtime,
verifies cached/downloaded weights and runs:

```bash
printforge mapanything-smoke \
  --cache artifacts/public-rgbd-cache --output artifacts/mapanything \
  --source-dir artifacts/dependencies/map-anything \
  --torch-home artifacts/torch --hf-home /tmp/printforge-hf
```

The runner explicitly sets `XFORMERS_DISABLED=1`. The job has a 40-minute limit;
the inference/preparation command has a 25-minute limit. A partial report is
saved at stage boundaries so loading failure, timeout or process termination is
not confused with successful inference. Ordinary exceptions also record type
and message. A killed process may leave the last completed stage only.

Artifacts include the JSON report, actual prediction arrays in `predictions.npz`
(load with `allow_pickle=False`), raw/derived geometry when available, and the
resolved dependency environment. Reports record source and checkout commits,
package hash, runner resources, timing and process peak RSS. RSS includes loading
and subsequent fusion and must not be interpreted as GPU VRAM. Artifacts are
retained for 30 days; PR descriptions retain observed results and exact run links.

DTU/general-scene accuracy, full-object completeness, calibrated confidence,
GPU acceleration, object segmentation, watertight repair, wall thickness and
physical printing remain future work.
