# Cloud-first status — Phase 3.0

## Current branch and delivery boundary

The active implementation is on `research/cloud-first-phase3-0`, stacked on
Phase 2.9 evidence `04405edd756e0f25690109e9a02bfc9fba4cba06`. Its input protocol
was published separately in `3a091025a39a048d3a09d2c1c9b9bf7806a924d9` before
model inference on this case. Research branches are
not equivalent to `main`; this milestone does not merge or promote a correction
policy. Development and verification use the cloud workspace and GitHub Actions.
The user's local GPU is not required.

## Implemented in this milestone

- Byte-pinned CO3D toyplane inputs, with eight fixed known frames, original RGB
  and soft masks, binary foreground, estimated intrinsics, license and explicit
  provenance. Hidden placeholder annotations are excluded; reserved rows remain
  metadata only.
- Opt-in MapAnything original-pixel traces through actual upstream resizing and
  cropping, checked against normalized RGB and processed intrinsics. The object
  CLI enables them for masked jobs; existing study defaults stay unchanged.
- Strict foreground/model-valid intersection, complete per-view mask audit and
  raw prediction retention. Existing mask changes invalidate fusion while
  preserving prediction; changing whether mappings are required is conservative.
- A fresh eight-view CPU object CLI study, exact resume and mesh-only recovery,
  per-command logs/resource accounting and fixed failure preservation.
- Independent fixed-case transform/foreground/triangle checks and a self-contained
  interactive HTML view built from the actual input and mesh arrays.

The dedicated [GitHub object run](https://github.com/volcano-code/PrintForge3D/actions/runs/48009025244)
completed both jobs, including 1,538 unit tests and 50 actual upstream checks
with zero skips, fresh model invocation, exact resume, mesh recovery and audit.
The downloaded arrays passed the independent audit again. The actual mesh has
240,454 triangles and 25,368 boundary edges; fan splitting removes 81 indexed
nonmanifold vertices without changing triangle coordinates. The fresh CLI took
268.46 s with 9.60 GiB peak-process RSS. This is an engineering delivery with
open geometry, not a printability or physical-scale validation. All 35 existing
CI jobs passed. The exact HTML also passed the separate cloud Chrome check at
desktop and narrow viewports, including actual Chinese glyphs, interaction,
image switching and numerically exact research OBJ downloads. Visual inspection
confirmed readable Chinese after fixing the runner's missing-font environment.

See [the complete results and verification boundaries](research/PHASE_3_0_RESULTS.md),
[the frozen object protocol](MASKED_OBJECT_PROTOCOL.md) and
[the task guide](OBJECT_PIPELINE.md).

## Retained from Phase 2.9

- A strict object input contract with content hashes, masks/calibration checks,
  explicit RGB-only/measured-baseline/reference-assisted modes, and repeated
  input verification.
- A real `prediction → fusion → mesh → report` task runner with persistent stage
  state, atomic writes, source/runtime/cache identities, failed-stage recovery,
  exact artifact checks, raw/derived meshes and explicit quality limits.
- `printforge object-validate` and `printforge object-run`, supporting explicit
  retained NPZ inputs and lazy loading of the existing pinned CPU adapter.
- Post-hoc four-way diagnosis of source, pose-only, depth-only and joint retained
  candidates. Its protocol is separate from production acceptance, and no
  reference-based candidate selection is introduced.
- Phase 2.8.1 results and independent transport/report/dense-metric/mesh audits.
  The original research workflow is retained; an additional workflow verifies
  retained evidence and task recovery without needing another model inference.

See the [Phase 2.9 delivery and cloud verification](research/PHASE_2_9_RESULTS.md),
[OBJECT_PIPELINE.md](OBJECT_PIPELINE.md),
[Phase 2.8 results](research/PHASE_2_8_RESULTS.md), and
[Phase 2.9 diagnostic results](research/PHASE_2_9_DIAGNOSTICS.md).
Final validation counts and exact GitHub runs belong to the milestone result
record and PR, not to this implementation inventory.

## Phase 2.8 evidence and decision

The completed Run 73 (`47330137099`) used production source `bad9c0ca` and
35 successful jobs. Its report covered five scenes, 50 derived cases, 100
comparisons and 40 view decisions. The subsequent independent audit checked
233 exact retained files, 40,577 report arithmetic assertions, 86,424 metric
assertions, and 892,368 ordered mesh triangles. These are distinct, overlapping
checks, not additive tests or statistical samples.

The fixed spatial rule reduces accepted decisions from 13 to 3. It still accepts
the two known harmful structured-scene baseline anchor corrections, rejects
8 additional beneficial candidates, and blocks 2 additional harmful candidates.
It does not increase pose coverage. All 20 raw and fan-split meshes remain open.
The results do not support promoting this rule to the default.

## Current capability limits

The previous four-frame TUM task remains an integration replay. The new eight-view
CO3D toyplane study is one public object with estimated SfM intrinsics and unknown
training overlap. It has no independently verified physical scale or complete
reference surface. The runner does not certify complete coverage, surface
accuracy, watertight geometry or printable output. New masked model tasks use
byte-bound upstream mappings; legacy retained bundles may still rely on an
explicit original-grid declaration. The optional CPU model command is bounded to
12 views; the frozen study uses eight. C++ acceleration, broader object quality
evaluation, a hosted application, slicer integration and physical printing remain
subsequent work. The offline mesh review does not certify these properties.

## Retained from Phase 2.6

Phase 2.6 implements explicit calibrated pinhole geometry and RGB-supported
metric refinement. The four-view study uses the same three captured scenes and
two fixed sources: one-baseline-calibrated raw K output, and native metric pose
output. Six stages retain learned points, predicted-K pinhole points, supplied-K
pinhole points, hard first-pair poses, image-estimated later poses, and finally
image-derived per-view depth scales. The source masks and confidence remain fixed.

Only RGB images, original/processed calibration, the first two declared RGB-time
poses and model predictions enter the production path. Original-image SIFT
matches provide triangulated landmarks; bounded PnP estimates cameras 2/3. A
fixed median-log-ratio operation calibrates depth when sparse support is adequate.
Unavailable estimates keep source predictions with explicit audit reasons. These
are reference-derived simulated pose inputs, not independent device measurements.

The evaluator separates along-ray/transverse camera error and local-shape,
rotation and translation contributions in the original camera-0 frame, including
signed cross terms. This is evaluation-only attribution, not an oracle correction.
All 30 previous expanded CI jobs remain unchanged, and one pinned OpenCV/NumPy CPU
job adds 36 primary and 36 secondary comparisons plus 12 paired fusion outputs.
Every source, constraint, derived batch and sparse observation is retained.
See [GEOMETRIC_REFINEMENT_PROTOCOL.md](GEOMETRIC_REFINEMENT_PROTOCOL.md) and the exact
PR/run for actual outcomes; no favorable quality result is required by CI.

## Retained from Phase 2.5

Phase 2.5 implements explicit one-baseline calibration and partial camera-pose
conditioning. It investigates the measured raw metric underprediction with
three fixed scenes and both two/four-view conditions. Raw known-K predictions,
one supplied baseline, native pose structure and native metric poses are kept
as separate modes with different declared input information.

Benchmark measurements come from the pinned motion-capture reference and are
labeled simulated external inputs. Pose priors use RGB timestamps and only
frames 0/1; sensor references keep depth timestamps. Sensor depth is decoded
after inference. Frames 2/3 provide geometry and motion checks without supplied
poses, retaining original camera 0 as the comparison origin. Original raw
outputs, per-scene regressions, individual coverage, fixed +/-5% baseline
sensitivity and all modes remain available; no quality-improvement gate is used.

All 26 previous jobs remain, plus three native scene jobs and a strict summary,
for 30 GitHub CPU jobs. The summary verifies the same-run raw and native evidence,
reconstructs input poses from retained byte-pinned source records, and preserves
truthful transformation metadata. The user's local GPU remains a last fallback.
See [METRIC_CONSTRAINT_PROTOCOL.md](METRIC_CONSTRAINT_PROTOCOL.md) and the exact
PR/run for observed results. The experiment does not certify measured deployment
performance, global shape accuracy, complete surfaces or physical printing.

## Retained from Phase 2.4

Phase 2.4 freezes the recommended 518 mapping and evaluates all four RGB/known-K
and two/four-view configurations on three fixed captured TUM scenes. Exact raw
pixel traces align the first two anchor frames. Reference XYZ uses original
sensor rays; predicted XYZ remains the actual learned pointmap. Paired camera
3D, relative pose and sampled observed-point correspondence complement raw depth.
A sensor-only reference denominator exposes missing predictions. Per-scene and
equal-scene macro reports retain all four contrasts and every regression.

Two new byte-pinned static scenes preserve the original cabinet fixture. The
selection uses metadata before inference: one requested row exceeds the existing
20 ms synchronization limit and advances by one under a fixed bounded rule. No
sensor depth or reference pose enters the model. Training overlap is unknown;
observed-point recall does not establish full-object completeness or printability.

Three scene jobs share setup across four isolated model processes each. Together
with a strict twelve-case summary and all 22 prior jobs, the workflow expands to
26 jobs. Source/run/runtime, manifests, input identities and NPZ checksums are
validated before comparisons. Missing or stale evidence fails closed. Actual
outcomes belong to the exact PR/run rather than this protocol description. See
[CAPTURED_GEOMETRY_PROTOCOL.md](CAPTURED_GEOMETRY_PROTOCOL.md) and
[PUBLIC_RGBD_SCENES.md](PUBLIC_RGBD_SCENES.md). User-local hardware remains the
last fallback; the current protocol uses standard cloud CPU execution.


## Retained from Phase 2.3

Phase 2.3 diagnoses the large real-model depth errors observed in Phase 2.2.
It adds optional known-intrinsics conditioning without supplying reference
depth or poses, while preserving the historical RGB-only path. The output K
remains the model's prediction; a supplied calibration is not silently used
to replace it or to certify predicted metre scale.

A predeclared 2x2x2 factorial compares 224/518 preprocessing, RGB/known K and
two/four views. All twelve one-factor contrasts use anchor frames 0/1. Exact
original pixel-ID traces align sensor samples across resolutions; both
individual coverage and the all-case shared prediction mask are reported.
Depth bias/range, calibration, relative pose, internal pinhole residuals and
raw mesh topology remain distinct diagnostics. No offset or scale is fitted.

The expanded GitHub workflow has 22 jobs, retaining the original 13 and adding
eight isolated real-model cases plus a completeness/provenance-checked summary.
There is no quality-improvement gate. Partial cases, runtime failures and
missing artifacts remain visible instead of changing the protocol after the
fact. See [MODEL_ABLATION_PROTOCOL.md](MODEL_ABLATION_PROTOCOL.md) and the exact
PR/run for observed outcomes. Local user hardware remains the last fallback.

## Retained from Phase 2.2

Phase 2.2 connects real captured inputs to the geometry pipeline. Four fixed TUM
Freiburg3 cabinet RGB-D frames have pinned archive/member hashes, registered
camera-Z depth in metres, published undistorted intrinsics and motion-capture
camera-to-world poses interpolated to depth timestamps. Captured sensor fusion
runs uniform and consensus methods with the same inputs and retains topology
and observation-support audits. It does not claim a ground-truth surface mesh.

The shared reconstruction-to-fusion bridge checks units, poses, intrinsics,
confidence and masks, explicitly converts along-ray depth, and performs atomic
multi-view updates. Integer pixel sampling updates intrinsics consistently.

A separate bounded MapAnything CPU job uses the first two RGB images only,
checks exact source/encoder/checkpoint revisions and full weight hashes, and
loads the actual Apache weights with strict key matching. Its report records
execution status, true model outputs, unaligned sensor-depth diagnostics,
backprojection residuals, fusion/topology, resource usage and limitations.
The model's predicted metric scale and confidence remain unverified claims;
unit conversion and a successful smoke gate do not certify them.

Thirteen jobs retain all previous analytic, C++, native, container and CVRN gates
and add real sensor and real model integration. Consult the exact run/PR for
observed success or failure, rather than treating this protocol description as
an execution result. See [PUBLIC_RGBD.md](PUBLIC_RGBD.md),
[REAL_MODEL_CPU_PROTOCOL.md](REAL_MODEL_CPU_PROTOCOL.md) and
[CI_ARCHITECTURE.md](CI_ARCHITECTURE.md).

## Retained from Phase 2.1

Phase 2.1 adds an opt-in positive-support consensus rule with a positive weight
floor. It treats the two-view near/far disagreement symmetrically while retaining
the existing visibility classifications and both previous fusion baselines.
Keeping voxel support does not imply unchanged surface geometry or completeness.

An explicit vertex-fan split operation separates disconnected triangle fans by
duplicating coincident indexed vertices. It preserves every ordered triangle
coordinate, face count and boundary edge, and records an auditable source-index
mapping. Raw meshes and derived OBJ files are retained separately. Geometric
self-contact and holes remain outside this operation's guarantees.

A new eleventh GitHub job evaluates all three methods on the 14 frozen cases
and three predeclared mixed-corruption seeds. Strict historical observation
hash matching is enabled on the pinned Python 3.11.18 CI runtime. Raw geometry
metrics, per-case regressions, voxel-support checks and topology audits are
saved with the exact source/run provenance. See
[CONSENSUS_BENCHMARK.md](CONSENSUS_BENCHMARK.md) for the fixed protocol.

## Retained from Phase 2.0

Phase 2.0 connects the Phase 1.9 visibility rule to actual paired depth-to-mesh
experiments. Fourteen deterministic cases cover mutually occluding objects,
view count, missing/invalid depth, near/far outliers, partial coverage,
translation/rotation error, tolerance and reverse input order. Uniform and
visibility fusion receive the same observations and configuration.

Evaluation reports analytic accuracy, full-scene completeness, per-object
recall, fixed-threshold precision/recall/F-score, components and topology.
All regressions remain in JSON/CSV and mesh artifacts. The clean-case gate is
a predeclared coarse check; stress improvement is not required for CI success.

Multi-view visibility fusion is atomic. A bad later frame or work-limit error
does not leave earlier updates in the caller's volume. Rollback, saturation
parity, invalid depths, masks, rotated projections, numerical edge cases and
the false-far ambiguity have focused regression tests. The workflow now has
ten jobs, including the full paired visibility stress benchmark.

See [VISIBILITY_STRESS_BENCHMARK.md](VISIBILITY_STRESS_BENCHMARK.md) for the fixed
protocol and [CI_ARCHITECTURE.md](CI_ARCHITECTURE.md) for evidence boundaries.

## Retained from Phase 1.9

- All Phase 1.8 camera-aware TSDF, surface extraction, OBJ export, topology,
  analytic sphere/plane benchmark and CPU CVRN baseline are retained.
- New visibility classification separates consistent observations, nearer
  occluders, visible free-space contradictions and unobserved source pixels.
- Occlusion and missing support are neutral; only contradictions among views
  where the reference point should be visible reduce its fusion weight.
- Six normalized visibility features and integer per-pixel evidence counts are
  exposed independently of the existing four-channel CVRN model.
- New grid-bound visibility-aware multi-view TSDF integration returns per-frame
  observation counts and auditable per-view evidence.
- Analytic ellipsoid depth rendering expands procedural coverage beyond planes
  and spheres.
- Bidirectional curved-scene evaluation reports reconstructed-to-reference
  Accuracy, reference-to-reconstruction Completeness, symmetric Chamfer L1/L2,
  F-score and full mesh topology.
- Dedicated tests cover visibility semantics, translated-camera reprojection,
  missing depth, occlusion, contradictions, and curved analytic geometry.
- GitHub Actions adds a dedicated visibility job and extends geometry/benchmark
  validation. The synthetic artifact now includes an ellipsoid OBJ.

## Interpretation

Visibility-aware weighting is a deterministic rule-based baseline, not a
learned reliability result. It deliberately avoids treating occlusion or lack
of source coverage as evidence that a valid reference point is wrong. Its
contradiction rule still depends on camera calibration, pose quality, depth
noise, and chosen physical tolerances.

The ellipsoid benchmark reports both accuracy and completeness. A low
reconstructed-to-reference distance alone can hide missing surfaces; the
reverse direction measures how much of the reference shape is absent from the
reconstruction. Topology is reported separately and is not inferred from F-score.

## Not established

Broad real-scene reconstruction quality, DTU results, camera pose estimation
improvement, GPU/CUDA acceleration, self-intersection certification, automatic
mesh repair, wall-thickness analysis and physical printing remain unestablished. CPU results do not establish target-device
performance. The learned CVRN architecture remains unchanged pending a stronger
geometric training/evaluation dataset.

## Next stage

1. Use the fixed geometry ladder and error attribution to identify residual
   limitations, retaining every sparse-support failure and scene regression.
2. Validate actual metric measurements and a documented scene split; establish
   reference-surface and full-object evidence where suitable truth exists.
3. Compare fusion policies on identical observations and declared metric inputs,
   preserving raw observations and each method's per-scene failure modes.
4. Profile validated CPU geometry and then implement equivalent C++ operations.
5. Use a GPU for work that cannot be credibly evaluated on cloud CPU runners;
   the user's local target hardware remains the final fallback.
