# Cloud validation architecture — Phase 2.6

GitHub Actions provides thirty-one jobs after matrix expansion: the thirteen
original jobs, eight Phase 2.3 ablation cases and their summary, three captured
scene jobs (four isolated conditions each) and a twelve-condition summary,
three native pose-conditioning scene jobs, one metric-constraint summary,
and one CPU RGB-geometric refinement job.
Source writes are completed in a
cloud checkout; the user's GPU environment is reserved for later target-hardware
validation. CI permissions are read-only, each job has a timeout, and newer runs
cancel obsolete runs for the same pull request.

| Job | Evidence |
|---|---|
| Python | All dependency-free unit tests and Ruff; JUnit artifact |
| Geometry | Camera/TSDF invariants, extraction, topology, triangle distances and analytic fixtures; JUnit |
| Visibility | Occlusion/contradiction semantics, rollback, multi-object fixtures and metric failure controls; JUnit |
| Model contracts | Strict shapes, intrinsics, rigid poses, units, pinned optional-adapter runtime mocks; JUnit |
| C++ | Release CMake/CTest; checks remain active with NDEBUG |
| Native Python | Explicitly builds and imports pybind11 extension; nine parity/error cases against Python; JUnit |
| CPU container | Builds development image and runs CPU validation inside that image |
| Synthetic benchmark | Analytic multi-view depth → TSDF → mesh → distance/topology report; JSON and four OBJ files |
| Visibility benchmark | Fourteen paired stress cases; JSON, CSV, one reference mesh and 28 method meshes (OBJ or diagnostic JSON) |
| Consensus benchmark | Python 3.11.18 historical-input replay, 17 three-method cases, raw and derived meshes, triangle-geometry hashes and vertex-source audit mapping |
| CVRN CPU | Pinned CPU PyTorch, feature/loss/train/checkpoint tests, 120-step scene-disjoint training, held-out uniform/learned fusion; JSON, checkpoint and eight OBJ files |
| Public RGB-D | Four fixed real TUM sensor frames, two fusion policies, source/hash checks, pose interpolation, support and topology audit; JSON and meshes |
| MapAnything CPU | Actual pinned Apache weights on two fixed RGB frames, audited source/encoder/runtime, strict output contract, sensor depth diagnostics and fused mesh; depends on Public RGB-D |
| MapAnything ablation × 8 | Fixed 2 × 2 × 2 resolution/calibration/view-count matrix; actual pinned preprocessing tests, pretrained inference, raw error and coverage diagnostics, predictions, meshes and environment capture; depends on MapAnything CPU |
| Ablation summary | Requires all eight cases and preserves every comparison, including failures and regressions; protocol/summary tests and downloadable combined reports |
| Captured scenes × 3 | Four isolated 518-resolution configurations per scene; actual model inference, source-ray camera XYZ, depth/pose diagnostics, retained reference/prediction arrays and uniform meshes |
| Captured summary | Requires all twelve cases; source/runtime/data/bundle integrity checks, common-pixel 3D and observed-point metrics, per-scene and equal-scene macro reports |
| Native metric scenes × 3 | Four isolated K2/K4 processes with first-pair RGB-time pose inputs and explicit metric/nonmetric flags; retained original pose-source bytes, input audits, predictions and meshes |
| Metric summary | Requires twelve raw and twelve native reports from the same source/run; reconstructs source-bound constraints, baseline calibration, common-mask primary/secondary geometry, fixed measurement sensitivity and equal-scene macros |
| Geometric refinement | Validates all 24 source conditions, then a four-view six-stage ladder on baseline/native metric sources; actual CPU SIFT, metric triangulation and PnP, hard camera constraints, sparse depth calibration, residual-energy attribution, all derived arrays and 12 paired fusion outputs |

Core installation has no required third-party runtime libraries. Optional PyTorch
and native tests can skip in a generic developer suite. Their dedicated jobs
explicitly import the dependency before pytest, so an unavailable dependency
cannot silently satisfy the required job. Foundation model weights are never
required by the contract job.

Test-only JUnit artifacts are retained 14 days; benchmark/training artifacts are
retained 30 days. Source commit, checkout commit, run links and/or source hashes
are recorded in experiment manifests. Actual status is obtained from the exact
workflow run, not a static pass badge or a previous commit's result.

## Evidence limits

A successful CPU run proves only the configured cases and checks. The narrow-band
sphere diagnostic intentionally preserves incomplete support. CVRN has no gate
requiring better held-out geometry: all scene deltas, including regressions, are
reported. Full details are in [SYNTHETIC_BENCHMARK.md](SYNTHETIC_BENCHMARK.md) and
[CVRN_CPU_BASELINE.md](CVRN_CPU_BASELINE.md). The visibility benchmark gates
paired-input integrity, scenario activation and a coarse clean-scene baseline;
its stress accuracy/completeness, topology and method deltas remain diagnostic.
See [VISIBILITY_STRESS_BENCHMARK.md](VISIBILITY_STRESS_BENCHMARK.md).
The consensus benchmark preserves the frozen cases and adds three fixed
corruption seeds. It gates observation-support preservation and explicit
triangle-preserving vertex splits, with quality deltas remaining diagnostic.
Byte-level historical input matching is enforced on its pinned runtime;
cross-runtime hashes can differ. See [CONSENSUS_BENCHMARK.md](CONSENSUS_BENCHMARK.md).

The real-data jobs use Python 3.12 on ubuntu-24.04. Public input decoding
installs pinned Pillow explicitly. The model job installs pinned CPU Torch,
checks both source checkouts and the full model file hashes, and uses a verified
cache with strict checkpoint loading. Its 40-minute job limit and 25-minute
command limit bound the experiment. Weight/data caches contain upstream public
assets; reports/meshes/arrays are separate artifacts. The actual status and
partial failure stage are recorded in the report, including when model execution
did not complete. See [REAL_MODEL_CPU_PROTOCOL.md](REAL_MODEL_CPU_PROTOCOL.md).

## Fixed real-model ablation matrix

The existing two-view, reduced-resolution model smoke runs before the new matrix.
This preserves its independent integration evidence and prewarms the verified
public-image and model-weight caches. Every matrix job repeats the same immutable
source/encoder checkout and pinned CPU dependency bootstrap. Its preprocessing
tests exercise the actual upstream image utilities before model inference.

| Case | Resolution configuration | Input calibration | Views |
|---|---|---|---:|
| `rgb_224_2v` | Fixed 224 × 168 | RGB only | 2 |
| `rgb_224_4v` | Fixed 224 × 168 | RGB only | 4 |
| `known_k_224_2v` | Fixed 224 × 168 | RGB and supplied intrinsics | 2 |
| `known_k_224_4v` | Fixed 224 × 168 | RGB and supplied intrinsics | 4 |
| `rgb_518_2v` | Upstream 518 mapping | RGB only | 2 |
| `rgb_518_4v` | Upstream 518 mapping | RGB only | 4 |
| `known_k_518_2v` | Upstream 518 mapping | RGB and supplied intrinsics | 2 |
| `known_k_518_4v` | Upstream 518 mapping | RGB and supplied intrinsics | 4 |

At most two ablation jobs run concurrently. `fail-fast: false` lets the remaining
predeclared cases finish when one fails; each case retains its own 40-minute job
limit, 25-minute inference command limit and 30-day artifact. Input depth and
reference poses are used for evaluation, while the calibrated conditions supply
camera intrinsics only. Original prediction scale and missing-data coverage remain
visible. A lower error in one condition is a diagnostic observation, not a
required success gate.

The summary runs after the matrix even when a case fails, unless the workflow is
cancelled. Artifact download errors do not prevent the summary command from
recording missing evidence. A successful summary requires all eight case reports;
partial results cannot be presented as a complete experiment. Case artifacts
contain predictions, per-case reports, mesh outputs, preprocessing JUnit results
and `pip freeze`. The separate summary artifact contains combined reports and
protocol/summary JUnit results. Its artifact name is outside the download pattern
so a rerun cannot accidentally ingest an earlier summary as a new case.

No GPU runner is configured. Two/four views and three captured sensor sequences
do not validate broad reconstruction quality, DTU evaluation, CUDA performance
or a physical print. Later GPU
reports must record hardware, driver, runtime versions, input resolution/view
count, peak VRAM and warm/cold latency separately from CPU evidence.


## Captured-scene geometry extension

The three scene jobs depend on the unchanged real-model smoke, share pinned
installation and public caches across four fresh processes, and run at most two
scenes concurrently. Each process has a 10-minute command limit; the scene job
has a 50-minute bound. A failed condition does not prevent the other three from
running. All reports, bundles and failure stages are uploaded with 30-day
retention, together with preprocessing and geometry JUnit and the environment.
The complete summary is separate from the case artifact pattern and has a
15-minute limit.

Original sensor-ray camera points and actual model pointmaps are compared at
identical source pixels. Observed-point recall uses every valid reference sample
on the fixed lattice, retaining missing-prediction penalties. Neither shared
masks nor an incomplete scene inventory may silently improve the aggregate.
The detailed fixed selection, geometry definitions, quality limitations and
replay commands are in [CAPTURED_GEOMETRY_PROTOCOL.md](CAPTURED_GEOMETRY_PROTOCOL.md).

## Metric constraint extension

The three native scene jobs share the existing pinned runtime/cache setup and
run after the unchanged model smoke. Each job runs four fresh processes, with
at most two scenes concurrently, a 50-minute job timeout and 10-minute command
timeouts. Actual upstream pose preprocessing and new metric invariant/input
tests precede inference. A failed arm does not omit the remaining arms.

Only first-pair RGB-time mocap poses are supplied; sensor depth remains
evaluation-only. The model's metric and nonmetric pose arms receive identical
pose matrices and differ only in their scale flag. All outputs remain learned
predictions. The single-length calibration is computed deterministically from
the same-run raw K baselines and records its simulated measurement provenance.

The metric summary depends on both raw and native scene matrices, downloads
their disjoint case-artifact patterns, and checks all reports and original
pose-source bytes. It runs after failures unless canceled and retains its
failure report. Primary anchors and secondary unconditioned views use fixed
common masks; secondary geometry stays in camera 0's frame. All perturbations,
scene regressions and changed denominators are visible. The summary has a
20-minute timeout; all metric artifacts have 30-day retention. See
[METRIC_CONSTRAINT_PROTOCOL.md](METRIC_CONSTRAINT_PROTOCOL.md).
