# Cloud validation architecture — Phase 2.1

GitHub Actions provides eleven independent jobs. Source writes are completed in a
cloud checkout; the user's GPU environment is reserved for later target-hardware
validation. CI permissions are read-only, each job has a timeout, and newer runs
cancel obsolete runs for the same pull request.

| Job | Evidence |
|---|---|
| Python | All dependency-free unit tests and Ruff; JUnit artifact |
| Geometry | Camera/TSDF invariants, extraction, topology, triangle distances and analytic fixtures; JUnit |
| Visibility | Occlusion/contradiction semantics, rollback, multi-object fixtures and metric failure controls; JUnit |
| Model contracts | Strict shapes, finite intrinsics, rigid poses, units and shape-only optional-adapter mocks; JUnit |
| C++ | Release CMake/CTest; checks remain active with NDEBUG |
| Native Python | Explicitly builds and imports pybind11 extension; nine parity/error cases against Python; JUnit |
| CPU container | Builds development image and runs CPU validation inside that image |
| Synthetic benchmark | Analytic multi-view depth → TSDF → mesh → distance/topology report; JSON and four OBJ files |
| Visibility benchmark | Fourteen paired stress cases; JSON, CSV, one reference mesh and 28 method meshes (OBJ or diagnostic JSON) |
| Consensus benchmark | Python 3.11.18 historical-input replay, 17 three-method cases, raw and derived meshes, triangle-geometry hashes and vertex-source audit mapping |
| CVRN CPU | Pinned CPU PyTorch, feature/loss/train/checkpoint tests, 120-step scene-disjoint training, held-out uniform/learned fusion; JSON, checkpoint and eight OBJ files |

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

No GPU runner is configured. No foundation-model checkpoint inference, real DTU
reconstruction, CUDA performance or physical print is validated here. Later GPU
reports must record hardware, driver, runtime versions, input resolution/view
count, peak VRAM and warm/cold latency separately from CPU evidence.
