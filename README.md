# PrintForge3D

**An open-source, print-aware multi-view 3D reconstruction and mesh-quality pipeline.**

PrintForge3D is an eight-week engineering and research project targeting reliable geometry reconstruction from multi-view RGB images, geometry-preserving mesh repair, and 3D-printability analysis.

> **Project status — Phase 2.6:** A fixed four-view geometry study adds explicit pinhole reconstruction, hard first-pair poses, RGB landmark triangulation, additional-view PnP and per-view image-geometric depth calibration. A six-stage ladder on both baseline-calibrated and native metric predictions separates the effects of ray, pose and depth changes. The first pair uses reference-derived simulated measurements; sensor depth and later reference poses remain evaluation-only. All 30 previous CI jobs remain, plus one CPU geometry job retaining every stage, fallback, error decomposition and paired mesh. Consult the exact run for outcomes; physical scale, full surfaces and printability remain unverified.

## Goals

1. Establish a reproducible classical reconstruction baseline using COLMAP.
2. Compare classical multi-view stereo with a licensed, reproducible learned reconstruction path.
3. Research cross-view reliability estimation for uncertainty-aware geometric fusion.
4. Build native C++ geometry primitives and profile performance before adding CUDA kernels.
5. Validate mesh topology and printability without silently changing user geometry.
6. Deliver a usable application with reproducible evaluation and real-print evidence.

## Pipeline direction

```text
Multi-view RGB + camera metadata
              |
              v
     COLMAP SfM / MVS baseline
              |                     Learned reconstruction (optional)
              +-------------------------------+
                              |
                              v
               Cross-view reliability estimates
                              |
                              v
                 Uncertainty-aware fusion
                              |
                              v
                 Surface / mesh extraction
                              |
                              v
             Mesh validation and repair proposals
                              |
                              v
        Printability checks -> STL / 3MF export
```

The first implementation prioritizes a measurable COLMAP baseline. A neural rendering representation such as 3D Gaussian Splatting is not treated as a watertight solid model by itself.

## Repository layout

- `src/printforge/`: Python package, CLI, reconstruction, foundation-model contracts/adapters, and evaluation.
- `cpp/`: native C++ geometry core and optional Python bindings.
- `tests/`: unit, integration, and regression tests.
- `configs/`: experiment and pipeline configuration.
- `datasets/`: manifests and documentation only; large/raw data is not committed.
- `docs/`: architecture, data protocol, benchmarks, and decisions.
- `scripts/`: reproducible developer and baseline helpers.

## Quick start (Python core)

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
printforge doctor
```

The core package deliberately keeps COLMAP and Open3D optional. Install the relevant system tools and Python extras when running reconstruction:

```bash
# Install COLMAP using your Linux distribution or the official build instructions.
# Then install optional Python vision dependencies:
python -m pip install -e ".[vision]"
printforge colmap-run --help
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for setup, [docs/BASELINE_PROTOCOL.md](docs/BASELINE_PROTOCOL.md) for the first benchmark protocol, [docs/PHASE_1_5_TECH_AUDIT.md](docs/PHASE_1_5_TECH_AUDIT.md) for model/license decisions, and [docs/MAPANYTHING_ADAPTER.md](docs/MAPANYTHING_ADAPTER.md) for isolated model setup.

## Cloud CPU acceptance

```bash
printforge synthetic-benchmark --output artifacts/geometry
printforge visibility-benchmark --output artifacts/visibility-stress
printforge consensus-benchmark --output artifacts/consensus
# Real captured sensor inputs (downloads a pinned 507 MB archive once):
python -m pip install -e ".[public-data]"
printforge public-rgbd-benchmark --cache artifacts/public-rgbd-cache --output artifacts/public-rgbd
# Optional CPU reliability training after installing the PyTorch dependency:
python -m printforge.reliability.train --output artifacts/cvrn --steps 120 --seed 17
```

GitHub Actions runs these and retains meshes, metrics and a small training checkpoint.
The sphere fixture explicitly reports the tradeoff between truncation support,
closure and error; the reliability report retains every held-out scene regression.
See [synthetic benchmark](docs/SYNTHETIC_BENCHMARK.md),
[visibility stress evaluation](docs/VISIBILITY_STRESS_BENCHMARK.md),
[consensus and topology evaluation](docs/CONSENSUS_BENCHMARK.md),
[public RGB-D integration](docs/PUBLIC_RGBD.md),
[pinned real model experiment](docs/REAL_MODEL_CPU_PROTOCOL.md),
[fixed model ablation](docs/MODEL_ABLATION_PROTOCOL.md),
[captured-scene geometry protocol](docs/CAPTURED_GEOMETRY_PROTOCOL.md),
[metric constraints and pose-input protocol](docs/METRIC_CONSTRAINT_PROTOCOL.md),
[RGB geometric refinement protocol](docs/GEOMETRIC_REFINEMENT_PROTOCOL.md),
[cross-view tracks and heldout RGB validation](docs/TRACK_VALIDATION_PROTOCOL.md),
[spatial evidence and external-scene validation](docs/SPATIAL_VALIDATION_PROTOCOL.md),
[CVRN CPU baseline](docs/CVRN_CPU_BASELINE.md),
[cloud status](docs/CLOUD_FIRST_STATUS.md), and [CI architecture](docs/CI_ARCHITECTURE.md).

### Optional CPU image geometry

```bash
python -m pip install -e ".[dev,image-geometry]"
printforge mapanything-geometric-summary \
  --inputs artifacts/geometric-input \
  --cache artifacts/public-rgbd-cache \
  --output artifacts/geometric-summary
```

This command requires the complete captured/native artifact inventory from the
same source checkout and GitHub run. It validates all 24 source conditions before
using the six four-view sources. RGB triangulation uses only the first two
supplied poses; later poses are estimated from image correspondences. Sparse
support failures retain the source prediction and record an explicit reason.
The production APIs are in `reconstruction/sparse_geometry.py` and
`foundation_models/geometry_refinement.py`; they do not accept sensor references.

### Cross-view tracks and heldout RGB validation

```bash
printforge mapanything-track-summary \
  --inputs artifacts/track-input \
  --cache artifacts/public-rgbd-cache \
  --output artifacts/track-summary
```

The fixed Phase 2.7 study builds all-six-pair RGB tracks, fits proposals on a
stable landmark partition, and checks joint pose/depth corrections on separate
RGB landmarks. It retains all proposals, rejected views and old controls; RGB
validation does not guarantee dense geometry improvement. See the
[complete frozen protocol](docs/TRACK_VALIDATION_PROTOCOL.md).

### Spatial evidence and external-scene validation

```bash
printforge mapanything-spatial-summary \
  --inputs artifacts/spatial-input \
  --cache artifacts/public-rgbd-cache \
  --output artifacts/spatial-summary
```

Phase 2.8 applies a fixed 4×4 spatial-support gate to the unchanged Phase 2.7
candidate and acceptance rule. A new accepted correction must also pass the
previous rule, so this experiment cannot recover previously rejected proposals
or increase pose coverage. It measures harmful acceptances, lost useful
corrections and spatial coverage separately.

The two external TUM scenes, `long_office_household` and
`nostructure_notexture_far`, have metadata-only input manifests committed before
inference. Their results are reported separately from the three regression
scenes. The command validates all 28 same-run source conditions and evaluates
five stages, both model-input families and both frame scopes. Graph cycle and
bridge statistics are diagnostics only. See the
[frozen spatial protocol](docs/SPATIAL_VALIDATION_PROTOCOL.md) for input pins,
acceptance conditions, evaluation inventory and remaining limitations.

## Research principles

- Keep train/validation/test splits at the object/scene level to prevent leakage.
- Record camera intrinsics, coordinate conventions, scale, masks, and preprocessing.
- Compare methods using the same input views and evaluation protocol.
- Report geometry metrics only when a valid reference geometry exists.
- Separate geometric accuracy, topology validity, printability, runtime, and memory.
- Never claim an improvement without a reproducible experiment.
- Preserve source meshes; repairs are explicit outputs with before/after reports.

## Planned milestones

| Milestone | Scope | Status |
|---|---|---|
| W1 | Project foundation and COLMAP sparse-SfM runner | Code foundation complete; real DTU run pending |
| W2 | Learned reconstruction adapter and fair comparison | Pinned adapter, captured 3D diagnostics, explicit baseline calibration and partial-pose metric study; certified held-out comparison pending |
| W3 | Cross-view reliability features and dataset | Synthetic reprojection/visibility features, scene split and multi-object stress fixtures implemented |
| W4 | Reliability network and weighted fusion | CPU learned baseline, atomic visibility/consensus fusion and three-method stress evaluation; general benefit unvalidated |
| W5 | Mesh validation, repair proposals, printability checks | Extraction/topology and explicit triangle-preserving vertex-fan splitting; general repair and printability pending |
| W6 | C++/CUDA profiling and acceleration | Planned |
| W7 | API, worker, and interactive web viewer | Planned |
| W8 | Ablations, real-print validation, release | Planned |

## License

Project source code is licensed under the MIT License. Third-party dependencies, model weights, and datasets retain their own licenses and terms; see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

## Disclaimer

Printability checks are advisory. A successful geometric check does not guarantee a successful print; material, printer, slicer, orientation, support strategy, and process settings also matter.
