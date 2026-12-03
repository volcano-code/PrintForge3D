# Cloud-first status — Phase 2.1

## Implemented in this milestone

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

No real RGB reconstruction, foundation-model checkpoint inference, DTU result,
camera pose estimation improvement, GPU/CUDA acceleration, self-intersection
certification, automatic mesh repair, wall-thickness analysis, or physical print
is established by this milestone. CPU results do not establish target-device
performance. The learned CVRN architecture remains unchanged pending a stronger
geometric training/evaluation dataset.

## Next stage

1. Pin a real reconstruction backend and verify its camera/depth conventions,
   metric-scale claims, preprocessing and output contract before inference.
2. Add a reproducible public-data path and compare with the analytic evidence.
3. Extend beyond the current sphere family and correlated-error assumptions;
   retain per-scene completeness, topology and confidence-policy ablations.
4. Profile the CPU reference, then port the validated semantics to native C++.
5. Provision GPU validation only for target-device work that cannot be measured
   credibly on GitHub-hosted CPU runners.
