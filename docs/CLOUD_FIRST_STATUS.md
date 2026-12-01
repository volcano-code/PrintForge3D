# Cloud-first status — Phase 1.8

## Implemented

- Strict finite camera intrinsics, rigid camera-to-world transforms, explicit
  enum normalization and protection against unknown-unit scale claims.
- Shape-specific optional MapAnything output normalization, including one-pixel
  image height; only schema/mocking tests, not model inference.
- Sparse weighted TSDF evaluated at fixed voxel centres. Each frame contributes
  once per voxel; grids cannot be silently changed; malformed batches are atomic;
  bounded confidence keeps adapting after saturation.
- Conservative depth-footprint bounds, explicit work limits, masks/confidence,
  and meaningful analytic camera/plane regressions.
- Dependency-free marching-tetrahedra extraction with shared vertices, consistent
  winding, no implicit unknown-space filling, and validated OBJ export.
- Triangle topology checks for area, duplicates, winding and vertex/edge manifold
  structure; point-to-triangle distances for actual surface evaluation.
- Analytic three-view plane and fourteen-view sphere end-to-end benchmarks, with
  a retained narrow-band support failure and geometry/topology artifacts.
- Optional 369-parameter CVRN reliability MLP starter, actual depth-reprojection
  features, deterministic scene-disjoint synthetic data, masked BCE, CPU training,
  checkpoint reload and held-out confidence-weighted fusion evaluation.
- Eight GitHub Actions jobs including native Python parity, executed CPU
  container validation, synthetic benchmark and CPU training artifacts.
- C++ tests use explicit failures so Release/NDEBUG cannot disable their checks.

## What the evidence means

The implemented pipeline now produces reviewable meshes and measured errors from
known synthetic depth. The sphere's closure depends on observed support and the
chosen truncation band; a wider band can close the fixture while increasing error.
A distance score alone does not prove closure.

The CVRN starter learns synthetic reliability labels, but downstream geometry
improvement is small and inconsistent in the current four-scene validation set.
One scene regresses. Per-scene results remain in each report; lower BCE/Brier is
not presented as proof of better geometry. The next research decision must use
visibility/support and geometric evidence, not classification loss alone.

## Not yet established

No GPU runner, foundation-model checkpoint inference, real DTU reconstruction,
large-model training, production-speed native/CUDA fusion, geometric
self-intersection detection, automatic mesh repair, wall-thickness analysis,
physical print, or complete application is established by this milestone.
The CVRN module is a small executable baseline, not a validated final architecture.

## Next stage

1. Add visibility and occlusion-aware reliability features and support-aware
   fusion; evaluate both missed surfaces and spurious components.
2. Expand procedural scenes beyond planes, retain scene-level held-out splits,
   and report geometry ablations with uniform and hand-designed baselines.
3. Audit and pin the real foundation-model output/pose API before connecting a
   licensed checkpoint; run weight-free integration checks first.
4. Profile the CPU reference, then implement native fusion against these semantics.
5. Provision GPU validation only for work that needs it; use the user's RTX 5090 D
   for final target-device measurements when cloud alternatives are insufficient.

Exact validation status and artifacts belong to the milestone pull request and
its GitHub Actions run. See [CI_ARCHITECTURE.md](CI_ARCHITECTURE.md).
