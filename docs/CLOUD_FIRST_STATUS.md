# Cloud-first status — Phase 1.9

## Implemented in this milestone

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

1. Connect the visibility-aware baseline to real model outputs after pinning and
   validating their camera/pose conventions and physical scale.
2. Add more difficult curved and partially observed scenes, including explicit
   missing-surface and spurious-component ablations.
3. Evaluate tolerance sensitivity and view-order sensitivity.
4. Profile the CPU reference, then port the validated semantics to native C++.
5. Provision GPU validation only for target-device work that cannot be measured
   credibly on GitHub-hosted CPU runners.
