# Analytic depth-to-mesh benchmark

Run printforge synthetic-benchmark --output artifacts/geometry on a CPU.
GitHub Actions runs the benchmark independently of unit tests and uploads the
JSON report plus four OBJ meshes. This is a software integration benchmark with
known cameras and analytic depth, not an RGB reconstruction, foundation-model,
DTU or printing evaluation.

## Fixed default protocol

| Case | Inputs | Grid / truncation | Required outcome |
|---|---|---|---|
| Plane | 3 translated/rotated views of world z=1 m | h=0.05 m, mu=0.15 m | Nonempty mesh, maximum vertex plane residual <1e-10 m |
| Sphere | 14 cameras at 6 axis and 8 diagonal directions, distance 2 m; radius 0.6 m; 48x48 pixels, focal length 48 pixels | h=0.08 m, mu=0.24 m | Closed consistently oriented two-manifold, maximum vertex radial error <h, sampled surface F-score >=0.95 at threshold h |
| Ellipsoid | Same 14 camera directions; semi-axes (0.60, 0.45, 0.35) m; 48x48 pixels | h=0.08 m, mu=0.24 m | Bidirectional Accuracy and Completeness RMSE <=2h; surface F-score >=0.80 at threshold 2h |
| Narrow-band diagnostic | Exactly the same 14 sphere views | h=0.08 m, mu=0.16 m | Report topology and errors without requiring closure |

The plane is intentionally an open patch, so watertightness is not its acceptance
criterion. The sphere's three-voxel truncation band is the explicit support
protocol for its closure check. The narrower diagnostic retains the failure mode:
in the reference run it leaves boundary edges because neighboring cells lack
observed corners. Broadening measured support closes this fixture, but increases
surface error. Unknown values are never filled and meshes are never hole-filled.

The ellipsoid case measures both directions:
- Accuracy: reconstructed mesh surface samples to the analytic reference mesh.
- Completeness: analytic reference surface samples to the reconstructed mesh.
- Symmetric Chamfer L1/L2 summaries and precision/recall/F-score at 2h.
- Full topology counts, including boundaries and non-manifold defects.

Ellipsoid closure is reported independently and is not an acceptance requirement
for the bidirectional distance gate. A good average distance must not be
misreported as a watertight or printable solid.

## Metrics and interpretation

All distances are in metres. Sphere metrics include exact radial residual at
vertices, area-weighted triangle samples, reference-to-triangle distances, and
sampled F-score. Ellipsoid metrics include bidirectional distances, symmetric
Chamfer summaries, and F-score. Both cases report topology separately.

The default h=0.08 m is deliberately coarse for CPU CI. F-score 1.0 at an 80 mm
threshold does not imply millimetre accuracy or print suitability. Distance,
topology and coverage must be read together. Finite sampling is not an exact
Hausdorff bound or proof of geometric self-intersection freedom.

## Reproducibility artifacts

report.json records source and checkout revisions, working-tree state, package
source SHA-256, Python/platform, run URL, camera matrices, intrinsics, input-depth
SHA-256, voxel bounds, view counts, truncation, observation counts, acceptance
thresholds, sampling protocol, runtime and mesh SHA-256 values. Runtime is
diagnostic and not a hardware performance claim or CI threshold.

Required meshes are plane.obj, sphere_band_3.obj, and ellipsoid.obj; the
explicitly partial support example is sphere_band_2.obj. OBJ units follow the
report's metre convention. Export/topology checks do not certify printability.

## Evidence limits

All scenes have analytic depth and known camera poses. No RGB model, learned
foundation-model checkpoint, real DTU scene, CUDA execution, or physical print
is involved. The CPU benchmark is a deterministic geometry baseline, not a
production performance result.
