# Analytic depth-to-mesh benchmark

Run `printforge synthetic-benchmark --output artifacts/geometry` on a CPU.
GitHub Actions runs this independently of unit tests and uploads JSON plus three
OBJ meshes. The process exits nonzero if a required geometric acceptance check
fails. This is a software integration benchmark with known cameras and analytic
depth, not an RGB reconstruction, foundation-model, DTU or printing evaluation.

## Fixed default protocol

| Case | Inputs | Grid / truncation | Required outcome |
|---|---|---|---|
| Plane | 3 translated/rotated views of world z=1 m | h=0.05 m, mu=0.15 m | Nonempty mesh, maximum vertex plane residual <1e-10 m |
| Sphere | 14 cameras at 6 axis and 8 diagonal directions, distance 2 m; radius 0.6 m; 48x48 pixels, focal length 48 pixels | h=0.08 m, mu=0.24 m | Closed consistently oriented two-manifold, maximum vertex radial error <h, sampled surface F-score >=0.95 at threshold h |
| Narrow-band diagnostic | Exactly the same 14 sphere views | h=0.08 m, mu=0.16 m | Report topology and errors without requiring closure |

The plane is intentionally an open patch, so watertightness is not its acceptance
criterion. The sphere's three-voxel truncation band is the explicit support
protocol for its closure check. The narrower diagnostic retains the failure mode:
in the reference run it leaves 240 boundary edges because neighboring cells lack
observed corners. Broadening measured support closes this fixture, but increases
surface error. Unknown values are never filled and meshes are never hole-filled.

The diagnostic has its own `passed` field indicating whether it would meet the
sphere acceptance conditions. It is stored under `diagnostics`, separately from
the two required `cases`. The aggregate `passed` field applies only to required
cases. A successful run therefore can and should retain a failing narrow-band
diagnostic; it must not be described as all configurations being watertight.

## Metrics and interpretation

All distances are in metres. The report contains:

- Exact sphere-radius residual at each extracted vertex (tessellation weighted).
- 512 deterministic **area-weighted** triangle samples compared to the analytic
  sphere surface; seed 0, square-root barycentric sampling.
- 128 approximately uniform Fibonacci sphere points compared to the closest
  actual triangle, including triangle interiors and edges, not just vertices.
- Sampled precision from the 512 predicted samples and recall from the 128
  reference samples, with F-score as their harmonic mean at threshold h.
- Complete topology counts: boundaries, duplicate/degenerate faces, winding
  conflicts, edge and vertex non-manifold defects.

The default h=0.08 m is deliberately coarse for CPU CI. F-score 1.0 at an 80 mm
threshold does not imply millimetre accuracy or print suitability. In particular,
the narrow-band mesh can pass this distance threshold while still having holes.
Distance, topology and coverage must be read together. This finite sampling is
not an exact Hausdorff bound or proof of geometric self-intersection freedom.

## Reproducibility artifacts

`report.json` records source and checkout revisions (PR heads can differ from
GitHub's test merge checkout), working-tree state, package source SHA-256,
Python/platform, run URL, camera matrices, intrinsics, input-depth SHA-256,
voxel bounds, view counts, truncation, observation counts, acceptance thresholds,
sampling protocol, runtime and mesh SHA-256 values. Runtime is diagnostic and
not a hardware performance claim or CI threshold.

Required meshes are `plane.obj` and `sphere_band_3.obj`; the explicitly partial
support example is `sphere_band_2.obj`. OBJ units follow the report's metre
convention. Export/topology checks do not certify physical printability.

## Following experiments

Keep the current fixture as a semantic regression. Extend visibility handling,
scene shape diversity, noise/occlusion models and scale before using learned
confidence improvements as a research claim. CVRN's separate held-out plane
fusion comparison is described in [CVRN_CPU_BASELINE.md](CVRN_CPU_BASELINE.md).
