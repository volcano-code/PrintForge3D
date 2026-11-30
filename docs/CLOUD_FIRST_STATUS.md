# Cloud-first status — Phase 1.7

## Implemented in this tranche

- Deterministic sparse weighted-TSDF reference accumulator.
- Camera-aware depth-to-TSDF reference integration using pinhole intrinsics and camera-to-world transforms.
- Optional confidence and validity-mask filtering during depth integration.
- Explicit depth convention and physical-unit documentation.
- Triangle mesh topology checks for repeated-index and zero-area faces, boundary edges, non-manifold edges, and combinatorial watertightness.
- Unit tests for TSDF, depth integration, and mesh topology.
- CPU development Dockerfile and reproducible CPU/GPU validation scripts.
- Dedicated GitHub Actions jobs for Python, geometry, model contracts, C++, and CPU container build.

## Not yet implemented or validated

- No hosted GPU runner is configured.
- No foundation-model weights have been downloaded in CI.
- No MapAnything/VGGT/Déjà View inference has been executed by this tranche.
- The TSDF implementation is a sparse CPU reference. It samples only the truncation band, does not carve free space, and is not a production-performance or CUDA fusion engine.
- Mesh topology checks do not detect geometric self-intersections and do not repair meshes.
- No DTU reconstruction or real-print experiment has been run by this tranche.

## Next steps

1. Pass all dedicated GitHub Actions jobs.
2. Add deterministic synthetic multi-view fixtures and a camera-pose/depth integration comparison.
3. Implement surface extraction from the reference TSDF.
4. Add geometric self-intersection detection behind an optional robust geometry backend.
5. Validate MapAnything adapter against a pinned upstream revision and real checkpoint on a GPU.
6. Develop CVRN training/data pipeline using synthetic geometry and uncertainty labels.
