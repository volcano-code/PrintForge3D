# Dataset storage

Only manifests, documentation, and small metadata belong in Git. Keep raw images, reference meshes, point clouds, weights, and generated artifacts outside the repository. Record checksums, licenses, object-level split, camera metadata, scale, and preprocessing.

The Phase 2.2 captured fixture is [TUM RGB-D freiburg3_cabinet](../docs/PUBLIC_RGBD.md).
Its [pinned manifest](../src/printforge/datasets/tum_cabinet_manifest.json) ships
with the loader; images and its upstream archive stay in the explicitly chosen cache.
