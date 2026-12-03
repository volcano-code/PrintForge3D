# Third-party components and data

PrintForge3D source is MIT-licensed. This does not relicense third-party code, pretrained weights, or datasets.

Before downloading, redistributing, or using any checkpoint, record its repository and exact revision, source-code license, checkpoint license, dataset terms, attribution requirements, and commercial-use restrictions.

The learned reconstruction adapter must use an explicitly commercial-use-compatible checkpoint/license path. Do not silently substitute a non-commercial checkpoint. COLMAP, Open3D, pycolmap, PyTorch, and other dependencies retain their own licenses; consult upstream license files before packaging.

Dataset records must retain source, license, attribution, and restrictions. Large datasets and model weights are not committed.

## Phase 2.2 pinned components

The [runtime manifest](../src/printforge/foundation_models/mapanything_lock.json)
records the audited MapAnything and DINOv2 source commits, Apache checkpoint
revision, full file hashes and direct runtime versions. Both source repositories
declare Apache-2.0. The selected `facebook/map-anything-apache` model card declares
Apache-2.0; the similarly named default model is not substituted. UniCeption
0.1.7 declares BSD-3-Clause. Model/source license files and cards remain upstream;
weights and third-party source are fetched into ignored caches, not vendored.

The [TUM selection manifest](../src/printforge/datasets/tum_cabinet_manifest.json)
records the official source archive and selected member hashes, CC BY 4.0 source
license, attribution, camera conventions and transformations. The original
dataset attribution is J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers,
*A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012.
See the [official terms](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license).
Generated reports carry the dataset manifest and describe sampling/unit changes.

These declarations are recorded for the selected revisions. The project's MIT
license does not replace them, and an integration smoke result does not certify
future redistribution of a complete dependency/model bundle.
