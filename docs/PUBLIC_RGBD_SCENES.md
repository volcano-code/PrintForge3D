# Phase 2.4: three captured RGB-D scenes

The evaluation retains `freiburg3_cabinet` and adds two static TUM Freiburg 3
sequences. Selection uses the official scene descriptions and bounded archive
sizes; no model results were used to choose scenes or frames.

| Scene identifier | Official sequence | Scene content | Selected zero-based RGB rows |
|---|---|---|---|
| `cabinet` | `freiburg3_cabinet` | Office pedestal, with surrounding scene | 60, 120, 180, 240 |
| `structure_texture_far` | `freiburg3_structure_texture_far` | Textured zig-zag panels and poster-covered floor | 60, 120, 180, 241 |
| `nostructure_texture_far` | `freiburg3_nostructure_texture_far` | Textured planar surface | 60, 120, 180, 240 |

The [official sequence catalog](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)
describes the additions as captured Asus Xtion sequences. The new scenes vary
visible geometry while retaining the same published camera family. They do not
provide broad object diversity or a known separation from model training data.
The cabinet results have already informed resolution selection, so cabinet is
a continuity case rather than an untouched evaluation scene. Both additions
are prospective evaluation inputs for this project, but unknown model-training
overlap prevents calling them held-out model benchmarks.

## Fixed metadata-only selection

The cabinet manifest and its original selection remain unchanged. New scenes
use target RGB metadata rows **60, 120, 180, 240**. For each target, examine it
and the next five rows, in increasing order, and take the first candidate with:

1. A nearest depth timestamp within **20 ms** of the RGB timestamp.
2. A valid enclosing motion-capture pose interval of at most **50 ms**, without
   extrapolation, using the existing rigid-pose and quaternion checks.

Fail if no candidate meets both requirements. No depth-coverage, appearance or
model-quality filter participates. The selected image files and all metadata
are then pinned by byte size and SHA-256. The sensor loader reproduces this rule
from the pinned metadata and checks both the selection and rejected candidates.

In `structure_texture_far`, target row 240 has RGB timestamp
`1341839121.701792`; its nearest depth timestamp is `1341839121.676801`, a
**24.991035 ms** difference. The rule therefore selects row 241 with timestamps
`1341839121.737794` and `1341839121.737834`, about **0.040054 ms** apart.
The rejection and reason are retained in the manifest. Every other target in
the two new scenes passes directly. The largest selected RGB/depth difference
is approximately **0.543833 ms** in the planar scene. These decisions were made
from metadata before model inference; the time limits were not relaxed.

## Immutable archive and member identities

| Scene | Full archive bytes | Selected bytes | Selected files |
|---|---:|---:|---:|
| Cabinet | 507,027,217 | 2,371,398 | 11 |
| Textured structure | 520,806,553 | 2,713,612 | 11 |
| Textured plane | 211,008,272 | 2,348,018 | 11 |

The full three-scene download is 1,238,842,042 bytes; reusable selections total
7,433,028 bytes. Archives, images and model weights are not committed to Git.

- Cabinet archive SHA-256:
  `2689527652c3443b373c2c016125210baba32192566cce76a1d5f04f7c0ba1d4`.
- Textured structure archive SHA-256:
  `3f58c707f54c93b68fecd77293630e96a76d7b0f2703eb8ad9cff45ba4bbb81a`.
- Textured plane archive SHA-256:
  `e4a921052d342fd52fac74509bb75f65149acbda3d31b25f36402041625fdba9`.

Machine-readable provenance, exact download URLs, timestamps and per-member
hashes are in [the cabinet manifest](../src/printforge/datasets/tum_cabinet_manifest.json),
[the structure manifest](../src/printforge/datasets/tum_structure_texture_far_manifest.json)
and [the plane manifest](../src/printforge/datasets/tum_nostructure_texture_far_manifest.json).
The two new archive hashes were computed from actual downloaded bytes.

All scenes use the original verified downloader and allowlisted streaming tar
extractor, including transient-only retries, full archive integrity checks,
atomic staging and checks on unselected tar entries. Existing bounds remain
600 MB archive, 800 MB declared expanded data, 5,000 entries and 2 MB per entry.
The structure archive has 1,859 entries and 558,494,193 expanded bytes; the plane
archive has 926 entries and 233,021,759 expanded bytes. No limit was increased.
Selected cache directories are separate and every reused member is verified.

## Sensor semantics and use

The [official format and calibration documentation](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
defines the shared 640 x 480 RGB/depth grid, registered camera-Z depth divided
by 5000, zero for missing depth, and camera-to-world optical-centre poses.
Freiburg 3 images are already undistorted; all three use published RGB
`fx=535.4`, `fy=539.2`, `cx=320.1`, `cy=247.6`. No additional depth scale
correction or undistortion is applied. Pose interpolation occurs at depth
timestamps with linear translation and shortest-path quaternion SLERP.
Sensor confidence is absent. `metric_scale_verified=false` retains the
boundary between published sensor units and independent physical validation.

```python
from pathlib import Path
from printforge.datasets.tum_scenes import (
    SCENE_IDS, scene_manifest, prepare_scene_fixture, load_scene_batch,
)

cache = Path("artifacts/public-rgbd-cache")
for scene_id in SCENE_IDS:
    fixture = prepare_scene_fixture(cache, scene_id)  # verify/download only
    rgb_inputs = fixture.rgb_paths
    manifest = scene_manifest(scene_id)
    # The model receives RGB and, in the calibrated condition, camera K only.
    # Decode reference sensor data only after model inference has returned.
    reference = load_scene_batch(cache, scene_id, frame_indices=(0, 1), stride=1)
```

The new `load_scene_batch` defaults to full resolution (`stride=1`) and offline
replay (`download=False`). The old `load_tum_batch` keeps stride 8 and its
original download default. The cabinet fixture cache remains `tum-cabinet-v1`;
new cache names are `tum-structure-texture-far-v1` and
`tum-nostructure-texture-far-v1`. Preparing a fixture hashes bytes without
decoding sensor depth or motion-capture pose data.

## Evidence boundaries and license

These are sensor-depth and pose references, with sensor noise and timing and
calibration uncertainty. They supply no complete surface mesh, object masks,
physical dimensional survey or observations of hidden surfaces. Surface
correspondence to these visible samples cannot establish full object
completeness, watertightness, printability or recovery of unseen geometry.
No output is rescaled to fit the sensor. Scene results must remain separate,
with failures and regressions retained.

TUM's [dataset license](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license)
is CC BY 4.0 unless otherwise stated. Attribution: J. Sturm, N. Engelhard,
F. Endres, W. Burgard and D. Cremers, *A Benchmark for the Evaluation of RGB-D
SLAM Systems*, IROS 2012. Dataset licensing remains separate from repository
code. [PUBLIC_RGBD.md](PUBLIC_RGBD.md) retains the historical cabinet protocol.
