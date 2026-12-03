# Phase 2.2: captured public RGB-D fixture

The first real-data fixture is **TUM RGB-D `freiburg3_cabinet`**. The official
sequence description says an Asus Xtion is moved around an office pedestal.
Four fixed RGB rows, numbered **60, 120, 180 and 240** from zero, are selected
before inference or fusion. They are about two seconds apart. This is one
captured scene and is not a multi-object evaluation set.

## Source, license and exact selection

- [TUM dataset and license](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license)
- [Sequence description](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download#freiburg3_cabinet)
- [Published file format, calibration and pose conventions](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
- [Pinned archive URL](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_cabinet.tgz)
- [Machine-readable manifest](../src/printforge/datasets/tum_cabinet_manifest.json)

TUM states that benchmark data is **CC BY 4.0**, except where otherwise stated.
Its accompanying code has a separate BSD-2-Clause license. The dataset is not
relicensed under PrintForge3D's MIT license. Attribution: J. Sturm, N. Engelhard,
F. Endres, W. Burgard and D. Cremers, *A Benchmark for the Evaluation of RGB-D
SLAM Systems*, IROS 2012.

The archive contains **507,027,217 bytes** and has SHA-256
`2689527652c3443b373c2c016125210baba32192566cce76a1d5f04f7c0ba1d4`.
The selected images plus `rgb.txt`, `depth.txt` and `groundtruth.txt` occupy
**2,371,398 bytes in 11 files**. Their individual hashes and exact timestamps
are recorded in the manifest. No images, large archives or model weights are
committed to Git.

Open3D's `SampleRedwoodRGBDImages` was considered and deliberately not used as
the real-data fixture: its `living-room1` source belongs to the rendered
[Augmented ICL-NUIM dataset](https://redwood-data.org/indoor/dataset.html).
Using it would not establish captured-image integration.

## Geometry conventions

TUM's registered depth PNGs have the same 640 × 480 pixel grid as the RGB image.
The raw depth value is divided by **5000** to obtain **camera-Z metres**;
zero means no measurement. The dataset has already applied its published depth
scale correction, so this loader applies no extra correction. RGB and IR images
of the Freiburg 3 family are already undistorted. This fixture uses its published
RGB calibration: `fx=535.4`, `fy=539.2`, `cx=320.1`, `cy=247.6`, with zero
distortion. No further geometric image warp is applied.

`groundtruth.txt` stores the colour camera optical centre's translation and
orientation with respect to the motion-capture world. The loader therefore
constructs **camera-to-world**, with metre translations and `qx qy qz qw`
quaternions. It normalizes only the small quaternion norm deviations allowed
by the text file's rounding (tolerance 0.001); invalid quaternions fail.

For each selected RGB timestamp, the closest depth timestamp is required to
match the pinned manifest and be within 20 ms. The observed four differences
are under 0.1 ms. Poses are interpolated at the depth timestamps using linear
translation and shortest-path quaternion SLERP. The enclosing pose interval
must be at most 50 ms, and extrapolation is rejected. Every interpolation
bracket and fraction appears in the report. These associations do not remove
sensor noise, calibration error or motion-capture error.

The sensor loader's default stride is 8, producing 80 × 60 depth samples.
Output pixel `(u,v)` is exactly original pixel `(8u,8v)`, so `fx`, `fy`, `cx`
and `cy` are divided by 8. This is integer sampling without image interpolation
or a resize half-pixel offset. Full-resolution decoding is available with
`stride=1`; this is useful for separately comparing image-only model depth to
sensor measurements after applying the model's exact image crop/resize.

Depth, validity maps and poses use immutable tuples. Sensor confidence is
absent rather than invented. `metric_scale_verified=false` records that the
encoding and published calibration are known, but PrintForge3D has not
independently measured the object's physical dimensions.

## Download and reuse

```python
from pathlib import Path
from printforge.datasets import prepare_tum_fixture, load_tum_batch

cache = Path("artifacts/public-rgbd-cache")
fixture = prepare_tum_fixture(cache)
image_only_model_inputs = fixture.rgb_paths[:2]
sensor_batch = load_tum_batch(cache, frame_indices=(0, 1, 2, 3), stride=8)

# Once the selected files or the archive are cached, require offline replay.
offline_batch = load_tum_batch(cache, stride=8, download=False)
```

The returned fixture's `root` contains `rgb/`, `depth/` and the three metadata
files. Every selected member is hash-checked on cache reuse. Downloaded
archives must match both size and SHA-256 before extraction. The downloader
limits received bytes to the pinned size. Transient transport failures receive
at most three attempts, with one- and two-second retry delays and a shared
300-second budget checked between network reads. Each connection/read timeout
is at most 45 seconds, reduced when opening a connection near the deadline.
Every failed attempt removes its partial file and restarts the same URL and
hash calculation. HTTP permission/not-found errors, certificate-verification
failures, size mismatches and checksum mismatches are not retried. TLS identity
verification remains enabled.

Extraction uses a streaming tar reader and an allowlist, never `extractall`.
All members, including unselected ones, are checked for path traversal,
duplicate names, unexpected roots, links, devices, sparse entries and
size/count limits. Only the selected files are written, into a staging
directory moved into place after successful verification. The limits are
5000 entries, 2 MB per member and 800 MB declared expanded content. A damaged
existing cache fails closed; remove or replace that cache intentionally before
retrying.

## Captured sensor fusion experiment

```bash
printforge public-rgbd-benchmark --output artifacts/public-rgbd-results \
  --cache artifacts/public-rgbd-cache

# Reuse verified selected files or the full archive without network access.
printforge public-rgbd-benchmark --output artifacts/public-rgbd-offline \
  --cache artifacts/public-rgbd-cache --offline
```

The equivalent Python API is:

```python
from printforge.evaluation.public_rgbd import run_public_rgbd_benchmark

report = run_public_rgbd_benchmark(
    Path("artifacts/public-rgbd-results"),
    cache_dir=Path("artifacts/public-rgbd-cache"),
)
assert report["passed"]
```

The protocol uses the four fixed frames, stride 8, 6 cm voxels, an 18 cm TSDF
truncation band, a 3 m camera-Z limit and at most one million candidate voxels
per frame. Uniform and opt-in consensus fusion receive exactly the same
sensor observations. The report retains raw topology, raw geometry, explicit
vertex-fan split audit artifacts, source hashes and the exact fusion input hash.
CI checks nonempty integration, nondegenerate faces, unchanged observed voxel
support and preserved geometry in the derived index-topology artifacts.

The initial cloud execution observed 8,021 voxels for each method. Uniform
fusion produced 15,790 triangles; consensus produced 15,824. Each raw surface
had seven vertices with disconnected triangle fans, and explicit splitting
added seven coincident vertex indices per mesh without changing triangle
coordinates. Boundary edge counts stayed at 1,502 and 1,510 respectively;
neither output is watertight. These counts describe this smoke run and do not
establish that either method is more accurate. The GitHub Actions artifact
records the result for the exact submitted source commit.

This experiment uses **captured sensor depth and motion-capture poses**.
The separate MapAnything experiment uses **RGB-only model inputs** and must
report actual checkpoint inference separately. Neither experiment can label
this sensor depth as an exact ground-truth surface mesh. The scene includes
background and floor; there is no object segmentation, hole filling or
unseen-surface completion. The coarse CPU smoke settings and topology report
do not establish print-ready resolution, watertight geometry or absence of
geometric self-contact.
