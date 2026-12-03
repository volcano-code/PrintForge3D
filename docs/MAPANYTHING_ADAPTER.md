# MapAnything adapter

## Scope and reproducible inputs

`MapAnythingAdapter` converts RGB-only or RGB-with-intrinsics predictions into the shared
`ReconstructionBatch` contract, including camera-to-world poses, processed-image
intrinsics, camera-Z depth, and bounded fusion confidence. It remains optional:
importing PrintForge3D does not import PyTorch, NumPy, or MapAnything.

The audited source and default checkpoint are pinned independently:

| Component | Immutable identifier |
| --- | --- |
| MapAnything code, version 1.1.4 | `3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9` |
| Hugging Face model | `facebook/map-anything-apache` |
| Model repository revision | `00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a` |
| `model.safetensors` SHA-256 | `fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201` |
| `model.safetensors` bytes | `4,914,062,480` |
| Confidence implementation | UniCeption `0.1.7` |

The [pinned code](https://github.com/facebookresearch/map-anything/tree/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9)
and [pinned model card](https://huggingface.co/facebook/map-anything-apache/blob/00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a/README.md)
identify Apache-2.0 licensing. Model assets and third-party code retain their own
licenses; PrintForge3D's MIT license does not replace them.

The adapter sends the exact checkpoint revision and `strict=True` to
`from_pretrained`, so missing or unexpected learned-weight keys fail loading. Custom
checkpoint IDs require an explicit full 40-character commit SHA, and the loaded
model's confidence-head configuration must match the documented parameterization.
The `adapter_source_contract_revision` metadata records the source audited for this
adapter. It does **not** certify the version installed at runtime. The cloud runner
must separately verify installed sources, transitive source dependencies, downloaded
weight checksums, and dependency versions. UniCeption's DINOv2 encoder uses Torch Hub,
so pinning MapAnything alone is insufficient to pin the full runtime.

## Cloud-first usage

Use an isolated cloud environment and GitHub Actions first. Installing model
dependencies and downloading weights are explicit setup steps; normal core CI does
not download the model. A verified pre-download can be used offline:

```python
from pathlib import Path

from printforge.foundation_models import MapAnythingAdapter

adapter = MapAnythingAdapter(
    device="cpu",
    local_files_only=True,  # Requires the pinned weights in the Hugging Face cache.
    cache_dir=Path("model-cache/hub"),  # Pass the same cache used by verified pre-downloads.
    memory_efficient=True,
    minibatch_size=1,
)
batch = adapter.predict(
    [Path("data/color/00000.jpg"), Path("data/color/00001.jpg")],
    config={"resize_mode": "fixed_size", "size": (224, 168)},
)
assert batch.metadata["metric_scale_verified"] is False
```

This small resolution is for bounded integration testing. It is not the standard
518-resolution quality benchmark. CPU inference disables automatic mixed precision
and requests float32. CUDA inference requests upstream's bfloat16 AMP behavior.
These settings do not establish any RTX 5090 D memory or speed measurements.

The default preprocessing uses upstream's fixed 518-resolution mapping with a
14-pixel patch size. For explicit smaller inputs, `resize_mode` accepts `fixed_size`
with `(width, height)`, or `square`/`longest_side` with an integer `size`. Sizes must
be positive patch-size multiples. Upstream applies EXIF orientation, converts to
RGB, resizes/crops all views to a shared target, and applies the encoder's `dinov2`
normalization. `mask_edges` defaults to `True`; `norm_type` must match the encoder.
Unknown configuration keys fail rather than being silently ignored.

Pass `cache_dir` explicitly when preparing a dedicated cache. Hugging Face captures
environment defaults on import, so changing `HF_HOME` later in the same process
does not reliably redirect an already-imported client. `local_files_only=True`
applies to this checkpoint load; it is not a process-wide network sandbox.

## Optional known camera calibration

Supply `camera_intrinsics` in the same order as `image_paths` to condition the
model on known original-image pinhole calibration. Every image must have a
calibration; partial lists and changed dimensions fail before inference.

```python
from printforge.foundation_models import CameraIntrinsics

camera = CameraIntrinsics(
    fx=535.4, fy=539.2, cx=320.1, cy=247.6, width=640, height=480,
)
batch = adapter.predict(
    [Path("frame0.png"), Path("frame1.png")],
    camera_intrinsics=[camera, camera],
)
```

These numerical values are the published
[TUM Freiburg3 calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
for its already-undistorted 640 × 480 images; they are not general camera defaults.
The adapter accepts only `PINHOLE` with zero distortion. Images must already be
oriented in that calibration frame: an EXIF orientation other than 1 is rejected,
because rotating or mirroring pixels without transforming calibration changes
the camera geometry. RGB-only behavior retains upstream's existing EXIF handling.

The calibrated path decodes RGB and calls the pinned upstream
[`preprocess_inputs`](https://github.com/facebookresearch/map-anything/blob/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9/mapanything/utils/image.py)
with each original 3 × 3 calibration matrix, converted to float32. This jointly
resizes/crops pixels and calibration using upstream's half-pixel convention.
It preserves the input order through explicit ordinal metadata. It supplies no
depth, camera pose, or scale reference. Known focal lengths do not independently
establish the scale of the reconstructed scene; `metric_scale_verified` remains
`False`.

The input calibration is a **conditioning prior**. The model still predicts a ray
field and recovers output intrinsics from that field. The adapter keeps those
predictions; it does not replace them with the supplied camera. Metadata records
`input_modalities`, `preprocessing_function`, `input_intrinsics`,
`input_calibration_shapes_hw`, and `processed_input_intrinsics`. The per-view
`predicted_vs_input_intrinsics` records predicted/processed focal-length ratios
and principal-point differences in processed-image pixels.

The RGB-only path still calls upstream `load_images`. Calibrated and RGB-only
cropping can differ by one pixel for some odd resize margins, because the pinned
upstream implementations use rounding and integer flooring respectively. Reference
depth alignment must follow the selected path. The fixed Phase 2.3 TUM inputs
have matching crops between the two paths at 224 × 168 and 518 × 392; this is a
fixture-specific property rather than a general guarantee.

## Geometry and confidence contract

| Upstream field | PrintForge3D representation | Requirement |
| --- | --- | --- |
| `pts3d` | World-frame point map | H×W×3 or 1×H×W×3 |
| `depth_z` | Camera-frame Z depth in meters | Scalar map matching H×W |
| `intrinsics` | Zero-skew pinhole calibration for the processed image | 3×3 or 1×3×3 |
| `camera_poses` | `world_from_camera`, OpenCV camera axes | Rigid 4×4 or 1×4×4 |
| `conf` | Relative fusion weight `1 - 1 / conf` | Finite learned confidence ≥ 1 |
| `mask` | Validity mask, kept separate from confidence | Scalar map matching H×W |

All six fields are required for this adapter. It refuses missing camera-Z depth
even when `depth_along_ray` exists: ray length must not be silently passed as Z
depth. The pinned upstream constructs `depth_z` from camera-frame point Z and
constructs `camera_poses` from camera rotation and translation. OpenCV camera axes
are +X right, +Y down, +Z forward; the returned matrix maps camera to world and is
not inverted by this adapter. Non-rigid, reflected, non-finite, or malformed poses
are rejected by the shared rigid-pose validator, with absolute tolerance `1e-6`.
No rotation repair or scale adjustment is performed.

Predicted calibration belongs to the resized/cropped output, not the original
image resolution. The adapter checks that point-map dimensions match the actual
preprocessed image and binds intrinsics to those same dimensions. It rejects
skewed or noncanonical pinhole calibration matrices. The model recovers pinhole
intrinsics from its learned ray field, so this is not a guarantee that every ray
exactly agrees with a single ideal pinhole camera.

The pinned model config sets the UniCeption confidence head to
`conf = 1 + exp(logit)`, with no finite maximum. The adapter's monotone transformation
`weight = 1 - 1 / conf` maps it into `[0, 1]` (equivalently, a sigmoid of the head
logit in exact arithmetic). This preserves confidence ordering but is **not a
calibrated correctness probability**. A rounded raw value of 1 yields zero weight;
large finite values can round to weight 1. NaN, infinity, and values below 1 are
rejected even when their pixels are masked. The mapping and its uncalibrated status
are recorded in batch metadata.

Dense tensors are detached and moved to CPU once before Python scalar access;
geometry uses NumPy views of CPU tensors, with a float32 conversion only when
bfloat16 cannot be represented by NumPy. The pose is immutable, and normalized
confidence uses immutable rows. This avoids repeated GPU synchronization inside
the fusion loops. The returned NumPy geometry should be treated as read-only data.

## Identity, provenance, and validation

The pinned upstream image loader preserves list order but silently skips images
it cannot decode. The adapter rejects a changed loaded count **before inference**,
checks ordinal `idx`/`instance` metadata, and verifies output count and dimensions.
Duplicate resolved paths are rejected. The result records resolved input order,
SHA-256 of every original image, processed shapes, crop/resize options, model
revision, AMP choice, and masking settings. Upstream predictions are associated
with inputs using the audited source's positional output contract; they do not
include independent image hashes.

Unit tests use a dependency-free fake runtime to exercise the complete adapter
boundary, including skipped inputs, incorrect output shapes, absent required
fields, invalid pose direction handling, invalid confidence, calibration failures,
CPU AMP settings, revision pinning, and import isolation. These tests verify adapter
behavior, not learned reconstruction quality. A successful actual checkpoint
inference must be reported separately with the cloud run, resource usage, data
provenance, and resulting geometry artifacts.

Model-predicted meter units remain `metric_scale_verified=False`. A real image,
finite output, or successful mesh export does not establish physical-scale
accuracy or printability. Public RGB-D sensor fusion and RGB-only learned-model
inference are separate experiments and must remain separately labeled.
