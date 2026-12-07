# Resumable object reconstruction tasks

This is the first engineering path from a declared set of object images and
predictions to CPU fusion, an inspectable mesh, and a persistent quality report.
It uses the existing reconstruction contract, TSDF implementation, surface
extractor, and topology checks. It does not apply the Phase 2.7/2.8 experimental
correction rules or select candidates using reference depth.

The command-line path supports retained predictions and the existing pinned
MapAnything CPU adapter. The retained real-data smoke uses four TUM cabinet
images and historical model outputs. That smoke checks integration and recovery;
it is not a complete-object reconstruction experiment or a new inference run.

## Input manifest

Create `job.json` beside the image directory. Paths are relative to this manifest;
resolved inputs must remain inside its directory. The files below are examples
to replace with actual, already oriented photographs.

```json
{
  "schema_version": "printforge-object-job-v1",
  "job_id": "object-001-run-001",
  "object_id": "object-001",
  "mode": "rgb_only",
  "views": [
    {"image_id": "front", "image": "images/front.png"},
    {"image_id": "left", "image": "images/left.png"}
  ]
}
```

At least two distinct image files and contents are required. Validation decodes
the files, checks identifiers and JSON fields, and snapshots image bytes,
dimensions, optional masks and calibration. A changed manifest or changed input
is detected again before stages execute. Fingerprints exclude absolute workspace
paths, so an input set can be moved without changing its semantic identity.

Optional per-view `intrinsics` contain `fx`, `fy`, `cx`, `cy`, `width`, `height`
and optional `model`/`distortion`. Calibration must describe the original,
undistorted PINHOLE image. Its dimensions must equal the image dimensions.
The model inference path requires intrinsics for all views or none. EXIF
orientation must already be identity: orient images, masks and calibration
together before submitting a task.

An optional `mask` points to a grayscale binary foreground image on that same
original pixel grid. It may use 0/1 or 0/255 and must contain foreground pixels.
Applying it also requires prediction metadata `"pixel_grid": "original"` and
matching dimensions. This is an explicit grid declaration plus a size check;
there is no independent verification of a caller's claimed image transform.
The current MapAnything command rejects source masks before loading weights,
because its adapter does not expose a verified original-mask crop mapping.

### Scale provenance

| Mode | Required declaration | Interpretation |
|---|---|---|
| `rgb_only` | Omit `scale`; supplied intrinsics are allowed | Model units can be declared, but physical scale remains unverified |
| `measured_baseline` | Two view IDs, their measured camera-centre separation in metres, and measurement source | Apply an external scalar constraint; the manifest's independence claim is not itself verified |
| `reference_assisted_benchmark` | The same baseline fields, explicitly identified as reference derived | A benchmark input; not a physical deployment scale validation |

The latter two modes add this field:

```json
"scale": {
  "image_ids": ["front", "left"],
  "baseline_m": 0.12,
  "measurement_source": "description of how the camera-centre distance was measured",
  "evidence_file": "measurement-notes.txt"
}
```

`evidence_file` is optional. The distance is between the two **camera centres**,
not an object's width or a guessed distance travelled by a handheld camera.
The runner applies the measured/predicted baseline ratio to all depth, point-map
coordinates and pose translations. Without a baseline, metre and millimetre
bundles use the existing unit conversion; unknown units are rejected by fusion.
Every final task report continues to set `physical_scale_verified=false`.

## Commands

The task path needs NumPy and Pillow; the core package still keeps them optional.
For development, the existing pinned image-geometry extra installs both:

```bash
python -m pip install -e ".[dev,image-geometry]"
printforge object-validate --manifest capture/job.json
printforge object-run --manifest capture/job.json --output artifacts/object-001 \
  --predictions capture/predictions.npz --config capture/fusion.json
```

Run the same command again to resume. Do not manually rename files inside the
task output directory. Use a different output directory for a different job or
object ID.

### Prediction bundles

`save_prediction_bundle(batch, path)` creates a self-describing numeric NPZ from
the existing `ReconstructionBatch`. Its metadata records backend, units, frames,
depth convention, view IDs and optional model provenance. Loading always uses
`allow_pickle=False` and checks array members, shapes and bundle size limits.

The previous research `predictions.npz` format has no embedded unit/frame
metadata. Import it only with an explicit JSON sidecar:

```json
{
  "backend": "mapanything",
  "coordinate_frame": "world",
  "length_unit": "meter",
  "depth_convention": "camera_z",
  "image_ids": ["front", "left"],
  "metadata": {
    "input_order": ["front", "left"],
    "input_sha256": ["actual-front-image-sha256", "actual-left-image-sha256"],
    "metric_scale_verified": false
  }
}
```

Pass it with `--prediction-metadata capture/prediction-metadata.json`. Replace
the illustrative digests with the actual source-image digests; supplying an
arbitrary sidecar does not establish a trusted model/data lineage. Output IDs
must match manifest IDs or the exact ordered absolute image paths. When supplied,
input hashes and input order are checked as well. For a migrated historical
bundle, preserve its original order and source identity in provenance, and make
any old-to-new ID mapping explicit after checking the ordered image hashes.
An embedded-metadata bundle cannot be overridden by an external sidecar.

### Pinned model backend

In an environment prepared using the repository's existing
[pinned model runtime](MAPANYTHING_ADAPTER.md), the command is:

```bash
printforge object-run --manifest capture/job.json --output artifacts/object-001 \
  --backend mapanything --config capture/fusion.json \
  --source-dir artifacts/dependencies/map-anything \
  --torch-home artifacts/torch --hf-home artifacts/model-cache
```

This initial command supports CPU execution with at most 12 input views.
It uses the existing exact source/checkpoint/runtime pins. Optional
`--model-config` supplies the adapter's preprocessing fields: `resolution`,
`norm_type`, `resize_mode`, `size`, `mask_edges`. The default is the existing
518 mapping; a fixed size must contain dimensions divisible by the 14-pixel
patch size. Unsupported options and unsupported source-mask mapping fail before
preparing model assets.

Model construction is lazy. A valid prediction cache does not import Torch,
load weights or call the model runtime downloader. A cold model task can still
download the pinned checkpoint through the existing runtime preparation path.
This stage's real-data verification reuses retained model arrays; it does not
claim that this new command has independently repeated foundation-model inference.

## Fusion and mesh controls

An example coarse CPU `fusion.json` is:

```json
{
  "voxel_size_m": 0.05,
  "truncation_m": 0.15,
  "fusion_stride": 4,
  "max_depth_m": 5.0,
  "max_voxels": 2000000,
  "method": "uniform",
  "split_vertex_fans": true
}
```

These are integration-smoke settings, not a claimed object-quality preset.
Lengths and output coordinates are in metres. `voxel_bounds`, when supplied,
are two half-open integer-index triples relative to `origin_m` and the voxel
size. `max_voxels` limits each frame's conservative candidate box; it is not a
total peak-memory or whole-task voxel budget. `fusion_stride` samples original
prediction pixels at integer strides without interpolating depth edges.

`method` selects the existing `uniform`, `legacy`, or `consensus` fusion.
The default is uniform. This choice does not enable spatial correction gates.
Surface extraction uses observed TSDF support; unknown space is not filled.
Vertex-fan splitting retains exact ordered triangle coordinates and may resolve
index nonmanifold vertices, but does not repair holes or geometric intersections.

## Persistent stages and artifacts

| Stage | Main artifacts | Reuse and invalidation |
|---|---|---|
| Prediction | `predictions.npz`, `prediction.json` | Ordered image contents/calibration, prediction source or explicit adapter identity, preprocessing and engine identity |
| Fusion | `fusion.npz`, `fusion.json` | Prediction hashes, mask/baseline declarations and fusion configuration |
| Mesh | `raw_mesh.npz`, `mesh.npz`, `mesh.json`, optional `mesh.obj` | Fusion hashes, extraction minimum weight and vertex-fan policy |
| Report | `report.json` | All upstream identities, manifest and configuration |

`state.json` records stage keys, artifact hashes/sizes, attempts and failures.
Files and state are atomically replaced. The operating-system lock prevents
concurrent writers and releases when a process exits. A missing or changed
artifact reruns its stage and all downstream stages. A retry of a failed task
keeps completed, matching upstream stages. Changing a fusion-only setting keeps
raw predictions; changing model inputs or implementation identity invalidates
the affected computation. Engine identity includes the relevant source files,
model-lock JSON and Python/NumPy/Pillow versions.

The raw mesh always remains available as arrays, including when strict OBJ
export is rejected. A split mesh is separate from the original indexed mesh.
No automatic hole filling, geometry smoothing or component removal is performed.

## Result semantics and current limits

`status=completed` and CLI exit code 0 mean the stages executed successfully.
They do **not** require an exported mesh. Check `mesh_exported` in CLI output,
`usable_mesh`/`usable_mesh_meaning` in the report, and the detailed mesh topology.
`usable_mesh` means only that a nonempty OBJ passed the implemented index-topology
export checks. An exported mesh may still be open. OBJ coordinates use metres;
an eventual slicer/export workflow must carry an explicit unit conversion.

The report separately keeps `physical_scale_verified`,
`whole_object_coverage_verified`, `surface_accuracy_verified`, and
`printability_verified` false. A passed software smoke cannot establish those
properties. Full-object public data, independently checked scale, reliable
foreground/crop mappings, a complete-object reconstruction benchmark, and
slicer/physical print validation remain later milestones.

## Reproduce the retained real-data smoke

After reconstructing the exact Phase 2.8 evidence archive using the commands in
[its result report](research/PHASE_2_8_RESULTS.md):

```bash
python scripts/research/phase29/replay_object_pipeline.py \
  --root artifacts/phase28-spatial --output artifacts/phase29-replay
```

The script records a fresh execution, an exact resume, and recovery after a
missing mesh artifact. It checks that prediction/fusion artifacts are retained
for mesh-only recovery. Its copied RGB, explicit legacy metadata, input manifest,
mesh arrays/OBJ and execution records are retained together for review. The
workflow `Phase 2.9 retained evidence and object pipeline` repeats these checks
in GitHub Actions and also reruns the independent Phase 2.8 audits and four-way
diagnostic. The existing research CI is retained unchanged.
