# Phase 3.0: masked object cold inference and review

This milestone runs the existing reconstruction engine on a real public object
with foreground masks. Its purpose is to establish an inspectable original-image
to model-pixel to fused-surface path, including cache reuse and recovery. It does
not introduce another sparse correction gate or claim improved reconstruction
accuracy without a geometric reference.

The machine-readable [protocol](research/phase30/object_protocol.json) was
published before foundation-model inference on this case in commit
`3a091025a39a048d3a09d2c1c9b9bf7806a924d9`. Its SHA-256 is
`17f3dccc396ed68090ded719afee6fae4f41baf58d64ae495b1a0181cd181c53`.
The study driver requires these exact protocol bytes. The existing research CI
and the Phase 2.7/2.8 decisions remain unchanged.

## Frozen public object inputs

The source is the official CO3D v2 single-sequence subset, category `toyplane`,
sequence `581_86168_170640`, using the source index at
[`eb51d7583c56ff23dc918d9deafee50f4d8178c3`](https://github.com/facebookresearch/co3d/tree/eb51d7583c56ff23dc918d9deafee50f4d8178c3).
The two byte-pinned archives total 16,336,689 bytes. One contains metadata; the
other contains the sequence data. The loader verifies their complete byte hashes,
indexes their members under fixed size/path limits, and reads/checks the CRC of
only the selected inputs and metadata. It does not claim an independent CRC read
of every unselected member. The original archive license is CC-BY-NC-4.0 and is
retained with the prepared inputs; the project's code license does not replace it.

The official many-view set list labels 102 eligible frames as `test_known` in its
`train` list. That label/list combination is intentional. The remaining hidden
frames have placeholder annotation fields and are excluded from selection.
Frame numbers and filename suffixes are not interchangeable.

| Role | Fixed frame numbers | Use |
|---|---|---|
| Model inputs | 1, 23, 51, 74, 102, 124, 152, 175 | RGB and estimated intrinsics enter inference; masks constrain later fusion |
| Reserved metadata | 12, 35, 62, 85, 113, 141, 163, 191 | Metadata only; images/masks are not extracted or evaluated |

The model inputs use indices `floor(i * N / 8)` in the sorted eligible list.
Reserved rows use `floor((2*i+1) * N / 16)`. Selection is fixed before inference;
the reserved rows are not a held-out geometry benchmark.

Original RGB and soft-mask bytes are retained at 1284 by 719 pixels. Binary
foreground uses the predeclared threshold `soft_mask >= 128`. Source images are
not cropped, composited or modified. Source `ndc_isotropic` intrinsics convert to
pixels with `s = min(width, height) / 2`, focal length `f_ndc * s` and principal
point `[width/2, height/2] - p_ndc * s`. These are estimated SfM input priors, not
an independent camera calibration or a metric scale measurement. Source camera
R/T, depths, point clouds and baselines do not enter the model or fusion.

## Actual model pixel mapping

The existing MapAnything Apache checkpoint and CPU runtime remain pinned. The
model receives eight RGB images and their estimated intrinsics with resolution
518, `dinov2` normalization and `fixed_mapping` preprocessing. Foreground masks
only restrict post-inference support; they are not passed to the model.

For masked object jobs, the adapter traces integer raw-pixel IDs through the
actual pinned upstream transform. It verifies the resulting normalized RGB and
processed K against the inference inputs, then retains compact integer x/y
sampling axes, input identity, source-file hashes and record checksums.

For this particular case, the original 1284 by 719 grid resizes to 525 by 294,
then crops to 518 by 294. The calibrated path uses a left crop of four pixels;
the uncalibrated RGB path uses different rounding for this odd margin. Matching
the final dimensions would therefore be insufficient to identify the transform.
The independent audit derives the fixed case's axes and processed K separately,
without importing the production mapping helper or Torch.

Fusion applies nearest-neighbour binary mask sampling and a strict logical AND
with raw model validity. It records per-view source foreground, sampled distinct
source pixels, mapped foreground, model-valid pixels, retained intersection,
excluded model-valid pixels, empty cases and mask hashes. Raw predictions remain
available unchanged. The general consumer checks validate record integrity and
source binding; a checksum is not a signature or independent producer attestation.

## Fixed reconstruction settings and execution

| Setting | Frozen value |
|---|---|
| Device / model views | CPU / 8 |
| Fusion | Existing uniform TSDF |
| Voxel size / truncation | 0.01 m / 0.03 m in model-declared units |
| Pixel stride / maximum depth | 4 / 5.0 m |
| Per-frame conservative candidate box | At most 2,000,000 voxels |
| Mesh processing | Retain raw mesh; split vertex fans without changing triangles |
| Fresh CLI timeout / resume timeout | 2,700 s / 600 s |

There is no result-dependent parameter change, threshold relaxation, automatic
hole filling or component removal. An empty or open mesh is a quality outcome
retained in the evidence. A failed model call or resource limit is a failed
execution with its logs/checkpoint retained, not an invitation to change the
frozen case. The voxel setting is not a whole-process memory cap.

The study invokes the actual object CLI three times:

1. **Fresh invocation:** prepare/verify model assets, load the model, infer all
   eight views, record mappings, fuse, extract meshes and write the report.
2. **Exact resume:** require zero stage-attempt increments and identical artifact
   hashes, with deliberately nonexistent model-source/cache paths.
3. **Missing-mesh recovery:** record and remove `raw_mesh.npz`; require prediction
   and fusion reuse, exactly one new mesh/report attempt, and unavailable model
   runtime paths throughout the call.

Each child CLI writes stdout/stderr directly to files. Linux `wait4` supplies its
own peak-process RSS and CPU accounting. The peak is not a simultaneous sum of
the process tree. Wall time includes the entire CLI and exit-monitor overhead;
fresh timing includes asset preparation (including downloads if necessary),
model loading, inference, mapping, fusion, mesh and report. It excludes package
installation, data preparation, orchestration checks and the independent audit.
It is not pure model-forward latency or a guarantee of empty model-asset caches.

## Reproduce

Prepare the pinned environment using [MAPANYTHING_ADAPTER.md](MAPANYTHING_ADAPTER.md)
or the exact installation steps in
[the new workflow](../.github/workflows/phase30-object-study.yml). The workflow
imports actual upstream preprocessing before running its integration tests and
rejects skipped integration cases.

```bash
python -m printforge.datasets.co3d_object \
  --protocol docs/research/phase30/object_protocol.json \
  --cache artifacts/phase30-co3d-cache --output artifacts/phase30-inputs

python scripts/research/phase30/run_object_study.py \
  --inputs artifacts/phase30-inputs \
  --protocol docs/research/phase30/object_protocol.json \
  --output artifacts/phase30-study \
  --source-dir artifacts/dependencies/map-anything \
  --torch-home artifacts/torch --hf-home artifacts/model-cache

python scripts/research/phase30/audit_object_study.py \
  --inputs artifacts/phase30-inputs --pipeline artifacts/phase30-study/task \
  --protocol docs/research/phase30/object_protocol.json \
  --output artifacts/phase30-study/independent_audit.json

python scripts/research/phase30/render_review.py \
  --inputs artifacts/phase30-inputs --pipeline artifacts/phase30-study/task \
  --output artifacts/phase30-study/review.html
```

Use new output directories for separate studies; the driver does not overwrite
existing evidence. Dataset preparation supports `--offline` after the exact
archives are cached. No local user GPU is required.

## Evidence, review and limits

The artifact includes original selected inputs/masks, original source metadata
and license, job/provenance manifests, raw numeric predictions, processed mapping
records, fusion arrays, raw/derived mesh arrays, optional OBJ, report/state,
per-invocation logs/resource records, source/runtime identity and independent
audit. The audit recomputes foreground intersection and mesh edge counts using
NumPy, checks stage artifact hashes and verifies exact ordered triangle-coordinate
preservation. Prepared artifacts do not contain the entire source ZIPs; that
audit checks archive declarations against the frozen protocol and hashes the
retained selected inputs/metadata. The loader's whole-ZIP verification is a
separate step.

`review.html` is a self-contained offline view of the actual arrays. It provides
orbit/zoom, raw/derived mesh selection, wireframe, original RGB/mask thumbnails,
topology counts and research OBJ download from the selected arrays. That download
can include raw/open/nonmanifold geometry and is separate from the pipeline's
topology-gated `mesh.obj` export. Thumbnail resizing and overlays are review
visualizations only. They never become reconstruction inputs. The viewer does
not infer missing surface geometry or issue a printability certificate.

This is one public-object integration case. Training overlap with the model is
unknown. The data does not provide an independently verified physical scale or
complete reference surface for this evaluation. Eight views, foreground counts,
mesh export and a successful software run do not establish complete-object
coverage, surface accuracy, watertightness or printability. All corresponding
verification flags remain false. The Phase 2.7/2.8 correction policies remain
experimental, and this object study does not promote them to defaults.
