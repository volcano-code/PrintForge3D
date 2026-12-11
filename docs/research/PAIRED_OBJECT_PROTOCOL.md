# Phase 3.1: paired object sampling with independent reference diagnostics

This experiment tests whether a fixed mask-derived crop allocates the existing
model pixel budget more usefully than the full image. It extends
[Phase 3.0](PHASE_3_0_RESULTS.md) and implements the
[prospective Phase 3.1 plan](PHASE_3_1_PLAN.md). It does not change a default
reconstruction policy. A negative or unavailable geometric result is retained.

The executable specification is
[phase31/paired_protocol.json](phase31/paired_protocol.json). Its exact byte digest
is embedded in the research driver and independent-audit workflow after input
preparation and before model execution. Source subprotocols and all paired input
plans are also bound by SHA-256. The input-only publication precedes the
production publication and cloud model runs.

## Fixed inventory and information available to the model

| Case | Role | Views | Model grid per view, both conditions | Reference accuracy |
|---|---|---:|---:|---|
| CO3D toyplane `581_86168_170640` | Known Phase 3.0 regression | 8 | 518 × 294 = 152,292 pixels | Unavailable |
| CO3D banana `610_96665_193716` | Additional category selected before inference | 8 | 518 × 280 = 145,040 pixels | Unavailable |
| NAVI rhino `multiview-08-pixel_4xl` | New real object with independent scan/alignment reference | 8 | 448 × 336 = 150,528 pixels | Visible camera-Z and camera poses, dataset-declared mm |

Both conditions use the same ordered RGB views, supplied intrinsics, model source,
checkpoint, CPU runtime, grid dimensions and fusion settings. No source depth,
pose, object size, pointcloud or reference-fitted scale enters the model. The
model's predicted depths, intrinsics and poses drive fusion; learned pointmaps
are not substituted into this path.

The ROI condition uses the binary foreground label to choose the crop before
inference. That is additional input information. Both conditions also use the
mask to restrict post-inference fusion. NAVI masks derive from the scan reference,
so the ROI experiment does not establish an unlabeled-photo capability. Fields
in the reused CO3D source preparer describing masks as post-inference support
refer to the original source job, not the entire ROI condition.

The toyplane's explicit `fixed_size` grid is checked against the previous
`fixed_mapping` path with actual upstream preprocessing. This verifies tensor/K
equivalence where asserted; configuration and provenance hashes can still differ.
New per-case grid sizes are selected from source aspect and the bounded CPU
budget, before any new model predictions. No cross-case accuracy mean includes
objects that lack a reference.

### Source integrity, selection and attribution

CO3D uses the existing byte-pinned ZIP/index preparer. The new
[banana source protocol](phase31/banana_source.json) freezes the official source
commit, complete archive identities, sequence, known-frame ordering and evenly
indexed eight model frames. Additional reserved-frame metadata is retained;
these frames do not become extra model or evaluation samples. CO3D's supplied
reconstruction metadata is not treated as an independent physical reference.

The [NAVI source protocol](phase31/navi_source.json) freezes an official GCS
object generation and its first 67,108,864 compressed bytes. That prefix contains
the complete first rhino scene: 97 files, including all 32 RGB/mask/depth triples
and annotations. A known next-scene directory terminates parsing. The loader
checks the requested HTTP range, object generation, prefix size/SHA-256, every
selected-scene member's size/SHA-256, TAR entry types, expansion bounds and stop
marker. It neither downloads nor verifies the entire 16.96 GB source archive;
unread members and the full gzip CRC/MD5 are outside this check.

The NAVI filenames are selected by evenly indexing the sorted 32 annotations:
`000, 004, 009, 013, 018, 022, 027, 031`. Original source split/occlusion labels
remain recorded, and no model outcome is used for selection. The source palette
mask contains labels 0/1; conversion produces a binary 0/255 task mask. Original
RGB, palette mask, encoded depth and annotations retain their byte identities.
The loader uses upright original images and rejects an undeclared EXIF transform.

The [official NAVI paper](https://navidataset.github.io/navidataset_files/navi_paper.pdf),
section 2.1, says scans are centred without normalization and retain dimensions
in millimetres. The official loader's float32 inverse-depth decode is preserved:
`disparity = float32(encoded) / 655350`, replace zero disparity by infinity,
then take the reciprocal. Zero therefore remains invalid depth. Reference
camera poses follow the official quaternion/translation convention and are
inverted into `world_from_camera`; translations initially remain in mm.
Only the evaluator applies the declared factor 0.001 to metres.

The paper's appendix A.5 states that **data are CC-BY**, without specifying a
version there; accompanying code is separately Apache-2.0. The output retains
that attribution and identifies derived binary masks. Do not describe the
dataset as Apache-2.0 or infer a CC-BY version from the code repository's license.
Dataset-declared metric units support a native metric comparison against this
reference, but do not certify field physical scale or eliminate scan/manual
alignment error. Model training overlap with these public cases is unknown.

## Deterministic crop and pixel chain

The crop uses the source binary foreground bounding box. Add
`ceil(0.25 × width)` horizontally and `ceil(0.25 × height)` vertically on each
side, expand the shorter side to the fixed target aspect, and enforce a
32-pixel minimum side. Centre with the documented floor rule, then translate
the entire rectangle inside the source image. If its desired size cannot fit,
use the full image with an explicit fallback reason. Do not trim foreground to
force a successful crop.

This stage performs only an integer crop. It writes lossless cropped RGB/mask
PNGs; the full-frame/fallback path preserves original image bytes. Subtract the
crop origin from the principal point and keep focal lengths unchanged. Actual
upstream resizing/cropping then produces the model tensors and processed K.
Nearest source-pixel axes are captured from that executed upstream transform,
then composed with the crop origin to identify original pixels.

The retained chain binds original/prepared RGB, original mask, original K,
crop rectangle, sampling record, upstream mapping, processed K and the entire
integer pixel-ID grid. Resampling's nearest integer ID is a discrete provenance
correspondence, not an exact continuous ray. That quantization remains part of
the metric comparison; reference depths are not interpolated to invent another
measurement. The ordered input plan also binds NAVI's reference manifest and
its encoded-depth/annotation identities before inference.

## Reference domains and the held-out diagnostic

Reference support means a source-mask pixel with finite positive scan-derived
camera-Z depth. For each method, duplicate original pixel IDs caused by
upsampling use the **first row-major model pixel before validity filtering**.
A later valid duplicate cannot replace an invalid first representative.

Three domains are retained separately:

1. Each condition's own sampled reference domain and its valid coverage.
2. Shared original-pixel reference IDs, fixed before model validity, with each
   condition's coverage and errors on its own valid portion of that domain.
3. The jointly valid shared evaluation IDs, with exactly the same reference
   samples in both conditions. Read these error metrics together with domain
   sizes and both methods' coverage; dropping hard samples is not an improvement.

The fixed original-image checkerboard assigns fitting pixels where
`((x // 32) + (y // 32) + view_index) % 2 == 0`; the opposite blocks are held out.
Original pixel IDs cannot occur in both sets. The block rule is fixed before
model outputs, although masks, model validity and sampling determine how many
usable observations remain. Spatially correlated pixels and views are not
independent object trials.

**Native metrics fit nothing.** Reference mm are converted to metres and
compared with untouched model metre outputs. Report camera-Z MAE/RMSE/AbsRel
and relative p90, normalized depth RMSE, camera-space XYZ mean distance/RMSE/p90,
and camera-0-anchor XYZ equivalents. Publish per-view values, pooled values
and an equal-view macro. The declared primary comparison is the native
anchor-XYZ RMSE macro on jointly valid shared evaluation pixels, always paired
with coverage and individual-view results.

The optional aligned diagnostic fits exactly **one scale per condition** on
the same jointly valid shared fitting IDs: compute each view's median
`log(reference_z / predicted_z)`, take the median across views, and exponentiate.
Every one of the eight views must supply at least 16 fitting samples; otherwise
alignment is unavailable. Do not lower that requirement after looking at results.
Apply the scale to predicted depth and camera-0-relative translation only in
evaluation arrays. Predicted/reference poses are each normalized to their own
first camera; no rotation or translation is fitted. Native prediction/fusion
artifacts remain unchanged, and aligned scores never establish metric scale.

These are visible-depth and correspondence errors. They do not measure the
accuracy/completeness of an unobserved whole-object surface or a finished mesh.
The independent reference itself retains unquantified scanner, alignment,
calibration, quantization and visibility uncertainty.

## Fusion, support and geometry preservation

Keep the Phase 3.0 control: uniform TSDF, 1 cm voxel, 3 cm truncation, stride 4,
5 m maximum depth, two-million-voxel budget per frame, and vertex-fan splitting.
The budget is per frame, not a claim about peak process RAM or unique total
volume cells. Retain all raw predictions, including samples excluded by fixed
fusion depth/support rules.

Report source/prepared mask counts, mapped foreground, model validity,
intersection, stride support, invalid/nonpositive depth, maximum-depth exclusions
and final fusion samples. These are across-view sample counts, not independent
unique object surface points. Also count complete eight-corner cells and
sign-crossing cells. For each raw mesh boundary-edge midpoint, examine incident
grid cells using the fixed `1e-7` voxel tolerance, and classify complete versus
incomplete support. This local incidence describes extraction support; it
cannot by itself establish the cause of a defect. Uniform accumulated weights
must not be called independent observing-camera counts.

Retain indexed face components and both raw/split topology. An independent audit
requires fan splitting to preserve every ordered triangle's coordinates. No
surface repair, filling, watertightness promotion or printability assertion is
introduced. Coarse fixed metric voxels may be unsuitable for a small object;
that limitation remains part of this controlled comparison.

## Execution, verification and failure record

The workflow uses GitHub CPU runners, the existing pinned MapAnything/DINOv2
sources and checkpoint, Torch 2.9.1+cpu, SciPy 1.17.0 and captured resolved
environments. The user's local environment/GPU is not used. Every case runs
full-frame followed by ROI, with at most 1,200 seconds per fresh CLI and
300 seconds per recovery CLI. Each case job has a 75-minute limit.

Each condition performs a fresh model invocation, exact resume, then controlled
deletion of `raw_mesh.npz` with mesh/report recovery. Both resumes point to
deliberately absent model-runtime directories, and final artifact bytes must
match the fresh run. Process timings include runtime preparation/loading,
inference and downstream geometry; they are not isolated forward-pass speeds.

Before model execution, the full unit suite and actual upstream preprocessing
tests run. Independent post-run auditing checks original/cropped inputs,
calibration and pixel chains, support arrays, recovery transitions and hashes,
topology and triangle preservation, reference decoding/cameras, held-out
selection, scale and reported metrics. It must disclose which algorithms are
independently reimplemented and which historical helpers are reused; it is not
a second neural inference or a proof of geometric correctness.

For nonempty meshes, a self-contained review embeds the actual images, masks
and geometry. Real headless preinstalled Chrome checks desktop/narrow layouts,
controls, rendered CJK fonts and OBJ round trips against the arrays. Browser
verification has its own source/data identities. An empty mesh or failed case
has an unavailable review, never a fabricated interaction pass. Screenshots
are validation artifacts rather than a substitute for the retained interactive
review or numerical evidence.

All fixed cases/conditions remain in the final report, including resource
failures, insufficient shared fitting support, regressions and open meshes.
Quality is not a software-success gate. A software bug can be fixed under a new
source commit while retaining its original failure record and frozen numerical
protocol. A scientific-rule change needs a separately labelled experiment.
No default policy is promoted from these three cases, regardless of metric
direction. Further physical measurement and printing acceptance remain separate
work.
