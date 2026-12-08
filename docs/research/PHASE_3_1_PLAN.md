# Phase 3.1 prospective plan: object quality and input sampling

Status: proposed work informed by [Phase 3.0](PHASE_3_0_RESULTS.md).
The next experiment protocol, object selection and numerical decision thresholds
must be frozen before its new model runs. No Phase 3.1 inference is reported here.

## Objective and starting evidence

Establish an object-level quality comparison, then test whether a deterministic
foreground-region input strategy improves useful geometry within a bounded cloud
CPU budget. Preserve the existing full-frame result as a regression.

Phase 3.0 provides a real cold-inference/recovery path and auditable source-pixel
mapping. Its mapped foreground occupies 3.1241% of the processed pixels. There
are 33,496 foreground/model-valid pixels, 2,084 mask-supported samples after
stride, and 2,072 final fusion inputs after twelve samples exceed the fixed depth
limit. The result contains 240,454 triangles and 25,368 boundary edges. These
observations identify questions to test; they do not establish the cause of the
open surface or prove that cropping will help.

## Work packages and reviewable outputs

| Priority | Work | Concrete output | Completion check |
|---|---|---|---|
| 1 | Define what can be measured independently | Reference/scale/visibility contract and metric denominators | Every claimed accuracy metric identifies its independent reference and units |
| 2 | Freeze new object cases and controls | Byte-pinned input manifests, licensing records, view selection, protocol digest | Cases selected from metadata/images before model results; no hidden placeholder labels |
| 3 | Implement deterministic original-to-ROI-to-model mapping | Crop provenance, transformed intrinsics, chained pixel mapping and bounded failure behavior | Projective rays and image/mask alignment agree under meaningful transform tests |
| 4 | Run paired full-frame and ROI cases | Two sealed prediction/fusion outputs per object, complete failure and runtime records | Same model/checkpoint, ordered views and per-case model-grid budget; no post-result tuning |
| 5 | Diagnose surface support and boundaries | Per-view support counts, voxel support diagnostics, raw/derived mesh records | Defects remain measurable and every derived array is linked to its source |
| 6 | Evaluate, independently audit and report | Per-object comparisons, regressions, audit and browser-review evidence | Numerical findings are reproducible and quality limits remain explicit |

### 1. Measurement before optimization

Separate three types of evidence:

- **Native metric accuracy:** requires an independently specified physical scale
  and geometry or measurements. Report native units without fitted scaling.
- **Shape/pose diagnostics:** rigid or similarity alignment may help attribute
  errors, but each alignment and fitted degree of freedom must be disclosed.
  A similarity-aligned score cannot verify metric scale.
- **Software and support records:** masks, per-view depth samples, observed voxels,
  boundary counts and export validity remain useful even without ground truth.
  They are not surface accuracy or complete-coverage measurements.

The next data choice must provide enough independent information for the claims
being made. If a real public case lacks a complete reference surface or physical
dimensions, retain that limit. A separately labeled synthetic reference can test
controlled geometry; it does not replace real-object evidence. Reference depth,
poses and surface samples belong only to evaluation unless the input condition
explicitly declares them.

For image-domain comparisons, preserve exact original-pixel identity. Report
both each method's coverage and the shared comparison domain so a method cannot
appear better merely by dropping difficult pixels. For reference-mesh comparisons,
separate observable reference regions from the complete object surface. Freeze
thresholds, sampling density and aggregation before reading new outcomes.

### 2. Object selection and regression boundaries

The present toyplane is a known regression case. Additional public objects should
be selected using fixed metadata/image criteria and available licenses, without
examining their new model outputs. Prefer a small inventory that exposes different
foreground sizes and geometry/support difficulties within the cloud budget.
Record inaccessible or invalid cases instead of silently replacing difficult
results. Model training overlap remains unknown unless independently documented.

Freeze exact archives, source metadata, image/mask hashes, view count/order,
intrinsics source, reference availability and all exclusion/fallback rules.
Record any additional mask-derived information entering inference: an ROI based
on object labels changes the input condition, even when the model still receives
only RGB and K tensors.

### 3. ROI and calibration implementation

Use a single deterministic crop policy based on the original foreground mask.
The frozen protocol must specify padding, target aspect ratio, minimum support,
original-image border handling and behavior when the desired crop cannot fit.
Preserve the original images/masks and retain each crop rectangle and any failure
reason. Do not choose crops using predicted geometry or evaluation references.

Translate the principal point by the crop origin and apply any subsequent resize
to focal lengths and principal points using the declared pixel-centre convention.
Chain original-to-crop and crop-to-model coordinates so every model pixel remains
bound to an original image pixel. Capture actual upstream preprocessing as in
Phase 3.0. Meaningful checks include odd crop margins, border cases, changed
aspect ratios, projection/ray consistency, and masks that become unsupported.

For a paired experiment, use the same ordered views, model/checkpoint/runtime and
the same per-case model tensor dimensions as the full-frame control. Determine
those dimensions from image/preprocessing metadata before inference. Changing
foreground allocation should not accidentally become an unreported increase in
total model pixels. Record all context/FOV changes; retaining background context
may help the model, so an ROI improvement is an open hypothesis.

### 4. Fusion and boundary diagnosis

Keep the Phase 3.0 fusion/extraction settings as an explicit control. Record the
sample count at every transition: original mask, mapped mask, model validity,
stride, finite/positive depth and maximum-depth checks. Preserve samples excluded
by fixed limits in the raw predictions.

Relate boundary geometry to observed/unknown voxels and available view support.
Separate depth/pose disagreement, sparse support, truncation/extraction behavior
and index connectivity where the evidence permits. A change that closes a mesh
by inventing or removing surface is a separate repair operation with separately
reported geometry changes. Triangle count and watertightness alone are not
optimization targets.

### 5. Cloud budget and execution policy

Use the existing pinned CPU runtime and cached model assets. Phase 3.0's actual
eight-view fresh CLI took 268.46 seconds and peaked at 9.60 GiB RSS, including
runtime preparation/loading and geometry stages. These are planning observations,
not a prediction for every new object. Keep one full-frame and one ROI condition
per case initially; broad resolution/threshold searches are outside this stage.

Before running, set per-job time and resource limits from the available runner
and the frozen input budget. Keep original logs/checkpoints on timeouts or
resource failures. The user's local GPU remains a last fallback, not an implicit
requirement. Exact resume and artifact recovery remain required engineering checks.

### 6. Reporting and decision

Publish every object and condition, including regressions, empty support, resource
failures and open meshes. Keep native metric scores separate from aligned shape
diagnostics. Report per-object outcomes as well as any aggregate; do not let an
average hide a severe individual regression. A small public inventory does not
establish general-purpose reliability.

The browser review must run against actual retained arrays with real browser
controls and OBJ round-trip checks. Retain its source/data identities separately
from numerical reconstruction evidence. An interactive display does not validate
the surface it shows.

The stage is complete when the frozen paired study, references/limits, full
failure record and independent checks are reviewable. A negative result can
complete the experiment. Promotion of an input strategy or repair policy requires
adequate quality evidence; current Phase 2.7/2.8 sparse correction policies remain
experimental, and physical printing requires its own later acceptance.
