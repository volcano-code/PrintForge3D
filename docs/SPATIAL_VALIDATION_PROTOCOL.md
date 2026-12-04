# Phase 2.8 — spatial evidence and conservative correction acceptance

## Question and fixed intervention

Phase 2.7 accepted two corrections that worsened dense geometry and rejected a
useful correction. Its internal RGB landmark sample is not necessarily
representative of the entire image. This stage asks whether a fixed spatial
support requirement and equal weighting of image cells reduce harmful
acceptances without discarding too many useful corrections.

This is a **conservative acceptance-policy experiment**. Matching, graph
construction, triangulation, landmark hash partition, pose fitting, depth
fitting, and all Phase 2.7 acceptance conditions remain unchanged. A new accepted
view must already be accepted by the previous rule. Consequently, this study
cannot recover any correction rejected by that rule, including the known
structured native view-3 example. It cannot increase pose coverage either.
Both outcomes remain reported; neither is claimed as a new capability.

The full protocol is frozen in
[phase28/frozen_protocol.json](research/phase28/frozen_protocol.json) before the
first new-scene algorithm evaluation. The previous canonical hashes remain:

- Phase 2.6: `792f5c0a455c31ce48aa10578a93817b42bd5314fa9c538591cd576b5dc677ad`.
- Phase 2.7: `1b0e0e3f934c0c4ccf415626ac3d7df2fee6b5dc66f1257dba25551b59cc45aa`.

## Five scenes and an explicit external group

The previous `cabinet`, `structure_texture_far`, and
`nostructure_texture_far` captures are **regression scenes**. Their results
informed this research question and cannot serve as new external evidence.

Two additional Freiburg3 captures are fixed from the
[official TUM descriptions](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download):

| External scene | Predeclared reason |
|---|---|
| `long_office_household` | An everyday office scene containing structure and texture |
| `nostructure_notexture_far` | A low-texture planar capture that challenges correspondence support |

Scene choice is made before examining their images or reconstruction results.
External means new to this policy-development evaluation; overlap with model
pretraining is unknown. Results are reported separately for the two external
scenes and the three regressions. An additional all-five-scene mean is
descriptive and does not replace the external result.

### Input freeze before inference

A separate GitHub workflow first runs metadata-only preparation. It downloads
the two fixed official HTTPS URLs, follows redirects only to declared official
HTTPS hosts, records transport details and computes archive/file SHA-256 and
sizes. No upstream published digest was found; computed content pins are
explicitly distinguished from a publisher-signed checksum.

Each download is limited to 2 GiB and a shared 600-second retry budget. Tar
scans are limited to 4 GiB expanded bytes, 40,000 members and 2,000,000 bytes per
member. Links, devices, sparse files, duplicate paths and unexpected roots are
rejected. The first streaming pass reads only `rgb.txt`, `depth.txt` and
`groundtruth.txt`. The second retains only those three metadata files and four
RGB/depth pairs. It verifies all headers and hashes selected image bytes without
decoding them. The archive is rehashed after selection.

Selection uses RGB metadata row targets **60, 120, 180, 240**, zero based. For
each target, use the first row within the next five rows with nearest depth
within 0.02 seconds and a depth-time pose interpolation bracket at most 0.05
seconds. First-pair RGB-time poses must then be available with the same bracket
limit and a nonzero finite baseline. Failures are retained; scenes, rows and
limits are not replaced according to algorithm performance.

The resulting manifests are committed before starting any new-scene image
algorithm or model inference. Every subsequent use checks those static
manifests, selected-member hashes and the metadata-only selection. New scenes
use a separate dataset namespace; historical scene registries, protocols and
their CI source inventories stay fixed.

The metadata-only preparation completed in
[GitHub run 47328385498](https://github.com/volcano-code/PrintForge3D/actions/runs/47328385498).
Both manifests and the transport record were committed in
[`851579d1f23e28ae0136de7312700829d1f46a97`](https://github.com/volcano-code/PrintForge3D/commit/851579d1f23e28ae0136de7312700829d1f46a97)
before any new-scene model or image-algorithm evaluation. Exact archive,
selected-member and artifact identities are in
[the input freeze record](research/phase28/input_freeze.json).

## Spatial acceptance rule

The new function calls the unchanged Phase 2.7 proposal/acceptance function
once. The returned candidate, legacy guarded output, fit records and heldout
records remain intact. For each view, use exactly the old
`validation.world_residuals.rows`: the heldout observations whose bilinear
source-depth footprint was valid before candidate geometry. No new residual
filter or candidate-dependent selection is introduced.

For processed image dimensions `W, H`, map each retained observation `(x, y)`
to the half-open 4×4 grid:

`cell = 4 * floor(4*y/H) + floor(4*x/W)`.

Each cell is qualified when it has **at least two** heldout world-residual
samples. Let `s_c` and `t_c` be its source and candidate mean world L2 distances.
The new conditions are:

1. At least **four qualified cells**, with at least one in every 2×2 quadrant
   of the 4×4 grid.
2. The equal arithmetic mean across qualified cells improves by at least 10%:
   `mean(t_c) <= 0.9 * mean(s_c)`, with absolute improvement at least `1e-6 m`.
3. Every qualified cell satisfies `t_c <= s_c`.
4. The **entire previous acceptance rule also passes**, including its original
   global mean/median/p90 checks and all-heldout pose reprojection conditions.

These constants are fixed before this stage's results. Four quadrants encode
coarse image spread; two samples prevent a single observation from defining a
qualified cell. Neither provides a statistical confidence guarantee.

Singleton and other unqualified cells are retained and remain in the previous
global gate. They are omitted only from the explicitly named qualified-cell
equal average. Empty cells remain unvalidated. The source-valid pixel fraction
inside qualified cells and fit-support occupancy are diagnostic records, not
additional acceptance conditions. The fitting occupancy inherits the previous
positive-candidate-camera-Z support check and must not be mistaken for the
candidate-independent validation domain.

The final decision is the conjunction of the old acceptance and the three new
spatial conditions. The output deep-copies either the existing candidate or the
entire hard-pair source view. This preserves exact source/candidate arrays,
intrinsics, poses, identities, masks and confidence; it does not introduce a
second numerical reprojection or a validation-driven refit.

This still applies a **global per-view correction** when accepted. Four
qualified cells do not prove that unobserved image regions are safe. Measuring
false accepts, false rejects and changed-view coverage remains essential.

## Correspondence reliability diagnostics

An independent diagnostic module reconstructs each accepted component's edges
from the retained reciprocal descriptor matches. It reports node degree,
triangle counts, membership in any cycle (including a four-node cycle without
a triangle), bridge edges, and unavoidable bridges on paths to either anchor.
It also reports whether a node has two edge-disjoint paths to each anchor.

These are graph-structure diagnostics. They neither certify geometric
correctness nor remove observations, change the fit/validation split, alter a
candidate or enter acceptance. Changing only a diagnostic label cannot change
the returned geometry. All Phase 2.7 reprojection outliers remain in their
original domains.

## Fixed evaluation inventory

Both baseline-scaled `known_k_518_4v` and native `pose_metric_518_4v` families
retain the same pinned model weights, processed 518×392 grids and runtime. The
legacy 24 source conditions are still validated. The new external scenes add
only the two required source conditions each, giving **28 source conditions**
and **56 original prediction/reference bundles**. This does not create a new
external eight-condition ablation.

| Stage | Definition |
|---|---|
| `learned` | Inherited family source, including supplied-baseline scaling for the baseline family |
| `hard_pair` | Supplied processed K and first-pair poses, with source later poses in camera-0 coordinates |
| `track_depth_candidate` | Unchanged Phase 2.7 fit-only joint pose/depth proposal |
| `track_guarded` | Unchanged Phase 2.7 acceptance decision |
| `track_spatial_guarded` | Same proposal selected by the conservative spatial rule |

There are ten scenarios per scene, **50 derived cases**, **100 comparisons**
(50 anchor and 50 later-view), and **40 family/view acceptance records**. Each
frame scope has 17 declared contrasts. The old/new acceptance contrast uses
identical candidates and partitions. Older sparse stages remain in the
unchanged historical CI experiments and are not relabelled as new controls.

All stages retain original sensor pixel identities and source validity masks.
Source-common evaluation pixels and sensor-only recall support are fixed.
Corresponding camera-XYZ/depth metrics, original camera-0 residual components,
and exact sampled-visible-point F1 retain the inherited definitions. Both
anchor views 0/1 and later views 2/3 use original camera 0 as origin.

Equal-scene macro means are computed separately for `external` (2 scenes),
`regression` (3 scenes) and `all` (5 scenes). No failed scene is dropped, and
partial inventories fail integrity checks. Dense sensor outcomes are attached
to every old/new decision only afterwards and cannot change an output.

Uniform TSDF compares `hard_pair` and `track_spatial_guarded` for both families,
giving 20 topology diagnostics. Open meshes and non-manifold vertices remain
reported failures; vertex-fan output does not certify closure or printability.

## Execution and evidence

The main CI preserves all previous 32 expanded jobs. Two external-source jobs
and one spatial-summary job are added. The separate two-job metadata freeze
precedes this run. The spatial-summary job performs no foundation-model
inference; it consumes current-run source artifacts bound to commit, checkout,
package, model/runtime pins, image identities, K and supplied first-pair poses.

```bash
printforge mapanything-external --scene long_office_household --family known_k \
  --output artifacts/external/known_k --cache artifacts/public-rgbd-cache \
  --source-dir artifacts/dependencies/map-anything --torch-home artifacts/torch \
  --hf-home artifacts/hf

printforge mapanything-spatial-summary --inputs artifacts/spatial-input \
  --cache artifacts/public-rgbd-cache --output artifacts/spatial-summary
```

The complete report retains raw and derived prediction arrays, sensor-evaluation
bundles, RGB inputs, track/partition evidence, every spatial cell and decision,
cycle/bridge diagnostics, per-scene/group metrics and mesh topology. Bounded
checksum-bound transport parts preserve exact bytes. Independent audit code is
prepared before inspecting the results and recomputes spatial decisions,
exact view selection, dense metrics and group aggregation without importing
the production implementation.

First-pair poses and baseline lengths remain reference-derived simulated
external inputs at RGB timestamps. Dense sensor depth/XYZ and later reference
poses are evaluator-only. No ICP, oracle alignment, sensor-based scale fit or
post-evaluation candidate selection is introduced. The input images are not
unseen to matching; pretrained-model overlap is unknown. Default model behavior,
metric-scale certification and physical-printing claims remain unchanged.
