# Phase 2.9 delivery — correction diagnosis and recoverable object tasks

## Outcome

This delivery closes the specified Phase 2.8.1 evidence audit, implements the
first recoverable object task path, and adds a complete four-way post-hoc
diagnosis of the retained corrections. It does not improve or promote the
experimental acceptance policy, add new matching coverage, or certify a
complete printable object. It is the first implementation delivery from the
next-stage roadmap; the full reliable-correspondence and complete-object
research milestones remain open.

The branch is stacked on `bad9c0cad0729788b60961c2f7c1fcf37133b7af`.
Its diagnostic protocol was frozen in the cloud workspace at local commit
`c37ac358ab8e71cc062fef65309b5893cf31c60b` before executing the new real-array
attribution. It was subsequently published as
[`24f7e779101f80e95e3bc53866a39b14df91b105`](https://github.com/volcano-code/PrintForge3D/commit/24f7e779101f80e95e3bc53866a39b14df91b105).
Historical outcomes were already known, so this is explicitly post-hoc research
rather than a blind benchmark. The published implementation is
[`19e09a3539972b69d51ffaed195b3d752a9cd3e1`](https://github.com/volcano-code/PrintForge3D/commit/19e09a3539972b69d51ffaed195b3d752a9cd3e1),
with tree `f82604f5e9168a0ec6d26d83f3e2379dd531d1f1` exactly matching the tested
workspace. [PR #14](https://github.com/volcano-code/PrintForge3D/pull/14) remains
stacked on Phase 2.8 and unmerged.

## 1. Phase 2.8.1 evidence closure

The exact retained source is Run 73, `47330137099`, with source `bad9c0ca` and
merge checkout `59636a0bd0d6acd28752a32c5a449c4e10fd034d`. The complete archived
study has five scenes, 50 derived cases, 100 comparisons and 40 view decisions.

| Verification | Observed result |
|---|---|
| Transport and archive identity | Six parts; 1,626,849,244-byte archive; 233 exact files checked |
| Independent report arithmetic | 40,577 checks, including all 40 decisions and 640 cells |
| Independent NumPy/SciPy dense metrics | 86,424 checks, 100 comparisons, all grouped macros |
| Exact retained selections | 480 per-view arrays and 80 metadata records agree |
| Independent mesh check | 20 raw/fan pairs; 892,368 ordered triangles unchanged |

These counts overlap and are not independent statistical samples or additive
unit tests. The detailed evidence boundaries are in
[PHASE_2_8_RESULTS.md](PHASE_2_8_RESULTS.md) and
[audit_summary.json](phase28/audit_summary.json). The negative quality decision
is unchanged: acceptance falls from 13 to 3, the two known harmful baseline
anchor corrections still pass, eight additional useful corrections are
rejected, and two harmful external corrections are blocked. All 20 raw and
fan meshes remain open. No default promotion is justified.

## 2. Four-way correction diagnosis

All 40 scene/family/view rows compare source, pose-only, depth-only and joint
geometry. The evaluation freezes the original two-family source-valid sensor
domain; candidates cannot remove observations. Every variant uses the same
source camera-0 origin and the same sensor camera-0 origin. There is no fitted
alignment, scale or reference-based production selection.

Independent source/joint RMSE values reproduce the old report with maximum
absolute difference **2.220446049250313e-16 m**. Eighteen candidates change
geometry; all six retained payload fields of the other 22 are exactly equal.

Examples below use **anchor-frame dense RMSE in centimetres**, so pose effects
are visible. They are distinct from camera-coordinate mean XYZ and F1 metrics.

| Scene/family/view | Source | Pose only | Depth only | Joint |
|---|---:|---:|---:|---:|
| structure / baseline / 0 | 10.07316 | 10.07316 | 12.11793 | 12.11793 |
| structure / baseline / 1 | 14.90375 | 14.90375 | 18.59835 | 18.59835 |
| structure / native / 2 | 29.25316 | 33.68747 | 18.02209 | 13.41975 |
| office / native / 2 | 21.31374 | 18.82950 | 20.27391 | 19.37631 |

The two anchor regressions have unchanged poses; the local depth/shape
substitution causes their measured degradation. The later-view examples show
that pose and local shape interact: a pose change can look harmful alone yet
help jointly, and adding a depth change can also lose part of a useful pose
improvement. This motivates evaluating bounded joint proposals using evidence
available at inference time. It does not authorize choosing variants using
sensor truth. Signed MSE interactions are algebraic quantities, not causal
percentages. See the [complete diagnostic](PHASE_2_9_DIAGNOSTICS.md).

## 3. Recoverable object task implementation

The new commands are `printforge object-validate` and `printforge object-run`.
They connect validated manifests and real prediction arrays to the existing
CPU fusion, surface extraction, raw/derived mesh persistence, optional OBJ
export and quality reporting. Supported scale declarations are RGB-only,
measured camera baseline, and explicitly reference-assisted benchmark input.

The four stages are prediction, fusion, mesh and report. Each records its
configuration/source identity and exact artifact hashes. Atomic writes and an
OS process lock protect task state. Missing/corrupt output reruns its stage and
downstream stages; unchanged upstream predictions can be reused. Runtime and
actual implementation hashes are included in the cache identity.

Raw and fan-split meshes are retained separately. Original-image masks require
an explicit original-pixel-grid declaration and dimension checks. The pinned
CPU model CLI loads lazily on a prediction cache miss and rejects unsupported
mask/preprocessing inputs before preparing model assets. This delivery verifies
the retained-array task path; a cold model invocation through this new CLI has
not been claimed as a separately completed experiment.

Details, schema examples, configuration and command semantics are documented
in [OBJECT_PIPELINE.md](../OBJECT_PIPELINE.md).

## 4. Real retained-data replay

The integration case uses four already inspected TUM cabinet RGB images and
their original `known_k_518_4v` model predictions from Run 73. File hashes,
ordered image hashes and old-to-new identity mapping are explicitly recorded.
The task receives known camera intrinsics and the reference-derived scalar
camera baseline. The scalar baseline is the only reference-pose information
supplied; sensor depth, sensor XYZ and reference pose matrices are not inputs to fusion.
The fusion consumes camera-Z depth with the calibration and poses stored in
the retained model outputs, not the model's learned world pointmap.

Pinned development runtime: CPython 3.12.16, NumPy 2.2.6, Pillow 12.2.0.
These observed times are cloud-workspace measurements, not a hardware benchmark.

| Invocation | Executed stages | Reused stages | Elapsed |
|---|---|---|---:|
| Fresh | prediction, fusion, mesh, report | none | 16.4766 s |
| Exact resume | none | all four | 0.4376 s |
| Remove raw mesh, then resume | mesh, report | prediction, fusion | 7.3942 s |

The four prediction/fusion artifact hashes remain unchanged during both resumes.
There are 15,921 observed voxels and 37,832 mesh faces. Fan splitting changes
vertices from 21,304 to 21,431 and indexed nonmanifold vertices from 127 to zero.
All 37,832 ordered triangle coordinates remain identical. **5,130 boundary
edges remain, and the mesh is not watertight.**

This is a room-scene integration replay, not a full-object capture or a new
foundation-model inference. It establishes recovery behavior, not geometry
quality or physical scale. Complete records are in
[object_replay.json](phase29/object_replay.json). Earlier unpinned development
evidence is labelled separately and is not used for these runtime figures.

## 5. Verification before cloud submission

- Full unit suite: **1,386 passed** on the pinned image-geometry development runtime.
- Ruff for `src` and `tests`: passed; Git whitespace/diff checks: passed.
- Included new coverage: 44 manifest tests, 49 pipeline tests, 11 real CLI
  subprocess tests, and 20 attribution tests. These are included in 1,386.
- The numeric planar smoke verifies actual mesh coordinates, not mocked outputs.
- The test using two tangent analytic spheres exercises actual TSDF extraction,
  nonmanifold vertex splitting and exact raw/derived triangles.
- Independent review found and resolved artifact path checks before reads,
  pointmap-only candidate-change bookkeeping, and a malformed model-option
  error path. Recomputed diagnostic values were unchanged after those fixes.
- Existing research CI remains unchanged. The added retained-evidence workflow
  repeats unit tests, independent audits, attribution and the real task replay.
  Exact cloud run outcomes are recorded in the PR and the subsequent evidence
  archive; this section records only verification already executed before push.

## 6. GitHub verification and downloaded evidence

The added [retained-evidence run, 47794082486](https://github.com/volcano-code/PrintForge3D/actions/runs/47794082486),
completed successfully with **2/2 jobs** against production `19e09a35`. GitHub
passed **1,386 unit tests** and Ruff, independently reassembled and checked all
233 retained source files, repeated the report/metric/mesh audits, recalculated
all 40 attribution rows, and exercised the actual task's fresh/resume/recovery
cycle. These are repeats of the recorded verification scopes, not additional
independent sample counts.

The 32,487,242-byte evidence artifact was downloaded after the run. Its SHA256
matches GitHub's recorded digest:
`9432167d42d35dee371d86fbf7bfeeebe3b98df315b4cf3e7fb8dc4025bc7042`.
All 36 ZIP member CRCs and the final task-state artifact hashes were verified.
The complete attribution input-identity list and discrete results match the
workspace. The largest numeric difference across attribution rows and scene/
macro summaries is **3.3306690738754696e-16**, below the fixed 1e-12 comparison
bound. Raw and derived task meshes independently preserve all 37,832 ordered
triangle coordinates.

The actual GitHub task replay used the same pinned CPython 3.12.16, NumPy 2.2.6
and Pillow 12.2.0 runtime and the same implementation identity as the workspace:

| GitHub invocation | Executed stages | Reused stages | Elapsed |
|---|---|---|---:|
| Fresh | prediction, fusion, mesh, report | none | 16.7197 s |
| Exact resume | none | all four | 0.2634 s |
| Remove raw mesh, then resume | mesh, report | prediction, fusion | 6.9088 s |

These times measure a retained-prediction replay. They do not measure cold
model inference, complete-object reconstruction throughput or print quality.
The output still has **5,130 open boundary edges**.

The separate [existing full CI, Run 74 / 47794208183](https://github.com/volcano-code/PrintForge3D/actions/runs/47794208183),
completed successfully with **35/35 jobs** under the unchanged workflow. It
reran the historical model experiment chain against production `19e09a35` and
merge checkout `4171b47a5356a1453ea741f98f1012156065cd86`. The merge checkout's
tree was independently checked to equal production tree `f82604f5`. The final
[machine-readable cloud validation record](phase29/github_validation.json)
contains all 35 job outcomes and metadata for all 44 artifacts, with both
listing totals and unique IDs checked. Those 44 payloads were not downloaded
and independently audited as a second study: Run 74 supplies compatibility
evidence. The fixed Run 73 bytes remain the source of this delivery's diagnosis
and independent numerical audit.

All six original Run 73 transport ZIPs, its original review ZIP and this new
cloud evidence ZIP were also saved as eight owner-private retained files on
2026-12-07. Their total size is **1,665,374,730 bytes**. Source hashes were checked
before saving, and all save receipts and returned sizes were verified. The
[binary retention record](phase29/binary_evidence_retention.json) preserves the
public file identities. This provides a recovery path separate from expiring
Actions downloads; it does not extend GitHub retention or create a public
mirror accessible to future CI.

## Next unresolved research gates

1. Improve actual pose/correspondence support using fixed geometric reliability
   experiments; the new diagnostic itself does not recover additional views.
2. Add frozen complete-object public inputs and foreground/crop metadata. The
   current five TUM scenes remain regression data, not fresh blind cases.
3. Evaluate bounded spatial corrections with joint pose/shape evidence while
   retaining both harmful accepts and useful rejects.
4. Establish independently checked physical scale, complete-object surface
   quality, explicit printable export units, slicer checks and real prints.

The implementation and all reported checks use cloud resources. There is no
user-local GPU run, merge into `main`, default-algorithm promotion or printability
certification in this delivery.
