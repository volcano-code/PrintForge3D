# Phase 3.0 results: a real masked object, cold inference and recovery

## Decision

The fixed eight-view public-object task now executes a new foundation-model
invocation, maps original foreground masks to the actual model grid, fuses the
supported predictions, retains raw and split meshes, and recovers without another
model invocation. The dedicated GitHub workflow completed **2/2 jobs**, and the
downloaded arrays passed the independent foreground/mesh audit again.

The output is **not a closed or certified printable model**. It has 240,454
triangles and 25,368 boundary edges. Vertex-fan splitting removes 81 indexed
nonmanifold vertices while preserving every ordered triangle coordinate; it does
not fill holes or improve measured surface accuracy. Physical scale, full-object
coverage, surface accuracy and printability remain unverified.

The case closes an engineering gap left by Phase 2.9's historical room-scene
replay. It does not establish a quality improvement over the prior TUM experiments
or change the negative Phase 2.7/2.8 correction-policy decisions.

## Exact source, protocol and experiment

| Record | Identity |
|---|---|
| Previous evidence base | `04405edd756e0f25690109e9a02bfc9fba4cba06` |
| Protocol publication before model inference | `3a091025a39a048d3a09d2c1c9b9bf7806a924d9` |
| Production source | `baa8c21df262c3b31af6d0ceb8198f51df6bbb7e` |
| Production Git tree | `8a100e928be7ad09bb40b5ebf068eeca09e4081c` |
| Dedicated object run | [48009025244, attempt 1](https://github.com/volcano-code/PrintForge3D/actions/runs/48009025244) |
| Final browser verification source | `8c127d03ecf776e197348d8d6e8258830c070f12` |
| Final browser run | [48015679618, attempt 1](https://github.com/volcano-code/PrintForge3D/actions/runs/48015679618) |
| Pull request | [PR #15](https://github.com/volcano-code/PrintForge3D/pull/15), stacked on Phase 2.9 evidence |
| Input protocol SHA-256 | `17f3dccc396ed68090ded719afee6fae4f41baf58d64ae495b1a0181cd181c53` |

The local tested tree and published production tree are identical. The two
publication commits have different metadata from their local counterparts, but
their source bytes are the same. The cloud artifact records the exact production
commit/tree, a clean tracked working tree, branch, push event, run and attempt.
The result archive is a separate evidence branch; the production head is not
changed just to append results. `main` remains
`b12a6a592a43cf1294229aee3277a39096a67b90`.

The [frozen machine-readable protocol](phase30/object_protocol.json) and
[execution guide](../MASKED_OBJECT_PROTOCOL.md) define the source selection,
model/runtime pins, mask threshold, fusion settings, failure behavior and limits.
No threshold or reconstruction parameter was changed after observing the result.
Development, preflight and actual inference used cloud CPU environments and
GitHub Actions. The user's local environment and RTX 5090 D were not used.

## What entered the model

The source is the official CO3D v2 single-sequence `toyplane` case
`581_86168_170640`, indexed at
[`eb51d7583c56ff23dc918d9deafee50f4d8178c3`](https://github.com/facebookresearch/co3d/tree/eb51d7583c56ff23dc918d9deafee50f4d8178c3).
Its two required ZIPs total 16,336,689 bytes. Whole-archive hashes were checked
against the predeclared official single-sequence checksums; the loader then read
and checked the selected members and metadata under bounded archive/path rules.
It did not separately read every unselected member for a CRC check.

Eight fixed known frames entered inference: **1, 23, 51, 74, 102, 124, 152, 175**.
They were evenly indexed from the official 102 `test_known` rows in the named
`train` list. Hidden test placeholder annotations were excluded. The eight
reserved rows remain metadata only; they are not an evaluated holdout surface.

The model received original RGB and estimated SfM intrinsics. Original masks
were thresholded at `>=128` and used only to restrict post-inference fusion.
Source camera R/T, depth, point clouds and metric baselines were not supplied.
The manifest's `rgb_only` mode means there is no external scale constraint; it
permits the declared intrinsics input. These priors are not independent physical
calibration. Training overlap with the model is unknown.

Original RGB and soft-mask bytes, binary masks, metadata and the **CC-BY-NC-4.0**
data license remain in the prepared evidence. That data license is distinct from
the project's code license.

## Original-mask alignment and actual observation support

All eight original images are 1284 by 719 pixels. The actual known-intrinsics
preprocessing resizes to 525 by 294 and crops to 518 by 294, with a left offset
of **4 pixels**. The pure RGB path rounds this odd crop differently. Equal output
dimensions would therefore not have proved correct foreground alignment.

The adapter records source-pixel ID traces through the pinned upstream operation
and checks exact normalized RGB and processed K against the inference inputs.
The independent audit derives this fixed transform separately, checks the
recorded axes/K, samples each original binary mask, and computes a strict AND
with raw model validity. It also recomputes the integer-stride/depth-limit support
that actually enters fusion. It does not restore invalid model pixels or rewrite
the retained raw predictions.

| Frame | Original foreground | Mapped foreground | Foreground AND model validity | Valid fusion samples |
|---:|---:|---:|---:|---:|
| 1 | 30,310 | 5,055 | 4,448 | 282 |
| 23 | 28,815 | 4,816 | 4,193 | 265 |
| 51 | 24,339 | 4,053 | 3,444 | 214 |
| 74 | 20,807 | 3,471 | 3,077 | 188 |
| 102 | 29,310 | 4,903 | 4,280 | 254 |
| 124 | 27,227 | 4,556 | 3,970 | 244 |
| 152 | 27,382 | 4,580 | 4,165 | 257 |
| 175 | 39,672 | 6,628 | 5,919 | 368 |
| **Total** | **227,862** | **38,062** | **33,496** | **2,072** |

All views have nonempty mapped foreground, model-valid intersection and fusion
input support. Across all processed grids, mapped foreground occupies
**38,062 / 1,218,336 = 3.1241%** of pixels. The intersection retains **88.0038%**
of mapped foreground. There are 1,195,814 raw model-valid pixels overall; masks
exclude 1,162,318 of them from object support. These are two-dimensional sample
counts on specified grids, not percentages of reconstructed object surface.

The fixed stride of four samples every fourth row and column, retaining 2,084
mask-supported model-valid samples. The fixed 5 m depth limit excludes 12 samples,
all in frame 102, leaving **2,072** valid fusion inputs. Those excluded camera-Z
values range from approximately 5.0289 to 5.1551 m. No supported samples fail
finite/positive-depth checks. These are samples across views, not 2,072
deduplicated independent 3D points. Counts must not be added across these stages
as if they were independent observations. Many mesh triangles do not imply many
independent measured surface details.

## Actual fusion and mesh

The protocol uses uniform TSDF fusion, a model-declared 0.01 m voxel size,
0.03 m truncation, stride four and a 5 m maximum depth. Fusion retains **97,001
observed voxels**. Unknown space is not automatically filled.

The existing fusion bridge uses predicted camera-Z depth, predicted pinhole
intrinsics and predicted poses. The supplied SfM K is an inference prior; it does
not replace the model's output K in fusion. Learned point maps and confidence
remain in the raw prediction snapshot for inspection. This uniform TSDF path
gives supported depth samples equal weight and records `pointmap_consumed=false`.

| Mesh property | Raw mesh | Vertex-fan split mesh |
|---|---:|---:|
| Vertices | 131,336 | 131,417 |
| Triangles | 240,454 | 240,454 |
| Nonmanifold vertices | 81 | 0 |
| Nonmanifold edges | 0 | 0 |
| Boundary edges | 25,368 | 25,368 |
| Degenerate / duplicate faces | 0 / 0 | 0 / 0 |
| Inconsistently wound shared edges | 0 | 0 |
| Watertight | false | false |

The independent audit confirms exact ordered triangle-coordinate preservation
for all **240,454 triangles**. The split adds 81 indexed vertices; it changes
connectivity, not the surface coordinates. The OBJ export succeeded under the
implemented nonempty-manifold export rule. Its `usable_mesh=true` flag therefore
does not imply a closed, accurate, complete or printable mesh.

The array bounding box is approximately **1.2300 × 0.9379 × 0.7468 m** in the
model-declared coordinate system. It is not a measured physical size. No reference
surface or independently measured dimension is available for this evaluation,
so this report does not assign XYZ error, F1, completeness or scale accuracy.

## Fresh execution, exact resume and recovery

| Invocation | Full CLI wall time | Peak-process RSS | Executed stages | Reused stages |
|---|---:|---:|---|---|
| Fresh object task | 268.4613 s | 9.6001 GiB | prediction, fusion, mesh, report | None |
| Exact resume | 0.35139 s | 0.05415 GiB | None | All four |
| Missing raw mesh recovery | 38.6025 s | 0.67773 GiB | mesh, report | prediction, fusion |

The complete study orchestration took 307.7389 seconds. Fresh stage records were
198.2302 s for prediction, 30.6130 s for fusion, 38.5237 s for mesh and 0.0245 s
for report. The prediction stage includes model-runtime preparation/loading and
preprocessing as well as inference. Neither it nor the full CLI time is pure
forward latency. Model asset caches may already be populated; the prediction
arrays for this object were newly computed.

RSS comes from Linux `wait4` for each command. It is an OS high-water mark, not a
simultaneous sum over the process tree. Full CLI timings include monitor overhead
but exclude environment installation, input preparation and independent auditing.

Fresh attempts are exactly one for all four stages. Exact resume increments none.
Recovery first records/removes `raw_mesh.npz`, then increments only mesh/report
to two. Both recovery invocations use model directories that do not exist before
or after the calls. The nine recorded output artifact hashes are identical across
all three successful invocations, including the reconstructed mesh and report.
State attempt counters change as intended and are separate from those artifacts.

## Verification and its boundaries

| Check | Observed result | What it establishes |
|---|---|---|
| Development full unit suite | 1,538 passed; zero skipped | Contract, recovery and edge-case checks |
| Dedicated GitHub full unit suite | 1,538 passed; zero skipped | Exact published-source check |
| Actual pinned upstream preprocessing | 50 passed, zero skipped, in development and GitHub | Real upstream transform behavior, tested without model inference |
| Dedicated object workflow | 2/2 successful jobs | New model execution and all declared object steps ran |
| Download verification | 74 ZIP members across two artifacts | GitHub sizes/digests, safe extraction, all extracted CRCs and file hashes |
| Independent downloaded-array audit | Passed; matches cloud audit except timestamp | Input identity, fixed mapping, mask support, stage artifacts, topology and triangle coordinates |
| Offline review reproduction | Exact byte match; Node syntax and embedded arrays pass | Static artifact/data correctness |
| Actual browser review | 1/1 successful job; desktop and narrow viewports pass | Layout, Canvas controls, thumbnails, actual CJK glyphs and exact research OBJ roundtrip |
| Full existing CI | 35/35 successful jobs, CI #75 | Compatibility evidence; not a second independent analysis of all old payloads |

The original [CI #75](https://github.com/volcano-code/PrintForge3D/actions/runs/48010167097) completed all 35 jobs. Its actual merge checkout
`681523b2c6f78a54d208ae69338a4238ad371f61` has exactly the production tree.
All 44 artifact metadata entries were archived; their reported ZIP sizes sum to
4,494,957,916 bytes. Those 44 ZIP payloads were not downloaded or independently
reanalyzed as another study. The lightweight legacy Python job reports 850
passed / 175 skipped, separately from the dedicated full zero-skip suite. See
[the full-CI verification record](phase30/full_ci_validation.json) and
[artifact inventory](phase30/full_ci_artifacts.json).

The test and audit groups overlap and are not additive sample sizes. The
independent auditor uses NumPy/Pillow and did not load Torch during the offline
rerun. Its SHA-256 is
`2706e26cef741ab39966e87a794dbc75d384253aff20069eb8b4c11cd79b924f`.
It does **not** reimplement TSDF integration or independently rerun normalized
RGB preprocessing. The latter exact check belongs to the producer and real
upstream integration suite. Checksums establish integrity/input binding, not
an independent signature of a producer's assertions.

Final application/test/Phase 3.0 script lint and Git whitespace checks passed.
An additional broader `ruff check src tests scripts` exposed 197 existing style
diagnostics in three Phase 2.8 independent-audit scripts. Each affected file is
byte-identical to the Phase 2.9 evidence base; those scripts are outside the CI
lint scope and were not reformatted in this stage. The successful lint scope is
`src tests scripts/research/phase30`, not a claim that every historical research
script is lint-clean. See [the final static validation record](phase30/final_static_validation.json).

The offline review embeds the exact raw and derived arrays, eight input views
and sixteen verified RGB/overlay PNG thumbnails. It provides controls for
orbit/zoom, mesh selection, wireframe, mask display and research OBJ download.
The 25,693,127-byte HTML reproduced byte for byte; its SHA-256 is
`3a2603127288b841c6cac65553397d3762983bc662e092275d138d657eda0fca`.
It has no declared automatic external-script/resource dependency.

The final [cloud browser run](https://github.com/volcano-code/PrintForge3D/actions/runs/48015679618)
served those exact HTML bytes to preinstalled **Chrome 158.0.8127.88**, using
Playwright 1.62.0, fresh headless contexts and disabled GPU. Both **1440 by 1000**
and **390 by 844** viewports passed image decoding/mask switching, raw/split mesh
selection, wireframe, drag, wheel zoom, reset, Canvas-pixel changes and horizontal
overflow checks. Console errors, page errors, failed requests and external page
requests were zero. Two desktop OBJ downloads were independently parsed and
matched their original NPZ vertex values and face indices exactly, with zero
numeric tolerance. The research download exports selected arrays and is separate
from the pipeline's topology-gated OBJ export; neither download certifies
printability. This verifies two fixed viewport sizes in one browser version.

The first interaction run passed its automated checks, but actual screenshot
inspection exposed missing Chinese glyphs in the runner. That first result is
retained. The final run installed the official Ubuntu `fonts-noto-cjk` package
(`1:20230817+repack1-3`) and verified the six title characters with Chrome's actual
platform-font data: all six used Noto Sans CJK SC. Separate visual inspection
confirmed readable Chinese headings, controls, labels and explanatory text in
both full-page screenshots, without the earlier missing-glyph boxes. This fixed
the validation environment; the original HTML, model outputs and geometry did
not change, and no model was rerun. The earlier local browser-download HTTP 403
observation also remains in the checkpoint. See [the browser result](phase30/browser_validation.json),
[transport receipt](phase30/browser_transport.json),
[independent evidence review](phase30/browser_evidence_review.json), and
[visual review](phase30/browser_visual_review.json).

## Evidence retention and reproduction

| GitHub artifact | ID | ZIP bytes | SHA-256 |
|---|---:|---:|---|
| Dedicated unit evidence | 16143643746 | 26,979 | `b192cc9b4ef94ed61301cc63a441c6b30b7ea608bb7a051f148f7b8799a8642f` |
| Object experiment evidence | 16145535639 | 47,172,743 | `a1e1363afbe9438ad12525da96bbfbca5f23498b0f49205fc4a11ac918a2896d` |
| Final browser evidence | 16147316670 | 10,257,058 | `d75fc54b76679b7f13e1a326d8c1198384b7bae1525c937f8cdf5325629a3964` |

The object artifact expands to 73 files and 76,758,776 bytes. It contains selected
original inputs and metadata, raw predictions, masks/mappings, fusion, meshes,
state/report, all three process records, runtime/source identity, the cloud audit
and the offline review. The unit artifact contains one XML file. The object/unit
artifact metadata declares expiration on **2027-03-08 15:15:12 Asia/Shanghai**
(07:15:12 UTC); retaining a copy does not extend
the public Actions link lifetime.

The complete audit/output/transport records are indexed in
[the outcome summary](phase30/outcome_summary.json),
[the downloaded evidence receipt](phase30/download_and_audit.json),
[the independent audit](phase30/independent_audit.json), and
[the review validation record](phase30/review_validation.json).
Full-CI metadata is recorded alongside them. A final 70,246,965-byte owner-private
checkpoint retains both exact object/unit GitHub ZIPs, both exact official source
ZIPs, their license, independent checks, browser JSON records and actual OBJ
downloads, and full-CI metadata. Browser screenshots are not included in that
checkpoint; the browser transport receipt retains their byte identities.
The checkpoint's exact size and SHA-256 appear in the retention record.
The actual 25,693,127-byte review is
also retained as a separate file. Successful saves, returned byte counts, local
hashes and identity metadata were verified; see
[the retention record](phase30/binary_evidence_retention.json). Private access
identifiers are not published here, and this does not create a permanent public
mirror or extend GitHub's expiration.

To reproduce from the exact source, follow [MASKED_OBJECT_PROTOCOL.md](../MASKED_OBJECT_PROTOCOL.md).
Use new output directories, the pinned runtime and byte-identical archives. To
check the downloaded object artifact without another model invocation, run the
independent auditor against its `phase30-inputs` and `phase30-study/task` paths.
The offline replay needs NumPy and Pillow, not the model weights.

## Next research decisions

The next stage should establish an object-quality comparison before treating
this export as a finished reconstruction. The observed small foreground footprint
is a reason to investigate a **predeclared** object-region crop with correctly
transformed intrinsics and masks. It does not establish that the footprint caused
the observed mesh defects or that cropping will improve shape, poses or scale.
Wider context may matter to the model. Keep this full-frame
case as a regression and compare any proposed input strategy under a fixed budget.

Add independently referenced objects or measurements for surface and scale
evaluation, together with additional fixed public cases. Diagnose boundary
formation and observation support before choosing a repair method; do not use
triangle count or a visually plausible hole fill as a quality target. The
[Phase 3.1 plan](PHASE_3_1_PLAN.md) specifies the prospective comparison and
decision boundaries; no Phase 3.1 inference has been run. The present protocol,
negative quality records and experimental correction-policy status remain intact.
