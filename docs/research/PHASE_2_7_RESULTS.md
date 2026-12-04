# Phase 2.7 results — cross-view tracks and heldout RGB acceptance

## Outcome

Phase 2.7 is implemented and its complete GitHub cloud experiment has finished. **The new method is not supported as a universal improvement or a default replacement.** It adds auditable cross-view tracks, disjoint landmark fitting/validation and exact per-view fallback, but does not increase later-view pose coverage. Its RGB acceptance rule both accepts dense degradation and rejects a useful dense correction.

The decisive observations are:

- Triangulated landmarks increase only from **289 to 291** across three scenes; later-view pose availability stays **2 of 6 unique RGB views**.
- There are **24 family/view decisions: 9 accepted and 15 retained source**. Twelve candidates actually differ from the source. Of these, seven accepted candidates improve dense camera RMSE, two accepted candidates worsen it, two harmful candidates are rejected, and one useful candidate is rejected. This is descriptive classification of these fixed cases, not an estimate of general classifier accuracy.
- Against the unchanged Phase 2.6 algorithm replayed in the **same run**, guarded native-metric later-view macro mean XYZ worsens from **13.04724 to 16.10847 cm**, and observed F1 at 5 cm falls from **52.34570% to 42.78921%**.
- All **32 CI jobs** succeeded on the first run attempt. Independent transport, geometry/acceptance, RGB/PnP replay, dense-metric and mesh audits passed. These establish integrity and reproducibility; they do not turn the negative geometric results into a success.

Production remains an experimental CLI path. No default model path or physical-scale certification was promoted. The production head was not changed after observing the real-scene results, and no merge into `main` was performed.

## Review and immutable identities

| Item | Evidence |
|---|---|
| Production change | [PR #12](https://github.com/volcano-code/PrintForge3D/pull/12), stacked on `research/cloud-first-phase2-6` |
| Production source | [`dfa3a705c2245ee8fb7c6617d3592abe3465b557`](https://github.com/volcano-code/PrintForge3D/commit/dfa3a705c2245ee8fb7c6617d3592abe3465b557) |
| Production parent | `68814bcfd7dd9e951da153e20bf6a43c26d983f6` |
| GitHub evaluation | [CI run 72 / 47318325263](https://github.com/volcano-code/PrintForge3D/actions/runs/47318325263), attempt 1, 32/32 success |
| PR merge checkout used by CI | `616b39eba97dbbee52f64ff619ddf23cb3014d25` |
| Python package SHA-256 | `76ee37c57c4774acc31a5451529ca293566b9e23e63e8adbc7ef0f53d4f16bdb` |
| Protocol | `mapanything-track-validation-v1` |
| Canonical protocol SHA-256 | `1b0e0e3f934c0c4ccf415626ac3d7df2fee6b5dc66f1257dba25551b59cc45aa` |
| Preserved Phase 2.6 protocol SHA-256 | `792f5c0a455c31ce48aa10578a93817b42bd5314fa9c538591cd576b5dc677ad` |
| Auditors archived before inspecting real artifacts | [`0774ff1216e3b0cb7628235df9344d0217d3dbf7`](https://github.com/volcano-code/PrintForge3D/commit/0774ff1216e3b0cb7628235df9344d0217d3dbf7) on `research/cloud-first-phase2-7-evidence` |
| Full experiment report SHA-256 | `98179a6303fd84db2cf32025bb37af7481db8972b13025ebc5c5121e082f99fa` (46,883,546 bytes) |

The frozen [protocol](../TRACK_VALIDATION_PROTOCOL.md), [machine-readable snapshot](phase27/frozen_protocol.json), [auditor freeze](phase27/auditor_freeze.json) and [final audit summary](phase27/audit_summary.json) retain the decision rules and provenance. This result document and its audit summary are evidence-branch additions, not a new production experiment. The GitHub run started on 2026-12-04 at 18:41:46 and finished at 19:12:35, Asia/Shanghai (UTC+8).

## What changed and what was evaluated

The previous direct anchor-to-image approach recovered only two later-view poses and sometimes made already good depth worse. This stage adds a complete graph of reciprocal SIFT matches over all six image pairs. Components with conflicting keypoints from the same view are rejected as a whole. A consistent component containing both anchors may connect through another image, but its 3D point is still triangulated only from the two anchor pixels, original intrinsics and supplied first-pair poses.

Each retained anchor track receives a deterministic hash assignment to fitting or validation before pose/depth fitting. Later-view PnP uses fitting tracks only. A depth candidate fits one median-log scalar per view, and the acceptance rule compares the joint pose/depth proposal to that view's `hard_pair` source. Rejection returns an exact independent copy of the source arrays. Validation tracks never become fitting tracks, and no validation-driven refit occurs.

The frozen gate requires sufficient fitting and validation support/coverage, at least 10% improvement in both mean and median heldout world-point distance, a numerical absolute improvement of at least 1e-6 m, non-increasing world-distance p90, positive candidate depth for every heldout pose landmark, and heldout reprojection p90 at most 2 px and no worse than the source when applicable. World-point validation uses a source-defined valid-depth footprint; pose validation uses **all** heldout observations without candidate-dependent trimming. The 1e-6 m rule is a numerical deadband, not a sensor-noise estimate.

The unchanged and new stages are `learned`, `hard_pair`, `sparse_pose`, `sparse_depth`, `track_pose`, `track_depth_candidate` and `track_guarded`, each for baseline-scaled `known_k_518_4v` and native `pose_metric_518_4v` families. There are 14 scenarios per scene, 42 derived cases, 84 separate anchor/later comparisons and 184 scene/macro contrasts. The new CPU job validates all 24 same-run source conditions and 48 original prediction/reference bundles, including controls it does not use for correction. It performs no additional foundation-model inference.

The old direct control fits all available pose supports, whereas new PnP fits its assigned partition. New depth fitting also uses all valid observations in the fit partition, including those outside the final PnP inlier set; the old method uses its final inliers. Consequently, old/new contrasts combine graph, partition and fitting-support changes. They do not isolate a pure graph effect.

## Coverage: propagation remains limited

| Scene | Old → new landmarks | Fit / validation landmarks | Graph nodes / edges | Components / conflicting components | Available later poses |
|---|---:|---:|---:|---:|---:|
| `cabinet` | 1 → 1 | 1 / 0 | 39 / 25 | 16 / 0 | 0/2 |
| `structure_texture_far` | 229 → 230 | 150 / 80 | 1,906 / 1,487 | 745 / 6 | 2/2 |
| `nostructure_texture_far` | 59 → 60 | 40 / 20 | 729 / 450 | 320 / 0 | 0/2 |

The structured scene retains 225 old landmarks, loses four, and gains five transitive landmarks. The plane scene retains all 59 old landmarks and gains one. Thus six additions and four losses yield only two net additions. This is not a monotonic expansion of the old landmark set.

| Scene / later view | All observations | Fit candidates | Heldout observations | Final fit PnP inliers | Result |
|---|---:|---:|---:|---:|---|
| cabinet / 2 | 1 | 1 | 0 | 0 | unavailable |
| cabinet / 3 | 0 | 0 | 0 | 0 | unavailable |
| structured / 2 | 135 | 88 | 47 | 76 | estimated |
| structured / 3 | 95 | 55 | 40 | 37 | estimated |
| plane / 2 | 6 | 4 | 2 | 0 | unavailable |
| plane / 3 | 2 | 2 | 0 | 0 | unavailable |

Availability counts unique RGB views. Both model families reuse the same graph and proposed poses; counting each family would duplicate this evidence. The four unavailable views remain visible as failures and retain their labelled source poses.

## Dense outcome against the same-run old control

All macro values below give each of the three scenes equal weight. Mean camera XYZ is corresponding-pixel camera-coordinate Euclidean error on the fixed source-common domain; it is **not RMSE**. Observed F1 uses exact nearest-neighbour distances between sampled visible points at a 5 cm threshold; it is **not mesh F1 or closed-surface accuracy**. Camera-0 RMSE is the separately reported residual in the original first-camera frame. Source-common pixel identities, masks and sensor-only recall support stay fixed across stages.

| Scope | Family | Mean camera XYZ: old → guarded (cm) ↓ | F1 @ 5 cm: old → guarded (%) ↑ |
|---|---|---:|---:|
| Anchors 0/1 | baseline | 7.38186 → 7.45610 | 79.69173 → 79.23137 |
| Anchors 0/1 | native_metric | 6.79880 → 6.77198 | 77.72947 → 79.78081 |
| Later views 2/3 | baseline | 19.95745 → 19.76559 | 52.02430 → 53.12529 |
| Later views 2/3 | native_metric | 13.04724 → 16.10847 | 52.34570 → 42.78921 |

The baseline later-view guarded result is exactly its `hard_pair` fallback across all scenes: its relative improvement over `sparse_depth` comes from avoiding harmful corrections, not from obtaining more poses. The native later-view regression is substantial. Native anchor F1 improves by 2.05134 percentage points while its camera-0 RMSE slightly worsens (12.11004 → 12.14486 cm); one favorable metric is not a general win.

### Full anchor macro results, views 0/1

| Family | Stage | Mean camera XYZ (cm) ↓ | Observed F1 @ 5 cm (%) ↑ | Depth MAE (cm) ↓ | Camera-0 RMSE (cm) ↓ |
|---|---|---:|---:|---:|---:|
| baseline | `learned` | 17.11011 | 52.51633 | 14.55266 | 23.28409 |
| baseline | `hard_pair` | 15.85731 | 54.83915 | 14.55266 | 21.71537 |
| baseline | `sparse_pose` | 15.85731 | 54.83915 | 14.55266 | 21.71537 |
| baseline | `sparse_depth` | 7.38186 | 79.69173 | 6.65449 | 13.64033 |
| baseline | `track_pose` | 15.85731 | 54.83915 | 14.55266 | 21.71537 |
| baseline | `track_depth_candidate` | 7.45610 | 79.23137 | 6.72511 | 13.74649 |
| baseline | `track_guarded` | 7.45610 | 79.23137 | 6.72511 | 13.74649 |
| native_metric | `learned` | 15.74771 | 21.91267 | 13.12006 | 21.12768 |
| native_metric | `hard_pair` | 14.28014 | 35.98838 | 13.12006 | 19.40211 |
| native_metric | `sparse_pose` | 14.28014 | 35.98838 | 13.12006 | 19.40211 |
| native_metric | `sparse_depth` | 6.79880 | 77.72947 | 6.14952 | 12.11004 |
| native_metric | `track_pose` | 14.28014 | 35.98838 | 13.12006 | 19.40211 |
| native_metric | `track_depth_candidate` | 6.77198 | 79.78081 | 6.12902 | 12.14486 |
| native_metric | `track_guarded` | 6.77198 | 79.78081 | 6.12902 | 12.14486 |

### Full later-view macro results, views 2/3

| Family | Stage | Mean camera XYZ (cm) ↓ | Observed F1 @ 5 cm (%) ↑ | Depth MAE (cm) ↓ | Camera-0 RMSE (cm) ↓ |
|---|---|---:|---:|---:|---:|
| baseline | `learned` | 20.49625 | 52.42860 | 18.10477 | 31.77584 |
| baseline | `hard_pair` | 19.76559 | 53.12529 | 18.10477 | 31.34458 |
| baseline | `sparse_pose` | 19.76559 | 52.69412 | 18.10477 | 31.41105 |
| baseline | `sparse_depth` | 19.95745 | 52.02430 | 18.27699 | 31.56703 |
| baseline | `track_pose` | 19.76559 | 52.60816 | 18.10477 | 31.42359 |
| baseline | `track_depth_candidate` | 19.93320 | 51.53637 | 18.25464 | 31.62310 |
| baseline | `track_guarded` | 19.76559 | 53.12529 | 18.10477 | 31.34458 |
| native_metric | `learned` | 21.18371 | 22.42451 | 18.39217 | 26.17131 |
| native_metric | `hard_pair` | 19.97456 | 24.18743 | 18.39217 | 25.72687 |
| native_metric | `sparse_pose` | 19.97456 | 22.27425 | 18.39217 | 26.35382 |
| native_metric | `sparse_depth` | 13.04724 | 52.34570 | 11.93230 | 20.34176 |
| native_metric | `track_pose` | 19.97456 | 22.26953 | 18.39217 | 26.40599 |
| native_metric | `track_depth_candidate` | 12.96421 | 52.00411 | 11.85317 | 20.34852 |
| native_metric | `track_guarded` | 16.10847 | 42.78921 | 14.79669 | 23.38007 |

The report field for later views is named `unconditioned_views`. This only means they did not receive supplied external poses: their RGB images participate in matching and prediction. They are not unseen images or training-disjoint evaluation scenes.

### Per-scene comparisons

Each cell is **mean camera XYZ in cm / observed F1 at 5 cm in percent**. These rows expose the scene concentration that a macro average can hide.

| Scene | Scope | Family | Old sparse depth | Track candidate | Track guarded |
|---|---|---|---:|---:|---:|
| cabinet | 0/1 | baseline | 10.5762 / 75.3296 | 10.5762 / 75.3296 | 10.5762 / 75.3296 |
| cabinet | 0/1 | native_metric | 6.7229 / 82.4737 | 6.7229 / 82.4737 | 6.7229 / 82.4737 |
| cabinet | 2/3 | baseline | 17.5368 / 65.9820 | 17.5368 / 65.9820 | 17.5368 / 65.9820 |
| cabinet | 2/3 | native_metric | 12.2396 / 53.0407 | 12.2396 / 53.0407 | 12.2396 / 53.0407 |
| structure_texture_far | 0/1 | baseline | 6.9254 / 81.3206 | 7.1628 / 78.4916 | 7.1628 / 78.4916 |
| structure_texture_far | 0/1 | native_metric | 7.5767 / 81.0057 | 7.6818 / 80.3259 | 7.6818 / 80.3259 |
| structure_texture_far | 2/3 | baseline | 5.0623 / 90.0909 | 4.9896 / 88.6272 | 4.4867 / 93.3939 |
| structure_texture_far | 2/3 | native_metric | 4.7570 / 90.6779 | 4.5079 / 89.6532 | 13.9407 / 62.0084 |
| nostructure_texture_far | 0/1 | baseline | 4.6440 / 82.4249 | 4.6293 / 83.8729 | 4.6293 / 83.8729 |
| nostructure_texture_far | 0/1 | native_metric | 6.0967 / 69.7090 | 5.9112 / 76.5428 | 5.9112 / 76.5428 |
| nostructure_texture_far | 2/3 | baseline | 37.2733 / 0.0000 | 37.2733 / 0.0000 | 37.2733 / 0.0000 |
| nostructure_texture_far | 2/3 | native_metric | 22.1452 / 13.3185 | 22.1452 / 13.3185 | 22.1452 / 13.3185 |

Cabinet has no accepted correction. The plane's useful anchor changes do not propagate to its later views; baseline later-view F1 there remains zero at this threshold. The structured scene supplies all recovered later poses and the important acceptance counterexamples.

## Acceptance decisions and counterexamples

There are 12 calibrated non-identity candidates. Nine are accepted. The three calibrated rejections are structured baseline views 2/3 and structured native view 3. Another 12 candidates remain unchanged because of unavailable pose (eight family/view records) or insufficient fitting support (four). The total of 15 retained-source decisions must not be interpreted as 15 rejected meaningful corrections.

| Scene | Family | View | Fit-depth support | Validation-depth support | Proposed scalar | Selected |
|---|---|---:|---:|---:|---:|---|
| cabinet | baseline | 0 | 0 | 0 | 1.000000000 | hard_pair source |
| cabinet | baseline | 1 | 1 | 0 | 1.000000000 | hard_pair source |
| cabinet | baseline | 2 | 0 | 0 | 1.000000000 | hard_pair source |
| cabinet | baseline | 3 | 0 | 0 | 1.000000000 | hard_pair source |
| cabinet | native_metric | 0 | 0 | 0 | 1.000000000 | hard_pair source |
| cabinet | native_metric | 1 | 1 | 0 | 1.000000000 | hard_pair source |
| cabinet | native_metric | 2 | 0 | 0 | 1.000000000 | hard_pair source |
| cabinet | native_metric | 3 | 0 | 0 | 1.000000000 | hard_pair source |
| structure_texture_far | baseline | 0 | 150 | 80 | 1.017006121 | candidate |
| structure_texture_far | baseline | 1 | 150 | 80 | 1.029324062 | candidate |
| structure_texture_far | baseline | 2 | 87 | 46 | 1.008132481 | hard_pair source |
| structure_texture_far | baseline | 3 | 54 | 39 | 1.012540023 | hard_pair source |
| structure_texture_far | native_metric | 0 | 150 | 80 | 0.954225727 | candidate |
| structure_texture_far | native_metric | 1 | 150 | 80 | 0.954242615 | candidate |
| structure_texture_far | native_metric | 2 | 87 | 46 | 0.904743087 | candidate |
| structure_texture_far | native_metric | 3 | 54 | 39 | 0.923795623 | hard_pair source |
| nostructure_texture_far | baseline | 0 | 40 | 20 | 1.128736764 | candidate |
| nostructure_texture_far | baseline | 1 | 40 | 20 | 1.136047789 | candidate |
| nostructure_texture_far | baseline | 2 | 0 | 2 | 1.000000000 | hard_pair source |
| nostructure_texture_far | baseline | 3 | 0 | 0 | 1.000000000 | hard_pair source |
| nostructure_texture_far | native_metric | 0 | 40 | 20 | 0.919073383 | candidate |
| nostructure_texture_far | native_metric | 1 | 40 | 20 | 0.954457990 | candidate |
| nostructure_texture_far | native_metric | 2 | 0 | 2 | 1.000000000 | hard_pair source |
| nostructure_texture_far | native_metric | 3 | 0 | 0 | 1.000000000 | hard_pair source |

Fit-depth and validation-depth support counts above can be smaller than the corresponding graph observation counts because the preselected source-depth interpolation footprint must be valid. Pose validation retains all heldout observations regardless of that footprint. Full failed conditions, support IDs, scalars and dense outcomes are retained in the source report; selected rows and summary counts are also in [audit_summary.json](phase27/audit_summary.json). Failed-condition counts overlap. Empty validation does not establish negative camera depth: its positive-depth gate is simply not satisfied.

### Two accepted corrections degrade dense accuracy

Both occur on structured baseline anchor views. Each has 150 valid fitting supports and 80 heldout supports, passes every frozen RGB gate, and is selected by the guard.

| View | Heldout world mean, source → candidate (cm) | Heldout world median (cm) | Heldout world p90 (cm) | Dense camera RMSE (cm) | Relative dense RMSE change |
|---|---:|---:|---:|---:|---:|
| 0 | 3.38940 → 1.43426 | 3.03910 → 1.30206 | 6.22715 → 2.74074 | 10.07316 → 12.11794 | +20.2993% |
| 1 | 6.06268 → 1.69133 | 6.03264 → 1.66358 | 9.05153 → 3.05765 | 14.90338 → 18.59778 | +24.7890% |

The combined anchor mean XYZ worsens from hard-pair 5.86308 to guarded 7.16281 cm, while observed F1 falls from 89.18787% to 78.49164%. Camera-0 RMSE also worsens for each view: 10.07316 → 12.11794 cm and 14.90345 → 18.59796 cm. The sparse heldout numbers are world-distance means/quantiles, not RMS measures.

These observations demonstrate a mismatch between the sampled RGB-landmark proxy and the dense evaluation domain. A random landmark partition did not remove that mismatch. Spatial sampling, shared image/anchor systematics and coupled pose/depth errors are possible contributors; this experiment does not identify a unique cause. Neither validation success nor a large sparse residual improvement certifies dense improvement.

### One rejected correction would improve dense accuracy

Structured native view 3 has 54 valid fit-depth supports, 40 heldout pose observations and 39 valid heldout depth footprints. Its scalar is 0.9237956231. **Its only failed gate is reprojection p90 = 3.156906 px, exceeding the frozen 2 px ceiling.** All 40 heldout landmarks have positive candidate camera depth.

| Heldout measure | Source | Candidate |
|---|---:|---:|
| World-distance mean | 24.3816 cm | 9.7651 cm |
| World-distance median | 16.7623 cm | 2.6041 cm |
| World-distance p90 | 21.6585 cm | 4.9907 cm |
| Reprojection p90 | 30.4006 px | 3.1569 px |

Dense camera RMSE would fall from **26.16947 to 9.46582 cm**; camera-0 RMSE would fall from **26.12959 to 9.42647 cm**. The selected output correctly follows the frozen rule and retains the worse source. In this scene the two later native views together have candidate mean XYZ/F1 of **4.50787 cm / 89.65316%**, versus guarded **13.94066 cm / 62.00844%**.

Nine of the 40 heldout reprojection residuals exceed 2 px, including two at approximately 383.854 and 218.205 px. The linear p90 interpolates residuals 3.116502 and 3.520542 px: this failure is not explained by just one outlier, or solely by the two extreme residuals. The view-3 nodes of those two extreme tracks each have only one descriptor-match edge. A component without repeated-view conflicts does not certify correct correspondences.

Dense sensor results were attached only after choosing the output. No threshold was relaxed to 3.2 px, no inconvenient heldout point was removed, and no partition or output was refitted in response to these results. This case should motivate a new, predeclared experiment on evidence reliability, not a retrospective claim that the fixed gate passed.

## Mesh diagnostics and resources

Uniform TSDF fusion compares hard-pair and guarded batches for both families in all three scenes, producing **12 cases**. Every raw mesh and every vertex-fan OBJ remains open. Boundary-edge counts range from **1,104 to 6,422**. Each raw mesh has non-manifold vertices (3–179); vertex-fan splitting reduces that count to zero while preserving the boundary edges and all **738,768 ordered triangle coordinates** across the 12 cases exactly. The total counts case instances, including identical fallback outputs.

These are topology diagnostics. Vertex-fan splitting does not close holes, validate the geometry, or establish printability. Neither physical-scale nor metric-scale verification is certified by this study. Cabinet hard-pair and guarded mesh bytes match within each family, consistent with complete fallback there.

The GitHub CPU track summary takes **643.224826 seconds** (about 10 minutes 43 seconds), including source validation, derived cases, dense evaluation, fusion and report generation. Peak process RSS is **2,207,145,984 bytes (2.05556 GiB)**. This is measured process peak memory, not a prediction for a GPU or user workstation. The RGB track-geometry pipeline itself takes 0.2494, 0.7320 and 0.5838 seconds for cabinet, structured and plane respectively; they are only a small component of the full job.

The six selected upstream source inferences take approximately 38.125–74.534 seconds each in their separate current-run jobs. The summary job reuses their artifacts, so its 643-second runtime must not be described as including fresh model inference. All development and audits ran in the cloud workspace; the full real-scene evaluation ran on GitHub. No user-local GPU or RTX 5090 D fallback was needed.

## Verification

The production change contains 16 changed files, with 3,622 additions and 20 deletions. Existing workflow triggers, permissions, environment and the original 31 expanded jobs are preserved; one new track-validation job brings the total to 32. The complete development unit suite passed 1,147 tests; the optional-dependency-minimal suite passed 761 with 135 expected skips. The GitHub track job passed its 103 focused tests, while the core Python job also passed 761 with 135 optional-dependency skips. These suites overlap and their counts must not be added.

The following audit scripts were archived before inspection of the real artifacts. They passed on their first real-artifact executions without schema fixes, rule changes, tolerance changes or production edits. They import no PrintForge helper implementation.

| Audit | Verified scope | Result |
|---|---|---|
| Transport reassembly | Five ordered parts; identical manifests; original archive size/SHA; all 162 files, sizes, SHA and ZIP CRC; report provenance | Pass, 5.433 s |
| Independent geometry, derived arrays and acceptance | 126,362 checks; 130 byte-hashed files; 42 cases / 168 views; 24 decisions; 90 exact rejected-view array checks | Pass, 13.946 s |
| RGB feature/match and PnP replay | 866 checks in 45 categories; 12 feature sets, 18 full image-pair matches, six later-pose attempts | Pass, 2.958 s |
| Independent dense metrics | 63,404 checks in 104 categories; 54,256 numeric scalars; 60 byte-hashed bundles; 84 comparisons, 252 surface groups, 2,016 point/bin groups, 168 per-view + 84 pooled residual groups, 184 contrasts and 24 acceptance outcomes | Pass, 53.984 s |
| Independent mesh topology/triangles | 12 raw meshes + 12 fan OBJs; 738,768 ordered triangles; all topology counts and fallback identities | Pass, 14.048 s |

The RGB/PnP replay shares the pinned OpenCV algorithm with production and is **corroborating replay, not an independent pose solver**. Geometry/acceptance verification independently recomputes graph identities, NumPy-SVD triangulation, fitting/application and selection from retained evidence; it does not independently rerun feature extraction/PnP. Neither of those two audits reads sensor arrays. The dense verifier intentionally reads the sensor evaluation bundles and recomputes evaluation with an independent NumPy/SciPy implementation, including exact KD-tree nearest neighbours and depth-time pose bindings.

| Quantity | Maximum independent difference |
|---|---:|
| DLT triangulated coordinates | 8.74856e-14 m |
| Derived depth / pointmaps | 3.55271e-15 m / 5.32907e-15 m |
| Derived pose and intrinsics arrays | exact |
| Acceptance mixed numerical fields | 1.24345e-13 (mixed units) |
| Replayed PnP translation / reprojection | 1.11022e-16 m / 1.09357e-13 px |
| Dense distance metrics | 5.55112e-16 m |
| Exact nearest-neighbour metrics | 8.32667e-16 m |
| Pose angles | 6.41698e-11 degrees |
| Residual energies / RMSE | 1.57e-13 m² / 4.06e-13 m |

Counts, proportions, pixel identities, masks and candidate/source selection are exact. Small original FP32 pose-rigidity deviations of about 1e-7 are properties of the retained source matrices, not independent-recomputation discrepancies. The full check-category bounds, raw audit report sizes/hashes, script hashes and retained outcomes are in [audit_summary.json](phase27/audit_summary.json).

## Artifact access and reproduction

The full ZIP_STORED evidence archive contains **162 files**, **1,352,146,890 archive bytes**, and **1,352,114,530 expanded bytes**. Its SHA-256 is:

`896203b50a2f4179983ee03770750a8f220bb0a447b4e424527900f415a8367c`

The identical per-part manifest is 35,278 bytes, SHA-256 `37274c4aff90b7ebc9b134be5eeccb8add599a0402c3d43e541bc3bfd809951a`. Review-copy `report.json` and the fully reassembled copy are byte-identical. The review ZIP is a convenient summary, not a substitute for the full evidence needed by the auditors.

| GitHub artifact | Artifact ID / download | Download ZIP bytes | Payload bytes |
|---|---|---:|---:|
| Review | [15833274094](https://github.com/volcano-code/PrintForge3D/actions/runs/47318325263/artifacts/15833274094) | 5,271,990 | summary only |
| Part 000 | [15836320100](https://github.com/volcano-code/PrintForge3D/actions/runs/47318325263/artifacts/15836320100) | 314,608,326 | 314,572,800 |
| Part 001 | [15834009376](https://github.com/volcano-code/PrintForge3D/actions/runs/47318325263/artifacts/15834009376) | 314,608,326 | 314,572,800 |
| Part 002 | [15836475091](https://github.com/volcano-code/PrintForge3D/actions/runs/47318325263/artifacts/15836475091) | 314,608,326 | 314,572,800 |
| Part 003 | [15836335159](https://github.com/volcano-code/PrintForge3D/actions/runs/47318325263/artifacts/15836335159) | 314,608,326 | 314,572,800 |
| Part 004 | [15833229126](https://github.com/volcano-code/PrintForge3D/actions/runs/47318325263/artifacts/15833229126) | 93,891,216 | 93,855,690 |

All six artifact names end with checkout `616b39eba97dbbee52f64ff619ddf23cb3014d25`. Their outer ZIP digests, per-part raw digests and offsets are retained in the audit summary. GitHub metadata gives a 30-day artifact retention, expiring on **2027-01-03 around 19:12 Asia/Shanghai**. The Git evidence branch durably retains the code, protocol, auditors and this result summary; it is not a copy of the 1.35 GB binary payload.

For a fresh audit, check out the evidence branch, download the five full parts, verify their outer ZIP hashes, and extract each `data.bin` and `manifest.json` into `artifacts/github-phase27/parts/000/extracted/` through `004/extracted/`. Use fresh output paths; the reassembler refuses to overwrite existing results. The `python` executable in the commands below must be selected for each audit: run RGB/PnP replay in the pinned NumPy 2.2.6 / OpenCV 4.10.0.84 / Pillow 12.2.0 environment, and run the independent dense verifier in the separate NumPy 2.3.5 / SciPy 1.17.0 environment described below.

```bash
python scripts/research/phase27/reassemble_artifact.py

python scripts/research/phase27/verify_track_artifact.py \
  --root artifacts/github-phase27/track-summary \
  --output artifacts/phase27-review/independent_track_verification.json \
  --expected-source-commit dfa3a705c2245ee8fb7c6617d3592abe3465b557 \
  --expected-run-id 47318325263

python scripts/research/phase27/verify_track_replay.py \
  --root artifacts/github-phase27/track-summary \
  --output artifacts/phase27-review/track_rgb_replay.json \
  --expected-source-commit dfa3a705c2245ee8fb7c6617d3592abe3465b557 \
  --expected-run-id 47318325263 \
  --expected-protocol-sha256 1b0e0e3f934c0c4ccf415626ac3d7df2fee6b5dc66f1257dba25551b59cc45aa

python scripts/research/phase27/verify_track_metrics.py \
  --root artifacts/github-phase27/track-summary \
  --output artifacts/phase27-review/independent_track_metrics.json \
  --expected-source-commit dfa3a705c2245ee8fb7c6617d3592abe3465b557 \
  --expected-checkout-commit 616b39eba97dbbee52f64ff619ddf23cb3014d25 \
  --expected-run-id 47318325263 \
  --expected-package-sha256 76ee37c57c4774acc31a5451529ca293566b9e23e63e8adbc7ef0f53d4f16bdb \
  --expected-protocol-sha256 1b0e0e3f934c0c4ccf415626ac3d7df2fee6b5dc66f1257dba25551b59cc45aa

python scripts/research/phase27/verify_track_meshes.py \
  --root artifacts/github-phase27/track-summary \
  --output artifacts/phase27-review/independent_mesh_verification.json \
  --expected-source-commit dfa3a705c2245ee8fb7c6617d3592abe3465b557 \
  --expected-run-id 47318325263
```

The archived transport script retains a path assumption from its original location in the optional `--self-test` branch; after archival relocation that branch does not locate the packager correctly. The standard reassembly entry point shown above is unaffected and is the one used for the successful full-artifact audit. The frozen historical script is retained without rewriting that audit record.

The feature/PnP replay environment uses Python 3.12.16, NumPy 2.2.6, OpenCV-headless 4.10.0.84 and Pillow 12.2.0. The independent dense-metric run uses NumPy 2.3.5 and SciPy 1.17.0. Mesh and algebraic audits use NumPy. Runtime metadata and per-check tolerances are retained with the audit records. Timing/path fields can differ on replay; an entire regenerated audit JSON need not have the original SHA, while its bound source identities and recomputed values must pass the stated checks.

## Limits and next research priority

This experiment uses three fixed public RGB-D scenes and four selected images per scene. First-pair poses and baseline length are **reference-derived simulated external inputs at RGB timestamps**. Dense sensor depth/XYZ and later reference poses are evaluator-only. There is no ICP, sensor-depth scale fitting, later reference-pose correction or post-evaluation choice of the best candidate. These are not results from independent measured external poses, pure unconditioned RGB, physical printing, unseen images, or a statistically broad scene sample.

The heldout split separates landmarks used for fitting and acceptance. It cannot establish independent anchor-pose uncertainty, remove shared image errors, or make textured sparse points representative of the entire dense surface. Small anchor residuals partly reflect supplied anchor constraints and should not be advertised as independent pose recovery. The complete failures and counterexamples remain part of the retained evidence.

The next priority is **reliability and representativeness of geometric evidence**, together with actual correspondence coverage. A subsequent protocol should predeclare spatially blocked validation, image-only repeat/cycle consistency and triangulation-uncertainty diagnostics, and examine whether correction should be restricted to supported regions. It should retain these three scenes as regressions and add previously fixed public scenes for external evaluation. Candidate generation, RGB acceptance and post-hoc dense outcomes should remain separate records. A new threshold or matcher must be frozen before that new evaluation; simply loosening this run's 2 px gate would not address the observed false accepts or limited coverage.
