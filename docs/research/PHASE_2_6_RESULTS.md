# Phase 2.6 — verified results

## Outcome

The explicit calibration and RGB geometry path improves the supplied anchor pair substantially on this fixed three-scene study. Propagation to later views remains limited: only two of six unique later-view poses were estimated, and the final baseline later-view F1 is slightly below its initial value. The full ladder is not a monotonic quality improvement and is retained as an explicit research path.

- Production source: `68814bcfd7dd9e951da153e20bf6a43c26d983f6`.
- [PR #11](https://github.com/volcano-code/PrintForge3D/pull/11), stacked on PR #10.
- [GitHub run 71](https://github.com/volcano-code/PrintForge3D/actions/runs/47287096506): **all 31 jobs passed**.
- New pinned OpenCV/geometry job: **117 tests passed**; complete development unit suite: **1,074 passed**.
- GitHub lightweight core: 748 passed, 114 optional-dependency skips; all specialized jobs also passed.
- Geometric protocol SHA-256: `792f5c0a455c31ce48aa10578a93817b42bd5314fa9c538591cd576b5dc677ad`.
- Python package SHA-256: `0a8d9ee56150dbf64226c4d621cfb6ce52a288fcda46a1db0aeebdfd7c888ee0`.

The first CI attempt exposed a metadata validation that imported optional NumPy too early in four lightweight tests. The follow-up commit moved identity validation before the import. The algorithms, thresholds and tests were not changed.

## Fixed evaluation scope

Three public captured scenes, four RGB inputs per scene, two source families and six fixed stages give 36 derived cases and 72 primary/secondary comparisons. `baseline` starts from known-K raw output with the Phase 2.5 single-baseline scaling already applied; `native_metric` starts from the native metric-pose output with no additional global scaling. Every stage and scene is retained.

Primary means frames 0/1. Secondary means frames 2/3 with original camera 0 as origin. Later RGB images participate in the model and geometry solver, so they are not unseen images. All numbers below use this run and its frozen common pixel domain; Phase 2.5 headline numbers use a different comparison domain.

The first-pair poses and distance are reference-derived simulated external measurements at RGB timestamps. Sensor depth/XYZ and later reference poses are evaluation-only. There is no reference depth fit, ICP or oracle alignment. Training overlap is unknown.

## Macro results

Equal arithmetic means across the three scenes. XYZ is mean corresponding camera-point Euclidean error, not RMSE. F1 uses exact sampled visible-point nearest neighbours at 5 cm; it is not mesh accuracy or full-object recall.

| Scope | Family | Initial XYZ (cm) | Final XYZ (cm) | Initial F1 | Final F1 |
|---|---|---:|---:|---:|---:|
| Frames 0/1 | baseline | 17.1101 | 7.3818 | 52.5163% | 79.6917% |
| Frames 0/1 | native_metric | 15.7476 | 6.7988 | 21.9127% | 77.7295% |
| Frames 2/3 | baseline | 20.4963 | 19.9575 | 52.4286% | 52.0271% |
| Frames 2/3 | native_metric | 21.1837 | 13.0473 | 22.4245% | 52.3485% |

Anchor XYZ improves by 56.86% / 56.83% for baseline / native metric. Later-view baseline XYZ improves only 2.63%, with F1 declining 0.4015 percentage points. Native later-view XYZ improves 38.41% and F1 gains 29.9240 points, but its final F1 remains slightly below the initial baseline F1. These results do not identify a universal winner.

### All six stages — frames 0/1

| Stage | Baseline XYZ (cm) | Baseline F1 | Native XYZ (cm) | Native F1 |
|---|---:|---:|---:|---:|
| learned | 17.1101 | 52.5163% | 15.7476 | 21.9127% |
| pinhole_output_k | 17.0937 | 52.0461% | 15.7282 | 21.8918% |
| pinhole_input_k | 15.8573 | 54.8110% | 14.2801 | 31.2723% |
| hard_pair | 15.8573 | 54.8391% | 14.2801 | 35.9884% |
| sparse_pose | 15.8573 | 54.8391% | 14.2801 | 35.9884% |
| sparse_depth | 7.3818 | 79.6917% | 6.7988 | 77.7295% |

### All six stages — frames 2/3

| Stage | Baseline XYZ (cm) | Baseline F1 | Native XYZ (cm) | Native F1 |
|---|---:|---:|---:|---:|
| learned | 20.4963 | 52.4286% | 21.1837 | 22.4245% |
| pinhole_output_k | 20.4803 | 52.2615% | 21.2054 | 22.6566% |
| pinhole_input_k | 19.7656 | 53.1223% | 19.9745 | 24.1874% |
| hard_pair | 19.7656 | 53.1223% | 19.9745 | 24.1874% |
| sparse_pose | 19.7656 | 52.6941% | 19.9745 | 22.2743% |
| sparse_depth | 19.9575 | 52.0271% | 13.0473 | 52.3485% |

## Every scene — initial to final

| Scene / family | Anchor XYZ (cm) | Anchor F1 | Later XYZ (cm) | Later F1 |
|---|---:|---:|---:|---:|
| cabinet / baseline | 11.4076 → 10.5762 | 76.9620% → 75.3296% | 17.7591 → 17.5367 | 73.2412% → 65.9820% |
| cabinet / native_metric | 8.1538 → 6.7229 | 59.9579% → 82.4737% | 13.6038 → 12.2396 | 50.2566% → 53.0407% |
| structure_texture_far / baseline | 8.0559 → 6.9253 | 80.5870% → 81.3206% | 6.3750 → 5.0624 | 84.0446% → 90.0994% |
| structure_texture_far / native_metric | 21.0065 → 7.5768 | 1.5680% → 81.0057% | 26.8139 → 4.7570 | 6.4591% → 90.6864% |
| nostructure_texture_far / baseline | 31.8667 → 4.6440 | 0.0000% → 82.4249% | 37.3547 → 37.2732 | 0.0000% → 0.0000% |
| nostructure_texture_far / native_metric | 18.0826 → 6.0967 | 4.2122% → 69.7090% | 23.1333 → 22.1452 | 10.5579% → 13.3185% |

## What the stages reveal

Changing predicted K to supplied processed K reduces macro transverse RMS from about 3.6–4.6 cm to 3.4–3.9 mm while preserving depth. The remaining transverse residual includes the difference between processed pinhole rays and nearest original sensor samples. Learned-to-output-K pinhole is a small effect on the headline metrics; supplied calibration makes the larger ray change.

Hard-pair and sparse-pose operations preserve depth MAE exactly. Across all scenes/domains, the largest camera-local XYZ mean change in these pose-only steps is 7.45e-8 m, from retained float32 rotation arithmetic. The nearly zero anchor pose error after enforcing the supplied pair is primarily construction, with small RGB/depth timestamp differences retained; it is not independent quality acceptance.

### Pose accuracy is not a dense-quality acceptance rule

For the structured scene, native metric frames 2/3 have hard-pair → sparse-pose translation error 0.162441 → 0.014452 m and rotation error 1.467275 → 0.589812 degrees. Yet F1 falls 6.2031% → 0.4636% and RMS of the later-view points in camera-0 coordinates grows 0.277508 → 0.296317 m. Local-shape MSE stays about 0.0925753 m², while signed cross energy loses cancellation: −0.0454160 → −0.00561634 m². Total MSE rises 0.0770109 → 0.0878036 m². After sparse depth calibration, XYZ reaches 0.047570 m and F1 reaches 90.6864%. Component RMS values are not additive and diagonal energies are not causal percentages.

### Sparse depth calibration also has a measured regression

For the structured baseline, sparse-pose → sparse-depth worsens anchor XYZ 0.058630 → 0.069253 m and F1 89.1879% → 81.3206%. Later-view XYZ worsens 0.044869 → 0.050624 m and F1 92.1004% → 90.0994%. The earlier input-K later-view F1 was 93.3851%. Support count and spatial coverage therefore do not guarantee a better dense result. Masks, samples and all losing stages are unchanged and retained.

## Actual RGB coverage and fallbacks

| Scene | Anchor landmarks | Later-view candidates 2 / 3 | Final PnP inliers 2 / 3 | Depth supports 0 / 1 / 2 / 3, per family |
|---|---:|---:|---:|---|
| cabinet | 1 | 0 / 0 | unavailable / unavailable | 0 / 1 / 0 / 0 |
| structure_texture_far | 229 | 143 / 89 | 119 / 64 | 229 / 229 / 117 / 63 |
| nostructure_texture_far | 59 | 6 / 2 | unavailable / unavailable | 59 / 59 / 0 / 0 |

Only 2/6 unique later-view poses were estimated; four fallbacks were explicit `insufficient_landmark_matches`. The planar scene was not rejected by a planarity gate: its later candidates simply did not reach the fixed 12-match minimum. The same two successful poses are reused in both families.

Of 24 family-view calibration records, 12 are calibrated, 8 retain depth because sparse pose is unavailable, and 4 retain depth because support is insufficient. No view fails the coverage rule. The 12 calibrations correspond to six unique RGB views used by two families, not twelve independent geometric inputs.

The planar baseline illustrates the propagation limit: anchor XYZ/F1 becomes 0.046440 m / 82.4249%, while later views remain 0.372732 m / 0% F1. Cabinet has no sparse depth correction in any view. All these failures stay in the macro means.

## Independent verification

The three standalone auditors in `scripts/research/phase26/` import no `printforge` production helpers. They are archived with this evidence record after auditing the exact production source and original run above; this evidence commit is not a new model or experiment version. Run each with `--root <extracted geometric-summary directory> --output <audit.json>`. The derived auditor also accepts the expected source commit and run ID.

- Derived geometry: **72,015 checks**, 6 original sources, 36 batches, 144 views, 78 byte-hashed files. Maximum depth / pointmap discrepancy: 3.55e-15 / 5.33e-15 m; K, poses, confidence and masks match exactly.
- Sparse geometry: **500 checks / 91 categories**, 12 regenerated feature sets, 396 mutual anchor matches and 289 retained landmarks. NumPy-SVD triangulation differs by at most 8.62e-14 m. Feature pixels/IDs match exactly. SIFT and seeded PnP/LM corroboration use the same pinned OpenCV implementation; independent matching, interpolation and geometric checks are separately identified.
- Metrics: all 72 comparisons, 216 surface threshold groups, 1,728 point threshold groups, 144 per-view + 72 pooled residual groups and all 128 scene/macro contrasts verified. Independent SciPy exact nearest-neighbour distances differ by at most 1.14e-15 m. Maximum residual energy discrepancy is 1.39e-13 m²; independent worst anchor energy closure is 2.22e-16 m².
- No real-artifact verifier needed schema corrections or relaxed numerical thresholds.

Actual audit environments: derived/sparse NumPy 2.2.6; sparse OpenCV headless 4.10.0.84 and Pillow 12.2.0; metrics NumPy 2.3.5 and SciPy 1.17.0. Detailed check counts, tolerances, script/report hashes and source bindings are retained in [audit_summary.json](phase26/audit_summary.json).

Auditors: [derived geometry](../../scripts/research/phase26/verify_derived_geometry.py), [sparse RGB geometry](../../scripts/research/phase26/verify_sparse_geometry.py), [metrics](../../scripts/research/phase26/verify_geometric_metrics.py).

## Mesh and resource outcomes

All 12 raw fusion outputs have non-manifold vertices and are retained as diagnostic mesh JSON. Their 12 vertex-fan derivatives are exported as OBJ. Independent parsing confirms all 718,722 ordered triangle coordinates are preserved exactly and boundary-edge counts remain unchanged. All raw and derived meshes are open, with 1,028–6,434 boundary edges per mesh. No mesh accuracy reference, hole filling, full-surface or printability certification is implied.

The geometry CLI completed in **505.714 seconds** with **1.885 GiB peak RSS** on GitHub CPU. Actual RGB sparse processing took 0.247 / 0.330 / 0.275 seconds for cabinet / structured / planar scenes; twelve fusions totalled 177.367 seconds. The six inherited four-view source inferences took 38.116–82.311 seconds each and used about 9.59 GiB peak RSS. The new geometry job performs no foundation-model inference. User-local hardware was not used.

## Complete artifact and transport

- [Original geometric artifact](https://github.com/volcano-code/PrintForge3D/actions/runs/47287096506/artifacts/15819403188): 1,024,071,349 bytes; ZIP SHA-256 `9219598f6f5dc8576bd7ef15e051f59955b83983bdc19108e46e654a05d39668`.
- [Read-only export run](https://github.com/volcano-code/PrintForge3D/actions/runs/47291608355) verified the original run/archive and split it into four parts to meet the download connector's 512 MiB per-artifact limit. Reassembly verified every part and the complete original SHA-256 again. Experimental bytes were unchanged.
- The artifact contains JSON/CSV/Markdown results, original selected RGB and pose records, six retained source prediction/reference bundle pairs, all 36 derived bundles, sparse evidence, mesh diagnostics/OBJ files and test/runtime records.
- GitHub validation also checked the complete 24-condition source inventory and all 48 source prediction/reference NPZ bundles, including unused controls.
- GitHub artifacts retain a 30-day lifetime; this text, audit summary and standalone auditors preserve the conclusions and reproduction path.

## Next research priority

Improve cross-view track coverage and explicit acceptance of a proposed correction. A useful next protocol should test how to reach later cameras when first-pair landmarks are scarce, and how to reject a supported sparse scale update that worsens dense geometry without consulting evaluation depth. Keep input budgets, fallback coverage and every losing arm explicit. The present results do not justify making the complete ladder an unconditional default.
