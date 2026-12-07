# Phase 2.9 — pose/depth correction diagnostics

This is a post-hoc diagnosis of all 40 retained Phase 2.8 family/view candidates.
It changes no candidate, threshold, acceptance decision, model default or training.
The historical outcomes were known; this is not new blind generalization evidence.

Protocol SHA-256: `51faf503dd8bcb97a87fc2db9d39abe94cc5e62c75bbc3a6467443ebadb55270`.
Independent source/joint RMSE maximum difference from the retained report: **2.22045e-16 m**.

## Findings from this fixed inventory

All 40 family/view rows were retained: **18 candidates change the source and 22 remain identical**. The source and joint reconstructions reproduce the original Phase 2.8 camera/anchor RMSE, and every domain count/hash agrees. These checks establish the identity of the diagnostic inputs; they are not additional evidence of geometric quality.

The two structured-scene baseline anchor failures are depth/local-shape changes: their poses do not change at all. Anchor RMSE increases from **10.07316 to 12.11793 cm** for view 0 and **14.90375 to 18.59835 cm** for view 1. They cannot be attributed to a new pose in this four-way comparison.

Pose and local-shape changes can interact substantially. For structured native view 2, anchor RMSE is **29.25316 cm** at the source, **33.68747 cm** for pose only, **18.02209 cm** for depth only and **13.41975 cm** jointly. A pose replacement that looks harmful in isolation is beneficial when combined with that candidate shape. Conversely, for office native view 2 the corresponding values are **21.31374, 18.82950, 20.27391 and 19.37631 cm**: adding the candidate depth to the pose-only replacement loses part of its benefit.

The external-group native later-view macro anchor RMSE is **16.70684 cm** for source, **16.03871 cm** for pose only, **16.42306 cm** for depth only and **16.18279 cm** jointly. This is descriptive evidence from the two already-known external scenes, not a new validation set or permission to select the best dense-ground-truth variant in production.

These observations motivate a future, separately frozen candidate-generation experiment that keeps pose and local-shape evidence explicit. They do not justify always applying only pose, always applying only depth, choosing variants using sensor truth, or loosening the existing acceptance threshold. No such production change is made here.

## Boundary review and replay

The standalone artifact reader now rejects noncanonical relative names, parent traversal and symlink escapes **before hashing file bytes**. The prior artifact had already passed transport reassembly, so this closes an entry-point boundary without changing its data.

Candidate identity now compares the retained pose, depth **and original world pointmap**, including changes below the projective-consistency tolerance. All six retained array fields are reported separately. Full payload comparison confirms **22 entirely unchanged candidates and 18 changed candidates**.

After these two changes, **20 focused tests passed**, including four path rejection variants and a sub-tolerance pointmap-change case. The real 40-row diagnosis was rerun with the unchanged protocol. All pre-existing row values, paired domains, 30 scene summaries and 18 macro summaries were exactly equal to the preceding execution; source/joint RMSE still agrees with the Phase 2.8 report within **2.220446049250313e-16 m**. The JSON records fresh implementation and driver SHA-256 values.

## Definition and fixed domain

Source = original hard-pair shape/pose; pose-only substitutes candidate pose; depth-only substitutes the candidate's complete local camera shape; joint uses both.
All variants use the same source camera-0 origin and the same sensor camera-0 origin. No variant is independently aligned or rescaled.
The common sensor IDs, original two-family source masks and sensor depth (0, 5] m are frozen. Candidates cannot discard points. Counts and SHA-256 domain bindings match the existing Phase 2.8 comparison exactly; per-family exclusions are recorded.
Camera metrics are unchanged by pose-only replacement by construction. Anchor metrics expose how the local shape and pose interact in a common frame.

Interaction = joint MSE - pose-only MSE - depth-only MSE + source MSE, in m². Its sign is algebraic; it is neither a causal share nor an additive RMSE term.

## Equal-scene macro results

Within a scene, selected views pool the fixed pixel observations. Across scenes each scene has equal weight; macro RMSE is mean scene RMSE.

Anchor RMSE in **cm**, interaction in **m²**:

| Group | Family | Views | Source | Pose only | Depth only | Joint | Interaction |
|---|---|---|---:|---:|---:|---:|---:|
| all | baseline | anchors | 38.92226 | 38.92226 | 33.57216 | 33.57216 | 0 |
| all | baseline | later | 42.24648 | 42.35425 | 42.19525 | 42.19899 | -0.00030578526 |
| all | baseline | all_views | 41.02974 | 41.07575 | 39.79517 | 39.79667 | -0.00015271838 |
| all | native_metric | anchors | 19.29339 | 19.29339 | 15.11949 | 15.11949 | 0 |
| all | native_metric | later | 22.11887 | 22.25908 | 20.03148 | 18.68223 | -0.0054098341 |
| all | native_metric | all_views | 20.98525 | 21.07305 | 18.28143 | 17.68021 | -0.0026719718 |
| regression | baseline | anchors | 21.71540 | 21.71540 | 13.74654 | 13.74654 | 0 |
| regression | baseline | later | 31.34454 | 31.42355 | 31.64137 | 31.62307 | -0.00021654738 |
| regression | baseline | all_views | 27.13925 | 27.17536 | 25.78448 | 25.77683 | -0.00010715654 |
| regression | native_metric | anchors | 19.40218 | 19.40218 | 12.14491 | 12.14491 | 0 |
| regression | native_metric | later | 25.72688 | 26.40599 | 22.43710 | 20.34852 | -0.010068301 |
| regression | native_metric | all_views | 23.00371 | 23.35032 | 18.41857 | 17.48654 | -0.0049822086 |
| external | baseline | anchors | 64.73256 | 64.73256 | 63.31058 | 63.31058 | 0 |
| external | baseline | later | 58.59939 | 58.75030 | 58.02607 | 58.06287 | -0.00043964207 |
| external | baseline | all_views | 61.86548 | 61.92634 | 60.81120 | 60.82645 | -0.00022106115 |
| external | native_metric | anchors | 19.13019 | 19.13019 | 19.58136 | 19.58136 | 0 |
| external | native_metric | later | 16.70684 | 16.03871 | 16.42306 | 16.18279 | 0.0015778655 |
| external | native_metric | all_views | 17.95756 | 17.65713 | 18.07573 | 17.97072 | 0.00079338347 |

## Complete per-view inventory

Anchor RMSE in cm; the JSON also contains camera/anchor mean XYZ, MSE, exact paired counts/hashes, projective checks, pose changes and candidate depth factors.

| Scene | Family | View | Pairs | Source | Pose only | Depth only | Joint | Interaction m² |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cabinet | baseline | 0 | 176822 | 17.03557 | 17.03557 | 17.03557 | 17.03557 | 0 |
| cabinet | native_metric | 0 | 176822 | 10.17871 | 10.17871 | 10.17871 | 10.17871 | 0 |
| cabinet | baseline | 1 | 176754 | 22.10080 | 22.10080 | 22.10080 | 22.10080 | 0 |
| cabinet | native_metric | 1 | 176754 | 12.32932 | 12.32932 | 12.32932 | 12.32932 | 0 |
| cabinet | baseline | 2 | 176555 | 33.33028 | 33.33028 | 33.33028 | 33.33028 | 0 |
| cabinet | native_metric | 2 | 176555 | 28.42795 | 28.42795 | 28.42795 | 28.42795 | 0 |
| cabinet | baseline | 3 | 177721 | 21.40122 | 21.40122 | 21.40122 | 21.40122 | 0 |
| cabinet | native_metric | 3 | 177721 | 19.66143 | 19.66143 | 19.66143 | 19.66143 | 0 |
| structure_texture_far | baseline | 0 | 176265 | 10.07316 | 10.07316 | 12.11793 | 12.11793 | 0 |
| structure_texture_far | native_metric | 0 | 176265 | 24.69419 | 24.69419 | 15.53540 | 15.53540 | 0 |
| structure_texture_far | baseline | 1 | 176587 | 14.90375 | 14.90375 | 18.59835 | 18.59835 | 0 |
| structure_texture_far | native_metric | 1 | 176587 | 29.11723 | 29.11723 | 19.48931 | 19.48931 | 0 |
| structure_texture_far | baseline | 2 | 174540 | 12.92976 | 13.15011 | 13.61487 | 13.93045 | 0.00029461394 |
| structure_texture_far | native_metric | 2 | 174540 | 29.25316 | 33.68747 | 18.02209 | 13.41975 | -0.042380449 |
| structure_texture_far | baseline | 3 | 171105 | 8.25134 | 8.52899 | 9.49926 | 8.87505 | -0.0016128545 |
| structure_texture_far | native_metric | 3 | 171105 | 26.12965 | 25.19649 | 17.73704 | 9.42645 | -0.017784925 |
| nostructure_texture_far | baseline | 0 | 179502 | 33.10670 | 33.10670 | 5.69959 | 5.69959 | 0 |
| nostructure_texture_far | native_metric | 0 | 179502 | 25.40049 | 25.40049 | 7.43184 | 7.43184 | 0 |
| nostructure_texture_far | baseline | 1 | 180272 | 32.27627 | 32.27627 | 5.91711 | 5.91711 | 0 |
| nostructure_texture_far | native_metric | 1 | 180272 | 12.17127 | 12.17127 | 7.57572 | 7.57572 | 0 |
| nostructure_texture_far | baseline | 2 | 180209 | 48.14271 | 48.14271 | 48.14271 | 48.14271 | 0 |
| nostructure_texture_far | native_metric | 2 | 180209 | 24.07839 | 24.07839 | 24.07839 | 24.07839 | 0 |
| nostructure_texture_far | baseline | 3 | 180089 | 61.41312 | 61.41312 | 61.41312 | 61.41312 | 0 |
| nostructure_texture_far | native_metric | 3 | 180089 | 25.89518 | 25.89518 | 25.89518 | 25.89518 | 0 |
| long_office_household | baseline | 0 | 153594 | 26.98179 | 26.98179 | 24.97162 | 24.97162 | 0 |
| long_office_household | native_metric | 0 | 153594 | 23.79293 | 23.79293 | 24.90100 | 24.90100 | 0 |
| long_office_household | baseline | 1 | 154066 | 27.86530 | 27.86530 | 24.19098 | 24.19098 | 0 |
| long_office_household | native_metric | 1 | 154066 | 21.15123 | 21.15123 | 21.82491 | 21.82491 | 0 |
| long_office_household | baseline | 2 | 153099 | 22.06417 | 22.58234 | 20.05766 | 20.18847 | -0.0017870145 |
| long_office_household | native_metric | 2 | 153099 | 21.31374 | 18.82950 | 20.27391 | 19.37631 | 0.0064135549 |
| long_office_household | baseline | 3 | 158052 | 14.74378 | 14.74378 | 14.74378 | 14.74378 | 0 |
| long_office_household | native_metric | 3 | 158052 | 16.51621 | 16.51621 | 16.51621 | 16.51621 | 0 |
| nostructure_notexture_far | baseline | 0 | 180419 | 100.34100 | 100.34100 | 100.34100 | 100.34100 | 0 |
| nostructure_notexture_far | native_metric | 0 | 180419 | 17.72509 | 17.72509 | 17.72509 | 17.72509 | 0 |
| nostructure_notexture_far | baseline | 1 | 180798 | 103.70248 | 103.70248 | 103.70248 | 103.70248 | 0 |
| nostructure_notexture_far | native_metric | 1 | 180798 | 13.49746 | 13.49746 | 13.49746 | 13.49746 | 0 |
| nostructure_notexture_far | baseline | 2 | 180829 | 99.20010 | 99.20010 | 99.20010 | 99.20010 | 0 |
| nostructure_notexture_far | native_metric | 2 | 180829 | 12.35326 | 12.35326 | 12.35326 | 12.35326 | 0 |
| nostructure_notexture_far | baseline | 3 | 180781 | 97.77777 | 97.77777 | 97.77777 | 97.77777 | 0 |
| nostructure_notexture_far | native_metric | 3 | 180781 | 16.16402 | 16.16402 | 16.16402 | 16.16402 | 0 |

## Limits

The historical external scenes remain an existing fixed group, not a new blind set. First-pair geometry is reference-assisted. These room-scene observations do not establish independent physical scale, complete-object accuracy or printability.
The local-shape replacement is a diagnostic counterfactual, not a candidate selected using sensor truth. The analysis does not identify a unique causal error source.

Full machine-readable results: [correction_attribution.json](phase29/correction_attribution.json).
