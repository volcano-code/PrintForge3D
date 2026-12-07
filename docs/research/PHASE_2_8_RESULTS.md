# Phase 2.8 results — spatial acceptance and external-scene evaluation

## Verdict

The frozen spatial rule was implemented and the complete cloud experiment ran.
It does **not** justify replacing the previous/default path: the two known
structured-scene harmful acceptances remain accepted, while eight previously
accepted beneficial corrections are rejected. Two harmful external-scene
corrections are blocked, but the primary mean-XYZ/F1 summaries deteriorate or
remain unchanged. Integrity checks passing does not make this a quality gain.

This report closes the Phase 2.8 result-recording gap as part of Phase 2.8.1.
It preserves the original source, candidates, thresholds and failures. It does
not modify the Phase 2.8 production algorithm or frozen protocol.

## Immutable experiment identity

| Item | Value |
|---|---|
| Production source | `bad9c0cad0729788b60961c2f7c1fcf37133b7af` |
| CI merge checkout | `59636a0bd0d6acd28752a32c5a449c4e10fd034d` |
| Run | [CI #73 / 47330137099](https://github.com/volcano-code/PrintForge3D/actions/runs/47330137099) |
| Implementation PR | [#13](https://github.com/volcano-code/PrintForge3D/pull/13) |
| Frozen protocol SHA-256 | `ea8034ee6bc45946602e6ffcae2f741dcc8969dee0b82cd9e5bcc96d6725c2d8` |
| Producer package SHA-256 | `aa113ad9eabea76c9091a483f41b7d50f0476f6d687a028d51d086c34427630f` |
| Report SHA-256 | `854ecc829683956e95b2bf6929b566609331156ec42dc70d328d3e5f488177f1` |

The [frozen protocol](../SPATIAL_VALIDATION_PROTOCOL.md) retains the Phase 2.7
candidate, track partition, fitting and original acceptance conditions, adding
a 4×4 image-grid check. Each qualified cell needs two validation samples; four
qualified cells must cover all four quadrants. Their equally weighted mean
world residual must improve by at least 10% and `1e-6 m`, and no qualified-cell
mean may increase. The new rule can only remove old acceptances. It cannot
recover old false rejections or improve the unchanged pose estimator's coverage.
Acceptance still applies an entire view's candidate; this is not a local depth
correction or a spatially disjoint fit/validation partition.

## Scene groups and scope

| Group | Fixed scenes | Interpretation |
|---|---|---|
| Regression | `cabinet`, `structure_texture_far`, `nostructure_texture_far` | Already used to diagnose Phase 2.7 |
| External in this experiment | `long_office_household`, `nostructure_notexture_far` | Selected and byte-frozen before this policy's first evaluation |

The [input-freeze record](phase28/input_freeze.json) binds the two new scenes to
metadata-only preparation run `47328385498` and manifest commit
`851579d1f23e28ae0136de7312700829d1f46a97`. External means new to this policy
evaluation; pretrained-model overlap is unknown. **All five scenes have now
been inspected and must be treated as development/regression data for future
policy design, not reused as a new blind final test.**

Five stages for two families on five scenes give 50 derived cases and 100
comparisons (50 first-pair, 50 later-view). The frozen producer checks 28 source
conditions; the retained experiment uses the two selected families in each
scene. Each view scope has 17 contrasts. Forty family/view decisions and 20
fusion cases are retained.

## Same-run old versus spatial rule

Every old/new number below comes from **Run #73**: old means `track_guarded`,
new means `track_spatial_guarded`, both acting on identical candidates. The
tables do not subtract results from Run #72 or another model execution.

XYZ is the mean 3D position error at corresponding original sensor pixels in
camera coordinates. F1 is sampled observed-point F1 at 5 cm. Both are
equal-scene macro summaries. F1 does not measure complete mesh quality or
printability, and later views are model/matching inputs rather than unseen RGB.

### Three regression scenes

| Scope | Family | Mean XYZ, old → new (cm, lower better) | F1@5 cm, old → new (%, higher better) |
|---|---|---:|---:|
| First pair | baseline | 7.456142 → 16.290586 | 79.232618 → 51.274988 |
| First pair | native metric | 6.772051 → 12.412702 | 79.781885 → 51.523102 |
| Later views | baseline | 19.765567 → 19.765567 | 53.125290 → 53.125290 |
| Later views | native metric | 16.108489 → 19.974563 | 42.789209 → 24.187426 |

### Two external scenes

| Scope | Family | Mean XYZ, old → new (cm, lower better) | F1@5 cm, old → new (%, higher better) |
|---|---|---:|---:|
| First pair | baseline | 54.630197 → 56.774764 | 28.685281 → 18.434248 |
| First pair | native metric | 10.346093 → 11.482673 | 49.273496 → 40.454674 |
| Later views | baseline | 53.086850 → 53.086850 | 27.598084 → 27.598084 |
| Later views | native metric | 5.371796 → 5.371796 | 26.524076 → 26.524076 |

The exact group values and every decision are preserved in
[the machine-readable audit summary](phase28/audit_summary.json).

## Acceptance decisions and counterexamples

Across 40 decisions, old accepts 13 and spatial accepts 3. Twenty-two candidate
camera-RMSE values equal their source; 18 differ. The following classification
uses the sign of the candidate-minus-source **dense camera RMSE**, assessed
after selection. It is descriptive evidence from this fixed set, not a general
acceptance accuracy estimate or a condition used by production.

| Outcome among 18 changed-RMSE candidates | Old rule | Spatial rule |
|---|---:|---:|
| Accepted beneficial correction | 9 | 1 |
| Accepted harmful correction | 4 | 2 |
| Rejected harmful correction | 3 | 5 |
| Rejected beneficial correction | 2 | 10 |

The regression group changes from 9 to 3 accepts, adding six beneficial
rejections and blocking no additional harmful correction. The external group
changes from 4 to 0, blocking two harmful and two beneficial corrections.
Thus tighter acceptance is not evidence of a better quality decision.

### The two known harmful acceptances survive

Both `structure_texture_far` baseline anchors pass every new spatial gate:

| View | Source dense camera RMSE (cm) | Candidate/new output (cm) | Old/new decision |
|---|---:|---:|---|
| 0 | 10.073165 | 12.117927 | accept / accept |
| 1 | 14.903682 | 18.598176 | accept / accept |

At the same time, useful native corrections in that scene are newly rejected:
view 0 would reduce RMSE `24.694190 → 15.535398 cm` but one qualified cell
worsens; view 2 would reduce `34.087072 → 13.418356 cm` but lacks the prescribed
spatial spread. The prior rejected view-3 candidate remains rejected despite
its `26.169513 → 9.465808 cm` potential, as required by the old-rule conjunction.

The two newly blocked harmful corrections occur in the external office native
anchors: RMSE `23.792927 → 24.901003 cm` and `21.154534 → 21.821928 cm`.
This does not contradict worsening external mean-XYZ/F1: RMSE, mean position
error and F1 are distinct metrics and can move in different directions.

All three new acceptances are structured-scene anchors (baseline 0/1 and native
1). Every later view and every external-scene view finally retains `hard_pair`.

## Coverage, topology and resources

| Scene | Triangulated landmarks | Estimated later poses / 2 |
|---|---:|---:|
| cabinet | 1 | 0 |
| structure_texture_far | 230 | 2 |
| nostructure_texture_far | 60 | 0 |
| long_office_household | 97 | 1 |
| nostructure_notexture_far | 0 | 0 |

The regression group remains 2/6; the external group is 1/4, totaling 3/10.
These are candidate pose availability counts, not adopted updates. Adding two
scenes to the denominator is not a pose-coverage improvement. Graph cycle/bridge
diagnostics do not enter fitting or acceptance and do not prove correspondence
correctness.

All 20 raw meshes and all 20 vertex-fan outputs remain open. Fan splitting
removes indexed non-manifold vertices in these cases while preserving boundary
edges; it fills no holes. The independent mesh audit verifies **892,368 ordered
triangle-coordinate triples** are preserved across the 20 cases.

The spatial summary records `803.656760282 s` (13 min 23.7 s) and peak process
RSS `1,716,695,040 bytes` (1.598797 GiB). It consumes earlier model artifacts and
does not execute new foundation-model inference. These are summary-job costs,
not end-to-end reconstruction or target-GPU timings. The retained spatial test
XML contains 148 cases, zero failures/errors/skips; they were not rerun by the
report auditor and must not be added to overlapping historical suites.

## Independent verification and its boundaries

The Phase 2.8.1 auditors were adapted **after the Run #73 report had been read**.
They are independent calculations with no `printforge` helper imports; they
are not a preregistered blind audit. Production candidates and thresholds were
not changed during this work. Numerical metric tolerances are inherited from
the Phase 2.7 auditor.

| Evidence level | Verified scope | Boundary |
|---|---|---|
| Review ZIP | 5,732,862 bytes and GitHub artifact SHA-256; report and comparison hashes | A report digest alone does not validate geometry |
| Full transport | 6 parts; 1,626,849,244-byte archive; all 233 file sizes, SHA-256 and CRC | Confirms exact retained bytes, not numerical correctness |
| Report consistency | 40 spatial decisions, 640 cells, retained-row distances, all scene/group arithmetic and contrasts; 40,577 scalar checks | Does not rederive legacy fitting or RGB correspondences |
| Dense metrics | **86,424 checks passed** on the first full-artifact run; see [independent metric audit](phase28/independent_metrics_audit.json) | Recomputes from retained NPZ sensor/prediction arrays; no foundation-model rerun |
| Mesh topology | 20 raw/fan pairs and 892,368 exact ordered triangles | No physical printing, self-intersection or surface-truth certification |

The metric audit includes both old and new selections, all 50 derived cases,
100 scope/scenario comparisons, three group aggregations and 40 dense outcomes.
It separately checks **480 raw payload arrays and 80 output metadata records**:
all six per-view payload fields (depth, confidence,
pointmap, pose, mask, intrinsics) and output metadata against the selected
source/candidate. Full details and success/failure are preserved in the linked
machine-readable record. Repeated per-case sub-tables are omitted from that
compact record, with the full execution-output hash retained; all check
categories/tolerances, bundle identities, group results and decisions remain.
The report-consistency record alone makes none of
these raw-array claims.

RGB feature extraction, PnP and the full legacy fit/validation geometry are not
replayed by these new audits. Dense sensor arrays and their hashes are retained;
the metric audit checks sensor-ray construction and depth-time reference pose
association, but does not redownload and decode the original depth PNGs.
First-pair poses/baseline are still reference-derived simulated external inputs.
Physical-scale verification and printing certification remain false.

## Evidence files and reproduction

- [Audit summary](phase28/audit_summary.json)
- [Full transport manifest verification](phase28/artifact_reassembly.json)
- [Review report audit](phase28/report_consistency.json)
- [Independent dense metrics](phase28/independent_metrics_audit.json)
- [Independent mesh audit](phase28/mesh_audit.json)

Review artifact ID: `15841209249`; ZIP SHA-256:
`a2de907823e94eaea8f7942d949673cb6209c75dfe5332b8d0ca1ac07429942e`.
The complete raw archive SHA-256 is
`74bacdb94b2726c03e12aa42782aa8fc1c29dfa3f222cf1b052954a302febdf2`.
GitHub lists the original artifacts as expiring on 2027-01-03 around 12:34 UTC.
The 1.63 GB raw archive is not committed to Git. During the Phase 2.9 evidence
closure on 2026-12-07, all six exact transport ZIPs and this original review ZIP
were saved separately as owner-private retained files. The
[binary retention record](phase29/binary_evidence_retention.json) records their
names, sizes, source SHA256 values and successful save receipts without exposing
private access identifiers. This preserves an owner recovery path; it does not
extend Actions retention, publish a permanent public mirror or grant future CI
automatic access after the original artifacts expire.

The following commands run in a cloud executor on downloaded artifacts; they
perform no model inference. Set `SPATIAL_ROOT` to the reassembled
`spatial-summary` directory and use the review ZIP returned by GitHub.

```bash
python scripts/research/phase28/verify_spatial_report.py \
  --review-zip phase28_spatial_review_run73.zip \
  --output report_consistency.json

python scripts/research/phase28/verify_spatial_metrics.py --self-test
python scripts/research/phase28/verify_spatial_metrics.py \
  --root "$SPATIAL_ROOT" --output independent_metrics_audit.json \
  --expected-source-commit bad9c0cad0729788b60961c2f7c1fcf37133b7af \
  --expected-checkout-commit 59636a0bd0d6acd28752a32c5a449c4e10fd034d \
  --expected-run-id 47330137099 \
  --expected-package-sha256 aa113ad9eabea76c9091a483f41b7d50f0476f6d687a028d51d086c34427630f \
  --expected-protocol-sha256 ea8034ee6bc45946602e6ffcae2f741dcc8969dee0b82cd9e5bcc96d6725c2d8
```

## Next research decision

Keep the spatial rule as an experimental negative result. Proceed with
same-source pose-only/depth-only/joint attribution, examine whether reliable
landmarks represent the region being changed, and test interventions restricted
to supported geometry. Do not keep adding gates or loosen the historical 2 px
rule in response to these outcomes. Future validation/final-test sequences must
be newly selected and frozen before inspection; the five scenes above now form
the development/regression set.
