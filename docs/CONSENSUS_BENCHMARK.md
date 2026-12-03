# Positive-support consensus evaluation — Phase 2.1

Phase 2.1 evaluates a new opt-in confidence rule alongside the two existing
methods, and audits an explicit topology operation on separate derived meshes.
It retains the Phase 2.0 inputs, quality thresholds and raw geometry metrics.

## Fixed policies and inputs

The three methods are uniform weighting, the original visibility rule, and
positive-support consensus with prior 1.0 and confidence floor 0.1. Parameters
were fixed before the first experiment; results do not select a new floor,
prior or tolerance. See [CONSENSUS_FUSION.md](CONSENSUS_FUSION.md) for the
equation, two-view ambiguity and majority-agreement controls.

The 14 experiments in [VISIBILITY_STRESS_BENCHMARK.md](VISIBILITY_STRESS_BENCHMARK.md)
are replayed without changing their fixtures. Three additional mixed-corruption
seeds, 31, 47 and 59, are declared before evaluation. They vary corruption on
the same geometry and camera family; they are not unseen-scene generalization
or a real-dataset validation set. Every seed is reported separately.

All three methods receive the same original depths, masks, base confidences,
camera poses, ROI, voxel grid, view order and TSDF maximum weight. Only the
confidence rule differs. The original and new methods are evaluated within
the same run, including on the extra seeds.

## Cloud execution and historical replay

GitHub Actions runs a dedicated `consensus-benchmark` job with Python 3.11.18:

```bash
printforge consensus-benchmark --output artifacts/consensus --require-baseline-hashes
```

The 14 historical input SHA-256 values come from the actual Phase 2.0
[GitHub run](https://github.com/volcano-code/PrintForge3D/actions/runs/47060157812),
source commit `bdd27dcd16fa15a23a28f6ef4f8daebbc8e1b33e`. The strict job requires
all of them to match, and requires the entire original case set to remain
present. This guards replay against accidental changes in observations.

Exact hashes depend on floating-point runtime/platform behavior as well as
source code. Unchanged fixtures produced different byte-level hashes in the
Python 3.12 development runtime and Python 3.11 CI runtime. Such a mismatch is
an exact-replay failure, not by itself proof that a fixture was changed.
Without `--require-baseline-hashes`, the CLI records historical matches or
mismatches as diagnostics; equality of inputs between methods in the current
run is always required. The report records the runtime and package source hash.

The output directory must be new. Existing experiment evidence is not replaced.
The original visibility benchmark continues to run independently in CI.

## Raw and derived meshes

Accuracy, full-scene completeness, per-object recall, vertex errors, F-scores,
connected components and topology are measured on **raw extracted meshes**.
The sampling protocol and 40/80 mm thresholds are unchanged from Phase 2.0.
The positive confidence floor is checked against the uniform method's exact
voxel index set and per-frame observation counts. This establishes retention
of observation support; it does not establish retained surface completeness,
since the fused TSDF values and zero crossings can change.

After measuring the raw mesh, an explicit `split_vertex_fans` operation creates
a derived mesh. It only duplicates coincident vertices to separate disconnected
triangle fans. Every face, face order, orientation and ordered triangle
coordinate must remain identical. An ordered triangle-geometry SHA-256 and
before/after topology records verify this. See
[VERTEX_FAN_SPLITTING.md](VERTEX_FAN_SPLITTING.md) for the supported defect class.

Raw OBJ export remains strict. Raw meshes that fail its topology requirements
are preserved as diagnostic mesh JSON. The derived OBJ and audit mapping are
separate artifacts; they never overwrite the raw result. Unsupported edge,
winding or degeneracy defects are not silently repaired. Global
`topology_audit.json` records every output-vertex-to-input-vertex mapping.

Vertex splitting changes index connectivity. Spatial self-contact, overlapping
surfaces and boundary holes remain. A derived mesh passing the OBJ validator
is not thereby a closed printable solid. Because vertex duplication changes
index multiplicity, the report keeps distance and all-vertex statistics on the
raw mesh rather than recomputing apparently different statistics afterward.

## Acceptance

Every case requires unchanged paired inputs, actual activation of requested
stress conditions, valid metric geometry, and preservation of consensus voxel
support. Every supported derived mesh must preserve ordered triangle geometry
and boundary-edge count, remove non-manifold vertices and pass strict OBJ
export. The strict CI job additionally requires exact historical input replay.

The clean eight-view case uses the original coarse gates for all three methods:
nonempty output, accuracy RMSE no more than one voxel, full-scene completeness
RMSE no more than two voxels, and recall at one voxel at least 0.80.
Stress quality deltas and superiority over either baseline remain diagnostic;
failures and regressions are retained. The new seeds do not select parameters.

## Artifacts and evidence limits

A complete run has 17 cases and 51 raw method meshes, plus 51 explicit derived
mesh outputs when fan splitting succeeds, a reference OBJ, a full audit JSON,
`report.json` and `summary.csv`. File hashes, input hashes, source/checkout
commits, run URL, runtime and every configuration accompany the measurements.
Artifacts are retained for 30 days by GitHub; the PR records the observed results.

Positive support does not resolve all ambiguous or correlated errors. Valid
surfaces hidden in other views may receive lower weight, and consistently
wrong predictions may agree. This remains a deterministic heuristic with
80 mm voxels, analytic scenes and a shared truth-derived ROI; false surfaces
outside that ROI are not evaluated. Neither successful software checks nor
better synthetic error establishes real RGB inference, public-dataset quality,
native/GPU performance, geometric self-intersection freedom or printability.
