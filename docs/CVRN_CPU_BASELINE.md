# CVRN CPU starter

This is a small cross-view reliability training pipeline for software validation.
It is not a pretrained model, a reproduction of a published architecture, or a
demonstration of improved reconstruction on real photographs. It provides an
executable starting point for the project's planned reliability network.

## Data and features

`make_scene` generates three calibrated views of an analytic slanted plane in
meters. Each scene has different slopes, distance, camera translations, Gaussian
depth noise, independent outliers, and missing pixels. Scene ID, seed, and
generator version determine the geometry and corruptions. All three views of a
scene remain in the same split: twelve training scenes and four held-out
validation scenes. No validation labels enter optimization or checkpoint
selection. Both splits share the same procedural distribution; this does not
test generalization to other shapes or real sensors.

`build_features(reference, sources)` accepts shared `ViewPrediction` objects.
It unprojects each observed camera-Z sample, transforms it into the world, then
projects it into the source cameras. Nearest-pixel depth sampling produces four
features in this fixed order:

1. Minimum relative depth disagreement across usable source views.
2. Mean relative depth disagreement across usable source views.
3. Fraction of source views with a valid projected depth sample.
4. The reference view's base confidence, required to lie in [0, 1].

Relative disagreements are divided by 0.05 and clipped to one. No source support
gives disagreement one and support zero. Nonfinite/nonpositive reference depth
and masked reference pixels are excluded from the loss. Missing source samples
reduce support. Occlusions remain disagreements; this starter does not separate
occlusion from bad depth or implement visibility reasoning. Only undistorted
pinhole cameras and explicit rigid camera-to-world poses are supported.

Features never read clean geometry or labels. A separate label is one when the
synthetic observed depth has at most 1% relative error against its clean plane
intersection. Synthetic base confidence is independent uniform noise, not a
ground-truth reliability hint. The current noise and scene family are deliberately
simple and cannot establish production calibration.

## Model and loss

The optional PyTorch `ReliabilityMLP` has four inputs, two hidden layers of width
16 with ReLU, and one output logit. Its 369 parameters are shared across pixels.
Sigmoid converts logits into confidence probabilities. This initial network has
no learned spatial, image, or attention features.

`predict_confidence(model, build_features(reference, sources))` returns an H x W
Python confidence image suitable for `integrate_depth_frame(..., confidence=...)`.
Invalid reference pixels receive zero confidence. The training runner uses this
interface for an actual held-out TSDF fusion comparison, described below.

`masked_bce` averages binary cross-entropy only over valid pixels. It checks
shapes, boolean masks, finite valid data, and label range. Empty masks return a
differentiable zero. Invalid masked-out values never enter the loss operation.
The implementation uses PyTorch's documented
[BCE with logits](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy_with_logits.html).

## Reproducible cloud command

The core package does not import PyTorch. The dedicated CPU CI job installs the
pinned CPU wheel and invokes:

```bash
python -m pip install 'torch==2.9.1+cpu' --index-url https://download.pytorch.org/whl/cpu
pytest -v tests/reliability
python -m printforge.reliability.train --output artifacts/cvrn --steps 120 --seed 17
```

The output directory must be new. A run writes `metrics.json`, `checkpoint.pt`,
and eight mesh exports in `meshes/` (uniform and learned fusion for each of four
held-out scenes).
The JSON records the seed, scene IDs and plane parameters, feature ordering,
generator version, optimizer settings, pixel counts, class frequencies, initial
and final training loss, held-out BCE/Brier scores, and two baseline scores. The
constant baseline uses only the training positive fraction. The second baseline
uses the input confidence. Scores on these synthetic planes are smoke-test
results, not real reconstruction metrics.

Training runs on CPU with one thread, fixed seed, 120 full-batch Adam updates, and
learning rate 0.01. The checkpoint stores tensor state and primitive metadata.
The manifest also records the Git revision, dirty-worktree flag, and SHA-256 of
the five pipeline source modules so uncommitted development runs stay identifiable.
Reload uses explicit `map_location="cpu"` and `weights_only=True` following the
[PyTorch serialization API](https://docs.pytorch.org/docs/stable/generated/torch.load.html).
The runner requires exact prediction parity after reload and a decrease in
training BCE. Repeated runs with the same software environment and seed are
tested for equal numerical scores. Cross-version bitwise equivalence is not
promised; versions and elapsed time are recorded.

## Held-out fusion comparison

After training, `evaluate_fusion` constructs two actual `WeightedTSDF` volumes
for each held-out scene. Both use the same observed depths, cameras, validity
masks, frame order, voxel size of 0.04 m, truncation of 0.12 m, and fixed world
ROI: x in [-0.16, 0.16], y in [-0.12, 0.12], z in [0.60, 1.60] meters. The ROI is
the same for every scene and is independent of its clean plane. Uniform fusion
uses weight one; learned fusion uses the checkpoint's predicted confidences.
Both volumes pass through the project's surface extractor.

Clean geometry enters only the subsequent distance calculation. The report
contains per-scene mesh vertex MAE, RMSE, maximum perpendicular distance to the
analytic infinite plane, raw learned-minus-uniform RMSE differences, observed
voxel counts, and vertex/face counts. The aggregate gives each nonempty scene
equal weight and explicitly counts any missing meshes. Exported meshes can be
inspected directly. There is no gate requiring the learned method to improve,
and no model selection or parameter tuning uses these evaluation values.

These are one-sided surface accuracy measurements: they do not establish
completeness, valid object topology, watertightness, printability, or generalization
to real geometry. Mesh density and missing regions can affect such scores, so
the corresponding counts must be read with them. The plane patches are open
surfaces and are not printable solids.

## Next research steps

- Introduce varied geometry and explicit occlusion/visibility labels.
- Evaluate calibration and confidence-weighted fusion on held-out real scenes.
- Add learned spatial and appearance evidence only after the current feature
  and data contracts are validated on foundation-model output.
- Compare against geometric heuristics using identical scenes and metrics.
- Measure GPU cost and target-hardware behavior after cloud CPU gates pass.

No model weights, external datasets, CUDA inference, or real printing are required
or claimed by this starter.
