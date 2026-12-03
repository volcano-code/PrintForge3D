# Positive-support consensus fusion — Phase 2.1

This opt-in CPU baseline addresses the directional bias exposed by the Phase
2.0 visibility stress tests. It does not replace uniform fusion or the original
visibility rule, and it does not claim to identify the correct surface from
two conflicting depth measurements alone.

## Rule declared before evaluation

The input is the existing cross-view classification for each reference pixel:
consistent (`C`), occluded (`O`), contradicted (`D`) and unobserved (`U`). The
classifier, nearest-pixel reprojection, depth conventions, six features and
validity mask are unchanged. The new rule replaces only fusion confidence.

For `n = C + O + D`, define

```text
support = (C + support_prior) / (n + support_prior)
multiplier = confidence_floor + (1 - confidence_floor) * support
weight = original_reference_confidence * multiplier
```

The fixed defaults are `support_prior=1.0` and `confidence_floor=0.1`; the policy
version is `positive-support-v1`. These defaults are selected before running
the comparison benchmark. They are heuristic settings, not learned parameters
or calibrated posterior probabilities.

Unobserved sources are excluded. If no source observes the projected point,
the multiplier is one. A consistent source supplies positive support. A nearer
surface remains labelled as an occluder, but occlusion by itself does not confirm
the reference depth and therefore does not automatically retain full weight.
This is a different confidence policy, not a relabelling of occlusion as error.

The multiplier stays in `(0, 1]`. Invalid reference depth and explicitly zero
base confidence remain zero. Positive base-confidence observations retain
positive weight; if a subnormal floating-point product would underflow to zero,
it is rounded up to the smallest positive float. The policy therefore preserves
the raw observed voxel support when the depth, grid, ROI and mask are unchanged.
It can still move the reconstructed surface by changing relative weights.

## Why retain both disagreement directions?

For two identical cameras observing depths 2.0 m and 2.2 m, the original rule
assigns zero weight to the nearer observation and full weight to the farther
one. The new rule gives both weight 0.55 with unit base confidences. This removes
the automatic preference for the farther surface; it does not determine which
observation is correct.

With three agreeing observations at 2.0 m and one outlier at either 1.8 m or
2.2 m, the same-camera negative controls give each agreeing observation weight
0.775 and the outlier weight 0.325. The test demonstrates symmetric treatment
of the two error directions in this controlled configuration, not a proof of
robustness across camera motion or correlated errors.

## APIs and transaction semantics

`build_consensus_evidence(reference, sources, ...)` returns the existing
`VisibilityEvidence` contract with the confidence field replaced. The six
feature channels keep their original definitions and should not be interpreted
as newly learned consensus features.

`integrate_consensus_views(volume, views, ...)` requires a grid-bound TSDF and
unique view IDs. Its report contains per-view observation counts and evidence,
plus the exact prior, floor and policy version. Parameters are finite and
positive; the floor must not exceed one. Setting the floor to one recovers
ordinary integration with the original reference confidences, including
sequential saturated updates.

The entire multi-view call uses the existing transaction: invalid calibration,
confidence, policy values or a late work-limit error leave the caller's volume
unchanged. View order, input depths, masks and spatial ROI are preserved.
Concurrent writes to the same volume are unsupported, and staging costs
O(number of observed voxels) extra memory. All physical inputs must share the
same unit; this helper does not convert units or estimate physical scale.

## Limits retained in evaluation

- Correct but heavily occluded or sparsely supported surfaces can receive low
  weights. A positive floor avoids deleting their voxel support, but does not
  guarantee unchanged geometry or completeness.
- Correlated wrong measurements can agree and receive high weights. Duplicate
  viewpoints do not provide independent evidence; this policy counts views,
  not camera-baseline diversity.
- Reprojection tolerance, curved boundaries, quantization and pose errors
  affect the counts. The original nearest-pixel lookup remains unchanged.
- Source confidence does not mask the source comparison; `valid_mask` remains
  the explicit exclusion mechanism inherited from visibility evidence.
- Two disagreeing observations are underdetermined without additional evidence.
  Equal weighting preserves this ambiguity; it is not an outlier detector with
  a guaranteed answer.
- Mesh topology, observed support, distance error and completeness are distinct.
  Preserving positive voxel weights does not guarantee a watertight, manifold
  or printable extracted surface.

The benchmark must retain both original methods and report every scene delta.
No universal quality improvement is a software-test pass condition.
