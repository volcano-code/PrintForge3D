# Visibility-aware fusion — semantics and transactional integration

## Classification

For a reference pixel with camera-Z depth z_p, transform its 3D point into each
source camera and sample the source camera-Z map at the nearest pixel. An invalid
sample stays unknown; the method does not search adjacent pixels for valid depth.
Let z_o be that observation and let

    tolerance = max(absolute_tolerance, relative_tolerance * max(z_p, z_o))

Then classify the comparison as follows:

| Condition | Class | Interpretation | Confidence effect |
|---|---|---|---|
| No valid source sample or point outside source image | Unobserved | No cross-view evidence | Neutral |
| abs(z_o - z_p) <= tolerance | Consistent | Source observes the same surface | Supports |
| z_o < z_p - tolerance | Occluded | A nearer source surface hides the reference point | Neutral |
| z_o > z_p + tolerance | Contradicted | The projected reference point lies in source free space | Reduces |

The distinction is directional. A nearer depth is not treated as a generic
outlier: the reference point may legitimately be hidden behind a foreground
surface in that source view. Conversely, if the point is in front of the source
surface, it should be visible; observing only a farther surface is contradictory.

## Confidence rule

For each valid reference pixel, let C be consistent source count and D be
contradicted source count. Occluded and unobserved counts are excluded from the
visible-source denominator.

    agreement = C / (C + D), when C + D > 0
    agreement = 1, otherwise
    effective_confidence = base_confidence * agreement

Thus no cross-view coverage does not automatically zero a valid reference
measurement. An all-occluded pixel retains base confidence. An all-contradicted
pixel receives zero confidence. Mixed evidence is weighted by the visible-source
agreement fraction.

Base confidence must be finite and in [0, 1] at every reference pixel, including
pixels masked out or carrying invalid depth. Source confidence is not a second
visibility mask or a weighted vote: even a source confidence of zero leaves its
valid depth eligible for comparison. Use `valid_mask=False` to exclude an
unreliable source observation. This policy preserves the Phase 1.9 rule and
avoids recursively using each source's inferred visibility weight as evidence.
Zero, negative and nonfinite numeric depths are invalid observations and never
constitute observed free space.

The six normalized feature channels are consistent fraction, contradicted
fraction, occluded fraction, observed fraction, mean normalized residual over
visible comparisons, and base confidence. Per-pixel integer counts are retained
separately for audit. No ground-truth geometry enters inference.

## Fusion API

The build_visibility_evidence(reference, sources) function produces the counts,
features, validity mask and effective confidence map. The confidence map can be
passed to integrate_depth_frame.

The integrate_visibility_aware_views(volume, views) function performs that
process for every view and integrates the frames in caller order. It requires a
grid-bound WeightedTSDF. Frame order remains relevant after the TSDF confidence
accumulator saturates; the helper does not claim order invariance.

The multi-view call is atomic. It stages all integrations through
`WeightedTSDF.transaction()` and commits only after every view succeeds. A late
invalid confidence, reprojection error or `max_voxels` failure leaves the
caller's pre-existing TSDF values, grid, truncation and maximum weight unchanged.
This is stronger than the single-frame atomicity of `integrate_depth_frame`.

The transaction copies the sparse dictionary on entry and commit; immutable
grid/value objects can be shared. Extra memory is O(number of stored voxels),
and a retained staging volume cannot mutate the committed original. The volume
object remains the same object and successful integration has the same ordered
saturated-weight updates as individual frame calls. This is a single-writer CPU
reference, not a concurrent transaction system. `max_voxels` bounds each frame's
candidate voxel box; it does not bound the all-pairs pixel reprojection work.

## Limits and follow-up

This is a deterministic CPU reference using nearest-neighbour depth lookup and
camera-Z pinhole geometry. It does not estimate camera poses, solve a global
visibility graph, infer hidden surfaces, repair holes, or prove that a source
depth model is calibrated. Absolute tolerance must use the same physical unit as
depth and camera translation; relative tolerance is dimensionless. Positive
finite inputs can overflow the product used for tolerance, so the normalized
residual computes an equivalent scaled ratio in that case. Projection divides
coordinates by camera-Z before multiplying by focal length to avoid unnecessary
overflow. Tests cover translated and rotated cameras, out-of-frame and
behind-camera points, missing/nonfinite depth, mixed evidence, extreme finite
coordinates, transaction rollback and saturated-weight equivalence.

### Known directional ambiguity

An occlusion label is a possible explanation, not proof that the reference
measurement is correct. With two identical camera poses and observations of
2.0 m and 2.2 m, the 2.0 m reference sees a free-space contradiction and receives
zero weight; the 2.2 m reference is labelled occluded and retains full weight.
If 2.0 m was the true surface, the rule suppresses the correct measurement and
retains the false far measurement. A negative-control test records this behavior.
The inference code has no ground truth with which to resolve the ambiguity.

Several bad far observations can therefore bias this rule, and tightly set
tolerances can also suppress valid curved-surface pixels because nearest-pixel
reprojection is not exact surface correspondence. These cases require geometric
stress evaluation, including completeness and false surfaces. They are not
fixed by rejecting every occluded point, which would also discard legitimate
surfaces hidden behind foreground objects in other cameras. No claim of
unconditional outlier removal or geometric improvement follows from passing
the visibility-classification tests.

The learned CVRN baseline is not silently changed to consume these new channels.
This milestone first establishes interpretable visibility semantics and a
rule-based fusion baseline; learning is reconsidered only after geometric
accuracy and completeness are measured on held-out curved scenes.
