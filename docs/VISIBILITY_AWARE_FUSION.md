# Visibility-aware fusion — Phase 1.9

## Classification

For a reference pixel with camera-Z depth z_p, transform its 3D point into each
source camera and sample the source camera-Z map at the nearest valid pixel.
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

## Limits and follow-up

This is a deterministic CPU reference using nearest-neighbour depth lookup and
camera-Z pinhole geometry. It does not estimate camera poses, solve a global
visibility graph, infer hidden surfaces, repair holes, or prove that a source
depth model is calibrated. Tolerances must use the same physical unit as depth
and camera translation. Tests cover translated cameras, missing depth, occlusion,
contradiction, mixed evidence and TSDF integration.

The learned CVRN baseline is not silently changed to consume these new channels.
This milestone first establishes interpretable visibility semantics and a
rule-based fusion baseline; learning is reconsidered only after geometric
accuracy and completeness are measured on held-out curved scenes.
