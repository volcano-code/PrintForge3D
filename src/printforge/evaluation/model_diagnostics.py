"""Unaligned depth, calibration and relative-pose diagnostics.

These dependency-free diagnostics describe the original predictions. Centered
error spread is descriptive only: no offset, scale, pose or depth correction is
applied. Sensor measurements are references, not certified ground truth.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from numbers import Integral
from statistics import median

from printforge.evaluation.model_smoke import depth_diagnostics
from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    validate_world_from_camera,
)

_DEPTH_BINS = (("near", 0.0, 1.0), ("middle", 1.0, 2.0), ("far", 2.0, 5.0))
_ZERO_BASELINE_TOLERANCE_M = 1e-12


def _error_summary(pairs):
    errors = [prediction - reference for reference, prediction in pairs]
    count = len(errors)
    mean = math.fsum(errors) / count if count else None
    return {
        "mean_signed_error_m": mean,
        "median_signed_error_m": median(errors) if count else None,
        "paired_sensor_median_m": median(ref for ref, _ in pairs) if count else None,
        "paired_prediction_median_m": median(pred for _, pred in pairs) if count else None,
        "centered_error_rmse_m": (
            math.sqrt(math.fsum((error - mean) ** 2 for error in errors) / count)
            if count else None
        ),
    }


def depth_bias_diagnostics(
    reference, prediction, prediction_mask=None, *, max_reference_m=5.0,
) -> dict:
    """Retain raw depth errors and expose their signed bias and range dependence.

    All medians and bias values refer to the same valid prediction/sensor pairs
    used by the raw metrics. Each fixed sensor-Z bin has its own reference count
    and coverage denominator, including missing predictions. Bins are (0,1],
    (1,2], and (2,5] metres; references above 5 m, if explicitly enabled by the
    caller, remain in the overall metrics and are separately counted.
    """
    if isinstance(max_reference_m, bool):
        raise ValueError("max_reference_m must be finite and positive")
    result = depth_diagnostics(
        reference, prediction, prediction_mask, max_reference_m=max_reference_m,
    )
    pairs = []
    # Rectangular shapes were checked by the legacy raw diagnostic above.
    bins = [{"reference": [], "prediction": [], "mask": []} for _ in _DEPTH_BINS]
    outside_reference = outside_pairs = 0
    for v, (reference_row, prediction_row) in enumerate(zip(reference, prediction, strict=True)):
        for u, (ref, pred) in enumerate(zip(reference_row, prediction_row, strict=True)):
            if prediction_mask is None:
                valid = True
            else:
                value = prediction_mask[v][u]
                if value not in (False, True):
                    raise ValueError("prediction mask entries must be boolean or zero/one")
                valid = bool(value)
            ref, pred = float(ref), float(pred)
            if not math.isfinite(ref) or not 0 < ref <= max_reference_m:
                continue
            paired = valid and math.isfinite(pred) and pred > 0
            if paired:
                pairs.append((ref, pred))
            matched = False
            for data, (_, lower, upper) in zip(bins, _DEPTH_BINS, strict=True):
                if lower < ref <= upper:
                    data["reference"].append(ref)
                    data["prediction"].append(pred)
                    data["mask"].append(valid)
                    matched = True
                    break
            if not matched:
                outside_reference += 1
                outside_pairs += int(paired)
    result.update(_error_summary(pairs))
    result["depth_bins"] = []
    for data, (name, lower, upper) in zip(bins, _DEPTH_BINS, strict=True):
        # A dummy invalid reference gives the existing raw metric routine a
        # rectangular, nonempty map without fabricating any evaluated pixel.
        raw = depth_diagnostics(
            (data["reference"] or [0.0],),
            (data["prediction"] or [0.0],),
            (data["mask"] or [False],),
            max_reference_m=max_reference_m,
        )
        bin_pairs = [
            (ref, pred) for ref, pred, valid in zip(
                data["reference"], data["prediction"], data["mask"], strict=True,
            ) if valid and math.isfinite(pred) and pred > 0
        ]
        result["depth_bins"].append({
            "name": name, "sensor_z_lower_exclusive_m": lower,
            "sensor_z_upper_inclusive_m": upper, **raw, **_error_summary(bin_pairs),
        })
    result.update({
        "reference_pixels_outside_fixed_depth_bins": outside_reference,
        "paired_pixels_outside_fixed_depth_bins": outside_pairs,
        "centered_error_is_descriptive_only": True,
        "prediction_correction_applied": False,
        "signed_error_convention": "prediction camera-Z minus sensor camera-Z",
    })
    return result


def aggregate_depth_diagnostics(reports: Sequence[Mapping]) -> dict:
    """Pool raw per-view errors by paired pixel count, never average RMSEs.

    Per-view medians cannot be pooled without the original samples and are
    intentionally absent. The caller chooses a declared view subset; this
    helper does not select favourable views or infer cross-view correspondence.
    """
    if not reports:
        raise ValueError("at least one depth report is required")
    weighted = {key: [] for key in (
        "mae_m", "rmse_m", "abs_rel", "fraction_within_ratio_1p25", "mean_signed_error_m",
    )}
    reference_count = paired_count = 0
    for report in reports:
        counts = [report[key] for key in ("reference_valid_pixels", "paired_valid_pixels")]
        if any(isinstance(x, bool) or not isinstance(x, Integral) or x < 0 for x in counts):
            raise ValueError("pixel counts must be nonnegative integers")
        ref_count, pair_count = counts
        if pair_count > ref_count:
            raise ValueError("paired pixel count cannot exceed reference count")
        if report.get("scale_alignment") != "none":
            raise ValueError("only unaligned depth reports can be pooled")
        reference_count += ref_count
        paired_count += pair_count
        for key in weighted:
            value = report[key]
            if pair_count:
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value)):
                    raise ValueError("available depth metrics must be finite numbers")
                if key != "mean_signed_error_m" and value < 0:
                    raise ValueError("unsigned depth metrics must be nonnegative")
                if key == "fraction_within_ratio_1p25" and value > 1:
                    raise ValueError("ratio coverage fraction cannot exceed one")
                weighted[key].append(pair_count * (value * value if key == "rmse_m" else value))
            elif value is not None:
                raise ValueError("unavailable depth metrics must be None")
    metrics = {
        key: math.fsum(values) / paired_count if paired_count else None
        for key, values in weighted.items()
    }
    if paired_count:
        metrics["rmse_m"] = math.sqrt(metrics["rmse_m"])
    return {
        "view_count": len(reports), "reference_valid_pixels": reference_count,
        "paired_valid_pixels": paired_count,
        "prediction_coverage": paired_count / reference_count if reference_count else 0.0,
        **metrics, "scale_alignment": "none", "aggregation": "pooled valid pixel pairs",
        "median_aggregation": "unavailable without original samples",
    }


def intrinsics_diagnostics(reference: CameraIntrinsics, prediction: CameraIntrinsics) -> dict:
    """Compare undistorted pinhole K matrices on the same processed pixel grid."""
    for camera in (reference, prediction):
        if not isinstance(camera, CameraIntrinsics):
            raise ValueError("intrinsics must be CameraIntrinsics objects")
        if camera.model != "PINHOLE" or any(camera.distortion):
            raise ValueError("intrinsics diagnostics require undistorted PINHOLE cameras")
    if (reference.width, reference.height) != (prediction.width, prediction.height):
        raise ValueError("intrinsics image dimensions must match")
    dx, dy = prediction.cx - reference.cx, prediction.cy - reference.cy
    return {
        "reference_intrinsics": asdict(reference), "predicted_intrinsics": asdict(prediction),
        "fx_error_px": prediction.fx - reference.fx,
        "fy_error_px": prediction.fy - reference.fy,
        "fx_relative_error": (prediction.fx - reference.fx) / reference.fx,
        "fy_relative_error": (prediction.fy - reference.fy) / reference.fy,
        "cx_error_px": dx, "cy_error_px": dy,
        "principal_point_error_px": math.hypot(dx, dy),
        "cx_error_fraction_width": dx / reference.width,
        "cy_error_fraction_height": dy / reference.height,
        "principal_point_error_fraction_diagonal": (
            math.hypot(dx, dy) / math.hypot(reference.width, reference.height)
        ),
        "signed_error_convention": "predicted minus reference calibration",
        "pixel_grid_must_already_be_aligned": True,
    }


def _relative_pose(anchor, pose):
    rotation = tuple(tuple(
        sum(anchor[k][r] * pose[k][c] for k in range(3))
        for c in range(3)
    ) for r in range(3))
    translation = tuple(
        sum(anchor[k][r] * (pose[k][3] - anchor[k][3]) for k in range(3))
        for r in range(3)
    )
    return tuple((*rotation[r], translation[r]) for r in range(3)) + ((0.0, 0.0, 0.0, 1.0),)


def _angle_degrees(cosine):
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))


def relative_pose_diagnostics(reference_poses: Sequence, predicted_poses: Sequence) -> dict:
    """Compare camera-i to camera-0 poses, in their original metre scale.

    Each sequence can use an arbitrary rigid world coordinate frame. Taking
    T0^-1 Ti removes that frame choice exactly and does not fit an alignment.
    Translation directions and baseline ratios are explicitly unavailable when
    their required baselines are zero (within the declared numerical tolerance).
    The anchor is excluded from every aggregate.
    """
    if len(reference_poses) == 0 or len(reference_poses) != len(predicted_poses):
        raise ValueError("pose sequences must have equal nonzero length")
    references = tuple(validate_world_from_camera(pose) for pose in reference_poses)
    predictions = tuple(validate_world_from_camera(pose) for pose in predicted_poses)
    views = []
    for index, (reference, prediction) in enumerate(
        zip(references[1:], predictions[1:], strict=True), start=1,
    ):
        ref = _relative_pose(references[0], reference)
        pred = _relative_pose(predictions[0], prediction)
        # trace(R_ref.T R_pred) equals the Frobenius inner product.
        rotation_cosine = (sum(ref[r][c] * pred[r][c]
                               for r in range(3) for c in range(3)) - 1.0) / 2.0
        ref_t = tuple(ref[r][3] for r in range(3))
        pred_t = tuple(pred[r][3] for r in range(3))
        ref_norm, pred_norm = math.hypot(*ref_t), math.hypot(*pred_t)
        ref_nonzero = ref_norm > _ZERO_BASELINE_TOLERANCE_M
        pred_nonzero = pred_norm > _ZERO_BASELINE_TOLERANCE_M
        direction = (
            _angle_degrees(sum((r / ref_norm) * (p / pred_norm)
                               for r, p in zip(ref_t, pred_t, strict=True)))
            if ref_nonzero and pred_nonzero else None
        )
        views.append({
            "view_index": index, "reference_relative_pose": ref, "predicted_relative_pose": pred,
            "rotation_error_deg": _angle_degrees(rotation_cosine),
            "translation_endpoint_error_m": math.dist(ref_t, pred_t),
            "reference_baseline_m": ref_norm, "predicted_baseline_m": pred_norm,
            "predicted_over_reference_baseline": pred_norm / ref_norm if ref_nonzero else None,
            "translation_direction_error_deg": direction,
        })
    count = len(views)
    rotations = [view["rotation_error_deg"] for view in views]
    translations = [view["translation_endpoint_error_m"] for view in views]
    directions = [view["translation_direction_error_deg"] for view in views
                  if view["translation_direction_error_deg"] is not None]
    ratios = [view["predicted_over_reference_baseline"] for view in views
              if view["predicted_over_reference_baseline"] is not None]
    return {
        "anchor_view_index": 0, "relative_transform_convention": "camera_i_to_camera_0",
        "length_unit": "meter", "scale_alignment": "none", "fitted_alignment": False,
        "zero_baseline_tolerance_m": _ZERO_BASELINE_TOLERANCE_M, "views": views,
        "aggregate": {
            "relative_pose_count": count,
            "rotation_mean_error_deg": math.fsum(rotations) / count if count else None,
            "rotation_max_error_deg": max(rotations) if count else None,
            "translation_mean_error_m": math.fsum(translations) / count if count else None,
            "translation_rmse_m": math.hypot(*translations) / math.sqrt(count) if count else None,
            "translation_direction_available_count": len(directions),
            "translation_direction_unavailable_count": count - len(directions),
            "translation_direction_mean_error_deg": (
                math.fsum(directions) / len(directions) if directions else None
            ),
            "baseline_ratio_available_count": len(ratios),
            "baseline_ratio_unavailable_count": count - len(ratios),
            "mean_predicted_over_reference_baseline": (
                math.fsum(ratios) / len(ratios) if ratios else None
            ),
        },
    }
