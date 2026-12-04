"""Explicit camera-baseline scale constraints for reconstructed geometry.

The caller supplies a length in metres and identifies its provenance. The scale
solver reads only two predicted camera centres; it never estimates scale from
reference depths, points, or fitted registration. Supplying a length does not
independently verify that length or the model's remaining geometry.

NumPy is imported lazily for array transformations. The pose-only helpers have
no optional runtime dependencies.
"""
from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace
from math import dist, isfinite
from numbers import Real

from printforge.foundation_models.contracts import (
    CoordinateFrame,
    LengthUnit,
    ReconstructionBatch,
    validate_world_from_camera,
)


def _positive_scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite positive real scalar")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive real scalar") from exc
    if not isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive real scalar")
    return number


def _image_pair(image_ids):
    if (isinstance(image_ids, (str, bytes)) or not isinstance(image_ids, Sequence)
            or len(image_ids) != 2
            or any(not isinstance(value, str) or not value.strip() for value in image_ids)
            or image_ids[0] == image_ids[1]):
        raise ValueError("image_ids must contain two distinct nonempty image IDs")
    return tuple(image_ids)


def _centre(pose):
    return tuple(pose[row][3] for row in range(3))


def baseline_scale_factor(
    first_world_from_camera,
    second_world_from_camera,
    *,
    baseline_m,
    image_ids,
    measurement_source: str,
    minimum_predicted_baseline_m=1e-6,
) -> dict:
    """Return an auditable positive scale from an externally supplied baseline.

    Both poses must be rigid camera-to-world transforms whose translations are
    expressed in nominal metres. ``image_ids`` identifies those two poses in the
    supplied order. The scalar is supplied_length / predicted_centre_distance.
    A predicted distance below the explicit minimum fails; it is never clamped.

    Reference-derived lengths in experiments must be identified as such in
    ``measurement_source``. This helper has no depth or point-map argument, and
    its report always leaves independent physical verification false.
    """
    supplied = _positive_scalar(baseline_m, "baseline_m")
    minimum = _positive_scalar(minimum_predicted_baseline_m, "minimum_predicted_baseline_m")
    ids = _image_pair(image_ids)
    if not isinstance(measurement_source, str) or not measurement_source.strip():
        raise ValueError("measurement_source must identify the supplied length's provenance")
    first = validate_world_from_camera(first_world_from_camera)
    second = validate_world_from_camera(second_world_from_camera)
    origin = _centre(first)
    predicted = dist(origin, _centre(second))
    if not isfinite(predicted) or predicted < minimum:
        raise ValueError("predicted baseline must be finite and at least the explicit minimum")
    factor = supplied / predicted
    if not isfinite(factor) or factor <= 0:
        raise ValueError("baseline scale factor exceeds the finite positive numerical range")
    return {
        "method": "external-camera-baseline-v1",
        "length_unit": LengthUnit.METER.value,
        "image_ids": list(ids),
        "anchor_image_id": ids[0],
        "anchor_world_center": list(origin),
        "supplied_baseline_m": supplied,
        "predicted_baseline_m": predicted,
        "minimum_predicted_baseline_m": minimum,
        "scale_factor": factor,
        "measurement_source": measurement_source.strip(),
        "scale_input": "externally supplied camera-centre distance in metres",
        "depth_or_pointmap_used_for_scale_estimation": False,
        "fitted_rotation_or_translation": False,
        "metric_scale_verified": False,
        "physical_scale_verified": False,
    }


def scale_world_from_camera(
    world_from_camera, *, scale_factor, anchor_world_from_camera,
) -> tuple[tuple[float, ...], ...]:
    """Scale a camera centre about the anchor centre, preserving its rotation.

    ``C' = C_anchor + scale_factor * (C - C_anchor)``. The same transform must
    be applied to every world point and every camera in the reconstruction.
    """
    factor = _positive_scalar(scale_factor, "scale_factor")
    pose = validate_world_from_camera(world_from_camera)
    anchor = validate_world_from_camera(anchor_world_from_camera)
    if factor == 1:
        return pose
    origin = _centre(anchor)
    centre = tuple(origin[i] + factor * (pose[i][3] - origin[i]) for i in range(3))
    if not all(isfinite(value) for value in centre):
        raise ValueError("scaled camera centre exceeds the finite numerical range")
    return tuple(tuple(centre[row] if column == 3 and row < 3 else value
                       for column, value in enumerate(values))
                 for row, values in enumerate(pose))


def _numeric_array(value, name):
    import numpy as np

    try:
        array = np.asarray(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must contain real numeric values") from exc
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numeric values")
    # Integer/float32 inputs also compute in float64. Do not modify or alias any
    # caller-owned storage. Existing unavailable values remain unavailable.
    with np.errstate(over="raise", invalid="ignore"):
        try:
            result = array.astype(np.float64, copy=True)
        except FloatingPointError as exc:
            raise ValueError(f"{name} exceeds the finite numerical range") from exc
    if np.any(np.isfinite(array) & ~np.isfinite(result)):
        raise ValueError(f"{name} exceeds the finite numerical range")
    return result


def scale_world_points(points, *, scale_factor, anchor_world_from_camera):
    """Return a fresh float64 N×3 or H×W×3 world point array about one centre.

    Existing NaN/inf components remain unavailable; no validity mask is changed.
    Overflow of an originally finite component fails instead of creating an
    unreported invalid observation. No resampling, ray replacement, or fitting
    is performed.
    """
    import numpy as np

    factor = _positive_scalar(scale_factor, "scale_factor")
    anchor = validate_world_from_camera(anchor_world_from_camera)
    values = _numeric_array(points, "world points")
    if (values.ndim not in (2, 3) or values.shape[-1] != 3
            or any(size == 0 for size in values.shape[:-1])):
        raise ValueError("world points must have nonempty N x 3 or H x W x 3 shape")
    if factor == 1:
        return values
    origin = np.asarray(_centre(anchor), dtype=np.float64)
    with np.errstate(over="raise", invalid="ignore", under="ignore"):
        try:
            transformed = origin + factor * (values - origin)
        except FloatingPointError as exc:
            raise ValueError("scaled world points exceed the finite numerical range") from exc
    if np.any(np.isfinite(values) & ~np.isfinite(transformed)):
        raise ValueError("scaled world points exceed the finite numerical range")
    return transformed


def _scaled_depth(value, factor):
    import numpy as np

    depth = _numeric_array(value, "depth")
    if factor == 1:
        return depth
    with np.errstate(over="raise", invalid="ignore", under="ignore"):
        try:
            scaled = depth * factor
        except FloatingPointError as exc:
            raise ValueError("scaled depth exceeds the finite numerical range") from exc
    if np.any(np.isfinite(depth) & ~np.isfinite(scaled)):
        raise ValueError("scaled depth exceeds the finite numerical range")
    return scaled


def _copy_observation_field(value, name):
    import numpy as np

    if value is None:
        return None
    try:
        array = np.array(value, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric observations") from exc
    if array.dtype.kind not in "buif":
        raise ValueError(f"{name} must contain numeric observations")
    if name == "confidence":
        if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
            raise ValueError("confidence must be finite and in [0, 1]")
    elif not np.all((array == 0) | (array == 1)):
        raise ValueError("valid_mask must contain boolean or numeric 0/1 values")
    return array


def calibrate_from_baseline(
    batch: ReconstructionBatch,
    *,
    baseline_m,
    image_ids,
    measurement_source: str,
    minimum_predicted_baseline_m=1e-6,
) -> ReconstructionBatch:
    """Copy a world/metre batch using one explicit camera-baseline constraint.

    All views receive one factor: camera depth is multiplied by it, and world
    point maps and camera centres are scaled about ``image_ids[0]``'s centre.
    Rotations, intrinsics, confidence, masks, image IDs, ordering and the original
    input metadata are retained. No depth convention is converted. Array fields
    and metadata are copied; caller-owned data are not changed.

    Explicit metre units, camera-frame depth, world point maps and rigid poses
    are required for every view. Existing unavailable depth/point components are
    retained. A supplied baseline is an input constraint, not certification:
    ``metric_scale_verified`` is false even if it was true on the input batch.
    """
    if not isinstance(batch, ReconstructionBatch):
        raise ValueError("batch must be a ReconstructionBatch")
    if batch.coordinate_frame is not CoordinateFrame.WORLD:
        raise ValueError("baseline calibration requires a shared world-coordinate batch")
    if batch.length_unit is not LengthUnit.METER:
        raise ValueError("baseline calibration requires explicit metre units")
    ids = _image_pair(image_ids)
    by_id = {view.image_id: view for view in batch.views}
    if any(image_id not in by_id for image_id in ids):
        raise ValueError("calibration image_ids must occur in the prediction batch")
    for view in batch.views:
        if view.depth_frame is not CoordinateFrame.CAMERA:
            raise ValueError("baseline calibration requires camera-frame depth in every view")
        if view.pointmap is None or view.pointmap_frame is not CoordinateFrame.WORLD:
            raise ValueError("baseline calibration requires world point maps in every view")
        if view.world_from_camera is None:
            raise ValueError("baseline calibration requires world_from_camera in every view")
        validate_world_from_camera(view.world_from_camera)
    anchor = by_id[ids[0]].world_from_camera
    audit = baseline_scale_factor(
        anchor, by_id[ids[1]].world_from_camera,
        baseline_m=baseline_m, image_ids=ids, measurement_source=measurement_source,
        minimum_predicted_baseline_m=minimum_predicted_baseline_m,
    )
    factor = audit["scale_factor"]
    views = tuple(replace(
        view,
        depth=_scaled_depth(view.depth, factor),
        pointmap=scale_world_points(
            view.pointmap, scale_factor=factor, anchor_world_from_camera=anchor,
        ),
        world_from_camera=scale_world_from_camera(
            view.world_from_camera, scale_factor=factor, anchor_world_from_camera=anchor,
        ),
        confidence=_copy_observation_field(view.confidence, "confidence"),
        valid_mask=_copy_observation_field(view.valid_mask, "valid_mask"),
    ) for view in batch.views)
    metadata = deepcopy(dict(batch.metadata))
    audit.update({
        "source_backend": batch.backend,
        "source_length_unit": batch.length_unit.value,
        "source_metric_scale_source": metadata.get("metric_scale_source"),
        "source_metric_scale_verified": metadata.get("metric_scale_verified", False),
        "source_physical_scale_verified": metadata.get("physical_scale_verified", False),
        "previous_calibration": metadata.get("metric_scale_calibration"),
        "geometry_transform": "X'=C_anchor+s*(X-C_anchor); C'=C_anchor+s*(C-C_anchor)",
        "rotation_intrinsics_confidence_and_masks_preserved": True,
    })
    metadata["metric_scale_source"] = "externally supplied camera-baseline length"
    metadata["metric_scale_verified"] = False
    metadata["physical_scale_verified"] = False
    metadata["metric_scale_calibration"] = audit
    return ReconstructionBatch(
        backend=batch.backend,
        coordinate_frame=batch.coordinate_frame,
        length_unit=LengthUnit.METER,
        views=views,
        metadata=metadata,
    )
