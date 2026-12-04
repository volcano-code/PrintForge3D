"""Fixed-observation geometry comparisons and evaluator-only residuals.

Reference rays and poses are used only to describe errors. No decomposition
component is returned as corrected geometry, and signed energy cross terms
are retained instead of assigning causal percentages to coupled errors.
"""
from __future__ import annotations

import hashlib
import math

from printforge.datasets.tum_scenes import SCENE_IDS
from printforge.evaluation.captured_summary import _indexed_view, _scalar_metrics
from printforge.evaluation.geometric_protocol import (
    FAMILIES,
    STAGES,
    geometric_protocol,
    geometric_scenarios,
)
from printforge.evaluation.model_diagnostics import (
    depth_bias_diagnostics,
    relative_pose_diagnostics,
)
from printforge.foundation_models.contracts import validate_world_from_camera

_COMPONENTS = ("local_shape", "rotation", "translation")
_CAMERA_MOMENTS = (
    "total_mse_m2", "radial_mse_m2", "transverse_mse_m2",
    "radial_signed_bias_m", "twice_radial_transverse_cross_m2",
)


def _residual_report(count, camera, anchor, depth_consistency=None):
    """Turn additive first/second moments into one small, JSON-safe report."""
    def check_finite(value):
        if isinstance(value, dict):
            for item in value.values():
                check_finite(item)
        elif isinstance(value, list):
            for item in value:
                check_finite(item)
        elif isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError("residual moments exceed the finite numerical range")

    check_finite([camera, anchor, depth_consistency])
    camera = dict(camera)
    for component in ("total", "radial", "transverse"):
        camera[f"{component}_rmse_m"] = math.sqrt(camera[f"{component}_mse_m2"])
    camera["component_energy_sum_m2"] = camera["radial_mse_m2"] + camera["transverse_mse_m2"]
    camera["energy_closure_error_m2"] = camera["total_mse_m2"] - (
        camera["component_energy_sum_m2"] + camera["twice_radial_transverse_cross_m2"]
    )
    camera.update({
        "basis": "unit original sensor reference ray at each paired pixel",
        "radial_is_camera_z": False,
        "radial_definition": "dot(prediction-reference, unit reference ray)",
        "transverse_definition": "prediction-reference minus its radial projection",
        "signed_error_convention": "predicted camera XYZ minus sensor camera XYZ",
    })
    anchor = dict(anchor)
    gram = anchor["gram_matrix_m2"]
    anchor["component_order"] = list(_COMPONENTS)
    anchor["component_mse_m2"] = {name: gram[i][i] for i, name in enumerate(_COMPONENTS)}
    anchor["component_rmse_m"] = {
        name: math.sqrt(value) for name, value in anchor["component_mse_m2"].items()
    }
    anchor["signed_cross_terms_m2"] = {
        f"{first}__{second}": 2 * gram[i][j]
        for i, first in enumerate(_COMPONENTS)
        for j, second in enumerate(_COMPONENTS) if i < j
    }
    anchor["component_energy_sum_m2"] = math.fsum(anchor["component_mse_m2"].values())
    anchor["signed_cross_energy_sum_m2"] = math.fsum(anchor["signed_cross_terms_m2"].values())
    anchor["reconstructed_mse_m2"] = (
        anchor["component_energy_sum_m2"] + anchor["signed_cross_energy_sum_m2"]
    )
    anchor["energy_closure_error_m2"] = anchor["total_mse_m2"] - anchor["reconstructed_mse_m2"]
    anchor["total_rmse_m"] = math.sqrt(anchor["total_mse_m2"])
    anchor.update({
        "origin_frame_index": 0,
        "local_shape_definition": "R_pred_relative @ (p_pred_camera - p_ref_camera)",
        "rotation_definition": "(R_pred_relative - R_ref_relative) @ p_ref_camera",
        "translation_definition": "t_pred_relative - t_ref_relative",
        "relative_transform": "retained camera0 rotation transpose times retained view transform",
        "rotation_orthogonalization_applied": False,
        "gram_definition": "mean dot product of component vectors; diagonal and cross terms in m²",
        "cross_terms_include_factor_two": True,
        "signed_error_convention": (
            "predicted anchor-camera point minus reference anchor-camera point"
        ),
    })
    for report in (camera, anchor):
        scale = max(1.0, report["total_mse_m2"], report["component_energy_sum_m2"])
        if abs(report["energy_closure_error_m2"]) > 1e-10 * scale:
            raise ValueError("residual squared-error decomposition does not close")
    return {
        "paired_valid_pixels": count, "camera": camera, "anchor": anchor,
        "depth_point_z_consistency": depth_consistency,
        "reference_use": "evaluator-only sensor rays, depths and poses; no production correction",
        "interpretation": "exact algebraic decomposition; coupled terms are not causal percentages",
        "scale_or_pose_fit_applied_by_evaluator": False,
    }


def residual_decomposition(
    reference_points, prediction_points, reference_pose, prediction_pose,
    reference_origin, prediction_origin, mask, *, prediction_depth=None,
):
    """Describe one view on an already frozen valid-pair mask.

    The camera split is orthogonal along-ray/transverse error, not depth/ray
    causation. The anchor split retains local shape, relative rotation, relative
    translation and every signed cross term. All transforms match the retained
    camera-zero convention used by observed-surface evaluation.
    """
    import numpy as np

    try:
        reference = np.asarray(reference_points, dtype=np.float64)
        prediction = np.asarray(prediction_points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("residual points must be matching numeric XYZ arrays") from exc
    if (reference.ndim not in (2, 3) or reference.shape[-1] != 3
            or reference.shape != prediction.shape or not reference.size):
        raise ValueError("residual points must be matching nonempty N x 3 or H x W x 3 arrays")
    mask = np.asarray(mask)
    if (mask.shape != reference.shape[:-1] or mask.dtype.kind not in "buif"
            or not np.isin(mask, [False, True]).all()):
        raise ValueError("residual mask must match points and contain boolean or zero/one")
    mask = mask.astype(bool)
    reference, prediction = reference[mask], prediction[mask]
    if not reference.size:
        raise ValueError("residual decomposition requires at least one frozen valid pair")
    if (not np.isfinite(reference).all() or not np.isfinite(prediction).all()
            or (reference[:, 2] <= 0).any() or (prediction[:, 2] <= 0).any()):
        raise ValueError("frozen residual pairs must contain finite positive-camera-Z points")
    checked = [np.asarray(validate_world_from_camera(pose), dtype=np.float64)
               for pose in (reference_pose, prediction_pose, reference_origin, prediction_origin)]
    ref_pose, pred_pose, ref_origin, pred_origin = checked
    ref_rotation = ref_origin[:3, :3].T @ ref_pose[:3, :3]
    pred_rotation = pred_origin[:3, :3].T @ pred_pose[:3, :3]
    ref_translation = ref_origin[:3, :3].T @ (ref_pose[:3, 3] - ref_origin[:3, 3])
    pred_translation = pred_origin[:3, :3].T @ (pred_pose[:3, 3] - pred_origin[:3, 3])
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            error = prediction - reference
            unit_ray = reference / np.linalg.norm(reference, axis=1)[:, None]
            radial = np.einsum("ij,ij->i", error, unit_ray)
            radial_vector = radial[:, None] * unit_ray
            transverse = error - radial_vector
            camera_dot = np.einsum("ij,ij->i", radial_vector, transverse)
            camera = {
                "total_mse_m2": float(np.mean(np.einsum("ij,ij->i", error, error))),
                "radial_mse_m2": float(np.mean(radial ** 2)),
                "transverse_mse_m2": float(np.mean(np.einsum(
                    "ij,ij->i", transverse, transverse,
                ))),
                "radial_signed_bias_m": float(np.mean(radial)),
                "twice_radial_transverse_cross_m2": float(2 * np.mean(camera_dot)),
                "maximum_abs_radial_transverse_dot_m2": float(np.max(np.abs(camera_dot))),
            }
            maximum_error_squared = float(np.max(np.einsum("ij,ij->i", error, error)))
            if (camera["maximum_abs_radial_transverse_dot_m2"]
                    > 1e-10 * max(1.0, maximum_error_squared)):
                raise ValueError("camera radial/transverse residuals are not orthogonal")
            components = np.stack((
                error @ pred_rotation.T,
                reference @ (pred_rotation - ref_rotation).T,
                np.broadcast_to(pred_translation - ref_translation, reference.shape),
            ), axis=1)
            ref_anchor = reference @ ref_rotation.T + ref_translation
            pred_anchor = prediction @ pred_rotation.T + pred_translation
            anchor_error = pred_anchor - ref_anchor
            vector_closure = np.linalg.norm(anchor_error - np.sum(components, axis=1), axis=1)
            gram = np.einsum("nac,nbc->ab", components, components) / len(reference)
            anchor = {
                "gram_matrix_m2": gram.tolist(),
                "total_mse_m2": float(np.mean(np.einsum(
                    "ij,ij->i", anchor_error, anchor_error,
                ))),
                "mean_signed_error_xyz_m": np.mean(anchor_error, axis=0).tolist(),
                "maximum_vector_closure_error_m": float(np.max(vector_closure)),
            }
            magnitude = max(1.0, float(np.max(np.abs(ref_anchor))),
                            float(np.max(np.abs(pred_anchor))), float(np.max(np.abs(components))))
            if anchor["maximum_vector_closure_error_m"] > 1e-10 * magnitude:
                raise ValueError("anchor residual vectors do not close")
            depth_consistency = None
            if prediction_depth is not None:
                depth = np.asarray(prediction_depth, dtype=np.float64)
                if depth.shape != mask.shape:
                    raise ValueError("stored prediction depth must match the frozen residual mask")
                depth = depth[mask]
                if not np.isfinite(depth).all() or (depth <= 0).any():
                    raise ValueError("stored prediction depth must be valid on every frozen pair")
                difference = prediction[:, 2] - depth
                depth_consistency = {
                    "mean_signed_m": float(np.mean(difference)),
                    "mse_m2": float(np.mean(difference ** 2)),
                    "maximum_absolute_m": float(np.max(np.abs(difference))),
                    "definition": "camera point Z minus retained model camera-Z depth",
                }
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("residual decomposition exceeds the finite numerical range") from exc
    if depth_consistency is not None:
        depth_consistency["rmse_m"] = math.sqrt(depth_consistency["mse_m2"])
    return _residual_report(len(reference), camera, anchor, depth_consistency)


def _pool_residuals(reports):
    count = sum(report["paired_valid_pixels"] for report in reports)

    def mean(section, key):
        return math.fsum(report["paired_valid_pixels"] * report[section][key]
                         for report in reports) / count

    camera = {key: mean("camera", key) for key in _CAMERA_MOMENTS}
    camera["maximum_abs_radial_transverse_dot_m2"] = max(
        report["camera"]["maximum_abs_radial_transverse_dot_m2"] for report in reports
    )
    anchor = {
        "gram_matrix_m2": [[math.fsum(
            report["paired_valid_pixels"] * report["anchor"]["gram_matrix_m2"][i][j]
            for report in reports
        ) / count for j in range(3)] for i in range(3)],
        "total_mse_m2": mean("anchor", "total_mse_m2"),
        "mean_signed_error_xyz_m": [math.fsum(
            report["paired_valid_pixels"] * report["anchor"]["mean_signed_error_xyz_m"][axis]
            for report in reports
        ) / count for axis in range(3)],
        "maximum_vector_closure_error_m": max(
            report["anchor"]["maximum_vector_closure_error_m"] for report in reports
        ),
    }
    depth = None
    if all(report["depth_point_z_consistency"] is not None for report in reports):
        depth = {key: mean("depth_point_z_consistency", key)
                 for key in ("mean_signed_m", "mse_m2")}
        depth.update({
            "rmse_m": math.sqrt(depth["mse_m2"]),
            "maximum_absolute_m": max(report["depth_point_z_consistency"]["maximum_absolute_m"]
                                      for report in reports),
            "definition": "camera point Z minus retained model camera-Z depth",
        })
    result = _residual_report(count, camera, anchor, depth)
    result["aggregation"] = "pooled valid pixel pairs; squared errors pooled before square root"
    result["view_count"] = len(reports)
    return result


def _study(experiment):
    if experiment == "geometric":
        return geometric_protocol()
    if experiment == "track":
        from printforge.evaluation.track_protocol import track_protocol

        return track_protocol()
    if experiment == "spatial":
        from printforge.evaluation.spatial_protocol import spatial_protocol

        return spatial_protocol()
    raise ValueError("unknown fixed geometry experiment")


def _scenario_specs(experiment="geometric"):
    if experiment == "geometric":
        scenarios = geometric_scenarios()
    else:
        scenarios = _study(experiment)["scenarios"]
    return {spec["scenario_id"]: spec for spec in scenarios}


def _prediction_valid(view):
    import numpy as np

    return (view["mask"].astype(bool) & np.isfinite(view["prediction"])
            & (view["prediction"] > 0)
            & np.isfinite(view["prediction_points"]).all(axis=-1)
            & (view["prediction_points"][:, 2] > 0))


def _validate_stage_domains(indexed, *, stages=STAGES):
    """A refinement cannot improve a score by deleting an observation."""
    import numpy as np

    for family in FAMILIES:
        control = indexed[f"{family}_learned_518_4v"]
        for stage in stages:
            treatment = indexed[f"{family}_{stage}_518_4v"]
            for ref, pred in zip(control, treatment, strict=True):
                if not np.array_equal(ref["ids"], pred["ids"]):
                    raise ValueError("each refinement stage must retain its source pixel-ID set")
                if not np.array_equal(ref["mask"], pred["mask"]):
                    raise ValueError("each refinement stage must retain its source validity mask")
                if not np.array_equal(_prediction_valid(ref), _prediction_valid(pred)):
                    raise ValueError("refinement changed validity on the fixed source observations")
                if any(not np.array_equal(ref[key], pred[key], equal_nan=True)
                       for key in ("reference", "reference_points", "reference_pose")):
                    raise ValueError(
                        "refinement stages contain inconsistent sensor reference geometry"
                    )


def _cloud(points, poses, ids, masks, *, anchor, frames, original_width):
    import numpy as np

    from printforge.evaluation.captured_geometry import sampled_anchor_cloud

    surface = geometric_protocol()["observed_surface"]
    cloud, audit = sampled_anchor_cloud(
        [np.array([[[0., 0., 1.]]])] + [point.reshape(1, -1, 3) for point in points],
        [anchor] + poses,
        [np.zeros((1, 1), dtype=np.int64)] + [value.reshape(1, -1) for value in ids],
        [np.zeros((1, 1), dtype=bool)] + [mask.reshape(1, -1) for mask in masks],
        original_width=original_width, stride=surface["raw_pixel_stride"],
        max_points=surface["maximum_points_per_cloud"],
    )
    audit.update(origin_frame_index=0, contributing_frame_indices=list(frames),
                 first_entry_is_masked_origin_placeholder=True)
    return cloud, audit


def _annotate(result, spec, *, depth_changed, points_changed, poses_changed):
    baseline = spec["family"] == "baseline"
    scale = "one supplied RGB-time camera baseline length" if baseline else "none"
    pose_scale = scale
    depth_configured = spec.get("depth_calibration_configured", spec["stage"] == "sparse_depth")
    if depth_configured and depth_changed:
        scale = ((scale + "; " if baseline else "")
                 + "per-view RGB-triangulated landmark depth scale")

    def annotate(value, corrected):
        if isinstance(value, dict):
            if "scale_alignment" in value:
                value["scale_alignment"] = scale
            if "prediction_correction_applied" in value:
                value["prediction_correction_applied"] = corrected
            for item in value.values():
                annotate(item, corrected)
        elif isinstance(value, list):
            for item in value:
                annotate(item, corrected)

    for name in ("individual_mask", "all_case_common_mask"):
        annotate(result[name], baseline or depth_changed)
        result[name]["scale_alignment"] = scale
        result[name]["prediction_correction_applied"] = baseline or depth_changed
    for name in ("individual_camera_points", "common_camera_points"):
        annotate(result[name], baseline or points_changed)
        result[name]["scale_alignment"] = scale
        result[name]["prediction_correction_applied"] = baseline or points_changed
    result["relative_pose"]["scale_alignment"] = pose_scale
    result["relative_pose"]["rgb_track_depth_scale_applied_to_poses"] = False
    result["relative_pose"]["declared_pose_replacement_stage"] = (
        spec["stage"] if spec.get("pose_replacement",
                                    spec["stage"] in {"hard_pair", "sparse_pose", "sparse_depth"})
        else None
    )
    result["observed_surface"]["scale_alignment"] = scale
    result["observed_surface_sampling"]["prediction"]["scale_alignment"] = scale
    result["constraint"] = {
        "family": spec["family"], "stage": spec["stage"],
        "reference_derived_simulated_input": True,
        "simulated_inputs_are_independent_measurements": False,
        "baseline_calibration_frames": spec["baseline_calibration_frame_indices"],
        "pose_input_frames": spec["pose_input_frame_indices"],
        "scale_operation_after_inference": scale,
        "changed_from_family_learned": {
            "depth": depth_changed, "camera_points": points_changed, "poses": poses_changed,
        },
        "rgb_track_depth_calibration_configured": depth_configured,
        "application_and_fallback_details": "retained per-view production refinement audits",
        "depth_or_point_reference_fit": False, "reference_pose_fit": False,
        "metric_scale_verified": False,
    }


def exact_geometric_comparison(
    scenario_views, *, secondary=False, original_width=640, experiment="geometric",
):
    """Compare a complete named, frozen four-view study on identical observations."""
    import numpy as np

    from printforge.evaluation.captured_geometry import (
        observed_surface_diagnostics,
        paired_point_diagnostics,
    )

    protocol = _study(experiment)
    specs = _scenario_specs(experiment)
    if set(scenario_views) != set(specs):
        raise ValueError("complete fixed geometric scenario inventory is required")
    if any(len(scenario_views[name]) != spec["view_count"] for name, spec in specs.items()):
        raise ValueError("geometric scenario view count differs from its fixed four-view source")
    indexed = {name: [_indexed_view(view) for view in scenario_views[name]] for name in specs}
    _validate_stage_domains(indexed, stages=tuple(protocol["stages"]))
    names, frames = list(specs), (2, 3) if secondary else (0, 1)
    reference_origin = indexed[names[0]][0]["reference_pose"]
    if any(not np.array_equal(indexed[name][0]["reference_pose"], reference_origin)
           for name in names):
        raise ValueError("original camera-zero sensor poses differ across scenarios")
    aligned = {name: [] for name in names}
    ids_by_frame, reference_masks, shared_masks, domains = [], [], [], []
    maximum = geometric_protocol()["reference_max_depth_m"]
    for frame in frames:
        ids = indexed[names[0]][frame]["ids"]
        for family in FAMILIES[1:]:
            ids = np.intersect1d(ids, indexed[f"{family}_learned_518_4v"][frame]["ids"],
                                 assume_unique=True)
        if not ids.size:
            raise ValueError("geometric sources have no common original sensor samples")
        first, source_masks = None, []
        for name, spec in specs.items():
            view = indexed[name][frame]
            positions = np.searchsorted(view["ids"], ids)
            selected = {key: view[key][positions] for key in (
                "reference", "prediction", "mask", "reference_points", "prediction_points",
            )}
            selected.update({key: view[key] for key in ("reference_pose", "prediction_pose")})
            if first is None:
                first = selected
            elif any(not np.array_equal(first[key], selected[key], equal_nan=True)
                     for key in ("reference", "reference_points", "reference_pose")):
                raise ValueError(
                    "same original pixels contain inconsistent sensor geometry or poses"
                )
            selected["own_mask"] = _prediction_valid(selected)
            if spec["stage"] == "learned":
                source_masks.append(selected["own_mask"])
            aligned[name].append(selected)
        reference_mask = (first["reference"] > 0) & (first["reference"] <= maximum)
        if (not np.isfinite(first["reference_points"][reference_mask]).all()
                or (first["reference_points"][reference_mask, 2] <= 0).any()):
            raise ValueError("valid reference sample contains unavailable camera points")
        shared = np.logical_and.reduce(source_masks)
        count, pairs = int(reference_mask.sum()), int((shared & reference_mask).sum())
        if not pairs:
            raise ValueError("every evaluated frame requires shared valid sensor/prediction pairs")
        domains.append({
            "frame_index": frame, "common_sample_pixels": int(ids.size),
            "native_sample_pixels_by_case": {
                name: int(indexed[name][frame]["ids"].size) for name in names
            },
            "sensor_valid_common_sample_pixels": count,
            "all_case_valid_prediction_pixels": pairs,
            "all_case_prediction_coverage": pairs / count,
            "sample_ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
            "source_common_prediction_mask_sha256": hashlib.sha256(
                shared.astype("uint8").tobytes(),
            ).hexdigest(),
            "sensor_valid_mask_sha256": hashlib.sha256(
                reference_mask.astype("uint8").tobytes(),
            ).hexdigest(),
            "mask_hash_encoding": "one uint8 0/1 per sorted common original pixel ID",
            "refinement_stage_masks_equal_source": True,
        })
        ids_by_frame.append(ids)
        reference_masks.append(reference_mask)
        shared_masks.append(shared)
    reference_views = aligned[names[0]]
    ref_depth = np.concatenate([view["reference"] for view in reference_views])
    ref_points = np.concatenate([view["reference_points"] for view in reference_views])
    ref_poses = [view["reference_pose"] for view in reference_views]
    shared_mask = np.concatenate(shared_masks)
    reference_cloud, reference_audit = _cloud(
        [view["reference_points"] for view in reference_views], ref_poses,
        ids_by_frame, reference_masks, anchor=reference_origin,
        frames=frames, original_width=original_width,
    )
    results = {}
    for name, spec in specs.items():
        views = aligned[name]
        depth = np.concatenate([view["prediction"] for view in views])
        points = np.concatenate([view["prediction_points"] for view in views])
        own = np.concatenate([view["own_mask"] for view in views])
        poses = [view["prediction_pose"] for view in views]
        origin = indexed[name][0]["prediction_pose"]
        prediction_cloud, prediction_audit = _cloud(
            [view["prediction_points"] for view in views], poses, ids_by_frame,
            [shared & ref for shared, ref in zip(shared_masks, reference_masks, strict=True)],
            anchor=origin, frames=frames, original_width=original_width,
        )
        pose_refs = [reference_origin] + ref_poses if secondary else ref_poses
        pose_preds = [origin] + poses if secondary else poses
        residuals = []
        for frame, view, shared, ref in zip(
            frames, views, shared_masks, reference_masks, strict=True,
        ):
            residuals.append({
                "frame_index": frame,
                **residual_decomposition(
                    view["reference_points"], view["prediction_points"],
                    view["reference_pose"], view["prediction_pose"], reference_origin, origin,
                    shared & ref, prediction_depth=view["prediction"],
                ),
            })
        result = {
            "individual_mask": depth_bias_diagnostics(
                ref_depth.reshape(1, -1), depth.reshape(1, -1), own.reshape(1, -1),
                max_reference_m=maximum,
            ),
            "all_case_common_mask": depth_bias_diagnostics(
                ref_depth.reshape(1, -1), depth.reshape(1, -1), shared_mask.reshape(1, -1),
                max_reference_m=maximum,
            ),
            "individual_camera_points": paired_point_diagnostics(
                ref_points, points, own, max_reference_m=maximum,
            ),
            "common_camera_points": paired_point_diagnostics(
                ref_points, points, shared_mask, max_reference_m=maximum,
            ),
            "relative_pose": relative_pose_diagnostics(pose_refs, pose_preds),
            "observed_surface": observed_surface_diagnostics(
                reference_cloud, prediction_cloud,
                thresholds_m=geometric_protocol()["observed_surface"]["thresholds_m"],
            ),
            "observed_surface_sampling": {
                "reference": reference_audit, "prediction": prediction_audit,
                "reference_mask": "all sensor-valid samples in the common original-pixel domain",
                "prediction_mask": "frozen source-common validity intersected with sensor validity",
            },
            "residual_decomposition": {"per_view": residuals, "pooled": _pool_residuals(residuals)},
            "motion_interpretation": (
                "cameras 2/3 have no supplied external poses; "
                "their RGB may support PnP/depth calibration"
                if secondary else "supplied-pair diagnostic; not independent quality acceptance"
            ),
        }
        result["relative_pose"]["evaluated_original_frame_indices"] = list(frames)
        control = indexed[f"{spec['family']}_learned_518_4v"]

        def changed(key):
            return any(not np.array_equal(control[frame][key], indexed[name][frame][key],
                                          equal_nan=True) for frame in frames)

        _annotate(result, spec, depth_changed=changed("prediction"),
                  points_changed=changed("prediction_points"),
                  poses_changed=changed("prediction_pose"))
        results[name] = result
    return {
        "evaluated_frame_indices": list(frames), "origin_frame_index": 0,
        "frames_not_supplied_as_pose_inputs": secondary,
        "evaluated_rgb_frames_are_model_inputs": True,
        "frame_domains": domains, "cases": results,
        "contrasts": _contrasts({name: scalar_geometric_metrics(value)
                                 for name, value in results.items()}, experiment=experiment),
        "sampling_alignment": "same original sensor pixel IDs; no reference interpolation",
        "pose_alignment": "own original camera zero; no reference-fitted rotation or translation",
        "mask_policy": "source-common mask frozen before all refinement stages",
        "dense_sensor_depth_or_xyz_used_for_production_corrections": False,
        "additional_view_reference_poses_used_for_production_corrections": False,
        "reference_derived_simulated_first_pair_inputs": True,
        "residual_reference_use": "evaluator only; no oracle correction candidate",
        "observed_surface_scope": "sampled visible sensor points, not full object or mesh quality",
        "source_family_contrasts_have_equal_model_input_budget": False,
        "training_holdout_established": False,
    }


def scalar_geometric_metrics(result):
    """Stable CSV/macro scalars, with squared-energy units in every key."""
    values = _scalar_metrics(result)
    residuals = result["residual_decomposition"]["pooled"]
    camera, anchor = residuals["camera"], residuals["anchor"]
    values.update({
        "camera_radial_rmse_m": camera["radial_rmse_m"],
        "camera_transverse_rmse_m": camera["transverse_rmse_m"],
        "camera_radial_mse_m2": camera["radial_mse_m2"],
        "camera_transverse_mse_m2": camera["transverse_mse_m2"],
        "camera_radial_signed_bias_m": camera["radial_signed_bias_m"],
        "anchor_total_rmse_m": anchor["total_rmse_m"],
        "anchor_total_mse_m2": anchor["total_mse_m2"],
        "anchor_cross_energy_sum_m2": anchor["signed_cross_energy_sum_m2"],
        "camera_energy_closure_error_m2": camera["energy_closure_error_m2"],
        "anchor_energy_closure_error_m2": anchor["energy_closure_error_m2"],
    })
    for name in _COMPONENTS:
        values[f"anchor_{name}_rmse_m"] = anchor["component_rmse_m"][name]
        values[f"anchor_{name}_mse_m2"] = anchor["component_mse_m2"][name]
    for pair, value in anchor["signed_cross_terms_m2"].items():
        values[f"anchor_cross_{pair}_m2"] = value
    if any(value is None or not math.isfinite(value) for value in values.values()):
        raise ValueError("complete geometric comparison requires finite scalar metrics")
    return values


def _contrasts(values, *, experiment="geometric"):
    if experiment != "geometric":
        pairs = [(p["kind"], p["control"], p["treatment"])
                 for p in _study(experiment)["contrasts"]]
    else:
        pairs = _default_contrast_pairs()
    return [{"contrast_kind": kind, "control": control, "treatment": treatment,
             "treatment_minus_control": {
                 key: values[treatment][key] - values[control][key] for key in values[control]
             }} for kind, control, treatment in pairs]


def _default_contrast_pairs():
    pairs = []
    for family in FAMILIES:
        for control, treatment in zip(STAGES[:-1], STAGES[1:], strict=True):
            pairs.append(("consecutive_stage", f"{family}_{control}_518_4v",
                          f"{family}_{treatment}_518_4v"))
    for stage in STAGES:
        pairs.append(("source_family", f"baseline_{stage}_518_4v",
                      f"native_metric_{stage}_518_4v"))
    return pairs


def aggregate_geometric_scenes(scenes, *, secondary=False, experiment="geometric"):
    """Preserve every stage and failure, weighting each fixed scene equally."""
    specs = _scenario_specs(experiment)
    if set(scenes) != set(SCENE_IDS):
        raise ValueError("geometric macro aggregation requires all three fixed scenes")
    if any(set(value["cases"]) != set(specs) for value in scenes.values()):
        raise ValueError("geometric macro aggregation requires every fixed scenario")
    frames = [2, 3] if secondary else [0, 1]
    if any(value["evaluated_frame_indices"] != frames for value in scenes.values()):
        raise ValueError("geometric macro aggregation cannot mix evaluated frame scopes")
    scalar = {scene: {name: scalar_geometric_metrics(value)
                      for name, value in result["cases"].items()}
              for scene, result in scenes.items()}
    means, ranges = {}, {}
    for name in specs:
        keys = scalar[SCENE_IDS[0]][name]
        means[name] = {key: math.fsum(scalar[scene][name][key] for scene in SCENE_IDS) / 3
                       for key in keys}
        ranges[name] = {key: {
            "minimum": min(scalar[scene][name][key] for scene in SCENE_IDS),
            "maximum": max(scalar[scene][name][key] for scene in SCENE_IDS),
            "values_by_scene": {scene: scalar[scene][name][key] for scene in SCENE_IDS},
        } for key in keys}
    return {
        "aggregation": "equal arithmetic mean of scene metrics; RMSE is mean scene RMSE",
        "residual_energy_aggregation": "mean scene MSE/cross energies; not squared macro RMSE",
        "scene_weights": {scene: 1 / 3 for scene in SCENE_IDS}, "scene_count": 3,
        "evaluated_frame_indices": frames, "macro_cases": means, "scene_ranges": ranges,
        "macro_contrasts": _contrasts(means, experiment=experiment),
        "uncertainty": "three descriptive public scenes; training overlap unknown",
    }
