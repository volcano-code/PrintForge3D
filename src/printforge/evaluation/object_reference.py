"""Paired object-reference diagnostics on explicit original-image pixel identities.

This evaluator never changes predictions or a fused surface. Its optional single
scale is fitted only on predeclared image blocks and is reported separately from
native metric errors. Nearest source-pixel IDs are discrete correspondences, not
exact continuous rays or additional observations when an input is upsampled.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from re import fullmatch
from typing import Any

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    CoordinateFrame,
    DepthConvention,
    LengthUnit,
    ReconstructionBatch,
    validate_world_from_camera,
)

SCHEMA = "printforge-paired-object-reference-v1"
CONDITIONS = ("full_frame", "mask_roi")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _hash(value, name):
    _require(isinstance(value, str) and fullmatch(r"[0-9a-f]{64}", value),
             f"{name} must be a lowercase SHA-256")
    return value


def _camera_matrix(camera):
    return [[camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]]


def _binary(value, shape, name):
    import numpy as np

    array = np.asarray(value)
    _require(array.shape == shape and array.dtype.kind in "buif",
             f"{name} must be a numeric mask matching the image")
    _require(np.isfinite(array).all() and np.isin(array, (0, 1)).all(),
             f"{name} must contain only boolean or 0/1 values")
    return array.astype(bool, copy=False)


@dataclass(frozen=True)
class ObjectReferenceView:
    """One reference camera-Z map, with units declared by the enclosing study.

    Hashes bind caller-verified source files; this in-memory object cannot itself
    attest that a decoded depth array was derived from those encoded bytes.
    ``world_from_camera`` translations use the same units as ``depth``.
    """

    image_id: str
    depth: Any
    valid_mask: Any
    intrinsics: CameraIntrinsics
    source_image_sha256: str
    source_mask_sha256: str
    depth_sha256: str
    world_from_camera: Any | None = None

    def __post_init__(self):
        import numpy as np

        _require(isinstance(self.image_id, str) and bool(self.image_id),
                 "reference image_id must be nonempty")
        _require(isinstance(self.intrinsics, CameraIntrinsics),
                 "reference intrinsics must be CameraIntrinsics")
        _require(self.intrinsics.model == "PINHOLE" and not any(self.intrinsics.distortion),
                 "reference requires an undistorted pinhole camera")
        depth = np.asarray(self.depth)
        shape = (self.intrinsics.height, self.intrinsics.width)
        _require(depth.shape == shape and depth.dtype.kind in "uif",
                 "reference depth must be a numeric array matching its camera")
        _binary(self.valid_mask, shape, "reference valid_mask")
        for field in ("source_image_sha256", "source_mask_sha256", "depth_sha256"):
            _hash(getattr(self, field), field)
        if self.world_from_camera is not None:
            object.__setattr__(self, "world_from_camera",
                               validate_world_from_camera(self.world_from_camera))


def _mapping(record, reference, prediction, index):
    import numpy as np

    _require(isinstance(record, Mapping), "original pixel chain must be a record")
    _require(record.get("schema_version") == "printforge-original-pixel-chain-v1",
             "unsupported original pixel chain")
    digest = _hash(record.get("chain_sha256"), "chain_sha256")
    unsealed = {key: value for key, value in record.items() if key != "chain_sha256"}
    _require(sha256(_json_bytes(unsealed)).hexdigest() == digest,
             "original pixel chain checksum differs")
    _require(type(record.get("source_index")) is int and record["source_index"] == index,
             "original pixel chain source index differs")
    _require(record.get("image_id") == reference.image_id == prediction.image_id,
             "reference/prediction/original-chain image order differs")
    _require(record.get("source_sha256") == reference.source_image_sha256,
             "original pixel chain image hash differs from reference")
    _require(record.get("source_mask_sha256") == reference.source_mask_sha256,
             "original pixel chain mask hash differs from reference")
    camera = reference.intrinsics
    _require(record.get("source_size_wh") == [camera.width, camera.height],
             "original pixel chain dimensions differ from reference")
    _require(record.get("output_size_wh") == [prediction.width, prediction.height],
             "original pixel chain dimensions differ from prediction")
    _require(record.get("original_intrinsics") == _camera_matrix(camera),
             "original pixel chain K differs from reference input K")
    axes = []
    for field, size, limit in (("source_x", prediction.width, camera.width),
                               ("source_y", prediction.height, camera.height)):
        values = np.asarray(record.get(field))
        _require(values.shape == (size,) and values.dtype.kind in "iu",
                 "original pixel axes must be integer vectors matching the model grid")
        _require((values >= 0).all() and (values < limit).all()
                 and (np.diff(values.astype(np.int64)) >= 0).all(),
                 "original pixel axes must be bounded and nondecreasing")
        axes.append(values.astype(np.int64))
    xs, ys = axes
    ids = ys[:, None] * camera.width + xs[None, :]
    _require(sha256(ids.astype("<i8").tobytes()).hexdigest()
             == record.get("raw_pixel_ids_sha256"), "original pixel ID checksum differs")
    return ids.reshape(-1)


def _xyz(camera, x, y, depth):
    import numpy as np

    return np.column_stack(((x - camera.cx) / camera.fx * depth,
                            (y - camera.cy) / camera.fy * depth, depth))


def _pose_to_anchor(first, current):
    import numpy as np

    first, current = np.asarray(first, dtype=np.float64), np.asarray(current, dtype=np.float64)
    # Rigid inverse is derived explicitly; the contract rejects scale/shear.
    rotation = first[:3, :3].T
    return rotation @ current[:3, :3], rotation @ (current[:3, 3] - first[:3, 3])


def _array_identity(array):
    import numpy as np

    values = np.ascontiguousarray(array)
    return {"dtype": values.dtype.str, "shape": list(values.shape),
            "sha256": sha256(values.tobytes()).hexdigest()}


def _ids_identity(ids):
    import numpy as np

    return sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def _sample_view(reference, prediction, mapping, index, *, unit_factor,
                 prediction_factor, block_size, reference_anchor, prediction_anchor):
    import numpy as np

    _require(prediction.depth_frame is CoordinateFrame.CAMERA
             and prediction.depth_convention is DepthConvention.CAMERA_Z,
             "reference evaluation requires camera-Z prediction depth")
    _require(prediction.intrinsics is not None and prediction.intrinsics.model == "PINHOLE"
             and not any(prediction.intrinsics.distortion),
             "reference evaluation requires predicted undistorted pinhole intrinsics")
    ids = _mapping(mapping, reference, prediction, index)
    unique_ids, representatives = np.unique(ids, return_index=True)
    camera = reference.intrinsics
    reference_depth = np.asarray(reference.depth)
    reference_mask = _binary(reference.valid_mask, reference_depth.shape, "reference valid_mask")
    reference_valid = reference_mask & np.isfinite(reference_depth) & (reference_depth > 0)
    sampled_valid_reference = reference_valid.reshape(-1)[unique_ids]
    unique_ids, representatives = (array[sampled_valid_reference]
                                    for array in (unique_ids, representatives))
    # Representatives were selected from all output pixels, before validity.
    # Picking a later valid duplicate would change coverage using model results.
    raw_depth = np.asarray(prediction.depth)
    _require(raw_depth.dtype.kind in "uif", "prediction depth must be numeric")
    model_mask = (np.ones(raw_depth.shape, dtype=bool) if prediction.valid_mask is None else
                  _binary(prediction.valid_mask, raw_depth.shape, "prediction valid_mask"))
    z_pred = raw_depth.reshape(-1)[representatives].astype(np.float64) * prediction_factor
    z_ref = reference_depth.reshape(-1)[unique_ids].astype(np.float64) * unit_factor
    declared_valid = model_mask.reshape(-1)[representatives]
    valid = declared_valid & np.isfinite(z_pred) & (z_pred > 0)
    x, y = unique_ids % camera.width, unique_ids // camera.width
    model_x, model_y = representatives % prediction.width, representatives // prediction.width
    fit = ((x // block_size + y // block_size + index) % 2) == 0
    pred_xyz = _xyz(prediction.intrinsics, model_x, model_y, z_pred)
    ref_xyz = _xyz(camera, x, y, z_ref)
    rows = {
        "original_pixel_ids": unique_ids.astype("<i8"),
        "model_flat_indices": representatives.astype("<i8"),
        "declared_model_valid": declared_valid,
        "prediction_valid": valid,
        "fit_partition": fit,
        "prediction_depth": z_pred,
        "reference_depth": z_ref,
        "prediction_camera_xyz": pred_xyz,
        "reference_camera_xyz": ref_xyz,
    }
    if reference_anchor is not None and prediction_anchor is not None:
        rr, rt = _pose_to_anchor(reference_anchor, reference.world_from_camera)
        pr, pt = _pose_to_anchor(prediction_anchor, prediction.world_from_camera)
        rows["reference_anchor_xyz"] = ref_xyz @ rr.T + rt * unit_factor
        rows["prediction_anchor_xyz"] = pred_xyz @ pr.T + pt * prediction_factor
    info = {
        "model_grid_pixels": int(ids.size),
        "original_pixel_ids_before_reference_validity": int(np.unique(ids).size),
        "duplicate_original_ids_not_counted_again": int(ids.size - np.unique(ids).size),
        "reference_foreground_pixels": int(reference_mask.sum()),
        "reference_valid_foreground_pixels": int(reference_valid.sum()),
        "own_reference_domain_count": int(unique_ids.size),
        "own_reference_domain_ids_sha256": _ids_identity(unique_ids),
        "own_fit_reference_count": int(fit.sum()),
        "own_eval_reference_count": int((~fit).sum()),
        "own_eval_prediction_valid_count": int((~fit & valid).sum()),
        "declared_invalid_representatives": int((~declared_valid).sum()),
        "nonfinite_or_nonpositive_depth_representatives":
            int((declared_valid & ~(np.isfinite(z_pred) & (z_pred > 0))).sum()),
        "sampling_fraction_of_reference_valid_foreground":
            None if not reference_valid.any() else float(unique_ids.size / reference_valid.sum()),
        "anchor_xyz_available": "prediction_anchor_xyz" in rows,
    }
    return rows, info


def _metrics(rows, indices, scale):
    import numpy as np

    count = int(len(indices))
    if count == 0:
        return {"status": "unavailable", "reason": "no_valid_evaluation_samples", "count": 0}
    pred_z = rows["prediction_depth"][indices] * scale
    ref_z = rows["reference_depth"][indices]
    difference = pred_z - ref_z
    absolute = np.abs(difference)
    relative = absolute / ref_z
    depth_rmse = float(np.sqrt(np.mean(difference * difference)))
    result = {
        "status": "evaluated", "count": count,
        "depth_mae": float(np.mean(absolute)), "depth_rmse": depth_rmse,
        "depth_absrel_mean": float(np.mean(relative)),
        "depth_absrel_p90": float(np.percentile(relative, 90)),
        "depth_nrmse_by_median_reference_z": depth_rmse / float(np.median(ref_z)),
    }
    for label in ("camera", "anchor"):
        name = f"prediction_{label}_xyz"
        if name not in rows:
            result.update({f"{label}_xyz_mae": None, f"{label}_xyz_rmse": None,
                           f"{label}_xyz_p90": None})
            continue
        delta = rows[name][indices] * scale - rows[f"reference_{label}_xyz"][indices]
        distance = np.linalg.norm(delta, axis=1)
        result.update({f"{label}_xyz_mae": float(distance.mean()),
                       f"{label}_xyz_rmse": float(np.sqrt(np.mean(distance * distance))),
                       f"{label}_xyz_p90": float(np.percentile(distance, 90))})
    _require(all(value is None or not isinstance(value, float) or math.isfinite(value)
                 for value in result.values()), "reference metrics overflowed finite arithmetic")
    return result


def _aggregate(rows, indices, per_view_metrics, scale):
    import numpy as np

    selected = [{key: value[pick] for key, value in view.items()}
                for view, pick in zip(rows, indices, strict=True)]
    keys = set.intersection(*(set(row) for row in selected))
    pooled = {key: np.concatenate([row[key] for row in selected]) for key in keys}
    count = len(pooled["original_pixel_ids"])
    result = {"pooled": _metrics(pooled, np.arange(count), scale)}
    available = [item for item in per_view_metrics if item["status"] == "evaluated"]
    macro = {"views_with_samples": len(available), "total_views": len(rows)}
    metric_keys = set.intersection(*(set(item) for item in available)) if available else set()
    for key in sorted(metric_keys - {"status", "count"}):
        values = [item[key] for item in available if item[key] is not None]
        macro[key] = float(np.mean(values)) if len(values) == len(available) else None
    result["equal_view_macro"] = macro
    return result


def _write_samples(path, arrays, metadata):
    import numpy as np

    path = Path(path)
    _require(path.parent.is_dir() and not path.exists() and not path.is_symlink(),
             "sample artifact needs an existing parent and a new output path")
    descriptor, name = tempfile.mkstemp(prefix=".paired-reference-", suffix=".npz", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, **arrays, metadata_json=np.asarray(
                _json_bytes(metadata).decode("utf-8")))
        # Publish without overwriting a concurrently created output or symlink.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"file": path.name, "size_bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes()).hexdigest()}


def evaluate_paired_object_reference(
    reference_views: Sequence[ObjectReferenceView],
    batches: Mapping[str, ReconstructionBatch],
    chained_mappings: Mapping[str, Sequence[Mapping]],
    *, reference_unit: str, meters_per_reference_unit: float | None = None,
    unit_evidence: str | None = None, block_size_px: int = 32,
    min_fit_per_view: int = 16, samples_output: str | Path | None = None,
) -> dict:
    """Score untouched native outputs and separately fitted heldout diagnostics.

    Each original pixel ID gets the first row-major model-grid representative
    before validity filtering. The two conditions fit on exactly the same valid
    shared IDs. A single scale per condition is the exponential of the median of
    per-view median log depth ratios. Every view must satisfy the frozen support
    minimum. Checkerboard evaluation blocks are disjoint from fitting blocks.
    """
    import numpy as np

    references = tuple(reference_views)
    _require(bool(references) and all(isinstance(v, ObjectReferenceView) for v in references),
             "reference_views must contain ObjectReferenceView values")
    _require(len({v.image_id for v in references}) == len(references),
             "reference image identities must be unique")
    _require(set(batches) == set(chained_mappings) == set(CONDITIONS),
             "paired reference evaluation requires full_frame and mask_roi")
    _require(type(block_size_px) is int and block_size_px > 0,
             "block_size_px must be a positive integer")
    _require(type(min_fit_per_view) is int and min_fit_per_view > 0,
             "min_fit_per_view must be a positive integer")
    _require(isinstance(reference_unit, str) and bool(reference_unit.strip()),
             "reference_unit must be explicit")
    metric_available = meters_per_reference_unit is not None
    if metric_available:
        _require(not isinstance(meters_per_reference_unit, bool)
                 and isinstance(meters_per_reference_unit, (int, float))
                 and math.isfinite(meters_per_reference_unit) and meters_per_reference_unit > 0,
                 "reference metre conversion must be finite and positive")
        _require(isinstance(unit_evidence, str) and bool(unit_evidence.strip()),
                 "native metric evaluation requires explicit reference-unit evidence")
    else:
        _require(unit_evidence is None, "unit evidence requires an explicit unit conversion")
    unit_factor = float(meters_per_reference_unit) if metric_available else 1.0
    output_unit = "meter" if metric_available else reference_unit
    samples, domains, identities = {}, {}, {}
    ref_anchor = (references[0].world_from_camera if all(
        v.world_from_camera is not None for v in references) else None)
    expected_order = tuple(v.image_id for v in references)
    expected_grids = None
    for condition in CONDITIONS:
        batch = batches[condition]
        _require(isinstance(batch, ReconstructionBatch), "paired predictions must be batches")
        _require(tuple(v.image_id for v in batch.views) == expected_order,
                 "prediction image order differs from references")
        _require(len(chained_mappings[condition]) == len(references),
                 "original pixel chains must cover every reference view")
        grids = tuple((v.width, v.height) for v in batch.views)
        _require(expected_grids is None or grids == expected_grids,
                 "paired predictions do not have the same per-view model-grid budget")
        expected_grids = grids
        _require(batch.length_unit in (LengthUnit.METER, LengthUnit.MILLIMETER),
                 "prediction length units must be explicitly convertible to metres")
        prediction_factor = 1.0 if batch.length_unit is LengthUnit.METER else 0.001
        anchor = (batch.views[0].world_from_camera if all(
            v.world_from_camera is not None for v in batch.views) else None)
        samples[condition], domains[condition] = [], []
        identities[condition] = []
        input_hashes = batch.metadata.get("input_sha256")
        upstream = batch.metadata.get("pixel_mappings")
        _require(isinstance(input_hashes, (list, tuple))
                 and len(input_hashes) == len(references),
                 "prediction batch requires ordered input hashes")
        _require(isinstance(upstream, (list, tuple)) and len(upstream) == len(references),
                 "prediction batch requires actual upstream pixel mappings")
        for index, (ref, pred, chain) in enumerate(zip(
                references, batch.views, chained_mappings[condition], strict=True)):
            _require(chain.get("prepared_source_sha256") == input_hashes[index],
                     "pixel chain prepared image differs from prediction input")
            _require(isinstance(upstream[index], Mapping)
                     and chain.get("upstream_mapping_sha256")
                     == upstream[index].get("mapping_sha256"),
                     "pixel chain upstream mapping differs from prediction record")
            rows, info = _sample_view(
                ref, pred, chain, index, unit_factor=unit_factor,
                prediction_factor=prediction_factor, block_size=block_size_px,
                reference_anchor=ref_anchor, prediction_anchor=anchor,
            )
            samples[condition].append(rows)
            domains[condition].append(info)
            identities[condition].append({"image_id": ref.image_id,
                                          "chain_sha256": chain["chain_sha256"],
                                          "source_image_sha256": ref.source_image_sha256,
                                          "source_mask_sha256": ref.source_mask_sha256,
                                          "reference_depth_sha256": ref.depth_sha256,
                                          "prediction_length_unit": batch.length_unit.value})
    common, fitting_log_medians = [], {name: [] for name in CONDITIONS}
    evaluation_indices = {name: {domain: [] for domain in
                                 ("own_domain", "shared_domain", "joint_valid_shared_domain")}
                          for name in CONDITIONS}
    for index, ref in enumerate(references):
        a, b = (samples[name][index] for name in CONDITIONS)
        ids, ai, bi = np.intersect1d(a["original_pixel_ids"], b["original_pixel_ids"],
                                   assume_unique=True, return_indices=True)
        _require(np.array_equal(a["reference_depth"][ai], b["reference_depth"][bi]),
                 "paired samples disagree on the same reference depth pixels")
        fit = a["fit_partition"][ai]
        _require(np.array_equal(fit, b["fit_partition"][bi]),
                 "paired samples disagree on the predeclared fit/evaluation split")
        joint_valid = a["prediction_valid"][ai] & b["prediction_valid"][bi]
        fitting = fit & joint_valid
        evaluation = ~fit & joint_valid
        info = {"image_id": ref.image_id, "shared_reference_count": len(ids),
                "shared_reference_ids_sha256": _ids_identity(ids),
                "shared_fit_reference_count": int(fit.sum()),
                "shared_eval_reference_count": int((~fit).sum()),
                "joint_valid_fit_count": int(fitting.sum()),
                "joint_valid_eval_count": int(evaluation.sum()),
                "fit_ids_sha256": _ids_identity(ids[fitting]),
                "evaluation_ids_sha256": _ids_identity(ids[evaluation]),
                "fit_support_sufficient": int(fitting.sum()) >= min_fit_per_view}
        for name, rows, positions in zip(CONDITIONS, (a, b), (ai, bi), strict=True):
            local = positions[fitting]
            fitting_log_medians[name].append(None if not len(local) else float(np.median(
                np.log(rows["reference_depth"][local])
                - np.log(rows["prediction_depth"][local]))))
            evaluation_indices[name]["own_domain"].append(np.flatnonzero(
                ~rows["fit_partition"] & rows["prediction_valid"]))
            evaluation_indices[name]["shared_domain"].append(positions[
                ~fit & rows["prediction_valid"][positions]])
            evaluation_indices[name]["joint_valid_shared_domain"].append(positions[evaluation])
            own_eval_valid = ~fit & rows["prediction_valid"][positions]
            info[f"{name}_valid_eval_count"] = int(own_eval_valid.sum())
            info[f"{name}_shared_eval_coverage"] = (None if not (~fit).any() else
                float((~fit & rows["prediction_valid"][positions]).sum() / (~fit).sum()))
        common.append(info)
    fit_available = all(row["fit_support_sufficient"] for row in common)
    conditions = {}
    for name in CONDITIONS:
        log_medians = fitting_log_medians[name]
        scale = float(np.exp(np.median(log_medians))) if fit_available else None
        if scale is not None:
            _require(math.isfinite(scale) and scale > 0, "fitted evaluation scale is not finite")
        conditions[name] = {
            "native_metric_available": metric_available,
            "native_metric_unavailable_reason": None if metric_available else
                "reference_physical_unit_conversion_not_verified",
            "evaluation_only_alignment": {
                "status": "fitted" if fit_available else "unavailable",
                "reason": None if fit_available else "insufficient_joint_fit_support_in_a_view",
                "scale": scale,
                "scale_units": "dimensionless" if metric_available else
                    f"{reference_unit} per model meter",
                "per_view_median_log_ratios": log_medians,
                "predictions_or_mesh_modified": False,
                "physical_scale_verified": False,
            },
            "domains": domains[name], "native": {}, "scale_aligned": {},
        }
        for label, value in (("native", 1.0 if metric_available else None),
                             ("scale_aligned", scale)):
            for domain, selections in evaluation_indices[name].items():
                if value is None:
                    conditions[name][label][domain] = {"status": "unavailable", "reason":
                        conditions[name]["native_metric_unavailable_reason"] if label == "native"
                        else "insufficient_joint_fit_support_in_a_view"}
                    continue
                per_view = [_metrics(rows, select, value) for rows, select in zip(
                    samples[name], selections, strict=True)]
                conditions[name][label][domain] = {
                    "status": "evaluated", "per_view": per_view,
                    **_aggregate(samples[name], selections, per_view, value),
                }
    arrays = {f"view_{index}_{name}_{key}": value for name in CONDITIONS
              for index, rows in enumerate(samples[name]) for key, value in rows.items()}
    artifact_metadata = {
        "schema_version": SCHEMA + "-samples", "view_order": list(expected_order),
        "conditions": list(CONDITIONS), "reference_unit": reference_unit,
        "metric_conversion_available": metric_available,
        "reference_values_in_artifact_unit": output_unit,
        "prediction_values_in_artifact_unit": "meter",
        "meters_per_reference_unit": meters_per_reference_unit,
        "unit_evidence": unit_evidence, "identities": identities,
        "block_size_px": block_size_px, "min_fit_per_view": min_fit_per_view,
    }
    report = {
        "schema_version": SCHEMA, "status": "evaluated",
        "view_order": list(expected_order), "error_length_unit": output_unit,
        "reference_unit": reference_unit, "meters_per_reference_unit": meters_per_reference_unit,
        "reference_unit_evidence": unit_evidence,
        "protocol": {
            "deduplication": "first row-major model pixel before prediction validity",
            "fit_split": "((original_x//block)+(original_y//block)+view_index)%2 == 0",
            "evaluation_split": "opposite checkerboard blocks; no fit/eval pixel overlap",
            "block_size_px": block_size_px, "minimum_joint_fit_samples_per_view": min_fit_per_view,
            "fit_scope": "same joint-valid shared original-pixel fit IDs for both conditions",
            "scale_estimator": "exp(median(per-view median(log(reference_z/predicted_z))))",
            "number_of_fitted_parameters_per_condition": 1,
            "pose_normalization": "each source's own camera 0; no fitted rotation or translation",
            "pointmap_consumed": False,
            "sampling_note": "integer nearest-source IDs differ from continuous rays; "
                "subpixel quantization is retained and no depth interpolation is invented",
        },
        "shared_domains": common, "conditions": conditions,
        "sample_array_identities": {key: _array_identity(value) for key, value in arrays.items()},
        "sample_artifact": None,
        "limitations": [
            "Reference depths are scan/alignment-derived observations, not full-surface coverage.",
            "Model validity changes each method's usable coverage; joint-valid scores must be "
            "read together with the reported reference denominators and per-method coverage.",
            "A fitted scale is an evaluation-only shape diagnostic and cannot verify metric scale.",
            "Reference files/calibration have their own unmeasured acquisition/alignment error.",
            "No claim of watertightness, full-object completeness or printability follows.",
        ],
        "predictions_modified": False, "physical_scale_certified": False,
        "printability_verified": False,
    }
    if samples_output is not None:
        report["sample_artifact"] = _write_samples(samples_output, arrays, artifact_metadata)
    # Reject accidental NaN/Infinity in a published report, including empty cases.
    _json_bytes(report)
    return report
