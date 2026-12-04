"""A conservative spatial check on unchanged Phase 2.7 RGB corrections.

Candidates, landmark partitions and every original heldout condition are reused.
The new guard can only reject an update that the old guard accepted. It never
changes fitting, masks, confidence or the validation sample domain, and it does
not certify dense accuracy. NumPy remains an optional runtime dependency.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, replace
from math import floor, fsum, isfinite
from numbers import Real

from printforge.foundation_models.contracts import ReconstructionBatch
from printforge.foundation_models.track_acceptance import refine_with_track_validation


def spatial_acceptance_settings() -> dict:
    """Return fresh, dependency-light frozen spatial policy metadata."""
    return {
        "method": "rgb-track-spatial-acceptance-v1",
        "grid_rows": 4,
        "grid_columns": 4,
        "grid_domain": "processed image [0,width) x [0,height)",
        "cell_assignment": "4 * floor(4*y/height) + floor(4*x/width)",
        "quadrant_assignment": "2 * floor(cell_row/2) + floor(cell_column/2)",
        "validation_domain": "unchanged legacy source-valid depth-footprint heldout rows",
        "minimum_validation_samples_per_qualified_cell": 2,
        "minimum_qualified_validation_cells": 4,
        "required_qualified_quadrants": [0, 1, 2, 3],
        "cell_equal_statistic": "arithmetic mean of qualified-cell mean world L2 residuals",
        "required_cell_equal_mean_world_residual_ratio": 0.9,
        "minimum_absolute_cell_equal_world_improvement_m": 1e-6,
        "every_qualified_cell_mean_must_not_increase": True,
        "cell_nonincrease_tolerance_m": 0.0,
        "legacy_acceptance_required": True,
        "legacy_candidate_unchanged": True,
        "legacy_all_validation_gates_preserved": True,
        "unqualified_cells": "retained in all legacy validation gates and the spatial audit",
        "fit_occupancy": "legacy depth-fit supports; diagnostic only",
        "source_pixel_coverage": "finite positive source depth and source mask; diagnostic only",
        "cycle_and_bridge_diagnostics_used_for_acceptance": False,
        "candidate_dependent_sample_filtering": False,
        "validation_refit": False,
        "spatially_disjoint_fit_validation_split": False,
        "acceptance_unit": "joint pose and depth per view versus hard-pair source",
        "fallback": "exact independent source-view copy",
        "accepted_selection": "exact independent legacy-candidate-view copy",
        "dense_accuracy_certified": False,
        "reference_depth_or_xyz_used": False,
        "metric_scale_verified": False,
        "physical_scale_verified": False,
    }


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _dimensions(width, height):
    if any(type(value) is not int or value <= 0 for value in (width, height)):
        raise ValueError("spatial image dimensions must be positive integers")


def _cell_index(pixel, width, height):
    _dimensions(width, height)
    if (not isinstance(pixel, Sequence) or isinstance(pixel, (str, bytes))
            or len(pixel) != 2 or any(isinstance(v, bool) or not isinstance(v, Real)
                                     for v in pixel)):
        raise ValueError("spatial processed pixel must contain two real coordinates")
    x, y = (float(value) for value in pixel)
    if not (isfinite(x) and isfinite(y) and 0 <= x < width and 0 <= y < height):
        raise ValueError("spatial processed pixel must be finite and inside the image")
    return 4 * floor(4 * y / height) + floor(4 * x / width)


def _quadrant(cell_index):
    row, column = divmod(cell_index, 4)
    return 2 * (row // 2) + column // 2


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative number")
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def _checked_rows(rows, width, height, *, residuals):
    if not isinstance(rows, list):
        raise ValueError("spatial support rows must be a list")
    seen = set()
    result = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("spatial support row must be a mapping")
        identity = row.get("point_index")
        if type(identity) is not int or identity < 0 or identity in seen:
            raise ValueError("spatial support point identities must be unique nonnegative integers")
        seen.add(identity)
        cell = _cell_index(row.get("processed_pixel"), width, height)
        item = {"point_index": identity, "cell_index": cell}
        if residuals:
            item["source_world_residual_m"] = _nonnegative(
                row.get("source_world_residual_m"), "source world residual",
            )
            item["candidate_world_residual_m"] = _nonnegative(
                row.get("candidate_world_residual_m"), "candidate world residual",
            )
        result.append(item)
    return result


def _spatial_checks(rows, width, height):
    """Aggregate an unchanged source-defined validation domain by image cell."""
    _dimensions(width, height)
    settings = spatial_acceptance_settings()
    checked = _checked_rows(rows, width, height, residuals=True)
    cells = []
    for index in range(16):
        selected = [row for row in checked if row["cell_index"] == index]
        count = len(selected)
        before = (fsum(row["source_world_residual_m"] for row in selected) / count
                  if count else None)
        after = (fsum(row["candidate_world_residual_m"] for row in selected) / count
                 if count else None)
        row, column = divmod(index, 4)
        cells.append({
            "cell_index": index, "row": row, "column": column,
            "quadrant": _quadrant(index),
            "bounds_processed_pixels": [
                [column * width / 4, row * height / 4],
                [(column + 1) * width / 4, (row + 1) * height / 4],
            ],
            "support_count": count,
            "point_indices": [item["point_index"] for item in selected],
            "qualified": count >= settings["minimum_validation_samples_per_qualified_cell"],
            "source_mean_world_m": before, "candidate_mean_world_m": after,
            "mean_world_not_worse": after <= before if count else None,
        })
    qualified = [cell for cell in cells if cell["qualified"]]
    quadrants = sorted({cell["quadrant"] for cell in qualified})
    source = (fsum(cell["source_mean_world_m"] for cell in qualified) / len(qualified)
              if qualified else None)
    candidate = (fsum(cell["candidate_mean_world_m"] for cell in qualified) / len(qualified)
                 if qualified else None)
    gates = {
        "spatial_validation_coverage": (
            len(qualified) >= settings["minimum_qualified_validation_cells"]
            and quadrants == settings["required_qualified_quadrants"]
        ),
        "cell_equal_mean_world_improves": (
            source is not None and candidate is not None
            and candidate <= settings["required_cell_equal_mean_world_residual_ratio"] * source
            and source - candidate >= settings["minimum_absolute_cell_equal_world_improvement_m"]
        ),
        "every_qualified_cell_mean_world_not_worse": (
            bool(qualified) and all(cell["mean_world_not_worse"] for cell in qualified)
        ),
    }
    return {
        "image_width": width, "image_height": height,
        "validation_support_count": len(checked), "cells": cells,
        "occupied_validation_cell_count": sum(cell["support_count"] > 0 for cell in cells),
        "qualified_validation_cell_indices": [cell["cell_index"] for cell in qualified],
        "qualified_validation_cell_count": len(qualified),
        "qualified_quadrants": quadrants,
        "unqualified_validation_point_indices": [
            row["point_index"] for row in checked if not cells[row["cell_index"]]["qualified"]
        ],
        "source_cell_equal_mean_world_m": source,
        "candidate_cell_equal_mean_world_m": candidate,
        "cell_equal_absolute_improvement_m": (
            source - candidate if source is not None else None
        ),
        "cell_equal_candidate_over_source": (
            candidate / source if source is not None and source > 0 else None
        ),
        "gates": gates, "passed": all(gates.values()),
    }


def _occupancy(rows, width, height):
    checked = _checked_rows(rows, width, height, residuals=False)
    return [sum(row["cell_index"] == index for row in checked) for index in range(16)]


def _source_pixel_coverage(view, qualified):
    import numpy as np

    depth = np.asarray(view.depth)
    valid = np.isfinite(depth) & (depth > 0)
    if view.valid_mask is not None:
        valid &= np.asarray(view.valid_mask).astype(bool)
    cell = 4 * (4 * np.arange(view.height) // view.height)[:, None]
    cell = cell + (4 * np.arange(view.width) // view.width)[None, :]
    counts = np.bincount(cell[valid], minlength=16)
    total = int(counts.sum())
    covered = int(counts[qualified].sum()) if qualified else 0
    return {
        "domain": "finite positive source depth and source valid mask",
        "source_valid_pixels_per_cell": [int(value) for value in counts],
        "source_valid_pixel_count": total,
        "qualified_cell_source_valid_pixel_count": covered,
        "qualified_cell_source_valid_pixel_fraction": covered / total if total else None,
        "used_for_acceptance": False,
    }


def refine_with_spatial_validation(
    batch: ReconstructionBatch, *, track_geometry, original_intrinsics, processed_intrinsics,
) -> dict:
    """Add a stricter spatial guard while preserving the entire legacy result.

    This calls the unchanged Phase 2.7 function once. Its four returned keys
    remain intact; ``spatial_guarded`` and ``spatial_audit`` are added. Every
    selected view is a deep copy of the existing candidate or exact source,
    including its pose, arrays, mask and confidence. No geometry is refitted.
    """
    legacy = refine_with_track_validation(
        batch, track_geometry=track_geometry, original_intrinsics=original_intrinsics,
        processed_intrinsics=processed_intrinsics,
    )
    records = []
    selected_views = []
    for view, candidate_view, old in zip(
        batch.views, legacy["candidate"].views, legacy["audit"]["views"], strict=True,
    ):
        spatial = _spatial_checks(
            old["validation"]["world_residuals"]["rows"], view.width, view.height,
        )
        spatial["fit_depth_support_occupancy"] = _occupancy(
            old["fit"]["supports"], view.width, view.height,
        )
        spatial["fit_occupancy_domain"] = (
            "legacy depth-fit supports after its positive candidate camera-Z check; diagnostic only"
        )
        spatial["source_pixel_coverage"] = _source_pixel_coverage(
            view, spatial["qualified_validation_cell_indices"],
        )
        gates = {"legacy_acceptance": old["accepted"], **spatial["gates"]}
        accepted = all(gates.values())
        records.append({
            "view_index": old["view_index"], "image_id": old["image_id"],
            "legacy_accepted": old["accepted"], "accepted": accepted,
            "candidate_scale_factor": old["candidate_scale_factor"],
            "spatial_guarded_scale_factor": old["candidate_scale_factor"] if accepted else 1.0,
            "status": "accepted_spatial_joint_correction" if accepted else "retained_source",
            "selected_view": "legacy_candidate" if accepted else "hard_pair_source",
            "spatial": spatial,
            "decision": {
                "accepted": accepted, "gates": gates,
                "rejection_reasons": [key for key, value in gates.items() if not value],
                "legacy_rejection_reasons": list(old["decision"]["rejection_reasons"]),
            },
        })
        selected_views.append(deepcopy(candidate_view if accepted else view))
    audit = {
        "method": spatial_acceptance_settings()["method"],
        "settings": spatial_acceptance_settings(),
        "source_backend": batch.backend, "length_unit": "meter",
        "legacy_acceptance_audit_sha256": _digest(legacy["audit"]),
        "track_audit_sha256": legacy["audit"]["track_audit_sha256"],
        "views": records, "legacy_candidates_unchanged": True,
        "legacy_acceptance_required": True, "validation_refit": False,
        "validation_rows_filtered": False, "cycle_diagnostics_used_for_acceptance": False,
        "reference_depth_or_xyz_used": False, "dense_accuracy_certified": False,
        "metric_scale_verified": False, "physical_scale_verified": False,
    }
    # Verify that all audit data are finite JSON before storing independent copies.
    audit = json.loads(json.dumps(audit, allow_nan=False))
    metadata = deepcopy(dict(batch.metadata))
    metadata["geometry_refinement"] = {
        "method": "exact-per-view-candidate-source-selection-v1",
        "operation": "track_spatial_guarded", "length_unit": "meter",
        "provenance": {"spatial_acceptance": deepcopy(audit)},
        "source_backend": batch.backend, "source_length_unit": batch.length_unit.value,
        "previous_refinement": metadata.get("geometry_refinement"),
        "geometry_transform": "exact copy of selected legacy candidate or hard-pair source view",
        "depth_convention": "camera_z", "confidence_and_masks_preserved": True,
        "reference_depth_or_xyz_fit": False,
        "metric_scale_verified": False, "physical_scale_verified": False,
        "views": [{
            "view_index": i, "image_id": view.image_id,
            "camera_intrinsics": asdict(view.intrinsics),
            "world_from_camera": view.world_from_camera,
            "depth_scale_factor": records[i]["spatial_guarded_scale_factor"],
            "selected_view": records[i]["selected_view"],
        } for i, view in enumerate(selected_views)],
    }
    metadata["metric_scale_verified"] = False
    metadata["physical_scale_verified"] = False
    spatial_guarded = replace(legacy["candidate"], views=tuple(selected_views), metadata=metadata)
    return {**legacy, "spatial_guarded": spatial_guarded, "spatial_audit": audit}
