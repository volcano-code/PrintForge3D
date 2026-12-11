"""Describe retained voxel support next to an actual mesh's boundary edges.

These are support/topology diagnostics, not surface accuracy, independently
measured view counts, or a causal explanation of every hole. No geometry is
repaired and no TSDF value is recomputed by this module.
"""
from __future__ import annotations

from collections import Counter
from itertools import product
from math import isfinite

import numpy as np

_CORNERS = tuple(product((0, 1), repeat=3))


def diagnose_object_support(
    indices, distances, weights, vertices, faces, *, voxel_size_m,
    origin_m=(0.0, 0.0, 0.0), min_weight=0.0, grid_tolerance=1e-7,
) -> dict:
    """Count complete extraction cells and boundary-midpoint support adjacency.

    Grid values are stored at voxel centres. An edge midpoint on a cell face,
    edge or corner belongs to all incident cells (up to eight). Each is complete
    only if all eight samples satisfy the extractor's positive/minimum-weight
    rule. The fixed tolerance is expressed in voxel-index coordinates.
    """
    if (isinstance(voxel_size_m, bool) or not isfinite(voxel_size_m)
            or voxel_size_m <= 0 or not isfinite(min_weight) or min_weight < 0
            or not isfinite(grid_tolerance) or not 0 < grid_tolerance < 0.01):
        raise ValueError("invalid support grid parameters")
    origin = np.asarray(origin_m, dtype=np.float64)
    idx, sdf, w = np.asarray(indices), np.asarray(distances), np.asarray(weights)
    v, f = np.asarray(vertices), np.asarray(faces)
    if any(array.dtype.kind not in "iuf" for array in (sdf, w, v)):
        raise ValueError("support distances, weights and vertices must be real numeric arrays")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("support origin must have three finite coordinates")
    if (idx.ndim != 2 or idx.shape[1:] != (3,) or idx.dtype.kind not in "iu"
            or sdf.shape != (len(idx),) or w.shape != (len(idx),)
            or not np.isfinite(sdf).all() or not np.isfinite(w).all()
            or np.any(w <= 0) or np.any(np.abs(idx.astype(np.float64)) > 2**50)):
        raise ValueError("invalid retained sparse voxel arrays")
    if (v.ndim != 2 or v.shape[1:] != (3,) or not np.isfinite(v).all()
            or f.ndim != 2 or f.shape[1:] != (3,) or f.dtype.kind not in "iu"
            or (f.size and (f.min() < 0 or f.max() >= len(v)))):
        raise ValueError("invalid mesh arrays")
    keys = [tuple(map(int, row)) for row in idx]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate sparse voxel indices")
    values = {key: float(value) for key, value, weight in zip(keys, sdf, w, strict=True)
              if weight >= min_weight}
    observed = set(values)
    complete_cache = {}

    def complete(cell):
        if cell not in complete_cache:
            complete_cache[cell] = all(
                tuple(cell[axis] + corner[axis] for axis in range(3)) in observed
                for corner in _CORNERS
            )
        return complete_cache[cell]

    complete_count = crossing_count = 0
    for cell in sorted(observed):
        if not complete(cell):
            continue
        complete_count += 1
        corner_values = [values[tuple(cell[a] + corner[a] for a in range(3))]
                         for corner in _CORNERS]
        crossing_count += min(corner_values) < 0 <= max(corner_values)

    directed = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]), axis=0)
    edges, occurrences = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    boundary = edges[occurrences == 1]
    adjacency = Counter()
    incident_histogram = Counter()
    for edge in boundary:
        midpoint = (v[int(edge[0])].astype(np.float64)
                    + v[int(edge[1])].astype(np.float64)) / 2
        q = (midpoint - origin) / voxel_size_m - 0.5
        if not np.isfinite(q).all() or np.any(np.abs(q) > 2**50):
            raise ValueError("mesh coordinates are outside the diagnostic grid range")
        choices = []
        for coordinate in q:
            nearest = int(np.rint(coordinate))
            if abs(float(coordinate) - nearest) <= grid_tolerance:
                choices.append((nearest - 1, nearest))
            else:
                choices.append((int(np.floor(coordinate)),))
        cells = tuple(product(*choices))
        known = sum(complete(cell) for cell in cells)
        incident_histogram[len(cells)] += 1
        if known == len(cells):
            adjacency["all_incident_cells_complete"] += 1
        elif known == 0:
            adjacency["no_incident_cell_complete"] += 1
        else:
            adjacency["complete_and_incomplete_incident_cells"] += 1

    # Components use indexed vertex connectivity. They are not semantic objects
    # and may differ after fan splitting at an originally nonmanifold vertex.
    parent = np.arange(len(v), dtype=np.int64)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return a

    for a, b, c in f:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        parent[rb] = ra
        parent[rc] = ra
    components = Counter(find(int(face[0])) for face in f)
    sizes = sorted(components.values(), reverse=True)
    counts, weight_bins = np.unique(w, return_counts=True)
    weight_distribution = [{"weight": float(value), "voxels": int(count)}
                           for value, count in zip(counts, weight_bins, strict=True)]
    categories = {name: int(adjacency[name]) for name in (
        "all_incident_cells_complete", "complete_and_incomplete_incident_cells",
        "no_incident_cell_complete",
    )}
    assert sum(categories.values()) == len(boundary)
    return {
        "schema_version": "printforge-object-support-diagnostics-v1",
        "voxel_grid": {"voxel_size_m": float(voxel_size_m), "origin_m": origin.tolist(),
                       "minimum_extraction_weight": float(min_weight),
                       "boundary_midpoint_tolerance_voxels": float(grid_tolerance)},
        "retained_voxels": len(idx), "extraction_eligible_voxels": len(observed),
        "complete_eight_corner_cells": complete_count,
        "complete_cells_with_negative_and_nonnegative_corners": crossing_count,
        "uniform_integration_weight_distribution": weight_distribution,
        "boundary_edges": len(boundary),
        "boundary_midpoint_adjacency": categories,
        "incident_cell_count_histogram": {str(k): int(n)
                                          for k, n in sorted(incident_histogram.items())},
        "indexed_face_components": len(sizes),
        "largest_component_faces": 0 if not sizes else sizes[0],
        "largest_component_face_fraction": None if not len(f) else sizes[0] / len(f),
        "top_ten_component_face_counts": sizes[:10],
        "face_count": len(f),
        "geometry_modified": False, "physical_scale_verified": False,
        "interpretation": (
            "Adjacency describes retained support at edge midpoints, not why a hole formed. "
            "An incomplete cell has unknown or below-threshold corners. Counts do not "
            "measure surface accuracy or independent observations. Coordinates use the "
            "pipeline's model-declared metre grid."
        ),
    }
