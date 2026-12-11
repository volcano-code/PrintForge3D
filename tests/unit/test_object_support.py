import importlib
from itertools import product

import pytest

np = pytest.importorskip("numpy")
diagnose_object_support = importlib.import_module(
    "printforge.evaluation.object_support"
).diagnose_object_support


def _cube():
    indices = np.asarray(list(product((0, 1), repeat=3)), dtype=np.int64)
    distances = indices[:, 0].astype(float) - 0.5
    weights = np.ones(8)
    # A plane through the middle of one complete cell, at centre-based x=1.
    vertices = np.array([[1, .5, .5], [1, 1.5, .5], [1, 1.5, 1.5], [1, .5, 1.5]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return indices, distances, weights, vertices, faces


def test_open_single_cell_plane_borders_known_and_unknown_support():
    values = _cube()
    before = [v.copy() for v in values]
    result = diagnose_object_support(*values, voxel_size_m=1.0)
    assert result["complete_eight_corner_cells"] == 1
    assert result["complete_cells_with_negative_and_nonnegative_corners"] == 1
    assert result["boundary_edges"] == 4
    assert result["boundary_midpoint_adjacency"] == {
        "all_incident_cells_complete": 0,
        "complete_and_incomplete_incident_cells": 4,
        "no_incident_cell_complete": 0,
    }
    assert result["indexed_face_components"] == 1
    assert result["largest_component_face_fraction"] == 1.0
    for actual, expected in zip(values, before, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_weight_threshold_can_remove_the_only_complete_cell():
    values = list(_cube())
    values[2][0] = .5
    result = diagnose_object_support(*values, voxel_size_m=1.0, min_weight=1.0)
    assert result["retained_voxels"] == 8
    assert result["extraction_eligible_voxels"] == 7
    assert result["complete_eight_corner_cells"] == 0
    assert result["boundary_midpoint_adjacency"]["no_incident_cell_complete"] == 4


def test_interior_open_triangle_is_not_mislabeled_unknown_frontier():
    idx, sdf, w, _, _ = _cube()
    vertices = np.array([[.8, .8, .8], [1.2, .8, .8], [1, 1.2, .8]])
    result = diagnose_object_support(idx, sdf, w, vertices, np.array([[0, 1, 2]]),
                                     voxel_size_m=1)
    assert result["boundary_midpoint_adjacency"]["all_incident_cells_complete"] == 3


def test_translation_and_grid_scale_preserve_adjacency():
    idx, sdf, w, vertices, faces = _cube()
    origin = np.array([-3.1, 2.7, 1.9])
    expected = diagnose_object_support(idx, sdf, w, vertices, faces, voxel_size_m=1)
    result = diagnose_object_support(idx, sdf * .01, w, vertices * .01 + origin, faces,
                                     voxel_size_m=.01, origin_m=origin)
    assert result["boundary_midpoint_adjacency"] == expected["boundary_midpoint_adjacency"]


def test_empty_mesh_and_voxels_are_explicit():
    result = diagnose_object_support(np.empty((0, 3), dtype=int), np.empty(0), np.empty(0),
                                     np.empty((0, 3)), np.empty((0, 3), dtype=int),
                                     voxel_size_m=.01)
    assert result["boundary_edges"] == 0
    assert result["largest_component_face_fraction"] is None
    assert result["complete_eight_corner_cells"] == 0


@pytest.mark.parametrize("bad", [
    "duplicate", "nonfinite", "invalid_face", "zero_weight", "complex_vertex",
])
def test_malformed_arrays_fail_before_diagnosis(bad):
    values = list(_cube())
    if bad == "duplicate":
        values[0][0] = values[0][1]
    elif bad == "nonfinite":
        values[1][0] = np.nan
    elif bad == "invalid_face":
        values[4][0, 0] = 9
    elif bad == "complex_vertex":
        values[3] = values[3].astype(complex) + 1j
    else:
        values[2][0] = 0
    with pytest.raises(ValueError):
        diagnose_object_support(*values, voxel_size_m=1.0)
