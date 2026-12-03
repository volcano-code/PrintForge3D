"""Geometric invariants for explicit fan splitting, independent of TSDF output."""
from dataclasses import asdict

import pytest

from printforge.evaluation.surface import point_mesh_distances
from printforge.mesh import TriangleMesh, analyze_triangle_mesh, split_vertex_fans, write_obj


def _bow_tie():
    return TriangleMesh(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
         (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        ((0, 1, 2), (0, 3, 4)),
    )


def _pinched_tetrahedra():
    return TriangleMesh(
        ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
         (-1, 0, 0), (0, -1, 0), (0, 0, -1)),
        ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3),
         (0, 4, 5), (0, 6, 4), (0, 5, 6), (4, 6, 5)),
    )


def _coordinates(mesh):
    return tuple(tuple(mesh.vertices[index] for index in face) for face in mesh.faces)


def test_disconnected_open_fans_are_split_without_closing_the_boundary():
    original = _bow_tie()
    result = split_vertex_fans(original)
    assert result.report.before.non_manifold_vertex_count == 1
    assert result.report.after.non_manifold_vertex_count == 0
    assert result.report.after.boundary_edge_count == 6
    assert result.report.after.watertight is False
    assert result.report.added_vertex_count == result.report.split_vertex_count == 1
    assert result.mesh.faces == ((0, 1, 2), (5, 3, 4))
    assert result.report.vertex_sources == (0, 1, 2, 3, 4, 0)
    assert _coordinates(result.mesh) == _coordinates(original)


def test_closed_fans_become_separate_index_shells_but_still_touch_geometrically():
    original = _pinched_tetrahedra()
    result = split_vertex_fans(original)
    assert result.report.before.watertight is False
    assert result.report.before.non_manifold_vertex_count == 1
    assert result.report.after.watertight is True
    assert result.report.after.non_manifold_vertex_count == 0
    assert result.report.after.boundary_edge_count == 0
    assert result.mesh.vertices[0] == result.mesh.vertices[-1] == (0, 0, 0)
    assert _coordinates(result.mesh) == _coordinates(original)
    assert len(result.mesh.faces) == len(original.faces)


def test_split_is_deterministic_idempotent_and_does_not_mutate_input():
    original = _pinched_tetrahedra()
    before = asdict(original)
    first, second = split_vertex_fans(original), split_vertex_fans(original)
    assert first == second
    assert asdict(original) == before
    unchanged = split_vertex_fans(first.mesh)
    assert unchanged.mesh is first.mesh
    assert unchanged.report.status == "unchanged"
    assert unchanged.report.added_vertex_count == 0
    assert unchanged.report.vertex_sources == tuple(range(len(first.mesh.vertices)))


def test_distance_to_actual_triangles_is_exactly_preserved():
    original = _pinched_tetrahedra()
    result = split_vertex_fans(original)
    queries = ((0.2, 0.2, 0.2), (1.5, 0.2, 0.3), (-0.4, -0.4, -0.4),
               (0, 0, 0), (2, 2, -1))
    assert point_mesh_distances(queries, result.mesh) == point_mesh_distances(queries, original)
    assert result.report.face_coordinates_preserved
    assert result.report.boundary_edges_preserved


def test_equal_coordinates_with_distinct_indices_are_not_welded():
    original = TriangleMesh(
        ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0), (-1, 0, 0), (0, -1, 0)),
        ((0, 1, 2), (3, 4, 5)),
    )
    result = split_vertex_fans(original)
    assert result.mesh is original
    assert result.report.added_vertex_count == 0
    assert result.report.after.vertex_count == 6


def test_multiple_fans_and_multiple_shared_vertices_use_stable_provenance():
    # Three disconnected fans meet at 0, and the third meets another sheet at 7.
    original = TriangleMesh(
        ((0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0),
         (0, 0, 1), (1, 0, 1), (0, 1, 1), (0, 2, 1), (1, 2, 1)),
        ((0, 1, 2), (0, 3, 4), (0, 5, 6), (0, 6, 7), (7, 8, 9)),
    )
    result = split_vertex_fans(original)
    assert result.report.split_vertex_count == 2
    assert result.report.added_vertex_count == 3
    assert result.report.vertex_sources[-3:] == (0, 0, 7)
    assert result.report.after.non_manifold_vertex_count == 0
    assert _coordinates(result.mesh) == _coordinates(original)
    for index, source in enumerate(result.report.vertex_sources):
        assert result.mesh.vertices[index] == original.vertices[source]


def test_export_is_explicit_and_raw_input_remains_rejected(tmp_path):
    raw = _bow_tie()
    with pytest.raises(ValueError, match="manifold"):
        write_obj(raw, tmp_path / "raw.obj")
    result = split_vertex_fans(raw)
    path = write_obj(result.mesh, tmp_path / "derived.obj")
    assert path.is_file()
    assert not (tmp_path / "raw.obj").exists()
    assert analyze_triangle_mesh(raw.vertices, raw.faces).non_manifold_vertex_count == 1


@pytest.mark.parametrize("mesh", [TriangleMesh((), ()), TriangleMesh(((1, 2, 3),), ())])
def test_empty_surfaces_and_unused_vertices_stay_unchanged(mesh):
    result = split_vertex_fans(mesh)
    assert result.mesh is mesh
    assert result.report.status == "unchanged"
    assert result.report.after.watertight is False


@pytest.mark.parametrize("faces", [
    ((0, 1, 2), (0, 1, 3), (0, 1, 4)),  # non-manifold edge
    ((0, 1, 2), (0, 1, 3)),              # inconsistent edge winding
    ((0, 1, 2), (0, 1, 2)),              # duplicate triangle
    ((0, 0, 2),),                        # repeated index
    ((0, 1, 4),),                        # zero-area triangle
])
def test_unsupported_defects_are_rejected_without_changing_the_mesh(faces):
    mesh = TriangleMesh(((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0)), faces)
    before = asdict(mesh)
    with pytest.raises(ValueError, match="nondegenerate, unique"):
        split_vertex_fans(mesh)
    assert asdict(mesh) == before


@pytest.mark.parametrize("vertices,faces", [
    (((0, 0, float("nan")), (1, 0, 0), (0, 1, 0)), ((0, 1, 2),)),
    (((0, 0, float("inf")), (1, 0, 0), (0, 1, 0)), ((0, 1, 2),)),
    (((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 3),)),
    (((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((False, 1, 2),)),
    (((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1.5, 2),)),
])
def test_invalid_coordinates_and_indices_are_rejected(vertices, faces):
    with pytest.raises(ValueError):
        split_vertex_fans(TriangleMesh(vertices, faces))
