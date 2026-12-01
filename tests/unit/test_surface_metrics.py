from math import sqrt

import pytest

from printforge.evaluation.surface import point_mesh_distances
from printforge.mesh.surface import TriangleMesh

TRIANGLE = TriangleMesh(((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)), ((0, 1, 2),))


def test_distance_uses_triangle_interior_instead_of_nearest_vertex():
    assert point_mesh_distances([(0.5, 0.5, 0.0), (0.5, 0.5, 3.0)], TRIANGLE) == (0.0, 3.0)


def test_closest_edge_and_vertex_regions():
    actual = point_mesh_distances(
        [(1.5, 1.5, 0.0), (3.0, 0.0, 0.0), (-1.0, -1.0, 1.0), (1.0, -2.0, 3.0)], TRIANGLE
    )
    assert actual == pytest.approx((sqrt(0.5), 1.0, sqrt(3), sqrt(13)))


def test_rigid_transform_preserves_distances():
    def transform(point):
        x, y, z = point
        return (-z + 3.0, y - 5.0, x + 9.0)

    queries = [(0.5, 0.5, 1.0), (1.5, 1.5, 0.0), (3.0, 0.0, 0.0)]
    moved = TriangleMesh(tuple(transform(point) for point in TRIANGLE.vertices), TRIANGLE.faces)
    assert point_mesh_distances([transform(point) for point in queries], moved) == pytest.approx(
        point_mesh_distances(queries, TRIANGLE)
    )


def test_reversed_face_winding_does_not_change_distances():
    reversed_mesh = TriangleMesh(TRIANGLE.vertices, ((2, 1, 0),))
    points = [(0.5, 0.5, -3.0), (2.0, 2.0, 0.0), (-2.0, -2.0, 0.0)]
    assert point_mesh_distances(points, reversed_mesh) == pytest.approx(
        point_mesh_distances(points, TRIANGLE)
    )


def test_search_selects_nearest_triangle_not_first_triangle():
    vertices = TRIANGLE.vertices + tuple((x, y, z + 5.0) for x, y, z in TRIANGLE.vertices)
    mesh = TriangleMesh(vertices, ((0, 1, 2), (3, 4, 5)))
    assert point_mesh_distances([(0.5, 0.5, 4.5)], mesh) == (0.5,)


def test_shared_edge_and_vertex_have_zero_distance():
    assert point_mesh_distances([(0, 0, 0), (1, 1, 0), (2, 0, 0)], TRIANGLE) == (0.0, 0.0, 0.0)


def test_empty_queries_have_empty_distances():
    assert point_mesh_distances([], TriangleMesh((), ())) == ()


def test_nonempty_queries_require_a_surface():
    with pytest.raises(ValueError, match="at least one triangle"):
        point_mesh_distances([(0, 0, 0)], TriangleMesh((), ()))


@pytest.mark.parametrize("point", [(0, 0), (0, float("nan"), 0), (0, 0, float("inf"))])
def test_invalid_query_points_are_rejected(point):
    with pytest.raises(ValueError):
        point_mesh_distances([point], TRIANGLE)


def test_degenerate_triangle_is_rejected():
    mesh = TriangleMesh(((0, 0, 0), (1, 1, 1), (2, 2, 2)), ((0, 1, 2),))
    with pytest.raises(ValueError, match="degenerate"):
        point_mesh_distances([(0, 0, 1)], mesh)


def test_nonfinite_mesh_is_rejected():
    mesh = TriangleMesh(((0, 0, 0), (1, 0, 0), (0, float("inf"), 0)), ((0, 1, 2),))
    with pytest.raises(ValueError, match="finite"):
        point_mesh_distances([(0, 0, 1)], mesh)


def test_large_finite_triangle_uses_stable_normal_calculation():
    mesh = TriangleMesh(((0, 0, 0), (1e150, 0, 0), (0, 1e150, 0)), ((0, 1, 2),))
    assert point_mesh_distances([(1.0, 1.0, 3.0)], mesh) == (3.0,)


def test_unrepresentable_distance_does_not_return_nan_or_infinity():
    mesh = TriangleMesh(((1e308, 0, 0), (1e308, 1, 0), (1e308, 0, 1)), ((0, 1, 2),))
    with pytest.raises(ValueError, match="finite numerical range"):
        point_mesh_distances([(-1e308, 0, 0)], mesh)
