import pytest

from printforge.mesh.topology import analyze_triangle_mesh


def test_closed_tetrahedron_is_watertight():
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    report = analyze_triangle_mesh(vertices, faces)
    assert report.watertight
    assert report.boundary_edge_count == 0
    assert report.non_manifold_edge_count == 0


def test_open_triangle_has_three_boundary_edges():
    report = analyze_triangle_mesh(
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
        [(0, 1, 2)],
    )
    assert not report.watertight
    assert report.boundary_edge_count == 3


def test_duplicate_index_face_is_degenerate():
    report = analyze_triangle_mesh(
        [(0, 0, 0), (1, 0, 0)],
        [(0, 1, 1)],
    )
    assert report.degenerate_face_count == 1


def test_non_manifold_edge_is_reported():
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
    faces = [(0, 1, 2), (1, 0, 3), (0, 1, 4)]
    report = analyze_triangle_mesh(vertices, faces)
    assert report.non_manifold_edge_count == 1
    assert not report.watertight


def test_out_of_range_index_is_rejected():
    with pytest.raises(ValueError, match="outside"):
        analyze_triangle_mesh([(0, 0, 0)], [(0, 1, 2)])


def test_collinear_triangle_is_degenerate():
    report = analyze_triangle_mesh(
        [(0, 0, 0), (1, 0, 0), (2, 0, 0)],
        [(0, 1, 2)],
    )
    assert report.degenerate_face_count == 1
    assert not report.watertight


def test_non_finite_vertex_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        analyze_triangle_mesh(
            [(0, 0, 0), (1, 0, 0), (float("nan"), 1, 0)],
            [(0, 1, 2)],
        )


@pytest.mark.parametrize("face", [(0.9, 1, 2), (False, 1, 2), (0, 1.0, 2)])
def test_non_integer_face_indices_are_rejected(face):
    with pytest.raises(ValueError, match="integers"):
        analyze_triangle_mesh([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [face])


@pytest.mark.parametrize("second", [(0, 1, 2), (0, 2, 1)])
def test_duplicate_triangle_cannot_make_an_open_sheet_watertight(second):
    report = analyze_triangle_mesh(
        [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2), second]
    )
    assert report.duplicate_face_count == 1
    assert not report.watertight


def test_flipped_tetrahedron_face_has_winding_conflicts():
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    faces = [(0, 1, 2), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    report = analyze_triangle_mesh(vertices, faces)
    assert report.inconsistent_winding_edge_count == 3
    assert report.boundary_edge_count == 0
    assert not report.watertight


def test_two_closed_shells_touching_at_a_vertex_are_not_manifold():
    vertices = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (-1, 0, 0), (0, -1, 0), (0, 0, -1),
    ]
    faces = [
        (0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3),
        (0, 4, 5), (0, 6, 4), (0, 5, 6), (4, 6, 5),
    ]
    report = analyze_triangle_mesh(vertices, faces)
    assert report.boundary_edge_count == 0
    assert report.non_manifold_edge_count == 0
    assert report.non_manifold_vertex_count == 1
    assert not report.watertight


def test_area_epsilon_means_triangle_area_not_twice_area():
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    assert analyze_triangle_mesh(vertices, [(0, 1, 2)], area_epsilon=0.5).degenerate_face_count == 1
    report = analyze_triangle_mesh(vertices, [(0, 1, 2)], area_epsilon=0.49)
    assert report.degenerate_face_count == 0


def test_large_finite_triangle_does_not_overflow_area_calculation():
    report = analyze_triangle_mesh(
        [(0, 0, 0), (1e200, 0, 0), (0, 1e200, 0)], [(0, 1, 2)]
    )
    assert report.degenerate_face_count == 0
    assert report.boundary_edge_count == 3


def test_overflowing_edges_are_rejected():
    with pytest.raises(ValueError, match="finite numerical range"):
        analyze_triangle_mesh(
            [(-1e308, 0, 0), (1e308, 0, 0), (0, 1, 0)], [(0, 1, 2)]
        )


def test_area_comparison_preserves_extreme_finite_aspect_ratio():
    vertices = [(0, 0, 0), (1e200, 0, 0), (0, 1e-200, 0)]
    assert analyze_triangle_mesh(vertices, [(0, 1, 2)]).degenerate_face_count == 0
    report = analyze_triangle_mesh(vertices, [(0, 1, 2)], area_epsilon=0.51)
    assert report.degenerate_face_count == 1
