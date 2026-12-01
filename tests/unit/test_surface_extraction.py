from itertools import product
from math import sqrt

import pytest

from printforge.fusion.weighted_tsdf import TSDFObservation, VoxelGrid, WeightedTSDF
from printforge.mesh import TriangleMesh, analyze_triangle_mesh, extract_surface, write_obj


def sampled_volume(field, grid, indices):
    volume = WeightedTSDF(truncation=5.0, grid=grid)
    volume.integrate(TSDFObservation(index, field(grid.center(index)), 1.0) for index in indices)
    return volume


def face_normal(mesh, face):
    a, b, c = (mesh.vertices[index] for index in face)
    ab = tuple(b[i] - a[i] for i in range(3))
    ac = tuple(c[i] - a[i] for i in range(3))
    return (
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    )


def test_analytic_sphere_is_closed_oriented_and_geometrically_accurate():
    center, radius = (0.013, -0.021, 0.017), 0.71
    grid = VoxelGrid(voxel_size=0.125)

    def radius_at(point):
        return sqrt(sum((point[i] - center[i]) ** 2 for i in range(3)))

    volume = sampled_volume(
        lambda point: radius_at(point) - radius, grid, product(range(-7, 7), repeat=3)
    )
    mesh = extract_surface(volume)
    report = analyze_triangle_mesh(mesh.vertices, mesh.faces)
    assert report.watertight
    assert max(abs(radius_at(vertex) - radius) for vertex in mesh.vertices) < 0.02
    edges = {
        tuple(sorted((face[i], face[(i + 1) % 3])))
        for face in mesh.faces for i in range(3)
    }
    assert len(mesh.vertices) - len(edges) + len(mesh.faces) == 2
    for face in mesh.faces:
        normal = face_normal(mesh, face)
        outward = tuple(
            sum(mesh.vertices[index][i] for index in face) / 3 - center[i]
            for i in range(3)
        )
        assert sum(normal[i] * outward[i] for i in range(3)) > 0


def test_plane_interpolation_preserves_world_offset_and_normal_direction():
    grid = VoxelGrid(voxel_size=0.5, origin=(2.0, -3.0, 4.0))
    volume = sampled_volume(
        lambda point: point[2] - 4.37, grid, product(range(-2, 3), repeat=3)
    )
    mesh = extract_surface(volume)
    assert mesh.faces
    assert all(abs(vertex[2] - 4.37) < 1e-13 for vertex in mesh.vertices)
    assert all(face_normal(mesh, face)[2] > 0 for face in mesh.faces)
    report = analyze_triangle_mesh(mesh.vertices, mesh.faces)
    assert report.boundary_edge_count > 0
    assert report.non_manifold_vertex_count == 0
    assert not report.watertight


def test_exact_zero_grid_vertices_are_shared_without_degenerate_faces():
    grid = VoxelGrid(voxel_size=1.0, origin=(-0.5, -0.5, -0.5))
    volume = sampled_volume(lambda point: point[0], grid, product(range(-1, 2), repeat=3))
    mesh = extract_surface(volume)
    assert len(mesh.vertices) == 9
    assert len(mesh.faces) == 8
    assert all(vertex[0] == 0.0 for vertex in mesh.vertices)
    assert len(set(mesh.vertices)) == len(mesh.vertices)
    assert all(face_normal(mesh, face)[0] > 0 for face in mesh.faces)
    report = analyze_triangle_mesh(mesh.vertices, mesh.faces)
    assert report.degenerate_face_count == report.duplicate_face_count == 0
    assert report.inconsistent_winding_edge_count == report.non_manifold_vertex_count == 0
    assert report.boundary_edge_count == 8


def test_unknown_corner_is_not_filled_with_a_zero_distance():
    indices = [index for index in product(range(2), repeat=3) if index != (1, 1, 1)]
    volume = sampled_volume(lambda point: point[0] - 1, VoxelGrid(1.0), indices)
    assert extract_surface(volume) == TriangleMesh((), ())


def test_minimum_weight_applies_to_all_eight_cell_corners():
    volume = sampled_volume(lambda point: point[0] - 1, VoxelGrid(1.0), product(range(2), repeat=3))
    assert extract_surface(volume, min_weight=1.0).faces
    assert extract_surface(volume, min_weight=1.01) == TriangleMesh((), ())


def test_surface_is_deterministic_under_input_insertion_order():
    indices = list(product(range(3), repeat=3))
    grid = VoxelGrid(0.5)
    first = sampled_volume(lambda point: point[0] + point[2] - 1.1, grid, indices)
    second = sampled_volume(lambda point: point[0] + point[2] - 1.1, grid, reversed(indices))
    assert extract_surface(first) == extract_surface(second)


@pytest.mark.parametrize("distance", [-1.0, 0.0, 1.0])
def test_constant_field_has_no_surface(distance):
    volume = sampled_volume(lambda point: distance, VoxelGrid(1.0), product(range(2), repeat=3))
    assert extract_surface(volume) == TriangleMesh((), ())


def test_empty_volume_with_grid_has_empty_surface():
    assert extract_surface(WeightedTSDF(grid=VoxelGrid(1.0))) == TriangleMesh((), ())


def test_volume_without_grid_is_rejected():
    with pytest.raises(ValueError, match="explicit voxel grid"):
        extract_surface(WeightedTSDF())


@pytest.mark.parametrize("min_weight", [-1.0, float("inf"), float("nan")])
def test_invalid_weight_threshold_is_rejected(min_weight):
    with pytest.raises(ValueError, match="min_weight"):
        extract_surface(WeightedTSDF(grid=VoxelGrid(1.0)), min_weight=min_weight)


def test_obj_export_preserves_coordinates_and_one_based_face_indices(tmp_path):
    mesh = TriangleMesh(((0.25, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((0, 1, 2),))
    output = write_obj(mesh, tmp_path / "plane.obj")
    lines = output.read_text().splitlines()
    assert lines[1] == "v 0.25 0 0"
    assert lines[-1] == "f 1 2 3"
    assert write_obj(mesh, output).read_text().splitlines() == lines


def test_obj_rejects_invalid_indices_before_creating_file(tmp_path):
    output = tmp_path / "invalid.obj"
    with pytest.raises(ValueError, match="outside"):
        write_obj(TriangleMesh(((0.0, 0.0, 0.0),), ((0, 1, 2),)), output)
    assert not output.exists()
