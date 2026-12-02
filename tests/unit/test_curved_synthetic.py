import pytest

from printforge.evaluation.curved import (
    ellipsoid_reference_mesh,
    ellipsoid_reference_points,
    render_ellipsoid,
)
from printforge.evaluation.synthetic import look_at
from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.mesh import analyze_triangle_mesh


def test_ellipsoid_depth_is_camera_z_for_rotated_translated_camera():
    axes = (0.6, 0.45, 0.35)
    pose = look_at((2.0, 0.0, 0.0))
    intrinsics = CameraIntrinsics(10, 10, 1, 1, 3, 3)
    depth = render_ellipsoid(intrinsics, pose, radii=axes)
    assert depth[1][1] == 1.4
    for v, row in enumerate(depth):
        for u, value in enumerate(row):
            if value <= 0:
                continue
            camera = ((u - 1) * value / 10, (v - 1) * value / 10, value)
            world = tuple(
                sum(pose[r][c] * camera[c] for c in range(3)) + pose[r][3]
                for r in range(3)
            )
            implicit = sum((world[i] / axes[i]) ** 2 for i in range(3))
            assert implicit == pytest.approx(1.0, abs=1e-10)


def test_ellipsoid_background_is_unknown_zero_depth():
    depth = render_ellipsoid(
        CameraIntrinsics(1, 1, 1, 1, 3, 3),
        look_at((0.0, 0.0, 2.0)),
    )
    assert depth[0][0] == 0.0
    assert depth[1][1] > 0.0


def test_ellipsoid_reference_samples_and_mesh_match_analytic_shape():
    axes = (0.6, 0.45, 0.35)
    points = ellipsoid_reference_points(axes, count=128)
    assert len(points) == 128
    assert all(
        sum((point[i] / axes[i]) ** 2 for i in range(3)) == pytest.approx(1.0)
        for point in points
    )
    mesh = ellipsoid_reference_mesh(axes)
    report = analyze_triangle_mesh(mesh.vertices, mesh.faces, area_epsilon=0.0)
    assert report.degenerate_face_count == 0
    assert report.duplicate_face_count == 0
    assert report.non_manifold_edge_count == 0
    assert len(mesh.faces) > 1000
