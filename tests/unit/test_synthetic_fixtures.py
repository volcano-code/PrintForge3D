import math

import pytest

from printforge.evaluation.synthetic import look_at, render_sphere, sphere_reference_points
from printforge.foundation_models.contracts import CameraIntrinsics


def test_analytic_sphere_depth_is_camera_z_with_rotated_translated_camera():
    pose = look_at((2.0, 0.0, 0.0))
    depth = render_sphere(CameraIntrinsics(10, 10, 1, 1, 3, 3), pose, radius=0.6)
    assert depth[1][1] == pytest.approx(1.4)
    for v, row in enumerate(depth):
        for u, z in enumerate(row):
            assert z > 0
            camera = ((u - 1) * z / 10, (v - 1) * z / 10, z)
            world = tuple(sum(pose[r][c] * camera[c] for c in range(3)) + pose[r][3]
                          for r in range(3))
            assert math.hypot(*world) == pytest.approx(0.6)


def test_sphere_background_is_unknown_zero_depth():
    depth = render_sphere(CameraIntrinsics(1, 1, 1, 1, 3, 3), look_at((0, 0, 2)))
    assert depth[0][0] == 0
    assert depth[1][1] > 0


def test_reference_samples_have_known_radius_and_cover_both_hemispheres():
    points = sphere_reference_points(0.6, 128)
    assert len(points) == 128
    assert all(math.hypot(*point) == pytest.approx(0.6) for point in points)
    assert min(point[1] for point in points) < -0.59
    assert max(point[1] for point in points) > 0.59


def test_look_at_requires_nonzero_view_direction():
    with pytest.raises(ValueError, match="nonzero"):
        look_at((0.0, 0.0, 0.0))
