"""Parity checks for the optional native extension.

The dependency-light suite may skip this module. The dedicated native CI job
must import _printforge explicitly before running these tests so a missing
extension cannot silently turn that job green.
"""

import pytest

from printforge.evaluation.geometry import point_rmse

native = pytest.importorskip("_printforge")


def native_points(points):
    converted = []
    for x, y, z in points:
        point = native.Vec3()
        point.x, point.y, point.z = x, y, z
        converted.append(point)
    return converted


def test_vec3_exposes_default_and_mutable_double_coordinates():
    point = native.Vec3()
    assert (point.x, point.y, point.z) == (0.0, 0.0, 0.0)
    point.x, point.y, point.z = -1.25, 2.5, 0.125
    assert (point.x, point.y, point.z) == (-1.25, 2.5, 0.125)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ((-1, 2, -3), (2, -2, -3)),
        ((0.125, -2.5, 1.75), (-0.5, 0.75, -1.125)),
        ((1_000_000, -2_000_000, 3_000_000), (1_000_003, -1_999_996, 3_000_000)),
    ],
)
def test_native_squared_distance_matches_python_one_point_rmse(source, target):
    first, second = native_points([source, target])
    expected = point_rmse([source], [target]) ** 2
    assert native.squared_distance(first, second) == pytest.approx(expected, rel=1e-12)
    assert native.squared_distance(second, first) == pytest.approx(expected, rel=1e-12)


def test_native_rmse_matches_python_for_nonuniform_errors():
    source = [(0, 0, 0), (-1, 2, 3), (0.5, -0.25, 1.75)]
    target = [(3, 4, 0), (-1, 2, 6), (-1.5, 0.75, 0.25)]
    expected = point_rmse(source, target)
    actual = native.point_cloud_rmse(native_points(source), native_points(target))
    assert actual == pytest.approx(expected, rel=1e-12)
    assert native.point_cloud_rmse(native_points(source), native_points(source)) == 0.0


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ([], []),
        ([(1, 2, 3)], []),
        ([], [(1, 2, 3)]),
        ([(1, 2, 3), (4, 5, 6)], [(1, 2, 3)]),
    ],
)
def test_native_rmse_rejects_invalid_sizes_like_python(source, target):
    with pytest.raises(ValueError):
        point_rmse(source, target)
    with pytest.raises(ValueError, match="non-empty and have equal size"):
        native.point_cloud_rmse(native_points(source), native_points(target))
