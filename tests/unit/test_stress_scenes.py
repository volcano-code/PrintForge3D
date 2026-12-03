"""Independent geometric and corruption checks for the stress fixtures."""
import math

import pytest

from printforge.evaluation.stress_scenes import (
    DEFAULT_SPHERES,
    Sphere,
    build_stress_case,
    distance_to_scene,
    reference_mesh,
    reference_points,
    reference_sample_counts,
    render_scene,
)
from printforge.evaluation.synthetic import look_at
from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.mesh.topology import analyze_triangle_mesh


def test_renderer_selects_nearest_surface_when_objects_overlap_in_image():
    intrinsics = CameraIntrinsics(10, 10, 1, 1, 3, 3)
    pose = look_at((0, 0, -2))
    near, far = Sphere((0, 0, 0), 0.4), Sphere((0, 0, 1.2), 0.3)
    depth = render_scene(intrinsics, pose, spheres=(far, near))
    assert depth[1][1] == pytest.approx(1.6)
    far_only = render_scene(intrinsics, pose, spheres=(far,))
    assert far_only[1][1] == pytest.approx(2.9)
    assert depth == render_scene(intrinsics, pose, spheres=(near, far))


def test_renderer_uses_camera_z_not_ray_length():
    intrinsics = CameraIntrinsics(10, 10, 1, 1, 3, 3)
    pose = look_at((0, 0, -2))
    sphere = Sphere((0, 0, 0), 0.4)
    z = render_scene(intrinsics, pose, spheres=(sphere,))[1][2]
    assert z > 0
    # At u=2 the camera ray is (0.1,0,1), so its Euclidean length exceeds Z.
    world_point = (-0.1 * z, 0.0, z - 2.0)
    assert math.hypot(*world_point) == pytest.approx(0.4)
    assert math.dist(world_point, (0, 0, -2)) > z


def test_renderer_respects_rotated_pose_and_background():
    intrinsics = CameraIntrinsics(1, 1, 1, 1, 3, 3)
    depth = render_scene(intrinsics, look_at((2, 0, 0)), spheres=(Sphere((0, 0, 0), 0.4),))
    assert depth[1][1] == pytest.approx(1.6)
    assert depth[0][0] == 0.0


def test_renderer_rejects_overlapping_geometry_and_distorted_camera():
    intrinsics = CameraIntrinsics(1, 1, 0, 0, 1, 1)
    with pytest.raises(ValueError, match="disjoint"):
        render_scene(intrinsics, look_at((0, 0, -2)),
                     spheres=(Sphere((0, 0, 0), 1), Sphere((1, 0, 0), 1)))
    distorted = CameraIntrinsics(1, 1, 0, 0, 1, 1, distortion=(0.01,))
    with pytest.raises(ValueError, match="undistorted"):
        render_scene(distorted, look_at((0, 0, -2)))


def test_reference_sampling_is_area_weighted_and_on_true_surfaces():
    counts = reference_sample_counts(count=256)
    assert counts == (174, 82)
    points = reference_points(count=256)
    assert len(points) == 256
    start = 0
    total_weight = sum(sphere.radius**2 for sphere in DEFAULT_SPHERES)
    for sphere, allocated in zip(DEFAULT_SPHERES, counts, strict=True):
        quota = 256 * sphere.radius**2 / total_weight
        assert abs(allocated - quota) < 1
        assert all(math.dist(point, sphere.center) == pytest.approx(sphere.radius)
                   for point in points[start:start + allocated])
        start += allocated
    assert max(distance_to_scene(point) for point in points) < 1e-14


def test_analytic_distance_measures_nearest_surface_not_nearest_center():
    scene = (Sphere((0, 0, 0), 1.0), Sphere((2.0, 0, 0), 0.1))
    assert distance_to_scene((1.1, 0, 0), scene) == pytest.approx(0.1)
    assert distance_to_scene((0.0, 0, 0), scene) == pytest.approx(1.0)


def test_review_mesh_is_closed_and_uses_correct_world_centres():
    mesh = reference_mesh()
    report = analyze_triangle_mesh(mesh.vertices, mesh.faces)
    assert report.watertight
    assert report.non_manifold_vertex_count == 0
    assert report.inconsistent_winding_edge_count == 0
    assert max(distance_to_scene(point) for point in mesh.vertices) < 1e-14


@pytest.mark.parametrize("corruption", ["clean", "missing", "invalid", "near_outliers",
                                       "far_outliers", "mixed"])
def test_corruptions_are_deterministic_and_retain_unit_base_confidence(corruption):
    first = build_stress_case("fixture", image_size=16, view_count=4, corruption=corruption)
    second = build_stress_case("fixture", image_size=16, view_count=4, corruption=corruption)
    # repr also compares the intentional NaNs, whose numeric equality is false.
    assert repr(first.views) == repr(second.views)
    assert first.metadata == second.metadata
    assert all(value == 1 for view in first.views for row in view.confidence for value in row)


@pytest.mark.parametrize("corruption,offset", [("near_outliers", -0.24),
                                              ("far_outliers", 0.24)])
def test_outlier_offsets_are_confined_to_declared_patch(corruption, offset):
    clean = build_stress_case("clean", image_size=16, view_count=4)
    corrupt = build_stress_case("corrupt", image_size=16, view_count=4, corruption=corruption)
    changes = 0
    for index, (before, after) in enumerate(zip(clean.views, corrupt.views, strict=True)):
        for v in range(16):
            for u in range(16):
                delta = after.depth[v][u] - before.depth[v][u]
                if delta:
                    assert index % 3 == 0 and 4 <= u < 12 and 4 <= v < 12
                    assert delta == pytest.approx(offset)
                    changes += 1
    assert changes > 0
    assert changes == sum(
        counts[corruption] for counts in corrupt.metadata["per_view_pixel_counts"]
    )


def test_invalid_depth_case_contains_all_documented_invalid_values():
    case = build_stress_case("invalid", image_size=32, corruption="invalid")
    values = [value for view in case.views for row in view.depth for value in row]
    assert any(math.isnan(value) for value in values)
    assert any(value == math.inf for value in values)
    assert any(value == -1.0 for value in values)
    assert any(value == 0.0 for value in values)
    assert sum(counts["invalid"] for counts in case.metadata["per_view_pixel_counts"]) > 0


def test_missing_case_keeps_truth_and_roi_and_removes_only_foreground():
    clean = build_stress_case("clean", image_size=16, view_count=4)
    missing = build_stress_case("missing", image_size=16, view_count=4, corruption="missing")
    assert missing.spheres == clean.spheres
    assert missing.voxel_bounds == clean.voxel_bounds
    removed = 0
    for first, second in zip(clean.views, missing.views, strict=True):
        for before_row, after_row in zip(first.depth, second.depth, strict=True):
            for before, after in zip(before_row, after_row, strict=True):
                assert after == before or (before > 0 and after == 0)
                removed += before > 0 and after == 0
    assert removed > 0
    assert removed == sum(counts["missing"] for counts in missing.metadata["per_view_pixel_counts"])


@pytest.mark.parametrize("changes", [{"pose_translation_m": 0.025},
                                     {"pose_rotation_degrees": 1.5}])
def test_pose_error_changes_supplied_calibration_but_not_rendered_truth(changes):
    clean = build_stress_case("clean", image_size=16, view_count=4)
    perturbed = build_stress_case("perturbed", image_size=16, view_count=4, **changes)
    assert clean.metadata["world_from_camera_true"] == perturbed.metadata["world_from_camera_true"]
    for first, second in zip(clean.views, perturbed.views, strict=True):
        assert first.depth == second.depth
        assert first.world_from_camera != second.world_from_camera
    assert clean.grid == perturbed.grid and clean.voxel_bounds == perturbed.voxel_bounds


def test_partial_trajectory_retains_entire_reference_geometry():
    full = build_stress_case("full", image_size=16, view_count=4)
    partial = build_stress_case("partial", image_size=16, view_count=4, partial_arc_degrees=120)
    assert partial.spheres == full.spheres
    assert partial.voxel_bounds == full.voxel_bounds
    assert reference_points(partial.spheres) == reference_points(full.spheres)
    assert all(view.world_from_camera[0][3] > 0 for view in partial.views)
    assert any(view.world_from_camera[0][3] < 0 for view in full.views)


@pytest.mark.parametrize("denser_count", [8, 12])
def test_view_count_ablation_preserves_existing_camera_locations(denser_count):
    sparse = build_stress_case("sparse", image_size=16, view_count=4)
    dense = build_stress_case("dense", image_size=16, view_count=denser_count)
    for index, view in enumerate(sparse.views):
        other = dense.views[index * (denser_count // 4)]
        for row, other_row in zip(view.world_from_camera, other.world_from_camera, strict=True):
            assert row == pytest.approx(other_row)


@pytest.mark.parametrize("options", [
    {"image_size": True}, {"image_size": 8}, {"view_count": 1}, {"view_count": 25},
    {"voxel_size": 0}, {"voxel_size": math.nan}, {"seed": True},
    {"corruption": "unknown"}, {"partial_arc_degrees": 360},
    {"pose_translation_m": -1}, {"pose_rotation_degrees": math.inf},
])
def test_invalid_configuration_fails_before_rendering(options):
    with pytest.raises(ValueError):
        build_stress_case("bad", **options)
