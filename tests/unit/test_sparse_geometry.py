"""Independent synthetic projection checks for the RGB-only geometry path."""
import hashlib
import json
from copy import deepcopy
from dataclasses import replace

import pytest

from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.reconstruction import sparse_geometry as sparse

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
Image = pytest.importorskip("PIL.Image")


def _pose(centre=(0, 0, 0), rotation=(0, 0, 0)):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.array(rotation, dtype=np.float64))[0]
    result[:3, 3] = centre
    return result


def _project(points, pose, camera):
    # Independently use homogeneous inversion rather than the implementation's
    # row-vector camera-point expression, checking camera-to-world direction.
    homogeneous = np.column_stack((points, np.ones(len(points))))
    local = (np.linalg.inv(pose) @ homogeneous.T).T
    return np.column_stack((camera.fx * local[:, 0] / local[:, 2] + camera.cx,
                            camera.fy * local[:, 1] / local[:, 2] + camera.cy))


def _descriptors(count):
    return np.random.default_rng(912).uniform(0, 255, (count, 128)).astype(np.float32)


def _input_files(tmp_path, rgb=None):
    if rgb is None:
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    paths = []
    for i in range(4):
        path = tmp_path / f"view{i}.png"
        Image.fromarray(rgb).save(path)
        paths.append(path)
    return paths


def _scene(tmp_path, monkeypatch, *, count=48, outliers=0):
    cameras = [CameraIntrinsics(350 + 5 * i, 340 + 3 * i, 320, 240, 640, 480)
               for i in range(4)]
    rng = np.random.default_rng(113)
    points = rng.uniform((-0.8, -0.7, 3.5), (1, 0.8, 6.5), (count, 3))
    relative = [_pose(), _pose((0.65, 0.02, 0.01), (0.01, 0.035, -0.012)),
                _pose((0.18, 0.11, -0.04), (0.025, -0.04, 0.018)),
                _pose((-0.12, 0.21, 0.05), (-0.03, 0.015, -0.025))]
    gauge = _pose((7.1, -3.2, 4.7), (0.2, -0.4, 0.1))
    supplied = [gauge @ relative[0], gauge @ relative[1], None, None]
    descriptors = _descriptors(count)
    features = [{"pixels": _project(points, pose, camera), "descriptors": descriptors.copy()}
                for pose, camera in zip(relative, cameras, strict=True)]
    if outliers:
        features[2]["pixels"][:outliers] += [95, -75]
    called = []

    def feature_provider(rgb, settings):
        called.append((rgb.shape, settings))
        return deepcopy(features[(len(called) - 1) % 4])

    monkeypatch.setattr(sparse, "_extract_features", feature_provider)
    kwargs = {"camera_intrinsics": cameras, "anchor_poses": supplied,
              "image_ids": ["rgb0", "rgb1", "rgb2", "rgb3"],
              "measurement_source": "synthetic measured poses in metres"}
    return _input_files(tmp_path), kwargs, points, relative, features, called


def _without_timings(audit):
    result = deepcopy(audit)
    result["runtime"] = {key: value for key, value in result["runtime"].items()
                         if not key.endswith("_seconds")}
    return result


def test_known_projection_recovers_camera0_gauge_without_additional_pose_inputs(
    tmp_path, monkeypatch,
):
    paths, kwargs, expected_points, expected_poses, features, calls = _scene(tmp_path, monkeypatch)
    original = deepcopy(kwargs)
    actual = sparse.reconstruct_sparse_geometry(paths, **kwargs)
    np.testing.assert_allclose(actual["points_world"], expected_points, rtol=0, atol=2e-12)
    for i, expected in enumerate(expected_poses):
        np.testing.assert_allclose(actual["camera_poses"][i], expected, rtol=0, atol=2e-10)
        observation = actual["observations"][i]
        np.testing.assert_array_equal(observation["point_indices"], np.arange(len(expected_points)))
        np.testing.assert_allclose(observation["pixels"], features[i]["pixels"], rtol=0, atol=1e-12)
    assert len(calls) == 4
    assert all(shape == (480, 640, 3) for shape, _ in calls)
    for a, b in zip(original["anchor_poses"][:2], kwargs["anchor_poses"][:2], strict=True):
        np.testing.assert_array_equal(a, b)
    actual["camera_poses"][1][0, 3] = -100
    np.testing.assert_array_equal(kwargs["anchor_poses"][1], original["anchor_poses"][1])


def test_ransac_outliers_cannot_reach_depth_calibration_observations(tmp_path, monkeypatch):
    paths, kwargs, points, poses, _, _ = _scene(tmp_path, monkeypatch, outliers=9)
    actual = sparse.reconstruct_sparse_geometry(paths, **kwargs)
    target = actual["observations"][2]
    assert len(target["point_indices"]) >= 12
    assert not set(range(9)) & set(target["point_indices"])
    np.testing.assert_allclose(actual["camera_poses"][2], poses[2], rtol=0, atol=2e-9)
    audit = actual["audit"]["views"][2]
    assert audit["candidate_correspondence_count"] == len(points)
    assert audit["validated_inlier_count"] == len(target["point_indices"])
    assert audit["validated_inlier_count"] < audit["candidate_correspondence_count"]
    assert max(audit["reprojection_errors_pixels"]) <= 2
    assert audit["accepted_point_indices"] == target["point_indices"].tolist()


def test_fixed_seed_results_are_exactly_repeatable(tmp_path, monkeypatch):
    paths, kwargs, _, _, _, _ = _scene(tmp_path, monkeypatch, outliers=9)
    a = sparse.reconstruct_sparse_geometry(paths, **kwargs)
    b = sparse.reconstruct_sparse_geometry(paths, **kwargs)
    np.testing.assert_array_equal(a["points_world"], b["points_world"])
    for i in range(4):
        np.testing.assert_array_equal(a["camera_poses"][i], b["camera_poses"][i])
        for key in ("point_indices", "pixels"):
            np.testing.assert_array_equal(a["observations"][i][key], b["observations"][i][key])
    assert _without_timings(a["audit"]) == _without_timings(b["audit"])


def test_audit_binds_original_image_bytes_k_poses_and_actual_runtime(tmp_path, monkeypatch):
    paths, kwargs, _, _, _, _ = _scene(tmp_path, monkeypatch)
    audit = sparse.reconstruct_sparse_geometry(paths, **kwargs)["audit"]
    assert json.loads(json.dumps(audit, allow_nan=False)) == audit
    assert audit["measurement_source"] == kwargs["measurement_source"]
    assert audit["input_modalities"] == ["rgb", "intrinsics", "camera_poses"]
    assert audit["reference_depth_or_xyz_used"] is False
    assert audit["additional_view_pose_inputs"] is False
    assert audit["metric_scale_verified"] is False
    assert audit["physical_scale_verified"] is False
    assert audit["length_unit"] == "meter"
    assert audit["runtime"]["opencv_version"] == cv2.__version__
    assert audit["runtime"]["opencv_threads"] == 1
    assert audit["runtime"]["opencl_enabled"] is False
    assert audit["settings"] == sparse.sparse_geometry_settings()
    for i, path in enumerate(paths):
        record = audit["inputs"]["images"][i]
        assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert record["size_bytes"] == path.stat().st_size
        assert record["image_id"] == kwargs["image_ids"][i]
        assert record["width"] == 640 and record["height"] == 480
        assert audit["inputs"]["camera_intrinsics"][i]["fx"] == kwargs["camera_intrinsics"][i].fx
    assert audit["inputs"]["anchor_poses"][2:] == [None, None]
    assert audit["views"][2]["random_seed"] == 260073
    assert audit["views"][3]["random_seed"] == 260074


def test_pair_filters_epipolar_outlier_behind_camera_and_low_parallax():
    camera = CameraIntrinsics(200, 200, 100, 80, 200, 160)
    poses = [_pose(), _pose((0.5, 0, 0))]
    points = np.array([[0.1, 0.1, 4], [-0.2, 0.2, 5], [0.3, 0.1, -3],
                       [0.1, 0.1, 1000], [-0.1, -0.2, 5]])
    pixels = [_project(points, pose, camera) for pose in poses]
    pixels[1][-1, 1] += 4
    descriptors = _descriptors(len(points))
    features = [{"pixels": pixel, "descriptors": descriptors.copy()} for pixel in pixels]
    matrix = np.array([[200, 0, 100], [0, 200, 80], [0, 0, 1]], dtype=np.float64)
    actual, indices, observations, audit = sparse._triangulate_pair(
        *features, [matrix, matrix], poses, sparse.sparse_geometry_settings(),
    )
    np.testing.assert_allclose(actual, points[:2], atol=1e-12)
    np.testing.assert_array_equal(indices, [[0, 0], [1, 1]])
    assert audit["matched_pair_count"] == 5
    assert audit["epipolar_pass_count"] == 4
    assert audit["finite_dlt_count"] == 4
    assert audit["positive_depth_count"] == 3
    assert audit["triangulation_angle_pass_count"] == 2
    assert audit["landmark_count"] == 2
    assert all(observation.shape == (2, 2) for observation in observations)


def test_known_epipolar_gate_uses_maximum_distance_in_both_images():
    first = CameraIntrinsics(100, 100, 50, 40, 100, 80)
    second = CameraIntrinsics(400, 400, 200, 160, 400, 320)
    points = np.array([[0.1, 0.2, 4], [-0.3, -0.1, 5]])
    poses = [_pose(), _pose((0.5, 0, 0))]
    pixels = [_project(points, pose, camera)
              for pose, camera in zip(poses, (first, second), strict=True)]
    # Three pixels in camera 1 correspond to only .75 pixel in camera 0.
    # An average/one-sided gate would accept it; the maximum-distance gate must not.
    pixels[1][0, 1] += 3
    features = [{"pixels": value, "descriptors": _descriptors(2)} for value in pixels]
    matrices = [np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]])
                for c in (first, second)]
    actual, indices, _, audit = sparse._triangulate_pair(
        *features, matrices, poses, sparse.sparse_geometry_settings(),
    )
    np.testing.assert_allclose(actual, points[1:], atol=1e-12)
    np.testing.assert_array_equal(indices, [[1, 1]])
    assert audit["epipolar_pass_count"] == 1


def test_too_few_landmarks_keep_anchor_poses_but_no_later_pose_or_observations(
    tmp_path, monkeypatch,
):
    paths, kwargs, points, poses, _, _ = _scene(tmp_path, monkeypatch, count=10)
    actual = sparse.reconstruct_sparse_geometry(paths, **kwargs)
    assert len(actual["points_world"]) == len(points)
    for i in (0, 1):
        np.testing.assert_allclose(actual["camera_poses"][i], poses[i], atol=1e-12)
    for i in (2, 3):
        assert actual["camera_poses"][i] is None
        assert actual["observations"][i]["point_indices"].shape == (0,)
        assert actual["observations"][i]["pixels"].shape == (0, 2)
        assert actual["audit"]["views"][i]["reason"] == "insufficient_landmark_matches"


def test_refinement_is_revalidated_before_releasing_inliers(tmp_path, monkeypatch):
    paths, kwargs, _, _, _, _ = _scene(tmp_path, monkeypatch)
    original = cv2.solvePnPRefineLM

    def wrong_refinement(*args, **kwargs):
        rotation, translation = original(*args, **kwargs)
        return rotation, translation + np.array([[0], [0], [50]])

    monkeypatch.setattr(cv2, "solvePnPRefineLM", wrong_refinement)
    actual = sparse.reconstruct_sparse_geometry(paths, **kwargs)
    for i in (2, 3):
        assert actual["camera_poses"][i] is None
        assert len(actual["observations"][i]["point_indices"]) == 0
        record = actual["audit"]["views"][i]
        assert record["ransac_inlier_count"] >= 12
        assert record["validated_inlier_count"] < 12
        assert record["reason"] == "insufficient_validated_inliers"


def test_opencv_pnp_failure_is_explicit_and_has_no_hidden_pose_fallback(tmp_path, monkeypatch):
    paths, kwargs, _, _, _, _ = _scene(tmp_path, monkeypatch)

    def fail(*args, **kwargs):
        raise cv2.error("synthetic solver failure")

    monkeypatch.setattr(cv2, "solvePnPRansac", fail)
    actual = sparse.reconstruct_sparse_geometry(paths, **kwargs)
    assert actual["camera_poses"][2:] == [None, None]
    for record in actual["audit"]["views"][2:]:
        assert record["reason"] == "pnp_ransac_error"
        assert "synthetic solver failure" in record["opencv_error"]


def test_two_anchor_descriptor_matches_are_deduplicated_by_point_and_target(monkeypatch):
    candidates = [
        (np.array([[0, 1], [1, 2], [2, 3]]), np.array([9., 4., 5.]), {}),
        (np.array([[0, 1], [1, 4], [3, 3]]), np.array([3., 2., 1.]), {}),
    ]
    iterator = iter(candidates)
    monkeypatch.setattr(sparse, "_reciprocal_matches", lambda *args: next(iterator))
    features = [{"descriptors": _descriptors(6)} for _ in range(4)]
    points, targets, audit = sparse._match_landmarks(
        features, np.column_stack((np.arange(4), np.arange(4))), 2,
        sparse.sparse_geometry_settings(),
    )
    np.testing.assert_array_equal(points, [0, 1, 3])
    np.testing.assert_array_equal(targets, [1, 4, 3])
    assert len(set(points)) == len(points) == len(set(targets))
    assert audit["raw_candidate_count"] == 6
    assert audit["duplicate_pair_count"] == 1
    assert audit["duplicate_point_rejection_count"] == 1
    assert audit["duplicate_target_rejection_count"] == 1


@pytest.mark.parametrize("change,match", [
    ("late_pose", "only the first two"),
    ("missing_anchor", "only the first two"),
    ("same_anchor", "nonzero baseline"),
    ("nonrigid_anchor", "orthonormal"),
    ("distortion", "undistorted"),
    ("camera_dimensions", "dimensions"),
    ("duplicate_ids", "distinct"),
    ("empty_source", "provenance"),
    ("three_images", "four items"),
])
def test_invalid_or_undeclared_inputs_fail_before_geometry(tmp_path, monkeypatch, change, match):
    paths, kwargs, _, _, _, calls = _scene(tmp_path, monkeypatch)
    if change == "late_pose":
        kwargs["anchor_poses"][2] = _pose()
    elif change == "missing_anchor":
        kwargs["anchor_poses"][0] = None
    elif change == "same_anchor":
        kwargs["anchor_poses"][1] = kwargs["anchor_poses"][0].copy()
    elif change == "nonrigid_anchor":
        kwargs["anchor_poses"][0][0, 0] *= 2
    elif change == "distortion":
        kwargs["camera_intrinsics"][0] = replace(kwargs["camera_intrinsics"][0], distortion=(0.1,))
    elif change == "camera_dimensions":
        kwargs["camera_intrinsics"][0] = replace(kwargs["camera_intrinsics"][0], width=518)
    elif change == "duplicate_ids":
        kwargs["image_ids"][1] = kwargs["image_ids"][0]
    elif change == "empty_source":
        kwargs["measurement_source"] = "  "
    elif change == "three_images":
        paths = paths[:3]
    with pytest.raises(ValueError, match=match):
        sparse.reconstruct_sparse_geometry(paths, **kwargs)
    assert not calls


def test_two_pose_input_matches_padded_four_pose_input(tmp_path, monkeypatch):
    paths, kwargs, _, _, _, _ = _scene(tmp_path, monkeypatch)
    full = sparse.reconstruct_sparse_geometry(paths, **kwargs)
    kwargs["anchor_poses"] = kwargs["anchor_poses"][:2]
    pair = sparse.reconstruct_sparse_geometry(paths, **kwargs)
    np.testing.assert_array_equal(full["points_world"], pair["points_world"])
    assert _without_timings(full["audit"]) == _without_timings(pair["audit"])


def test_rotated_exif_is_rejected_without_rotating_known_intrinsics(tmp_path, monkeypatch):
    paths, kwargs, _, _, _, calls = _scene(tmp_path, monkeypatch)
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (640, 480)).save(paths[0], exif=exif)
    with pytest.raises(ValueError, match="identity EXIF"):
        sparse.reconstruct_sparse_geometry(paths, **kwargs)
    assert not calls


def test_textureless_images_return_empty_geometry_with_valid_hard_anchors(tmp_path):
    paths = _input_files(tmp_path)
    cameras = [CameraIntrinsics(350, 340, 320, 240, 640, 480)] * 4
    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(3)
    try:
        actual = sparse.reconstruct_sparse_geometry(
            paths, camera_intrinsics=cameras, anchor_poses=[_pose(), _pose((0.5, 0, 0))],
            image_ids=["a", "b", "c", "d"], measurement_source="synthetic rigid fixture",
        )
        assert cv2.getNumThreads() == 3
    finally:
        cv2.setNumThreads(previous_threads)
    assert actual["points_world"].shape == (0, 3)
    assert actual["camera_poses"][2:] == [None, None]
    assert actual["audit"]["first_pair"]["reason"] == "no_reciprocal_anchor_matches"
    assert all(view["feature_count"] == 0 for view in actual["audit"]["views"])
    for observation in actual["observations"]:
        assert observation["point_indices"].dtype == np.int64
        assert observation["pixels"].shape == (0, 2)
    json.dumps(actual["audit"], allow_nan=False)


def test_real_sift_and_reciprocal_matching_on_synthetic_rgb_texture(tmp_path):
    # Actual pinned SIFT, descriptor matching, DLT, RANSAC, and refinement; no
    # benchmark image or score is consulted. Images show a translated plane.
    rng = np.random.default_rng(829)
    texture = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), 0.6)
    shifts = [(0, 0), (-35, 0), (-14, -7), (7, -14)]
    paths = []
    for i, (x, y) in enumerate(shifts):
        rgb = cv2.warpAffine(texture, np.array([[1., 0, x], [0, 1., y]]), (640, 480))
        path = tmp_path / f"texture{i}.png"
        Image.fromarray(rgb).save(path)
        paths.append(path)
    actual = sparse.reconstruct_sparse_geometry(
        paths, camera_intrinsics=[CameraIntrinsics(350, 350, 320, 240, 640, 480)] * 4,
        anchor_poses=[_pose(), _pose((0.5, 0, 0))], image_ids=["a", "b", "c", "d"],
        measurement_source="synthetic calibrated planar rig",
    )
    assert all(0 < view["feature_count"] <= 4000 for view in actual["audit"]["views"])
    assert len(actual["points_world"]) >= 12
    np.testing.assert_allclose(np.median(actual["points_world"][:, 2]), 5., atol=0.05)
    assert actual["audit"]["settings"]["sift_enable_precise_upscale"] is True
    assert actual["audit"]["runtime"]["opencv_threads"] == 1
    for i in (2, 3):
        if actual["camera_poses"][i] is not None:
            assert len(actual["observations"][i]["point_indices"]) >= 12
            assert max(actual["audit"]["views"][i]["reprojection_errors_pixels"]) <= 2
        else:
            assert actual["audit"]["views"][i]["reason"] is not None


def test_settings_cannot_be_changed_through_a_previous_return_value():
    settings = sparse.sparse_geometry_settings()
    settings["ratio_threshold"] = 1
    settings["maximum_features"] = 100000
    assert sparse.sparse_geometry_settings()["ratio_threshold"] == 0.75
    assert sparse.sparse_geometry_settings()["maximum_features"] == 4000
