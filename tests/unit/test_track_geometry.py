"""Track topology, fit isolation and independent synthetic camera geometry."""
import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.reconstruction import track_geometry as tracks


def test_import_and_input_validation_do_not_require_optional_packages():
    source = str(Path(__file__).resolve().parents[2] / "src")
    script = """
from printforge.reconstruction.track_geometry import reconstruct_track_geometry
try:
    reconstruct_track_geometry([], camera_intrinsics=[], anchor_poses=[],
                               image_ids=[], measurement_source='test')
except ValueError as error:
    assert 'exactly four items' in str(error)
else:
    raise AssertionError('invalid metadata was accepted')
import sys
assert 'numpy' not in sys.modules and 'cv2' not in sys.modules and 'PIL' not in sys.modules
"""
    subprocess.run([sys.executable, "-S", "-c", script],
                   env={**os.environ, "PYTHONPATH": source}, check=True, capture_output=True)


def _record(first, second, matches):
    return {"view_indices": [first, second], "matches": matches}


def test_graph_retains_transitive_anchor_connection_without_a_direct_edge():
    actual, audit = tracks._track_components([
        _record(0, 2, [[5, 8]]), _record(1, 2, [[7, 8]]), _record(2, 3, [[8, 11]]),
    ])
    assert actual == [{"component_index": 0, "keypoints": {0: 5, 1: 7, 2: 8, 3: 11},
                       "direct_anchor_edge": False}]
    assert audit["transitive_anchor_candidate_count"] == 1
    assert audit["components"][0]["nodes"] == [[0, 5], [1, 7], [2, 8], [3, 11]]
    assert len(audit["components"][0]["edges"]) == 3


def test_conflicted_component_is_rejected_whole_without_greedy_repair():
    actual, audit = tracks._track_components([
        _record(0, 1, [[0, 0], [1, 1], [2, 2]]),
        _record(0, 2, [[0, 0], [1, 1], [2, 2]]),
        _record(1, 2, [[0, 1], [2, 2]]),
    ])
    # The inconsistent edge joins two otherwise plausible anchor tracks. Neither
    # is rescued according to descriptor distance or a favourable future pose.
    assert [value["keypoints"] for value in actual] == [{0: 2, 1: 2, 2: 2}]
    assert audit["conflicting_component_count"] == 1
    rejected = [value for value in audit["components"] if value["repeated_views"]]
    assert rejected[0]["repeated_views"] == [0, 1, 2]
    assert rejected[0]["status"] == "rejected_repeated_view"


def test_graph_order_and_duplicate_edge_do_not_change_components():
    records = [_record(0, 1, [[3, 4], [0, 1]]), _record(1, 2, [[4, 6], [1, 2]]),
               _record(0, 3, [[3, 9]])]
    original = tracks._track_components(records)
    shuffled = [{**record, "matches": list(reversed(record["matches"]))}
                for record in reversed(records)] + [records[0]]
    assert tracks._track_components(shuffled) == original


def test_graph_without_both_anchors_is_not_a_metric_landmark():
    actual, audit = tracks._track_components([_record(1, 2, [[3, 4]])])
    assert actual == []
    assert audit["components"][0]["status"] == "no_anchor_pair"
    assert tracks._track_components([])[1]["component_count"] == 0


def test_settings_are_fresh_and_previous_sparse_settings_are_unmodified():
    settings = tracks.track_geometry_settings()
    assert settings["random_seed"] == 270071
    assert len(settings["graph_pairs"]) == 6
    assert settings["minimum_pose_inliers"] == 12
    assert settings["partition"]["rebalancing"] is False
    settings["partition"]["schema"] = "changed"
    settings["graph_pairs"][0][0] = 7
    assert tracks.track_geometry_settings()["partition"]["schema"] == tracks.SPLIT_SCHEMA
    assert tracks.track_geometry_settings()["graph_pairs"][0] == [0, 1]
    assert tracks.sparse_geometry_settings()["random_seed"] == 260071


@pytest.fixture(scope="class")
def numeric_runtime():
    global np, cv2, Image
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    Image = pytest.importorskip("PIL.Image")


def _pose(centre=(0, 0, 0), rotation=(0, 0, 0)):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))[0]
    result[:3, 3] = centre
    return result


def _project(points, pose, camera):
    homogeneous = np.column_stack((points, np.ones(len(points))))
    camera_points = (np.linalg.inv(pose) @ homogeneous.T).T
    return np.column_stack((camera.fx * camera_points[:, 0] / camera_points[:, 2] + camera.cx,
                            camera.fy * camera_points[:, 1] / camera_points[:, 2] + camera.cy))


def _paths(tmp_path, shape=(480, 640, 3)):
    paths = [tmp_path / f"view{i}.png" for i in range(4)]
    for path in paths:
        Image.fromarray(np.zeros(shape, dtype=np.uint8)).save(path)
    return paths


def _scene(tmp_path, monkeypatch, count=96):
    cameras = [CameraIntrinsics(350 + 5 * i, 340 + 3 * i, 320, 240, 640, 480)
               for i in range(4)]
    random = np.random.default_rng(113)
    points = random.uniform((-0.8, -0.7, 3.5), (1, 0.8, 6.5), (count, 3))
    poses = [_pose(), _pose((0.65, 0.02, 0.01), (0.01, 0.035, -0.012)),
             _pose((0.18, 0.11, -0.04), (0.025, -0.04, 0.018)),
             _pose((-0.12, 0.21, 0.05), (-0.03, 0.015, -0.025))]
    gauge = _pose((7.1, -3.2, 4.7), (0.2, -0.4, 0.1))
    descriptors = random.uniform(0, 255, (count, 128)).astype(np.float32)
    features = [{"pixels": _project(points, pose, camera), "descriptors": descriptors.copy()}
                for pose, camera in zip(poses, cameras, strict=True)]
    calls = []

    def extract(rgb, settings):
        calls.append(rgb.shape)
        return deepcopy(features[(len(calls) - 1) % 4])

    monkeypatch.setattr(tracks, "_extract_features", extract)
    kwargs = {"camera_intrinsics": cameras, "anchor_poses": [gauge @ poses[0], gauge @ poses[1]],
              "image_ids": ["rgb0", "rgb1", "rgb2", "rgb3"],
              "measurement_source": "synthetic externally supplied metre poses"}
    return _paths(tmp_path), kwargs, points, poses, features


def _without_timings(audit):
    result = deepcopy(audit)
    result["runtime"] = {key: value for key, value in result["runtime"].items()
                         if not key.endswith("_seconds")}
    return result


@pytest.mark.usefixtures("numeric_runtime")
class TestTrackNumerics:
    def test_known_camera_geometry_uses_fit_only_and_preserves_all_tracks(
        self, tmp_path, monkeypatch,
    ):
        paths, kwargs, points, poses, features = _scene(tmp_path, monkeypatch)
        actual = tracks.reconstruct_track_geometry(paths, **kwargs)
        np.testing.assert_allclose(actual["points_world"], points, rtol=0, atol=3e-12)
        assert actual["fit_mask"].dtype == np.bool_
        assert 12 < actual["fit_mask"].sum() < len(points)
        for i in range(4):
            # EPNP/LM stops at the fixed 1e-8 parameter criterion; the synthetic
            # geometric check allows sub-micrometre translation and rotation.
            np.testing.assert_allclose(actual["camera_poses"][i], poses[i], rtol=0, atol=1e-7)
            observation = actual["observations"][i]
            np.testing.assert_array_equal(observation["point_indices"], np.arange(len(points)))
            np.testing.assert_array_equal(observation["pixels"], features[i]["pixels"])
            audit = actual["audit"]["views"][i]
            assert audit["fit_candidate_point_indices"] == np.flatnonzero(
                actual["fit_mask"],
            ).tolist()
            if i >= 2:
                assert audit["accepted_point_indices"] == audit["fit_candidate_point_indices"]
                assert audit["random_seed"] == 270071 + i

    def test_validation_observations_never_enter_pose_solver_and_are_not_filtered(
        self, tmp_path, monkeypatch,
    ):
        paths, kwargs, _, poses, features = _scene(tmp_path, monkeypatch)
        before = tracks.reconstruct_track_geometry(paths, **kwargs)
        validation = np.flatnonzero(~before["fit_mask"])
        features[2]["pixels"][validation] += [120, -90]
        features[3]["pixels"][validation] += [-85, 100]
        original_solver = cv2.solvePnPRansac
        seen = []

        def check_solver(objects, pixels, *args, **options):
            seen.append(pixels.copy())
            expected = features[1 + len(seen)]["pixels"][before["fit_mask"]]
            np.testing.assert_array_equal(pixels, expected)
            return original_solver(objects, pixels, *args, **options)

        monkeypatch.setattr(cv2, "solvePnPRansac", check_solver)
        actual = tracks.reconstruct_track_geometry(paths, **kwargs)
        assert len(seen) == 2
        for i in (2, 3):
            np.testing.assert_allclose(actual["camera_poses"][i], poses[i], rtol=0, atol=1e-7)
            np.testing.assert_array_equal(actual["camera_poses"][i], before["camera_poses"][i])
            np.testing.assert_array_equal(actual["observations"][i]["pixels"][validation],
                                          features[i]["pixels"][validation])
            assert not set(validation) & set(actual["audit"]["views"][i]["accepted_point_indices"])

    def test_fit_outlier_rejection_does_not_remove_raw_observations(self, tmp_path, monkeypatch):
        paths, kwargs, _, poses, features = _scene(tmp_path, monkeypatch)
        before = tracks.reconstruct_track_geometry(paths, **kwargs)
        outliers = np.flatnonzero(before["fit_mask"])[:8]
        features[2]["pixels"][outliers] += [105, -80]
        actual = tracks.reconstruct_track_geometry(paths, **kwargs)
        np.testing.assert_allclose(actual["camera_poses"][2], poses[2], rtol=0, atol=2e-9)
        assert not set(outliers) & set(actual["audit"]["views"][2]["accepted_point_indices"])
        np.testing.assert_array_equal(actual["observations"][2]["pixels"][outliers],
                                      features[2]["pixels"][outliers])
        assert len(actual["observations"][2]["point_indices"]) == len(features[2]["pixels"])

    def test_partition_hashes_are_recomputable_and_not_rebalanced(self, tmp_path, monkeypatch):
        paths, kwargs, _, _, _ = _scene(tmp_path, monkeypatch)
        result = tracks.reconstruct_track_geometry(paths, **kwargs)
        partition = result["audit"]["partition"]
        entries = partition["entries"]
        for entry in entries:
            payload = entry["payload"]
            assert payload["anchor_image_ids"] == kwargs["image_ids"][:2]
            assert payload["anchor_image_sha256"] == [
                hashlib.sha256(path.read_bytes()).hexdigest() for path in paths[:2]
            ]
            encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            digest = hashlib.sha256(encoded).hexdigest()
            assert digest == entry["sha256"]
            assert (entry["role"] == "validation") == (int(digest[:8], 16) % 3 == 0)
        encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
        assert partition["sha256"] == hashlib.sha256(encoded).hexdigest()
        assert partition["fit_point_indices"] == np.flatnonzero(result["fit_mask"]).tolist()
        assert partition["validation_point_indices"] == np.flatnonzero(~result["fit_mask"]).tolist()
        assert partition["rebalanced"] is False

    def test_partition_role_is_independent_of_landmark_row_order(self):
        values = [{"keypoints": {0: i, 1: i + 100}} for i in range(17)]
        _, forward = tracks._partition_tracks(values, ["a", "b"], ["0" * 64, "1" * 64])
        _, backward = tracks._partition_tracks(values[::-1], ["a", "b"], ["0" * 64, "1" * 64])
        assert [entry["sha256"] for entry in forward["entries"]] == [
            entry["sha256"] for entry in reversed(backward["entries"])
        ]
        assert [entry["role"] for entry in forward["entries"]] == [
            entry["role"] for entry in reversed(backward["entries"])
        ]

    def test_small_fit_partition_returns_none_but_keeps_observations(self, tmp_path, monkeypatch):
        paths, kwargs, points, _, _ = _scene(tmp_path, monkeypatch, count=10)
        actual = tracks.reconstruct_track_geometry(paths, **kwargs)
        assert len(actual["points_world"]) == len(points)
        for i in (2, 3):
            assert actual["camera_poses"][i] is None
            assert len(actual["observations"][i]["point_indices"]) == len(points)
            assert actual["audit"]["views"][i]["reason"] == "insufficient_landmark_matches"

    def test_pnp_failure_keeps_every_track_without_an_identity_fallback(
        self, tmp_path, monkeypatch,
    ):
        paths, kwargs, points, _, _ = _scene(tmp_path, monkeypatch)

        def fail(*args, **options):
            raise cv2.error("synthetic pose failure")

        monkeypatch.setattr(cv2, "solvePnPRansac", fail)
        actual = tracks.reconstruct_track_geometry(paths, **kwargs)
        assert actual["camera_poses"][2:] == [None, None]
        for i in (2, 3):
            assert len(actual["observations"][i]["point_indices"]) == len(points)
            assert actual["audit"]["views"][i]["reason"] == "pnp_ransac_error"

    def test_transitive_pixels_use_original_anchor_geometry(self):
        camera = CameraIntrinsics(200, 200, 100, 80, 200, 160)
        poses = [_pose(), _pose((0.5, 0, 0))]
        points = np.array([[0.1, 0.1, 4], [-0.2, 0.2, 5], [0.3, 0.1, -3],
                           [0.1, 0.1, 1000], [-0.1, -0.2, 5]])
        pixels = [_project(points, pose, camera) for pose in poses]
        pixels[1][-1, 1] += 4
        features = [{"pixels": pixel} for pixel in pixels]
        # Every candidate reaches both anchors through view 2; no direct edge.
        candidates, _ = tracks._track_components([
            _record(0, 2, [[i, i] for i in range(len(points))]),
            _record(1, 2, [[i, i] for i in range(len(points))]),
        ])
        matrix = np.array([[200, 0, 100], [0, 200, 80], [0, 0, 1]], dtype=float)
        actual, kept, audit = tracks._triangulate_tracks(
            candidates, features, [matrix, matrix], poses, tracks.track_geometry_settings(),
        )
        np.testing.assert_allclose(actual, points[:2], atol=1e-12)
        assert len(kept) == 2 and all(not item["direct_anchor_edge"] for item in kept)
        assert audit["epipolar_pass_count"] == 4
        assert audit["positive_depth_count"] == 3
        assert audit["triangulation_angle_pass_count"] == 2
        assert audit["accepted_candidate_indices"] == [0, 1]

    def test_blank_images_produce_explicit_empty_graph(self, tmp_path):
        camera = CameraIntrinsics(350, 340, 320, 240, 640, 480)
        result = tracks.reconstruct_track_geometry(
            _paths(tmp_path), camera_intrinsics=[camera] * 4,
            anchor_poses=[_pose(), _pose((0.5, 0, 0))],
            image_ids=["a", "b", "c", "d"], measurement_source="synthetic baseline",
        )
        assert result["points_world"].shape == (0, 3)
        assert result["fit_mask"].shape == (0,)
        assert result["camera_poses"][2:] == [None, None]
        assert len(result["audit"]["pair_matches"]) == 6
        assert result["audit"]["graph"]["component_count"] == 0
        assert result["audit"]["triangulation"]["reason"] == "no_consistent_anchor_tracks"
        assert all(value["pixels"].shape == (0, 2) for value in result["observations"])

    def test_audit_is_complete_bound_and_exactly_repeatable(self, tmp_path, monkeypatch):
        paths, kwargs, _, _, _ = _scene(tmp_path, monkeypatch)
        first = tracks.reconstruct_track_geometry(paths, **kwargs)
        second = tracks.reconstruct_track_geometry(paths, **kwargs)
        audit = first["audit"]
        assert _without_timings(audit) == _without_timings(second["audit"])
        assert json.loads(json.dumps(audit, allow_nan=False)) == audit
        assert audit["settings"] == tracks.track_geometry_settings()
        assert audit["reference_depth_or_xyz_used"] is False
        assert audit["additional_view_pose_inputs"] is False
        assert audit["metric_scale_verified"] is False
        assert audit["physical_scale_verified"] is False
        assert audit["inputs"]["anchor_poses"][2:] == [None, None]
        assert audit["runtime"]["opencv_threads"] == 1
        assert audit["runtime"]["opencl_enabled"] is False
        assert len(audit["pair_matches"]) == 6
        for record in audit["pair_matches"]:
            assert len(record["matches"]) == record["reciprocal_match_count"]
            assert len(record["distances"]) == len(record["matches"])
        for i, path in enumerate(paths):
            record = audit["inputs"]["images"][i]
            assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert record["image_id"] == kwargs["image_ids"][i]

    def test_rejects_additional_pose_inputs_before_image_work(self, tmp_path, monkeypatch):
        paths, kwargs, _, _, _ = _scene(tmp_path, monkeypatch)
        kwargs["anchor_poses"] += [_pose(), None]
        with pytest.raises(ValueError, match="only the first two poses"):
            tracks.reconstruct_track_geometry(paths, **kwargs)

    def test_rejects_zero_baseline(self, tmp_path, monkeypatch):
        paths, kwargs, _, _, _ = _scene(tmp_path, monkeypatch)
        kwargs["anchor_poses"][1] = kwargs["anchor_poses"][0].copy()
        with pytest.raises(ValueError, match="nonzero baseline"):
            tracks.reconstruct_track_geometry(paths, **kwargs)

    def test_opencv_state_restored_on_unexpected_feature_error(self, tmp_path, monkeypatch):
        paths, kwargs, _, _, _ = _scene(tmp_path, monkeypatch)
        before = (cv2.getNumThreads(), cv2.ocl.useOpenCL())

        def fail(*args):
            raise RuntimeError("unexpected feature error")

        monkeypatch.setattr(tracks, "_extract_features", fail)
        with pytest.raises(RuntimeError, match="unexpected feature error"):
            tracks.reconstruct_track_geometry(paths, **kwargs)
        assert (cv2.getNumThreads(), cv2.ocl.useOpenCL()) == before
