"""Disjoint-track validation and exact fallback invariants on synthetic geometry."""
import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict, replace

import pytest

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    ReconstructionBatch,
    ViewPrediction,
)
from printforge.foundation_models.geometry_refinement import reproject_batch
from printforge.foundation_models.track_acceptance import (
    refine_with_track_validation,
    track_acceptance_settings,
)

np = pytest.importorskip("numpy")


def fixture(*, depth=1.6, later_pose_error=0.12):
    width, height = 48, 40
    processed = tuple(CameraIntrinsics(40, 45, 24, 20, width, height) for _ in range(4))
    original = tuple(CameraIntrinsics(80, 90, 48, 40, 96, 80) for _ in range(4))
    grid = np.array([(x, y) for y in (6, 10, 14, 18, 22, 26)
                     for x in (8, 14, 20, 26, 32, 38)], dtype=np.float64)
    points = np.column_stack(((grid[:, 0] - 24) / 40 * 2,
                              (grid[:, 1] - 20) / 45 * 2, np.full(len(grid), 2.0)))
    true_poses, source_poses, observations, views = [], [], [], []
    for i in range(4):
        true_pose = np.eye(4)
        true_pose[0, 3] = 0.02 * i
        source_pose = true_pose.copy()
        if i >= 2:
            source_pose[:2, 3] += [later_pose_error, -later_pose_error / 2]
        true_poses.append(true_pose)
        source_poses.append(source_pose)
        camera_points = points - true_pose[:3, 3]
        observations.append({
            "point_indices": np.arange(len(points), dtype=np.int64),
            "pixels": np.column_stack((camera_points[:, 0] / camera_points[:, 2] * 80 + 48,
                                        camera_points[:, 1] / camera_points[:, 2] * 90 + 40)),
        })
        views.append(ViewPrediction(
            image_id=f"view-{i}", width=width, height=height,
            depth=np.full((height, width), depth), confidence=np.full((height, width), 0.75),
            valid_mask=np.ones((height, width), dtype=bool), intrinsics=processed[i],
            world_from_camera=source_pose, pointmap=np.zeros((height, width, 3)),
        ))
    batch = ReconstructionBatch("synthetic", "world", "meter", tuple(views), {"source": "fixture"})
    batch = reproject_batch(batch, camera_intrinsics=processed,
                            operation="hard_pair", provenance={"input": "synthetic"})
    fit_mask = np.arange(len(points)) % 3 != 0
    image_hashes = [character * 64 for character in "abcd"]
    entries, accepted_tracks = [], []
    next_feature = 0
    for i, is_fit in enumerate(fit_mask):
        # Synthetic feature IDs are chosen so the frozen hash rule has a known
        # spatially distributed 24/12 partition; no real data are examined.
        while True:
            payload = {
                "schema": "printforge-track-split-v1",
                "anchor_image_ids": [view.image_id for view in batch.views[:2]],
                "anchor_image_sha256": image_hashes[:2],
                "anchor_keypoint_indices": [i, next_feature],
            }
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            digest = hashlib.sha256(canonical.encode()).hexdigest()
            role = "validation" if int(digest[:8], 16) % 3 == 0 else "fit"
            next_feature += 1
            if (role == "fit") == bool(is_fit):
                break
        entries.append({"point_index": i, "payload": payload, "sha256": digest, "role": role})
        accepted_tracks.append({"point_index": i,
                                "nodes": [[0, i], [1, next_feature - 1], [2, i], [3, i]]})
    track = {
        "points_world": points, "camera_poses": true_poses, "observations": observations,
        "fit_mask": fit_mask,
        "audit": {
            "length_unit": "meter", "measurement_source": "synthetic first-pair poses",
            "normalized_anchor_poses": [pose.tolist() for pose in true_poses[:2]],
            "inputs": {
                "images": [{"image_id": view.image_id, "sha256": image_hashes[i]}
                           for i, view in enumerate(batch.views)],
                "camera_intrinsics": [asdict(k) for k in original],
                "anchor_poses": [pose.tolist() for pose in true_poses[:2]] + [None, None],
            },
            "partition": {
                "schema": "printforge-track-split-v1", "entries": entries,
                "sha256": hashlib.sha256(json.dumps(
                    entries, sort_keys=True, separators=(",", ":"),
                ).encode()).hexdigest(),
                "fit_point_indices": np.flatnonzero(fit_mask).tolist(),
                "validation_point_indices": np.flatnonzero(~fit_mask).tolist(),
                "fit_count": int(fit_mask.sum()), "validation_count": int((~fit_mask).sum()),
                "rebalanced": False,
            },
            "accepted_tracks": accepted_tracks,
        },
    }
    return batch, track, original, processed


def run(data):
    batch, tracks, original, processed = data
    return refine_with_track_validation(
        batch, track_geometry=tracks, original_intrinsics=original, processed_intrinsics=processed,
    )


def same_view(first, second):
    assert first.image_id == second.image_id
    assert first.intrinsics == second.intrinsics
    assert first.world_from_camera == second.world_from_camera
    for name in ("depth", "pointmap", "confidence", "valid_mask"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


def change_depth_at_observations(batch, tracks, selection, value):
    for view, observation in zip(batch.views, tracks["observations"], strict=True):
        for index, pixel in zip(observation["point_indices"], observation["pixels"], strict=True):
            if not selection[index]:
                continue
            x, y = pixel / 2
            x, y = int(x), int(y)
            view.depth[y:y + 2, x:x + 2] = value


def restrict_observations(tracks, selected):
    for observation in tracks["observations"]:
        chosen = selected[observation["point_indices"]]
        observation["point_indices"] = observation["point_indices"][chosen]
        observation["pixels"] = observation["pixels"][chosen]


def test_frozen_settings_are_fresh_json_and_import_stays_dependency_light():
    first = track_acceptance_settings()
    assert first["minimum_fit_support"] == 12
    assert first["minimum_validation_support"] == 6
    assert first["validation_candidate_filtering"] is False
    assert first["validation_refit"] is False
    first["minimum_fit_support"] = 1
    assert track_acceptance_settings()["minimum_fit_support"] == 12
    json.dumps(track_acceptance_settings(), allow_nan=False)
    subprocess.run([sys.executable, "-c", (
        "import sys; import printforge.foundation_models.track_acceptance; "
        "assert 'numpy' not in sys.modules; assert 'cv2' not in sys.modules; "
        "assert not any(k.startswith('printforge.evaluation') for k in sys.modules)"
    )], check=True)


def test_helpful_fit_only_joint_correction_passes_disjoint_validation():
    data = fixture()
    source, tracks, _, _ = data
    saved = deepcopy(source)
    track_copy = deepcopy(tracks)
    result = run(data)
    for i, record in enumerate(result["audit"]["views"]):
        assert record["accepted"] and record["decision"]["accepted"]
        assert record["status"] == "accepted_joint_correction"
        assert record["fit"]["support_count"] == 24
        assert record["validation"]["support_count"] == 12
        assert record["candidate_scale_factor"] == pytest.approx(1.25, abs=1e-15)
        assert set(record["fit"]["candidate_point_indices"]).isdisjoint(
            record["validation"]["candidate_point_indices"],
        )
        np.testing.assert_allclose(result["candidate"].views[i].depth, 2.0, atol=1e-15)
        np.testing.assert_array_equal(result["pose_proposal"].views[i].depth, source.views[i].depth)
        np.testing.assert_allclose(result["candidate"].views[i].world_from_camera,
                                   tracks["camera_poses"][i], atol=0)
        same_view(result["candidate"].views[i], result["guarded"].views[i])
        same_view(source.views[i], saved.views[i])
        assert not np.shares_memory(result["guarded"].views[i].depth, source.views[i].depth)
        assert record["validation"]["world_residuals"]["candidate"]["maximum"] < 1e-14
    assert source.metadata == saved.metadata
    np.testing.assert_array_equal(tracks["points_world"], track_copy["points_world"])
    for key in ("candidate", "guarded", "pose_proposal"):
        assert not result[key].metadata["metric_scale_verified"]
        assert not result[key].metadata["physical_scale_verified"]
    json.dumps(result["audit"], allow_nan=False)


def test_validation_targets_cannot_change_candidate_fit_or_pose():
    original = fixture()
    modified = deepcopy(original)
    tracks = modified[1]
    tracks["points_world"][~tracks["fit_mask"], 2] *= 1.4
    first, changed = run(original), run(modified)
    for before, after in zip(first["audit"]["views"], changed["audit"]["views"], strict=True):
        assert before["fit"] == after["fit"]
        assert before["candidate_scale_factor"] == after["candidate_scale_factor"]
        assert before["proposed_world_from_camera"] == after["proposed_world_from_camera"]
    for before, after in zip(first["candidate"].views, changed["candidate"].views, strict=True):
        same_view(before, after)


def test_training_improvement_does_not_accept_damage_on_heldout_depth():
    data = fixture(later_pose_error=0)
    batch, tracks, _, _ = data
    change_depth_at_observations(batch, tracks, ~tracks["fit_mask"], 2.0)
    result = run(data)
    for source, candidate, guarded, record in zip(
        batch.views, result["candidate"].views, result["guarded"].views,
        result["audit"]["views"], strict=True,
    ):
        assert record["fit"]["status"] == "calibrated"
        assert record["candidate_scale_factor"] == pytest.approx(1.25)
        assert not record["accepted"]
        assert not record["decision"]["gates"]["validation_mean_world_improves"]
        same_view(source, guarded)
        assert not np.shares_memory(source.pointmap, guarded.pointmap)
        assert not np.array_equal(source.depth, candidate.depth)


def test_no_correction_or_submicrometre_change_is_not_claimed_as_acceptance():
    for depth in (2.0, 2.0 - 1e-7):
        result = run(fixture(depth=depth, later_pose_error=0))
        for record in result["audit"]["views"]:
            assert record["fit"]["status"] == "calibrated"
            assert not record["accepted"]
            assert not record["decision"]["gates"]["validation_mean_world_improves"]
            assert not record["decision"]["gates"]["validation_median_world_improves"]


def test_missing_pose_keeps_depth_and_pose_without_fabricating_fit_support():
    data = fixture()
    source, tracks, _, _ = data
    tracks["camera_poses"][2] = None
    result = run(data)
    record = result["audit"]["views"][2]
    assert record["fit"]["status"] == "unavailable_pose"
    assert record["fit"]["support_count"] == 0
    assert len(record["fit"]["rejected_supports"]) == 24
    assert record["candidate_scale_factor"] == 1
    assert not record["decision"]["gates"]["pose_available"]
    assert record["validation"]["candidate_count"] == 12
    same_view(source.views[2], result["guarded"].views[2])
    np.testing.assert_array_equal(result["candidate"].views[2].world_from_camera,
                                   source.views[2].world_from_camera)


def test_insufficient_fit_retains_source_even_if_pose_proposal_is_available():
    data = fixture()
    source, tracks, _, _ = data
    keep = ~tracks["fit_mask"]
    keep[np.flatnonzero(tracks["fit_mask"])[:11]] = True
    restrict_observations(tracks, keep)
    result = run(data)
    for i, record in enumerate(result["audit"]["views"]):
        assert record["fit"]["status"] == "insufficient_fit_support"
        assert record["fit"]["support_count"] == 11
        assert record["candidate_scale_factor"] == 1
        assert not record["accepted"]
        same_view(source.views[i], result["guarded"].views[i])
    assert result["pose_proposal"].views[2].world_from_camera != source.views[2].world_from_camera


def test_validation_is_not_reassigned_to_fill_insufficient_fit_support():
    data = fixture()
    _, tracks, _, _ = data
    keep = ~tracks["fit_mask"]
    keep[np.flatnonzero(tracks["fit_mask"])[:1]] = True
    restrict_observations(tracks, keep)
    result = run(data)
    for record in result["audit"]["views"]:
        assert record["fit"]["candidate_count"] == 1
        assert record["validation"]["candidate_count"] == 12
        assert not record["accepted"]


def test_insufficient_validation_rejects_without_refitting_candidate():
    data = fixture()
    source, tracks, _, _ = data
    keep = tracks["fit_mask"].copy()
    keep[np.flatnonzero(~tracks["fit_mask"])[:5]] = True
    restrict_observations(tracks, keep)
    result = run(data)
    for i, record in enumerate(result["audit"]["views"]):
        assert record["fit"]["status"] == "calibrated"
        assert record["candidate_scale_factor"] == pytest.approx(1.25)
        assert record["validation"]["support_count"] == 5
        assert not record["decision"]["gates"]["validation_support_sufficient"]
        same_view(source.views[i], result["guarded"].views[i])


@pytest.mark.parametrize("domain", ["fit", "validation"])
@pytest.mark.parametrize("axis", [0, 1])
def test_each_subset_needs_spread_in_both_axes(domain, axis):
    data = fixture()
    tracks = data[1]
    selected = tracks["fit_mask"] if domain == "fit" else ~tracks["fit_mask"]
    for observation in tracks["observations"]:
        observation["pixels"][selected, axis] = 30
    result = run(data)
    for record in result["audit"]["views"]:
        assert not record["accepted"]
        if domain == "fit":
            assert record["fit"]["status"] == "insufficient_fit_coverage"
        else:
            assert not record["decision"]["gates"]["validation_coverage_sufficient"]


def test_large_heldout_reprojection_errors_stay_in_validation_and_reject_pose():
    data = fixture()
    tracks = data[1]
    selected = np.flatnonzero(~tracks["fit_mask"])[:3]
    tracks["observations"][2]["pixels"][selected, 0] += 10
    result = run(data)
    record = result["audit"]["views"][2]
    projection = record["validation"]["candidate_landmark_projection"]
    assert projection["observation_count"] == 12
    assert record["validation"]["support_count"] == 12
    assert projection["errors_pixels"]["p90"] == pytest.approx(10)
    assert len(projection["rows"]) == 12
    assert not record["decision"]["gates"]["candidate_validation_reprojection_bounded"]
    assert not record["accepted"]


def test_cheirality_checks_every_heldout_even_when_depth_footprint_unavailable():
    data = fixture()
    source, tracks, _, _ = data
    valid_id = np.flatnonzero(~tracks["fit_mask"])[0]
    x, y = (tracks["observations"][2]["pixels"][valid_id] / 2).astype(int)
    source.views[2].valid_mask[y:y + 2, x:x + 2] = False
    tracks["camera_poses"][2][2, 3] = 4
    result = run(data)
    record = result["audit"]["views"][2]
    assert record["validation"]["support_count"] == 11
    assert record["validation"]["candidate_landmark_projection"]["observation_count"] == 12
    assert record["validation"]["candidate_landmark_projection"]["positive_count"] == 0
    assert record["validation"]["candidate_landmark_projection"]["errors_pixels"] is None
    assert not record["decision"]["gates"]["candidate_all_validation_landmarks_positive"]
    assert not record["accepted"]


def test_invalid_depth_corners_define_one_fixed_validation_domain():
    data = fixture()
    source, tracks, _, _ = data
    valid_id = np.flatnonzero(~tracks["fit_mask"])[0]
    # Camera 0 observation lands exactly on an integer grid pixel. The final
    # corner has zero weight but must still be present and valid.
    x, y = (tracks["observations"][0]["pixels"][valid_id] / 2).astype(int)
    source.views[0].valid_mask[y + 1, x + 1] = False
    result = run(data)
    validation = result["audit"]["views"][0]["validation"]
    assert validation["candidate_count"] == 12
    assert validation["support_count"] == 11
    assert validation["rejected_supports"] == [{
        "point_index": int(valid_id), "original_pixel": [float(2 * x), float(2 * y)],
        "processed_pixel": [float(x), float(y)], "reason": "invalid_bilinear_corner",
    }]
    assert validation["world_residuals"]["source"]["count"] == 11
    assert validation["world_residuals"]["candidate"]["count"] == 11
    assert validation["candidate_landmark_projection"]["observation_count"] == 12


def test_source_pose_with_negative_landmark_depth_is_explicit_not_silently_filtered():
    data = fixture()
    source, tracks, original, processed = data
    views = list(source.views)
    pose = np.eye(4)
    pose[2, 3] = 4
    views[2] = replace(views[2], world_from_camera=pose)
    source = replace(source, views=tuple(views))
    source = reproject_batch(source, camera_intrinsics=processed,
                            operation="hard_pair", provenance={"input": "synthetic"})
    result = run((source, tracks, original, processed))
    record = result["audit"]["views"][2]
    assert record["accepted"]
    assert not record["decision"]["source_reprojection_comparison_applied"]
    assert not record["validation"]["source_landmark_projection"]["all_positive"]
    assert record["validation"]["source_landmark_projection"]["errors_pixels"] is None
    assert len(record["validation"]["source_landmark_projection"]["rows"]) == 12


@pytest.mark.parametrize("mutation", [
    lambda track: track.update(fit_mask=track["fit_mask"].astype(int)),
    lambda track: track.update(fit_mask=track["fit_mask"][:-1]),
    lambda track: track["audit"].pop("partition"),
    lambda track: track["audit"]["partition"].update(fit_count=True),
    lambda track: track["audit"]["partition"].update(rebalanced=True),
    lambda track: track["audit"]["partition"].update(sha256="f" * 64),
    lambda track: track["audit"]["partition"]["entries"][0].update(role="fit"),
    lambda track: track["audit"]["accepted_tracks"][0]["nodes"][0].__setitem__(1, 999),
    lambda track: track["audit"]["inputs"]["images"][0].update(sha256="f" * 64),
    lambda track: track["audit"]["partition"]["fit_point_indices"].append(0),
    lambda track: track["audit"]["partition"]["validation_point_indices"].reverse(),
    lambda track: track["audit"].pop("inputs"),
    lambda track: track["audit"]["inputs"]["images"][0].update(image_id="wrong"),
    lambda track: track["audit"]["inputs"]["camera_intrinsics"][0].update(fx=77),
    lambda track: track["camera_poses"].__setitem__(0, None),
    lambda track: track["camera_poses"][1].__setitem__((0, 3), 7),
    lambda track: track["audit"]["normalized_anchor_poses"][1][0].__setitem__(3, 7),
    lambda track: track["observations"][0]["point_indices"].__setitem__(0, 1),
    lambda track: track["points_world"].__setitem__((0, 0), np.nan),
    lambda track: track["audit"].update(length_unit="unknown"),
])
def test_malformed_partition_identity_and_geometry_fail_instead_of_fallback(mutation):
    data = fixture()
    mutation(data[1])
    with pytest.raises(ValueError):
        run(data)


def test_consistently_changed_partition_vectors_cannot_reassign_hashed_validation():
    data = fixture()
    tracks = data[1]
    tracks["fit_mask"][0] = True
    partition = tracks["audit"]["partition"]
    partition["fit_point_indices"] = np.flatnonzero(tracks["fit_mask"]).tolist()
    partition["validation_point_indices"] = np.flatnonzero(~tracks["fit_mask"]).tolist()
    partition["fit_count"] += 1
    partition["validation_count"] -= 1
    with pytest.raises(ValueError, match="hash or role"):
        run(data)


def test_exact_camera_zero_and_hard_pair_calibration_are_required():
    data = fixture()
    source, tracks, original, processed = data
    changed = list(source.views)
    pose = np.eye(4)
    pose[0, 3] = 0.01
    changed[0] = replace(changed[0], world_from_camera=pose)
    with pytest.raises(ValueError, match="camera 0"):
        run((replace(source, views=tuple(changed)), tracks, original, processed))
    cameras = (CameraIntrinsics(41, 45, 24, 20, 48, 40), *processed[1:])
    with pytest.raises(ValueError, match="processed K"):
        run((source, tracks, original, cameras))
    with pytest.raises(ValueError, match="exactly four"):
        run((replace(source, views=source.views[:2]), tracks, original[:2], processed[:2]))


def test_rejected_guard_preserves_even_source_pointmap_bits_and_copies_metadata():
    data = fixture(depth=2, later_pose_error=0)
    source = data[0]
    source.views[0].pointmap[0, 0, 0] = np.nextafter(source.views[0].pointmap[0, 0, 0], 0)
    saved = deepcopy(source)
    result = run(data)
    for old, new in zip(source.views, result["guarded"].views, strict=True):
        same_view(old, new)
        for name in ("depth", "pointmap", "confidence", "valid_mask"):
            assert not np.shares_memory(getattr(old, name), getattr(new, name))
    result["guarded"].metadata["geometry_refinement"]["provenance"]["track_acceptance"]["views"].clear()
    assert source.metadata == saved.metadata
    assert len(result["audit"]["views"]) == 4
    assert len(result["candidate"].metadata["geometry_refinement"]["provenance"]
               ["track_acceptance"]["views"]) == 4
