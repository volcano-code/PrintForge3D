"""Spatial evidence, conservative selection and exact geometry on synthetic inputs."""
import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict

import pytest

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    ReconstructionBatch,
    ViewPrediction,
)
from printforge.foundation_models.geometry_refinement import reproject_batch
from printforge.foundation_models.spatial_acceptance import (
    _cell_index,
    _spatial_checks,
    refine_with_spatial_validation,
    spatial_acceptance_settings,
)
from printforge.foundation_models.track_acceptance import refine_with_track_validation


def _rows(groups):
    result = []
    for pixel, count, before, after in groups:
        for _ in range(count):
            result.append({"point_index": len(result), "processed_pixel": list(pixel),
                           "source_world_residual_m": before,
                           "candidate_world_residual_m": after})
    return result


def test_policy_import_and_frozen_settings_require_no_optional_dependencies():
    first = spatial_acceptance_settings()
    assert first["grid_rows"] == first["grid_columns"] == 4
    assert first["minimum_validation_samples_per_qualified_cell"] == 2
    assert first["minimum_qualified_validation_cells"] == 4
    assert first["required_cell_equal_mean_world_residual_ratio"] == 0.9
    assert first["minimum_absolute_cell_equal_world_improvement_m"] == 1e-6
    assert first["legacy_acceptance_required"]
    assert not first["spatially_disjoint_fit_validation_split"]
    first["required_qualified_quadrants"].clear()
    assert spatial_acceptance_settings()["required_qualified_quadrants"] == [0, 1, 2, 3]
    json.dumps(spatial_acceptance_settings(), allow_nan=False)
    subprocess.run([sys.executable, "-c", (
        "import sys; import printforge.foundation_models.spatial_acceptance; "
        "assert 'numpy' not in sys.modules and 'cv2' not in sys.modules; "
        "assert not any(k.startswith('printforge.evaluation') for k in sys.modules)"
    )], check=True)


def test_four_qualified_cells_in_four_quadrants_accept_clear_improvement():
    rows = _rows([((10, 10), 2, 1.0, 0.5), ((70, 10), 2, 2.0, 0.5),
                  ((10, 70), 2, 3.0, 0.5), ((70, 70), 2, 4.0, 0.5)])
    result = _spatial_checks(rows, 100, 100)
    assert result["passed"]
    assert result["qualified_validation_cell_indices"] == [0, 2, 8, 10]
    assert result["qualified_quadrants"] == [0, 1, 2, 3]
    assert result["source_cell_equal_mean_world_m"] == 2.5
    assert result["candidate_cell_equal_mean_world_m"] == 0.5
    assert result["cell_equal_absolute_improvement_m"] == 2.0
    assert result["cell_equal_candidate_over_source"] == 0.2
    assert sum(cell["support_count"] for cell in result["cells"]) == len(rows)


def test_large_bbox_from_two_clusters_does_not_establish_spatial_coverage():
    rows = _rows([((1, 1), 20, 1.0, 0.2), ((98, 98), 20, 1.0, 0.2)])
    result = _spatial_checks(rows, 100, 100)
    assert result["qualified_validation_cell_count"] == 2
    assert not result["gates"]["spatial_validation_coverage"]
    assert result["gates"]["cell_equal_mean_world_improves"]
    assert result["gates"]["every_qualified_cell_mean_world_not_worse"]
    assert not result["passed"]


def test_four_cells_in_top_half_do_not_substitute_for_four_quadrants():
    rows = _rows([((x, 10), 2, 1.0, 0.5) for x in (10, 35, 60, 85)])
    result = _spatial_checks(rows, 100, 100)
    assert result["qualified_validation_cell_count"] == 4
    assert result["qualified_quadrants"] == [0, 1]
    assert not result["gates"]["spatial_validation_coverage"]


def test_texture_dense_cell_cannot_dominate_cell_equal_improvement():
    rows = _rows([((10, 10), 100, 1.0, 0.5), ((70, 10), 2, 1.0, 1.3),
                  ((10, 70), 2, 1.0, 1.3), ((70, 70), 2, 1.0, 1.3)])
    assert sum(row["candidate_world_residual_m"] for row in rows) / len(rows) < 0.9
    result = _spatial_checks(rows, 100, 100)
    assert result["candidate_cell_equal_mean_world_m"] == pytest.approx(1.1)
    assert not result["gates"]["cell_equal_mean_world_improves"]
    assert not result["gates"]["every_qualified_cell_mean_world_not_worse"]


def test_one_harmed_cell_rejects_even_when_equal_cell_mean_improves():
    rows = _rows([((10, 10), 2, 1.0, 0.1), ((70, 10), 2, 1.0, 0.1),
                  ((10, 70), 2, 1.0, 0.1), ((70, 70), 2, 1.0, 1.2)])
    result = _spatial_checks(rows, 100, 100)
    assert result["gates"]["spatial_validation_coverage"]
    assert result["gates"]["cell_equal_mean_world_improves"]
    assert not result["gates"]["every_qualified_cell_mean_world_not_worse"]
    assert not result["passed"]


def test_singletons_are_retained_but_do_not_qualify_a_cell():
    rows = _rows([((10, 10), 2, 1.0, 0.5), ((70, 10), 2, 1.0, 0.5),
                  ((10, 70), 2, 1.0, 0.5), ((70, 70), 2, 1.0, 0.5),
                  ((35, 35), 1, 1.0, 100.0)])
    result = _spatial_checks(rows, 100, 100)
    assert result["validation_support_count"] == 9
    assert result["occupied_validation_cell_count"] == 5
    assert result["qualified_validation_cell_count"] == 4
    assert result["unqualified_validation_point_indices"] == [8]
    assert result["cells"][5]["candidate_mean_world_m"] == 100.0
    assert result["passed"]  # The original all-sample gate must still check point 8.


@pytest.mark.parametrize("value", [0.0, 5e-7])
def test_zero_or_submicrometre_improvement_does_not_pass(value):
    rows = _rows([((x, y), 2, value, 0.0) for x, y in ((10, 10), (70, 10),
                                                    (10, 70), (70, 70))])
    result = _spatial_checks(rows, 100, 100)
    assert not result["gates"]["cell_equal_mean_world_improves"]


def test_empty_support_is_explicitly_unavailable_and_not_a_vacuous_pass():
    result = _spatial_checks([], 100, 100)
    assert result["qualified_validation_cell_count"] == 0
    assert result["source_cell_equal_mean_world_m"] is None
    assert not any(result["gates"].values())


@pytest.mark.parametrize("pixel,cell", [([0, 0], 0), ([25, 0], 1), ([0, 25], 4),
                                        ([50, 50], 10), ([99.999, 99.999], 15)])
def test_half_open_grid_boundaries(pixel, cell):
    assert _cell_index(pixel, 100, 100) == cell


@pytest.mark.parametrize("pixel", [[100, 0], [0, 100], [-1e-10, 2], [float("nan"), 2],
                                   [2, float("inf")], [True, 2], ["2", 3], [2], None])
def test_invalid_processed_pixel_is_rejected(pixel):
    with pytest.raises(ValueError, match="pixel"):
        _cell_index(pixel, 100, 100)


def test_duplicate_identity_nonfinite_residual_and_invalid_dimensions_fail():
    rows = _rows([((10, 10), 2, 1.0, 0.5)])
    rows[1]["point_index"] = rows[0]["point_index"]
    with pytest.raises(ValueError, match="identities"):
        _spatial_checks(rows, 100, 100)
    rows = _rows([((10, 10), 2, 1.0, float("nan"))])
    with pytest.raises(ValueError, match="residual"):
        _spatial_checks(rows, 100, 100)
    with pytest.raises(ValueError, match="dimensions"):
        _spatial_checks([], 0, 100)


@pytest.fixture
def numeric_fixture():
    np = pytest.importorskip("numpy")
    width, height = 48, 40
    processed = tuple(CameraIntrinsics(40, 45, 24, 20, width, height) for _ in range(4))
    original = tuple(CameraIntrinsics(80, 90, 48, 40, 96, 80) for _ in range(4))
    grid = np.array([(x, y) for y in (6, 10, 14, 18, 22, 26)
                     for x in (8, 14, 20, 26, 32, 38)], dtype=np.float64)
    points = np.column_stack(((grid[:, 0] - 24) / 40 * 2,
                              (grid[:, 1] - 20) / 45 * 2, np.full(len(grid), 2.0)))
    true_poses, observations, views = [], [], []
    for i in range(4):
        true_pose = np.eye(4)
        true_pose[0, 3] = 0.02 * i
        source_pose = true_pose.copy()
        if i >= 2:
            source_pose[:2, 3] += [0.12, -0.06]
        true_poses.append(true_pose)
        local = points - true_pose[:3, 3]
        observations.append({"point_indices": np.arange(len(points), dtype=np.int64),
                             "pixels": np.column_stack((local[:, 0] / 2 * 80 + 48,
                                                        local[:, 1] / 2 * 90 + 40))})
        views.append(ViewPrediction(
            image_id=f"view-{i}", width=width, height=height,
            depth=np.full((height, width), 1.6), confidence=np.full((height, width), 0.75),
            valid_mask=np.ones((height, width), dtype=bool), intrinsics=processed[i],
            world_from_camera=source_pose, pointmap=np.zeros((height, width, 3)),
        ))
    batch = ReconstructionBatch("synthetic", "world", "meter", tuple(views), {"synthetic": True})
    batch = reproject_batch(batch, camera_intrinsics=processed,
                            operation="hard_pair", provenance={"synthetic": True})
    fit_mask = np.arange(len(points)) % 3 != 0
    hashes = [letter * 64 for letter in "abcd"]
    entries, accepted = [], []
    next_feature = 0
    for i, fit in enumerate(fit_mask):
        # Feature identifiers are constructed for a fixed synthetic spatial
        # layout, not selected using any real-scene or sensor outcome.
        while True:
            payload = {"schema": "printforge-track-split-v1",
                       "anchor_image_ids": [view.image_id for view in batch.views[:2]],
                       "anchor_image_sha256": hashes[:2],
                       "anchor_keypoint_indices": [i, next_feature]}
            digest = hashlib.sha256(json.dumps(
                payload, sort_keys=True, separators=(",", ":"),
            ).encode()).hexdigest()
            role = "validation" if int(digest[:8], 16) % 3 == 0 else "fit"
            next_feature += 1
            if (role == "fit") == bool(fit):
                break
        entries.append({"point_index": i, "payload": payload, "sha256": digest, "role": role})
        accepted.append({"point_index": i,
                         "nodes": [[0, i], [1, next_feature - 1], [2, i], [3, i]]})
    tracks = {
        "points_world": points, "camera_poses": true_poses, "observations": observations,
        "fit_mask": fit_mask,
        "audit": {
            "length_unit": "meter", "measurement_source": "synthetic externally supplied poses",
            "normalized_anchor_poses": [pose.tolist() for pose in true_poses[:2]],
            "inputs": {"images": [{"image_id": view.image_id, "sha256": hashes[i]}
                                   for i, view in enumerate(batch.views)],
                       "camera_intrinsics": [asdict(camera) for camera in original],
                       "anchor_poses": [pose.tolist() for pose in true_poses[:2]] + [None, None]},
            "partition": {"schema": "printforge-track-split-v1", "entries": entries,
                          "sha256": hashlib.sha256(json.dumps(
                              entries, sort_keys=True, separators=(",", ":"),
                          ).encode()).hexdigest(),
                          "fit_point_indices": np.flatnonzero(fit_mask).tolist(),
                          "validation_point_indices": np.flatnonzero(~fit_mask).tolist(),
                          "fit_count": int(fit_mask.sum()),
                          "validation_count": int((~fit_mask).sum()), "rebalanced": False},
            "accepted_tracks": accepted,
        },
    }
    return batch, tracks, original, processed


def _call(data, function=refine_with_spatial_validation):
    batch, tracks, original, processed = data
    return function(batch, track_geometry=tracks, original_intrinsics=original,
                    processed_intrinsics=processed)


def _same_view(first, second):
    import numpy as np

    assert first.image_id == second.image_id
    assert first.intrinsics == second.intrinsics
    assert first.world_from_camera == second.world_from_camera
    for key in ("depth", "pointmap", "confidence", "valid_mask"):
        np.testing.assert_array_equal(getattr(first, key), getattr(second, key))


def test_candidate_legacy_results_and_inputs_are_preserved_exactly(numeric_fixture):
    import numpy as np

    saved = deepcopy(numeric_fixture)
    legacy = _call(numeric_fixture, refine_with_track_validation)
    result = _call(numeric_fixture)
    assert result["audit"] == legacy["audit"]
    for key in ("pose_proposal", "candidate", "guarded"):
        assert result[key].metadata == legacy[key].metadata
        for first, second in zip(result[key].views, legacy[key].views, strict=True):
            _same_view(first, second)
    for source, original, candidate, selected, record in zip(
        numeric_fixture[0].views, saved[0].views, result["candidate"].views,
        result["spatial_guarded"].views, result["spatial_audit"]["views"], strict=True,
    ):
        assert record["legacy_accepted"] and record["accepted"]
        assert record["spatial"]["qualified_quadrants"] == [0, 1, 2, 3]
        _same_view(source, original)
        _same_view(candidate, selected)
        for key in ("depth", "pointmap", "confidence", "valid_mask"):
            assert not np.shares_memory(getattr(selected, key), getattr(candidate, key))
            assert not np.shares_memory(getattr(selected, key), getattr(source, key))
    assert numeric_fixture[0].metadata == saved[0].metadata
    assert numeric_fixture[1]["audit"] == saved[1]["audit"]
    np.testing.assert_array_equal(numeric_fixture[1]["points_world"], saved[1]["points_world"])
    assert not result["spatial_guarded"].metadata["physical_scale_verified"]
    assert not result["spatial_guarded"].metadata["metric_scale_verified"]
    assert (result["spatial_guarded"].metadata["geometry_refinement"]["operation"]
            == "track_spatial_guarded")
    json.dumps(result["spatial_audit"], allow_nan=False)


def test_old_reprojection_rejection_cannot_be_revived_by_good_spatial_scores(numeric_fixture):
    tracks = numeric_fixture[1]
    tracks["observations"][2]["pixels"][~tracks["fit_mask"], 0] += 4.0
    result = _call(numeric_fixture)
    old = result["audit"]["views"][2]
    new = result["spatial_audit"]["views"][2]
    assert not old["accepted"]
    assert "candidate_validation_reprojection_bounded" in old["decision"]["rejection_reasons"]
    assert new["spatial"]["passed"]
    assert not new["accepted"]
    assert new["decision"]["rejection_reasons"] == ["legacy_acceptance"]
    _same_view(result["spatial_guarded"].views[2], numeric_fixture[0].views[2])


def test_legacy_accepted_but_clustered_validation_returns_exact_source(numeric_fixture):
    import numpy as np

    batch, tracks, _, _ = numeric_fixture
    # Remove only heldout observations from the lower image half. Fit geometry
    # and candidate remain identical; the old 10%-axis span can still pass.
    for observation in tracks["observations"]:
        indices = observation["point_indices"]
        keep = tracks["fit_mask"][indices] | (observation["pixels"][:, 1] < 40)
        observation["point_indices"] = indices[keep]
        observation["pixels"] = observation["pixels"][keep]
    result = _call(numeric_fixture)
    for source, old, new, selected in zip(
        batch.views, result["audit"]["views"], result["spatial_audit"]["views"],
        result["spatial_guarded"].views, strict=True,
    ):
        assert old["accepted"]
        assert not new["accepted"]
        assert not new["decision"]["gates"]["spatial_validation_coverage"]
        _same_view(source, selected)
        assert not np.shares_memory(source.depth, selected.depth)
        assert not np.shares_memory(source.pointmap, selected.pointmap)


def test_empty_source_mask_is_reported_without_dense_or_sensor_inputs(numeric_fixture):
    batch = numeric_fixture[0]
    batch.views[0].valid_mask[:] = False
    result = _call(numeric_fixture)
    view = result["spatial_audit"]["views"][0]
    coverage = view["spatial"]["source_pixel_coverage"]
    assert coverage["source_valid_pixel_count"] == 0
    assert coverage["qualified_cell_source_valid_pixel_fraction"] is None
    assert not view["accepted"]
    _same_view(result["spatial_guarded"].views[0], batch.views[0])
    assert not result["spatial_audit"]["reference_depth_or_xyz_used"]
    assert not result["spatial_audit"]["cycle_diagnostics_used_for_acceptance"]
