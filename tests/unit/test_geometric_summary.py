"""Execution boundaries between model sources, RGB constraints and sensor evaluation."""
from __future__ import annotations

import json

import pytest

from printforge.datasets.tum_scenes import SCENE_IDS
from printforge.evaluation.captured_protocol import CASE_IDS
from printforge.evaluation.geometric_protocol import FAMILIES, STAGES
from printforge.evaluation.geometric_summary import (
    _family_ladder,
    _load_prediction_batch,
    _source_inventory,
    _validate_prediction_identity,
    _validate_sources,
    _write_derived_bundle,
    summarize_geometric,
)
from printforge.evaluation.metric_protocol import NATIVE_CASE_IDS


def _inventory(root):
    for scene in SCENE_IDS:
        for case in (*CASE_IDS, *NATIVE_CASE_IDS):
            path = root / scene / case
            path.mkdir(parents=True)
            count = 2 if case.endswith("2v") else 4
            identities = [f"image-{i}" for i in range(count)]
            (path / "report.json").write_text(json.dumps({
                "scene_id": scene,
                "case": {"case_id": case, "frame_indices": list(range(count)),
                         "expected_output_wh": [518, 392]}, "passed": True,
                "model_metadata": {"processed_input_intrinsics": ["same"],
                                   "input_order": identities},
                "output_views": [{"image_id": identity, "width": 518, "height": 392}
                                 for identity in identities],
            }))


def test_inventory_requires_all_raw_and_native_sources_including_unused_controls(tmp_path):
    _inventory(tmp_path)
    raw, native, paths = _source_inventory(tmp_path)
    assert len(raw) == len(native) == 12
    assert len(paths) == 24
    (tmp_path / "cabinet" / "rgb_518_2v" / "report.json").unlink()
    with pytest.raises(ValueError, match="incomplete.*rgb_518_2v"):
        _source_inventory(tmp_path)


def test_inventory_rejects_duplicate_or_failed_conditions(tmp_path):
    _inventory(tmp_path)
    target = tmp_path / "cabinet" / "pose_metric_518_4v" / "report.json"
    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    (duplicate / "report.json").write_bytes(target.read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        _source_inventory(tmp_path)
    (duplicate / "report.json").unlink()
    value = json.loads(target.read_text())
    value["passed"] = False
    target.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="failed=.*pose_metric_518_4v"):
        _source_inventory(tmp_path)


def test_unused_rgb_only_arrays_are_validated_before_any_refinement(tmp_path, monkeypatch):
    from printforge.evaluation import geometric_summary as module

    _inventory(tmp_path)
    seen = []
    monkeypatch.setattr(module, "_validate_report_provenance", lambda *args: {})
    monkeypatch.setattr(module, "_validate_calibration", lambda *args: None)
    monkeypatch.setattr(module, "_validate_native_reports", lambda *args: {})

    def check(path, report, **kwargs):
        seen.append((report["scene_id"], report["case"]["case_id"]))
        assert kwargs["include_all_views"] is True
        return []

    monkeypatch.setattr(module, "_load_case", check)
    _validate_sources(tmp_path, {})
    assert len(seen) == 24
    assert ("cabinet", "rgb_518_2v") in seen

    def corrupt(path, report, **kwargs):
        if report["case"]["case_id"] == "rgb_518_2v":
            raise ValueError("unused RGB control checksum mismatch")

    monkeypatch.setattr(module, "_load_case", corrupt)
    with pytest.raises(ValueError, match="unused RGB control"):
        _validate_sources(tmp_path, {})


def test_failed_execution_writes_failure_without_partial_quality_claim(tmp_path, monkeypatch):
    from printforge.evaluation import geometric_summary as module

    monkeypatch.setattr(module, "version", lambda name: "incorrect-runtime")
    result = summarize_geometric(tmp_path / "input", tmp_path / "output", tmp_path / "cache")
    assert result["passed"] is False
    assert result["status"] == "failed_geometric_execution"
    assert "runtime differs" in result["failure"]["message"]
    assert (tmp_path / "output" / "report.json").is_file()
    assert "did not finish" in (tmp_path / "output" / "comparison.md").read_text()


def _batch_and_sparse():
    np = pytest.importorskip("numpy")
    from printforge.foundation_models.contracts import (
        CameraIntrinsics,
        CoordinateFrame,
        LengthUnit,
        ReconstructionBatch,
        ViewPrediction,
    )

    k = CameraIntrinsics(50, 50, 31.5, 23.5, 64, 48)
    rows, cols = np.indices((48, 64))
    depths = np.full((48, 64), 2.)
    local = np.stack(((cols - k.cx) * depths / k.fx,
                      (rows - k.cy) * depths / k.fy, depths), axis=-1)
    views, poses = [], []
    for i in range(4):
        pose = np.eye(4)
        pose[0, 3] = .1 * i
        poses.append(pose)
        views.append(ViewPrediction(
            image_id=f"image-{i}", width=64, height=48, depth=depths.copy(),
            confidence=np.full((48, 64), .75), valid_mask=np.ones((48, 64), dtype=bool),
            pointmap=local + pose[:3, 3], intrinsics=k, world_from_camera=pose,
        ))
    x, y = np.meshgrid(np.linspace(-.4, .4, 4), np.linspace(-.3, .3, 4))
    points = np.stack((x.ravel(), y.ravel(), np.full(16, 2.1)), axis=-1)
    observations = []
    for pose in poses:
        camera = points - pose[:3, 3]
        pixels = np.stack((50 * camera[:, 0] / camera[:, 2] + 31.5,
                           50 * camera[:, 1] / camera[:, 2] + 23.5), axis=-1)
        observations.append({"point_indices": np.arange(16), "pixels": pixels})
    sparse = {
        "camera_poses": poses, "points_world": points, "observations": observations,
        "audit": {"length_unit": "meter", "measurement_source": "synthetic"},
    }
    batch = ReconstructionBatch(
        backend="synthetic", coordinate_frame=CoordinateFrame.WORLD,
        length_unit=LengthUnit.METER, views=tuple(views), metadata={},
    )
    return batch, sparse, (k,) * 4, (poses[0], poses[1], None, None)


@pytest.mark.parametrize("family", FAMILIES)
def test_full_ladder_separates_depth_pose_and_ray_changes_without_reference_inputs(family):
    np = pytest.importorskip("numpy")
    batch, sparse, intrinsics, anchors = _batch_and_sparse()
    original = np.array(batch.views[0].depth, copy=True)
    stages, audit = _family_ladder(
        batch, family=family, processed_intrinsics=intrinsics, original_intrinsics=intrinsics,
        anchor_poses=anchors, sparse=sparse, baseline_m=.1,
    )
    assert tuple(stages) == STAGES
    for name in STAGES[:-1]:
        np.testing.assert_allclose(stages[name].views[0].depth, 2.)
    for view in stages["sparse_depth"].views:
        np.testing.assert_allclose(view.depth, 2.1)
    np.testing.assert_array_equal(batch.views[0].depth, original)
    for name in STAGES[1:]:
        assert stages[name].metadata["physical_scale_verified"] is False
        assert stages[name].metadata["metric_scale_verified"] is False
    assert audit


def test_missing_pnp_keeps_original_relative_pose_and_depth_for_that_view():
    np = pytest.importorskip("numpy")
    batch, sparse, intrinsics, anchors = _batch_and_sparse()
    sparse["camera_poses"][2] = None
    sparse["observations"][2] = {"point_indices": np.empty(0, dtype=int),
                                  "pixels": np.empty((0, 2))}
    stages, _ = _family_ladder(
        batch, family="native_metric", processed_intrinsics=intrinsics,
        original_intrinsics=intrinsics, anchor_poses=anchors, sparse=sparse, baseline_m=.1,
    )
    np.testing.assert_array_equal(stages["sparse_depth"].views[2].depth, batch.views[2].depth)
    np.testing.assert_allclose(stages["sparse_pose"].views[2].world_from_camera,
                               stages["hard_pair"].views[2].world_from_camera)
    np.testing.assert_allclose(stages["sparse_depth"].views[3].depth, 2.1)


def test_exact_float64_derived_bundle_and_source_contract_roundtrip(tmp_path):
    np = pytest.importorskip("numpy")
    batch, _, _, _ = _batch_and_sparse()
    path = tmp_path / "predictions.npz"
    digest = _write_derived_bundle(batch, path)
    report = {"output_views": [{"image_id": v.image_id, "width": v.width, "height": v.height}
                               for v in batch.views],
              "model_metadata": {"roundtrip": True,
                                 "input_order": [v.image_id for v in batch.views]},
              "case": {"frame_indices": list(range(4)), "expected_output_wh": [64, 48]}}
    restored = _load_prediction_batch(tmp_path / "report.json", report)
    assert digest["bytes"] == path.stat().st_size
    for before, after in zip(batch.views, restored.views, strict=True):
        np.testing.assert_array_equal(before.pointmap, after.pointmap)
        np.testing.assert_array_equal(before.world_from_camera, after.world_from_camera)
        assert np.asarray(after.pointmap).dtype == np.float64


@pytest.mark.parametrize("corruption", ("image_id", "count", "shape", "input_order"))
def test_rehydration_rejects_corrupted_output_identity_or_shape(tmp_path, corruption):
    _inventory(tmp_path)
    path = tmp_path / "cabinet" / "known_k_518_4v" / "report.json"
    report = json.loads(path.read_text())
    _validate_prediction_identity(report)
    if corruption == "image_id":
        report["output_views"][0]["image_id"] = "wrong-image"
    elif corruption == "count":
        report["output_views"].pop()
    elif corruption == "shape":
        report["output_views"][0]["width"] = 517
    else:
        report["model_metadata"]["input_order"].reverse()
    with pytest.raises(ValueError, match="identity|dimensions"):
        _load_prediction_batch(path, report)


def test_ladder_rejects_silent_depth_policy_drift(monkeypatch):
    pytest.importorskip("numpy")
    from printforge.foundation_models import geometry_refinement as module

    batch, sparse, intrinsics, anchors = _batch_and_sparse()
    original = module.calibrate_sparse_depth_scales

    def drift(*args, **kwargs):
        factors, audit = original(*args, **kwargs)
        audit["minimum_support"] = 5
        return factors, audit

    monkeypatch.setattr(module, "calibrate_sparse_depth_scales", drift)
    with pytest.raises(ValueError, match="frozen minimum_support"):
        _family_ladder(batch, family="baseline", processed_intrinsics=intrinsics,
                       original_intrinsics=intrinsics, anchor_poses=anchors,
                       sparse=sparse, baseline_m=.1)
