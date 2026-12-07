import copy
import hashlib
import json
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from printforge.evaluation.correction_attribution import (  # noqa: E402
    VARIANTS,
    _aggregate,
    _bound_file,
    attribute_correction,
    attribute_spatial_artifact,
    attribution_markdown,
)


def _view(depth=2.0, *, pose=None, width=1, mask=None, k=None):
    pose = np.eye(4) if pose is None else np.array(pose, dtype=np.float64)
    k = np.eye(3) if k is None else np.array(k, dtype=np.float64)
    z = np.full((1, width), depth, dtype=np.float64)
    u = np.arange(width, dtype=np.float64).reshape(1, width)
    local = np.stack(((u - k[0, 2]) * z / k[0, 0],
                      np.full_like(z, -k[1, 2]) * z / k[1, 1], z), axis=-1)
    return {
        "depth": z, "pointmap": local @ pose[:3, :3].T + pose[:3, 3],
        "world_from_camera": pose, "intrinsics": k,
        "valid_mask": np.ones_like(z, dtype=bool) if mask is None else np.asarray(mask, dtype=bool),
        "confidence": np.full_like(z, 0.8),
    }


def _diagnose(source, candidate, *, origin=None, ref_origin=None, ref_pose=None, paired=None):
    shape = source["depth"].shape
    reference = _view(2, width=shape[1])["pointmap"]
    return attribute_correction(
        source, candidate, reference, np.eye(4) if ref_pose is None else ref_pose,
        source_origin=np.eye(4) if origin is None else origin,
        reference_origin=np.eye(4) if ref_origin is None else ref_origin,
        paired_mask=(np.ones(shape, dtype=bool) if paired is None
                     else np.asarray(paired, dtype=bool)),
        raw_pixel_ids=np.arange(np.prod(shape), dtype=np.int64).reshape(shape),
    )


@pytest.mark.parametrize("translation,expected_joint,interaction", [(1, 4, 2), (-1, 0, -2)])
def test_pose_depth_errors_interact_with_positive_or_negative_signed_energy(
    translation, expected_joint, interaction,
):
    # One ray: reference/source z=2; local shape adds one metre, pose adds
    # +/- one metre. Joint squared error is (1 +/- 1)^2, not 1 + 1.
    pose = np.eye(4)
    pose[2, 3] = translation
    report = _diagnose(_view(2), _view(3, pose=pose))
    assert [report["variants"][v]["anchor"]["mse_m2"] for v in VARIANTS] == pytest.approx(
        [0, 1, 1, expected_joint],
    )
    assert report["interaction_m2"]["anchor"] == pytest.approx(interaction)
    assert report["interaction_m2"]["camera"] == 0
    assert [report["variants"][v]["camera"]["rmse_m"] for v in VARIANTS] == [0, 0, 1, 1]
    assert report["depth_factor"]["median"] == 1.5


def test_each_pointmap_is_converted_with_its_own_pose_before_replacement():
    pose = np.eye(4)
    pose[2, 3] = 5
    report = _diagnose(_view(2), _view(3, pose=pose))
    assert report["variants"]["joint"]["camera"]["rmse_m"] == 1
    assert report["variants"]["joint"]["anchor"]["rmse_m"] == 6
    assert report["variants"]["depth_only"]["anchor"]["rmse_m"] == 1
    assert report["pose_delta"]["camera_centre_distance_m"] == 5


def test_fixed_origins_do_not_follow_candidate_view_zero_or_reference_world_gauge():
    source_origin = np.eye(4)
    source_origin[0, 3] = 7
    candidate_pose = source_origin.copy()
    candidate_pose[0, 3] += 1
    reference_origin = np.array([[0, -1, 0, -4], [1, 0, 0, 8],
                                 [0, 0, 1, 3], [0, 0, 0, 1]], dtype=float)
    report = _diagnose(
        _view(2, pose=source_origin), _view(2, pose=candidate_pose),
        origin=source_origin, ref_origin=reference_origin, ref_pose=reference_origin,
    )
    assert report["variants"]["source"]["anchor"]["rmse_m"] == 0
    # Re-origining each candidate would incorrectly hide this one-metre shift.
    assert report["variants"]["joint"]["anchor"]["rmse_m"] == 1
    assert report["origins"]["source"] == source_origin.tolist()
    assert report["origins"]["reference"] == reference_origin.tolist()


def test_pose_only_rotation_changes_anchor_but_not_local_camera_error():
    rotation = np.array([[0, -1, 0, 0], [1, 0, 0, 0],
                         [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    report = _diagnose(_view(2, width=2), _view(2, width=2, pose=rotation))
    assert report["variants"]["joint"]["camera"]["rmse_m"] == 0
    assert report["variants"]["joint"]["anchor"]["rmse_m"] == 2
    assert report["variants"]["pose_only"] == report["variants"]["joint"]
    assert report["pose_delta"]["relative_rotation_degrees"] == 90


def test_candidate_cannot_drop_invalid_pixels_even_outside_paired_sensor_domain():
    source, candidate = _view(2, width=2), _view(2, width=2)
    candidate["depth"][0, 1] = np.nan
    candidate["pointmap"][0, 1] = np.nan
    with pytest.raises(ValueError, match="lost a source-valid"):
        _diagnose(source, candidate, paired=[[True, False]])


@pytest.mark.parametrize("field", ["valid_mask", "confidence", "intrinsics"])
def test_candidate_must_preserve_mask_confidence_and_intrinsics(field):
    source, candidate = _view(2, width=2), _view(2, width=2)
    if field == "valid_mask":
        candidate[field][0, 1] = False
    elif field == "confidence":
        candidate[field][0, 1] = 0.7
    else:
        k = np.eye(3)
        k[0, 0] = 2
        candidate = _view(2, width=2, k=k)
    with pytest.raises(ValueError, match="changed frozen"):
        _diagnose(source, candidate)


def test_nonprojective_candidate_is_not_silently_rebuilt_from_depth():
    source, candidate = _view(), _view()
    candidate["pointmap"][0, 0, 0] = 0.1
    with pytest.raises(ValueError, match="inconsistent with K/depth"):
        _diagnose(source, candidate)


def test_sub_tolerance_pointmap_change_is_still_a_changed_candidate():
    source, candidate = _view(), _view()
    candidate["pointmap"][0, 0, 0] += 1e-9
    report = _diagnose(source, candidate)
    assert report["candidate_changed"] is True
    assert report["candidate_changed_fields"] == ["pointmap"]
    assert report["candidate_payload_equal_to_source"]["world_from_camera"] is True
    assert report["candidate_payload_equal_to_source"]["depth"] is True
    assert report["candidate_payload_equal_to_source"]["pointmap"] is False
    assert report["variants"]["joint"]["camera"]["rmse_m"] == pytest.approx(1e-9)


@pytest.mark.parametrize("case", ["parent", "absolute", "noncanonical", "symlink"])
def test_bound_file_rejects_path_escape_before_hashing(tmp_path, monkeypatch, case):
    from printforge.evaluation import correction_attribution

    root = tmp_path / "artifact"
    root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"external bytes must never be opened")
    names = {"parent": "../outside.bin", "absolute": str(outside),
             "noncanonical": "sub//outside.bin", "symlink": "linked.bin"}
    if case == "symlink":
        (root / "linked.bin").symlink_to(outside)

    def forbidden_digest(_):
        raise AssertionError("path rejection must happen before digesting any bytes")

    monkeypatch.setattr(correction_attribution, "_digest", forbidden_digest)
    name = names[case]
    with pytest.raises(ValueError, match="relative POSIX|artifact root"):
        _bound_file(root / name, {"file": name, "sha256": "unused", "bytes": 0}, root, [])


def test_empty_domain_is_a_failure_and_retained_arrays_are_not_modified():
    source, candidate = _view(), _view(3)
    before = copy.deepcopy((source, candidate))
    with pytest.raises(ValueError, match="frozen paired"):
        _diagnose(source, candidate, paired=[[False]])
    _diagnose(source, candidate)
    for observed, expected in zip((source, candidate), before, strict=True):
        for key in observed:
            assert np.array_equal(observed[key], expected[key])


def test_scene_macro_weights_scenes_equally_after_within_scene_pixel_pooling():
    protocol = {"scenes": ["a", "b"], "families": ["baseline"],
                "view_domains": {"all": [0, 1]}, "scene_groups": {"test": ["a", "b"]}}
    rows = []
    for scene, errors, counts in (("a", (1, 3), (1, 3)), ("b", (2, 2), (100, 100))):
        for index, (error, count) in enumerate(zip(errors, counts, strict=True)):
            metric = {"mean_xyz_error_m": error, "mse_m2": error ** 2, "rmse_m": error}
            rows.append({"scene": scene, "family": "baseline", "view_index": index,
                         "paired_count": count, "interaction_m2": {"camera": 0, "anchor": 0},
                         "variants": {v: {"camera": metric, "anchor": metric} for v in VARIANTS}})
    scenes, macros = _aggregate(rows, protocol)
    assert scenes[0]["variants"]["source"]["anchor"]["rmse_m"] == math.sqrt(7)
    macro = macros[0]["variants"]["source"]["anchor"]
    assert macro["rmse_m"] == (math.sqrt(7) + 2) / 2
    assert macro["mse_m2"] == 5.5
    assert macro["rmse_m"] != math.sqrt(macro["mse_m2"])


def _binding(path):
    data = path.read_bytes()
    return {"file": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


@pytest.fixture
def retained_artifact(tmp_path):
    # A complete, tiny analytic artifact exercises hashes, families, 40-row
    # inventory, old-result agreement and shared-domain exclusions together.
    protocol_path = (Path(__file__).resolve().parents[2]
                     / "docs/research/phase29/attribution_protocol.json")
    protocol = json.loads(protocol_path.read_text())
    root = tmp_path / "spatial-summary"
    root.mkdir()
    scenes = {}
    for name in protocol["scenes"]:
        scene_root = root / "scenes" / name
        scene_root.mkdir(parents=True)
        scene = {
            "scene_group": "external" if name in protocol["scene_groups"]["external"]
            else "regression", "source_cases": {}, "cases": {}, "acceptance_evaluation": [],
            "comparison": {"anchors": {"frame_domains": []},
                           "unconditioned_views": {"frame_domains": []}},
        }
        for family in protocol["families"]:
            arrays = {label: {} for label in ("original", "reference", "source", "candidate")}
            for i in range(4):
                pose = np.eye(4)
                pose[0, 3] = i * 0.1
                mask = [[True, family == "baseline"]]
                source = _view(2, width=2, pose=pose, mask=mask)
                candidate = _view(3, width=2, pose=pose, mask=mask)
                reference = {"reference_depth": np.full((1, 2), 2.),
                             "reference_camera_points": np.array([[[0., 0., 2.], [2., 0., 2.]]]),
                             "raw_pixel_ids": np.array([[0, 1]], dtype=np.int64),
                             "reference_world_from_camera": pose}
                for label, view in (("original", source), ("source", source),
                                    ("candidate", candidate), ("reference", reference)):
                    arrays[label].update({f"view_{i}_{k}": v for k, v in view.items()})
                scene["acceptance_evaluation"].append({
                    "family": family, "view_index": i, "legacy_accepted": False,
                    "accepted": False, "decision_status": "analytic_fixture",
                    "source_camera_rmse_m": 0, "source_anchor_rmse_m": 0,
                    "candidate_camera_rmse_m": 1, "candidate_anchor_rmse_m": 1,
                })
            source_report = {"case": {"frame_indices": [0, 1, 2, 3]},
                             "dataset_manifest": {"camera": {"width": 2, "height": 1,
                                                              "fx": 1, "fy": 1, "cx": 0, "cy": 0}},
                             "output_views": [{"image_id": f"rgb-{i}"} for i in range(4)]}
            report_path = scene_root / f"{family}_source_report.json"
            _json(report_path, source_report)
            prior = {"source_report_bundle": _binding(report_path)}
            for label, field, suffix in (("original", "retained_prediction_bundle", "predictions"),
                                         ("reference", "retained_evaluation_bundle", "evaluation")):
                path = scene_root / f"{family}_source_{suffix}.npz"
                np.savez(path, **arrays[label])
                prior[field] = _binding(path)
            scene["source_cases"][family] = prior
            for label, stage in (("source", "hard_pair"), ("candidate", "track_depth_candidate")):
                case_name = f"{family}_{stage}_518_4v"
                (scene_root / case_name).mkdir()
                path = scene_root / case_name / "predictions.npz"
                np.savez(path, **arrays[label])
                scene["cases"][case_name] = {"bundle": _binding(path),
                                            "output_views": source_report["output_views"]}
        for i in range(4):
            domain = "anchors" if i < 2 else "unconditioned_views"
            scene["comparison"][domain]["frame_domains"].append({
                "frame_index": i, "common_sample_pixels": 2, "all_case_valid_prediction_pixels": 1,
                "sample_ids_sha256": hashlib.sha256(
                    np.array([0, 1], dtype="<i8").tobytes(),
                ).hexdigest(),
                "source_common_prediction_mask_sha256": hashlib.sha256(bytes([1, 0])).hexdigest(),
                "sensor_valid_mask_sha256": hashlib.sha256(bytes([1, 1])).hexdigest(),
            })
        _json(scene_root / "scene.json", scene)
        scenes[name] = scene
    _json(root / "report.json", {
        "passed": True, "status": "completed", "protocol": {"scenes": protocol["scenes"],
                                                              "families": protocol["families"]},
        "protocol_version": "analytic-input", "protocol_sha256": "analytic-input",
        "provenance": {"fixture": True}, "scenes": scenes,
    })
    return root, protocol_path


def test_complete_analytic_artifact_preserves_all_cases_and_source_common_domain(retained_artifact):
    root, protocol_path = retained_artifact
    report = attribute_spatial_artifact(root, protocol_path)
    assert report["row_count"] == 40 and len(report["macro_summaries"]) == 18
    assert report["max_published_rmse_difference_m"] < 1e-14
    assert all(row["paired_count"] == 1 for row in report["rows"])
    assert all(row["domain"]["excluded_by_cross_family_common_domain"] == (
        1 if row["family"] == "baseline" else 0
    ) for row in report["rows"])
    assert report["production_candidate_or_acceptance_changed"] is False
    assert report["physical_scale_verified"] is False
    assert "Interaction" in attribution_markdown(report)


def test_artifact_byte_corruption_is_rejected_before_diagnosis(retained_artifact):
    root, protocol_path = retained_artifact
    path = root / "scenes/cabinet/baseline_hard_pair_518_4v/predictions.npz"
    path.write_bytes(path.read_bytes() + b"unexpected mutation")
    with pytest.raises(ValueError, match="recorded digest"):
        attribute_spatial_artifact(root, protocol_path)


def test_published_domain_disagreement_is_not_hidden_by_resampling(retained_artifact):
    root, protocol_path = retained_artifact
    report_path = root / "report.json"
    document = json.loads(report_path.read_text())
    scene = document["scenes"]["cabinet"]
    scene["comparison"]["anchors"]["frame_domains"][0]["all_case_valid_prediction_pixels"] = 2
    _json(root / "scenes/cabinet/scene.json", scene)
    _json(report_path, document)
    with pytest.raises(ValueError, match="paired count differs"):
        attribute_spatial_artifact(root, protocol_path)
