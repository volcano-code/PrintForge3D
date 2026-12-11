"""Numerical and counterexample checks for paired reference evaluation."""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from hashlib import sha256

import pytest

from printforge.evaluation.object_reference import (
    CONDITIONS,
    ObjectReferenceView,
    evaluate_paired_object_reference,
)
from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    CoordinateFrame,
    LengthUnit,
    ReconstructionBatch,
    ViewPrediction,
)

np = pytest.importorskip("numpy")


def seal(record):
    value = {k: v for k, v in record.items() if k != "chain_sha256"}
    record["chain_sha256"] = sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode()).hexdigest()
    return record


def fixture(*, views=2, width=8, height=8, xs=None, ys=None, metric_depth=2.0):
    camera = CameraIntrinsics(8.0, 8.0, width / 2, height / 2, width, height)
    reference = []
    predictions = []
    mappings = []
    xs = list(range(width)) if xs is None else xs
    ys = list(range(height)) if ys is None else ys
    out_w, out_h = len(xs), len(ys)
    for index in range(views):
        pose = np.eye(4)
        pose[0, 3] = index * 0.2
        ref_pose = pose.copy()
        ref_pose[:3, 3] *= 1000
        image_hash, mask_hash = str(index) * 64, "a" * 64
        reference.append(ObjectReferenceView(
            image_id=f"view{index}", depth=np.full((height, width), metric_depth * 1000),
            valid_mask=np.ones((height, width), dtype=bool), intrinsics=camera,
            source_image_sha256=image_hash, source_mask_sha256=mask_hash,
            depth_sha256="b" * 64, world_from_camera=ref_pose,
        ))
        pred_camera = CameraIntrinsics(8.0, 8.0, width / 2, height / 2, out_w, out_h)
        predictions.append(ViewPrediction(
            image_id=f"view{index}", width=out_w, height=out_h,
            depth=np.full((out_h, out_w), metric_depth),
            valid_mask=np.ones((out_h, out_w), dtype=bool),
            intrinsics=pred_camera, world_from_camera=pose,
        ))
        ids = np.asarray(ys, dtype="<i8")[:, None] * width + np.asarray(xs, dtype="<i8")
        mappings.append(seal({
            "schema_version": "printforge-original-pixel-chain-v1", "source_index": index,
            "image_id": f"view{index}", "source_sha256": image_hash,
            "source_mask_sha256": mask_hash, "source_size_wh": [width, height],
            "output_size_wh": [out_w, out_h], "source_x": xs, "source_y": ys,
            "raw_pixel_ids_sha256": sha256(ids.tobytes()).hexdigest(),
            "original_intrinsics": [[8.0, 0.0, width / 2], [0.0, 8.0, height / 2],
                                    [0.0, 0.0, 1.0]],
            "prepared_source_sha256": "c" * 64, "upstream_mapping_sha256": "d" * 64,
        }))
    batch = ReconstructionBatch(
        backend="numeric-test", coordinate_frame=CoordinateFrame.WORLD,
        length_unit=LengthUnit.METER, views=tuple(predictions),
        metadata={"input_sha256": ["c" * 64] * views,
                  "pixel_mappings": [{"mapping_sha256": "d" * 64}] * views},
    )
    return reference, {name: copy.deepcopy(batch) for name in CONDITIONS}, {
        name: copy.deepcopy(mappings) for name in CONDITIONS}


def score(data, **kwargs):
    return evaluate_paired_object_reference(
        *data, reference_unit="millimeter", meters_per_reference_unit=0.001,
        unit_evidence="numeric fixture has exact millimetre units", block_size_px=2,
        min_fit_per_view=4, **kwargs,
    )


def metric(report, condition="full_frame", mode="native", domain="joint_valid_shared_domain"):
    return report["conditions"][condition][mode][domain]["pooled"]


def change_prediction(batches, condition, index, **changes):
    batch = batches[condition]
    views = list(batch.views)
    views[index] = replace(views[index], **changes)
    batches[condition] = replace(batch, views=tuple(views))


def test_exact_metric_geometry_and_anchor_coordinates_have_zero_error(tmp_path):
    data = fixture()
    path = tmp_path / "samples.npz"
    report = score(data, samples_output=path)
    assert report["error_length_unit"] == "meter"
    assert report["conditions"]["full_frame"]["evaluation_only_alignment"]["scale"] == 1
    for name in CONDITIONS:
        for mode in ("native", "scale_aligned"):
            result = metric(report, name, mode)
            assert result["count"] == 64
            for key in ("depth_mae", "depth_rmse", "camera_xyz_rmse", "anchor_xyz_rmse"):
                assert result[key] == 0
    assert report["sample_artifact"]["sha256"] == sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as bundle:
        assert bundle["view_0_full_frame_original_pixel_ids"].tolist() == list(range(64))
        metadata = json.loads(bundle["metadata_json"].item())
        assert metadata["reference_values_in_artifact_unit"] == "meter"
        assert metadata["prediction_values_in_artifact_unit"] == "meter"
        for key, identity in report["sample_array_identities"].items():
            assert sha256(bundle[key].tobytes()).hexdigest() == identity["sha256"]


def test_fit_scale_is_global_and_does_not_modify_native_predictions():
    data = fixture()
    for name in CONDITIONS:
        for index in range(2):
            view = data[1][name].views[index]
            pose = np.asarray(view.world_from_camera).copy()
            pose[:3, 3] *= 2
            change_prediction(data[1], name, index, depth=np.full((8, 8), 4.0),
                              world_from_camera=pose)
    original = data[1]["full_frame"].views[0].depth.copy()
    report = score(data)
    assert metric(report)["depth_rmse"] == 2
    fit = report["conditions"]["full_frame"]["evaluation_only_alignment"]
    assert fit["scale"] == pytest.approx(.5)
    assert metric(report, mode="scale_aligned")["depth_rmse"] == pytest.approx(0)
    assert metric(report, mode="scale_aligned")["anchor_xyz_rmse"] == pytest.approx(0)
    np.testing.assert_array_equal(data[1]["full_frame"].views[0].depth, original)
    assert report["predictions_modified"] is False
    assert report["physical_scale_certified"] is False


def test_fit_blocks_cannot_hide_heldout_depth_regression():
    data = fixture(views=1)
    y, x = np.indices((8, 8))
    fit = ((x // 2 + y // 2) % 2) == 0
    depth = np.where(fit, 4.0, 8.0)
    change_prediction(data[1], "mask_roi", 0, depth=depth)
    report = score(data)
    fit_record = report["conditions"]["mask_roi"]["evaluation_only_alignment"]
    assert fit_record["scale"] == pytest.approx(.5)
    assert metric(report, "mask_roi", "scale_aligned")["depth_rmse"] == pytest.approx(2)
    assert metric(report, "full_frame", "scale_aligned")["depth_rmse"] == pytest.approx(0)
    domain = report["shared_domains"][0]
    assert domain["fit_ids_sha256"] != domain["evaluation_ids_sha256"]


def test_bad_sample_removal_is_visible_in_coverage_even_if_joint_score_is_perfect():
    data = fixture(views=1)
    y, x = np.indices((8, 8))
    fit = ((x // 2 + y // 2) % 2) == 0
    mask = np.ones((8, 8), dtype=bool)
    mask[(~fit) & (x < 4)] = False
    change_prediction(data[1], "mask_roi", 0, valid_mask=mask)
    report = score(data)
    shared = report["shared_domains"][0]
    assert shared["shared_eval_reference_count"] == 32
    assert shared["full_frame_valid_eval_count"] == 32
    assert shared["mask_roi_valid_eval_count"] == 16
    assert shared["mask_roi_shared_eval_coverage"] == .5
    assert metric(report)["count"] == 16
    assert metric(report)["depth_rmse"] == 0
    assert metric(report, domain="shared_domain")["count"] == 32


def test_duplicate_source_pixels_choose_first_before_validity():
    data = fixture(views=1, width=4, height=4,
                   xs=[0, 0, 1, 1, 2, 2, 3, 3], ys=[0, 0, 1, 1, 2, 2, 3, 3])
    mask = np.ones((8, 8), dtype=bool)
    mask[::2, ::2] = False  # Every fixed representative is invalid, later copies are valid.
    change_prediction(data[1], "mask_roi", 0, valid_mask=mask)
    report = score(data)
    info = report["conditions"]["mask_roi"]["domains"][0]
    assert info["model_grid_pixels"] == 64
    assert info["duplicate_original_ids_not_counted_again"] == 48
    assert info["own_reference_domain_count"] == 16
    assert info["own_eval_prediction_valid_count"] == 0
    assert report["conditions"]["mask_roi"]["evaluation_only_alignment"]["status"] == "unavailable"
    assert metric(report, "mask_roi")["status"] == "unavailable"


def test_single_insufficient_view_blocks_all_global_scale_fitting():
    data = fixture()
    mask = np.zeros((8, 8), dtype=bool)
    mask[0, :2] = True
    change_prediction(data[1], "full_frame", 1, valid_mask=mask)
    report = score(data)
    for name in CONDITIONS:
        fit = report["conditions"][name]["evaluation_only_alignment"]
        assert fit["status"] == "unavailable"
        assert fit["scale"] is None
        assert report["conditions"][name]["scale_aligned"]["own_domain"]["status"] == "unavailable"
    assert report["conditions"]["mask_roi"]["native"]["own_domain"]["status"] == "evaluated"


def test_unknown_reference_units_disable_native_metric_but_allow_labeled_shape_diagnostic():
    data = fixture()
    report = evaluate_paired_object_reference(*data, reference_unit="unknown_scan_units",
                                              block_size_px=2, min_fit_per_view=4)
    condition = report["conditions"]["full_frame"]
    assert report["error_length_unit"] == "unknown_scan_units"
    assert condition["native_metric_available"] is False
    assert condition["native"]["own_domain"]["status"] == "unavailable"
    assert condition["evaluation_only_alignment"]["scale"] == pytest.approx(1000)
    assert metric(report, mode="scale_aligned")["depth_rmse"] == pytest.approx(0)
    with pytest.raises(ValueError, match="explicit reference-unit evidence"):
        evaluate_paired_object_reference(*data, reference_unit="mm", meters_per_reference_unit=.001)


def test_anchor_metric_detects_pose_error_not_visible_in_local_camera_depth():
    data = fixture()
    pose = np.asarray(data[1]["mask_roi"].views[1].world_from_camera).copy()
    pose[0, 3] += 1.0
    change_prediction(data[1], "mask_roi", 1, world_from_camera=pose)
    report = score(data)
    assert metric(report, "mask_roi")["depth_rmse"] == 0
    assert metric(report, "mask_roi")["camera_xyz_rmse"] == 0
    assert metric(report, "mask_roi")["anchor_xyz_rmse"] == pytest.approx(1 / np.sqrt(2))


def test_own_camera0_normalization_removes_arbitrary_world_gauges():
    data = fixture()
    for name in CONDITIONS:
        for index, view in enumerate(data[1][name].views):
            pose = np.asarray(view.world_from_camera).copy()
            pose[:3, 3] += [7, 3, -5]
            change_prediction(data[1], name, index, world_from_camera=pose)
    report = score(data)
    assert metric(report)["anchor_xyz_rmse"] < 1e-14


def test_shared_original_pixel_domain_excludes_method_only_regions():
    data = fixture(views=1)
    mapping = data[2]["mask_roi"][0]
    mapping["source_x"] = [0, 0, 1, 1, 2, 2, 3, 3]
    ids = (np.asarray(mapping["source_y"], dtype="<i8")[:, None] * 8
           + np.asarray(mapping["source_x"]))
    mapping["raw_pixel_ids_sha256"] = sha256(ids.astype("<i8").tobytes()).hexdigest()
    seal(mapping)
    report = score(data)
    assert report["shared_domains"][0]["shared_reference_count"] == 32
    assert report["conditions"]["full_frame"]["domains"][0]["own_reference_domain_count"] == 64
    assert report["conditions"]["mask_roi"]["domains"][0]["own_reference_domain_count"] == 32
    assert metric(report)["count"] == metric(report, "mask_roi")["count"] == 16


def test_equal_view_median_of_medians_does_not_weight_dense_view_more():
    data = fixture()
    change_prediction(data[1], "full_frame", 0, depth=np.full((8, 8), 4.0))
    change_prediction(data[1], "full_frame", 1, depth=np.full((8, 8), 8.0))
    mask = np.ones((8, 8), dtype=bool)
    mask[:, :6] = False
    for name in CONDITIONS:
        change_prediction(data[1], name, 1, valid_mask=mask)
    report = score(data)
    value = report["conditions"]["full_frame"]["evaluation_only_alignment"]["scale"]
    assert value == pytest.approx(np.sqrt(.5 * .25))


@pytest.mark.parametrize("field,value,error", [
    ("source_sha256", "f" * 64, "image hash"),
    ("source_mask_sha256", "f" * 64, "mask hash"),
    ("source_index", 1, "source index"),
    ("image_id", "different", "image order"),
    ("source_x", [7, 6, 5, 4, 3, 2, 1, 0], "nondecreasing"),
    ("source_x", [True] * 8, "integer vectors"),
    ("original_intrinsics", [[9, 0, 4], [0, 8, 4], [0, 0, 1]], "K differs"),
    ("prepared_source_sha256", "f" * 64, "prepared image"),
    ("upstream_mapping_sha256", "f" * 64, "upstream mapping"),
])
def test_resealed_mismatched_mapping_source_is_rejected(field, value, error):
    data = fixture(views=1)
    data[2]["mask_roi"][0][field] = value
    seal(data[2]["mask_roi"][0])
    with pytest.raises(ValueError, match=error):
        score(data)


def test_unsealed_chain_tampering_fails_before_metrics():
    data = fixture()
    data[2]["full_frame"][0]["source_x"][0] = 1
    with pytest.raises(ValueError, match="checksum differs"):
        score(data)


def test_prediction_input_binding_and_reference_order_fail_closed():
    data = fixture()
    metadata = dict(data[1]["mask_roi"].metadata)
    metadata["input_sha256"] = []
    data[1]["mask_roi"] = replace(data[1]["mask_roi"], metadata=metadata)
    with pytest.raises(ValueError, match="ordered input hashes"):
        score(data)
    data = fixture()
    with pytest.raises(ValueError, match="image order"):
        score((list(reversed(data[0])), *data[1:]))


def test_empty_reference_and_nan_invalid_predictions_are_reported_without_nan():
    data = fixture(views=1)
    data[0][0] = replace(data[0][0], depth=np.zeros((8, 8)))
    change_prediction(data[1], "full_frame", 0, depth=np.full((8, 8), np.nan))
    report = score(data)
    assert metric(report)["status"] == "unavailable"
    assert report["shared_domains"][0]["shared_reference_count"] == 0
    json.dumps(report, allow_nan=False)


def test_optional_pose_absence_disables_only_anchor_metric():
    data = fixture()
    data[0][1] = replace(data[0][1], world_from_camera=None)
    report = score(data)
    assert metric(report)["depth_rmse"] == 0
    assert metric(report)["anchor_xyz_rmse"] is None


def test_artifact_output_never_overwrites_existing_file_or_link(tmp_path):
    data = fixture()
    output = tmp_path / "samples.npz"
    output.write_bytes(b"keep")
    with pytest.raises(ValueError, match="new output path"):
        score(data, samples_output=output)
    assert output.read_bytes() == b"keep"
    link = tmp_path / "link.npz"
    link.symlink_to(output)
    with pytest.raises(ValueError, match="new output path"):
        score(data, samples_output=link)


def test_nonbinary_prediction_validity_is_not_silently_thresholded():
    data = fixture()
    change_prediction(data[1], "mask_roi", 0, valid_mask=np.full((8, 8), .5))
    with pytest.raises(ValueError, match="0/1 values"):
        score(data)
