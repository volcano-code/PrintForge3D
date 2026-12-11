"""Integer crop, calibration and provenance contracts; no model inference."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest

from printforge.foundation_models.pixel_mapping import (
    MAPANYTHING_PREPROCESSING_REVISION,
    MAPANYTHING_PREPROCESSING_SOURCE_SHA256,
    pixel_mapping_from_trace,
)
from printforge.object_pipeline import roi
from printforge.object_pipeline.contracts import load_object_job

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
GRID = (84, 56)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    y, x = np.indices((83, 121))
    views = []
    for index in range(2):
        rgb = np.stack(((x * 7 + index) % 256, (y * 9) % 256,
                        (x + y * 3 + 17 * index) % 256), axis=-1).astype(np.uint8)
        Image.fromarray(rgb).save(root / f"image-{index}.png")
        mask = np.zeros((83, 121), dtype=np.uint8)
        if index == 0:
            mask[20:31, 30:49] = 255
        else:
            mask[69:80, 1:6] = 255
        Image.fromarray(mask).save(root / f"mask-{index}.png")
        views.append({"image_id": f"view-{index}", "image": f"image-{index}.png",
                      "mask": f"mask-{index}.png", "intrinsics": {
                          "fx": 111.25, "fy": 113.75, "cx": 60.5, "cy": 41.5,
                          "width": 121, "height": 83,
                      }})
    manifest = root / "job.json"
    manifest.write_text(json.dumps({"schema_version": "printforge-object-job-v1",
                                    "job_id": "roi-test", "object_id": "analytic-inputs",
                                    "mode": "rgb_only", "views": views}))
    return load_object_job(manifest)


def _prepare(source, tmp_path, condition="mask_roi", **kwargs):
    return roi.prepare_object_sampling(source, tmp_path / condition, condition=condition,
                                       output_size_wh=GRID, **kwargs)


def _reseal(record, field):
    payload = {k: v for k, v in record.items() if k != field}
    record[field] = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode()).hexdigest()


def _synthetic_mappings(prepared):
    """Synthetic nearest-axis records test composition, not upstream execution."""
    records = []
    for index, view in enumerate(prepared.views):
        w, h = view.image.width, view.image.height
        xs, ys = np.arange(GRID[0]) * w // GRID[0], np.arange(GRID[1]) * h // GRID[1]
        k = view.intrinsics
        matrix = None if k is None else np.asarray(
            [[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]], dtype=np.float32,
        ).tolist()
        records.append(pixel_mapping_from_trace(
            ys[:, None] * w + xs[None, :], source_index=index,
            source_sha256=view.image.sha256, source_size_wh=(w, h), source_mode="RGB",
            preprocessing={
                "source_revision": MAPANYTHING_PREPROCESSING_REVISION,
                "source_files_sha256": MAPANYTHING_PREPROCESSING_SOURCE_SHA256,
                "function": "preprocess_inputs", "input_intrinsics": matrix,
                "processed_intrinsics": matrix,
                "options": {"resolution_set": 518, "patch_size": 14, "norm_type": "dinov2",
                            "resize_mode": "fixed_size", "size": list(GRID)},
            },
            verification={
                "method": "upstream-nearest-id-trace+exact-normalized-rgb",
                "normalized_rgb_sha256": "0" * 64,
                "normalized_rgb_dtype": "float32-le-nchw",
                "processed_intrinsics_verified": matrix is not None,
                "runtime_versions": dict.fromkeys(("numpy", "Pillow", "opencv", "torch"),
                                                  "synthetic-unit-fixture"),
            },
        ))
    return records


def test_odd_padding_rounds_outward_and_translates_whole_crop_at_image_edge(source):
    with Image.open(source.views[0].mask.path) as image:
        center = roi.choose_mask_roi(np.asarray(image), GRID)
    assert center["foreground_bbox_xyxy"] == [30, 20, 49, 31]
    assert center["padding_each_side_xy"] == [5, 3]
    assert center["requested_crop_size_wh"] == [48, 32]
    assert center["crop_bounds_xyxy"] == [15, 9, 63, 41]
    with Image.open(source.views[1].mask.path) as image:
        edge = roi.choose_mask_roi(np.asarray(image), GRID)
    assert edge["crop_bounds_xyxy"] == [0, 51, 48, 83]
    assert not edge["used_full_frame_fallback"]


@pytest.mark.parametrize("shape", [(21, 33), (41, 71)])
def test_oversize_roi_uses_explicit_full_frame_fallback_without_clipping(shape):
    mask = np.ones(shape, dtype=bool)
    record = roi.choose_mask_roi(mask, GRID)
    assert record["crop_bounds_xyxy"] == [0, 0, shape[1], shape[0]]
    assert record["decision"] == "requested_roi_exceeds_image_bounds"
    assert record["used_full_frame_fallback"]
    assert record["foreground_pixels_original"] == mask.size


@pytest.mark.parametrize("mask", [np.zeros((8, 8), bool), np.full((8, 8), 2, np.uint8),
                                 np.ones((8, 8), float), np.ones((8, 8, 1), np.uint8)])
def test_empty_or_nonbinary_masks_fail_explicitly(mask):
    with pytest.raises(ValueError, match="mask"):
        roi.choose_mask_roi(mask, GRID)


@pytest.mark.parametrize("kwargs", [
    {"padding_fraction": True}, {"padding_fraction": float("nan")},
    {"padding_fraction": -0.1}, {"padding_fraction": 1.1},
    {"min_side": 0}, {"min_side": True},
])
def test_invalid_crop_policy_fails_before_preparation(source, tmp_path, kwargs):
    with pytest.raises(ValueError):
        _prepare(source, tmp_path, **kwargs)
    assert not (tmp_path / "mask_roi").exists()


@pytest.mark.parametrize("grid", [(83, 56), (84, 0), (True, 56), (84,), "84,56"])
def test_fixed_model_grid_is_explicit_positive_patch_multiple(grid):
    with pytest.raises(ValueError, match="model output"):
        roi.choose_mask_roi(np.ones((83, 121), bool), grid)


def test_full_frame_preserves_original_bytes_and_both_conditions_share_grid(source, tmp_path):
    control = _prepare(source, tmp_path, "full_frame")
    cropped = _prepare(source, tmp_path)
    assert json.loads(json.dumps(control)) == control
    assert control["record"]["model_output_size_wh"] == cropped["record"]["model_output_size_wh"]
    prepared = load_object_job(control["manifest_path"])
    for a, b in zip(source.views, prepared.views, strict=True):
        assert a.image.path.read_bytes() == b.image.path.read_bytes()
        assert a.mask.path.read_bytes() == b.mask.path.read_bytes()
        assert a.intrinsics == b.intrinsics
    assert roi.validate_sampling_record(source, prepared, control["record"]) == control["record"]
    assert "mask-derived crop" in cropped["record"]["mask_information"]


def test_crop_keeps_exact_pixels_and_pinhole_rays_without_resampling(source, tmp_path):
    output = _prepare(source, tmp_path)
    prepared = load_object_job(output["manifest_path"])
    for a, b, row in zip(source.views, prepared.views, output["record"]["views"], strict=True):
        left, top, right, bottom = row["crop_bounds_xyxy"]
        with Image.open(a.image.path) as image:
            expected_rgb = np.asarray(image)[top:bottom, left:right]
        with Image.open(b.image.path) as image:
            np.testing.assert_array_equal(np.asarray(image), expected_rgb)
        ak, bk = a.intrinsics, b.intrinsics
        xy = np.array([[0.0, 0.0], [12.125, 9.5], [right - left - 1, bottom - top - 1]])
        old_rays = (xy + [left, top] - [ak.cx, ak.cy]) / [ak.fx, ak.fy]
        new_rays = (xy - [bk.cx, bk.cy]) / [bk.fx, bk.fy]
        np.testing.assert_allclose(old_rays, new_rays, rtol=0, atol=1e-15)
        assert ak.fx == bk.fx and ak.fy == bk.fy
        assert row["foreground_pixels_prepared"] == row["foreground_pixels_original"]


def test_retained_provenance_is_relocatable_and_does_not_store_machine_paths(source, tmp_path):
    output = _prepare(source, tmp_path)
    assert str(tmp_path) not in json.dumps(output["record"])
    destination = tmp_path / "relocated"
    shutil.copytree(source.manifest_path.parent, destination / "source")
    shutil.copytree(tmp_path / "mask_roi", destination / "mask_roi")
    assert roi.validate_sampling_record(destination / "source/job.json",
                                         destination / "mask_roi/job.json", output["record"])


@pytest.mark.parametrize("field", ["bounds", "condition", "grid", "source_identity"])
def test_resealed_tampered_provenance_is_recomputed_from_actual_inputs(source, tmp_path, field):
    output = _prepare(source, tmp_path)
    record = copy.deepcopy(output["record"])
    if field == "bounds":
        record["views"][0]["crop_bounds_xyxy"][0] += 1
    elif field == "condition":
        record["condition"] = "full_frame"
    elif field == "grid":
        record["model_output_size_wh"] = [56, 84]
    else:
        record["source_job"]["views"][0]["image"]["sha256"] = "0" * 64
    _reseal(record, "record_sha256")
    with pytest.raises(ValueError):
        roi.validate_sampling_record(source, output["manifest_path"], record)


@pytest.mark.parametrize("change", ["image", "mask", "intrinsics"])
def test_modified_prepared_pixels_or_calibration_fail(source, tmp_path, change):
    output = _prepare(source, tmp_path)
    prepared = load_object_job(output["manifest_path"])
    if change in {"image", "mask"}:
        path = getattr(prepared.views[0], change).path
        with Image.open(path) as image:
            values = np.asarray(image).copy()
        values[0, 0] = 255 if change == "mask" else 0
        Image.fromarray(values).save(path)
    else:
        path = prepared.manifest_path
        document = json.loads(path.read_text())
        document["views"][0]["intrinsics"]["cx"] += 1
        path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="pixels differ|intrinsics differ"):
        roi.validate_sampling_record(source, output["manifest_path"], output["record"])


def test_forged_job_object_cannot_replace_parsed_manifest_calibration(source, tmp_path):
    fake = replace(source, views=(replace(source.views[0], intrinsics=replace(
        source.views[0].intrinsics, fx=90)), source.views[1]))
    with pytest.raises(ValueError, match="parsed manifest"):
        _prepare(fake, tmp_path)


def test_existing_output_and_symlink_parent_are_never_overwritten(source, tmp_path):
    output = tmp_path / "mask_roi"
    output.mkdir()
    with pytest.raises(FileExistsError):
        _prepare(source, tmp_path)
    assert list(output.iterdir()) == []
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        roi.prepare_object_sampling(source, linked / "new", condition="mask_roi",
                                    output_size_wh=GRID)
    assert list(real.iterdir()) == []


def test_failed_preparation_does_not_publish_partial_directory(source, tmp_path, monkeypatch):
    original = roi._write_json

    def fail(path, value):
        if path.name == "sampling.json":
            raise OSError("injected final-record write failure")
        return original(path, value)

    monkeypatch.setattr(roi, "_write_json", fail)
    with pytest.raises(OSError, match="injected"):
        _prepare(source, tmp_path)
    assert not (tmp_path / "mask_roi").exists()
    assert not list(tmp_path.glob(".mask_roi.preparing-*"))


def test_actual_mapping_chain_uses_original_axes_and_checksums(source, tmp_path):
    output = _prepare(source, tmp_path)
    prepared = load_object_job(output["manifest_path"])
    upstream = _synthetic_mappings(prepared)
    chains = roi.compose_original_pixel_mappings(source, prepared, output["record"], upstream)
    for a, row, mapping, chain in zip(source.views, output["record"]["views"], upstream,
                                       chains, strict=True):
        left, top, _, _ = row["crop_bounds_xyxy"]
        xs = np.asarray(mapping["source_x"]) + left
        ys = np.asarray(mapping["source_y"]) + top
        np.testing.assert_array_equal(chain["source_x"], xs)
        np.testing.assert_array_equal(chain["source_y"], ys)
        ids = ys[:, None] * a.image.width + xs[None, :]
        expected_hash = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        assert chain["raw_pixel_ids_sha256"] == expected_hash
        assert chain["source_sha256"] == a.image.sha256
        assert chain["source_size_wh"] == [121, 83]
        assert chain["upstream_mapping_sha256"] == mapping["mapping_sha256"]
        assert len(set(chain["source_x"])) < GRID[0]  # upsampling repeats IDs
    assert len(chains) == 2


@pytest.mark.parametrize("change", ["order", "identity", "camera", "count"])
def test_chain_rejects_wrong_upstream_identity_even_with_resealed_record(source, tmp_path, change):
    output = _prepare(source, tmp_path)
    prepared = load_object_job(output["manifest_path"])
    mappings = _synthetic_mappings(prepared)
    if change == "order":
        mappings.reverse()
    elif change == "identity":
        mappings[0]["source_sha256"] = "0" * 64
        _reseal(mappings[0], "mapping_sha256")
    elif change == "camera":
        mappings[0]["preprocessing"]["input_intrinsics"][0][2] += 1
        _reseal(mappings[0], "mapping_sha256")
    else:
        mappings.pop()
    with pytest.raises(ValueError):
        roi.compose_original_pixel_mappings(source, prepared, output["record"], mappings)


def test_roi_import_does_not_import_torch_or_upstream():
    subprocess.run([sys.executable, "-c", "import sys; "
                    "from printforge.object_pipeline.roi import prepare_object_sampling; "
                    "assert 'torch' not in sys.modules and 'mapanything' not in sys.modules"],
                   check=True)
