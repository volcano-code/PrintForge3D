"""Actual pinned upstream crop/resize checks without model weights or inference."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from printforge.foundation_models.mapanything_adapter import _calibrated_inputs
from printforge.foundation_models.pixel_mapping import record_mapanything_pixel_mappings
from printforge.object_pipeline.contracts import load_object_job
from printforge.object_pipeline.roi import (
    compose_original_pixel_mappings,
    prepare_object_sampling,
)


@pytest.fixture(scope="module")
def upstream():
    return SimpleNamespace(
        np=pytest.importorskip("numpy"), torch=pytest.importorskip("torch"),
        image=pytest.importorskip("PIL.Image"),
        utils=pytest.importorskip("mapanything.utils.image"),
    )


def _source(upstream, root, size, *, known_k=True):
    root.mkdir()
    np = upstream.np
    width, height = size
    y, x = np.indices((height, width))
    entries = []
    for index in range(2):
        pixels = np.stack(((3 * x + 19 * index) % 256, (5 * y + index) % 256,
                           (x + 7 * y + 13 * index) % 256), axis=-1).astype(np.uint8)
        upstream.image.fromarray(pixels).save(root / f"image-{index}.png")
        mask = np.zeros((height, width), dtype=np.uint8)
        # An interior object and an object near the bottom-left image boundary.
        if index == 0:
            mask[height // 3:height // 2 + 1, width // 3:width // 2 + 1] = 255
        else:
            mask[height * 3 // 4:height - 1, 1:max(2, width // 5)] = 255
        upstream.image.fromarray(mask).save(root / f"mask-{index}.png")
        entry = {"image_id": f"view-{index}", "image": f"image-{index}.png",
                 "mask": f"mask-{index}.png"}
        if known_k:
            entry["intrinsics"] = {"fx": 900.5, "fy": 910.25,
                                   "cx": (width - 1) / 2, "cy": (height - 1) / 2,
                                   "width": width, "height": height}
        entries.append(entry)
    path = root / "job.json"
    path.write_text(json.dumps({"schema_version": "printforge-object-job-v1",
                                "job_id": "actual-preprocessing-test", "object_id": "fixture",
                                "mode": "rgb_only", "views": entries}))
    return load_object_job(path)


def _actual(upstream, job, options):
    paths = tuple(view.image.path for view in job.views)
    cameras = tuple(view.intrinsics for view in job.views)
    if all(k is None for k in cameras):
        cameras = None
        actual = upstream.utils.load_images([str(path) for path in paths], **options)
    else:
        inputs = _calibrated_inputs(paths, cameras)
        try:
            actual = upstream.utils.preprocess_inputs(inputs, **options)
        finally:
            for view in inputs:
                view["img"].close()
    mappings = record_mapanything_pixel_mappings(
        paths, actual, input_sha256=tuple(view.image.sha256 for view in job.views),
        preprocessing=options, camera_intrinsics=cameras,
        preprocessing_function="load_images" if cameras is None else "preprocess_inputs",
    )
    return actual, mappings


def _options(size, mode="fixed_size"):
    return {"resolution_set": 518, "norm_type": "dinov2", "patch_size": 14,
            "resize_mode": mode, "size": size}


@pytest.mark.parametrize("source_size,target", [
    ((1284, 719), (518, 294)), ((4032, 3024), (448, 336)),
    ((121, 83), (84, 56)), ((33, 21), (84, 56)), ((782, 444), (518, 294)),
])
def test_actual_paired_preprocessing_has_equal_budget_and_original_nearest_ids(
    upstream, tmp_path, source_size, target,
):
    np = upstream.np
    source = _source(upstream, tmp_path / "source", source_size)
    for condition in ("full_frame", "mask_roi"):
        output = prepare_object_sampling(source, tmp_path / condition, condition=condition,
                                         output_size_wh=target)
        job = load_object_job(output["manifest_path"])
        actual, mappings = _actual(upstream, job, _options(target))
        chains = compose_original_pixel_mappings(source, job, output["record"], mappings)
        for original, prepared, actual_view, mapping, chain in zip(
            source.views, job.views, actual, mappings, chains, strict=True,
        ):
            assert actual_view["img"].shape == (1, 3, target[1], target[0])
            assert chain["output_size_wh"] == list(target)
            width, height = prepared.image.width, prepared.image.height
            # Independent formula matching OpenCV's double inverse-scale floor.
            # Exact integer-ratio division differs at some floating boundaries.
            scale = max(target[0] / width, target[1] / height) + 1e-8
            resized_w, resized_h = int(width * scale), int(height * scale)
            upstream_left = round((resized_w - target[0]) / 2)
            upstream_top = round((resized_h - target[1]) / 2)
            left, top, _, _ = chain["crop_bounds_xyxy"]
            xs = np.floor((np.arange(target[0]) + upstream_left)
                          * (1.0 / (resized_w / width))).astype(np.int64) + left
            ys = np.floor((np.arange(target[1]) + upstream_top)
                          * (1.0 / (resized_h / height))).astype(np.int64) + top
            np.testing.assert_array_equal(chain["source_x"], xs)
            np.testing.assert_array_equal(chain["source_y"], ys)
            if source_size == (782, 444) and condition == "full_frame":
                assert chain["source_y"][147] == 221
                assert 147 * height // resized_h == 222
            with upstream.image.open(original.mask.path) as image:
                original_mask = np.asarray(image) != 0
            with upstream.image.open(prepared.mask.path) as image:
                cropped_mask = np.asarray(image) != 0
            np.testing.assert_array_equal(
                original_mask[ys[:, None], xs[None, :]],
                cropped_mask[np.ix_(mapping["source_y"], mapping["source_x"])],
            )
            assert mapping["verification"]["normalized_rgb_sha256"] == hashlib.sha256(
                actual_view["img"].numpy().astype("<f4").tobytes(),
            ).hexdigest()
            np.testing.assert_array_equal(chain["processed_intrinsics"],
                                          actual_view["intrinsics"].numpy()[0])
            # Continuous projective transform is separate from the NN integer IDs.
            residual_x = (width * scale - resized_w) / 2
            residual_y = (height * scale - resized_h) / 2
            affine = np.array([[scale, 0, (0.5 - left) * scale - 0.5
                                 - residual_x - upstream_left],
                               [0, scale, (0.5 - top) * scale - 0.5
                                 - residual_y - upstream_top], [0, 0, 1]])
            expected_k = affine @ np.asarray(chain["original_intrinsics"])
            np.testing.assert_allclose(chain["processed_intrinsics"], expected_k,
                                       rtol=2e-7, atol=1e-4)


def test_actual_rgb_only_roi_path_also_preserves_order_and_pixel_chain(upstream, tmp_path):
    source = _source(upstream, tmp_path / "source", (121, 83), known_k=False)
    output = prepare_object_sampling(source, tmp_path / "roi", condition="mask_roi",
                                     output_size_wh=(84, 56))
    job = load_object_job(output["manifest_path"])
    actual, mappings = _actual(upstream, job, _options((84, 56)))
    chains = compose_original_pixel_mappings(source, job, output["record"], mappings)
    for index, (view, chain) in enumerate(zip(actual, chains, strict=True)):
        assert view["idx"] == chain["source_index"] == index
        assert view["img"].shape == (1, 3, 56, 84)
        assert chain["original_intrinsics"] is None
        assert chain["prepared_intrinsics"] is None
        assert chain["processed_intrinsics"] is None


def test_actual_full_frame_fixed_size_matches_phase30_fixed_mapping_grid(upstream, tmp_path):
    """The known toyplane dimensions preserve the actual old RGB/K/id transforms."""
    np = upstream.np
    source = _source(upstream, tmp_path / "source", (1284, 719))
    output = prepare_object_sampling(source, tmp_path / "control", condition="full_frame",
                                     output_size_wh=(518, 294))
    job = load_object_job(output["manifest_path"])
    original, original_mappings = _actual(upstream, source, _options(None, "fixed_mapping"))
    explicit, explicit_mappings = _actual(upstream, job, _options((518, 294)))
    for a, b, ma, mb in zip(original, explicit, original_mappings, explicit_mappings, strict=True):
        assert a["img"].shape == b["img"].shape == (1, 3, 294, 518)
        assert upstream.torch.equal(a["img"], b["img"])
        assert upstream.torch.equal(a["intrinsics"], b["intrinsics"])
        np.testing.assert_array_equal(ma["source_x"], mb["source_x"])
        np.testing.assert_array_equal(ma["source_y"], mb["source_y"])
        assert ma["raw_pixel_ids_sha256"] == mb["raw_pixel_ids_sha256"]
        assert ma["verification"]["normalized_rgb_sha256"] == mb["verification"][
            "normalized_rgb_sha256"]
        assert ma["preprocessing"]["options"] != mb["preprocessing"]["options"]
