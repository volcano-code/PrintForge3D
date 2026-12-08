"""Check mask coordinates against the actual pinned upstream, without model weights.

The optional CPU model CI installs/imports the pinned runtime explicitly before
running this suite. Core environments skip it, while unit validation/application
tests still run without Torch. These are preprocessing tests, not reconstruction
quality evidence.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from printforge.foundation_models.contracts import CameraIntrinsics
from printforge.foundation_models.mapanything_adapter import _calibrated_inputs
from printforge.foundation_models.pixel_mapping import (
    apply_pixel_mapping,
    record_mapanything_pixel_mappings,
    validate_pixel_mapping,
)


@pytest.fixture(scope="module")
def upstream():
    return SimpleNamespace(
        np=pytest.importorskip("numpy"),
        torch=pytest.importorskip("torch"),
        image=pytest.importorskip("PIL.Image"),
        image_utils=pytest.importorskip("mapanything.utils.image"),
    )


def _write_image(upstream, path, size, *, mode="RGB", orientation=1, phase=0):
    np = upstream.np
    width, height = size
    y, x = np.indices((height, width))
    pixels = np.stack(((x * 7 + phase) % 256, (y * 11 + phase) % 256,
                       (x * 13 + y * 3 + phase) % 256), axis=-1).astype(np.uint8)
    with upstream.image.fromarray(pixels).convert(mode) as image:
        exif = image.getexif()
        exif[274] = orientation
        image.save(path, exif=exif)
    return path


def _options(mode="fixed_size", size=(28, 28)):
    return {"resize_mode": mode, "size": size, "norm_type": "dinov2",
            "patch_size": 14, "resolution_set": 518}


def _cameras(paths, upstream):
    cameras = []
    for path in paths:
        with upstream.image.open(path) as image:
            width, height = image.size
        cameras.append(CameraIntrinsics(25, 27, (width - 1) / 2, (height - 1) / 2,
                                        width, height))
    return tuple(cameras)


def _preprocess(upstream, paths, options, cameras=None):
    if cameras is None:
        return upstream.image_utils.load_images([str(path) for path in paths], **options)
    inputs = _calibrated_inputs(paths, cameras)
    try:
        return upstream.image_utils.preprocess_inputs(inputs, **options)
    finally:
        for view in inputs:
            view["img"].close()


def _records(paths, views, options, cameras=None, hashes=None):
    return record_mapanything_pixel_mappings(
        paths, views,
        input_sha256=hashes or tuple(hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in paths),
        preprocessing=options,
        preprocessing_function="load_images" if cameras is None else "preprocess_inputs",
        camera_intrinsics=cameras,
    )


def _binding(record):
    return {key: record[key] for key in (
        "source_index", "source_sha256", "source_size_wh", "output_size_wh",
    )}


@pytest.mark.parametrize("known_k", [False, True], ids=["rgb", "known-k"])
@pytest.mark.parametrize("target,resized,left", [
    ((224, 168), (224, 168), 0),
    ((518, 392), (522, 392), 2),
])
def test_exact_downsample_indices_match_independent_integer_sampling(
    upstream, tmp_path, known_k, target, resized, left,
):
    np = upstream.np
    path = _write_image(upstream, tmp_path / "downsample.png", (640, 480))
    cameras = _cameras((path,), upstream) if known_k else None
    options = _options() if target[0] == 224 else _options("fixed_mapping", None)
    if target[0] == 224:
        options["size"] = target
    views = _preprocess(upstream, (path,), options, cameras)
    record, = _records((path,), views, options, cameras)
    xs = (np.arange(target[0]) + left) * 640 // resized[0]
    ys = np.arange(target[1]) * 480 // resized[1]
    np.testing.assert_array_equal(record["source_x"], xs)
    np.testing.assert_array_equal(record["source_y"], ys)
    y, x = np.indices((480, 640))
    mask = ((x >= 319) ^ (y >= 241)) | (x == 0) | (y == 479)
    sampled = apply_pixel_mapping(mask, record, **_binding(record))
    np.testing.assert_array_equal(sampled, mask[ys[:, None], xs[None, :]])
    assert record["verification"]["normalized_rgb_sha256"] == hashlib.sha256(
        views[0]["img"].numpy().astype("<f4").tobytes()
    ).hexdigest()
    if known_k:
        np.testing.assert_array_equal(
            record["preprocessing"]["processed_intrinsics"], views[0]["intrinsics"].numpy()[0],
        )


def test_odd_crop_margin_traces_rgb_floor_and_known_k_round_independently(upstream, tmp_path):
    np = upstream.np
    path = _write_image(upstream, tmp_path / "odd.png", (31, 28))
    options = _options()
    cameras = _cameras((path,), upstream)
    rgb_views = _preprocess(upstream, (path,), options)
    k_views = _preprocess(upstream, (path,), options, cameras)
    rgb, = _records((path,), rgb_views, options)
    calibrated, = _records((path,), k_views, options, cameras)
    # No resize is needed. Margin=3: RGB takes floor(1.5)=1, K takes round(1.5)=2.
    np.testing.assert_array_equal(rgb["source_x"], np.arange(28) + 1)
    np.testing.assert_array_equal(calibrated["source_x"], np.arange(28) + 2)
    np.testing.assert_array_equal(rgb["source_y"], np.arange(28))
    assert not upstream.torch.equal(rgb_views[0]["img"], k_views[0]["img"])
    stripe = np.zeros((28, 31), dtype=bool)
    stripe[:, 1] = True
    rgb_mask = apply_pixel_mapping(stripe, rgb, **_binding(rgb))
    k_mask = apply_pixel_mapping(stripe, calibrated, **_binding(calibrated))
    assert rgb_mask[:, 0].all() and not rgb_mask[:, 1:].any()
    assert not k_mask.any()
    assert rgb["raw_pixel_ids_sha256"] != calibrated["raw_pixel_ids_sha256"]


def test_square_upscale_preserves_nearest_duplicates_and_clips_crop(upstream, tmp_path):
    np = upstream.np
    path = _write_image(upstream, tmp_path / "small.png", (8, 6))
    options = _options("square", 28)
    views = _preprocess(upstream, (path,), options)
    record, = _records((path,), views, options)
    # The intermediate image is floor((8,6)*(28/6+1e-8))=(37,28), then crop left=4.
    xs = (np.arange(28) + 4) * 8 // 37
    ys = np.arange(28) * 6 // 28
    np.testing.assert_array_equal(record["source_x"], xs)
    np.testing.assert_array_equal(record["source_y"], ys)
    assert np.unique(record["source_x"]).size < 28
    mask = np.indices((6, 8)).sum(axis=0) % 2
    np.testing.assert_array_equal(
        apply_pixel_mapping(mask, record, **_binding(record)), mask[ys[:, None], xs[None, :]],
    )


@pytest.mark.parametrize("known_k", [False, True], ids=["rgb", "known-k"])
def test_mixed_aspects_use_actual_batch_target_and_bind_every_view(upstream, tmp_path, known_k):
    np = upstream.np
    paths = (
        _write_image(upstream, tmp_path / "landscape.png", (640, 480)),
        _write_image(upstream, tmp_path / "portrait.png", (480, 640), phase=79),
    )
    options = _options("longest_side", 84)
    cameras = _cameras(paths, upstream) if known_k else None
    views = _preprocess(upstream, paths, options, cameras)
    records = _records(paths, views, options, cameras)
    for index, (path, view, record) in enumerate(zip(paths, views, records, strict=True)):
        assert view["img"].shape == (1, 3, 84, 84)
        assert record["source_index"] == index
        assert record["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        if index == 0:
            xs, ys = (np.arange(84) + 14) * 640 // 112, np.arange(84) * 480 // 84
        else:
            xs, ys = np.arange(84) * 480 // 84, (np.arange(84) + 14) * 640 // 112
        np.testing.assert_array_equal(record["source_x"], xs)
        np.testing.assert_array_equal(record["source_y"], ys)
    with pytest.raises(ValueError, match="input order"):
        validate_pixel_mapping(records[0], **_binding(records[1]))


@pytest.mark.parametrize("mode", ["L", "P", "RGB", "RGBA"])
@pytest.mark.parametrize("known_k", [False, True], ids=["rgb", "known-k"])
def test_decoding_records_original_mode_and_matches_the_actual_rgb_conversion(
    upstream, tmp_path, mode, known_k,
):
    path = _write_image(upstream, tmp_path / "mode.png", (42, 28), mode=mode)
    options = _options()
    cameras = _cameras((path,), upstream) if known_k else None
    views = _preprocess(upstream, (path,), options, cameras)
    record, = _records((path,), views, options, cameras)
    assert record["source_mode"] == mode
    assert record["decoded_mode"] == "RGB"
    assert record["source_exif_orientation"] == 1
    assert record["verification"]["processed_intrinsics_verified"] is known_k


@pytest.mark.parametrize("orientation", range(2, 9))
@pytest.mark.parametrize("known_k", [False, True], ids=["rgb", "known-k"])
def test_nonidentity_exif_requires_pixels_and_masks_to_be_normalized_together(
    upstream, tmp_path, orientation, known_k,
):
    path = _write_image(upstream, tmp_path / "exif.png", (42, 28), orientation=orientation)
    options = _options()
    cameras = _cameras((path,), upstream) if known_k else None
    with pytest.raises(ValueError, match="identity EXIF orientation"):
        views = _preprocess(upstream, (path,), options, cameras)
        _records((path,), views, options, cameras)


def test_animated_source_is_not_silently_bound_to_its_first_frame(upstream, tmp_path):
    path = tmp_path / "animated.png"
    with upstream.image.new("RGB", (42, 28), "red") as first:
        with upstream.image.new("RGB", (42, 28), "blue") as second:
            first.save(path, save_all=True, append_images=[second], duration=100, loop=0)
    options = _options()
    views = _preprocess(upstream, (path,), options)
    with pytest.raises(ValueError, match="single-frame"):
        _records((path,), views, options)


@pytest.mark.parametrize("change,error", [
    ("rgb", "traced RGB"), ("intrinsics", "traced intrinsics"),
    ("index", "ordering"), ("normalization", "normalization metadata"),
])
def test_same_shape_is_insufficient_when_actual_processed_rgb_or_k_differs(
    upstream, tmp_path, change, error,
):
    path = _write_image(upstream, tmp_path / "actual.png", (42, 28))
    options = _options()
    cameras = _cameras((path,), upstream)
    views = _preprocess(upstream, (path,), options, cameras)
    if change == "rgb":
        views[0]["img"][0, 0, 0, 0] += 0.1
    elif change == "intrinsics":
        views[0]["intrinsics"][0, 0, 2] += 1
    elif change == "index":
        views[0]["idx"] = 1
    else:
        views[0]["data_norm_type"] = ["another-normalization"]
    with pytest.raises(ValueError, match=error):
        _records((path,), views, options, cameras)


def test_relabelled_view_reordering_is_detected_from_pixels_not_just_indices(upstream, tmp_path):
    paths = tuple(_write_image(upstream, tmp_path / f"view-{i}.png", (42, 28), phase=99 * i)
                  for i in range(2))
    options = _options()
    views = _preprocess(upstream, paths, options)
    swapped = [dict(views[1], idx=0, instance="0"), dict(views[0], idx=1, instance="1")]
    with pytest.raises(ValueError, match="traced RGB"):
        _records(paths, swapped, options)


def test_file_byte_identity_is_checked_even_if_decoded_pixels_are_unchanged(upstream, tmp_path):
    png_info = pytest.importorskip("PIL.PngImagePlugin")
    path = _write_image(upstream, tmp_path / "rewritten.png", (42, 28))
    options = _options()
    original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    views = _preprocess(upstream, (path,), options)
    with upstream.image.open(path) as opened:
        pixels = opened.copy()
    try:
        info = png_info.PngInfo()
        info.add_text("comment", "same pixels, different source bytes")
        pixels.save(path, pnginfo=info)
    finally:
        pixels.close()
    with pytest.raises(ValueError, match="source SHA-256 changed"):
        _records((path,), views, options, hashes=(original_hash,))


def test_recording_rejects_unpinned_installed_preprocessing(upstream, tmp_path, monkeypatch):
    path = _write_image(upstream, tmp_path / "pinned.png", (42, 28))
    options = _options()
    views = _preprocess(upstream, (path,), options)
    unpinned = tmp_path / "image.py"
    unpinned.write_text("# not the pinned upstream implementation\n")
    monkeypatch.setattr(upstream.image_utils, "__file__", str(unpinned))
    with pytest.raises(ValueError, match="pinned upstream source"):
        _records((path,), views, options)
