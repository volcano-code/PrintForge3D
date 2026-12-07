import json
import shutil
from hashlib import sha256

import pytest

from printforge.object_pipeline.contracts import OBJECT_JOB_SCHEMA_VERSION, load_object_job

Image = pytest.importorskip("PIL.Image")


@pytest.fixture
def object_files(tmp_path):
    root = tmp_path / "object"
    root.mkdir()
    (root / "images").mkdir()
    for name, color in (("a", (20, 40, 60)), ("b", (60, 40, 20))):
        Image.new("RGB", (4, 3), color).save(root / "images" / f"{name}.png")
    document = {
        "schema_version": OBJECT_JOB_SCHEMA_VERSION,
        "job_id": "capture-01",
        "object_id": "ceramic-cup",
        "mode": "rgb_only",
        "views": [
            {"image_id": "front", "image": "images/a.png"},
            {"image_id": "side", "image": "images/b.png"},
        ],
    }
    return root, document


def _write(root, document):
    path = root / "job.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _baseline(document, mode="measured_baseline"):
    document["mode"] = mode
    document["scale"] = {
        "image_ids": ["front", "side"],
        "baseline_m": 0.12,
        "measurement_source": "camera-rig-centres measured with calipers",
    }


def test_loads_decoded_images_and_binds_paths_and_bytes(object_files):
    root, document = object_files
    path = _write(root, document)
    job = load_object_job(path)
    assert type(job.mode) is str
    assert job.mode == "rgb_only" and job.scale is None
    assert [view.image_id for view in job.views] == ["front", "side"]
    first = job.views[0].image
    assert first.path == (root / "images/a.png").resolve()
    assert first.relative_path == "images/a.png"
    assert (first.width, first.height) == (4, 3)
    assert first.sha256 == sha256(first.path.read_bytes()).hexdigest()
    assert first.size_bytes == first.path.stat().st_size
    assert job.manifest_sha256 == sha256(path.read_bytes()).hexdigest()
    assert job.verify_inputs() is None
    record = json.loads(json.dumps(job.to_dict(), allow_nan=False))
    assert record["metric_scale_verified"] is False
    assert record["physical_scale_verified"] is False
    assert str(root) not in json.dumps(record)


def test_input_fingerprint_survives_workspace_relocation_and_json_formatting(
    object_files, tmp_path,
):
    root, document = object_files
    original = load_object_job(_write(root, document))
    destination = tmp_path / "relocated"
    shutil.copytree(root, destination)
    (destination / "job.json").write_text(json.dumps(document, indent=4), encoding="utf-8")
    moved = load_object_job(destination / "job.json")
    assert original.fingerprint == moved.fingerprint
    assert original.manifest_sha256 != moved.manifest_sha256
    document["views"].reverse()
    reversed_job = load_object_job(_write(destination, document))
    assert reversed_job.fingerprint != original.fingerprint


def test_measured_input_is_a_constraint_without_independent_verification(object_files):
    root, document = object_files
    _baseline(document)
    (root / "measurement.txt").write_text(
        "120 mm, measured between camera centres", encoding="utf-8",
    )
    document["scale"]["evidence_file"] = "measurement.txt"
    job = load_object_job(_write(root, document))
    assert job.scale.image_ids == ("front", "side")
    assert job.scale.baseline_m == 0.12
    evidence_hash = sha256((root / "measurement.txt").read_bytes()).hexdigest()
    assert job.scale.evidence_file.sha256 == evidence_hash
    record = job.to_dict()
    assert record["physical_scale_verified"] is False
    assert record["metric_scale_verified"] is False
    assert "not_independently_verified" in record["provenance_assertion"]
    (root / "measurement.txt").write_text("revised measurement", encoding="utf-8")
    with pytest.raises(ValueError, match="input changed"):
        job.verify_inputs()


def test_reference_mode_keeps_separate_identity_and_never_promotes_scale(object_files):
    root, document = object_files
    _baseline(document)
    measured = load_object_job(_write(root, document))
    document["mode"] = "reference_assisted_benchmark"
    document["scale"]["measurement_source"] = "dataset reference camera centres"
    reference = load_object_job(_write(root, document))
    assert reference.fingerprint != measured.fingerprint
    assert reference.mode == "reference_assisted_benchmark"
    assert reference.to_dict()["physical_scale_verified"] is False


@pytest.mark.parametrize("mode", ["measured_baseline", "reference_assisted_benchmark"])
def test_baseline_modes_require_an_explicit_scale_record(object_files, mode):
    root, document = object_files
    document["mode"] = mode
    with pytest.raises(ValueError, match="scale"):
        load_object_job(_write(root, document))


def test_rgb_only_rejects_hidden_scale_and_unrecognized_verification_flags(object_files):
    root, document = object_files
    _baseline(document)
    document["mode"] = "rgb_only"
    with pytest.raises(ValueError, match="must omit scale"):
        load_object_job(_write(root, document))
    del document["scale"]
    document["physical_scale_verified"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        load_object_job(_write(root, document))


@pytest.mark.parametrize("value", [True, "0.12", 0, -1, float("inf"), float("nan")])
def test_baseline_rejects_non_numeric_non_finite_or_non_positive_values(object_files, value):
    root, document = object_files
    _baseline(document)
    document["scale"]["baseline_m"] = value
    with pytest.raises(ValueError, match="baseline_m|non-finite"):
        load_object_job(_write(root, document))


@pytest.mark.parametrize("pair", [
    ["front", "front"], ["front", "absent"], "front,side", [True, "side"],
])
def test_baseline_must_refer_to_two_distinct_input_views(object_files, pair):
    root, document = object_files
    _baseline(document)
    document["scale"]["image_ids"] = pair
    with pytest.raises(ValueError, match="two distinct"):
        load_object_job(_write(root, document))


def test_masks_and_calibration_share_exact_original_pixels(object_files):
    root, document = object_files
    mask = Image.new("L", (4, 3), 0)
    mask.putpixel((1, 1), 255)
    mask.save(root / "mask.png")
    document["views"][0].update(
        mask="mask.png", intrinsics={"fx": 4, "fy": 4, "cx": 1.5, "cy": 1, "width": 4, "height": 3},
    )
    job = load_object_job(_write(root, document))
    assert job.views[0].mask.width == 4
    assert job.views[0].intrinsics.fx == 4.0
    assert job.views[1].mask is None and job.views[1].intrinsics is None


@pytest.mark.parametrize("size,mode,color,message", [
    ((3, 3), "L", 255, "dimensions"),
    ((4, 3), "L", 0, "foreground"),
    ((4, 3), "L", 127, "binary"),
    ((4, 3), "RGB", (255, 255, 255), "grayscale"),
])
def test_invalid_masks_fail_before_reconstruction(object_files, size, mode, color, message):
    root, document = object_files
    Image.new(mode, size, color).save(root / "mask.png")
    document["views"][0]["mask"] = "mask.png"
    with pytest.raises(ValueError, match=message):
        load_object_job(_write(root, document))


@pytest.mark.parametrize("field,value,message", [
    ("width", 3, "dimensions"), ("width", True, "positive integer"),
    ("fx", True, "finite number"), ("fx", "4", "finite number"),
    ("cx", float("inf"), "non-finite"), ("model", "OPENCV", "undistorted PINHOLE"),
    ("distortion", [0.1], "undistorted PINHOLE"),
])
def test_invalid_intrinsics_cannot_silently_change_pixel_calibration(
    object_files, field, value, message,
):
    root, document = object_files
    camera = {"fx": 4, "fy": 4, "cx": 1.5, "cy": 1, "width": 4, "height": 3}
    camera[field] = value
    document["views"][0]["intrinsics"] = camera
    with pytest.raises(ValueError, match=message):
        load_object_job(_write(root, document))


def test_non_identity_exif_is_not_silently_rotated(object_files):
    root, document = object_files
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (4, 3)).save(root / "rotated.jpg", exif=exif)
    document["views"][0]["image"] = "rotated.jpg"
    with pytest.raises(ValueError, match="identity EXIF"):
        load_object_job(_write(root, document))


@pytest.mark.parametrize("path_kind", ["absolute", "parent", "symlink"])
def test_paths_cannot_leave_the_declared_input_directory(object_files, tmp_path, path_kind):
    root, document = object_files
    outside = tmp_path / "outside.png"
    Image.new("RGB", (4, 3)).save(outside)
    if path_kind == "symlink":
        (root / "alias.png").symlink_to(outside)
        name = "alias.png"
    else:
        name = str(outside) if path_kind == "absolute" else "../outside.png"
    document["views"][0]["image"] = name
    with pytest.raises(ValueError, match="manifest directory"):
        load_object_job(_write(root, document))


def test_duplicate_image_content_cannot_inflate_view_count(object_files):
    root, document = object_files
    shutil.copyfile(root / "images/a.png", root / "duplicate.png")
    document["views"][1]["image"] = "duplicate.png"
    with pytest.raises(ValueError, match="distinct image"):
        load_object_job(_write(root, document))


def test_duplicate_image_identity_is_rejected(object_files):
    root, document = object_files
    document["views"][1]["image_id"] = "front"
    with pytest.raises(ValueError, match="unique"):
        load_object_job(_write(root, document))


def test_changed_image_and_changed_manifest_invalidate_loaded_snapshot(object_files):
    root, document = object_files
    path = _write(root, document)
    original = load_object_job(path)
    Image.new("RGB", (4, 3), (21, 40, 60)).save(root / "images/a.png")
    with pytest.raises(ValueError, match="input changed"):
        original.verify_inputs()
    reloaded = load_object_job(path)
    assert reloaded.fingerprint != original.fingerprint
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest changed"):
        reloaded.verify_inputs()


def test_broken_image_is_decoded_before_any_model_is_created(object_files):
    root, document = object_files
    (root / "images/a.png").write_bytes(b"not actually a PNG")
    with pytest.raises(ValueError, match="cannot decode"):
        load_object_job(_write(root, document))


def test_strict_schema_rejects_misspelled_nested_keys_and_ambiguous_json(object_files):
    root, document = object_files
    document["views"][0]["maks"] = "mask.png"
    with pytest.raises(ValueError, match="unknown fields: maks"):
        load_object_job(_write(root, document))
    path = root / "job.json"
    path.write_text('{"mode":"rgb_only","mode":"measured_baseline"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON field"):
        load_object_job(path)


def test_overflowed_json_number_is_rejected_even_without_nan_token(object_files):
    root, document = object_files
    _baseline(document)
    path = _write(root, document)
    path.write_text(path.read_text().replace('"baseline_m": 0.12', '"baseline_m": 1e999'))
    with pytest.raises(ValueError, match="finite"):
        load_object_job(path)


@pytest.mark.parametrize("field,value", [
    ("schema_version", "future-version"), ("job_id", "../escape"),
    ("object_id", ""), ("mode", "metric_verified"), ("views", []),
])
def test_incomplete_or_unknown_job_identity_is_rejected(object_files, field, value):
    root, document = object_files
    document[field] = value
    with pytest.raises(ValueError):
        load_object_job(_write(root, document))
