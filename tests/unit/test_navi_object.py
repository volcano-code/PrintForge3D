"""Bounded NAVI provenance, inverse depth and separation of reference inputs."""

from __future__ import annotations

import gzip
import hashlib
import importlib
import io
import json
import tarfile
from unittest.mock import MagicMock, Mock

import pytest

from printforge.object_pipeline.contracts import load_object_job

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
loader = importlib.import_module("printforge.datasets.navi_object")


def json_bytes(value):
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def image_bytes(kind, *, orientation=1, color=(70, 90, 120)):
    stream = io.BytesIO()
    if kind == "rgb":
        with Image.new("RGB", (8, 6), color=color) as image:
            exif = image.getexif()
            exif[274] = orientation
            image.save(stream, format="JPEG", exif=exif)
    else:
        data = np.zeros((6, 8), dtype=np.uint16 if kind == "depth" else np.uint8)
        data[1:5, 2:7] = 2000 if kind == "depth" else 1
        with Image.fromarray(data) as image:
            if kind == "mask":
                image = image.convert("P")
            image.save(stream, format="PNG")
    return stream.getvalue()


def freeze(source, *, extra=None):
    dataset = source["document"]["dataset"]
    base = dataset["scene_prefix"]
    values = {base + name: raw for name, raw in source["payloads"].items()}
    dataset["scene_members"] = [
        {"path": name, "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for name, raw in values.items()
    ]
    target = io.BytesIO()
    with tarfile.open(fileobj=target, mode="w", format=tarfile.GNU_FORMAT) as archive:
        if extra is not None:
            info, raw = extra
            archive.addfile(info, io.BytesIO(raw) if raw else None)
        for name, raw in values.items():
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
        info = tarfile.TarInfo(dataset["stop_at_member"])
        info.type = tarfile.DIRTYPE
        archive.addfile(info)
    raw = gzip.compress(target.getvalue(), mtime=0)
    spec = dataset["prefix"]
    spec.update(size_bytes=len(raw), archive_size_bytes=len(raw) + 1000)
    spec["sha256"] = hashlib.sha256(raw).hexdigest()
    (source["cache"] / spec["file"]).write_bytes(raw)
    source["protocol"].write_bytes(json_bytes(source["document"]))


@pytest.fixture
def source(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    names = [f"{i:03d}.jpg" for i in range(8)]
    rows = [
        {
            "object_id": "rhino",
            "scene_name": "multiview-08-camera",
            "filename": name,
            "image_size": [6, 8],
            "split": "train" if i < 6 else "val",
            "occluded": False,
            "camera": {"focal_length": 8.0, "q": [1.0, 0.0, 0.0, 0.0], "t": [i, 0, 300]},
        }
        for i, name in enumerate(names)
    ]
    payloads = {"annotations.json": json_bytes(rows)}
    for index, name in enumerate(names):
        stem = name.removesuffix(".jpg")
        payloads[f"images/{name}"] = image_bytes("rgb", color=(70 + index * 10, 90, 120))
        payloads[f"masks/{stem}.png"] = image_bytes("mask")
        payloads[f"depth/{stem}.png"] = image_bytes("depth")
    dataset = {
        "name": "navi_v1.0",
        "object_id": "rhino",
        "scene_name": "multiview-08-camera",
        "scene_prefix": "navi_v1.0/rhino/multiview-08-camera/",
        "stop_at_member": "navi_v1.0/rhino/multiview-09-camera",
        "source_repository": "https://github.com/google/navi",
        "source_commit": "a" * 40,
        "prefix": {
            "file": "prefix.bin",
            "generation": "123",
            "url": "https://storage.googleapis.com/download/storage/v1/b/gresearch/o/"
            "navi-dataset%2Fnavi_v1.0.tar.gz?generation=123&alt=media",
        },
        "selection": {"eligible_filenames": names, "model_filenames": names},
        "mask_rule": "palette_index_nonzero_to_255",
        "depth_native_units": "millimetres",
        "meters_per_native_unit": 0.001,
        "physical_scale_certified": False,
        "unit_evidence": {
            "conversion_declared_by_dataset": True,
            "url": "https://navidataset.github.io/navidataset_files/navi_paper.pdf",
            "sha256": "b" * 64,
            "section": "2.1",
        },
        "data_license": {"name": "CC-BY", "version": "unspecified"},
        "max_member_bytes": 100_000,
        "max_uncompressed_bytes": 1_000_000,
        "max_archive_members": 200,
    }
    result = {
        "cache": cache,
        "protocol": tmp_path / "protocol.json",
        "output": tmp_path / "prepared",
        "payloads": payloads,
        "rows": rows,
        "document": {
            "schema_version": "printforge-navi-object-study-v1",
            "study_id": "navi-fixture",
            "dataset": dataset,
            "job": {"job_id": "navi-fixture", "object_id": "rhino", "mode": "rgb_only"},
        },
    }
    freeze(result)
    return result


def prepare(source):
    return loader.prepare_navi_object(
        source["protocol"], source["cache"], source["output"], download=False
    )


def test_prepare_binds_real_inputs_and_keeps_reference_out_of_job(source):
    result = prepare(source)
    directory = source["output"]
    job_document = json.loads((directory / "job.json").read_text())
    job = load_object_job(directory / "job.json")
    assert job.mode == "rgb_only" and job.scale is None
    assert len(job.views) == 8
    assert set(job_document) == {"schema_version", "job_id", "object_id", "mode", "views"}
    assert set(job_document["views"][0]) == {"image_id", "image", "mask", "intrinsics"}
    assert job.views[0].intrinsics.fx == 8
    assert job.views[0].intrinsics.cx == 4
    assert result["model_input_modalities"] == ["rgb", "intrinsics"]
    assert result["reference_R_T_supplied_to_model"] is False
    integrity = result["prefix_integrity"]
    assert integrity["selected_scene_members"] == 25
    assert integrity["whole_source_gzip_crc_or_md5_verified"] is False
    references = json.loads((directory / "references.json").read_text())
    assert references["physical_scale_certified"] is False
    assert references["depth_encoding"]["meters_per_native_unit"] == 0.001
    assert (directory / "images/view_00.jpg").read_bytes() == source["payloads"]["images/000.jpg"]
    assert (directory / "references/depth/view_00.png").read_bytes() == source["payloads"][
        "depth/000.png"
    ]
    with Image.open(directory / "masks/view_00.png") as image:
        assert image.mode == "L"
        mask = np.asarray(image)
        assert set(np.unique(mask)) == {0, 255}
        assert (mask != 0).sum() == 20
    loaded = loader.load_navi_reference_views(directory)
    assert len(loaded) == 8
    for view, reference in zip(job.views, loaded):
        assert reference.image_id == view.image_id
        assert reference.source_image_sha256 == view.image.sha256
        assert reference.source_mask_sha256 == view.mask.sha256
        assert reference.depth.dtype == np.float32
        assert reference.valid_mask.dtype == bool
        assert reference.depth[2, 3] == np.float32(655350 / 2000)
        np.testing.assert_array_equal(reference.valid_mask, reference.depth > 0)
    np.testing.assert_array_equal(np.asarray(loaded[0].world_from_camera)[:3, 3], [0, 0, -300])
    np.testing.assert_array_equal(np.asarray(loaded[3].world_from_camera)[:3, 3], [-3, 0, -300])


def test_inverse_depth_decode_matches_official_float32_and_zero_invalid():
    encoded = np.array([[0, 1, 2, 2000, 65535]], dtype=np.uint16)
    expected = encoded.astype(np.float32) / (65535 * 10.0)
    expected[expected == 0] = np.inf
    np.testing.assert_array_equal(loader.decode_navi_depth_mm(encoded), 1 / expected)
    with pytest.raises(ValueError, match="uint16"):
        loader.decode_navi_depth_mm(encoded.astype(np.float32))


def test_quaternion_order_and_transform_direction_are_explicit():
    annotation = {"camera": {"q": [2**-0.5, 0, 0, 2**-0.5], "t": [10, 20, 300]}}
    matrix = loader.camera_from_object_mm(annotation)
    np.testing.assert_allclose(matrix @ [1, 0, 0, 1], [10, 21, 300, 1], atol=1e-12)
    annotation["camera"]["q"] = [2, 0, 0, 0]
    with pytest.raises(ValueError, match="unit length"):
        loader.camera_from_object_mm(annotation)


@pytest.mark.parametrize(
    "field,value",
    [
        ("meters_per_native_unit", 1),
        ("meters_per_native_unit", True),
        ("depth_native_units", "metres"),
        ("physical_scale_certified", True),
        ("mask_rule", "threshold_128"),
    ],
)
def test_changed_units_and_mask_contract_rejected(source, field, value):
    source["document"]["dataset"][field] = value
    freeze(source)
    with pytest.raises(ValueError):
        prepare(source)
    assert not source["output"].exists()


def test_extra_reference_input_in_job_is_rejected(source):
    source["document"]["job"]["reference_depth"] = "reference.png"
    freeze(source)
    with pytest.raises(ValueError, match="undeclared model inputs"):
        prepare(source)


def test_nonfinite_annotation_and_changed_selection_are_rejected(source):
    source["rows"][0]["camera"]["t"][0] = float("nan")
    source["payloads"]["annotations.json"] = json_bytes(source["rows"])
    freeze(source)
    with pytest.raises(ValueError, match="nonfinite"):
        prepare(source)
    source["rows"][0]["camera"]["t"][0] = 0
    source["payloads"]["annotations.json"] = json_bytes(source["rows"])
    source["document"]["dataset"]["selection"]["model_filenames"] = ["007.jpg"] * 8
    freeze(source)
    with pytest.raises(ValueError, match="selection changed"):
        prepare(source)


def test_cached_prefix_byte_tampering_rejected(source):
    path = source["cache"] / "prefix.bin"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="cached prefix SHA256"):
        prepare(source)


@pytest.mark.parametrize("kind", ["traversal", "symlink", "duplicate", "oversized"])
def test_archive_boundaries_reject_bad_members(source, kind):
    dataset = source["document"]["dataset"]
    info = tarfile.TarInfo("../escaped.txt" if kind == "traversal" else "unexpected")
    raw = b"x"
    info.size = len(raw)
    if kind == "symlink":
        info.type, info.linkname, info.size, raw = tarfile.SYMTYPE, "../escaped.txt", 0, b""
    elif kind == "duplicate":
        info.name = dataset["scene_prefix"] + "annotations.json"
        raw = source["payloads"]["annotations.json"]
        info.size = len(raw)
    elif kind == "oversized":
        raw = b"a" * (dataset["max_member_bytes"] + 1)
        info.size = len(raw)
    freeze(source, extra=(info, raw))
    with pytest.raises(ValueError):
        prepare(source)
    assert not source["output"].exists()
    assert not (source["output"].parent / "escaped.txt").exists()


def test_incomplete_prefix_cannot_claim_complete_scene(source):
    path = source["cache"] / "prefix.bin"
    raw = path.read_bytes()[:100]
    path.write_bytes(raw)
    prefix = source["document"]["dataset"]["prefix"]
    prefix.update(size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    source["protocol"].write_bytes(json_bytes(source["document"]))
    with pytest.raises(ValueError, match="complete frozen scene|incomplete frozen scene"):
        prepare(source)


def test_nontrivial_exif_cannot_silently_reuse_unrotated_reference(source):
    source["payloads"]["images/000.jpg"] = image_bytes("rgb", orientation=6)
    freeze(source)
    with pytest.raises(ValueError, match="EXIF"):
        prepare(source)


def test_mask_depth_disagreement_is_not_silently_filtered(source):
    raw = io.BytesIO()
    with Image.fromarray(np.zeros((6, 8), dtype=np.uint16)) as image:
        image.save(raw, format="PNG")
    source["payloads"]["depth/000.png"] = raw.getvalue()
    freeze(source)
    with pytest.raises(ValueError, match="support disagree"):
        prepare(source)


def test_existing_output_and_missing_cache_are_preserved(source):
    source["output"].mkdir()
    marker = source["output"] / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(ValueError, match="new output"):
        prepare(source)
    assert marker.read_text() == "keep"
    marker.unlink()
    source["output"].rmdir()
    (source["cache"] / "prefix.bin").unlink()
    with pytest.raises(ValueError, match="offline cache"):
        prepare(source)


@pytest.mark.parametrize("violation", ["status", "range", "generation", "length", "sha", None])
def test_download_honors_frozen_generation_and_range(source, monkeypatch, violation):
    spec = source["document"]["dataset"]["prefix"]
    path = source["cache"] / spec["file"]
    raw = path.read_bytes()
    path.unlink()
    response = MagicMock()
    response.__enter__.return_value = response
    response.url, response.status = spec["url"], 206
    response.headers = {
        "Content-Range": f"bytes 0-{len(raw) - 1}/{spec['archive_size_bytes']}",
        "x-goog-generation": spec["generation"],
        "Content-Length": str(len(raw)),
    }
    response.read.return_value = raw
    if violation == "status":
        response.status = 200
    elif violation == "range":
        response.headers["Content-Range"] = f"bytes 1-{len(raw)}/{spec['archive_size_bytes']}"
    elif violation == "generation":
        response.headers["x-goog-generation"] = "999"
    elif violation == "length":
        response.headers["Content-Length"] = str(len(raw) + 1)
    elif violation == "sha":
        response.read.return_value = b"x" + raw[1:]
    opener = Mock()
    opener.open.return_value = response
    monkeypatch.setattr(loader.urllib.request, "build_opener", lambda *_args: opener)
    if violation is not None:
        with pytest.raises(ValueError):
            loader._prefix(spec, source["cache"], download=True)
        assert not path.exists()
        if violation != "sha":
            response.read.assert_not_called()
    else:
        assert loader._prefix(spec, source["cache"], download=True) == raw
        assert path.read_bytes() == raw
        response.read.assert_called_once_with(len(raw) + 1)
        request = opener.open.call_args.args[0]
        assert request.headers["Range"] == f"bytes=0-{len(raw) - 1}"


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/navi.tar.gz?generation=123&alt=media",
        "https://storage.googleapis.com/download/storage/v1/b/gresearch/o/"
        "navi-dataset%2Fnavi_v1.0.tar.gz?alt=media",
    ],
)
def test_foreign_or_unpinned_source_is_rejected_even_with_cached_bytes(source, url):
    source["document"]["dataset"]["prefix"]["url"] = url
    freeze(source)
    with pytest.raises(ValueError, match="official generation-pinned"):
        prepare(source)


def rewrite_reference(source, mutate):
    reference_path = source["output"] / "references.json"
    references = json.loads(reference_path.read_text())
    mutate(references)
    raw = json_bytes(references)
    reference_path.write_bytes(raw)
    provenance_path = source["output"] / "input_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["reference_manifest"]["sha256"] = hashlib.sha256(raw).hexdigest()
    provenance_path.write_bytes(json_bytes(provenance))


def test_reference_loader_detects_raw_depth_tampering(source):
    prepare(source)
    path = source["output"] / "references/depth/view_00.png"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="reference file SHA256"):
        loader.load_navi_reference_views(source["output"])


@pytest.mark.parametrize("field", ["intrinsics", "pose", "order", "units", "escape"])
def test_reference_loader_replays_source_contract_not_just_manifest_hash(source, field):
    prepare(source)

    def mutate(references):
        if field == "intrinsics":
            references["views"][0]["intrinsics"]["cx"] += 1
        elif field == "pose":
            references["views"][0]["camera_from_object_native"][0][3] += 1
        elif field == "order":
            references["views"].reverse()
        elif field == "units":
            references["depth_encoding"]["meters_per_native_unit"] = 1
        elif field == "escape":
            references["views"][0]["depth"]["path"] = "../escaped.png"

    rewrite_reference(source, mutate)
    with pytest.raises(ValueError):
        loader.load_navi_reference_views(source["output"])


def test_reference_loader_rejects_symlinked_reference_file(source):
    prepare(source)
    path = source["output"] / "references/depth/view_00.png"
    actual = source["output"].parent / "actual.png"
    path.rename(actual)
    path.symlink_to(actual)
    with pytest.raises(ValueError, match="symlinks"):
        loader.load_navi_reference_views(source["output"])
