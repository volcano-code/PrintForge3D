"""Frozen CO3D preparation: real bytes, selection, calibrated pixels, and ZIP guards."""

import gzip
import hashlib
import io
import json
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from printforge.datasets import co3d_object as loader
from printforge.object_pipeline.contracts import load_object_job

Image = pytest.importorskip("PIL.Image")
ROOT = Path(__file__).resolve().parents[2]


def json_bytes(value):
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def encoded_image(index, *, mask=False):
    with Image.new("L" if mask else "RGB", (8, 6)) as image:
        if mask:
            image.putdata([0, 127, 128, 254] * 12)
        else:
            image.paste((index, 50, 90), (0, 0, 8, 6))
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        return stream.getvalue()


@pytest.fixture
def source(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    sequence, category = "real_fixture_identity", "toyplane"
    numbers = [3 + 7 * index for index in range(16)]
    frames, payloads, listed = [], {}, []
    for index, number in enumerate(numbers + [999, 1000]):
        # Filename suffixes intentionally disagree with frame_number.
        image_path = f"toyplane/{sequence}/images/pixel_{9000 - index}.png"
        mask_path = f"toyplane/{sequence}/masks/pixel_{9000 - index}.png"
        known = index < 16
        frame = {
            "sequence_name": sequence,
            "frame_number": number,
            "image": {"path": image_path, "size": [6, 8]},
            "mask": {"path": mask_path, "mass": 24 if known else 1_000_000},
            "viewpoint": {
                "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "T": [7, 8, 9],
                "focal_length": [2, 3],
                "principal_point": [0.1, -0.2],
                "intrinsics_format": "ndc_isotropic",
            },
            "depth": {"path": "toyplane/private_depth.bin"},
            "meta": {"frame_type": "test_known" if known else "test_unseen"},
        }
        frames.append(frame)
        payloads[image_path] = encoded_image(index)
        payloads[mask_path] = encoded_image(index, mask=True)
        if known:
            listed.append([sequence, number, image_path])
    payloads["toyplane/private_depth.bin"] = b"Never extracted or supplied to a model."
    metadata = {
        "frame_annotations": (
            "toyplane/frame_annotations.jgz",
            gzip.compress(json_bytes(list(reversed(frames))), mtime=0),
        ),
        "sequence_annotations": (
            "toyplane/sequence_annotations.jgz",
            gzip.compress(
                json_bytes(
                    [
                        {
                            "sequence_name": sequence,
                            "category": category,
                            "point_cloud": None,
                            "viewpoint_quality_score": float("nan"),
                        },
                    ]
                ),
                mtime=0,
            ),
        ),
        "set_list": (
            "toyplane/set_lists/set_lists_manyview_test_0.json",
            json_bytes({"train": list(reversed(listed)), "val": [], "test": []}),
        ),
        "license": ("toyplane/LICENSE", b"Attribution-NonCommercial 4.0 International\n"),
    }
    archive_names = ["toyplane_000_singlesequence.zip", "toyplane_001_singlesequence.zip"]
    for name, values in zip(
        archive_names,
        (
            {name: value for name, value in metadata.values()},
            payloads,
        ),
        strict=True,
    ):
        with zipfile.ZipFile(cache / name, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path, raw in values.items():
                archive.writestr(path, raw)
    dataset = {
        "name": "co3d_v2",
        "category": category,
        "sequence_name": sequence,
        "source_commit": "f" * 40,
        "physical_scale_available": False,
        "archives": [
            {
                "file": name,
                "url": "https://dl.fbaipublicfiles.com/fixture/" + name,
                "size_bytes": (cache / name).stat().st_size,
                "sha256": hashlib.sha256((cache / name).read_bytes()).hexdigest(),
            }
            for name in archive_names
        ],
        "metadata": {
            role: {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}
            for role, (name, raw) in metadata.items()
        },
        "selection": {
            "split": "train",
            "frame_type": "test_known",
            "model_count": 8,
            "reserved_count": 8,
            "eligible_frame_numbers": numbers,
            "model_frame_numbers": numbers[::2],
            "reserved_frame_numbers": numbers[1::2],
            "hidden_annotations_excluded": 2,
        },
        "mask_threshold": 128,
        "max_uncompressed_bytes": 1_000_000,
        "max_member_bytes": 100_000,
        "max_archive_members": 200,
    }
    protocol = {
        "schema_version": "printforge-object-study-v1",
        "study_id": "test-co3d-input",
        "dataset": dataset,
        "job": {"job_id": "co3d-fixture", "object_id": "fixture", "mode": "rgb_only"},
    }
    path = tmp_path / "protocol.json"
    path.write_bytes(json_bytes(protocol))
    return {
        "protocol": path,
        "cache": cache,
        "output": tmp_path / "prepared",
        "document": protocol,
        "frames": frames,
        "metadata": metadata,
        "payloads": payloads,
    }


def rewrite_protocol(source):
    source["protocol"].write_bytes(json_bytes(source["document"]))


def refresh_archive(source, index=1):
    spec = source["document"]["dataset"]["archives"][index]
    raw = (source["cache"] / spec["file"]).read_bytes()
    spec.update(size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    rewrite_protocol(source)


def prepare(source, **kwargs):
    return loader.prepare_co3d_object(
        source["protocol"], source["cache"], source["output"], download=False, **kwargs
    )


def test_real_file_preparation_preserves_sources_and_selects_only_official_available_frames(source):
    result = prepare(source)
    output = source["output"]
    job = load_object_job(output / "job.json")
    assert len(job.views) == 8 and job.mode == "rgb_only" and job.scale is None
    assert [row["frame_number"] for row in result["model_views"]] == [3 + 14 * i for i in range(8)]
    assert [row["frame_number"] for row in result["reserved_views"]] == [
        10 + 14 * i for i in range(8)
    ]
    assert result["selection"]["eligible_count"] == 16
    assert len(result["selection"]["excluded_source_frames"]) == 2
    assert all(
        "hidden_source_annotation" in row["reasons"] and not row["quality_based_rejection"]
        for row in result["selection"]["excluded_source_frames"]
    )
    assert result["source_nonfinite_constants_as_unknown"] == {"NaN": 1}
    assert result["selection"]["sequence_viewpoint_quality_score"] is None
    assert result["foundation_model_inference_executed"] is False
    assert result["physical_scale_verified"] is False
    assert result["reference_R_T_supplied_to_model"] is False
    assert not (output / "toyplane/private_depth.bin").exists()
    assert len(list((output / "images").iterdir())) == 8
    assert all(row["pixels_extracted"] is False for row in result["reserved_views"])
    for index, row in enumerate(result["model_views"]):
        assert (output / row["image"]["path"]).read_bytes() == source["payloads"][
            row["source_image"]
        ]
        assert (output / row["source_soft_mask"]["path"]).read_bytes() == source["payloads"][
            row["source_mask"]
        ]
        with Image.open(output / row["binary_mask"]["path"]) as image:
            assert image.mode == "L" and image.tobytes() == bytes([0, 0, 255, 255]) * 12
        assert row["binary_mask"]["foreground_pixels"] == 24
        camera = job.views[index].intrinsics
        assert camera.fx == 6 and camera.fy == 9
        assert camera.cx == pytest.approx(3.7) and camera.cy == pytest.approx(3.6)
    for role, (_, original) in source["metadata"].items():
        assert (output / result["source_metadata"][role]["path"]).read_bytes() == original
    document = json.loads((output / "job.json").read_text())
    assert all(
        set(view) == {"image_id", "image", "mask", "intrinsics"} for view in document["views"]
    )
    assert result["job_fingerprint"] == job.fingerprint


def test_isotropic_ndc_projects_as_opencv_with_screen_axis_flip():
    camera = loader.intrinsics_from_co3d(
        {
            "intrinsics_format": "ndc_isotropic",
            "focal_length": [2, 3],
            "principal_point": [0.1, -0.2],
        },
        [6, 8],
    )
    # PyTorch3D camera point (left, up, forward) = (.2, -.1, 2).
    # Direct NDC=(.3,-.35), screen=(4,3)-3*NDC=(3.1,4.05).
    assert camera["fx"] * (-0.2 / 2) + camera["cx"] == pytest.approx(3.1)
    assert camera["fy"] * (0.1 / 2) + camera["cy"] == pytest.approx(4.05)


def test_cached_zip_corruption_is_not_silently_replaced(source):
    path = source["cache"] / source["document"]["dataset"]["archives"][1]["file"]
    data = bytearray(path.read_bytes())
    data[40] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="cached archive size/SHA256"):
        prepare(source)
    assert not source["output"].exists()


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a\\evil", "a/../../evil", "C:/evil"])
def test_zip_traversal_is_rejected_even_when_archive_hash_is_frozen(source, name):
    path = source["cache"] / source["document"]["dataset"]["archives"][1]["file"]
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr(name, b"payload")
    refresh_archive(source)
    with pytest.raises(ValueError, match="unsafe"):
        prepare(source)
    assert not source["output"].exists()


def test_zip_symlink_is_rejected(source):
    path = source["cache"] / source["document"]["dataset"]["archives"][1]["file"]
    info = zipfile.ZipInfo("toyplane/link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr(info, "../outside")
    refresh_archive(source)
    with pytest.raises(ValueError, match="symlink or special"):
        prepare(source)
    assert not source["output"].exists()


def test_duplicate_payload_across_two_archives_is_rejected(source):
    second = source["cache"] / source["document"]["dataset"]["archives"][1]["file"]
    name, content = source["metadata"]["license"]
    with zipfile.ZipFile(second, "a") as archive:
        archive.writestr(name, content)
    refresh_archive(source)
    with pytest.raises(ValueError, match="duplicate ZIP payload"):
        prepare(source)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("max_uncompressed_bytes", 100, "ZIP expansion"),
        ("max_member_bytes", 10, "ZIP member"),
        ("max_archive_members", 2, "ZIP entry count"),
    ],
)
def test_zip_budgets_apply_before_any_output_is_published(source, field, value, message):
    source["document"]["dataset"][field] = value
    rewrite_protocol(source)
    with pytest.raises(ValueError, match=message):
        prepare(source)
    assert not source["output"].exists()


def test_metadata_hash_is_checked_separately_from_archive_hash(source):
    source["document"]["dataset"]["metadata"]["set_list"]["sha256"] = "0" * 64
    rewrite_protocol(source)
    with pytest.raises(ValueError, match="set_list SHA256 mismatch"):
        prepare(source)


def test_selection_cannot_be_changed_after_freezing(source):
    source["document"]["dataset"]["selection"]["model_frame_numbers"].reverse()
    rewrite_protocol(source)
    with pytest.raises(ValueError, match="model_frame_numbers differs"):
        prepare(source)
    assert not source["output"].exists()


def test_existing_prepared_evidence_is_never_overwritten(source):
    prepare(source)
    before = (source["output"] / "input_provenance.json").read_bytes()
    with pytest.raises(ValueError, match="new output directory"):
        prepare(source)
    assert (source["output"] / "input_provenance.json").read_bytes() == before


def test_real_module_cli_prepares_offline_numeric_fixture(source):
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "printforge.datasets.co3d_object",
            "--protocol",
            str(source["protocol"]),
            "--cache",
            str(source["cache"]),
            "--output",
            str(source["output"]),
            "--offline",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["status"] == "prepared" and result["model_views"] == 8
    assert result["reserved_metadata_views"] == 8
    assert load_object_job(Path(result["job"])).scale is None


def test_unknown_or_nonfinite_intrinsics_are_rejected():
    with pytest.raises(ValueError, match="explicit ndc_isotropic"):
        loader.intrinsics_from_co3d({"intrinsics_format": "ndc_norm_image_bounds"}, [6, 8])
    with pytest.raises(ValueError, match="invalid CO3D focal_length"):
        loader.intrinsics_from_co3d(
            {
                "intrinsics_format": "ndc_isotropic",
                "focal_length": [float("nan"), 1],
                "principal_point": [0, 0],
            },
            [6, 8],
        )
