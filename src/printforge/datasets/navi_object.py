"""Prepare a byte-pinned NAVI scene from a bounded official archive prefix.

RGB/K/binary masks form the object job. Scan-derived depth and poses are retained
separately for evaluation; they are never fields of the model job. A prefix hash
does not verify the unread gzip trailer or the complete source archive's MD5.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

import numpy as np

_MAX_PREFIX_BYTES = 128 * 1024**2
_MAX_EXPANDED_BYTES = 128 * 1024**2
_MAX_MEMBER_BYTES = 16 * 1024**2
_MAX_PIXELS = 16_000_000


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    _require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
        "expected lowercase SHA256",
    )
    return value


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def finite(value):
        raise ValueError(f"nonfinite JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite)


def _write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _positive_int(value, name, maximum):
    _require(type(value) is int and 0 < value <= maximum, f"invalid {name}")
    return value


def _safe_name(name):
    _require(
        isinstance(name, str) and name and "\\" not in name and "\x00" not in name,
        "unsafe TAR member name",
    )
    path = PurePosixPath(name)
    _require(
        not path.is_absolute()
        and path.as_posix() == name
        and all(part not in {".", ".."} and ":" not in part for part in path.parts),
        "unsafe or noncanonical TAR member name",
    )
    return name


def _source_url(url, generation):
    parsed = urllib.parse.urlsplit(url)
    _require(
        isinstance(generation, str) and re.fullmatch(r"[0-9]{1,20}", generation),
        "invalid GCS generation",
    )
    _require(
        parsed.scheme == "https"
        and parsed.netloc == "storage.googleapis.com"
        and urllib.parse.unquote(parsed.path)
        == "/download/storage/v1/b/gresearch/o/navi-dataset/navi_v1.0.tar.gz"
        and not parsed.fragment
        and urllib.parse.parse_qs(parsed.query, strict_parsing=True)
        == {"generation": [generation], "alt": ["media"]},
        "NAVI source must use its official generation-pinned HTTPS object",
    )


class _OfficialRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, generation):
        super().__init__()
        self.generation = generation

    def redirect_request(self, request, fp, code, message, headers, newurl):
        _source_url(newurl, self.generation)
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _prefix(spec, cache, *, download):
    name = _safe_name(spec["file"])
    _require("/" not in name, "prefix cache filename must be a basename")
    size = _positive_int(spec["size_bytes"], "prefix byte count", _MAX_PREFIX_BYTES)
    total = _positive_int(spec["archive_size_bytes"], "archive size", 64 * 1024**3)
    _require(size < total, "expected a bounded prefix of a larger source archive")
    expected = _digest(spec["sha256"])
    _source_url(spec["url"], spec["generation"])
    path = cache / name
    _require(not path.is_symlink(), "cached prefix must not be a symlink")
    if path.exists():
        _require(path.is_file() and path.stat().st_size == size, "cached prefix size mismatch")
        raw = path.read_bytes()
        _require(_sha256(raw) == expected, "cached prefix SHA256 mismatch")
        return raw
    _require(download, "prefix is missing in offline cache")
    request = urllib.request.Request(spec["url"], headers={"Range": f"bytes=0-{size - 1}"})
    opener = urllib.request.build_opener(_OfficialRedirect(spec["generation"]))
    with opener.open(request, timeout=60) as response:
        _source_url(response.url, spec["generation"])
        _require(response.status == 206, "server must honor the bounded byte range")
        _require(
            response.headers.get("Content-Range") == f"bytes 0-{size - 1}/{total}",
            "source Content-Range differs from frozen prefix",
        )
        _require(
            response.headers.get("x-goog-generation") == spec["generation"],
            "source generation differs from frozen prefix",
        )
        declared = response.headers.get("Content-Length")
        _require(declared is not None and int(declared) == size, "prefix Content-Length mismatch")
        raw = response.read(size + 1)
    _require(
        len(raw) == size and _sha256(raw) == expected, "downloaded prefix size/SHA256 mismatch"
    )
    descriptor, temporary_name = tempfile.mkstemp(prefix=".navi-prefix-", dir=cache)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return raw


def _scene_members(raw, dataset):
    base = dataset["scene_prefix"]
    _require(isinstance(base, str) and base.endswith("/"), "scene prefix needs a slash")
    _safe_name(base[:-1])
    _require(
        base == f"navi_v1.0/{dataset['object_id']}/{dataset['scene_name']}/",
        "scene prefix and declared identity disagree",
    )
    stop = _safe_name(dataset["stop_at_member"])
    _require(not stop.startswith(base), "stop member must follow the selected scene")
    member_limit = _positive_int(dataset["max_member_bytes"], "member budget", _MAX_MEMBER_BYTES)
    expanded_limit = _positive_int(
        dataset["max_uncompressed_bytes"], "expansion budget", _MAX_EXPANDED_BYTES
    )
    count_limit = _positive_int(dataset["max_archive_members"], "TAR entry budget", 10_000)
    specs = dataset["scene_members"]
    _require(isinstance(specs, list) and 1 <= len(specs) <= count_limit, "invalid scene inventory")
    expected = {}
    for spec in specs:
        name = _safe_name(spec["path"])
        _require(
            name.startswith(base) and name not in expected, "duplicate or foreign scene member"
        )
        _positive_int(spec["size_bytes"], "member size", member_limit)
        _digest(spec["sha256"])
        expected[name] = spec
    _require(
        sum(spec["size_bytes"] for spec in specs) <= expanded_limit,
        "declared scene expansion exceeds budget",
    )
    seen, found, total, count, stopped = set(), {}, 0, 0, False
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r|gz") as archive:
            for member in archive:
                count += 1
                _require(count <= count_limit, "TAR entry count exceeds budget")
                name = _safe_name(member.name)
                _require(name not in seen, "duplicate TAR member")
                seen.add(name)
                _require(
                    member.type in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE)
                    and not member.pax_headers,
                    "TAR links, sparse, PAX and special entries are forbidden",
                )
                _require(0 <= member.size <= member_limit, "TAR member exceeds byte budget")
                total += member.size
                _require(total <= expanded_limit, "TAR expansion exceeds byte budget")
                if name == stop:
                    _require(member.isdir() and member.size == 0, "scene stop must be a directory")
                    stopped = True
                    break
                if member.isdir():
                    _require(member.size == 0, "nonempty TAR directory")
                    continue
                _require(name in expected, "unexpected file before the frozen scene stop")
                spec = expected[name]
                _require(member.size == spec["size_bytes"], "TAR member size mismatch")
                stream = archive.extractfile(member)
                _require(stream is not None, "unreadable TAR member")
                value = stream.read(member_limit + 1)
                _require(
                    len(value) == spec["size_bytes"] and _sha256(value) == spec["sha256"],
                    "TAR member size/SHA256 mismatch",
                )
                found[name[len(base) :]] = value
    except (tarfile.TarError, EOFError) as error:
        raise ValueError("bounded prefix does not contain the complete frozen scene") from error
    _require(stopped and len(found) == len(expected), "incomplete frozen scene or stop marker")
    _require(
        not any(
            parent.as_posix() in found for name in found for parent in PurePosixPath(name).parents
        ),
        "TAR file shadows another member's parent directory",
    )
    return found, {
        "parsed_tar_entries": count,
        "selected_scene_members": len(found),
        "selected_scene_bytes": sum(map(len, found.values())),
        "stop_member_observed": stop,
        "prefix_size_sha256_verified": True,
        "all_selected_scene_member_sha256_verified": True,
        "whole_source_archive_downloaded": False,
        "whole_source_gzip_crc_or_md5_verified": False,
        "unread_archive_members_verified": False,
    }


def _numbers(values, count, label):
    _require(
        isinstance(values, list)
        and len(values) == count
        and all(type(value) in (int, float) and math.isfinite(value) for value in values),
        f"invalid {label}",
    )
    return np.asarray(values, dtype=np.float64)


def navi_intrinsics(annotation):
    """Use the exact original-grid focal length and integer centre from NAVI."""
    shape = annotation["image_size"]
    _require(isinstance(shape, list) and len(shape) == 2, "image_size must be [height, width]")
    height, width = [_positive_int(n, "image dimension", _MAX_PIXELS) for n in shape]
    _require(height * width <= _MAX_PIXELS, "NAVI image exceeds pixel budget")
    focal = annotation["camera"]["focal_length"]
    _require(
        type(focal) in (int, float) and math.isfinite(focal) and focal > 0, "invalid focal length"
    )
    return {
        "fx": float(focal),
        "fy": float(focal),
        "cx": width // 2,
        "cy": height // 2,
        "width": width,
        "height": height,
        "model": "PINHOLE",
        "distortion": [],
    }


def camera_from_object_mm(annotation):
    """NAVI's translation @ rotation, quaternion ordered [w,x,y,z], in mm."""
    q = _numbers(annotation["camera"]["q"], 4, "quaternion")
    translation = _numbers(annotation["camera"]["t"], 3, "translation")
    norm = float(q @ q)
    _require(abs(norm - 1) < 1e-3, "NAVI quaternion is not unit length")
    w, x, y, z = q
    s = 2.0 / norm
    result = np.eye(4)
    result[:3, :3] = [
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ]
    result[:3, 3] = translation
    return result


def decode_navi_depth_mm(encoded):
    """Reproduce the official float32 inverse-depth decode, without metre fitting."""
    encoded = np.asarray(encoded)
    _require(encoded.dtype == np.uint16 and encoded.ndim == 2, "depth must be a uint16 image")
    disparity = encoded.astype(np.float32) / (65535 * 10.0)
    disparity[disparity == 0] = np.inf
    return 1 / disparity


def _copy(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"sha256": _sha256(raw), "size_bytes": len(raw)}


def _annotation_rows(raw, dataset):
    rows = _json(raw)
    _require(isinstance(rows, list) and 8 <= len(rows) <= 500, "invalid annotation list")
    by_name = {}
    for row in rows:
        name = _safe_name(row["filename"])
        _require("/" not in name and name.endswith(".jpg"), "NAVI filename must be a JPEG basename")
        _require(name not in by_name, "duplicate NAVI annotation filename")
        _require(
            row["object_id"] == dataset["object_id"] and row["scene_name"] == dataset["scene_name"],
            "annotation object/scene identity mismatch",
        )
        navi_intrinsics(row)
        camera_from_object_mm(row)
        _require(row.get("split") in ("train", "val"), "unknown NAVI source split")
        _require(type(row.get("occluded")) is bool, "invalid source occlusion label")
        by_name[name] = row
    names = sorted(by_name)
    selection = dataset["selection"]
    _require(names == selection["eligible_filenames"], "eligible annotation identities changed")
    chosen = [names[round(index * (len(names) - 1) / 7)] for index in range(8)]
    _require(chosen == selection["model_filenames"], "fixed evenly indexed view selection changed")
    return [by_name[name] for name in chosen], names


def _decode_view(members, row):
    from PIL import Image, ImageOps

    name, shape = row["filename"], tuple(row["image_size"])
    stem = name.removesuffix(".jpg")
    raw_image, raw_mask, raw_depth = [
        members[f"{folder}/{stem}.{extension}"]
        for folder, extension in (("images", "jpg"), ("masks", "png"), ("depth", "png"))
    ]
    with Image.open(io.BytesIO(raw_image)) as image:
        _require(
            image.getexif().get(274, 1) == 1, "non-upright EXIF requires a separately bound RGB"
        )
        _require(
            image.mode == "RGB" and getattr(image, "n_frames", 1) == 1, "unsupported RGB image"
        )
        with ImageOps.exif_transpose(image) as upright:
            _require(upright.size == shape[::-1], "RGB and annotation dimensions disagree")
            upright.load()
    with Image.open(io.BytesIO(raw_mask)) as image:
        _require(image.size == shape[::-1] and image.mode in ("P", "L"), "invalid source mask grid")
        source_mask = np.asarray(image)
        _require(
            np.all((source_mask == 0) | (source_mask == 1)), "NAVI mask must contain labels 0/1"
        )
        binary = (source_mask != 0).astype(np.uint8) * 255
    with Image.open(io.BytesIO(raw_depth)) as image:
        _require(image.size == shape[::-1], "reference depth and RGB dimensions disagree")
        encoded = np.asarray(image)
        depth = decode_navi_depth_mm(encoded)
    _require(np.array_equal(encoded > 0, binary > 0), "source mask and scan-depth support disagree")
    _require(np.count_nonzero(binary) > 0, "selected source has empty foreground")
    _require(np.all(np.isfinite(depth)) and np.all(depth >= 0), "invalid decoded reference depth")
    return (
        raw_image,
        raw_mask,
        raw_depth,
        binary,
        {
            "foreground_pixels": int(np.count_nonzero(binary)),
            "reference_depth_min_mm": float(depth[depth > 0].min()),
            "reference_depth_max_mm": float(depth.max()),
            "source_mask_depth_support_equal": True,
            "exif_operation_changed_pixels": False,
        },
    )


def prepare_navi_object(protocol_path, cache_dir, output_dir, *, download=True):
    """Create one new RGB/K object job and separate byte-bound scan references."""
    from PIL import Image
    from PIL import __version__ as pillow_version

    from printforge.object_pipeline.contracts import load_object_job

    protocol_path, cache, output = map(Path, (protocol_path, cache_dir, output_dir))
    raw_protocol = protocol_path.read_bytes()
    protocol = _json(raw_protocol)
    _require(
        protocol["schema_version"] == "printforge-navi-object-study-v1", "unsupported protocol"
    )
    dataset = protocol["dataset"]
    _require(dataset["name"] == "navi_v1.0", "unsupported NAVI release")
    _require(protocol["job"]["mode"] == "rgb_only", "NAVI model job must be rgb_only")
    _require(
        set(protocol["job"]) == {"job_id", "object_id", "mode"},
        "NAVI job metadata must not contain undeclared model inputs",
    )
    _require(dataset["mask_rule"] == "palette_index_nonzero_to_255", "mask rule changed")
    _require(
        dataset["depth_native_units"] == "millimetres"
        and type(dataset["meters_per_native_unit"]) in (int, float)
        and dataset["meters_per_native_unit"] == 0.001
        and dataset["physical_scale_certified"] is False,
        "NAVI reference units or certification boundary changed",
    )
    _require(dataset["data_license"]["name"] == "CC-BY", "expected separate data attribution")
    _require(
        dataset["unit_evidence"]["conversion_declared_by_dataset"] is True,
        "dataset-declared unit evidence is required",
    )
    _digest(dataset["unit_evidence"]["sha256"])
    _require(not output.exists() and not output.is_symlink(), "use a new output directory")
    _require(not cache.is_symlink(), "cache must not be a symlink")
    cache.mkdir(parents=True, exist_ok=True)
    raw_prefix = _prefix(dataset["prefix"], cache, download=download)
    members, integrity = _scene_members(raw_prefix, dataset)
    rows, eligible = _annotation_rows(members["annotations.json"], dataset)
    expected_names = {"annotations.json"} | {
        f"{folder}/{name.removesuffix('.jpg')}.{extension}"
        for name in eligible
        for folder, extension in (("images", "jpg"), ("masks", "png"), ("depth", "png"))
    }
    _require(set(members) == expected_names, "unexpected RGB/mask/depth scene inventory")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".navi-object-", dir=output.parent))
    try:
        annotation_record = {
            "path": "source_metadata/annotations.json",
            **_copy(temporary / "source_metadata/annotations.json", members["annotations.json"]),
        }
        attribution = (
            b"NAVI: Category-Agnostic Image Collections with High-Quality 3D Shape and Pose "
            b"Annotations. Jampani et al., NeurIPS 2023. Google.\n"
            b"Data: CC-BY, as stated in paper Appendix A.5; version not specified there.\n"
            b"Accompanying code has a separate Apache-2.0 license.\n"
            b"https://navidataset.github.io/\n"
            b"https://navidataset.github.io/navidataset_files/navi_paper.pdf\n"
            b"Selected original RGB, palette masks, encoded depth and annotations retain bytes.\n"
            b"Binary 0/255 masks and task/reference manifests are derived by PrintForge3D.\n"
        )
        _copy(temporary / "source_metadata/DATA_ATTRIBUTION.txt", attribution)
        views, records, reference_views = [], [], []
        for index, row in enumerate(rows):
            image_raw, mask_raw, depth_raw, binary, decoded = _decode_view(members, row)
            names = {
                "image": f"images/view_{index:02d}.jpg",
                "source_mask": f"source_masks/view_{index:02d}.png",
                "depth": f"references/depth/view_{index:02d}.png",
                "mask": f"masks/view_{index:02d}.png",
            }
            saved = {}
            for role, raw in (
                ("image", image_raw),
                ("source_mask", mask_raw),
                ("depth", depth_raw),
            ):
                saved[role] = {"path": names[role], **_copy(temporary / names[role], raw)}
            target = temporary / names["mask"]
            target.parent.mkdir(exist_ok=True)
            with Image.fromarray(binary) as image:
                image.save(target, format="PNG", optimize=False, compress_level=9)
            raw = target.read_bytes()
            saved["mask"] = {"path": names["mask"], "sha256": _sha256(raw), "size_bytes": len(raw)}
            image_id = f"navi-{dataset['object_id']}-{dataset['scene_name']}-{row['filename'][:-4]}"
            intrinsics = navi_intrinsics(row)
            views.append(
                {
                    "image_id": image_id,
                    "image": names["image"],
                    "mask": names["mask"],
                    "intrinsics": intrinsics,
                }
            )
            record = {
                "image_id": image_id,
                "source_filename": row["filename"],
                "source_split": row["split"],
                "source_occluded": row["occluded"],
                "source_size_hw": row["image_size"],
                "image": saved["image"],
                "source_palette_mask": saved["source_mask"],
                "binary_mask": saved["mask"],
                "pixel_intrinsics": intrinsics,
                **decoded,
            }
            records.append(record)
            reference_views.append(
                {
                    "image_id": image_id,
                    "source_filename": row["filename"],
                    "source_split": row["split"],
                    "image_size_hw": row["image_size"],
                    "image": saved["image"],
                    "mask": saved["mask"],
                    "depth": saved["depth"],
                    "intrinsics": intrinsics,
                    "camera_from_object_native": camera_from_object_mm(row).tolist(),
                    "source_quaternion_wxyz": row["camera"]["q"],
                    "source_translation_native": row["camera"]["t"],
                    "exif_operation_changed_pixels": False,
                }
            )
        document = {"schema_version": "printforge-object-job-v1", **protocol["job"], "views": views}
        _write_json(temporary / "job.json", document)
        job = load_object_job(temporary / "job.json")
        references = {
            "schema_version": "printforge-navi-references-v1",
            "protocol_sha256": _sha256(raw_protocol),
            "object_id": dataset["object_id"],
            "scene_name": dataset["scene_name"],
            "evaluation_only": True,
            "reference_kind": "structured_light_scan_with_manual_2d3d_alignment",
            "native_metric_reference_available": True,
            "physical_scale_certified": False,
            "complete_reference_mesh_retained": False,
            "unit_evidence": dataset["unit_evidence"],
            "depth_encoding": {
                "storage_dtype": "uint16",
                "inverse_depth_scale_factor": 10,
                "max_uint16": 65535,
                "native_units": "millimetres",
                "meters_per_native_unit": 0.001,
                "zero_is_invalid": True,
                "formula": "float32(encoded)/655350; zero->inf; depth_mm=1/disparity",
                "depth_quantity": "camera_z",
            },
            "annotation_source": annotation_record,
            "views": reference_views,
            "limitations": [
                "Depth derives from scanned geometry and manual alignment; errors remain.",
                "Reference surface, poses and calibration retain measurement/alignment error.",
                "Masks derive from the reference; an ROI condition uses that label information.",
                "Native reference units do not certify physical dimensions of a new deployment.",
            ],
        }
        _write_json(temporary / "references.json", references)
        _require(protocol_path.read_bytes() == raw_protocol, "protocol changed during preparation")
        cached = cache / dataset["prefix"]["file"]
        _require(
            not cached.is_symlink()
            and cached.stat().st_size == len(raw_prefix)
            and _sha256(cached.read_bytes()) == dataset["prefix"]["sha256"],
            "source prefix changed during preparation",
        )
        provenance = {
            "schema_version": "printforge-navi-object-inputs-v1",
            "status": "prepared",
            "study_id": protocol["study_id"],
            "protocol_sha256": _sha256(raw_protocol),
            "source_repository": dataset["source_repository"],
            "source_commit": dataset["source_commit"],
            "prefix": dataset["prefix"],
            "prefix_integrity": integrity,
            "source_metadata": {"annotations": annotation_record},
            "selection": {
                **dataset["selection"],
                "selection_uses_model_outputs": False,
                "source_train_val_labels_retained": True,
                "new_generalization_claim": False,
            },
            "model_views": records,
            "job_sha256": _sha256((temporary / "job.json").read_bytes()),
            "job_fingerprint": job.fingerprint,
            "reference_manifest": {
                "path": "references.json",
                "sha256": _sha256((temporary / "references.json").read_bytes()),
            },
            "model_input_modalities": ["rgb", "intrinsics"],
            "reference_R_T_supplied_to_model": False,
            "reference_depth_supplied_to_model": False,
            "reference_pointcloud_supplied_to_model": False,
            "metric_baseline_supplied": False,
            "foundation_model_inference_executed": False,
            "physical_scale_verified": False,
            "whole_object_surface_coverage_verified": False,
            "printability_verified": False,
            "training_overlap": "unknown",
            "license": dataset["data_license"],
            "runtime": {"python": platform.python_version(), "pillow": pillow_version},
        }
        _write_json(temporary / "input_provenance.json", provenance)
        _require(
            not output.exists() and not output.is_symlink(), "output appeared during preparation"
        )
        temporary.rename(output)
        return provenance
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _bound_file(directory, record, *, maximum):
    """Read one declared file without following path aliases outside the result."""
    relative = _safe_name(record["path"])
    target = directory.joinpath(*PurePosixPath(relative).parts)
    _require(
        all(
            not parent.is_symlink()
            for parent in (target, *target.parents)
            if parent.is_relative_to(directory)
        ),
        "reference files must not use symlinks",
    )
    _require(target.resolve().is_relative_to(directory.resolve()), "reference path escapes result")
    size = _positive_int(record["size_bytes"], "reference file size", maximum)
    _require(target.is_file() and target.stat().st_size == size, "reference file size mismatch")
    raw = target.read_bytes()
    _require(_sha256(raw) == _digest(record["sha256"]), "reference file SHA256 mismatch")
    return raw


def load_navi_reference_views(output_dir):
    """Load verified original-grid camera-Z references in native millimetres.

    The encoded PNG, RGB and binary masks are checked against the retained
    reference manifest and object job. Camera matrices are independently
    reconstructed from the byte-bound source annotations before inversion.
    This adapter performs no model inference, scale fit or metre conversion.
    """
    from PIL import Image

    from printforge.evaluation.object_reference import ObjectReferenceView
    from printforge.foundation_models.contracts import CameraIntrinsics
    from printforge.object_pipeline.contracts import load_object_job

    directory = Path(output_dir)
    _require(directory.is_dir() and not directory.is_symlink(), "invalid NAVI result directory")
    for name in ("input_provenance.json", "references.json", "job.json"):
        path = directory / name
        _require(
            path.is_file() and not path.is_symlink() and path.stat().st_size <= 5 * 1024**2,
            "invalid NAVI result manifest",
        )
    provenance = _json((directory / "input_provenance.json").read_bytes())
    _require(
        provenance["schema_version"] == "printforge-navi-object-inputs-v1"
        and provenance["status"] == "prepared",
        "unsupported NAVI provenance",
    )
    manifest = provenance["reference_manifest"]
    _require(manifest["path"] == "references.json", "unexpected reference manifest path")
    raw_reference = (directory / "references.json").read_bytes()
    _require(
        _sha256(raw_reference) == _digest(manifest["sha256"]), "reference manifest SHA256 mismatch"
    )
    references = _json(raw_reference)
    _require(
        references["schema_version"] == "printforge-navi-references-v1"
        and references["evaluation_only"] is True
        and references["physical_scale_certified"] is False
        and references["protocol_sha256"] == provenance["protocol_sha256"],
        "unsupported reference schema, purpose or protocol identity",
    )
    encoding = references["depth_encoding"]
    _require(
        encoding["storage_dtype"] == "uint16"
        and encoding["native_units"] == "millimetres"
        and encoding["meters_per_native_unit"] == 0.001
        and encoding["inverse_depth_scale_factor"] == 10
        and encoding["max_uint16"] == 65535
        and encoding["zero_is_invalid"] is True
        and encoding["depth_quantity"] == "camera_z"
        and references["unit_evidence"]["conversion_declared_by_dataset"] is True,
        "reference depth encoding or declared units changed",
    )
    _require(
        references["annotation_source"] == provenance["source_metadata"]["annotations"],
        "source annotation identity mismatch",
    )
    annotations = _json(
        _bound_file(directory, references["annotation_source"], maximum=5 * 1024**2)
    )
    by_name = {row["filename"]: row for row in annotations}
    _require(len(by_name) == len(annotations), "duplicate source annotation identities")
    job = load_object_job(directory / "job.json")
    _require(
        job.manifest_sha256 == _digest(provenance["job_sha256"])
        and job.fingerprint == provenance["job_fingerprint"]
        and job.mode == "rgb_only"
        and job.scale is None,
        "model job identity or RGB-only contract changed",
    )
    _require(len(job.views) == len(references["views"]) == 8, "reference view count changed")
    result = []
    for view, record in zip(job.views, references["views"]):
        _require(view.image_id == record["image_id"], "reference view order or identity changed")
        _require(view.intrinsics is not None and view.mask is not None, "missing source K or mask")
        source = by_name[record["source_filename"]]
        _require(
            source["object_id"] == references["object_id"]
            and source["scene_name"] == references["scene_name"]
            and source["split"] == record["source_split"]
            and source["image_size"] == record["image_size_hw"]
            and source["camera"]["q"] == record["source_quaternion_wxyz"]
            and source["camera"]["t"] == record["source_translation_native"]
            and record["exif_operation_changed_pixels"] is False,
            "reference metadata differs from the source annotation",
        )
        source_intrinsics = navi_intrinsics(source)
        _require(
            source_intrinsics == record["intrinsics"]
            and CameraIntrinsics(**source_intrinsics) == view.intrinsics,
            "reference K differs from its original RGB job or source",
        )
        for role, input_file in (("image", view.image), ("mask", view.mask)):
            expected = record[role]
            _require(
                input_file.relative_path == expected["path"]
                and input_file.sha256 == expected["sha256"]
                and input_file.size_bytes == expected["size_bytes"],
                "reference RGB/mask does not bind the actual model job",
            )
            _bound_file(directory, expected, maximum=_MAX_MEMBER_BYTES)
        with Image.open(view.mask.path) as image:
            mask = np.asarray(image)
            _require(
                image.mode == "L" and np.all((mask == 0) | (mask == 255)),
                "reference mask is not the prepared binary mask",
            )
            valid_mask = mask != 0
        raw_depth = _bound_file(directory, record["depth"], maximum=_MAX_MEMBER_BYTES)
        with Image.open(io.BytesIO(raw_depth)) as image:
            _require(
                image.size == tuple(source["image_size"][::-1]), "reference depth grid changed"
            )
            depth = decode_navi_depth_mm(np.asarray(image))
        _require(np.array_equal(depth > 0, valid_mask), "reference depth and mask support disagree")
        camera_from_object = camera_from_object_mm(source)
        _require(
            np.array_equal(np.asarray(record["camera_from_object_native"]), camera_from_object),
            "reference pose differs from its source quaternion/translation",
        )
        result.append(
            ObjectReferenceView(
                image_id=view.image_id,
                depth=depth,
                valid_mask=valid_mask,
                intrinsics=view.intrinsics,
                source_image_sha256=view.image.sha256,
                source_mask_sha256=view.mask.sha256,
                depth_sha256=record["depth"]["sha256"],
                world_from_camera=np.linalg.inv(camera_from_object),
            )
        )
    return tuple(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        result = prepare_navi_object(
            args.protocol, args.cache, args.output, download=not args.offline
        )
    except (ValueError, OSError, KeyError, TypeError, tarfile.TarError) as error:
        parser.exit(2, f"navi-object: error: {error}\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "job": str(args.output / "job.json"),
                "references": str(args.output / "references.json"),
                "model_views": len(result["model_views"]),
                "protocol_sha256": result["protocol_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
