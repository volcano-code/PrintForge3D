"""Prepare a frozen CO3Dv2 object job without importing model dependencies.

Original RGB, soft masks, metadata and the dataset license retain their bytes.
Only the fixed binary mask and pixel intrinsics are derived. Source SfM R/T,
depth and point clouds are never fields of the object job or model inputs.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import stat
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

_MAX_DOWNLOAD_BYTES = 512 * 1024**2
_MAX_METADATA_BYTES = 16 * 1024**2
_MAX_PIXELS = 16_000_000


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(value):
    return hashlib.sha256(value).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(raw, *, source_constants=None):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        _require(source_constants is not None, "nonfinite JSON constant in frozen protocol")
        source_constants.append(value)
        # CO3D ships an unknown sequence quality as NaN. Keep its original
        # compressed bytes, use null only in derived JSON, and never rank by it.
        return None

    return json.loads(raw, object_pairs_hook=unique, parse_constant=constant)


def _write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _positive_int(value, name, maximum):
    _require(type(value) is int and 0 < value <= maximum, f"invalid {name}")
    return value


def _digest(value):
    _require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
        "expected a lowercase SHA256 digest",
    )
    return value


def _safe_name(name):
    _require(
        isinstance(name, str) and name and "\\" not in name and "\x00" not in name,
        "unsafe ZIP member path",
    )
    path = PurePosixPath(name)
    _require(
        not path.is_absolute()
        and path.as_posix() == name
        and all(part not in {".", ".."} and ":" not in part for part in path.parts),
        "unsafe or noncanonical ZIP member path",
    )
    return name


def _source_url(url):
    parsed = urllib.parse.urlsplit(url)
    _require(
        parsed.scheme == "https"
        and parsed.netloc == "dl.fbaipublicfiles.com"
        and not parsed.query
        and not parsed.fragment,
        "CO3D archives must use the official HTTPS data host",
    )


class _OfficialRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        _source_url(newurl)
        return super().redirect_request(request, fp, code, message, headers, newurl)


def _archive(spec, cache, *, download):
    name = _safe_name(spec["file"])
    _require("/" not in name and name.endswith(".zip"), "archive name must be a ZIP basename")
    size = _positive_int(spec["size_bytes"], "archive byte limit", _MAX_DOWNLOAD_BYTES)
    expected = _digest(spec["sha256"])
    _source_url(spec["url"])
    _require(
        PurePosixPath(urllib.parse.urlsplit(spec["url"]).path).name == name,
        "archive URL and filename disagree",
    )
    path = cache / name
    _require(not path.is_symlink(), "cached archive must not be a symlink")
    if path.exists():
        _require(
            path.is_file() and path.stat().st_size == size and _file_hash(path) == expected,
            f"cached archive size/SHA256 mismatch: {name}",
        )
        return path
    _require(download, f"archive is missing in offline cache: {name}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=".co3d-download-", dir=cache)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as target:
            opener = urllib.request.build_opener(_OfficialRedirect)
            with opener.open(spec["url"], timeout=60) as response:
                _source_url(response.url)
                declared = response.headers.get("Content-Length")
                _require(
                    declared is None or int(declared) == size,
                    "download Content-Length differs from frozen bytes",
                )
                count, digest = 0, hashlib.sha256()
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    _require(count <= size, "download exceeds frozen byte budget")
                    digest.update(chunk)
                    target.write(chunk)
            _require(
                count == size and digest.hexdigest() == expected,
                "downloaded archive size/SHA256 mismatch",
            )
        # Publish without replacing an existing cache entry, including a link.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _inventory(archives, dataset):
    limit = _positive_int(dataset["max_uncompressed_bytes"], "uncompressed budget", 512 * 1024**2)
    member_limit = _positive_int(dataset["max_member_bytes"], "member budget", 32 * 1024**2)
    entry_limit = _positive_int(dataset["max_archive_members"], "ZIP entry budget", 10_000)
    members, directories, total, count = {}, set(), 0, 0
    for archive in archives:
        local = set()
        for info in archive.infolist():
            count += 1
            _require(count <= entry_limit, "ZIP entry count exceeds frozen budget")
            _require(info.orig_filename == info.filename, "ZIP member has a truncated unsafe name")
            name = _safe_name(info.filename[:-1] if info.is_dir() else info.filename)
            _require(name not in local, "duplicate ZIP member within an archive")
            local.add(name)
            kind = stat.S_IFMT(info.external_attr >> 16)
            expected_kind = stat.S_IFDIR if info.is_dir() else stat.S_IFREG
            _require(kind in (0, expected_kind), "ZIP symlink or special member is forbidden")
            _require(not info.flag_bits & 1, "encrypted ZIP member is forbidden")
            _require(
                info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                "unsupported ZIP compression",
            )
            _require(0 <= info.file_size <= member_limit, "ZIP member exceeds frozen byte budget")
            total += info.file_size
            _require(total <= limit, "ZIP expansion exceeds frozen byte budget")
            if info.is_dir():
                _require(
                    info.file_size == 0 and name not in members,
                    "invalid ZIP directory or file/directory collision",
                )
                directories.add(name)
            else:
                _require(
                    name not in members and name not in directories,
                    "duplicate ZIP payload or file/directory collision",
                )
                members[name] = (archive, info)
    # Parent directory headers can occur in both official archives; payloads
    # cannot. No archive-controlled path is ever extracted directly to disk.
    for name in members:
        _require(
            not any(parent.as_posix() in members for parent in PurePosixPath(name).parents),
            "ZIP payload shadows another member's parent directory",
        )
    return members, {
        "archive_entries": count,
        "payload_members": len(members),
        "declared_expanded_bytes": total,
        "unselected_payloads_extracted": False,
    }


def _member(members, name):
    _safe_name(name)
    _require(name in members, f"required source member missing: {name}")
    archive, info = members[name]
    raw = archive.read(info)  # zipfile checks CRC on the complete selected member.
    _require(len(raw) == info.file_size, "ZIP member length mismatch")
    return raw


def _unpack_metadata(raw):
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        expanded = stream.read(_MAX_METADATA_BYTES + 1)
    _require(len(expanded) <= _MAX_METADATA_BYTES, "gzip metadata exceeds expansion budget")
    return expanded


def intrinsics_from_co3d(viewpoint, image_size):
    """Convert the declared isotropic PyTorch3D NDC K to original pixel K.

    CO3D data_types.ViewpointAnnotation defines NDC on the shorter image side.
    PyTorch3D renderer/camera_conversions.py uses f_px=f_ndc*s and
    c_px=(W,H)/2-p_ndc*s, s=min(W,H)/2. No poses or depths are involved.
    """
    _require(
        isinstance(image_size, list) and len(image_size) == 2,
        "CO3D image.size must be [height, width]",
    )
    height, width = image_size
    _positive_int(height, "image height", _MAX_PIXELS)
    _positive_int(width, "image width", _MAX_PIXELS)
    _require(width * height <= _MAX_PIXELS, "source image exceeds pixel budget")
    _require(
        isinstance(viewpoint, dict) and viewpoint.get("intrinsics_format") == "ndc_isotropic",
        "this frozen object loader requires explicit ndc_isotropic intrinsics",
    )
    vectors = []
    for key in ("focal_length", "principal_point"):
        values = viewpoint.get(key)
        _require(
            isinstance(values, list)
            and len(values) == 2
            and all(type(x) in (int, float) and math.isfinite(x) for x in values),
            f"invalid CO3D {key}",
        )
        vectors.append(values)
    focal, principal = vectors
    _require(all(x > 0 for x in focal), "CO3D focal lengths must be positive")
    scale = min(width, height) / 2.0
    return {
        "fx": focal[0] * scale,
        "fy": focal[1] * scale,
        "cx": width / 2.0 - principal[0] * scale,
        "cy": height / 2.0 - principal[1] * scale,
        "width": width,
        "height": height,
        "model": "PINHOLE",
        "distortion": [],
    }


def _select(frames, sequences, sets, dataset, members):
    selection = dataset["selection"]
    _require(
        isinstance(frames, list) and isinstance(sequences, list),
        "source annotations must contain lists",
    )
    _require(isinstance(sets, dict) and selection["split"] in sets, "frozen source split missing")
    by_key = {}
    for frame in frames:
        number, sequence = frame["frame_number"], frame["sequence_name"]
        _require(
            type(number) is int and number >= 0 and isinstance(sequence, str),
            "invalid source frame identity",
        )
        key = (sequence, number)
        _require(key not in by_key, "duplicate source sequence/frame identity")
        by_key[key] = frame
    listed = set()
    for entry in sets[selection["split"]]:
        _require(isinstance(entry, list) and len(entry) == 3, "invalid source split row")
        key = (entry[0], entry[1])
        _require(key in by_key and key not in listed, "missing or duplicate source split identity")
        _require(
            entry[2] == by_key[key]["image"]["path"], "split image path and annotation disagree"
        )
        listed.add(key)
    eligible, excluded = {}, []
    for key, frame in by_key.items():
        reasons = []
        kind = frame.get("meta", {}).get("frame_type")
        if key not in listed:
            reasons.append("not_in_official_source_split")
        if kind != selection["frame_type"]:
            reasons.append("source_frame_type_unavailable_for_this_split")
        if "unseen" in str(kind):
            reasons.append("hidden_source_annotation")
        mask = frame.get("mask")
        if not isinstance(mask, dict) or mask.get("mass") == 1_000_000:
            reasons.append("source_mask_unavailable_or_placeholder")
        if frame.get("image", {}).get("path") not in members or (
            not isinstance(mask, dict) or mask.get("path") not in members
        ):
            reasons.append("source_image_or_mask_member_missing")
        if reasons:
            excluded.append(
                {
                    "sequence_name": key[0],
                    "frame_number": key[1],
                    "reasons": reasons,
                    "quality_based_rejection": False,
                }
            )
        else:
            intrinsics_from_co3d(frame["viewpoint"], frame["image"]["size"])
            eligible.setdefault(key[0], []).append(frame)
    count = _positive_int(selection["model_count"], "model view count", 12)
    _require(
        selection["reserved_count"] == count, "interleaved reserved count must equal model count"
    )
    candidates = sorted(name for name, values in eligible.items() if len(values) >= 2 * count)
    _require(
        candidates and candidates[0] == dataset["sequence_name"],
        "frozen sequence is not the first metadata-available sequence",
    )
    sequence = dataset["sequence_name"]
    sequence_rows = [row for row in sequences if row["sequence_name"] == sequence]
    _require(
        len(sequence_rows) == 1 and sequence_rows[0]["category"] == dataset["category"],
        "sequence/category metadata mismatch",
    )
    ordered = sorted(eligible[sequence], key=lambda row: row["frame_number"])
    numbers = [row["frame_number"] for row in ordered]
    _require(
        numbers == selection["eligible_frame_numbers"],
        "source availability differs from frozen eligible_frame_numbers",
    )
    model_indices = [i * len(ordered) // count for i in range(count)]
    reserved_indices = [(2 * i + 1) * len(ordered) // (2 * count) for i in range(count)]
    model = [ordered[i] for i in model_indices]
    reserved = [ordered[i] for i in reserved_indices]
    for key, rows in (("model_frame_numbers", model), ("reserved_frame_numbers", reserved)):
        _require(
            [row["frame_number"] for row in rows] == selection[key],
            f"frozen {key} differs from the index selection rule",
        )
    _require(
        not set(model_indices) & set(reserved_indices), "model and reserved selections overlap"
    )
    if "hidden_annotations_excluded" in selection:
        actual = sum("hidden_source_annotation" in item["reasons"] for item in excluded)
        _require(
            actual == selection["hidden_annotations_excluded"], "hidden annotation count changed"
        )
    return (
        model,
        reserved,
        {
            "sequence_name": sequence,
            "source_annotation_count": len(frames),
            "eligible_frame_numbers": numbers,
            "eligible_count": len(numbers),
            "model_indices": model_indices,
            "reserved_indices": reserved_indices,
            "excluded_source_frames": excluded,
            "selection_uses_model_outputs": False,
            "selection_uses_quality_scores": False,
            "sequence_viewpoint_quality_score": sequence_rows[0].get("viewpoint_quality_score"),
            "source_split": selection["split"],
            "source_frame_type": selection["frame_type"],
        },
    )


def _copy(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"sha256": _sha256(raw), "size_bytes": len(raw)}


def _decode_image(raw, expected_size, *, mask):
    from PIL import Image

    image = Image.open(io.BytesIO(raw))
    _require(
        image.size == (expected_size[1], expected_size[0]),
        "source pixels do not match annotation dimensions",
    )
    _require(
        getattr(image, "n_frames", 1) == 1 and image.getexif().get(274, 1) == 1,
        "source image orientation/animation is unsupported",
    )
    _require(not mask or image.mode == "L", "source soft mask must be 8-bit grayscale")
    image.load()
    return image


def _view_metadata(frame):
    return {
        "sequence_name": frame["sequence_name"],
        "frame_number": frame["frame_number"],
        "source_image": frame["image"]["path"],
        "source_mask": frame["mask"]["path"],
        "source_size_hw": frame["image"]["size"],
        "source_intrinsics": {
            key: frame["viewpoint"][key]
            for key in (
                "intrinsics_format",
                "focal_length",
                "principal_point",
            )
        },
        "pixel_intrinsics": intrinsics_from_co3d(frame["viewpoint"], frame["image"]["size"]),
    }


def prepare_co3d_object(protocol_path, cache_dir, output_dir, *, download=True):
    """Validate frozen sources, copy selected pixels, then publish one new job."""
    from PIL import __version__ as pillow_version

    from printforge.object_pipeline.contracts import load_object_job

    protocol_path, cache, output = map(Path, (protocol_path, cache_dir, output_dir))
    raw_protocol = protocol_path.read_bytes()
    protocol = _json(raw_protocol)
    _require(
        protocol["schema_version"] == "printforge-object-study-v1", "unsupported study protocol"
    )
    dataset = protocol["dataset"]
    _require(
        dataset["name"] == "co3d_v2" and protocol["job"]["mode"] == "rgb_only",
        "CO3D preparation requires a declared rgb_only object study",
    )
    _require(
        dataset.get("physical_scale_available") is False,
        "CO3D SfM data cannot certify physical scale",
    )
    _require(
        type(dataset["mask_threshold"]) is int and dataset["mask_threshold"] == 128,
        "the frozen mask threshold must be 128",
    )
    _require(not output.exists() and not output.is_symlink(), "use a new output directory")
    _require(not cache.is_symlink(), "cache must not be a symlink")
    cache.mkdir(parents=True, exist_ok=True)
    specs = dataset["archives"]
    _require(isinstance(specs, list) and 1 <= len(specs) <= 8, "invalid archive inventory")
    _require(len({spec["file"] for spec in specs}) == len(specs), "duplicate archive filename")
    _require(
        sum(spec["size_bytes"] for spec in specs) <= _MAX_DOWNLOAD_BYTES,
        "archive downloads exceed total byte budget",
    )
    paths = [_archive(spec, cache, download=download) for spec in specs]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".co3d-object-", dir=output.parent))
    try:
        with ExitStack() as stack:
            archives = [stack.enter_context(zipfile.ZipFile(path)) for path in paths]
            members, inventory = _inventory(archives, dataset)
            raw_metadata, metadata_records = {}, {}
            for role in ("frame_annotations", "sequence_annotations", "set_list", "license"):
                spec = dataset["metadata"][role]
                raw = _member(members, spec["path"])
                _require(_sha256(raw) == _digest(spec["sha256"]), f"{role} SHA256 mismatch")
                raw_metadata[role] = raw
                local = "source_metadata/" + PurePosixPath(spec["path"]).name
                metadata_records[role] = {
                    "source_path": spec["path"],
                    "path": local,
                    **_copy(temporary / local, raw),
                }
            _require(
                raw_metadata["license"]
                .decode("utf-8")
                .startswith("Attribution-NonCommercial 4.0 International"),
                "unexpected dataset license",
            )
            constants = []
            frames = _json(
                _unpack_metadata(raw_metadata["frame_annotations"]), source_constants=constants
            )
            sequences = _json(
                _unpack_metadata(raw_metadata["sequence_annotations"]), source_constants=constants
            )
            sets = _json(raw_metadata["set_list"])
            model, reserved, selection = _select(frames, sequences, sets, dataset, members)
            views, model_records = [], []
            for index, frame in enumerate(model):
                image_bytes = _member(members, frame["image"]["path"])
                mask_bytes = _member(members, frame["mask"]["path"])
                size = frame["image"]["size"]
                with _decode_image(image_bytes, size, mask=False):
                    pass
                suffix = PurePosixPath(frame["image"]["path"]).suffix.lower()
                _require(suffix in (".jpg", ".jpeg", ".png"), "unsupported source RGB extension")
                image_name, soft_name = (
                    f"images/view_{index:02d}{suffix}",
                    f"soft_masks/view_{index:02d}.png",
                )
                binary_name = f"masks/view_{index:02d}.png"
                image_record = {"path": image_name, **_copy(temporary / image_name, image_bytes)}
                soft_record = {"path": soft_name, **_copy(temporary / soft_name, mask_bytes)}
                (temporary / "masks").mkdir(exist_ok=True)
                with _decode_image(mask_bytes, size, mask=True) as soft:
                    binary = soft.point([0] * 128 + [255] * 128)
                    foreground = binary.histogram()[255]
                    _require(
                        foreground > 0, "frozen selected mask has no foreground after threshold"
                    )
                    binary.save(
                        temporary / binary_name, format="PNG", optimize=False, compress_level=9
                    )
                    binary.close()
                binary_path = temporary / binary_name
                binary_record = {
                    "path": binary_name,
                    "sha256": _file_hash(binary_path),
                    "size_bytes": binary_path.stat().st_size,
                    "threshold_inclusive": 128,
                    "foreground_pixels": foreground,
                }
                image_id = f"co3d-{frame['sequence_name']}-{frame['frame_number']}"
                metadata = _view_metadata(frame)
                views.append(
                    {
                        "image_id": image_id,
                        "image": image_name,
                        "mask": binary_name,
                        "intrinsics": metadata["pixel_intrinsics"],
                    }
                )
                model_records.append(
                    {
                        **metadata,
                        "image_id": image_id,
                        "image": image_record,
                        "source_soft_mask": soft_record,
                        "binary_mask": binary_record,
                    }
                )
        # Recheck inputs after processing and before publishing the immutable job.
        _require(protocol_path.read_bytes() == raw_protocol, "protocol changed during preparation")
        for spec, path in zip(specs, paths, strict=True):
            _require(
                path.stat().st_size == spec["size_bytes"] and _file_hash(path) == spec["sha256"],
                "source archive changed during preparation",
            )
        document = {"schema_version": "printforge-object-job-v1", **protocol["job"], "views": views}
        _write_json(temporary / "job.json", document)
        job = load_object_job(temporary / "job.json")
        provenance = {
            "schema_version": "printforge-co3d-object-inputs-v1",
            "status": "prepared",
            "study_id": protocol["study_id"],
            "protocol_sha256": _sha256(raw_protocol),
            "source_repository": dataset.get("source_repository"),
            "source_commit": dataset["source_commit"],
            "archives": specs,
            "archive_integrity": {
                **inventory,
                "all_archive_size_sha256_verified": True,
                "selected_member_crc_verified": True,
                "unselected_member_crc_recomputed": False,
            },
            "source_metadata": metadata_records,
            "selection": selection,
            "source_nonfinite_constants_as_unknown": dict(Counter(constants)),
            "model_views": model_records,
            "reserved_views": [
                {**_view_metadata(row), "pixels_extracted": False, "used_for_model": False}
                for row in reserved
            ],
            "job_sha256": _file_hash(temporary / "job.json"),
            "job_fingerprint": job.fingerprint,
            "calibration": {
                "source": "CO3D estimated SfM annotation; conditioning prior",
                "input_grid": "original decoded RGB; no resize/crop/orientation changes",
                "formula": "s=min(W,H)/2; fx,fy=f_ndc*s; cx,cy=(W,H)/2-p_ndc*s",
                "reference": "https://github.com/facebookresearch/pytorch3d/blob/main/"
                "pytorch3d/renderer/camera_conversions.py",
                "independently_measured_intrinsics": False,
            },
            "source_masks_used_for": (
                "post-inference fusion support only; not ground-truth geometry"
            ),
            "model_input_modalities": ["rgb", "intrinsics"],
            "reference_R_T_supplied_to_model": False,
            "reference_depth_supplied_to_model": False,
            "reference_pointcloud_supplied_to_model": False,
            "metric_baseline_supplied": False,
            "foundation_model_inference_executed": False,
            "physical_scale_verified": False,
            "whole_object_surface_coverage_verified": False,
            "printability_verified": False,
            "held_out_geometry_evaluation_performed": False,
            "training_overlap": "unknown",
            "license": "CC-BY-NC-4.0; exact source LICENSE retained",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline", action="store_true", help="require verified cached ZIP files")
    args = parser.parse_args()
    try:
        result = prepare_co3d_object(
            args.protocol, args.cache, args.output, download=not args.offline
        )
    except (ValueError, OSError, KeyError, TypeError, zipfile.BadZipFile) as error:
        parser.exit(2, f"co3d-object: error: {error}\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "job": str(args.output / "job.json"),
                "provenance": str(args.output / "input_provenance.json"),
                "model_views": len(result["model_views"]),
                "reserved_metadata_views": len(result["reserved_views"]),
                "protocol_sha256": result["protocol_sha256"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
