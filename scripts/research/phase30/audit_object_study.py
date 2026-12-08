#!/usr/bin/env python3
"""Independent CPU audit of the single frozen Phase 3.0 CO3D object case.

No PrintForge sampler, topology helper, Torch, model, or upstream preprocessing
code is imported. The independent sampling calculation is deliberately limited
to this protocol's 1284x719, known-K, 518 fixed-mapping inputs. It is not a
validator for arbitrary transforms. Poor geometry is recorded separately from
artifact/coordinate correctness.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import re
import stat
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from PIL import __version__ as pillow_version

SCHEMA = "printforge-object-study-audit-v1"
SUPPORTED_PROTOCOL_SHA256 = "17f3dccc396ed68090ded719afee6fae4f41baf58d64ae495b1a0181cd181c53"
SOURCE_WH, OUTPUT_WH = (1284, 719), (518, 294)
FRAME_NUMBERS = [1, 23, 51, 74, 102, 124, 152, 175]
_MAX_JSON = 16 * 1024**2
_MAX_NPZ = 2 * 1024**3
_STAGES = ("prediction", "fusion", "mesh", "report")
_REQUIRED = {
    "prediction": {"prediction.json", "predictions.npz"},
    "fusion": {"fusion.json", "fusion.npz"},
    "mesh": {"raw_mesh.npz", "mesh.npz", "mesh.json"},
    "report": {"report.json"},
}
_SOURCE_HASHES = {
    "mapanything/utils/image.py": (
        "594f60e7fb868b85736a3c71b16e2b2cdc0503285ccd109a35ab5ac4ad898724"
    ),
    "mapanything/utils/cropping.py": (
        "7a605054a478d7d7ddf56fa0f03344ada835309e6cb618a0abdb958e80ce12a2"
    ),
    "mapanything/utils/geometry.py": (
        "11550bd2ee6e78b6e4b05508ff188cd0af8c8f49efc825c2c119ac3a9fd826a1"
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def same(actual, expected, name):
    require(canonical(actual) == canonical(expected), f"{name} mismatch")


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def sha(value):
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        "invalid SHA-256 declaration",
    )
    return value


def root_directory(value):
    path = Path(value).absolute()
    require(not path.is_symlink() and path.is_dir(), "audit root must be a real directory")
    return path.resolve(strict=True)


def safe_file(root, name):
    require(
        isinstance(name, str) and name and "\\" not in name and "\x00" not in name,
        "unsafe relative file path",
    )
    relative = PurePosixPath(name)
    require(
        not relative.is_absolute()
        and relative.as_posix() == name
        and all(part not in {".", ".."} and ":" not in part for part in relative.parts),
        "unsafe or noncanonical relative file path",
    )
    path = root
    for part in relative.parts:
        path = path / part
        require(not path.is_symlink(), "symlinks are not accepted in audited file paths")
    resolved = path.resolve(strict=True)
    require(
        resolved.is_relative_to(root) and stat.S_ISREG(resolved.stat().st_mode),
        "audit file must be a regular file within its root",
    )
    return resolved


def read_json_bytes(raw, *, source_annotations=False):
    require(len(raw) <= _MAX_JSON, "JSON exceeds audit byte budget")

    def pairs(values):
        result = {}
        for key, value in values:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        require(source_annotations, "nonfinite JSON constant is forbidden")
        return None  # Official source quality fields may be unknown; never used here.

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def read_json(root, name):
    path = safe_file(root, name)
    require(path.stat().st_size <= _MAX_JSON, "JSON exceeds audit byte budget")
    return read_json_bytes(path.read_bytes())


def bound_file(root, record):
    require(isinstance(record, dict), "file identity must be an object")
    path = safe_file(root, record["path"])
    expected_size = integer(record["size_bytes"], "file size")
    require(path.stat().st_size == expected_size, f"file size mismatch: {record['path']}")
    require(file_digest(path) == sha(record["sha256"]), f"file SHA-256 mismatch: {record['path']}")
    return path


def image_array(path, *, source=False):
    require(path.stat().st_size <= 8 * 1024**2, "image exceeds frozen member budget")
    with Image.open(path) as opened:
        require(
            getattr(opened, "n_frames", 1) == 1 and opened.getexif().get(274, 1) == 1,
            "audit inputs require one frame and identity EXIF orientation",
        )
        require(opened.size == SOURCE_WH, "input dimensions are outside this fixed protocol")
        if source:
            with opened.convert("RGB") as rgb:
                rgb.load()
            return opened.mode
        require(opened.mode in {"1", "L"}, "mask must be a grayscale image")
        return np.array(opened)


def camera_matrix(camera):
    require(
        isinstance(camera, dict)
        and set(camera)
        == {
            "fx",
            "fy",
            "cx",
            "cy",
            "width",
            "height",
            "model",
            "distortion",
        },
        "camera must describe the complete fixed pinhole calibration",
    )
    same([camera["width"], camera["height"]], list(SOURCE_WH), "camera dimensions")
    require(
        camera["model"] == "PINHOLE" and camera["distortion"] == [],
        "fixed study requires undistorted PINHOLE priors",
    )
    values = [camera[key] for key in ("fx", "fy", "cx", "cy")]
    require(all(type(value) in (int, float) for value in values), "nonnumeric calibration")
    values = np.asarray(values, dtype=np.float64)
    require(np.isfinite(values).all() and np.all(values[:2] > 0), "invalid calibration")
    return np.array([[values[0], 0, values[2]], [0, values[1], values[3]], [0, 0, 1]])


def known_k_sampling(camera):
    """Independently derive the frozen known-K nearest axes and processed K.

    Apply the pinned mathematical half-pixel convention with explicit float32
    calibration rounding. Nearest sampling uses the integer intermediate image
    dimensions, not the nominal uniform scale used for calibration.
    """
    source = np.asarray(SOURCE_WH, dtype=np.int64)
    target = np.asarray(OUTPUT_WH, dtype=np.int64)
    scale = np.max(target / source) + 1e-8
    resized = np.floor(source * scale).astype(np.int64)
    require(tuple(resized) == (525, 294), "unexpected fixed resize dimensions")
    raw_k = camera_matrix(camera).astype(np.float32)
    scaled_k = raw_k.copy()
    scaled_k[:2, 2] += 0.5
    scaled_k[:2, :] *= scale
    scaled_k[:2, 2] -= (source * scale - resized) / 2
    scaled_k[:2, 2] -= 0.5
    centered = scaled_k.copy()
    centered[:2, 2] += 0.5
    centered[:2, 2] -= (resized - target) / 2
    centered[:2, 2] -= 0.5
    offset = np.rint(scaled_k[:2, 2] - centered[:2, 2]).astype(np.int64)
    require(tuple(offset) == (4, 0), "camera is outside the supported fixed known-K crop")
    processed_k = scaled_k.copy()
    processed_k[:2, 2] -= offset
    xs = (np.arange(target[0], dtype=np.int64) + offset[0]) * source[0] // resized[0]
    ys = (np.arange(target[1], dtype=np.int64) + offset[1]) * source[1] // resized[1]
    return xs, ys, raw_k, processed_k


def load_protocol(path):
    path = Path(path).absolute()
    require(not path.is_symlink() and path.is_file(), "protocol must be a regular file")
    raw = path.read_bytes()
    require(
        digest_bytes(raw) == SUPPORTED_PROTOCOL_SHA256,
        "unsupported protocol bytes; this auditor is limited to the frozen CO3D case",
    )
    protocol = read_json_bytes(raw)
    same(
        protocol["dataset"]["selection"]["model_frame_numbers"], FRAME_NUMBERS, "frozen frame order"
    )
    require(protocol["study_id"] == "phase30-co3d-toyplane-v1", "unsupported study")
    return protocol


def audit_inputs(inputs, protocol):
    """Check the retained original files, derived masks, K and ordered job snapshot."""
    inputs = root_directory(inputs)
    job = read_json(inputs, "job.json")
    provenance = read_json(inputs, "input_provenance.json")
    require(
        provenance["schema_version"] == "printforge-co3d-object-inputs-v1"
        and provenance["status"] == "prepared",
        "invalid prepared-input provenance",
    )
    same(provenance["protocol_sha256"], SUPPORTED_PROTOCOL_SHA256, "input protocol SHA")
    same(provenance["archives"], protocol["dataset"]["archives"], "frozen archive declarations")
    same(provenance["source_commit"], protocol["dataset"]["source_commit"], "dataset revision")
    same(provenance["study_id"], protocol["study_id"], "input study identity")
    for key in (
        "reference_R_T_supplied_to_model",
        "reference_depth_supplied_to_model",
        "reference_pointcloud_supplied_to_model",
        "metric_baseline_supplied",
        "physical_scale_verified",
        "printability_verified",
    ):
        require(provenance[key] is False, f"unsupported input claim: {key}")
    same(provenance["model_input_modalities"], ["rgb", "intrinsics"], "input modalities")
    require(
        set(job) == {"schema_version", "job_id", "object_id", "mode", "views"},
        "job must not include reference poses, depth, baseline, or unknown inputs",
    )
    same({key: job[key] for key in protocol["job"]}, protocol["job"], "frozen job identity")
    require(job["schema_version"] == "printforge-object-job-v1", "invalid object job schema")
    job_hash = file_digest(safe_file(inputs, "job.json"))
    same(provenance["job_sha256"], job_hash, "job file SHA")
    metadata_paths = {}
    require(
        set(provenance["source_metadata"]) == set(protocol["dataset"]["metadata"]),
        "incomplete retained source metadata",
    )
    for name, expected in protocol["dataset"]["metadata"].items():
        record = provenance["source_metadata"][name]
        same(record["source_path"], expected["path"], "original metadata identity")
        same(record["sha256"], expected["sha256"], "frozen metadata SHA")
        metadata_paths[name] = bound_file(inputs, record)
    with gzip.open(metadata_paths["frame_annotations"], "rb") as stream:
        frame_bytes = stream.read(_MAX_JSON + 1)
    annotations = read_json_bytes(frame_bytes, source_annotations=True)
    selected = [
        frame
        for frame in annotations
        if frame["sequence_name"] == protocol["dataset"]["sequence_name"]
        and frame["frame_number"] in FRAME_NUMBERS
    ]
    require(
        len(selected) == 8 and len({frame["frame_number"] for frame in selected}) == 8,
        "selected original frame annotations are missing or duplicated",
    )
    selected = {frame["frame_number"]: frame for frame in selected}
    require(
        isinstance(job["views"], list)
        and len(job["views"]) == 8
        and isinstance(provenance["model_views"], list)
        and len(provenance["model_views"]) == 8,
        "fixed study requires all eight model views",
    )
    prepared, snapshot_views = [], []
    for index, (view, source, number) in enumerate(
        zip(
            job["views"],
            provenance["model_views"],
            FRAME_NUMBERS,
            strict=True,
        )
    ):
        require(
            set(view) == {"image_id", "image", "mask", "intrinsics"},
            "unexpected object view input modality",
        )
        frame = selected[number]
        image_id = f"co3d-{protocol['dataset']['sequence_name']}-{number}"
        same(view["image_id"], image_id, "ordered image identity")
        same(source["image_id"], image_id, "provenance image identity")
        same(source["frame_number"], number, "original frame number")
        same(source["source_size_hw"], [SOURCE_WH[1], SOURCE_WH[0]], "original image size")
        same(frame["image"]["size"], source["source_size_hw"], "annotation image size")
        same(source["source_image"], frame["image"]["path"], "annotation image path")
        same(source["source_mask"], frame["mask"]["path"], "annotation mask path")
        for key in ("image", "source_soft_mask", "binary_mask"):
            bound_file(inputs, source[key])
        same(view["image"], f"images/view_{index:02d}.jpg", "prepared RGB path")
        same(view["mask"], f"masks/view_{index:02d}.png", "prepared mask path")
        same(source["image"]["path"], view["image"], "RGB provenance path")
        same(source["binary_mask"]["path"], view["mask"], "mask provenance path")
        mode = image_array(safe_file(inputs, view["image"]), source=True)
        binary = image_array(safe_file(inputs, view["mask"]))
        soft = image_array(safe_file(inputs, source["source_soft_mask"]["path"]))
        require(np.isin(binary, (0, 255)).all(), "prepared binary mask must contain 0/255")
        same(source["binary_mask"]["threshold_inclusive"], 128, "mask threshold")
        require(
            np.array_equal(binary != 0, soft >= 128), "binary mask differs from fixed threshold"
        )
        same(
            source["binary_mask"]["foreground_pixels"],
            int(np.count_nonzero(binary)),
            "source foreground count",
        )
        require(np.any(binary), "prepared source mask has no foreground")
        ndc = {
            key: frame["viewpoint"][key]
            for key in ("intrinsics_format", "focal_length", "principal_point")
        }
        same(source["source_intrinsics"], ndc, "original intrinsic prior")
        require(ndc["intrinsics_format"] == "ndc_isotropic", "unsupported intrinsic convention")
        k = camera_matrix(view["intrinsics"])
        scale = min(SOURCE_WH) / 2
        expected = np.array(
            [
                [
                    ndc["focal_length"][0] * scale,
                    0,
                    SOURCE_WH[0] / 2 - ndc["principal_point"][0] * scale,
                ],
                [
                    0,
                    ndc["focal_length"][1] * scale,
                    SOURCE_WH[1] / 2 - ndc["principal_point"][1] * scale,
                ],
                [0, 0, 1],
            ]
        )
        require(np.array_equal(k, expected), "pixel calibration differs from source NDC formula")
        same(view["intrinsics"], source["pixel_intrinsics"], "pixel calibration provenance")
        image_info = {key: source["image"][key] for key in ("path", "sha256", "size_bytes")}
        mask_info = {key: source["binary_mask"][key] for key in ("path", "sha256", "size_bytes")}
        image_info.update(width=SOURCE_WH[0], height=SOURCE_WH[1])
        mask_info.update(width=SOURCE_WH[0], height=SOURCE_WH[1])
        snapshot_views.append(
            {
                "image_id": image_id,
                "image": image_info,
                "mask": mask_info,
                "intrinsics": view["intrinsics"],
            }
        )
        prepared.append(
            {"source": source, "job_view": view, "mask": binary != 0, "source_mode": mode}
        )
    snapshot = {
        "schema_version": job["schema_version"],
        **protocol["job"],
        "views": snapshot_views,
        "scale": None,
        "provenance_assertion": "declared_by_manifest_not_independently_verified",
        "metric_scale_verified": False,
        "physical_scale_verified": False,
    }
    fingerprint = digest_bytes(canonical(snapshot))
    same(provenance["job_fingerprint"], fingerprint, "prepared job fingerprint")
    snapshot.update(manifest_sha256=job_hash, fingerprint=fingerprint)
    return {
        "job_snapshot": snapshot,
        "views": prepared,
        "provenance_sha256": file_digest(safe_file(inputs, "input_provenance.json")),
        "checks": {
            "selected_file_size_sha256_verified": True,
            "source_metadata_sha256_against_protocol": True,
            "binary_threshold_recomputed": True,
            "pixel_intrinsics_recomputed": True,
            "archive_declarations_match_protocol": True,
            "archive_zip_bytes_rechecked": False,
            "reference_poses_depth_or_geometry_used": False,
        },
    }


def audit_stage_artifacts(pipeline):
    pipeline = root_directory(pipeline)
    state = read_json(pipeline, "state.json")
    require(
        state["schema_version"] == "printforge-object-pipeline-v1"
        and state["status"] == "completed",
        "pipeline has not completed successfully",
    )
    require(set(state["stages"]) == set(_STAGES), "pipeline stages are incomplete or unexpected")
    verified = {}
    for stage in _STAGES:
        record = state["stages"][stage]
        require(record["status"] == "completed", f"stage is incomplete: {stage}")
        sha(record["key"])
        integer(record["attempts"], "stage attempts", 1)
        artifacts = record["artifacts"]
        allowed = _REQUIRED[stage] | ({"mesh.obj"} if stage == "mesh" else set())
        require(
            isinstance(artifacts, dict)
            and _REQUIRED[stage] <= set(artifacts)
            and set(artifacts) <= allowed,
            f"stage artifact names are unsafe/incomplete: {stage}",
        )
        verified[stage] = {}
        for name, info in artifacts.items():
            require(
                isinstance(info, dict) and set(info) == {"sha256", "size_bytes"},
                "artifact identity requires size and SHA-256",
            )
            bound_file(pipeline, {"path": name, **info})
            verified[stage][name] = dict(info)
    return state, verified


def read_npz(path, shapes):
    """Inspect ZIP/NPY headers and byte budgets before allocating any arrays."""
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= _MAX_NPZ,
        "NPZ is missing, unsafe or exceeds audit byte budget",
    )
    with path.open("rb") as stream, zipfile.ZipFile(stream) as archive:
        entries = archive.infolist()
        require(
            len(entries) == len(shapes) and len({e.filename for e in entries}) == len(entries),
            "NPZ has missing, extra, or duplicate members",
        )
        require(
            {entry.filename for entry in entries} == {name + ".npy" for name in shapes},
            "NPZ contains unexpected or unsafe member paths",
        )
        require(sum(e.file_size for e in entries) <= _MAX_NPZ, "NPZ expansion exceeds audit budget")
        for entry in entries:
            require(entry.orig_filename == entry.filename, "truncated unsafe NPZ member name")
            require(
                not entry.flag_bits & 1
                and stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG),
                "encrypted or special NPZ member",
            )
            require(
                entry.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                "unsupported NPZ compression",
            )
            name = entry.filename[:-4]
            with archive.open(entry) as member:
                version = np.lib.format.read_magic(member)
                require(version in {(1, 0), (2, 0)}, "unsupported NPY header version")
                reader = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                shape, _, dtype = reader(member, max_header_size=65536)
                expected = shapes[name]
                require(
                    len(shape) == len(expected)
                    and all(type(d) is int and d >= 0 for d in shape)
                    and all(
                        want is None or actual == want
                        for actual, want in zip(shape, expected, strict=True)
                    ),
                    f"unexpected array shape: {name}",
                )
                require(
                    not dtype.hasobject and dtype.fields is None and dtype.itemsize > 0,
                    "object or structured NPZ arrays are forbidden",
                )
                if name == "metadata_json":
                    require(
                        dtype.kind in "US" and dtype.itemsize <= _MAX_JSON,
                        "prediction metadata must be one bounded string",
                    )
                else:
                    require(dtype.kind in "biuf", "NPZ arrays must be real numeric data")
                count = math.prod(shape)
                size = count * dtype.itemsize
                require(
                    size <= _MAX_NPZ and member.tell() + size == entry.file_size,
                    "NPY header shape disagrees with member bytes",
                )
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as loaded:
            return {name: loaded[name] for name in shapes}


def audit_mapping(record, prepared, index, source_revision):
    source = prepared["source"]
    require(
        isinstance(record, dict) and record.get("schema_version") == "printforge-pixel-mapping-v1",
        "missing supported pixel mapping record",
    )
    same(record["source_index"], index, "mapping input order")
    same(record["source_sha256"], source["image"]["sha256"], "mapping source SHA")
    same(record["source_size_wh"], list(SOURCE_WH), "mapping original dimensions")
    same(record["output_size_wh"], list(OUTPUT_WH), "mapping prediction dimensions")
    same(record["source_mode"], prepared["source_mode"], "mapping source image mode")
    same(record["source_exif_orientation"], 1, "mapping EXIF")
    same(record["decoded_mode"], "RGB", "mapping decoded mode")
    same(record["sampling"], "opencv-inter-nearest", "mask sampling convention")
    xs, ys, raw_k, processed_k = known_k_sampling(prepared["job_view"]["intrinsics"])
    for name, expected, bound in (("source_x", xs, SOURCE_WH[0]), ("source_y", ys, SOURCE_WH[1])):
        actual = record[name]
        require(
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(type(value) is int and 0 <= value < bound for value in actual),
            "mapping axes must be bounded integer lists",
        )
        require(np.array_equal(actual, expected), f"independent known-K {name} mismatch")
    ids = ys[:, None] * SOURCE_WH[0] + xs[None, :]
    same(
        record["raw_pixel_ids_sha256"],
        digest_bytes(ids.astype("<i8").tobytes()),
        "raw nearest ID checksum",
    )
    preprocessing = record["preprocessing"]
    same(preprocessing["source_revision"], source_revision, "mapping upstream revision")
    same(preprocessing["source_files_sha256"], _SOURCE_HASHES, "mapping source file declarations")
    same(preprocessing["function"], "preprocess_inputs", "known-K preprocessing function")
    same(
        preprocessing["options"],
        {
            "resolution_set": 518,
            "norm_type": "dinov2",
            "patch_size": 14,
            "resize_mode": "fixed_mapping",
            "size": None,
        },
        "frozen preprocessing options",
    )
    require(np.array_equal(preprocessing["input_intrinsics"], raw_k), "mapping source K mismatch")
    require(
        np.array_equal(preprocessing["processed_intrinsics"], processed_k),
        "independent processed calibration mismatch",
    )
    evidence = record["verification"]
    same(
        evidence["method"],
        "upstream-nearest-id-trace+exact-normalized-rgb",
        "producer trace method",
    )
    require(evidence["processed_intrinsics_verified"] is True, "producer K check is missing")
    sha(evidence["normalized_rgb_sha256"])
    same(evidence["normalized_rgb_dtype"], "float32-le-nchw", "producer RGB checksum convention")
    payload = {key: value for key, value in record.items() if key != "mapping_sha256"}
    same(record["mapping_sha256"], digest_bytes(canonical(payload)), "mapping record checksum")
    return xs, ys


def mask_statistics(source_mask, xs, ys, model_valid):
    require(
        source_mask.shape == (SOURCE_WH[1], SOURCE_WH[0]) and source_mask.dtype == bool,
        "original binary mask grid is invalid",
    )
    require(
        model_valid.shape == (OUTPUT_WH[1], OUTPUT_WH[0])
        and model_valid.dtype.kind in "biuf"
        and np.isin(model_valid, (0, 1)).all(),
        "model valid_mask must contain 0/1 on the prediction grid",
    )
    mapped = source_mask[ys[:, None], xs[None, :]]
    prior = model_valid.astype(bool)
    retained = np.logical_and(mapped, prior)
    unique_x, unique_y = np.unique(xs), np.unique(ys)
    counts = {
        "source_foreground_pixels": int(np.count_nonzero(source_mask)),
        "sampled_source_pixels": int(len(unique_x) * len(unique_y)),
        "sampled_source_foreground_pixels": int(
            np.count_nonzero(source_mask[unique_y[:, None], unique_x[None, :]])
        ),
        "mapped_foreground_pixels": int(np.count_nonzero(mapped)),
        "model_valid_pixels": int(np.count_nonzero(prior)),
        "retained_valid_pixels": int(np.count_nonzero(retained)),
        "model_invalid_foreground_pixels": int(np.count_nonzero(mapped & ~prior)),
        "excluded_model_valid_pixels": int(np.count_nonzero(prior & ~mapped)),
        "mapped_foreground_sha256": digest_bytes(mapped.astype(np.uint8).tobytes()),
        "retained_valid_sha256": digest_bytes(retained.astype(np.uint8).tobytes()),
        "empty_after_mapping": not bool(mapped.any()),
        "empty_after_model_intersection": not bool(retained.any()),
    }
    return retained, counts


def topology(vertices, faces):
    """Independently count index defects using NumPy edge incidence and vertex links."""
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    require(
        vertices.ndim == 2
        and vertices.shape[1:] == (3,)
        and vertices.dtype.kind in "iuf"
        and np.isfinite(vertices).all(),
        "mesh vertices must be finite Nx3 coordinates",
    )
    require(
        faces.ndim == 2 and faces.shape[1:] == (3,) and faces.dtype.kind in "iu",
        "mesh faces must be integer Mx3 indices",
    )
    require(
        not faces.size or (np.min(faces) >= 0 and np.max(faces) < len(vertices)),
        "mesh face index is out of bounds",
    )
    triangles = vertices[faces].astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        ab, ac = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    require(np.isfinite(ab).all() and np.isfinite(ac).all(), "mesh edges exceed finite range")
    ab_scale, ac_scale = np.max(np.abs(ab), axis=1), np.max(np.abs(ac), axis=1)
    ab_unit = np.divide(ab, ab_scale[:, None], out=np.zeros_like(ab), where=ab_scale[:, None] != 0)
    ac_unit = np.divide(ac, ac_scale[:, None], out=np.zeros_like(ac), where=ac_scale[:, None] != 0)
    cross = np.cross(ab_unit, ac_unit)
    degenerate = (ab_scale == 0) | (ac_scale == 0) | np.all(cross == 0, axis=1)
    good = faces[~degenerate]
    duplicate = len(good) - len(np.unique(np.sort(good, axis=1), axis=0))
    directed = np.concatenate((good[:, [0, 1]], good[:, [1, 2]], good[:, [2, 0]]))
    undirected = np.sort(directed, axis=1)
    _, inverse, incidence = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
    forward = np.bincount(
        inverse,
        weights=(directed[:, 0] < directed[:, 1]).astype(np.int64),
        minlength=len(incidence),
    )
    boundary = int(np.count_nonzero(incidence == 1))
    nonmanifold = int(np.count_nonzero(incidence > 2))
    winding = int(np.count_nonzero((incidence == 2) & (forward != 1)))
    # A vertex's link is made from opposite triangle edges. Use unique links,
    # degrees and a disjoint-set calculation, without production mesh helpers.
    centered = np.concatenate((good, good[:, [1, 2, 0]], good[:, [2, 0, 1]]))
    centered = centered[np.argsort(centered[:, 0], kind="stable")]
    breaks = (
        np.flatnonzero(np.r_[True, np.diff(centered[:, 0]) != 0, True]) if len(centered) else []
    )
    bad_vertices = 0
    for start, stop in zip(breaks[:-1], breaks[1:]):
        edges = np.unique(np.sort(centered[start:stop, 1:], axis=1), axis=0)
        nodes, inverse = np.unique(edges, return_inverse=True)
        pairs = inverse.reshape(-1, 2)
        degrees = np.bincount(inverse.reshape(-1), minlength=len(nodes))
        parents = list(range(len(nodes)))

        def find(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        for a, b in pairs:
            parents[find(int(a))] = find(int(b))
        connected = len({find(index) for index in range(len(nodes))}) == 1
        if not (
            np.isin(degrees, (1, 2)).all()
            and np.count_nonzero(degrees == 1) in (0, 2)
            and connected
        ):
            bad_vertices += 1
    report = {
        "vertex_count": len(vertices),
        "face_count": len(faces),
        "degenerate_face_count": int(np.count_nonzero(degenerate)),
        "duplicate_face_count": int(duplicate),
        "boundary_edge_count": boundary,
        "non_manifold_edge_count": nonmanifold,
        "inconsistent_winding_edge_count": winding,
        "non_manifold_vertex_count": bad_vertices,
    }
    report["watertight"] = bool(len(faces)) and not any(
        report[key]
        for key in (
            "degenerate_face_count",
            "duplicate_face_count",
            "boundary_edge_count",
            "non_manifold_edge_count",
            "inconsistent_winding_edge_count",
            "non_manifold_vertex_count",
        )
    )
    return report


def audit_mesh(raw, derived, report):
    before = topology(raw["vertices"], raw["faces"])
    after = topology(derived["vertices"], derived["faces"])
    raw_triangles, final_triangles = (
        raw["vertices"][raw["faces"]],
        derived["vertices"][derived["faces"]],
    )
    require(
        np.array_equal(raw_triangles, final_triangles),
        "raw/fan ordered triangle coordinates changed",
    )
    same(report["raw_topology"], before, "raw mesh topology")
    same(report["topology"], after, "derived mesh topology")
    split = report["vertex_fan_split"]
    require(isinstance(split, dict), "fixed protocol requires explicit vertex-fan report")
    same(split["before"], before, "split before topology")
    same(split["after"], after, "split after topology")
    require(
        split["face_coordinates_preserved"] is True and split["boundary_edges_preserved"] is True,
        "split preservation claims are missing",
    )
    same(before["boundary_edge_count"], after["boundary_edge_count"], "boundary preservation")
    sources = split["vertex_sources"]
    require(
        isinstance(sources, list)
        and len(sources) == len(derived["vertices"])
        and all(type(index) is int and 0 <= index < len(raw["vertices"]) for index in sources),
        "invalid fan vertex-source indices",
    )
    require(
        sources[: len(raw["vertices"])] == list(range(len(raw["vertices"])))
        and np.array_equal(derived["vertices"], raw["vertices"][sources]),
        "fan vertex copies changed coordinates or original indexing",
    )
    added = len(derived["vertices"]) - len(raw["vertices"])
    same(split["added_vertex_count"], added, "fan added-vertex count")
    same(
        split["split_vertex_count"], len(set(sources[len(raw["vertices"]) :])), "split vertex count"
    )
    same(split["status"], "split" if added else "unchanged", "fan split status")
    exportable = bool(after["face_count"]) and not any(
        after[key]
        for key in (
            "degenerate_face_count",
            "duplicate_face_count",
            "inconsistent_winding_edge_count",
            "non_manifold_edge_count",
            "non_manifold_vertex_count",
        )
    )
    same(report["obj_exported"], exportable, "OBJ export status")
    require(
        report["printability_verified"] is False and report["geometry_or_holes_repaired"] is False,
        "unsupported mesh quality claim",
    )
    return {
        "raw": before,
        "derived": after,
        "ordered_triangle_coordinates_identical": True,
        "ordered_triangle_coordinates_sha256": digest_bytes(raw_triangles.astype("<f8").tobytes()),
        "added_vertices": added,
        "geometry_or_holes_repaired": False,
    }


def audit_study(inputs, pipeline, protocol_path):
    protocol = load_protocol(protocol_path)
    prepared = audit_inputs(inputs, protocol)
    pipeline = root_directory(pipeline)
    state, artifacts = audit_stage_artifacts(pipeline)
    report = read_json(pipeline, "report.json")
    prediction = read_json(pipeline, "prediction.json")
    fusion = read_json(pipeline, "fusion.json")
    mesh_report = read_json(pipeline, "mesh.json")
    require(report["status"] == "completed", "report has not completed")
    same(report["job"], prepared["job_snapshot"], "reported input snapshot")
    same(state["job_fingerprint"], prepared["job_snapshot"]["fingerprint"], "state job fingerprint")
    for key in ("job_id", "object_id"):
        same(state[key], protocol["job"][key], "state identity")
        same(report[key], protocol["job"][key], "report identity")
    same(report["prediction"], prediction, "retained prediction report")
    same(report["fusion"], fusion, "retained fusion report")
    same(report["mesh"], mesh_report, "retained mesh report")
    same(
        report["artifacts"],
        {stage: artifacts[stage] for stage in _STAGES[:-1]},
        "report artifact references",
    )
    config = {
        "voxel_size_m": 0.01,
        "truncation_m": 0.03,
        "origin_m": [0.0, 0.0, 0.0],
        "voxel_bounds": None,
        "method": "uniform",
        "fusion_stride": 1,
        "max_depth_m": 5.0,
        "max_voxels": 2_000_000,
        "max_weight": 100.0,
        "absolute_tolerance_m": 0.01,
        "relative_tolerance": 0.01,
        "min_weight": 0.0,
        "split_vertex_fans": False,
        **protocol["pipeline"],
    }
    same(report["config"], config, "frozen pipeline parameters")
    same(state["config_sha256"], digest_bytes(canonical(config) + b"\n"), "state config digest")
    for key in (
        "physical_scale_verified",
        "printability_verified",
        "whole_object_coverage_verified",
        "surface_accuracy_verified",
        "reference_assisted_benchmark",
    ):
        require(report[key] is False, f"unsupported quality assertion: {key}")
    height, width = OUTPUT_WH[1], OUTPUT_WH[0]
    shapes = {"metadata_json": ()}
    view_shapes = {
        "depth": (height, width),
        "confidence": (height, width),
        "valid_mask": (height, width),
        "pointmap": (height, width, 3),
        "world_from_camera": (4, 4),
        "intrinsics": (3, 3),
    }
    for index in range(8):
        shapes.update({f"view_{index}_{key}": shape for key, shape in view_shapes.items()})
    arrays = read_npz(safe_file(pipeline, "predictions.npz"), shapes)
    metadata = read_json_bytes(str(arrays.pop("metadata_json").item()).encode("utf-8"))
    require(
        metadata["schema_version"] == "printforge-predictions-v1"
        and metadata["backend"] == "mapanything"
        and metadata["coordinate_frame"] == "world"
        and metadata["length_unit"] == "meter",
        "unsupported prediction units/frame/backend",
    )
    model = metadata["metadata"]
    same(prediction["model_metadata"], model, "raw bundle model metadata")
    same(prediction["view_count"], 8, "prediction view count")
    require(
        prediction["source"]["kind"] == "adapter"
        and prediction["adapter_predict_executed"] is True,
        "study requires a retained actual adapter prediction stage",
    )
    for field, expected in (
        ("checkpoint", protocol["model"]["checkpoint"]),
        ("checkpoint_revision", protocol["model"]["checkpoint_revision"]),
        ("adapter_source_contract_revision", protocol["model"]["source_revision"]),
        ("input_modalities", ["rgb", "intrinsics"]),
        ("pixel_grid", "mapanything-preprocessed"),
        ("preprocessing_function", "preprocess_inputs"),
        ("resolution", 518),
        ("resize_mode", "fixed_mapping"),
        ("size", None),
        ("norm_type", "dinov2"),
        ("mask_edges", True),
        ("inference_use_amp", False),
        ("processed_shapes_hw", [[height, width]] * 8),
    ):
        same(model[field], expected, f"model {field}")
    require(
        "pose_conditioning" not in model and model["metric_scale_verified"] is False,
        "reference pose conditioning or verified scale is outside this protocol",
    )
    require(
        len(metadata["views"]) == len(model["pixel_mappings"]) == 8,
        "prediction views/mappings are incomplete",
    )
    expected_hashes = [view["source"]["image"]["sha256"] for view in prepared["views"]]
    same(model["input_sha256"], expected_hashes, "prediction ordered source bytes")
    order = model["input_order"]
    require(
        isinstance(order, list)
        and len(order) == 8
        and all(isinstance(item, str) for item in order),
        "missing prediction input order",
    )
    common_roots = []
    for index, item in enumerate(order):
        path = PurePosixPath(item)
        require(
            path.is_absolute()
            and ".." not in path.parts
            and "\\" not in item
            and path.parts[-2:] == ("images", f"view_{index:02d}.jpg"),
            "prediction original input path order mismatch",
        )
        common_roots.append(str(path.parent.parent))
    require(len(set(common_roots)) == 1, "prediction inputs came from inconsistent roots")
    effective_options = {
        "resolution": 518,
        "norm_type": "dinov2",
        "resize_mode": "fixed_mapping",
        "mask_edges": True,
        "record_pixel_mapping": True,
    }
    options = prediction["source"]["config"]
    require(set(options) <= set(effective_options), "unknown model configuration in study")
    same(
        {**effective_options, **options}, effective_options, "effective frozen model configuration"
    )
    require(
        options.get("record_pixel_mapping") is True, "mapping was not opted in before prediction"
    )
    preparation = fusion["object_preparation"]
    require(
        preparation["mode"] == "rgb_only"
        and "baseline_alignment" not in preparation
        and preparation["metric_scale_verified"] is False
        and preparation["reference_assisted_benchmark"] is False,
        "unexpected scale/baseline conditioning in object preparation",
    )
    masks = preparation["object_masks"]
    require(isinstance(masks, list) and len(masks) == 8, "object mask audit is incomplete")
    same(
        preparation["mask_alignment"]["validated_pixel_mappings"],
        model["pixel_mappings"],
        "fusion mapping snapshot",
    )
    require(
        preparation["mask_alignment"]["independent_transform_verification"] is False
        and preparation["mask_alignment"]["raw_predictions_mutated"] is False,
        "production mask verification scope is misreported",
    )
    view_reports, valid_counts = [], []
    stride, max_depth = config["fusion_stride"], config["max_depth_m"]
    for index, (view, info, mapping) in enumerate(
        zip(
            prepared["views"],
            metadata["views"],
            model["pixel_mappings"],
            strict=True,
        )
    ):
        image_id = view["job_view"]["image_id"]
        same(info["image_id"], image_id, "prediction view identity")
        require(
            info["width"] == width
            and info["height"] == height
            and info["depth_frame"] == "camera"
            and info["pointmap_frame"] == "world"
            and info["depth_convention"] == "camera_z",
            "invalid prediction grid/frame",
        )
        xs, ys = audit_mapping(mapping, view, index, protocol["model"]["source_revision"])
        values = {key: arrays[f"view_{index}_{key}"] for key in view_shapes}
        require(
            np.isfinite(values["confidence"]).all()
            and np.all((values["confidence"] >= 0) & (values["confidence"] <= 1)),
            "invalid raw prediction confidence",
        )
        require(
            np.isfinite(values["intrinsics"]).all()
            and np.isfinite(values["world_from_camera"]).all(),
            "nonfinite model camera",
        )
        k = values["intrinsics"]
        require(
            k[0, 0] > 0
            and k[1, 1] > 0
            and k[0, 1] == k[1, 0] == 0
            and np.array_equal(k[2], [0, 0, 1]),
            "invalid predicted pinhole camera",
        )
        require(np.array_equal(values["world_from_camera"][3], [0, 0, 0, 1]), "invalid camera pose")
        rotation = values["world_from_camera"][:3, :3]
        require(
            np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            and abs(np.linalg.det(rotation) - 1) < 1e-5,
            "invalid rigid model camera rotation",
        )
        retained, counts = mask_statistics(view["mask"], xs, ys, values["valid_mask"])
        audit = masks[index]
        for key, expected in counts.items():
            same(audit[key], expected, f"mask {index} {key}")
        identities = {
            "image_id": image_id,
            "source_index": index,
            "source_image_sha256": view["source"]["image"]["sha256"],
            "source_mask_sha256": view["source"]["binary_mask"]["sha256"],
            "source_size_wh": list(SOURCE_WH),
            "output_size_wh": list(OUTPUT_WH),
            "alignment": "validated_pixel_mapping",
            "mapping_sha256": mapping["mapping_sha256"],
        }
        for key, expected in identities.items():
            same(audit[key], expected, f"mask {index} identity {key}")
        depth = values["depth"][::stride, ::stride]
        supported = retained[::stride, ::stride]
        invalid_depth = ~np.isfinite(depth) | (depth <= 0)
        beyond = np.isfinite(depth) & (depth > max_depth)
        valid = supported & ~invalid_depth & ~beyond
        normalization = {
            "image_id": image_id,
            "source_size": [width, height],
            "fusion_size": [depth.shape[1], depth.shape[0]],
            "source_depth_convention": "camera_z",
            "sampled_pixels": depth.size,
            "valid_pixels": int(np.count_nonzero(valid)),
            "invalid_depth_samples": int(np.count_nonzero(invalid_depth)),
            "source_masked_samples": int(np.count_nonzero(~supported)),
            "depth_limit_samples": int(np.count_nonzero(beyond)),
        }
        same(
            fusion["fusion"]["normalization"]["views"][index],
            normalization,
            "independent fusion input support",
        )
        valid_counts.append(normalization["valid_pixels"])
        view_reports.append(
            {
                **identities,
                **counts,
                "independent_fixed_crop_verified": True,
                "fusion_input": normalization,
                "finite_pointmap_pixels": int(np.isfinite(values["pointmap"]).all(-1).sum()),
            }
        )
    same(fusion["fusion"]["valid_pixel_counts"], valid_counts, "fusion per-view valid counts")
    same(
        fusion["fusion"]["image_ids"],
        [view["job_view"]["image_id"] for view in prepared["views"]],
        "fusion image order",
    )
    require(fusion["fusion"]["metric_scale_verified"] is False, "fusion scale claim is unverified")
    same(fusion["fusion"]["method"], "uniform", "fusion method")
    same(fusion["fusion"]["length_unit"], "meter", "fusion length unit")
    normalization = fusion["fusion"]["normalization"]
    for key, expected in {
        "source_backend": "mapanything",
        "source_length_unit": "meter",
        "length_unit": "meter",
        "unit_scale_to_metre": 1.0,
        "depth_convention": "camera_z",
        "sampling": "integer_pixels_from_origin",
        "stride": stride,
        "max_depth_m": max_depth,
        "pointmap_consumed": False,
    }.items():
        same(normalization[key], expected, f"fusion normalization {key}")
    volume = read_npz(
        safe_file(pipeline, "fusion.npz"),
        {"indices": (None, 3), "distances": (None,), "weights": (None,)},
    )
    indices, distances, weights = (volume[key] for key in ("indices", "distances", "weights"))
    require(
        indices.dtype.kind in "iu"
        and len(distances) == len(weights) == len(indices)
        and len(np.unique(indices, axis=0)) == len(indices),
        "invalid sparse voxel indices",
    )
    require(
        np.isfinite(distances).all()
        and np.isfinite(weights).all()
        and np.all(np.abs(distances) <= config["truncation_m"])
        and np.all((weights > 0) & (weights <= config["max_weight"])),
        "invalid sparse TSDF data",
    )
    same(fusion["fusion"]["observed_voxels"], len(indices), "observed voxel count")
    mesh_shapes = {"vertices": (None, 3), "faces": (None, 3)}
    raw = read_npz(safe_file(pipeline, "raw_mesh.npz"), mesh_shapes)
    derived = read_npz(safe_file(pipeline, "mesh.npz"), mesh_shapes)
    mesh = audit_mesh(raw, derived, mesh_report)
    same("mesh.obj" in artifacts["mesh"], mesh_report["obj_exported"], "OBJ artifact presence")
    same(report["usable_mesh"], mesh_report["obj_exported"], "report export indication")
    # A second byte check catches artifacts changed while this read-only audit ran.
    _, final_artifacts = audit_stage_artifacts(pipeline)
    same(final_artifacts, artifacts, "stable artifact snapshot")
    quality = {
        "empty_mapped_views": [v["image_id"] for v in view_reports if v["empty_after_mapping"]],
        "empty_intersection_views": [
            v["image_id"] for v in view_reports if v["empty_after_model_intersection"]
        ],
        "empty_fusion_support_views": [
            v["image_id"] for v in view_reports if not v["fusion_input"]["valid_pixels"]
        ],
        "observed_voxels": len(indices),
        "empty_surface": not bool(mesh["derived"]["face_count"]),
        "open_boundary_edges": mesh["derived"]["boundary_edge_count"],
        "non_manifold_edges": mesh["derived"]["non_manifold_edge_count"],
        "non_manifold_vertices": mesh["derived"]["non_manifold_vertex_count"],
        "obj_exported": mesh_report["obj_exported"],
        "physical_scale_verified": False,
        "whole_object_coverage_verified": False,
        "surface_accuracy_verified": False,
        "printability_verified": False,
        "quality_defects_do_not_fail_software_correctness": True,
    }
    return {
        "schema_version": SCHEMA,
        "status": "passed",
        "correctness_passed": True,
        "study_id": protocol["study_id"],
        "protocol_sha256": SUPPORTED_PROTOCOL_SHA256,
        "auditor_sha256": file_digest(Path(__file__)),
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "Pillow": pillow_version,
            "torch_loaded": "torch" in sys.modules,
        },
        "input_checks": prepared["checks"],
        "input_provenance_sha256": prepared["provenance_sha256"],
        "job_fingerprint": prepared["job_snapshot"]["fingerprint"],
        "stage_artifacts": artifacts,
        "mask_views": view_reports,
        "mesh": mesh,
        "quality": quality,
        "verification_scope": {
            "nearest_transform": "independent formula for frozen 1284x719 known-K to 518x294 only",
            "normalized_rgb_tensor": "producer exact-match claim retained; not reexecuted here",
            "mask_operation": "independent axis lookup and strict AND with raw model validity",
            "prediction_snapshot": "raw NPZ verified; cross-run equality belongs to study runner",
            "mesh": "independent topology and ordered coordinates; accuracy remains unverified",
            "tsdf_integration_recomputed": False,
            "reference_geometry_used": False,
        },
        "limitations": protocol["evaluation"]["quality_limitations"],
    }


def write_fresh(path, report):
    path = Path(path).absolute()
    require(
        path.name not in {".", ".."}
        and path.parent.is_dir()
        and not path.parent.is_symlink()
        and not path.exists()
        and not path.is_symlink(),
        "audit output must be a fresh filename in an existing real directory",
    )
    descriptor, name = tempfile.mkstemp(prefix=".object-audit-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(
                json.dumps(report, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Exclusive publication; never replace an existing result.
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--pipeline", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        require(
            not args.output.exists() and not args.output.is_symlink(),
            "audit output already exists; use a fresh path",
        )
        result = audit_study(args.inputs, args.pipeline, args.protocol)
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        zipfile.BadZipFile,
    ) as exc:
        result = {
            "schema_version": SCHEMA,
            "status": "failed",
            "correctness_passed": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    try:
        write_fresh(args.output, result)
    except (ValueError, OSError) as exc:
        print(f"object audit: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"status": result["status"], "audit": str(args.output)}))
    return 0 if result["correctness_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
