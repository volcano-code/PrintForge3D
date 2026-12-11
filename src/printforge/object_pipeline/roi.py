"""Deterministic object crops and an auditable original-to-model pixel chain.

Only integer cropping happens here. RGB resampling and its calibrated transform
remain the pinned upstream model's responsibility. The paired study must use the
same explicit ``fixed_size`` output grid for both conditions. A record checksum
binds content; it is not an independent attestation of preprocessing or accuracy.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
from numbers import Real
from pathlib import Path
from struct import Struct
from typing import Any

from printforge.foundation_models.pixel_mapping import validate_pixel_mapping
from printforge.object_pipeline.contracts import ObjectJob, load_object_job

SAMPLING_SCHEMA = "printforge-object-sampling-v1"
CHAIN_SCHEMA = "printforge-original-pixel-chain-v1"
_CONDITIONS = {"full_frame", "mask_roi"}


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _json_value(value: Any) -> Any:
    return json.loads(_json_bytes(value))


def _seal(record: dict, field: str) -> dict:
    result = _json_value(record)
    result[field] = sha256(_json_bytes(result)).hexdigest()
    return result


def _job(value: ObjectJob | Path | str) -> ObjectJob:
    result = value if isinstance(value, ObjectJob) else load_object_job(value)
    result.verify_inputs()
    if isinstance(value, ObjectJob):
        parsed = load_object_job(result.manifest_path)
        if parsed.fingerprint != result.fingerprint:
            raise ValueError("sampling job snapshot differs from its parsed manifest")
    # The core loader permits links that resolve within its manifest root. This
    # derived-input writer requires plain paths so copying cannot change roots.
    root = result.manifest_path.parent
    items = [item for view in result.views for item in (view.image, view.mask) if item is not None]
    if result.scale is not None and result.scale.evidence_file is not None:
        items.append(result.scale.evidence_file)
    for item in items:
        path = root
        for component in Path(item.relative_path).parts:
            path = path / component
            if path.is_symlink():
                raise ValueError("sampling source inputs must not contain symlinks")
    return result


def _grid(value: Any) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("model output size must be a (width, height) pair")
    if any(type(v) is not int or v <= 0 or v % 14 for v in value):
        raise ValueError("model output dimensions must be positive multiples of 14")
    return tuple(value)


def _policy(padding_fraction: Any, min_side: Any) -> dict:
    if (isinstance(padding_fraction, bool) or not isinstance(padding_fraction, Real)
            or not math.isfinite(padding_fraction) or not 0 <= padding_fraction <= 1):
        raise ValueError("padding_fraction must be finite and between zero and one")
    if type(min_side) is not int or min_side <= 0:
        raise ValueError("min_side must be a positive integer")
    return {
        "padding_fraction": float(padding_fraction), "min_side": min_side,
        "padding_rounding": "ceil separately on each side of the binary foreground bbox",
        "aspect_rounding": "expand shorter dimension with ceil; never shrink the bbox",
        "centering": "floor((bbox_min+bbox_max-crop_size)/2), then translate inside image",
        "oversize_behavior": "use the complete original image and record a fallback",
        "resampling": "none; integer image/mask crop only",
    }


def _binary_mask(mask: Any) -> Any:
    import numpy as np

    values = np.asarray(mask)
    if values.ndim != 2 or min(values.shape) <= 0 or values.dtype.kind not in "bui":
        raise ValueError("ROI mask must be a nonempty 2D binary array")
    if not (np.isin(values, (0, 1)).all() or np.isin(values, (0, 255)).all()):
        raise ValueError("ROI mask must contain binary 0/1 or 0/255 values")
    values = values != 0
    if not values.any():
        raise ValueError("ROI mask must have foreground support")
    return values


def choose_mask_roi(
    mask: Any, output_size_wh: tuple[int, int], *, padding_fraction: float = 0.25,
    min_side: int = 32,
) -> dict:
    """Choose a half-open integer crop without deleting any source foreground.

    Requested margins can extend beyond the image; the entire crop is translated
    inside it. If its requested size cannot fit, the explicit fallback is the
    original image, not a clipped foreground or an anisotropically resized crop.
    """
    import numpy as np

    target_w, target_h = _grid(output_size_wh)
    policy = _policy(padding_fraction, min_side)
    mask = _binary_mask(mask)
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    padding = Fraction(str(policy["padding_fraction"]))
    px, py = math.ceil((x1 - x0) * padding), math.ceil((y1 - y0) * padding)
    crop_w = max(min_side, x1 - x0 + 2 * px)
    crop_h = max(min_side, y1 - y0 + 2 * py)
    if crop_w * target_h >= crop_h * target_w:
        crop_h = (crop_w * target_h + target_w - 1) // target_w
    else:
        crop_w = (crop_h * target_w + target_h - 1) // target_h
    fallback = crop_w > width or crop_h > height
    if fallback:
        bounds = [0, 0, width, height]
    else:
        left = min(max((x0 + x1 - crop_w) // 2, 0), width - crop_w)
        top = min(max((y0 + y1 - crop_h) // 2, 0), height - crop_h)
        bounds = [left, top, left + crop_w, top + crop_h]
    return {
        "foreground_bbox_xyxy": [x0, y0, x1, y1],
        "padding_each_side_xy": [px, py],
        "requested_crop_size_wh": [crop_w, crop_h],
        "crop_bounds_xyxy": bounds,
        "used_full_frame_fallback": fallback,
        "decision": "requested_roi_exceeds_image_bounds" if fallback else "mask_roi",
        "foreground_pixels_original": int(mask.sum()),
    }


def _source_pixels(view):
    import numpy as np
    from PIL import Image

    if view.mask is None:
        raise ValueError("paired object sampling requires a binary mask for every view")
    with Image.open(view.image.path) as image:
        rgb = np.asarray(image.convert("RGB")).copy()
    with Image.open(view.mask.path) as image:
        mask = _binary_mask(np.asarray(image))
    return rgb, mask


def _selection(mask, condition, grid, policy):
    chosen = choose_mask_roi(mask, grid, padding_fraction=policy["padding_fraction"],
                             min_side=policy["min_side"])
    if condition == "full_frame":
        height, width = mask.shape
        chosen.update(crop_bounds_xyxy=[0, 0, width, height],
                      requested_crop_size_wh=[width, height], padding_each_side_xy=[0, 0],
                      used_full_frame_fallback=False, decision="full_frame_control")
    return chosen


def _crop_camera(camera, bounds):
    if camera is None:
        return None
    left, top, right, bottom = bounds
    return replace(camera, cx=camera.cx - left, cy=camera.cy - top,
                   width=right - left, height=bottom - top)


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def _reject_output_links(path):
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError("sampling output path must not contain symlinks")


def _view_record(source, prepared, index, selection):
    left, top, right, bottom = selection["crop_bounds_xyxy"]
    return {
        "source_index": index, "image_id": source.image_id,
        "source_view": source.to_dict(), "prepared_view": prepared.to_dict(),
        **selection,
        "prepared_size_wh": [right - left, bottom - top],
        "prepared_from_original_pixel_affine": [[1, 0, -left], [0, 1, -top], [0, 0, 1]],
        "foreground_pixels_prepared": selection["foreground_pixels_original"],
    }


def _record(source, prepared, condition, grid, policy, selections):
    return _seal({
        "schema_version": SAMPLING_SCHEMA, "condition": condition,
        "model_output_size_wh": list(grid), "crop_policy": policy,
        "source_job": source.to_dict(), "prepared_job": prepared.to_dict(),
        "views": [_view_record(a, b, i, selection) for i, (a, b, selection) in enumerate(
            zip(source.views, prepared.views, selections, strict=True))],
        "pixel_convention": "zero-indexed pixel centres; half-open integer crop bounds",
        "intrinsics_transform": "fx/fy unchanged; cx/cy subtract crop left/top",
        "mask_information": (
            "mask-derived crop enters RGB/K input condition" if condition == "mask_roi"
            else "mask used only for post-inference fusion support"
        ),
        "checksum_scope": "integrity and input identity, not independent attestation",
    }, "record_sha256")


def validate_sampling_record(
    source_job: ObjectJob | Path | str, prepared_job: ObjectJob | Path | str, record: dict,
) -> dict:
    """Recompute source crop, RGB/mask bytes-to-pixels and K before trusting a record.

    This checks a deterministic input transformation, not the foundation model
    or its later resize operation. Source/prepared paths are resolved via their
    own manifests, so the retained bundle may move between machines.
    """
    import numpy as np

    source, prepared = _job(source_job), _job(prepared_job)
    if not isinstance(record, dict) or record.get("schema_version") != SAMPLING_SCHEMA:
        raise ValueError("unsupported object sampling record")
    condition = record.get("condition")
    if not isinstance(condition, str) or condition not in _CONDITIONS:
        raise ValueError("unsupported object sampling condition")
    grid = _grid(record.get("model_output_size_wh"))
    policy_value = record.get("crop_policy")
    if not isinstance(policy_value, dict):
        raise ValueError("sampling crop policy is missing")
    policy = _policy(policy_value.get("padding_fraction"), policy_value.get("min_side"))
    if (len(source.views) != len(prepared.views) or source.object_id != prepared.object_id
            or source.mode != prepared.mode):
        raise ValueError("sampling changed object identity, mode or view count")
    if prepared.job_id != f"sample-{source.fingerprint[:16]}-{condition}":
        raise ValueError("sampling prepared job ID differs from source/condition")
    if (source.scale is None) != (prepared.scale is None):
        raise ValueError("sampling changed the declared scale constraint")
    if source.scale is not None:
        left, right = source.scale.to_dict(), prepared.scale.to_dict()
        if (left.get("evidence_file") is None) != (right.get("evidence_file") is None):
            raise ValueError("sampling changed scale evidence")
        if "evidence_file" in left:
            left["evidence_file"].pop("path")
            right["evidence_file"].pop("path")
        if left != right:
            raise ValueError("sampling changed the declared scale constraint")
    selections = []
    for a, b in zip(source.views, prepared.views, strict=True):
        if a.image_id != b.image_id:
            raise ValueError("sampling changed input view order")
        rgb, mask = _source_pixels(a)
        selection = _selection(mask, condition, grid, policy)
        left, top, right, bottom = selection["crop_bounds_xyxy"]
        actual_rgb, actual_mask = _source_pixels(b)
        if (not np.array_equal(actual_rgb, rgb[top:bottom, left:right])
                or not np.array_equal(actual_mask, mask[top:bottom, left:right])):
            raise ValueError("prepared RGB/mask pixels differ from the declared original crop")
        if int(actual_mask.sum()) != int(mask.sum()):
            raise ValueError("integer ROI crop deleted source foreground")
        if b.intrinsics != _crop_camera(a.intrinsics, selection["crop_bounds_xyxy"]):
            raise ValueError("prepared intrinsics differ from the exact crop translation")
        if (selection["crop_bounds_xyxy"] == [0, 0, a.image.width, a.image.height]
                and (a.image.sha256 != b.image.sha256 or a.mask.sha256 != b.mask.sha256)):
            raise ValueError("full-frame input bytes must be preserved exactly")
        selections.append(selection)
    expected = _record(source, prepared, condition, grid, policy, selections)
    if _json_value(record) != expected:
        raise ValueError("sampling record differs from recomputed source/input provenance")
    source.verify_inputs()
    prepared.verify_inputs()
    return expected


def prepare_object_sampling(
    source_job: ObjectJob | Path | str, output_dir: Path | str, *, condition: str,
    output_size_wh: tuple[int, int], padding_fraction: float = 0.25, min_side: int = 32,
) -> dict:
    """Publish a fresh derived job and ``sampling.json`` after complete validation.

    Existing destinations fail closed. A sibling staging directory contains all
    writes until publication; failures remove only this invocation's staging.
    The return value is JSON-serializable; use ``load_object_job(manifest_path)``
    for the resulting job. No Torch, model weights or network access is needed.
    """
    from PIL import Image

    source = _job(source_job)
    if not isinstance(condition, str) or condition not in _CONDITIONS:
        raise ValueError("condition must be full_frame or mask_roi")
    grid, policy = _grid(output_size_wh), _policy(padding_fraction, min_side)
    output = Path(output_dir).absolute()
    _reject_output_links(output)
    if output.exists():
        raise FileExistsError(f"sampling output already exists: {output}")
    if output == source.manifest_path.parent or output in source.manifest_path.parents:
        raise ValueError("sampling output must not replace a source directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    _reject_output_links(output.parent)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
    reserved = False
    try:
        (temporary / "images").mkdir()
        (temporary / "masks").mkdir()
        entries, selections = [], []
        for index, view in enumerate(source.views):
            rgb, mask = _source_pixels(view)
            selection = _selection(mask, condition, grid, policy)
            left, top, right, bottom = selection["crop_bounds_xyxy"]
            full = selection["crop_bounds_xyxy"] == [0, 0, view.image.width, view.image.height]
            image_suffix = view.image.path.suffix.lower() if full else ".png"
            mask_suffix = view.mask.path.suffix.lower() if full else ".png"
            image_name = f"images/{index:03d}{image_suffix}"
            mask_name = f"masks/{index:03d}{mask_suffix}"
            if full:
                shutil.copyfile(view.image.path, temporary / image_name)
                shutil.copyfile(view.mask.path, temporary / mask_name)
            else:
                with Image.fromarray(rgb[top:bottom, left:right]) as image:
                    image.save(temporary / image_name, format="PNG")
                with Image.fromarray((mask[top:bottom, left:right] * 255).astype("uint8")) as image:
                    image.save(temporary / mask_name, format="PNG")
            entry = {"image_id": view.image_id, "image": image_name, "mask": mask_name}
            camera = _crop_camera(view.intrinsics, selection["crop_bounds_xyxy"])
            if camera is not None:
                entry["intrinsics"] = asdict(camera)
            entries.append(entry)
            selections.append(selection)
        document = {
            "schema_version": "printforge-object-job-v1",
            "job_id": f"sample-{source.fingerprint[:16]}-{condition}",
            "object_id": source.object_id, "mode": source.mode, "views": entries,
        }
        if source.scale is not None:
            scale = source.scale
            document["scale"] = {
                "image_ids": list(scale.image_ids), "baseline_m": scale.baseline_m,
                "measurement_source": scale.measurement_source,
            }
            if scale.evidence_file is not None:
                shutil.copyfile(scale.evidence_file.path, temporary / "scale_evidence.bin")
                document["scale"]["evidence_file"] = "scale_evidence.bin"
        _write_json(temporary / "job.json", document)
        prepared = load_object_job(temporary / "job.json")
        record = _record(source, prepared, condition, grid, policy, selections)
        validate_sampling_record(source, prepared, record)
        _write_json(temporary / "sampling.json", record)
        source.verify_inputs()
        # Reserve exclusively, then atomically replace our own empty directory.
        # rename alone could replace an unrelated existing empty destination.
        output.mkdir()
        reserved = True
        os.replace(temporary, output)
        reserved = False
        final = load_object_job(output / "job.json")
        validate_sampling_record(source, final, record)
        return {"manifest_path": str(output / "job.json"),
                "provenance_path": str(output / "sampling.json"), "record": record}
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
        if reserved:
            try:
                output.rmdir()
            except OSError:
                pass


def _matrix(camera):
    if camera is None:
        return None
    return [[camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]]


def compose_original_pixel_mappings(
    source_job: ObjectJob | Path | str, prepared_job: ObjectJob | Path | str,
    record: dict, upstream_mappings,
) -> tuple[dict, ...]:
    """Bind actual model-grid nearest samples back to their original image pixels.

    Continuous pinhole coordinates/K and integer nearest-neighbour source IDs
    are recorded separately. The latter can repeat under upsampling; they are
    not exact continuous image rays or additional independent observations.
    """
    import numpy as np

    source, prepared = _job(source_job), _job(prepared_job)
    record = validate_sampling_record(source, prepared, record)
    mappings = tuple(upstream_mappings)
    if len(mappings) != len(source.views):
        raise ValueError("pixel chain requires every ordered upstream mapping")
    grid = tuple(record["model_output_size_wh"])
    result = []
    for index, (a, b, row, mapping) in enumerate(zip(
        source.views, prepared.views, record["views"], mappings, strict=True,
    )):
        mapping = validate_pixel_mapping(
            mapping, source_index=index, source_sha256=b.image.sha256,
            source_size_wh=(b.image.width, b.image.height), output_size_wh=grid,
        )
        options = mapping["preprocessing"]["options"]
        if options["resize_mode"] != "fixed_size" or tuple(options["size"]) != grid:
            raise ValueError("paired pixel chain requires the frozen fixed_size model grid")
        expected_k = None if b.intrinsics is None else np.asarray(
            _matrix(b.intrinsics), dtype=np.float32,
        ).tolist()
        if mapping["preprocessing"]["input_intrinsics"] != expected_k:
            raise ValueError("upstream mapping input K differs from the prepared camera")
        left, top, _, _ = row["crop_bounds_xyxy"]
        xs = [x + left for x in mapping["source_x"]]
        ys = [y + top for y in mapping["source_y"]]
        packed = Struct("<" + "q" * len(xs))
        ids_hash = sha256()
        for y in ys:
            ids_hash.update(packed.pack(*(y * a.image.width + x for x in xs)))
        result.append(_seal({
            "schema_version": CHAIN_SCHEMA, "source_index": index, "image_id": a.image_id,
            "source_sha256": a.image.sha256, "source_mask_sha256": a.mask.sha256,
            "source_size_wh": [a.image.width, a.image.height], "output_size_wh": list(grid),
            "source_x": xs, "source_y": ys,
            "raw_pixel_ids_sha256": ids_hash.hexdigest(),
            "prepared_source_sha256": b.image.sha256,
            "prepared_size_wh": [b.image.width, b.image.height],
            "crop_bounds_xyxy": row["crop_bounds_xyxy"],
            "sampling_record_sha256": record["record_sha256"],
            "upstream_mapping_sha256": mapping["mapping_sha256"],
            "original_intrinsics": _matrix(a.intrinsics),
            "prepared_intrinsics": _matrix(b.intrinsics),
            "processed_intrinsics": mapping["preprocessing"]["processed_intrinsics"],
            "prepared_from_original_pixel_affine": row["prepared_from_original_pixel_affine"],
            "sampling": "crop translation composed with actual upstream integer nearest IDs",
            "coordinate_note": "integer sample IDs differ from continuous pinhole coordinates",
            "checksum_scope": "integrity and input identity, not independent attestation",
        }, "chain_sha256"))
    source.verify_inputs()
    prepared.verify_inputs()
    return tuple(result)
