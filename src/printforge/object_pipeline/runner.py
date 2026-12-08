"""Resumable object reconstruction from explicit, inspectable prediction arrays.

This is an orchestration layer over the existing CPU fusion reference. A
completed task records that its stages ran; it does not certify reconstruction
accuracy, physical scale, watertightness, or printability. Model dependencies are
needed only when the caller injects an adapter. NPZ files never enable pickle.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import stat
import tempfile
import time
import zipfile
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Any

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    LengthUnit,
    ReconstructionBatch,
    ViewPrediction,
)
from printforge.foundation_models.fusion_bridge import integrate_reconstruction_batch
from printforge.fusion.weighted_tsdf import TSDFObservation, VoxelGrid, WeightedTSDF
from printforge.mesh import analyze_triangle_mesh, extract_surface, split_vertex_fans, write_obj
from printforge.object_pipeline.contracts import ObjectJob, load_object_job

PIPELINE_VERSION = "printforge-object-pipeline-v1"
PREDICTION_VERSION = "printforge-predictions-v1"
_STAGES = ("prediction", "fusion", "mesh", "report")
_REQUIRED = {
    "prediction": {"predictions.npz", "prediction.json"},
    "fusion": {"fusion.npz", "fusion.json"},
    "mesh": {"raw_mesh.npz", "mesh.npz", "mesh.json"},
    "report": {"report.json"},
}
_OPTIONAL = {"mesh": {"mesh.obj"}}
_MAX_BUNDLE_BYTES = 2 * 1024**3


@dataclass(frozen=True)
class PipelineConfig:
    """Fusion lengths use metres; voxel bounds are half-open integer indices."""

    voxel_size_m: float = 0.01
    truncation_m: float = 0.03
    origin_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    voxel_bounds: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
    method: str = "uniform"
    fusion_stride: int = 1
    max_depth_m: float = 5.0
    max_voxels: int = 2_000_000
    max_weight: float = 100.0
    absolute_tolerance_m: float = 0.01
    relative_tolerance: float = 0.01
    min_weight: float = 0.0
    split_vertex_fans: bool = False

    def __post_init__(self):
        for name in ("voxel_size_m", "truncation_m", "max_depth_m", "max_weight"):
            self._number(name, positive=True)
        for name in ("absolute_tolerance_m", "relative_tolerance", "min_weight"):
            self._number(name, positive=False)
        for name in ("fusion_stride", "max_voxels"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if self.method not in {"uniform", "legacy", "consensus"}:
            raise ValueError("method must be uniform, legacy, or consensus")
        if not isinstance(self.split_vertex_fans, bool):
            raise ValueError("split_vertex_fans must be boolean")
        if not isinstance(self.origin_m, (tuple, list)) or len(self.origin_m) != 3 or any(
            isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(float(value)) for value in self.origin_m
        ):
            raise ValueError("origin_m must contain three finite coordinates")
        object.__setattr__(self, "origin_m", tuple(float(value) for value in self.origin_m))
        if self.voxel_bounds is not None:
            bounds = self.voxel_bounds
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                    or any(not isinstance(corner, (tuple, list)) or len(corner) != 3
                           for corner in bounds)):
                raise ValueError("voxel_bounds must contain two integer triples")
            if any(isinstance(v, bool) or not isinstance(v, Integral)
                   for corner in bounds for v in corner):
                raise ValueError("voxel_bounds must contain integer indices")
            if any(bounds[0][axis] >= bounds[1][axis] for axis in range(3)):
                raise ValueError("voxel_bounds must have positive extent on every axis")
            object.__setattr__(self, "voxel_bounds", tuple(
                tuple(int(value) for value in corner) for corner in bounds
            ))

    def _number(self, name, *, positive):
        value = getattr(self, name)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a finite number")
        try:
            normalized = float(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite") from exc
        if isinstance(value, bool) or not math.isfinite(normalized):
            raise ValueError(f"{name} must be finite")
        if normalized < 0 or (positive and normalized == 0):
            raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
        object.__setattr__(self, name, normalized)

    def fusion_dict(self):
        return {key: value for key, value in asdict(self).items()
                if key not in {"min_weight", "split_vertex_fans"}}


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def _key(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _engine_identity():
    """Bind caches to the actual numerical code, model locks, and runtime."""
    import numpy as np
    from PIL import __version__ as pillow_version

    package = Path(__file__).resolve().parent.parent
    files = sorted({path for directory in ("object_pipeline", "foundation_models", "fusion", "mesh")
                    for extension in ("*.py", "*.json")
                    for path in (package / directory).glob(extension)})
    source_hashes = {path.relative_to(package).as_posix(): _sha256(path) for path in files}
    runtime = {"python": platform.python_version(),
               "implementation": platform.python_implementation(),
               "numpy": np.__version__, "pillow": pillow_version}
    return {"sha256": _key([source_hashes, runtime]), "source_sha256": source_hashes,
            "runtime": runtime}


def _artifact(root, name):
    if (not isinstance(name, str) or Path(name).name != name or name in {".", ".."}
            or any(character in name for character in ("/", "\\", "\x00"))):
        raise ValueError("artifact paths must be fixed filenames inside the output directory")
    path = root / name
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"artifact must be a regular file, not a symlink: {name}")
    return path


@contextmanager
def _atomic_path(path):
    path = Path(path)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("atomic output must be a regular file, not a symlink")
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if hasattr(os, "O_DIRECTORY"):
            descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, value):
    with _atomic_path(path) as temporary:
        temporary.write_bytes(_json_bytes(value))


def _write_npz(path, values):
    import numpy as np

    with _atomic_path(path) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)


def _read_npz(path):
    import numpy as np

    path = Path(path)
    if not path.is_file() or path.stat().st_size > _MAX_BUNDLE_BYTES:
        raise ValueError("prediction/volume bundle is missing or exceeds the 2 GiB file limit")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if sum(entry.file_size for entry in entries) > _MAX_BUNDLE_BYTES:
                raise ValueError("uncompressed NPZ arrays exceed the 2 GiB limit")
            if len({entry.filename for entry in entries}) != len(entries):
                raise ValueError("NPZ contains duplicate array members")
    except zipfile.BadZipFile as exc:
        raise ValueError("prediction/volume bundle must be a valid NPZ archive") from exc
    with np.load(path, allow_pickle=False) as bundle:
        arrays = {key: bundle[key] for key in bundle.files}
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("object arrays are not supported")
    return arrays


def _numeric(value, name):
    import numpy as np

    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a real numeric array")
    return array


def _prediction_values(batch):
    import numpy as np

    if not isinstance(batch, ReconstructionBatch):
        raise ValueError("predictions must be a ReconstructionBatch")
    values, views = {}, []
    for index, view in enumerate(batch.views):
        for name in ("depth", "confidence", "pointmap", "valid_mask", "world_from_camera"):
            value = getattr(view, name)
            if value is not None:
                values[f"view_{index}_{name}"] = _numeric(value, name)
        camera = view.intrinsics
        if camera is not None:
            values[f"view_{index}_intrinsics"] = np.asarray([
                [camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0],
            ], dtype=np.float64)
        views.append({
            "image_id": view.image_id, "width": view.width, "height": view.height,
            "depth_frame": view.depth_frame.value,
            "pointmap_frame": view.pointmap_frame.value,
            "depth_convention": view.depth_convention.value,
            "camera_model": None if camera is None else camera.model,
            "distortion": () if camera is None else camera.distortion,
        })
    metadata = {
        "schema_version": PREDICTION_VERSION, "backend": batch.backend,
        "coordinate_frame": batch.coordinate_frame.value, "length_unit": batch.length_unit.value,
        "metadata": dict(batch.metadata), "views": views,
    }
    values["metadata_json"] = np.asarray(_json_bytes(metadata).decode("utf-8"))
    return values


def save_prediction_bundle(batch: ReconstructionBatch, path: str | Path) -> Path:
    """Atomically save a self-describing numeric NPZ; the parent must exist."""
    path = Path(path)
    _write_npz(path, _prediction_values(batch))
    return path


def load_prediction_bundle(path: str | Path, *, metadata: Mapping | None = None):
    """Read native bundles or the existing model-smoke numeric NPZ format.

    Legacy NPZ requires explicit backend, coordinate_frame, length_unit,
    depth_convention and ordered image_ids in ``metadata``. Optional nested
    ``metadata`` carries the model revision and other provenance. No unit or
    physical-scale validation is inferred from an NPZ filename.
    """
    arrays = _read_npz(path)
    embedded = arrays.pop("metadata_json", None)
    if embedded is not None:
        if metadata is not None:
            raise ValueError("external metadata is only accepted for legacy prediction bundles")
        if embedded.shape != () or embedded.dtype.kind not in "US":
            raise ValueError("metadata_json must be one UTF-8 string")
        metadata = json.loads(embedded.item())
        if not isinstance(metadata, dict):
            raise ValueError("prediction metadata must be a JSON object")
        if metadata.get("schema_version") != PREDICTION_VERSION:
            raise ValueError("unsupported prediction bundle schema")
        views = metadata.get("views")
    else:
        if not isinstance(metadata, Mapping):
            raise ValueError("legacy prediction NPZ requires explicit metadata")
        required = {"backend", "coordinate_frame", "length_unit", "depth_convention", "image_ids"}
        if not required.issubset(metadata):
            raise ValueError(f"legacy metadata requires {sorted(required)}")
        if not isinstance(metadata["image_ids"], (list, tuple)) or not metadata["image_ids"]:
            raise ValueError("legacy image_ids must be a nonempty ordered list")
        views = [{"image_id": image_id, "depth_frame": "camera", "pointmap_frame": "world",
                  "depth_convention": metadata["depth_convention"], "camera_model": "PINHOLE"}
                 for image_id in metadata["image_ids"]]
    if not isinstance(views, list) or not views:
        raise ValueError("prediction metadata must contain nonempty views")
    if not {"backend", "coordinate_frame", "length_unit"}.issubset(metadata):
        raise ValueError("prediction metadata requires backend, coordinate_frame and length_unit")
    predictions, consumed = [], set()
    for index, info in enumerate(views):
        if not isinstance(info, Mapping) or not {
            "image_id", "depth_frame", "pointmap_frame", "depth_convention",
        }.issubset(info):
            raise ValueError("prediction view metadata requires explicit identities and frames")
        prefix = f"view_{index}_"
        data = {name: _numeric(arrays[prefix + name], name)
                for name in ("depth", "confidence", "pointmap", "valid_mask",
                             "world_from_camera", "intrinsics") if prefix + name in arrays}
        consumed.update(prefix + name for name in data)
        depth = data.get("depth")
        if depth is None or depth.ndim != 2 or min(depth.shape) <= 0:
            raise ValueError("each prediction requires a nonempty HxW depth array")
        height, width = depth.shape
        if info.get("width", width) != width or info.get("height", height) != height:
            raise ValueError("prediction metadata dimensions disagree with its depth array")
        matrix = data.pop("intrinsics", None)
        camera = None
        if matrix is not None:
            if matrix.shape != (3, 3) or any(
                float(matrix[i, j]) != expected
                for i, j, expected in ((0, 1, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (2, 2, 1))
            ):
                raise ValueError("intrinsics must be a 3x3 zero-skew pinhole matrix")
            camera = CameraIntrinsics(
                matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2], width, height,
                model=info.get("camera_model", "PINHOLE"), distortion=info.get("distortion", ()),
            )
        predictions.append(ViewPrediction(
            image_id=info["image_id"], width=width, height=height, intrinsics=camera,
            depth_frame=info["depth_frame"], pointmap_frame=info["pointmap_frame"],
            depth_convention=info["depth_convention"], **data,
        ))
    if set(arrays) != consumed:
        raise ValueError("prediction NPZ contains unexpected arrays or undeclared views")
    return ReconstructionBatch(
        backend=metadata["backend"], coordinate_frame=metadata["coordinate_frame"],
        length_unit=metadata["length_unit"], views=tuple(predictions),
        metadata=metadata.get("metadata", {}),
    )


def _batch_fingerprint(batch):
    digest = hashlib.sha256()
    for name, value in sorted(_prediction_values(batch).items()):
        digest.update(_json_bytes([name, value.dtype.str, value.shape]))
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


@contextmanager
def _task_lock(root):
    """OS locks release after crashes; never unlink a live lock inode."""
    path = _artifact(root, ".pipeline.lock")
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("pipeline lock must be a regular file")
        if os.name == "nt":
            import msvcrt

            if os.fstat(descriptor).st_size == 0:
                os.write(descriptor, b"0")
            os.lseek(descriptor, 0, os.SEEK_SET)
            try:
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("another process is running this object task") from exc
        else:
            import fcntl

            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("another process is running this object task") from exc
        yield
    finally:
        os.close(descriptor)


def _align_predictions(batch, job):
    ids = tuple(view.image_id for view in batch.views)
    expected = tuple(view.image_id for view in job.views)
    paths = tuple(str(view.image.path) for view in job.views)
    if ids not in (expected, paths):
        raise ValueError("prediction image identities and ordering must match the object manifest")
    expected_hashes = tuple(view.image.sha256 for view in job.views)
    supplied = batch.metadata.get("input_sha256")
    if supplied is not None and tuple(supplied) != expected_hashes:
        raise ValueError("prediction input_sha256 does not match the manifest images")
    supplied_order = batch.metadata.get("input_order")
    if supplied_order is not None and tuple(supplied_order) not in (expected, paths):
        raise ValueError("prediction input_order does not match the manifest images")
    return replace(batch, views=tuple(
        replace(view, image_id=image_id)
        for view, image_id in zip(batch.views, expected, strict=True)
    ))


def _prepare_object_batch(batch, job):
    import numpy as np

    has_masks = any(view.mask is not None for view in job.views)
    mappings = None
    if has_masks:
        if "pixel_mappings" in batch.metadata:
            from printforge.foundation_models.pixel_mapping import validate_pixel_mapping

            declared = batch.metadata["pixel_mappings"]
            if not isinstance(declared, (tuple, list)) or len(declared) != len(job.views):
                raise ValueError("pixel_mappings must contain one ordered mapping per input view")
            # A supplied mapping always takes priority over a pixel-grid label.
            # Validate the complete list, including any view without an object mask,
            # so malformed/reordered entries cannot fall back to identity alignment.
            mappings = [validate_pixel_mapping(
                mapping, source_index=index, source_sha256=source.image.sha256,
                source_size_wh=(source.image.width, source.image.height),
                output_size_wh=(view.width, view.height),
            ) for index, (mapping, view, source) in enumerate(
                zip(declared, batch.views, job.views, strict=True)
            )]
        elif batch.metadata.get("pixel_grid") != "original":
            raise ValueError(
                "object masks require verified pixel_mappings or explicit prediction metadata "
                "pixel_grid='original'; equal image dimensions alone do not prove an "
                "identity pixel transform"
            )
    views, mask_counts = [], []
    for index, (view, source) in enumerate(zip(batch.views, job.views, strict=True)):
        if source.mask is not None:
            from PIL import Image

            source_size = (source.image.width, source.image.height)
            output_size = (view.width, view.height)
            if mappings is None and output_size != source_size:
                raise ValueError("object masks require the original prediction pixel grid; "
                                 "unknown model resize/crop transforms are not supported")
            with Image.open(source.mask.path) as image:
                source_mask = np.array(image)
            mapping = None if mappings is None else mappings[index]
            if mapping is None:
                mask = source_mask != 0
                sampled_source_foreground = int(mask.sum())
                sampled_source_pixels = int(mask.size)
            else:
                from printforge.foundation_models.pixel_mapping import apply_pixel_mapping

                mask = apply_pixel_mapping(
                    source_mask, mapping, source_index=index,
                    source_sha256=source.image.sha256,
                    source_size_wh=source_size, output_size_wh=output_size,
                )
                unique_y = np.unique(mapping["source_y"])
                unique_x = np.unique(mapping["source_x"])
                sampled_source_foreground = int(np.count_nonzero(
                    source_mask[np.ix_(unique_y, unique_x)]
                ))
                sampled_source_pixels = int(len(unique_y) * len(unique_x))
            prior = np.ones(mask.shape, dtype=bool) if view.valid_mask is None else np.asarray(
                view.valid_mask
            )
            if not np.all((prior == 0) | (prior == 1)):
                raise ValueError("prediction valid_mask must contain only boolean or 0/1 values")
            prior = prior.astype(bool)
            retained = mask & prior
            view = replace(view, valid_mask=retained)
            mask_counts.append({
                "image_id": view.image_id, "source_index": index,
                "source_image_sha256": source.image.sha256,
                "source_mask_sha256": source.mask.sha256,
                "source_size_wh": source_size, "output_size_wh": output_size,
                "alignment": ("validated_pixel_mapping" if mapping is not None
                              else "declared_original_grid"),
                "mapping_sha256": None if mapping is None else mapping["mapping_sha256"],
                "source_foreground_pixels": int(np.count_nonzero(source_mask)),
                "sampled_source_pixels": sampled_source_pixels,
                "sampled_source_foreground_pixels": sampled_source_foreground,
                "mapped_foreground_pixels": int(mask.sum()),
                "model_valid_pixels": int(prior.sum()),
                "retained_valid_pixels": int(retained.sum()),
                "model_invalid_foreground_pixels": int((mask & ~prior).sum()),
                "excluded_model_valid_pixels": int((prior & ~mask).sum()),
                "mapped_foreground_sha256": hashlib.sha256(
                    mask.astype(np.uint8).tobytes(order="C")
                ).hexdigest(),
                "retained_valid_sha256": hashlib.sha256(
                    retained.astype(np.uint8).tobytes(order="C")
                ).hexdigest(),
                "empty_after_mapping": not bool(mask.any()),
                "empty_after_model_intersection": not bool(retained.any()),
            })
        views.append(view)
    metadata = dict(batch.metadata)
    metadata["metric_scale_verified"] = False
    audit = {"mode": job.mode, "object_masks": mask_counts,
             "metric_scale_verified": False, "independent_scale_validation": "not_performed",
             "reference_assisted_benchmark": job.mode == "reference_assisted_benchmark",
             "mask_alignment": {
                 "pixel_grid": batch.metadata.get("pixel_grid") if has_masks else None,
                 "identity_transform_source": (
                     "prediction_metadata_declaration" if has_masks and mappings is None else None
                 ),
                 "original_dimensions_checked": has_masks,
                 "prediction_dimensions_checked": has_masks,
                 "recorded_mapping_identity_checked": mappings is not None,
                 "validated_pixel_mappings": mappings,
                 "verification_scope": (
                     "record_schema_bounds_input_identity_and_checksums"
                     if mappings is not None else
                     "declared_identity_and_dimensions" if has_masks else None
                 ),
                 "independent_transform_verification": False,
                 "raw_predictions_mutated": False,
             }}
    if job.scale is not None:
        by_id = {view.image_id: view for view in views}
        first, second = (by_id[image_id] for image_id in job.scale.image_ids)
        if first.world_from_camera is None or second.world_from_camera is None:
            raise ValueError("baseline scaling requires both predicted camera poses")
        distance = math.dist(tuple(row[3] for row in first.world_from_camera[:3]),
                             tuple(row[3] for row in second.world_from_camera[:3]))
        if not math.isfinite(distance) or distance <= 1e-12:
            raise ValueError("predicted camera baseline must be finite and nonzero")
        factor = job.scale.baseline_m / distance
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("baseline scale factor must be finite and positive")
        scaled = []
        for view in views:
            pose = view.world_from_camera
            if pose is None:
                raise ValueError("baseline scaling requires a pose for every prediction")
            pose = tuple(tuple(value * factor if c == 3 and r < 3 else value
                               for c, value in enumerate(row)) for r, row in enumerate(pose))
            scaled.append(replace(
                view, depth=np.asarray(view.depth, dtype=np.float64) * factor,
                pointmap=(None if view.pointmap is None else
                          np.asarray(view.pointmap, dtype=np.float64) * factor),
                world_from_camera=pose,
            ))
        views = scaled
        audit["baseline_alignment"] = {
            "image_ids": job.scale.image_ids, "measured_baseline_m": job.scale.baseline_m,
            "predicted_baseline_source_units": distance, "scale_to_metre": factor,
            "source_length_unit": batch.length_unit.value,
            "measurement_source": job.scale.measurement_source,
            "validation": "supplied_scalar_constraint_not_independent_geometry_validation",
        }
        unit = LengthUnit.METER
    else:
        unit = batch.length_unit
    metadata["object_preparation"] = audit
    return replace(batch, views=tuple(views), length_unit=unit, metadata=metadata), audit


def _save_volume(volume, path):
    import numpy as np

    values = volume.items()
    _write_npz(path, {
        "indices": np.asarray([index for index, _ in values], dtype=np.int64).reshape(-1, 3),
        "distances": np.asarray([value.signed_distance for _, value in values], dtype=np.float64),
        "weights": np.asarray([value.weight for _, value in values], dtype=np.float64),
    })


def _load_volume(path, config):
    import numpy as np

    arrays = _read_npz(path)
    if set(arrays) != {"indices", "distances", "weights"}:
        raise ValueError("invalid volume bundle arrays")
    indices, distances, weights = (arrays[key] for key in ("indices", "distances", "weights"))
    if (indices.ndim != 2 or indices.shape[1:] != (3,) or indices.dtype.kind not in "iu"
            or distances.shape != (len(indices),) or weights.shape != (len(indices),)
            or len(set(map(tuple, indices))) != len(indices)
            or not np.all(np.isfinite(distances)) or not np.all(np.isfinite(weights))
            or np.any(weights <= 0) or np.any(weights > config.max_weight)
            or np.any(np.abs(distances) > config.truncation_m)):
        raise ValueError("invalid sparse volume bundle")
    volume = WeightedTSDF(config.truncation_m, config.max_weight,
                          grid=VoxelGrid(config.voxel_size_m, config.origin_m))
    volume.integrate(TSDFObservation(tuple(index), distance, weight)
                     for index, distance, weight in zip(indices, distances, weights, strict=True))
    return volume


def _cache_valid(root, stage, record, expected_key):
    if record.get("status") != "completed" or record.get("key") != expected_key:
        return False
    artifacts = record.get("artifacts", {})
    allowed = _REQUIRED[stage] | _OPTIONAL.get(stage, set())
    if not isinstance(artifacts, dict) or not _REQUIRED[stage].issubset(artifacts):
        return False
    if not set(artifacts).issubset(allowed):
        raise ValueError("state contains unexpected or unsafe artifact filenames")
    for name, info in artifacts.items():
        path = _artifact(root, name)
        if (not path.is_file() or path.stat().st_size != info.get("size_bytes")
                or _sha256(path) != info.get("sha256")):
            return False
    return True


def _mesh_stage(root, config):
    import numpy as np

    def save_arrays(mesh, name):
        _write_npz(_artifact(root, name), {
            "vertices": np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3),
            "faces": np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3),
        })

    volume = _load_volume(_artifact(root, "fusion.npz"), config)
    mesh = extract_surface(volume, min_weight=config.min_weight)
    raw_topology = asdict(analyze_triangle_mesh(mesh.vertices, mesh.faces, area_epsilon=0.0))
    save_arrays(mesh, "raw_mesh.npz")
    split_report = None
    if config.split_vertex_fans:
        derived = split_vertex_fans(mesh)
        mesh, split_report = derived.mesh, asdict(derived.report)
    topology = asdict(analyze_triangle_mesh(mesh.vertices, mesh.faces, area_epsilon=0.0))
    save_arrays(mesh, "mesh.npz")
    exportable = bool(mesh.faces) and not any(topology[key] for key in (
        "degenerate_face_count", "duplicate_face_count", "inconsistent_winding_edge_count",
        "non_manifold_edge_count", "non_manifold_vertex_count",
    ))
    artifacts = set(_REQUIRED["mesh"])
    obj_path = _artifact(root, "mesh.obj")
    if exportable:
        with _atomic_path(obj_path) as temporary:
            write_obj(mesh, temporary)
        artifacts.add("mesh.obj")
    else:
        obj_path.unlink(missing_ok=True)
    _write_json(_artifact(root, "mesh.json"), {
        "raw_topology": raw_topology, "topology": topology,
        "vertex_fan_split": split_report, "obj_exported": exportable,
        "length_unit": "meter", "geometry_or_holes_repaired": False,
        "export_rejection": None if exportable else "empty_or_nonmanifold_surface",
        "printability_verified": False,
    })
    return artifacts


def run_object_job(
    job: ObjectJob | str | Path,
    output: str | Path,
    *,
    config: PipelineConfig | None = None,
    prediction_npz: str | Path | None = None,
    prediction_metadata: Mapping | None = None,
    predictions: ReconstructionBatch | None = None,
    adapter=None,
    adapter_config: Mapping | None = None,
    adapter_identity: Mapping | None = None,
) -> dict[str, Any]:
    """Run or resume prediction -> fusion -> mesh -> report for one object job.

    Exactly one prediction source is required. Injected adapters require an
    explicit JSON identity (including checkpoint/code revisions when relevant).
    Exceptions persist a failed checkpoint and failure report before reraising.
    A retry reuses only completed, hashed stages with matching inputs/config.
    Changing fusion/mesh settings preserves the expensive raw prediction cache.
    """
    job = load_object_job(job) if not isinstance(job, ObjectJob) else job
    job.verify_inputs()
    config = PipelineConfig() if config is None else config
    if not isinstance(config, PipelineConfig):
        raise ValueError("config must be a PipelineConfig")
    if sum(value is not None for value in (prediction_npz, predictions, adapter)) != 1:
        raise ValueError("provide exactly one of prediction_npz, predictions, or adapter")
    if prediction_metadata is not None and prediction_npz is None:
        raise ValueError("prediction_metadata requires prediction_npz")
    if adapter is None and (adapter_config is not None or adapter_identity is not None):
        raise ValueError("adapter options require an adapter")
    if adapter is not None and (not isinstance(adapter_identity, Mapping) or not adapter_identity):
        raise ValueError("an injected adapter requires an explicit nonempty adapter_identity")
    options = json.loads(_json_bytes(dict(adapter_config or {})))
    identity = json.loads(_json_bytes(dict(adapter_identity or {})))
    root = Path(output).absolute()
    if root.is_symlink():
        raise ValueError("the output directory must not be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    source_path = None if prediction_npz is None else Path(prediction_npz).resolve(strict=True)
    if source_path is not None and source_path.parent == root:
        raise ValueError("external prediction input must be outside the task output directory")
    images = [{"image_id": view.image_id, "path": view.image.relative_path,
               "sha256": view.image.sha256,
               "intrinsics": None if view.intrinsics is None else asdict(view.intrinsics)}
              for view in job.views]
    if source_path is not None:
        source = {"kind": "external_npz", "sha256": _sha256(source_path),
                  "metadata": prediction_metadata}
    elif predictions is not None:
        source = {"kind": "supplied_batch", "sha256": _batch_fingerprint(predictions)}
    else:
        source = {"kind": "adapter", "identity": identity, "config": options}
    engine = _engine_identity()
    prediction_key = _key([PIPELINE_VERSION, engine["sha256"], "prediction", images, source])
    with _task_lock(root):
        reserved = set().union(*_REQUIRED.values(), *_OPTIONAL.values())
        for name in reserved:
            _artifact(root, name)
        state_path = _artifact(root, "state.json")
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if (state.get("schema_version") != PIPELINE_VERSION
                    or state.get("job_id") != job.job_id
                    or state.get("object_id") != job.object_id):
                raise ValueError("output belongs to a different job/object or pipeline version")
            if not isinstance(state.get("stages"), dict):
                raise ValueError("invalid task state")
        else:
            if any(_artifact(root, name).exists() for name in reserved):
                raise ValueError("output has pipeline artifacts without a state; "
                                 "use a new directory")
            state = {"schema_version": PIPELINE_VERSION, "job_id": job.job_id,
                     "object_id": job.object_id, "stages": {}}
        state.update(status="running", job_fingerprint=job.fingerprint,
                     config_sha256=_key(asdict(config)), engine=engine)
        reused, upstream_changed = [], False
        for stage in _STAGES:
            job.verify_inputs()
            if stage == "prediction":
                stage_key = prediction_key
            elif stage == "fusion":
                stage_key = _key([PIPELINE_VERSION, engine["sha256"], stage,
                                  state["stages"]["prediction"]["artifacts"],
                                  config.fusion_dict(), job.fingerprint])
            elif stage == "mesh":
                stage_key = _key([PIPELINE_VERSION, engine["sha256"], stage,
                                  state["stages"]["fusion"]["artifacts"],
                                  config.min_weight, config.split_vertex_fans])
            else:
                stage_key = _key([PIPELINE_VERSION, engine["sha256"], stage,
                                  job.to_dict(), asdict(config),
                                  {name: state["stages"][name]["key"] for name in _STAGES[:-1]}])
            old = state["stages"].get(stage, {})
            if not upstream_changed and _cache_valid(root, stage, old, stage_key):
                reused.append(stage)
                continue
            upstream_changed = True
            for downstream in _STAGES[_STAGES.index(stage) + 1:]:
                if downstream in state["stages"]:
                    state["stages"][downstream]["status"] = "pending"
            record = {"status": "running", "key": stage_key,
                      "attempts": old.get("attempts", 0) + 1, "artifacts": {}}
            state["stages"][stage] = record
            state["active_stage"] = stage
            _write_json(state_path, state)
            _write_json(_artifact(root, "report.json"), {
                "schema_version": PIPELINE_VERSION, "status": "running", "job_id": job.job_id,
                "object_id": job.object_id, "active_stage": stage, "usable_mesh": False,
                "physical_scale_verified": False, "printability_verified": False,
            })
            started = time.perf_counter()
            try:
                artifacts = _REQUIRED[stage]
                if stage == "prediction":
                    if source_path is not None:
                        if _sha256(source_path) != source["sha256"]:
                            raise ValueError("prediction input changed while starting the task")
                        batch = load_prediction_bundle(source_path, metadata=prediction_metadata)
                        if _sha256(source_path) != source["sha256"]:
                            raise ValueError("prediction input changed while reading it")
                    elif predictions is not None:
                        batch = predictions
                        if _batch_fingerprint(batch) != source["sha256"]:
                            raise ValueError("supplied predictions changed while starting the task")
                    else:
                        kwargs = {"config": options}
                        cameras = tuple(view.intrinsics for view in job.views)
                        if any(camera is not None for camera in cameras):
                            if not all(camera is not None for camera in cameras):
                                raise ValueError("adapter inference requires calibration for all "
                                                 "views or none")
                            kwargs["camera_intrinsics"] = cameras
                        batch = adapter.predict(tuple(view.image.path for view in job.views),
                                                **kwargs)
                    batch = _align_predictions(batch, job)
                    job.verify_inputs()
                    save_prediction_bundle(batch, _artifact(root, "predictions.npz"))
                    if (predictions is not None
                            and _batch_fingerprint(predictions) != source["sha256"]):
                        raise ValueError("supplied predictions changed while saving their snapshot")
                    _write_json(_artifact(root, "prediction.json"), {
                        "source": source, "backend": batch.backend, "view_count": len(batch.views),
                        "adapter_predict_executed": adapter is not None,
                        "input_hashes_present_in_prediction": "input_sha256" in batch.metadata,
                        "model_metadata": dict(batch.metadata),
                    })
                elif stage == "fusion":
                    batch = load_prediction_bundle(_artifact(root, "predictions.npz"))
                    batch, preparation = _prepare_object_batch(batch, job)
                    volume = WeightedTSDF(config.truncation_m, config.max_weight,
                                          grid=VoxelGrid(config.voxel_size_m, config.origin_m))
                    report = integrate_reconstruction_batch(
                        volume, batch, method=config.method, stride=config.fusion_stride,
                        max_depth_m=config.max_depth_m, voxel_bounds=config.voxel_bounds,
                        max_voxels=config.max_voxels,
                        absolute_tolerance=config.absolute_tolerance_m,
                        relative_tolerance=config.relative_tolerance,
                    )
                    _save_volume(volume, _artifact(root, "fusion.npz"))
                    _write_json(_artifact(root, "fusion.json"), {
                        "fusion": asdict(report), "object_preparation": preparation,
                    })
                elif stage == "mesh":
                    artifacts = _mesh_stage(root, config)
                else:
                    def read(name):
                        return json.loads(_artifact(root, name).read_text(encoding="utf-8"))

                    mesh_report = read("mesh.json")
                    report = {
                        "schema_version": PIPELINE_VERSION, "status": "completed",
                        "job_id": job.job_id, "object_id": job.object_id, "mode": job.mode,
                        "job": job.to_dict(), "config": asdict(config), "engine": engine,
                        "prediction": read("prediction.json"), "fusion": read("fusion.json"),
                        "mesh": mesh_report, "usable_mesh": mesh_report["obj_exported"],
                        "usable_mesh_meaning": "nonempty_manifold_OBJ_export_only",
                        "physical_scale_verified": False, "printability_verified": False,
                        "whole_object_coverage_verified": False,
                        "surface_accuracy_verified": False,
                        "reference_assisted_benchmark": job.mode == "reference_assisted_benchmark",
                        "artifacts": {name: state["stages"][name]["artifacts"]
                                      for name in _STAGES[:-1]},
                        "limitations": [
                            "CPU reference pipeline; no reconstruction-quality acceptance implied",
                            "Unseen regions are not filled and holes are not repaired",
                            "Watertight index topology alone does not establish printability",
                            "Supplied camera baseline is a constraint, not independent validation",
                        ],
                    }
                    _write_json(_artifact(root, "report.json"), report)
                job.verify_inputs()
                record.update(status="completed", elapsed_seconds=time.perf_counter() - started,
                              artifacts={name: {"sha256": _sha256(_artifact(root, name)),
                                                "size_bytes": _artifact(root, name).stat().st_size}
                                         for name in sorted(artifacts)})
                _write_json(state_path, state)
            except BaseException as exc:
                record.update(status="failed", elapsed_seconds=time.perf_counter() - started,
                              error={"type": type(exc).__name__, "message": str(exc)})
                state.update(status="failed", failed_stage=stage)
                _write_json(state_path, state)
                _write_json(_artifact(root, "report.json"), {
                    "schema_version": PIPELINE_VERSION, "status": "failed", "job_id": job.job_id,
                    "object_id": job.object_id, "failed_stage": stage, "error": record["error"],
                    "usable_mesh": False, "physical_scale_verified": False,
                    "printability_verified": False,
                })
                raise
        state.update(status="completed", active_stage=None)
        state.pop("failed_stage", None)
        _write_json(state_path, state)
        result = json.loads(_artifact(root, "report.json").read_text(encoding="utf-8"))
        result["cache"] = {"reused_stages": reused, "executed_stages": [
            stage for stage in _STAGES if stage not in reused
        ]}
        return result
