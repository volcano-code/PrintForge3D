"""Validated, local single-object inputs for the reconstruction pipeline.

The manifest declares how calibration inputs were obtained; it cannot verify
that assertion. A measured baseline is an input constraint, never independent
physical-scale certification. Files are bound by bytes and manifest-relative
paths. Image decoding requires Pillow, imported only when a job is loaded.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Real
from pathlib import Path, PurePosixPath
from re import fullmatch
from typing import Any

from printforge.foundation_models.contracts import CameraIntrinsics

OBJECT_JOB_SCHEMA_VERSION = "printforge-object-job-v1"
_MODES = {"rgb_only", "measured_baseline", "reference_assisted_benchmark"}


def _object(value: Any, name: str, *, required: set[str], optional=()) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    missing = required - value.keys()
    unknown = value.keys() - required - set(optional)
    if missing:
        raise ValueError(f"{name} is missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {', '.join(sorted(unknown))}")
    return value


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise ValueError(f"{name} must be a 1-128 character identifier using letters, digits, ._-")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{name} must be finite{' and positive' if positive else ''}")
    return result


def _resolved_input(root: Path, relative_path: Any) -> Path:
    name = _text(relative_path, "input path")
    path = PurePosixPath(name)
    if (name != relative_path or path.is_absolute() or ".." in path.parts
            or "\\" in name or "\x00" in name or ":" in name):
        raise ValueError("input paths must be relative POSIX paths within the manifest directory")
    resolved = (root / name).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("input path escapes the manifest directory")
    if not resolved.is_file():
        raise ValueError(f"input must be a regular file: {name}")
    return resolved


def _file_digest(path: Path) -> tuple[str, int]:
    digest = sha256()
    count = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            count += len(chunk)
    return digest.hexdigest(), count


@dataclass(frozen=True)
class InputFile:
    """One immutable input snapshot; ``path`` is the resolved local file."""

    path: Path
    relative_path: str
    sha256: str
    size_bytes: int
    width: int | None = None
    height: int | None = None

    def to_dict(self) -> dict:
        result = {
            "path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }
        if self.width is not None:
            result.update(width=self.width, height=self.height)
        return result


@dataclass(frozen=True)
class ObjectView:
    image_id: str
    image: InputFile
    mask: InputFile | None = None
    intrinsics: CameraIntrinsics | None = None

    def to_dict(self) -> dict:
        result = {"image_id": self.image_id, "image": self.image.to_dict()}
        if self.mask is not None:
            result["mask"] = self.mask.to_dict()
        if self.intrinsics is not None:
            result["intrinsics"] = asdict(self.intrinsics)
        return result


@dataclass(frozen=True)
class CameraBaseline:
    """Declared camera-centre distance, not an independently verified length."""

    image_ids: tuple[str, str]
    baseline_m: float
    measurement_source: str
    evidence_file: InputFile | None = None

    def to_dict(self) -> dict:
        result = {
            "method": "camera_baseline",
            "image_ids": list(self.image_ids),
            "baseline_m": self.baseline_m,
            "measurement_source": self.measurement_source,
        }
        if self.evidence_file is not None:
            result["evidence_file"] = self.evidence_file.to_dict()
        return result


@dataclass(frozen=True)
class ObjectJob:
    """Loaded job. Absolute workspace paths are excluded from its fingerprint."""

    job_id: str
    object_id: str
    mode: str
    views: tuple[ObjectView, ...]
    scale: CameraBaseline | None
    manifest_path: Path
    manifest_sha256: str

    def _record(self) -> dict:
        return {
            "schema_version": OBJECT_JOB_SCHEMA_VERSION,
            "job_id": self.job_id,
            "object_id": self.object_id,
            "mode": self.mode,
            "views": [view.to_dict() for view in self.views],
            "scale": None if self.scale is None else self.scale.to_dict(),
            "provenance_assertion": "declared_by_manifest_not_independently_verified",
            "metric_scale_verified": False,
            "physical_scale_verified": False,
        }

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(
            self._record(), sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
        return sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {
            **self._record(),
            "manifest_sha256": self.manifest_sha256,
            "fingerprint": self.fingerprint,
        }

    def verify_inputs(self) -> None:
        """Fail before execution if any loaded path, file bytes or manifest changed.

        This check binds a loaded snapshot; it is not a filesystem lock. A
        runner should check again after reading model inputs for its report.
        """
        digest, _ = _file_digest(self.manifest_path)
        if digest != self.manifest_sha256:
            raise ValueError("object manifest changed after validation")
        root = self.manifest_path.parent
        inputs = [view.image for view in self.views]
        inputs.extend(view.mask for view in self.views if view.mask is not None)
        if self.scale is not None and self.scale.evidence_file is not None:
            inputs.append(self.scale.evidence_file)
        for item in inputs:
            path = _resolved_input(root, item.relative_path)
            if path != item.path or _file_digest(path) != (item.sha256, item.size_bytes):
                raise ValueError(f"input changed after validation: {item.relative_path}")


def _input_file(root: Path, name: Any, *, image: bool = False, mask: bool = False) -> InputFile:
    path = _resolved_input(root, name)
    relative_path = PurePosixPath(name).as_posix()
    if not image and not mask:
        digest, size = _file_digest(path)
        if size == 0:
            raise ValueError("measurement evidence_file must not be empty")
        return InputFile(path, relative_path, digest, size)
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise RuntimeError("object input validation requires Pillow (public-data extra)") from exc
    raw = path.read_bytes()
    try:
        with Image.open(BytesIO(raw)) as pixels:
            if getattr(pixels, "n_frames", 1) != 1:
                raise ValueError(f"input image must contain exactly one frame: {name}")
            if pixels.getexif().get(274, 1) != 1:
                raise ValueError(
                    "input images must have identity EXIF orientation; "
                    "orient pixels, masks and calibration together before loading"
                )
            pixels.load()
            width, height = pixels.size
            if mask:
                if pixels.mode not in ("1", "L"):
                    raise ValueError("object mask must be a grayscale binary image (mode L or 1)")
                colors = pixels.getcolors(maxcolors=3)
                values = set() if colors is None else {value for _, value in colors}
                if not values or not (values <= {0, 1} or values <= {0, 255}):
                    raise ValueError("object mask must contain only binary 0/1 or 0/255 values")
                if not values - {0}:
                    raise ValueError("object mask must contain foreground pixels")
            else:
                # Exercise the exact RGB conversion used by reconstruction,
                # without rewriting or silently rotating the original input.
                with pixels.convert("RGB") as rgb:
                    rgb.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"cannot decode input image: {name}") from exc
    return InputFile(path, relative_path, sha256(raw).hexdigest(), len(raw), width, height)


def _camera(value: Any, image: InputFile) -> CameraIntrinsics:
    values = _object(
        value, "intrinsics", required={"fx", "fy", "cx", "cy", "width", "height"},
        optional={"model", "distortion"},
    )
    for key in ("fx", "fy", "cx", "cy"):
        _number(values[key], f"intrinsics.{key}", positive=key in ("fx", "fy"))
    distortion = values.get("distortion", [])
    if not isinstance(distortion, list):
        raise ValueError("intrinsics.distortion must be an array")
    coefficients = tuple(_number(value, "distortion coefficient") for value in distortion)
    camera = CameraIntrinsics(**{**values, "distortion": coefficients})
    if camera.model != "PINHOLE" or any(coefficients):
        raise ValueError("object jobs require undistorted PINHOLE intrinsics")
    if (camera.width, camera.height) != (image.width, image.height):
        raise ValueError("intrinsics dimensions must match the original image")
    return camera


def _unique_json_object(pairs) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON value is not allowed: {value}")


def load_object_job(manifest_path: Path | str) -> ObjectJob:
    """Load a strict local JSON manifest and snapshot all declared input bytes.

    At least two distinct image contents are required. Optional masks are
    binary foreground masks on the original, already oriented pixel grid.
    ``rgb_only`` allows camera intrinsics but no metric baseline constraint.
    Both baseline modes require a declared camera-centre length and provenance.
    The chosen mode explicitly distinguishes independent measurement from
    reference-derived benchmark inputs. That label is the caller's assertion,
    not a test of real-world measurement independence.
    """
    path = Path(manifest_path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("object manifest must be a regular JSON file")
    raw = path.read_bytes()
    try:
        document = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_json_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("object manifest must be valid UTF-8 JSON") from exc
    document = _object(
        document, "object manifest",
        required={"schema_version", "job_id", "object_id", "mode", "views"}, optional={"scale"},
    )
    if document["schema_version"] != OBJECT_JOB_SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {OBJECT_JOB_SCHEMA_VERSION}")
    job_id = _identifier(document["job_id"], "job_id")
    object_id = _identifier(document["object_id"], "object_id")
    mode = document["mode"]
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"mode must be one of {', '.join(sorted(_MODES))}")
    if not isinstance(document["views"], list) or len(document["views"]) < 2:
        raise ValueError("views must contain at least two image records")
    views = []
    ids, images, digests = set(), set(), set()
    for entry in document["views"]:
        entry = _object(
            entry, "view", required={"image_id", "image"}, optional={"mask", "intrinsics"},
        )
        image_id = _identifier(entry["image_id"], "image_id")
        if image_id in ids:
            raise ValueError("image_id values must be unique")
        image = _input_file(path.parent, entry["image"], image=True)
        if image.path in images or image.sha256 in digests:
            raise ValueError("each view must use distinct image files and image contents")
        mask = None if "mask" not in entry else _input_file(path.parent, entry["mask"], mask=True)
        if mask is not None and (mask.width, mask.height) != (image.width, image.height):
            raise ValueError("object mask dimensions must match the original image")
        camera = None if "intrinsics" not in entry else _camera(entry["intrinsics"], image)
        views.append(ObjectView(image_id, image, mask, camera))
        ids.add(image_id)
        images.add(image.path)
        digests.add(image.sha256)
    scale = None
    if mode == "rgb_only":
        if "scale" in document:
            raise ValueError("rgb_only must omit scale; choose an explicit baseline mode")
    else:
        values = _object(
            document.get("scale"), "scale",
            required={"image_ids", "baseline_m", "measurement_source"}, optional={"evidence_file"},
        )
        pair = values["image_ids"]
        if (not isinstance(pair, list) or len(pair) != 2
                or any(not isinstance(item, str) or item not in ids for item in pair)
                or pair[0] == pair[1]):
            raise ValueError("scale.image_ids must name two distinct job views")
        scale = CameraBaseline(
            tuple(pair), _number(values["baseline_m"], "baseline_m", positive=True),
            _text(values["measurement_source"], "measurement_source"),
            None if "evidence_file" not in values else _input_file(
                path.parent, values["evidence_file"],
            ),
        )
    job = ObjectJob(job_id, object_id, mode, tuple(views), scale, path, sha256(raw).hexdigest())
    job.verify_inputs()
    return job
