"""Small, hash-verified selection of a real TUM RGB-D camera sequence.

The downloader retains the upstream archive in an explicit cache, extracts only
the pinned members, and never uses ``extractall``. Pillow is imported only when
depth images are decoded; core geometry and metadata utilities remain stdlib.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import socket
import ssl
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from math import acos, isfinite, sin, sqrt
from numbers import Integral
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from printforge.foundation_models.contracts import (
    CameraIntrinsics,
    CoordinateFrame,
    DepthConvention,
    LengthUnit,
    ReconstructionBatch,
    ViewPrediction,
    validate_world_from_camera,
)

_CACHE_SUBDIRECTORY = "tum-cabinet-v1"
_MAX_ARCHIVE_BYTES = 600_000_000
_MAX_EXPANDED_BYTES = 800_000_000
_MAX_MEMBER_BYTES = 2_000_000
_MAX_MEMBERS = 5000


def tum_manifest() -> dict[str, Any]:
    """Return a fresh copy of the shipped provenance/selection manifest."""
    source = files("printforge.datasets").joinpath("tum_cabinet_manifest.json")
    return json.loads(source.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class PublicRGBDFixture:
    root: Path
    rgb_paths: tuple[Path, ...]
    depth_paths: tuple[Path, ...]
    manifest: Mapping[str, Any]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_file(path: Path, specification: Mapping[str, Any]) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"fixture member is missing or is not a regular file: {path.name}")
    if path.stat().st_size != specification["size_bytes"]:
        raise ValueError(f"fixture member size mismatch: {path.name}")
    if _sha256(path) != specification["sha256"]:
        raise ValueError(f"fixture member SHA-256 mismatch: {path.name}")


def _safe_member_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (not name or "\\" in name or path.is_absolute() or ".." in path.parts
            or ":" in name or not path.parts):
        raise ValueError("archive contains an unsafe member path")
    return path


def _extract_selected(
    archive: Path,
    output: Path,
    *,
    archive_root: str,
    members: Mapping[str, Mapping[str, Any]],
) -> None:
    """Read a bounded tar stream and write only verified allowlisted files.

    The caller stages ``output`` in a temporary directory. Every archive entry,
    including unselected entries, is checked for dangerous type/path, excessive
    size/count, and duplicate name. Hash checks precede each selected file write.
    """
    found: set[str] = set()
    seen: set[str] = set()
    expanded = 0
    with tarfile.open(archive, mode="r|gz") as source:
        for count, entry in enumerate(source, start=1):
            path = _safe_member_path(entry.name)
            normalized = str(path)
            if count > _MAX_MEMBERS or normalized in seen:
                raise ValueError("archive has too many or duplicate members")
            seen.add(normalized)
            if path.parts[0] != archive_root:
                raise ValueError("archive contains an unexpected root")
            if not (entry.isfile() or entry.isdir()) or entry.issparse():
                raise ValueError("archive links, devices and sparse files are unsupported")
            if entry.size < 0 or entry.size > _MAX_MEMBER_BYTES:
                raise ValueError("archive member exceeds its size limit")
            expanded += entry.size
            if expanded > _MAX_EXPANDED_BYTES:
                raise ValueError("archive expanded data exceeds its size limit")
            relative = str(PurePosixPath(*path.parts[1:]))
            if relative not in members:
                continue
            if not entry.isfile():
                raise ValueError("selected archive member must be a regular file")
            expected = members[relative]
            if entry.size != expected["size_bytes"]:
                raise ValueError("selected archive member size mismatch")
            stream = source.extractfile(entry)
            if stream is None:
                raise ValueError("selected archive member cannot be read")
            payload = stream.read(_MAX_MEMBER_BYTES + 1)
            if hashlib.sha256(payload).hexdigest() != expected["sha256"]:
                raise ValueError("selected archive member SHA-256 mismatch")
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            found.add(relative)
    if found != set(members):
        raise ValueError("archive is missing a selected fixture member")


def _transient_download_error(error: BaseException) -> bool:
    if isinstance(error, ssl.SSLCertVerificationError):
        return False
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (408, 425, 429, 500, 502, 503, 504)
    if isinstance(error, urllib.error.URLError):
        return isinstance(error.reason, BaseException) and _transient_download_error(error.reason)
    if isinstance(error, socket.gaierror):
        return error.errno == socket.EAI_AGAIN
    return isinstance(error, (TimeoutError, ConnectionError, http.client.IncompleteRead))


def _download_attempt(
    destination: Path, specification: Mapping[str, Any], *, deadline: float
) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("archive download exceeded its shared 300-second budget")
    digest = hashlib.sha256()
    total = 0
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            connection = urllib.request.urlopen(specification["url"], timeout=min(45, remaining))
            with connection as response:
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("archive download exceeded its shared 300-second budget")
                    chunk = response.read(1024 * 1024)
                    if time.monotonic() >= deadline:
                        raise TimeoutError("archive download exceeded its shared 300-second budget")
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > min(_MAX_ARCHIVE_BYTES, specification["size_bytes"]):
                        raise ValueError("archive download exceeds its pinned size")
                    digest.update(chunk)
                    stream.write(chunk)
            if total != specification["size_bytes"]:
                raise ValueError("archive download size mismatch")
            if digest.hexdigest() != specification["sha256"]:
                raise ValueError("archive download SHA-256 mismatch")
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def _download_archive(destination: Path, specification: Mapping[str, Any]) -> None:
    """Retry transient transport failures, never integrity or TLS identity failures.

    All three attempts share one 300-second budget, checked between bounded
    reads. Each failed attempt deletes its partial file and restarts its digest.
    The two possible retries wait one and two seconds respectively.
    """
    deadline = time.monotonic() + 300
    for attempt in range(3):
        try:
            _download_attempt(destination, specification, deadline=deadline)
            return
        except (OSError, http.client.IncompleteRead) as error:
            if not _transient_download_error(error) or attempt == 2:
                raise
            delay = 1 + attempt
            if time.monotonic() + delay >= deadline:
                raise TimeoutError(
                    "archive download exceeded its shared 300-second budget"
                ) from error
            time.sleep(delay)


def prepare_tum_fixture(cache_dir: Path, *, download: bool = True) -> PublicRGBDFixture:
    """Prepare four fixed RGB-D pairs and verify every reused selected member.

    Network access occurs only when no usable extraction or archive exists.
    A damaged existing cache fails closed instead of accepting changed data.
    ``download=False`` allows fully offline replay from either cache form.
    """
    return _prepare_manifest_fixture(
        cache_dir, tum_manifest(), _CACHE_SUBDIRECTORY, download=download,
    )


def _prepare_manifest_fixture(
    cache_dir: Path, manifest: Mapping[str, Any], cache_subdirectory: str,
    *, download: bool,
) -> PublicRGBDFixture:
    """Shared verified ingestion for shipped, fixed-selection manifests."""
    if not isinstance(download, bool):
        raise ValueError("download must be boolean")
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    root = cache / cache_subdirectory
    if root.exists():
        if root.is_symlink() or not root.is_dir():
            raise ValueError("fixture cache root must be a regular directory")
        for name, specification in manifest["members"].items():
            # Reject substituted parent directories as well as symlink files.
            path = root / name
            if any(parent.is_symlink() for parent in path.parents if parent != cache):
                raise ValueError("fixture cache members must not use symlink directories")
            _check_file(path, specification)
    else:
        archive = cache / (manifest["archive"]["root"] + ".tgz")
        if archive.exists():
            _check_file(archive, manifest["archive"])
        elif download:
            _download_archive(archive, manifest["archive"])
        else:
            raise FileNotFoundError("TUM fixture is not cached and download is disabled")
        with tempfile.TemporaryDirectory(prefix="tum-stage-", dir=cache) as directory:
            staged = Path(directory) / "selection"
            staged.mkdir()
            _extract_selected(archive, staged, archive_root=manifest["archive"]["root"],
                              members=manifest["members"])
            staged.replace(root)
    frames = manifest["frames"]
    return PublicRGBDFixture(
        root,
        tuple(root / frame["rgb_path"] for frame in frames),
        tuple(root / frame["depth_path"] for frame in frames),
        MappingProxyType(manifest),
    )


def _records(text: str, columns: int) -> tuple[tuple[str, ...], ...]:
    rows = []
    previous = -float("inf")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = tuple(line.split())
        if len(row) != columns:
            raise ValueError("TUM metadata has an unexpected column count")
        timestamp = float(row[0])
        if not isfinite(timestamp) or timestamp <= previous:
            raise ValueError("TUM metadata timestamps must be finite and strictly increasing")
        previous = timestamp
        rows.append(row)
    if not rows:
        raise ValueError("TUM metadata must not be empty")
    return tuple(rows)


def _quaternion(values: Sequence[float]) -> tuple[float, ...]:
    if len(values) != 4 or not all(isfinite(value) for value in values):
        raise ValueError("pose quaternion must contain four finite values")
    norm = sqrt(sum(value * value for value in values))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("pose quaternion must be unit length within file rounding precision")
    return tuple(value / norm for value in values)


def _pose_at(
    records: Sequence[Sequence[str]], timestamp: float, *, max_bracket: float
) -> tuple[tuple[tuple[float, ...], ...], dict[str, float]]:
    times = [float(row[0]) for row in records]
    if (not isfinite(timestamp) or not isfinite(max_bracket) or max_bracket <= 0
            or not times or timestamp < times[0] or timestamp > times[-1]):
        raise ValueError("pose association cannot extrapolate outside a valid trajectory")
    index = bisect_left(times, timestamp)
    left = index if times[index] == timestamp else index - 1
    right = index
    gap = times[right] - times[left]
    if gap > max_bracket:
        raise ValueError("pose association bracket exceeds maximum timestamp gap")
    a = tuple(map(float, records[left][1:]))
    b = tuple(map(float, records[right][1:]))
    if len(a) != 7 or len(b) != 7 or not all(isfinite(value) for value in (*a, *b)):
        raise ValueError("pose entries must have finite translation and quaternion")
    fraction = (timestamp - times[left]) / gap if gap else 0.0
    qa, qb = _quaternion(a[3:]), _quaternion(b[3:])
    dot = sum(x * y for x, y in zip(qa, qb, strict=True))
    if dot < 0:
        qb = tuple(-value for value in qb)
        dot = -dot
    if dot > 0.9995:
        quaternion = tuple(x + fraction * (y - x) for x, y in zip(qa, qb, strict=True))
    else:
        angle = acos(max(-1.0, min(1.0, dot)))
        quaternion = tuple(
            (sin((1 - fraction) * angle) * x + sin(fraction * angle) * y) / sin(angle)
            for x, y in zip(qa, qb, strict=True)
        )
    x, y, z, w = _quaternion(quaternion)
    tx, ty, tz = (a[i] + fraction * (b[i] - a[i]) for i in range(3))
    matrix = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), tx),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), ty),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), tz),
        (0.0, 0.0, 0.0, 1.0),
    )
    return validate_world_from_camera(matrix), {
        "left_timestamp": times[left], "right_timestamp": times[right],
        "interval_seconds": gap, "interpolation_fraction": fraction,
    }


def _positive_integer(value: Any, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def load_tum_batch(
    cache_dir: Path,
    *,
    frame_indices: Sequence[int] = (0, 1, 2, 3),
    stride: int = 8,
    download: bool = True,
) -> ReconstructionBatch:
    """Decode sensor camera-Z depths and mocap poses into the common contract.

    Indices address the four fixed selected frames, not arbitrary archive rows.
    Integer-stride sampling uses original pixels ``(stride*u, stride*v)``;
    intrinsics are divided by stride without a resize half-pixel shift. No
    confidence prediction, denoising, depth completion or scale fitting occurs.
    """
    stride = _positive_integer(stride, "stride")
    indices = tuple(frame_indices)
    if (not indices or len(set(indices)) != len(indices)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < 4
                   for i in indices)):
        raise ValueError("frame_indices must be a nonempty unique selection from 0,1,2,3")
    fixture = prepare_tum_fixture(cache_dir, download=download)
    return _load_fixture_batch(fixture, indices=indices, stride=stride)


def _load_fixture_batch(
    fixture: PublicRGBDFixture, *, indices: Sequence[int], stride: int,
) -> ReconstructionBatch:
    """Decode a verified fixture using the historical sensor/camera convention."""
    manifest = fixture.manifest
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Public RGB-D image decoding requires the public-data extra") from exc
    camera = manifest["camera"]
    width, height = camera["width"], camera["height"]
    if stride > min(width, height):
        raise ValueError("stride must not exceed the smaller source image dimension")
    intrinsics = CameraIntrinsics(
        camera["fx"] / stride, camera["fy"] / stride,
        camera["cx"] / stride, camera["cy"] / stride,
        (width + stride - 1) // stride, (height + stride - 1) // stride,
    )
    rgb_records = _records((fixture.root / "rgb.txt").read_text(), 2)
    depth_records = _records((fixture.root / "depth.txt").read_text(), 2)
    pose_records = _records((fixture.root / "groundtruth.txt").read_text(), 8)
    depth_times = [float(row[0]) for row in depth_records]
    views, associations = [], []
    for index in indices:
        frame = manifest["frames"][index]
        if rgb_records[frame["rgb_index"]] != (frame["rgb_timestamp"], frame["rgb_path"]):
            raise ValueError("RGB selection does not match the pinned metadata row")
        closest = min(range(len(depth_times)), key=lambda i: abs(
            depth_times[i] - float(frame["rgb_timestamp"])
        ))
        if depth_records[closest] != (frame["depth_timestamp"], frame["depth_path"]):
            raise ValueError("depth selection does not match the nearest timestamp")
        delta = abs(float(frame["rgb_timestamp"]) - float(frame["depth_timestamp"]))
        if delta > manifest["max_rgb_depth_delta_seconds"]:
            raise ValueError("RGB/depth timestamp association exceeds its tolerance")
        with Image.open(fixture.rgb_paths[index]) as rgb:
            if rgb.size != (width, height) or rgb.mode != "RGB":
                raise ValueError("TUM color image must be the expected 640x480 RGB image")
            rgb.verify()
        with Image.open(fixture.depth_paths[index]) as image:
            if image.size != (width, height) or image.mode not in ("I;16", "I;16B", "I"):
                raise ValueError("TUM depth image must be the expected 16-bit single-channel image")
            image.load()
            depth = tuple(tuple(
                image.getpixel((u, v)) / manifest["depth_divisor_per_meter"]
                for u in range(0, width, stride)
            ) for v in range(0, height, stride))
        mask = tuple(tuple(value > 0 for value in row) for row in depth)
        pose, association = _pose_at(
            pose_records, float(frame["depth_timestamp"]),
            max_bracket=manifest["max_pose_bracket_seconds"],
        )
        views.append(ViewPrediction(
            image_id=frame["rgb_path"], width=intrinsics.width, height=intrinsics.height,
            depth=depth, valid_mask=mask, intrinsics=intrinsics, world_from_camera=pose,
            depth_frame=CoordinateFrame.CAMERA, depth_convention=DepthConvention.CAMERA_Z,
        ))
        associations.append({**frame, "pose": association})
    return ReconstructionBatch(
        backend="tum_rgbd_sensor", coordinate_frame=CoordinateFrame.WORLD,
        length_unit=LengthUnit.METER, views=tuple(views),
        metadata=MappingProxyType({
            "protocol_version": manifest["protocol_version"],
            "dataset": manifest["dataset"], "sequence": manifest["sequence"],
            "source_kind": manifest["source_kind"], "model_inference": False,
            "license": manifest["license"], "license_url": manifest["license_url"],
            "attribution": manifest["attribution"], "archive": dict(manifest["archive"]),
            "selected_members": dict(manifest["members"]),
            "source_intrinsics": dict(camera), "stride": stride,
            "depth_divisor_per_meter": manifest["depth_divisor_per_meter"],
            "pixel_sampling": "original_pixel = stride * sampled_pixel; no interpolation",
            "pose_convention": manifest["pose_convention"],
            "pose_association": manifest["pose_association"], "associations": associations,
            "metric_scale_verified": False,
            "scale_source": "published sensor depth encoding; no independent physical calibration",
            "reference_geometry": "no ground-truth surface; noisy sensor depth only",
        }),
    )
