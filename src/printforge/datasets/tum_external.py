"""Separately frozen Phase 2.8 TUM inputs; legacy scene/protocol lists stay fixed.

Preparation decodes metadata text only. Images are copied as opaque bytes and
are never inspected to select a scene or frame. A committed manifest is required
before either the source runner or the sensor decoder can use a new scene.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import shutil
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Sequence
from importlib.resources import files
from numbers import Integral
from pathlib import Path
from types import MappingProxyType

from printforge.datasets.tum_rgbd import (
    PublicRGBDFixture,
    _check_file,
    _load_fixture_batch,
    _pose_at,
    _positive_integer,
    _records,
    _safe_member_path,
    _transient_download_error,
)
from printforge.datasets.tum_scenes import _select_metadata_frames, _verify_metadata_selection

EXTERNAL_SCENE_IDS = ("long_office_household", "nostructure_notexture_far")
PREPARATION_VERSION = "printforge-phase28-external-input-freeze-v1"
MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_EXPANDED_BYTES = 4 * 1024**3
MAX_MEMBER_BYTES = 2_000_000
MAX_MEMBERS = 40_000
DOWNLOAD_BUDGET_SECONDS = 600
_TEXT_MEMBERS = frozenset(("rgb.txt", "depth.txt", "groundtruth.txt"))
_OFFICIAL_HOSTS = frozenset(("webshare.cvg.cit.tum.de", "cvg.cit.tum.de", "vision.in.tum.de"))
_CAMERA = {
    "width": 640, "height": 480, "fx": 535.4, "fy": 539.2, "cx": 320.1, "cy": 247.6,
    "distortion": [0, 0, 0, 0, 0],
    "convention": (
        "OpenCV +X right +Y down +Z forward; Freiburg3 already undistorted; "
        "depth registered to RGB"
    ),
}


def _scene(scene_id):
    if not isinstance(scene_id, str) or scene_id not in EXTERNAL_SCENE_IDS:
        raise ValueError(f"external scene must be one of {EXTERNAL_SCENE_IDS}")
    return scene_id


def external_cache_subdirectory(scene_id):
    return f"tum-external-{_scene(scene_id).replace('_', '-')}-v1"


def external_selection_spec(scene_id):
    scene_id = _scene(scene_id)
    root = f"rgbd_dataset_freiburg3_{scene_id}"
    return {
        "protocol_version": PREPARATION_VERSION,
        "scene_id": scene_id,
        "sequence": f"freiburg3_{scene_id}",
        "archive_root": root,
        "url": f"https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/{root}.tgz",
        "selection_targets": [60, 120, 180, 240],
        "selection_max_forward_rows": 5,
        "max_rgb_depth_delta_seconds": 0.02,
        "max_pose_bracket_seconds": 0.05,
        "selection_reason": (
            "Predeclared everyday structured/textured office capture and low-texture planar "
            "capture, selected by official sequence descriptions before image inspection."
        ),
        "limits": {
            "archive_bytes": MAX_ARCHIVE_BYTES, "expanded_bytes": MAX_EXPANDED_BYTES,
            "member_bytes": MAX_MEMBER_BYTES, "members": MAX_MEMBERS,
            "download_budget_seconds": DOWNLOAD_BUDGET_SECONDS,
        },
    }


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _file_info(path):
    sha, md5, total = hashlib.sha256(), hashlib.md5(usedforsecurity=False), 0
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
            md5.update(chunk)
            total += len(chunk)
    return {"size_bytes": total, "sha256": sha.hexdigest(), "md5": md5.hexdigest()}


def _official_url(url):
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in _OFFICIAL_HOSTS
            or parsed.username is not None or parsed.password is not None
            or parsed.port not in (None, 443)):
        raise ValueError("external archive redirect must remain on official HTTPS TUM hosts")
    return url


class _OfficialRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _official_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(archive, url, *, expected=None):
    """Bounded TLS download; only transient transport failures restart the digest."""
    _official_url(url)
    deadline = time.monotonic() + DOWNLOAD_BUDGET_SECONDS
    opener = urllib.request.build_opener(_OfficialRedirect())
    for attempt in range(3):
        sha, md5, total = hashlib.sha256(), hashlib.md5(usedforsecurity=False), 0
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("external archive exceeded its shared 600-second budget")
            with opener.open(url, timeout=min(45, remaining)) as response:
                final_url = _official_url(response.geturl())
                headers = {key: response.headers.get(key) for key in (
                    "Content-Length", "Last-Modified", "ETag",
                )}
                with Path(archive).open("xb") as target:
                    while True:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("external archive exceeded its shared budget")
                        chunk = response.read(1024 * 1024)
                        if time.monotonic() >= deadline:
                            raise TimeoutError("external archive exceeded its shared budget")
                        if not chunk:
                            break
                        total += len(chunk)
                        limit = min(MAX_ARCHIVE_BYTES, expected["size_bytes"]) if expected else (
                            MAX_ARCHIVE_BYTES
                        )
                        if total > limit:
                            raise ValueError("external archive exceeds its bounded size")
                        sha.update(chunk)
                        md5.update(chunk)
                        target.write(chunk)
            record = {"size_bytes": total, "sha256": sha.hexdigest(), "md5": md5.hexdigest()}
            if total == 0:
                raise ValueError("external archive is empty")
            if expected is not None and any(
                record[key] != expected[key] for key in ("size_bytes", "sha256")
            ):
                raise ValueError("external archive differs from the committed content pin")
            return {
                **record, "url": url, "final_url": final_url, "response_headers": headers,
                "attempts": attempt + 1, "tls_verification_enabled": True,
                "upstream_published_checksum_verified": False,
                "checksum_kind": "computed content identity after official HTTPS transport",
            }
        except BaseException as error:
            Path(archive).unlink(missing_ok=True)
            transient = isinstance(error, (OSError, http.client.IncompleteRead)) and (
                _transient_download_error(error)
            )
            if not transient or attempt == 2 or time.monotonic() + attempt + 1 >= deadline:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("unreachable download loop")


def _scan_archive(archive, scene_id, wanted, *, output=None):
    """Validate all headers, stream past other files and read only wanted payloads."""
    root = external_selection_spec(scene_id)["archive_root"]
    wanted = frozenset(wanted)
    seen, pins, payloads = set(), {}, {}
    total, count, header_hash = 0, 0, hashlib.sha256()
    with tarfile.open(archive, mode="r|gz") as source:
        for count, entry in enumerate(source, start=1):
            path = _safe_member_path(entry.name)
            normalized = str(path)
            if count > MAX_MEMBERS or normalized in seen:
                raise ValueError("external archive has too many or duplicate members")
            seen.add(normalized)
            if path.parts[0] != root:
                raise ValueError("external archive has an unexpected root")
            if not (entry.isfile() or entry.isdir()) or entry.issparse():
                raise ValueError("external archive links, devices and sparse files are forbidden")
            if entry.size < 0 or entry.size > MAX_MEMBER_BYTES or (entry.isdir() and entry.size):
                raise ValueError("external archive member exceeds the fixed size/type bound")
            total += entry.size
            if total > MAX_EXPANDED_BYTES:
                raise ValueError("external archive exceeds the fixed expanded-byte bound")
            header_hash.update(_canonical({
                "path": normalized, "kind": "file" if entry.isfile() else "directory",
                "size_bytes": entry.size,
            }) + b"\n")
            relative = "/".join(path.parts[1:])
            if relative not in wanted:
                continue
            if not entry.isfile():
                raise ValueError("selected external member is not a regular file")
            stream = source.extractfile(entry)
            if stream is None:
                raise ValueError("selected external member cannot be read")
            payload = stream.read(MAX_MEMBER_BYTES + 1)
            if len(payload) != entry.size:
                raise ValueError("selected external member length differs from its header")
            pins[relative] = {
                "size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
            }
            if output is None:
                payloads[relative] = payload
            else:
                destination = Path(output) / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
    if set(pins) != wanted:
        raise ValueError("external archive is missing a fixed selected member")
    return pins, payloads, {
        "archive_member_count": count, "archive_expanded_bytes": total,
        "ordered_headers_sha256": header_hash.hexdigest(),
        "all_archive_headers_validated": True,
    }


def _selected_metadata(payloads):
    frames, rejections = _select_metadata_frames(
        _records(payloads["rgb.txt"].decode("utf-8"), 2),
        _records(payloads["depth.txt"].decode("utf-8"), 2),
        _records(payloads["groundtruth.txt"].decode("utf-8"), 8),
    )
    # Keep the fixed selection. If an anchor RGB-time pose is unavailable, fail;
    # do not search for a more favorable frame or baseline after selection.
    poses = _records(payloads["groundtruth.txt"].decode("utf-8"), 8)
    anchor_poses = [_pose_at(poses, float(frame["rgb_timestamp"]), max_bracket=0.05)[0]
                    for frame in frames[:2]]
    baseline = math.dist([anchor_poses[0][i][3] for i in range(3)],
                         [anchor_poses[1][i][3] for i in range(3)])
    if not math.isfinite(baseline) or baseline <= 1e-8:
        raise ValueError("fixed external anchor pair has no finite nonzero baseline")
    for frame in frames:
        for kind in ("rgb", "depth"):
            path = _safe_member_path(frame[f"{kind}_path"])
            if len(path.parts) != 2 or path.parts[0] != kind or path.suffix != ".png":
                raise ValueError("external metadata image paths must be canonical RGB/depth PNGs")
    return frames, rejections


def _manifest_for_archive(archive, scene_id, transport, *, selected_output):
    spec = external_selection_spec(scene_id)
    metadata_pins, payloads, first_scan = _scan_archive(archive, scene_id, _TEXT_MEMBERS)
    frames, rejections = _selected_metadata(payloads)
    selected = _TEXT_MEMBERS | {
        frame[key] for frame in frames for key in ("rgb_path", "depth_path")
    }
    if len(selected) != 11:
        raise ValueError("external selection must contain four distinct RGB/depth pairs")
    pins, _, second_scan = _scan_archive(archive, scene_id, selected, output=selected_output)
    if first_scan != second_scan or any(pins[key] != metadata_pins[key] for key in _TEXT_MEMBERS):
        raise ValueError("external archive changed between metadata and selection passes")
    after = _file_info(archive)
    if any(after[key] != transport[key] for key in ("size_bytes", "sha256", "md5")):
        raise ValueError("external archive bytes changed while being prepared")
    manifest = {
        "protocol_version": f"tum-external-{scene_id.replace('_', '-')}-fixture-v1",
        "dataset": "TUM RGB-D benchmark", "sequence": spec["sequence"],
        "scene_id": scene_id, "source_kind": "captured_rgbd", "sensor": "Asus Xtion",
        "license": "CC-BY-4.0",
        "license_url": "https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license",
        "dataset_url": (
            "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download#" + spec["sequence"]
        ),
        "format_url": "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats",
        "attribution": (
            "J. Sturm, N. Engelhard, F. Endres, W. Burgard, and D. Cremers. "
            "A Benchmark for the Evaluation of RGB-D SLAM Systems. IROS, 2012."
        ),
        "archive": {"url": spec["url"], "root": spec["archive_root"],
                    **{key: transport[key] for key in ("size_bytes", "sha256", "md5")}},
        "selection_policy": (
            "Targets are zero-based RGB metadata rows 60,120,180,240. Select the first row "
            "at or after each target within five rows with nearest depth within 0.02 seconds "
            "and a depth-time pose bracket at most 0.05 seconds. No extrapolation. "
            "The selected first pair must also have RGB-time pose brackets and nonzero "
            "baseline; failure is retained, never replaced with different frames. "
            "Only metadata text is decoded before manifest freeze."
        ),
        "selection_targets": spec["selection_targets"], "selection_max_forward_rows": 5,
        "selection_rejections": rejections, "frames": frames,
        "members": dict(sorted(pins.items())), "camera": json.loads(json.dumps(_CAMERA)),
        "depth_divisor_per_meter": 5000.0,
        "pose_convention": (
            "groundtruth.txt is camera-to-world optical-center pose in motion-capture world; "
            "translations in meters, quaternions xyzw"
        ),
        "pose_association": (
            "linear translation + shortest-path quaternion SLERP at depth timestamp; "
            "no extrapolation; enclosing pose interval <=0.05 seconds"
        ),
        "max_rgb_depth_delta_seconds": 0.02, "max_pose_bracket_seconds": 0.05,
        "selection_spec_sha256": hashlib.sha256(_canonical(spec)).hexdigest(),
        "training_overlap": "unknown; new evaluation captures are not certified training-heldout",
    }
    return manifest, first_scan


def prepare_external_selection(cache_dir, scene_id, output):
    """Independent pre-inference acquisition; return only metadata/byte evidence."""
    from printforge.evaluation.visibility_benchmark import _provenance

    spec = external_selection_spec(scene_id)
    output, cache_dir = Path(output), Path(cache_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError("external preparation output must not already exist")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    provenance = _provenance()
    with tempfile.TemporaryDirectory(prefix=f"phase28-{scene_id}-", dir=cache_dir) as temp:
        archive = Path(temp) / "source.tgz"
        transport = _download(archive, spec["url"])
        with tempfile.TemporaryDirectory(
            prefix=".phase28-selection-", dir=output.parent,
        ) as staging:
            staged = Path(staging) / "prepared"
            (staged / "selected").mkdir(parents=True)
            manifest, scan = _manifest_for_archive(
                archive, scene_id, transport, selected_output=staged / "selected",
            )
            manifest_bytes = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode()
            (staged / "manifest.json").write_bytes(manifest_bytes)
            report = {
                "protocol_version": PREPARATION_VERSION, "status": "prepared", "passed": True,
                "scene_id": scene_id, "selection_spec": spec, "provenance": provenance,
                "transport": transport, "archive_scan": scan,
                "manifest": {
                    "file": "manifest.json", "size_bytes": len(manifest_bytes),
                    "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                    "canonical_sha256": hashlib.sha256(_canonical(manifest)).hexdigest(),
                },
                "selected_member_count": len(manifest["members"]), "selected_frame_count": 4,
                "decoded_text_members": sorted(_TEXT_MEMBERS),
                "rgb_decoding_executed": False, "depth_decoding_executed": False,
                "feature_matching_executed": False, "model_inference_executed": False,
                "algorithm_evaluation_executed": False,
                "archive_bytes_rehashed_after_selection": True,
                "required_next_step": (
                    "Commit this manifest before any new-scene image algorithm or model inference."
                ),
                "elapsed_seconds": time.perf_counter() - started,
            }
            (staged / "preparation.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
            staged.rename(output)
    return report


def external_scene_manifest(scene_id):
    scene_id = _scene(scene_id)
    source = files("printforge.datasets").joinpath(f"tum_external_{scene_id}_manifest.json")
    # An absent committed manifest is a hard boundary, not permission to learn
    # a content pin while inference is already running.
    return json.loads(source.read_text(encoding="utf-8"))


def _verified_fixture(root, manifest):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("external fixture root must be a regular directory")
    for name, pin in manifest["members"].items():
        relative = _safe_member_path(name)
        path = root.joinpath(*relative.parts)
        if any(parent.is_symlink() for parent in path.parents if parent != root.parent):
            raise ValueError("external fixture members must not have symlink parents")
        _check_file(path, pin)
    fixture = PublicRGBDFixture(
        root, tuple(root / f["rgb_path"] for f in manifest["frames"]),
        tuple(root / f["depth_path"] for f in manifest["frames"]), MappingProxyType(manifest),
    )
    _verify_metadata_selection(fixture)
    return fixture


def prepare_external_fixture(cache_dir, scene_id, *, download=True):
    if not isinstance(download, bool):
        raise ValueError("download must be boolean")
    manifest = external_scene_manifest(scene_id)
    root = Path(cache_dir) / external_cache_subdirectory(scene_id)
    if root.exists() or root.is_symlink():
        return _verified_fixture(root, manifest)
    if not download:
        raise FileNotFoundError("committed external fixture is not cached and download is disabled")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".external-fixture-", dir=root.parent) as temporary:
        temp = Path(temporary)
        archive = temp / "source.tgz"
        transport = _download(archive, manifest["archive"]["url"], expected=manifest["archive"])
        selected = temp / "selected"
        selected.mkdir()
        actual, _ = _manifest_for_archive(archive, scene_id, transport, selected_output=selected)
        if actual != manifest:
            raise ValueError("downloaded external selection differs from the committed manifest")
        _verified_fixture(selected, manifest)
        selected.rename(root)
    return _verified_fixture(root, manifest)


def install_external_prepared_selection(prepared, cache_dir, scene_id):
    """Install a frozen preparation artifact without downloading or decoding images."""
    prepared, cache_dir = Path(prepared), Path(cache_dir)
    manifest = external_scene_manifest(scene_id)
    manifest_path = prepared / "manifest.json"
    if (prepared.is_symlink() or manifest_path.is_symlink()
            or not manifest_path.is_file() or manifest_path.stat().st_size > MAX_MEMBER_BYTES):
        raise ValueError("prepared external manifest must be a bounded regular file")
    actual = json.loads(manifest_path.read_text(encoding="utf-8"))
    if _canonical(actual) != _canonical(manifest):
        raise ValueError("prepared external manifest differs from the committed manifest")
    selected = prepared / "selected"
    _verified_fixture(selected, manifest)
    inventory = set()
    for path in selected.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("prepared external selection contains a nonregular member")
        if path.is_file():
            inventory.add(path.relative_to(selected).as_posix())
    if inventory != set(manifest["members"]):
        raise ValueError("prepared external member inventory differs from frozen selection")
    root = cache_dir / external_cache_subdirectory(scene_id)
    if root.exists() or root.is_symlink():
        return _verified_fixture(root, manifest)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".external-install-", dir=cache_dir) as temporary:
        staging = Path(temporary) / "selected"
        shutil.copytree(selected, staging)
        _verified_fixture(staging, manifest)
        staging.rename(root)
    return _verified_fixture(root, manifest)


def load_external_batch(
    cache_dir, scene_id, *, frame_indices: Sequence[int] = (0, 1, 2, 3), stride=1, download=False,
):
    indices = tuple(frame_indices)
    if (not indices or len(set(indices)) != len(indices)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < 4
                   for i in indices)):
        raise ValueError("frame_indices must be a nonempty unique selection from 0,1,2,3")
    stride = _positive_integer(stride, "stride")
    fixture = prepare_external_fixture(cache_dir, scene_id, download=download)
    return _load_fixture_batch(fixture, indices=indices, stride=stride)


def external_metric_pose_inputs_from_source(
    source_bytes, scene_id, *, frame_indices: Sequence[int] = (0, 1, 2, 3),
):
    from printforge.evaluation.metric_inputs import MEASUREMENT_SOURCE, _frame_indices

    indices = _frame_indices(frame_indices)
    manifest = external_scene_manifest(scene_id)
    if not isinstance(source_bytes, bytes):
        raise ValueError("external trajectory must be original bytes")
    expected = manifest["members"]["groundtruth.txt"]
    digest = hashlib.sha256(source_bytes).hexdigest()
    if len(source_bytes) != expected["size_bytes"] or digest != expected["sha256"]:
        raise ValueError("external trajectory differs from committed bytes")
    records = _records(source_bytes.decode("utf-8"), 8)
    poses, details = [], []
    for view_index, frame_index in enumerate(indices[:2]):
        frame = manifest["frames"][frame_index]
        rgb_time, depth_time = float(frame["rgb_timestamp"]), float(frame["depth_timestamp"])
        pose, interpolation = _pose_at(records, rgb_time, max_bracket=0.05)
        poses.append(pose)
        details.append({
            "view_index": view_index, "frame_index": frame_index,
            "rgb_metadata_index": frame["rgb_index"], "rgb_timestamp": frame["rgb_timestamp"],
            "depth_timestamp": frame["depth_timestamp"],
            "rgb_minus_depth_seconds": rgb_time - depth_time, "interpolation": interpolation,
            "world_from_camera": [list(row) for row in pose],
        })
    baseline = math.dist([poses[0][i][3] for i in range(3)], [poses[1][i][3] for i in range(3)])
    if not math.isfinite(baseline) or baseline <= 1e-8:
        raise ValueError("external anchor pose pair has no finite nonzero baseline")
    poses.extend([None] * (len(indices) - 2))
    return tuple(poses), {
        "schema_version": "metric-pose-inputs-v1", "measurement_source": MEASUREMENT_SOURCE,
        "scene_id": scene_id, "sequence": manifest["sequence"], "frame_indices": list(indices),
        "pose_view_indices": [0, 1], "camera_convention": "OpenCV cam2world",
        "pose_timestamp": "rgb", "length_unit": "meter",
        "source_file": {
            "path": "groundtruth.txt", "size_bytes": len(source_bytes), "sha256": digest,
        },
        "scene_manifest_sha256": hashlib.sha256(_canonical(manifest)).hexdigest(),
        "reference_depth_decoded": False, "derived_from_reference_trajectory": True,
        "poses_are_independent_measurements": False,
        "pose_association": (
            "linear translation + shortest-path quaternion SLERP at RGB timestamp; no extrapolation"
        ),
        "max_pose_bracket_seconds": 0.05, "views": details, "baseline_m": baseline,
    }
