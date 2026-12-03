"""Ingestion boundaries and camera math, without network or large test data."""

from __future__ import annotations

import hashlib
import io
import math
import ssl
import tarfile
import urllib.error

import pytest

from printforge.datasets import tum_rgbd as data


def _spec(payload):
    return {"size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _archive(path, entries):
    with tarfile.open(path, "w:gz") as archive:
        for name, payload, kind in entries:
            entry = tarfile.TarInfo(name)
            entry.type = kind
            entry.size = len(payload)
            if kind == tarfile.SYMTYPE:
                entry.linkname = "../outside"
            archive.addfile(entry, io.BytesIO(payload))


def test_selected_archive_files_are_hash_verified_and_others_are_not_written(tmp_path):
    archive = tmp_path / "source.tgz"
    _archive(archive, [("source/keep.txt", b"keep", tarfile.REGTYPE),
                       ("source/omit.txt", b"omit", tarfile.REGTYPE)])
    output = tmp_path / "out"
    output.mkdir()
    data._extract_selected(archive, output, archive_root="source",
                           members={"keep.txt": _spec(b"keep")})
    assert (output / "keep.txt").read_bytes() == b"keep"
    assert not (output / "omit.txt").exists()


@pytest.mark.parametrize("name,kind", [
    ("source/../escape", tarfile.REGTYPE), ("/source/escape", tarfile.REGTYPE),
    ("source\\escape", tarfile.REGTYPE), ("elsewhere/file", tarfile.REGTYPE),
    ("source/link", tarfile.SYMTYPE), ("source/device", tarfile.CHRTYPE),
])
def test_unsafe_members_are_rejected_even_if_not_selected(tmp_path, name, kind):
    archive = tmp_path / "source.tgz"
    _archive(archive, [(name, b"", kind)])
    with pytest.raises(ValueError):
        data._extract_selected(archive, tmp_path, archive_root="source", members={})
    assert not (tmp_path / "escape").exists()


def test_duplicate_members_fail(tmp_path):
    archive = tmp_path / "source.tgz"
    _archive(archive, [("source/a", b"x", tarfile.REGTYPE)] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        data._extract_selected(archive, tmp_path, archive_root="source", members={})


def test_expansion_limit_is_enforced(tmp_path, monkeypatch):
    archive = tmp_path / "source.tgz"
    _archive(archive, [("source/a", b"12345", tarfile.REGTYPE)])
    monkeypatch.setattr(data, "_MAX_EXPANDED_BYTES", 4)
    with pytest.raises(ValueError, match="expanded"):
        data._extract_selected(archive, tmp_path, archive_root="source", members={})


def test_missing_or_corrupt_selected_member_fails_before_writing(tmp_path):
    archive = tmp_path / "source.tgz"
    _archive(archive, [("source/a", b"bad", tarfile.REGTYPE)])
    with pytest.raises(ValueError, match="SHA-256"):
        data._extract_selected(archive, tmp_path, archive_root="source",
                               members={"a": _spec(b"new")})
    assert not (tmp_path / "a").exists()
    with pytest.raises(ValueError, match="missing"):
        data._extract_selected(archive, tmp_path, archive_root="source",
                               members={"b": _spec(b"new")})


@pytest.mark.parametrize("text", ["1 a\n1 b", "2 a\n1 b", "nan a", "", "1 a b"])
def test_metadata_timestamps_and_structure_are_strict(text):
    with pytest.raises(ValueError):
        data._records(text, 2)


def test_pose_is_camera_to_world_and_interpolates_rotation_and_translation():
    rows = data._records("0 1 2 3 0 0 0 1\n2 3 4 5 0 0 1 0", 8)
    pose, association = data._pose_at(rows, 1.0, max_bracket=2.0)
    assert tuple(row[3] for row in pose[:3]) == (2.0, 3.0, 4.0)
    # A 90-degree camera-to-world rotation around +Z: camera +X -> world +Y.
    assert (pose[0][0], pose[1][0], pose[2][0]) == pytest.approx((0, 1, 0))
    assert association["interpolation_fraction"] == 0.5


def test_antipodal_quaternions_take_shortest_path():
    rows = data._records("0 0 0 0 0 0 0 1\n1 0 0 0 0 0 0 -1", 8)
    pose, _ = data._pose_at(rows, 0.5, max_bracket=1.0)
    assert pose[0] == (1, 0, 0, 0)
    assert pose[1] == (0, 1, 0, 0)


@pytest.mark.parametrize("timestamp,gap", [(-1, 1), (2, 1), (0.5, 0.01), (math.nan, 1)])
def test_pose_association_rejects_extrapolation_and_large_gaps(timestamp, gap):
    rows = data._records("0 0 0 0 0 0 0 1\n1 0 0 0 0 0 0 1", 8)
    with pytest.raises(ValueError):
        data._pose_at(rows, timestamp, max_bracket=gap)


def test_bad_pose_quaternion_is_not_silently_fixed():
    rows = data._records("0 0 0 0 0 0 0 2", 8)
    with pytest.raises(ValueError, match="unit length"):
        data._pose_at(rows, 0, max_bracket=1)


@pytest.fixture
def tiny_fixture(tmp_path, monkeypatch):
    image = pytest.importorskip("PIL.Image")
    manifest = data.tum_manifest()
    root = tmp_path / "tum-cabinet-v1"
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    manifest["camera"] = {"fx": 4, "fy": 5, "cx": 2.5, "cy": 1.5,
                          "width": 6, "height": 4}
    manifest["frames"] = []
    for i in range(4):
        timestamp = str(i + 1)
        rgb, depth = f"rgb/{timestamp}.png", f"depth/{timestamp}.png"
        image.new("RGB", (6, 4), (12, 34, 56)).save(root / rgb)
        depth_image = image.new("I;16", (6, 4))
        for v in range(4):
            for u in range(6):
                depth_image.putpixel((u, v), (u + v) * 5000)
        depth_image.save(root / depth)
        manifest["frames"].append({"rgb_index": i, "rgb_timestamp": timestamp,
                                   "depth_timestamp": timestamp,
                                   "rgb_path": rgb, "depth_path": depth})
    for kind in ("rgb", "depth"):
        (root / f"{kind}.txt").write_text("\n".join(
            f"{i + 1} {kind}/{i + 1}.png" for i in range(4)
        ))
    (root / "groundtruth.txt").write_text("\n".join(
        f"{i + 1} {i} 0 0 0 0 0 1" for i in range(4)
    ))
    manifest["members"] = {
        str(p.relative_to(root)): _spec(p.read_bytes()) for p in root.rglob("*") if p.is_file()
    }
    monkeypatch.setattr(data, "tum_manifest", lambda: manifest)
    return tmp_path, root


def test_sensor_units_pixel_centres_and_pose_identity(tiny_fixture):
    cache, _ = tiny_fixture
    batch = data.load_tum_batch(cache, frame_indices=(1, 0), stride=2, download=False)
    first, second = batch.views
    assert (first.width, first.height) == (3, 2)
    assert first.depth == ((0.0, 2.0, 4.0), (2.0, 4.0, 6.0))
    assert first.valid_mask == ((False, True, True), (True, True, True))
    assert first.confidence is None
    assert first.intrinsics.fx == 2
    assert first.intrinsics.cx == 1.25
    assert first.intrinsics.cy == 0.75
    assert first.world_from_camera[0][3] == 1.0
    assert second.world_from_camera[0][3] == 0.0
    assert batch.metadata["model_inference"] is False
    assert batch.metadata["metric_scale_verified"] is False
    assert batch.metadata["source_kind"] == "captured_rgbd"


def test_corrupt_cache_is_rejected_before_image_decoding(tiny_fixture):
    cache, root = tiny_fixture
    (root / "depth/1.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="size mismatch"):
        data.load_tum_batch(cache, stride=1, download=False)


def test_symlink_cache_member_is_rejected(tiny_fixture):
    cache, root = tiny_fixture
    original = root / "rgb/1.png"
    original.unlink()
    original.symlink_to(root / "rgb/2.png")
    with pytest.raises(ValueError, match="regular file"):
        data.prepare_tum_fixture(cache, download=False)


@pytest.mark.parametrize("indices", [(), (0, 0), (4,), (True,), (1.5,)])
def test_bad_frame_selections_fail_without_downloading(tmp_path, indices):
    with pytest.raises(ValueError, match="frame_indices"):
        data.load_tum_batch(tmp_path, frame_indices=indices, download=False)


@pytest.mark.parametrize("stride", [0, -1, True, 1.5])
def test_bad_stride_fails_without_downloading(tmp_path, stride):
    with pytest.raises(ValueError, match="stride"):
        data.load_tum_batch(tmp_path, stride=stride, download=False)


def test_missing_offline_cache_does_not_fetch(tmp_path):
    with pytest.raises(FileNotFoundError, match="download is disabled"):
        data.prepare_tum_fixture(tmp_path, download=False)


@pytest.mark.parametrize("received", [b"short", b"too much data"])
def test_wrong_download_length_never_installs_an_archive(tmp_path, monkeypatch, received):
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *_args, **_kwargs:
                        io.BytesIO(received))
    specification = {**_spec(b"expected"), "url": "https://example.invalid/fixture"}
    destination = tmp_path / "archive.tgz"
    with pytest.raises(ValueError, match="size"):
        data._download_archive(destination, specification)
    assert list(tmp_path.iterdir()) == []


def test_wrong_download_hash_never_installs_an_archive(tmp_path, monkeypatch):
    calls = []

    def fetch(*args, **kwargs):
        calls.append((args, kwargs))
        return io.BytesIO(b"bad")

    monkeypatch.setattr(data.urllib.request, "urlopen", fetch)
    specification = {**_spec(b"new"), "url": "https://example.invalid/fixture"}
    with pytest.raises(ValueError, match="SHA-256"):
        data._download_archive(tmp_path / "archive.tgz", specification)
    assert list(tmp_path.iterdir()) == []
    assert len(calls) == 1


def test_handshake_timeout_retries_same_download_and_cleans_partial_file(tmp_path, monkeypatch):
    calls, partials, delays = [], [], []

    def fetch(url, **kwargs):
        calls.append((url, kwargs))
        active = list(tmp_path.iterdir())
        assert len(active) == 1
        assert all(not path.exists() for path in partials)
        partials.extend(active)
        if len(calls) == 1:
            raise urllib.error.URLError(TimeoutError("TLS handshake timed out"))
        return io.BytesIO(b"expected")

    monkeypatch.setattr(data.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(data.time, "sleep", delays.append)
    specification = {**_spec(b"expected"), "url": "https://example.invalid/fixture"}
    destination = tmp_path / "archive.tgz"
    data._download_archive(destination, specification)
    assert destination.read_bytes() == b"expected"
    assert list(tmp_path.iterdir()) == [destination]
    assert calls == [(specification["url"], {"timeout": 45})] * 2
    assert delays == [1]


def test_read_disconnect_restarts_hash_and_bytes_from_zero(tmp_path, monkeypatch):
    class InterruptedResponse(io.BytesIO):
        def read(self, size=-1):
            if self.tell():
                raise ConnectionResetError("peer closed the transfer")
            return super().read(3)

    responses = iter((InterruptedResponse(b"old"), io.BytesIO(b"new")))
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *_a, **_k: next(responses))
    monkeypatch.setattr(data.time, "sleep", lambda _delay: None)
    specification = {**_spec(b"new"), "url": "https://example.invalid/fixture"}
    destination = tmp_path / "archive.tgz"
    data._download_archive(destination, specification)
    assert destination.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [destination]


def test_exhausted_timeouts_stop_at_three_attempts_and_leave_no_partial_file(tmp_path, monkeypatch):
    calls, delays = [], []

    def fail(*_args, **_kwargs):
        calls.append(True)
        raise TimeoutError("connect timed out")

    monkeypatch.setattr(data.urllib.request, "urlopen", fail)
    monkeypatch.setattr(data.time, "sleep", delays.append)
    with pytest.raises(TimeoutError, match="connect timed out"):
        data._download_archive(tmp_path / "archive.tgz", {
            **_spec(b"new"), "url": "https://example.invalid/fixture",
        })
    assert len(calls) == 3
    assert delays == [1, 2]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("code,expected_calls", [(503, 3), (429, 3), (403, 1), (404, 1)])
def test_only_transient_http_errors_retry(tmp_path, monkeypatch, code, expected_calls):
    calls = []

    def fail(url, **_kwargs):
        calls.append(True)
        raise urllib.error.HTTPError(url, code, "HTTP failure", {}, None)

    monkeypatch.setattr(data.urllib.request, "urlopen", fail)
    monkeypatch.setattr(data.time, "sleep", lambda _delay: None)
    with pytest.raises(urllib.error.HTTPError):
        data._download_archive(tmp_path / "archive.tgz", {
            **_spec(b"new"), "url": "https://example.invalid/fixture",
        })
    assert len(calls) == expected_calls
    assert list(tmp_path.iterdir()) == []


def test_certificate_identity_failure_is_not_retried(tmp_path, monkeypatch):
    calls = []

    def fail(*_args, **_kwargs):
        calls.append(True)
        raise urllib.error.URLError(ssl.SSLCertVerificationError("certificate mismatch"))

    monkeypatch.setattr(data.urllib.request, "urlopen", fail)
    with pytest.raises(urllib.error.URLError):
        data._download_archive(tmp_path / "archive.tgz", {
            **_spec(b"new"), "url": "https://example.invalid/fixture",
        })
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == []


def test_retries_share_the_deadline_and_shrink_connection_timeout(tmp_path, monkeypatch):
    clock, timeouts = [0.0], []

    def fail(_url, *, timeout):
        timeouts.append(timeout)
        clock[0] = 290.0 if len(timeouts) == 1 else 301.0
        raise TimeoutError("network timeout")

    def advance(delay):
        clock[0] += delay

    monkeypatch.setattr(data.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(data.time, "sleep", advance)
    monkeypatch.setattr(data.urllib.request, "urlopen", fail)
    with pytest.raises(TimeoutError, match="shared 300-second budget"):
        data._download_archive(tmp_path / "archive.tgz", {
            **_spec(b"new"), "url": "https://example.invalid/fixture",
        })
    assert timeouts == [45, 9]
    assert list(tmp_path.iterdir()) == []
