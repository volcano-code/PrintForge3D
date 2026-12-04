"""Input acquisition must not inspect imagery or silently replace fixed data."""
from __future__ import annotations

import builtins
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from printforge.datasets import tum_external as data

SCENE = "long_office_household"


def _archive(tmp_path, *, missing=None, extra=()):
    root = data.external_selection_spec(SCENE)["archive_root"]
    stamps = [f"{1000 + i / 30:.6f}" for i in range(246)]
    members = {
        "rgb.txt": "".join(f"{s} rgb/{s}.png\n" for s in stamps).encode(),
        "depth.txt": "".join(f"{s} depth/{s}.png\n" for s in stamps).encode(),
        "groundtruth.txt": "".join(
            f"{s} {i / 100:.6f} 0 0 0 0 0 1\n" for i, s in enumerate(stamps)
        ).encode(),
    }
    # Intentionally not valid PNGs: preparation must treat image bytes opaquely.
    for i in (60, 120, 180, 240):
        for kind in ("rgb", "depth"):
            members[f"{kind}/{stamps[i]}.png"] = f"opaque-{kind}-{i}".encode()
    members.pop(missing, None)
    archive = tmp_path / "source.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        for relative, payload in members.items():
            entry = tarfile.TarInfo(f"{root}/{relative}")
            entry.size = len(payload)
            tar.addfile(entry, io.BytesIO(payload))
        for entry, payload in extra:
            tar.addfile(entry, io.BytesIO(payload) if payload is not None else None)
    return archive, members


def _manifest(tmp_path):
    archive, members = _archive(tmp_path)
    selected = tmp_path / "selected"
    selected.mkdir()
    manifest, scan = data._manifest_for_archive(
        archive, SCENE, data._file_info(archive), selected_output=selected,
    )
    return manifest, selected, members, scan


def test_install_prepared_selection_reverifies_static_manifest_and_copies_only_selection(
    tmp_path, monkeypatch,
):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    manifest, selected, _, _ = _manifest(prepared)
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(data, "external_scene_manifest", lambda scene: manifest)
    cache = tmp_path / "cache"
    fixture = data.install_external_prepared_selection(prepared, cache, SCENE)
    assert fixture.root == cache / data.external_cache_subdirectory(SCENE)
    assert (fixture.root / "rgb.txt").read_bytes() == (selected / "rgb.txt").read_bytes()
    assert not (fixture.root / "source.tgz").exists()
    # Installing again validates the existing cache and never silently repairs corruption.
    (fixture.root / "groundtruth.txt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        data.install_external_prepared_selection(prepared, cache, SCENE)


@pytest.mark.parametrize("change", ["manifest", "member", "extra", "symlink"])
def test_install_prepared_selection_refuses_changed_input_before_publishing(
    tmp_path, monkeypatch, change,
):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    manifest, selected, _, _ = _manifest(prepared)
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(data, "external_scene_manifest", lambda scene: manifest)
    if change == "manifest":
        (prepared / "manifest.json").write_text(json.dumps(dict(manifest, sequence="changed")))
    elif change == "member":
        (selected / "rgb.txt").write_bytes(b"changed")
    elif change == "extra":
        (selected / "unexpected").write_bytes(b"extra")
    else:
        (selected / "unexpected").symlink_to(selected / "rgb.txt")
    cache = tmp_path / "cache"
    with pytest.raises(ValueError):
        data.install_external_prepared_selection(prepared, cache, SCENE)
    assert not (cache / data.external_cache_subdirectory(SCENE)).exists()


def test_prep_uses_only_text_and_opaque_selected_bytes(tmp_path, monkeypatch):
    original = builtins.__import__

    def reject_images(name, *args, **kwargs):
        if name.split(".")[0] in {"PIL", "cv2", "torch", "numpy"}:
            pytest.fail("metadata preparation imported image/model machinery")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_images)
    manifest, selected, members, scan = _manifest(tmp_path)
    assert [v["rgb_index"] for v in manifest["frames"]] == [60, 120, 180, 240]
    assert manifest["selection_rejections"] == []
    assert set(manifest["members"]) == set(members)
    assert scan["archive_member_count"] == 11
    assert scan["archive_expanded_bytes"] == sum(map(len, members.values()))
    for path, payload in members.items():
        assert (selected / path).read_bytes() == payload
        assert manifest["members"][path] == {
            "size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
        }


@pytest.mark.parametrize("suffix", ["../escape", "rgb/../../escape", "rgb\\escape", "/escape"])
def test_unselected_unsafe_entry_is_rejected_even_after_all_selected_data(tmp_path, suffix):
    root = data.external_selection_spec(SCENE)["archive_root"]
    name = suffix if suffix.startswith("/") else f"{root}/{suffix}"
    entry = tarfile.TarInfo(name)
    entry.size = 1
    archive, _ = _archive(tmp_path, extra=[(entry, b"x")])
    with pytest.raises(ValueError, match="unsafe"):
        data._scan_archive(archive, SCENE, data._TEXT_MEMBERS)


def test_unselected_link_and_duplicate_are_rejected(tmp_path):
    root = data.external_selection_spec(SCENE)["archive_root"]
    link = tarfile.TarInfo(f"{root}/unused")
    link.type, link.linkname = tarfile.SYMTYPE, "rgb.txt"
    archive, _ = _archive(tmp_path, extra=[(link, None)])
    with pytest.raises(ValueError, match="links"):
        data._scan_archive(archive, SCENE, data._TEXT_MEMBERS)
    duplicate = tarfile.TarInfo(f"{root}/./rgb.txt")
    duplicate.size = 1
    archive, _ = _archive(tmp_path, extra=[(duplicate, b"x")])
    with pytest.raises(ValueError, match="duplicate"):
        data._scan_archive(archive, SCENE, data._TEXT_MEMBERS)


@pytest.mark.parametrize("constant,value,message", [
    ("MAX_MEMBERS", 2, "too many"),
    ("MAX_EXPANDED_BYTES", 10, "expanded"),
    ("MAX_MEMBER_BYTES", 10, "member"),
])
def test_full_stream_limits(tmp_path, monkeypatch, constant, value, message):
    archive, _ = _archive(tmp_path)
    monkeypatch.setattr(data, constant, value)
    with pytest.raises(ValueError, match=message):
        data._scan_archive(archive, SCENE, data._TEXT_MEMBERS)


def test_missing_selected_frame_fails_without_reselection(tmp_path):
    archive, _ = _archive(tmp_path, missing="rgb/1008.000000.png")
    with pytest.raises(ValueError, match="missing"):
        data._manifest_for_archive(
            archive, SCENE, data._file_info(archive), selected_output=tmp_path / "selected",
        )


def test_cached_selection_and_pose_inputs_bind_manifest_bytes(tmp_path, monkeypatch):
    manifest, selected, members, _ = _manifest(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    root = cache / data.external_cache_subdirectory(SCENE)
    selected.rename(root)
    monkeypatch.setattr(data, "external_scene_manifest", lambda scene: manifest)
    fixture = data.prepare_external_fixture(cache, SCENE, download=False)
    assert fixture.root == root
    poses, record = data.external_metric_pose_inputs_from_source(members["groundtruth.txt"], SCENE)
    assert poses[2:] == (None, None)
    assert record["baseline_m"] == pytest.approx(0.6)
    assert record["pose_view_indices"] == [0, 1]
    assert record["reference_depth_decoded"] is False
    with pytest.raises(ValueError, match="committed bytes"):
        data.external_metric_pose_inputs_from_source(members["groundtruth.txt"] + b" ", SCENE)
    (root / manifest["frames"][0]["rgb_path"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="size mismatch"):
        data.prepare_external_fixture(cache, SCENE, download=True)


def test_no_committed_manifest_never_starts_download(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "files", lambda _: tmp_path)
    monkeypatch.setattr(data, "_download", lambda *a, **k: pytest.fail("downloaded without a pin"))
    with pytest.raises(FileNotFoundError):
        data.prepare_external_fixture(tmp_path, SCENE)


def test_invalid_scene_and_frame_indices_fail_before_preparation(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="external scene"):
        data.external_scene_manifest("cabinet")
    monkeypatch.setattr(data, "prepare_external_fixture", lambda *a, **k: pytest.fail("prepared"))
    for indices in ((True, 1), (0, 0), (), (4,)):
        with pytest.raises(ValueError, match="frame_indices"):
            data.load_external_batch(tmp_path, SCENE, frame_indices=indices)


@pytest.mark.parametrize("url", [
    "http://webshare.cvg.cit.tum.de/data.tgz", "https://example.com/data.tgz",
    "https://user@webshare.cvg.cit.tum.de/data.tgz",
    "https://webshare.cvg.cit.tum.de:8080/data.tgz",
])
def test_official_https_url_policy(url):
    with pytest.raises(ValueError, match="official HTTPS"):
        data._official_url(url)


class _Response(io.BytesIO):
    headers = {}

    def geturl(self):
        return data.external_selection_spec(SCENE)["url"]


def test_download_hash_size_and_integrity_failure_cleanup(tmp_path, monkeypatch):
    payload = b"test opaque transport bytes"

    class Opener:
        def open(self, *args, **kwargs):
            return _Response(payload)

    monkeypatch.setattr(data.urllib.request, "build_opener", lambda *_: Opener())
    target = tmp_path / "download.tgz"
    url = data.external_selection_spec(SCENE)["url"]
    record = data._download(target, url)
    assert record["size_bytes"] == len(payload)
    assert record["sha256"] == hashlib.sha256(payload).hexdigest()
    assert record["upstream_published_checksum_verified"] is False
    target.unlink()
    with pytest.raises(ValueError, match="content pin"):
        data._download(target, url, expected={"size_bytes": len(payload), "sha256": "0" * 64})
    assert not target.exists()
    monkeypatch.setattr(data, "MAX_ARCHIVE_BYTES", 2)
    with pytest.raises(ValueError, match="bounded size"):
        data._download(target, url)
    assert not target.exists()


def test_successful_preparation_publishes_manifest_and_transport_binding(tmp_path, monkeypatch):
    source, _ = _archive(tmp_path)

    def download(target, url, **_):
        Path(target).write_bytes(source.read_bytes())
        return {**data._file_info(target), "url": url, "final_url": url,
                "upstream_published_checksum_verified": False}

    monkeypatch.setattr(data, "_download", download)
    output = tmp_path / "published"
    result = data.prepare_external_selection(tmp_path / "cache", SCENE, output)
    content = (output / "manifest.json").read_bytes()
    assert hashlib.sha256(content).hexdigest() == result["manifest"]["sha256"]
    assert result["selected_member_count"] == 11
    assert result["decoded_text_members"] == ["depth.txt", "groundtruth.txt", "rgb.txt"]
    assert result["model_inference_executed"] is False
    assert result["rgb_decoding_executed"] is False
    assert result["depth_decoding_executed"] is False
    assert json.loads((output / "preparation.json").read_text()) == result
    with pytest.raises(FileExistsError):
        data.prepare_external_selection(tmp_path / "cache", SCENE, output)
