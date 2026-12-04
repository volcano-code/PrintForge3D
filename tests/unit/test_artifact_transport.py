"""Byte preservation and bounded transport for independently auditable evidence."""
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest


def _module():
    path = Path(__file__).resolve().parents[2] / "scripts/package_research_artifacts.py"
    spec = importlib.util.spec_from_file_location("package_research_artifacts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source(path):
    path.mkdir()
    (path / "report.json").write_text(json.dumps({"passed": True, "status": "synthetic",
                                                 "protocol_sha256": "frozen"}))
    (path / "arrays.bin").write_bytes(bytes(range(256)) * 8)
    return path


def test_parts_reassemble_exact_archive_and_all_file_hashes(tmp_path):
    source, output = _source(tmp_path / "source"), tmp_path / "transport"
    manifest = _module().package_directory(source, output, part_bytes=512, max_parts=20)
    data, offset = bytearray(), 0
    for part in manifest["parts"]:
        path = output / part["file"]
        payload = path.read_bytes()
        assert part["offset"] == offset
        assert len(payload) == part["size_bytes"] <= 512
        assert hashlib.sha256(payload).hexdigest() == part["sha256"]
        assert (path.parent / "manifest.json").read_bytes() == (
            output / "manifest.json"
        ).read_bytes()
        data.extend(payload)
        offset += len(payload)
    assert offset == manifest["archive"]["size_bytes"]
    assert hashlib.sha256(data).hexdigest() == manifest["archive"]["sha256"]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        for entry in manifest["files"]:
            payload = archive.read(entry["path"])
            assert payload == (source / entry["path"]).read_bytes()
            assert len(payload) == entry["size_bytes"]
            assert hashlib.sha256(payload).hexdigest() == entry["sha256"]


def test_size_bound_and_nested_output_are_rejected(tmp_path):
    source = _source(tmp_path / "source")
    with pytest.raises(ValueError, match="work bound"):
        _module().package_directory(source, tmp_path / "small", part_bytes=10, max_parts=1)
    with pytest.raises(ValueError, match="outside"):
        _module().package_directory(source, source / "nested")


def test_links_cannot_smuggle_files_into_archive(tmp_path):
    source = _source(tmp_path / "source")
    (source / "linked").symlink_to(source / "report.json")
    with pytest.raises(ValueError, match="links or special"):
        _module().package_directory(source, tmp_path / "transport")
