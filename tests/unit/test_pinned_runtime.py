import hashlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

from printforge.foundation_models import pinned_runtime
from printforge.foundation_models.mapanything_adapter import (
    MAPANYTHING_CHECKPOINT,
    MAPANYTHING_CHECKPOINT_REVISION,
    MAPANYTHING_SOURCE_REVISION,
)


def test_runtime_lock_matches_adapter_source_and_model_identity():
    lock = pinned_runtime.model_lock()
    assert lock["source"]["revision"] == MAPANYTHING_SOURCE_REVISION
    assert lock["checkpoint"]["repository"] == MAPANYTHING_CHECKPOINT
    assert lock["checkpoint"]["revision"] == MAPANYTHING_CHECKPOINT_REVISION
    assert lock["checkpoint"]["files"]["model.safetensors"]["bytes"] > 0
    # Reading a lock must not share mutable state with a caller's prior edit.
    lock["checkpoint"]["revision"] = "changed"
    assert pinned_runtime.model_lock()["checkpoint"]["revision"] == MAPANYTHING_CHECKPOINT_REVISION


@pytest.fixture
def asset(tmp_path):
    path = tmp_path / "model.safetensors"
    payload = b"small weight integrity fixture"
    path.write_bytes(payload)
    return path, {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def test_verified_asset_requires_size_and_content_hash(asset):
    path, spec = asset
    assert pinned_runtime.verify_file(path, spec) == {**spec, "verified": True}


@pytest.mark.parametrize("corruption", ["truncated", "same_length"])
def test_corrupt_cached_asset_is_rejected(asset, corruption):
    path, spec = asset
    data = path.read_bytes()
    path.write_bytes(data[:-1] if corruption == "truncated" else b"!" + data[1:])
    message = "size mismatch" if corruption == "truncated" else "SHA-256"
    with pytest.raises(ValueError, match=message):
        pinned_runtime.verify_file(path, spec)


@pytest.fixture
def checkout(tmp_path):
    directory = tmp_path / "source"
    directory.mkdir()
    subprocess.run(["git", "init", "--quiet", str(directory)], check=True)
    (directory / "model.py").write_text("MODEL = 1\n")
    subprocess.run(["git", "-C", str(directory), "add", "model.py"], check=True)
    subprocess.run([
        "git", "-C", str(directory), "-c", "user.name=Test",
        "-c", "user.email=test@example.invalid",
        "commit", "--quiet", "-m", "test fixture",
    ], check=True)
    revision = subprocess.check_output(
        ["git", "-C", str(directory), "rev-parse", "HEAD"], text=True,
    ).strip()
    return directory, revision


def test_source_verification_rejects_wrong_head_or_modified_code(checkout):
    directory, revision = checkout
    assert pinned_runtime.verify_checkout(directory, revision) == {
        "revision": revision, "working_tree_clean": True,
    }
    with pytest.raises(ValueError, match="unexpected source revision"):
        pinned_runtime.verify_checkout(directory, "0" * 40)
    (directory / "model.py").write_text("MODEL = 2\n")
    with pytest.raises(ValueError, match="not clean"):
        pinned_runtime.verify_checkout(directory, revision)


def test_source_verification_rejects_untracked_runtime_code(checkout):
    directory, revision = checkout
    (directory / "replacement.py").write_text("MODEL = 2\n")
    with pytest.raises(ValueError, match="not clean"):
        pinned_runtime.verify_checkout(directory, revision)


@pytest.fixture
def staged_runtime(monkeypatch, tmp_path, asset):
    path, spec = asset
    source = tmp_path / "mapanything-source"
    source.mkdir()
    torch_home = tmp_path / "torch"
    torch_home.mkdir()
    hf_home = tmp_path / "hf"
    lock = {
        "source": {"revision": "a" * 40},
        "encoder_source": {"revision": "b" * 40, "hub_cache_name": "pinned-encoder"},
        "runtime_versions": {"fixture-package": "1.2.3"},
        "checkpoint": {
            "repository": "test/weights", "revision": "c" * 40,
            "files": {"model.safetensors": spec},
        },
    }
    state = SimpleNamespace(
        source=source, torch_home=torch_home, hf_home=hf_home, lock=lock,
        downloads=[], source_checks=[], asset=path,
    )

    def source_check(directory, revision):
        state.source_checks.append((directory, revision))
        return {"revision": revision, "working_tree_clean": True}

    def download(**kwargs):
        state.downloads.append(kwargs)
        return str(path)

    monkeypatch.setattr(pinned_runtime, "model_lock", lambda: lock)
    monkeypatch.setattr(pinned_runtime, "verify_checkout", source_check)
    monkeypatch.setattr(pinned_runtime.importlib.metadata, "version", lambda name: "1.2.3")
    monkeypatch.setattr(pinned_runtime, "resource_snapshot", lambda: {"fixture": True})
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setitem(sys.modules, "mapanything", SimpleNamespace(
        __file__=str(source / "mapanything" / "__init__.py"),
    ))
    # Register every touched environment value with monkeypatch for restoration.
    for key in ("TORCH_HOME", "HF_HOME", "HF_HUB_CACHE", "HF_HUB_DISABLE_XET",
                "HF_HUB_DOWNLOAD_TIMEOUT", "HF_HUB_ETAG_TIMEOUT", "HF_HUB_OFFLINE"):
        monkeypatch.delenv(key, raising=False)
    return state


def test_preparation_downloads_exact_revision_and_verifies_audited_sources(staged_runtime):
    state = staged_runtime
    report = pinned_runtime.prepare_model_runtime(state.source, state.torch_home, state.hf_home)
    assert state.source_checks == [
        (state.source, "a" * 40), (state.torch_home / "hub" / "pinned-encoder", "b" * 40),
    ]
    assert state.downloads == [{
        "repo_id": "test/weights", "revision": "c" * 40,
        "filename": "model.safetensors", "cache_dir": state.hf_home / "hub",
    }]
    assert report["checkpoint_files"]["model.safetensors"]["verified"] is True
    assert report["checkpoint_revision"] == "c" * 40


def test_dependency_mismatch_fails_before_any_model_asset_download(staged_runtime, monkeypatch):
    state = staged_runtime
    monkeypatch.setattr(pinned_runtime.importlib.metadata, "version", lambda name: "9.9.9")
    with pytest.raises(ValueError, match="versions differ"):
        pinned_runtime.prepare_model_runtime(state.source, state.torch_home, state.hf_home)
    assert state.downloads == []


def test_preparation_rejects_model_import_from_another_checkout(staged_runtime, monkeypatch):
    state = staged_runtime
    monkeypatch.setitem(sys.modules, "mapanything", SimpleNamespace(
        __file__=str(state.source.parent / "other" / "mapanything" / "__init__.py"),
    ))
    with pytest.raises(ValueError, match="audited checkout"):
        pinned_runtime.prepare_model_runtime(state.source, state.torch_home, state.hf_home)


def test_preparation_rejects_changed_model_cache_bytes(staged_runtime):
    state = staged_runtime
    payload = state.asset.read_bytes()
    state.asset.write_bytes(b"!" + payload[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        pinned_runtime.prepare_model_runtime(state.source, state.torch_home, state.hf_home)
