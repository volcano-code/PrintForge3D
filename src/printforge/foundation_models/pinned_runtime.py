"""Verify and stage the optional model runtime before any model execution.

The core package never imports Torch/Hugging Face here until preparation is
explicitly requested. Network access is only used to fetch the pinned files.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from importlib.resources import files
from pathlib import Path


def model_lock() -> dict:
    return json.loads(
        files("printforge.foundation_models").joinpath("mapanything_lock.json").read_text()
    )


def verify_file(path: Path, specification: dict) -> dict:
    """Require both the exact byte length and full SHA-256 of a cached asset."""
    path = Path(path)
    size = path.stat().st_size
    if size != specification["bytes"]:
        raise ValueError(f"size mismatch for {path.name}: {size}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != specification["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return {"bytes": size, "sha256": digest.hexdigest(), "verified": True}


def verify_checkout(directory: Path, revision: str) -> dict:
    directory = Path(directory).resolve(strict=True)
    head = subprocess.check_output(
        ["git", "-C", str(directory), "rev-parse", "HEAD"], text=True,
    ).strip()
    if head != revision:
        raise ValueError(f"unexpected source revision in {directory.name}: {head}")
    dirty = subprocess.check_output(
        ["git", "-C", str(directory), "status", "--porcelain"], text=True,
    ).strip()
    if dirty:
        raise ValueError(f"source checkout is not clean: {directory.name}")
    return {"revision": head, "working_tree_clean": True}


def resource_snapshot() -> dict:
    """Observed Linux runner resources; not a claim about all GitHub runners."""
    memory = {}
    info = Path("/proc/meminfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable", "SwapTotal"):
                memory[key + "_bytes"] = int(value.split()[0]) * 1024
    cgroup = Path("/sys/fs/cgroup/memory.max")
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory": memory,
        "cgroup_memory_limit": cgroup.read_text().strip() if cgroup.is_file() else None,
        "disk_free_bytes": shutil.disk_usage(Path.cwd()).free,
    }


def prepare_model_runtime(
    source_dir: Path, torch_home: Path, hf_home: Path,
) -> dict:
    """Stage fixed HF assets and audit source/runtime pins for local checkpoint use.

    DINOv2 is cloned at an exact SHA in Torch Hub's conventional cache directory.
    UniCeption's unqualified hub call resolves this already-present cache. The
    pinned MapAnything loader disables redundant pretrained encoder downloads.
    """
    lock = model_lock()
    source_dir = Path(source_dir).resolve(strict=True)
    torch_home = Path(torch_home).resolve(strict=True)
    hf_home = Path(hf_home).resolve()
    encoder_dir = torch_home / "hub" / lock["encoder_source"]["hub_cache_name"]
    sources = {
        "mapanything": verify_checkout(source_dir, lock["source"]["revision"]),
        "dinov2": verify_checkout(encoder_dir, lock["encoder_source"]["revision"]),
    }
    versions = {
        name: importlib.metadata.version(name) for name in lock["runtime_versions"]
    }
    if versions != lock["runtime_versions"]:
        raise ValueError(f"model runtime versions differ from the lock: {versions}")
    os.environ["TORCH_HOME"] = str(torch_home)
    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HF_HUB_CACHE"] = str(hf_home / "hub")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    from huggingface_hub import hf_hub_download

    checkpoint = lock["checkpoint"]
    verified = {}
    for name, spec in checkpoint["files"].items():
        print(f"Preparing pinned model asset: {name}", flush=True)
        path = hf_hub_download(
            repo_id=checkpoint["repository"], revision=checkpoint["revision"],
            filename=name, cache_dir=hf_home / "hub",
        )
        verified[name] = verify_file(Path(path), spec)
    import mapanything

    installed_source = Path(mapanything.__file__).resolve().parents[1]
    if installed_source != source_dir:
        raise ValueError("imported MapAnything does not come from the audited checkout")
    return {
        "sources": sources, "versions": versions,
        "checkpoint_repository": checkpoint["repository"],
        "checkpoint_revision": checkpoint["revision"],
        "checkpoint_files": verified,
        "checkpoint_loading": "explicit verified cache_dir and local_files_only=True",
        "encoder_loading": "pinned prepopulated Torch Hub cache; force_reload=False",
        "resources_before_loading": resource_snapshot(),
    }
