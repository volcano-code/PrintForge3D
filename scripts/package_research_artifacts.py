"""Archive research evidence and split it into checksum-bound transport parts.

Individual Actions artifacts stay below the connector's 512 MiB download cap.
This standard-library script does not change any experiment output bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

PART_BYTES = 300 * 1024 * 1024
MAX_PARTS = 8


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def package_directory(source, output, *, part_bytes=PART_BYTES, max_parts=MAX_PARTS):
    source, output = Path(source), Path(output)
    if source.is_symlink() or not source.is_dir():
        raise ValueError("source must be a real directory")
    if output.resolve() == source.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError("transport output must be outside the experiment directory")
    if (isinstance(part_bytes, bool) or not isinstance(part_bytes, int) or part_bytes < 1
            or isinstance(max_parts, bool) or not isinstance(max_parts, int) or max_parts < 1):
        raise ValueError("part size and count must be positive integers")
    files = []
    for path in sorted(source.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("research archive cannot contain links or special files")
        if path.is_file():
            files.append(path)
    if not files or not (source / "report.json").is_file():
        raise ValueError("research archive requires files and report.json")
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    temporary = tempfile.NamedTemporaryFile(prefix="printforge-evidence-", suffix=".zip",
                                            dir=output.parent, delete=False)
    temporary.close()
    archive = Path(temporary.name)
    try:
        inventory = []
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as bundle:
            for path in files:
                relative = path.relative_to(source).as_posix()
                inventory.append({"path": relative, "size_bytes": path.stat().st_size,
                                  "sha256": _digest(path)})
                bundle.write(path, relative)
        size = archive.stat().st_size
        if size > part_bytes * max_parts:
            raise ValueError("research archive exceeds declared transport work bound")
        manifest = {
            "schema_version": "printforge-research-transport-v1",
            "source_report": {
                "sha256": _digest(source / "report.json"),
                "protocol_sha256": report.get("protocol_sha256"),
                "provenance": report.get("provenance"), "status": report.get("status"),
                "passed": report.get("passed"),
            },
            "archive": {"format": "ZIP_STORED", "size_bytes": size,
                        "sha256": _digest(archive), "file_count": len(files)},
            "split": {"part_size_bytes": part_bytes, "maximum_part_count": max_parts},
            "files": inventory, "parts": [],
        }
        with archive.open("rb") as stream:
            offset = 0
            while offset < size:
                index = len(manifest["parts"])
                part_dir = output / f"part-{index:03d}"
                part_dir.mkdir()
                target = part_dir / "data.bin"
                remaining = min(part_bytes, size - offset)
                count = remaining
                h = hashlib.sha256()
                with target.open("wb") as sink:
                    while remaining:
                        data = stream.read(min(1024 * 1024, remaining))
                        if not data:
                            raise OSError("unexpected end of research archive")
                        sink.write(data)
                        h.update(data)
                        remaining -= len(data)
                manifest["parts"].append({
                    "index": index, "file": f"part-{index:03d}/data.bin",
                    "offset": offset, "size_bytes": count, "sha256": h.hexdigest(),
                })
                offset += count
        manifest["split"]["part_count"] = len(manifest["parts"])
        payload = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        (output / "manifest.json").write_text(payload, encoding="utf-8")
        for part in manifest["parts"]:
            (output / Path(part["file"]).parent / "manifest.json").write_text(
                payload, encoding="utf-8",
            )
        # Publish the concise review report separately from the full byte archive.
        review = output / "review"
        review.mkdir()
        for name in ("report.json", "comparison.csv", "comparison.md"):
            if (source / name).is_file():
                shutil.copyfile(source / name, review / name)
        shutil.copyfile(output / "manifest.json", review / "manifest.json")
        return manifest
    finally:
        archive.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = package_directory(args.source, args.output)
    print(json.dumps({"archive": result["archive"], "split": result["split"]}, indent=2))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            stream.write(f"part_count={result['split']['part_count']}\n")


if __name__ == "__main__":
    main()
