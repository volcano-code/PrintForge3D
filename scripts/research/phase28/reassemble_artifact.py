"""Verify Phase 2.8 transport manifests, reassemble bytes and safely extract."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import tempfile
import traceback
import zipfile
import zlib
from pathlib import Path, PurePosixPath
from time import perf_counter

EXPECTED = {
    "source_commit": "bad9c0cad0729788b60961c2f7c1fcf37133b7af",
    "checkout_commit": "59636a0bd0d6acd28752a32c5a449c4e10fd034d",
    "github_run_url": "https://github.com/volcano-code/PrintForge3D/actions/runs/47330137099",
    "python_package_sha256": "aa113ad9eabea76c9091a483f41b7d50f0476f6d687a028d51d086c34427630f",
    "working_tree_dirty": False,
}
EXPECTED_PROTOCOL = "ea8034ee6bc45946602e6ffcae2f741dcc8969dee0b82cd9e5bcc96d6725c2d8"
PART_BYTES = 300 * 1024 * 1024
MAX_PARTS = 8
MAX_EXPANDED_BYTES = 6 * 1024**3
MAX_FILES = 10000


def fail(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name, *, positive=False):
    fail(type(value) is int and value >= (1 if positive else 0), name + ": invalid integer")
    return value


def hex_digest(value, name):
    fail(isinstance(value, str) and len(value) == 64
         and all(c in "0123456789abcdef" for c in value), name + ": invalid SHA-256")
    return value


def strict_json(payload):
    def pairs(values):
        result = {}
        for key, value in values:
            fail(key not in result, "duplicate JSON object key")
            result[key] = value
        return result

    def reject(value):
        raise ValueError("nonfinite JSON constant: " + value)
    return json.loads(payload, object_pairs_hook=pairs, parse_constant=reject)


def hash_file(path):
    digest = hashlib.sha256()
    count = 0
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            count += len(chunk)
    return count, digest.hexdigest()


def safe_name(name):
    fail(isinstance(name, str) and bool(name), "empty/non-string member path")
    path = PurePosixPath(name)
    fail(not path.is_absolute() and name == path.as_posix()
         and name != "." and "\x00" not in name and "\\" not in name
         and all(part not in {".", ".."} and ":" not in part for part in path.parts),
         "unsafe or noncanonical member path: " + repr(name))
    return path


def real_file(path):
    fail(not path.is_symlink() and path.is_file(), "expected regular file: " + str(path))
    fail(stat.S_ISREG(path.stat().st_mode), "special input file: " + str(path))


def check_report_binding(report, *, full=False):
    fail(isinstance(report, dict), "source report binding must be an object")
    fail(report.get("passed") is True and report.get("status") == "completed",
         "source report is not a completed successful result")
    fail(report.get("protocol_sha256") == EXPECTED_PROTOCOL, "unexpected source protocol")
    provenance = report.get("provenance")
    fail(isinstance(provenance, dict), "source provenance is missing")
    for key, expected in EXPECTED.items():
        fail(type(provenance.get(key)) is type(expected) and provenance[key] == expected,
             "external provenance mismatch: " + key)
    if full:
        protocol = report.get("protocol")
        fail(isinstance(protocol, dict), "source report protocol is missing")
        encoded = json.dumps(protocol, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()
        fail(hashlib.sha256(encoded).hexdigest() == EXPECTED_PROTOCOL,
             "actual source protocol content does not match its frozen SHA-256")


def validate_manifest(manifest, part_bytes, max_parts):
    fail(manifest.get("schema_version") == "printforge-research-transport-v1",
         "unexpected transport schema")
    check_report_binding(manifest.get("source_report"))
    hex_digest(manifest["source_report"].get("sha256"), "source report")
    archive, split = manifest.get("archive"), manifest.get("split")
    fail(isinstance(archive, dict) and isinstance(split, dict), "missing archive/split metadata")
    fail(archive.get("format") == "ZIP_STORED", "unexpected archive encoding")
    total = integer(archive.get("size_bytes"), "archive size", positive=True)
    fail(total <= part_bytes * max_parts, "archive exceeds transport work bound")
    hex_digest(archive.get("sha256"), "archive")
    count = integer(split.get("part_count"), "part count", positive=True)
    fail(split.get("part_size_bytes") == part_bytes
         and split.get("maximum_part_count") == max_parts, "unexpected transport split limits")
    fail(count == (total + part_bytes - 1) // part_bytes and count <= max_parts,
         "part count does not cover exact archive length")
    parts = manifest.get("parts")
    fail(isinstance(parts, list) and len(parts) == count, "incomplete part inventory")
    offset = 0
    for i, part in enumerate(parts):
        fail(isinstance(part, dict), "invalid part entry")
        fail(type(part.get("index")) is int and part["index"] == i,
             "part index does not follow its declared order")
        fail(type(part.get("offset")) is int and part["offset"] == offset,
             "noncontiguous part offset")
        fail(part.get("file") == f"part-{i:03d}/data.bin", "unexpected part file identity")
        size = integer(part.get("size_bytes"), "part size", positive=True)
        fail(size == min(part_bytes, total - offset), "part length differs from fixed split")
        hex_digest(part.get("sha256"), "part")
        offset += size
    fail(offset == total, "parts do not exactly cover the archive")
    files = manifest.get("files")
    fail(isinstance(files, list) and 0 < len(files) <= MAX_FILES, "invalid file inventory")
    fail(type(archive.get("file_count")) is int and archive["file_count"] == len(files),
         "archive file count mismatch")
    names, inventory, expanded = set(), {}, 0
    for item in files:
        fail(isinstance(item, dict), "invalid file entry")
        path = safe_name(item.get("path"))
        fail(str(path) not in names, "duplicate manifest file")
        names.add(str(path))
        size = integer(item.get("size_bytes"), "file size")
        hex_digest(item.get("sha256"), "file")
        expanded += size
        fail(expanded <= MAX_EXPANDED_BYTES, "manifest expansion exceeds work bound")
        inventory[str(path)] = item
    fail("report.json" in inventory, "missing report.json")
    for name in names:
        for ancestor in PurePosixPath(name).parents:
            fail(str(ancestor) not in names, "file/directory prefix collision")
    return inventory


def extract_checked(archive, destination, inventory):
    """Extract into a fresh temporary directory only after checking every member."""
    verified = []
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        fail(len(members) == len(inventory) <= MAX_FILES, "ZIP inventory length mismatch")
        names, total = set(), 0
        for member in members:
            safe_name(member.filename)
            fail(member.filename == member.orig_filename, "ZIP member name was truncated")
            fail(member.filename not in names, "duplicate ZIP member")
            names.add(member.filename)
            fail(member.filename in inventory, "ZIP member absent from manifest")
            fail(not member.is_dir(), "unexpected directory ZIP member")
            mode = member.external_attr >> 16
            fail(not stat.S_ISLNK(mode) and stat.S_IFMT(mode) in (0, stat.S_IFREG),
                 "ZIP link or special file")
            fail(member.compress_type == zipfile.ZIP_STORED and not member.flag_bits & 1,
                 "unexpected ZIP compression or encryption")
            fail(member.file_size == inventory[member.filename]["size_bytes"],
                 "ZIP declared length differs from file inventory")
            total += member.file_size
            fail(total <= MAX_EXPANDED_BYTES, "ZIP expansion exceeds work bound")
        fail(names == set(inventory), "ZIP file set differs from manifest")
        for member in members:
            target = destination.joinpath(*PurePosixPath(member.filename).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest, count, crc = hashlib.sha256(), 0, 0
            with bundle.open(member) as source, target.open("xb") as sink:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    count += len(chunk)
                    fail(count <= member.file_size, "ZIP file expanded beyond declared length")
                    crc = zlib.crc32(chunk, crc)
                    digest.update(chunk)
                    sink.write(chunk)
            fail(count == member.file_size, "extracted file length mismatch")
            fail((crc & 0xFFFFFFFF) == member.CRC, "ZIP CRC mismatch")
            fail(digest.hexdigest() == inventory[member.filename]["sha256"],
                 "extracted file SHA-256 mismatch")
            verified.append({"path": member.filename, "size_bytes": count,
                             "sha256": digest.hexdigest(), "crc32": f"{crc & 0xFFFFFFFF:08x}"})
    return {"file_count": len(verified), "expanded_bytes": total, "files": verified,
            "exact_file_inventory_verified": True, "all_crcs_verified": True}


def reassemble(parts_root, archive_path, destination, audit_output, *,
               part_bytes=PART_BYTES, max_parts=MAX_PARTS):
    parts_root, archive_path = Path(parts_root), Path(archive_path)
    destination, audit_output = Path(destination), Path(audit_output)
    for target in (archive_path, destination, audit_output):
        fail(not target.exists() and not target.is_symlink(),
             "refusing to overwrite " + str(target))
    started = perf_counter()
    result = {"passed": False, "expected_provenance": EXPECTED,
              "expected_protocol_sha256": EXPECTED_PROTOCOL,
              "parts_root": str(parts_root), "archive_path": str(archive_path),
              "destination": str(destination), "verified_parts": []}
    temporary_archive = temporary_output = None
    archive_published = output_published = False
    try:
        fail(parts_root.is_dir() and not parts_root.is_symlink(),
             "parts root must be a real directory")
        first_path = parts_root / "000" / "extracted" / "manifest.json"
        real_file(first_path)
        fail(first_path.stat().st_size <= 16 * 1024 * 1024, "transport manifest is oversized")
        payload = first_path.read_bytes()
        manifest = strict_json(payload)
        inventory = validate_manifest(manifest, part_bytes, max_parts)
        result["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
        result["manifest_bytes"] = len(payload)
        result["archive"] = manifest["archive"]
        result["source_report"] = manifest["source_report"]
        expected_dirs = {f"{i:03d}" for i in range(len(manifest["parts"]))}
        actual_dirs = {path.name for path in parts_root.iterdir() if path.is_dir()}
        fail(actual_dirs == expected_dirs, "downloaded part directory inventory differs")
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=".phase28-archive-", dir=archive_path.parent)
        os.close(descriptor)
        temporary_archive = Path(name)
        full_hash, full_size = hashlib.sha256(), 0
        with temporary_archive.open("wb") as combined:
            for i, part in enumerate(manifest["parts"]):
                part_dir = parts_root / f"{i:03d}" / "extracted"
                fail(not part_dir.parent.is_symlink() and not part_dir.is_symlink(),
                     "part extraction directory is a link")
                fail({path.name for path in part_dir.iterdir()} == {"data.bin", "manifest.json"},
                     "unexpected files in a transport part")
                metadata, data_file = part_dir / "manifest.json", part_dir / "data.bin"
                real_file(metadata)
                real_file(data_file)
                fail(metadata.read_bytes() == payload, "transport manifests differ byte-for-byte")
                digest, size = hashlib.sha256(), 0
                with data_file.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        size += len(chunk)
                        fail(size <= part["size_bytes"], "transport part exceeds declared bytes")
                        digest.update(chunk)
                        full_hash.update(chunk)
                        combined.write(chunk)
                fail(size == part["size_bytes"] and digest.hexdigest() == part["sha256"],
                     "transport part size or SHA-256 mismatch")
                fail(full_size == part["offset"], "actual part offset mismatch")
                full_size += size
                result["verified_parts"].append({**part, "downloaded_file": str(data_file)})
        fail(full_size == manifest["archive"]["size_bytes"]
             and full_hash.hexdigest() == manifest["archive"]["sha256"],
             "reassembled archive size or SHA-256 mismatch")
        temporary_output = Path(tempfile.mkdtemp(
            prefix=".phase28-extract-", dir=destination.parent,
        ))
        result["extraction"] = extract_checked(temporary_archive, temporary_output, inventory)
        report_path = temporary_output / "report.json"
        _, actual_report_sha = hash_file(report_path)
        fail(actual_report_sha == manifest["source_report"]["sha256"],
             "extracted report differs from manifest source binding")
        report = strict_json(report_path.read_bytes())
        check_report_binding(report, full=True)
        for key in ("provenance", "protocol_sha256", "status", "passed"):
            fail(report[key] == manifest["source_report"][key],
                 "actual report source binding mismatch: " + key)
        result["all_manifest_bytes_identical"] = True
        result["archive_sha256_verified"] = True
        result["source_report_sha256_verified"] = True
        fail(not destination.exists() and not destination.is_symlink(),
             "destination appeared while verification was running")
        # A hard link publishes the archive without replacing any existing path.
        os.link(temporary_archive, archive_path)
        archive_published = True
        temporary_archive.unlink()
        temporary_archive = None
        temporary_output.rename(destination)
        temporary_output = None
        output_published = True
        result["passed"] = True
    except Exception as exc:
        result["failure"] = {"type": type(exc).__name__, "message": str(exc),
                             "traceback": traceback.format_exc()}
    finally:
        if temporary_archive is not None:
            temporary_archive.unlink(missing_ok=True)
        if temporary_output is not None:
            shutil.rmtree(temporary_output)
        if not result["passed"] and archive_published and not output_published:
            archive_path.unlink()
    result["elapsed_seconds"] = perf_counter() - started
    audit_output.parent.mkdir(parents=True, exist_ok=True)
    with audit_output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if not result["passed"]:
        raise ValueError(result["failure"]["message"])
    return result


def self_test():
    repo = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "phase28_packager_selftest", repo / "scripts/package_research_artifacts.py",
    )
    packager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packager)
    frozen = strict_json((repo / "docs/research/phase28/frozen_protocol.json").read_bytes())
    with tempfile.TemporaryDirectory(prefix="transport-selftest-") as temporary:
        base = Path(temporary)
        source = base / "source"
        source.mkdir()
        report = {"status": "completed", "passed": True, "protocol": frozen["protocol"],
                  "protocol_sha256": EXPECTED_PROTOCOL, "provenance": EXPECTED,
                  "synthetic_transport_fixture": True}
        (source / "report.json").write_text(json.dumps(report), encoding="utf-8")
        (source / "payload.bin").write_bytes(bytes(range(256)) * 64)
        packaged = base / "packaged"
        manifest = packager.package_directory(source, packaged, part_bytes=4096, max_parts=32)
        parts = base / "parts"
        for part in manifest["parts"]:
            target = parts / f"{part['index']:03d}" / "extracted"
            shutil.copytree(packaged / Path(part["file"]).parent, target)
        result = reassemble(parts, base / "full.zip", base / "unpacked", base / "audit.json",
                            part_bytes=4096, max_parts=32)
        fail(result["passed"] and len(manifest["parts"]) > 1, "multipart positive self-test")
        fail((base / "unpacked/payload.bin").read_bytes() == (source / "payload.bin").read_bytes(),
             "self-test payload changed")
        corrupted = parts / "000/extracted/data.bin"
        original = corrupted.read_bytes()
        corrupted.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        rejected_part = False
        try:
            reassemble(parts, base / "bad.zip", base / "bad", base / "bad-audit.json",
                       part_bytes=4096, max_parts=32)
        except ValueError:
            rejected_part = True
        fail(rejected_part and not (base / "bad.zip").exists() and not (base / "bad").exists(),
             "corrupted part was published")
        corrupted.write_bytes(original)
        metadata = parts / "001/extracted/manifest.json"
        metadata.write_bytes(metadata.read_bytes() + b" ")
        rejected_manifest = False
        try:
            reassemble(parts, base / "different.zip", base / "different", base / "different.json",
                       part_bytes=4096, max_parts=32)
        except ValueError:
            rejected_manifest = True
        fail(rejected_manifest, "different manifest bytes accepted")
        for bad in ("../escape", "/absolute", "C:/escape", "a\\b", "a/./b", "a//b", "a/../b"):
            try:
                safe_name(bad)
            except ValueError:
                continue
            raise AssertionError("unsafe path was accepted: " + bad)
        return {"passed": True, "part_count": len(manifest["parts"]),
                "archive_bytes": manifest["archive"]["size_bytes"],
                "corrupted_part_rejected": True, "different_manifest_bytes_rejected": True,
                "unsafe_paths_rejected": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, default=Path("artifacts/github-phase28/parts"))
    parser.add_argument("--archive", type=Path,
                        default=Path("artifacts/github-phase28/spatial-original.zip"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/github-phase28/spatial-summary"))
    parser.add_argument("--audit", type=Path,
                        default=Path("artifacts/phase28-review/artifact_reassembly.json"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    result = reassemble(args.parts, args.archive, args.output, args.audit)
    print(json.dumps({"passed": result["passed"], "archive": result["archive"],
                      "file_count": result["extraction"]["file_count"],
                      "expanded_bytes": result["extraction"]["expanded_bytes"],
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
