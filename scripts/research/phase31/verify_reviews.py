"""Check retained Phase 3.1 reviews in preinstalled cloud Chrome.

This binds the caller's expected production commit/run to retained inputs,
reports and actual HTML/NPZ arrays, then reuses the Phase 3.0 real-browser checks.
Empty/failed reconstruction outcomes remain explicit unavailable reviews. No
browser is downloaded, no model is invoked and no geometry quality is certified.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import re
import subprocess
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from printforge.object_pipeline.contracts import load_object_job
from printforge.object_pipeline.roi import validate_sampling_record

_HELPER_PATH = Path(__file__).resolve().parents[1] / "phase30/verify_review_browser.py"
_HELPER_SPEC = importlib.util.spec_from_file_location("phase30_review_browser", _HELPER_PATH)
legacy = importlib.util.module_from_spec(_HELPER_SPEC)
_HELPER_SPEC.loader.exec_module(legacy)
require = legacy.require
_CONDITIONS = ("full_frame", "mask_roi")
_ARTIFACTS = {
    "predictions.npz", "prediction.json", "fusion.npz", "fusion.json", "raw_mesh.npz",
    "mesh.npz", "mesh.json", "report.json", "mesh.obj",
}


def identity(path):
    data = path.read_bytes()
    return {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _file(root, relative):
    name = PurePosixPath(relative)
    require(not name.is_absolute() and ".." not in name.parts and str(name) == relative,
            "unsafe relative evidence path")
    path = root
    for component in name.parts:
        path = path / component
        require(not path.is_symlink(), "symlink in evidence path: " + relative)
    require(path.is_file() and path.resolve().is_relative_to(root),
            "missing or escaping evidence path: " + relative)
    return path


def _json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key: " + key)
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("nonfinite JSON value: " + value)

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_constant=invalid)


def _same_record(value, expected, label):
    require(isinstance(value, dict) and value == expected, label + " identity differs")


def _git(*args):
    return subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parents[3]), *args], text=True,
    ).strip()


def bind_source(root, expected_source, expected_run_id, expected_run_attempt, result):
    require(re.fullmatch(r"[0-9a-f]{40}", expected_source) is not None,
            "expected source must be a complete lowercase Git commit")
    require(expected_run_id and expected_run_id.isdigit(),
            "an expected producing GitHub run ID must be supplied or set in the environment")
    require(expected_run_attempt and expected_run_attempt.isdigit(),
            "an expected producing GitHub run attempt is required")
    summary_path = _file(root, "case_summary.json")
    source_path = _file(root, "source_provenance.json")
    protocol_path = _file(root, "protocol.json")
    case, source = _json(summary_path), _json(source_path)
    require(case.get("schema_version") == "printforge-paired-object-case-v1",
            "unsupported paired case summary")
    _same_record(case.get("source_provenance"), identity(source_path), "source provenance")
    require(case.get("protocol_sha256") == identity(protocol_path)["sha256"],
            "retained protocol digest differs from case summary")
    require(source.get("git_head") == expected_source
            and source.get("git_head_tree") == _git("rev-parse", expected_source + "^{tree}")
            and source.get("git_status_porcelain") == "", "producing Git source/tree mismatch")
    github = source.get("github", {})
    require(github.get("GITHUB_SHA") == expected_source
            and github.get("GITHUB_RUN_ID") == expected_run_id
            and github.get("GITHUB_RUN_ATTEMPT") == expected_run_attempt,
            "producing GitHub commit/run/attempt mismatch")
    validation_head = _git("rev-parse", "HEAD")
    if os.getenv("GITHUB_SHA"):
        require(os.environ["GITHUB_SHA"] == validation_head,
                "browser validation checkout differs from its GitHub environment")
    require(_git("status", "--porcelain") == "", "browser validation tracked source is not clean")
    files = source.get("phase31_files")
    require(isinstance(files, dict) and files, "producer phase31 source-file hashes are missing")
    for name, expected in files.items():
        pure = PurePosixPath(name)
        require(not pure.is_absolute() and ".." not in pure.parts and str(pure) == name
                and isinstance(expected, dict) and set(expected) == {"sha256", "size_bytes"}
                and isinstance(expected["sha256"], str)
                and re.fullmatch(r"[0-9a-f]{64}", expected["sha256"]) is not None
                and type(expected["size_bytes"]) is int and expected["size_bytes"] >= 0,
                "invalid producing source-file identity")
        raw = subprocess.check_output([
            "git", "-C", str(Path(__file__).resolve().parents[3]),
            "show", f"{expected_source}:{name}",
        ])
        require({"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)} == expected,
                "producing source-file bytes do not match expected Git commit: " + name)
    result["case_identity"] = {
        "case_id": case.get("case_id"), "production_commit": expected_source,
        "production_tree": source["git_head_tree"], "production_run_id": expected_run_id,
        "production_run_attempt": expected_run_attempt,
        "validation_commit": validation_head, "validation_tree": _git("rev-parse", "HEAD^{tree}"),
        "validation_run_id": os.getenv("GITHUB_RUN_ID"),
        "case_summary": identity(summary_path), "source_provenance": identity(source_path),
        "protocol": identity(protocol_path), "phase31_source_files_verified_against_git": True,
        "scope": "Caller-supplied expected identity and retained-byte binding; no signature or "
                 "independent geometry/physical-accuracy attestation.",
    }
    return case


def _condition_summary(root, name, entry):
    require(isinstance(entry, dict), "missing condition summary entry")
    require(entry.get("summary_file") == name + "/summary.json", "condition summary path differs")
    path = _file(root, name + "/summary.json")
    _same_record(entry.get("summary_identity"), identity(path), "condition summary")
    summary = _json(path)
    require(summary.get("schema_version") == "printforge-paired-object-condition-v1"
            and summary.get("status") == entry.get("status"), "condition schema/status mismatch")
    require(summary.get("review") == entry.get("review"), "case/condition review record differs")
    return summary


def _mesh(path):
    require(path.stat().st_size <= 512 * 1024**2, "mesh NPZ exceeds review bound")
    with zipfile.ZipFile(path) as archive:
        require(sum(item.file_size for item in archive.infolist()) <= 512 * 1024**2,
                "expanded mesh exceeds review bound")
    with np.load(path, allow_pickle=False) as arrays:
        vertices, faces = arrays["vertices"], arrays["faces"]
    require(vertices.ndim == 2 and vertices.shape[1:] == (3,) and vertices.dtype.kind in "iuf"
            and np.isfinite(vertices).all() and faces.ndim == 2 and faces.shape[1:] == (3,)
            and faces.dtype.kind in "iu"
            and (not faces.size or 0 <= faces.min() <= faces.max() < len(vertices)),
            "invalid retained mesh arrays")
    return vertices, faces


def _decode_thumbnail(url):
    require(isinstance(url, str) and url.startswith("data:image/png;base64,")
            and len(url) <= 2 * 1024**2, "invalid embedded review thumbnail")
    raw = base64.b64decode(url.split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(raw)) as image:
        require(image.format == "PNG" and 0 < image.width <= 360 and 0 < image.height <= 220,
                "thumbnail format or dimensions differ")
        require(getattr(image, "n_frames", 1) == 1, "animated review thumbnail")
        return np.asarray(image.convert("RGB")).copy()


def _bind_photos(payload, job):
    require(len(payload.get("photos", [])) == len(job.views) == 8,
            "expected eight retained input views")
    for photo, view in zip(payload["photos"], job.views, strict=True):
        require(photo["id"] == view.image_id
                and photo["original_size"] == [view.image.width, view.image.height],
                "HTML photo identity or order differs")
        with Image.open(view.image.path) as opened:
            rgb = opened.convert("RGB")
        try:
            rgb.thumbnail((360, 220), Image.Resampling.LANCZOS)
            expected = np.asarray(rgb).copy()
            require(np.array_equal(_decode_thumbnail(photo["rgb"]), expected),
                    "HTML RGB thumbnail differs from prepared input")
            overlay = expected.copy()
            require(view.mask is not None, "paired review requires an input mask")
            with Image.open(view.mask.path) as opened:
                mask = np.asarray(opened.resize(rgb.size, Image.Resampling.NEAREST)) > 0
            overlay[mask] = np.rint(0.58 * overlay[mask] + 0.42 * np.array(
                [20, 185, 150], dtype=np.float64,
            )).astype(np.uint8)
            require(np.array_equal(_decode_thumbnail(photo["overlay"]), overlay),
                    "HTML mask thumbnail differs from prepared input")
        finally:
            rgb.close()


def bind_condition(root, name, entry, result):
    summary = _condition_summary(root, name, entry)
    require(summary.get("status") == "completed", "completed case contains incomplete condition")
    job = load_object_job(_file(root, name + "/inputs/job.json"))
    sampling = _json(_file(root, name + "/inputs/sampling.json"))
    validate_sampling_record(_file(root, "original/job.json"), job, sampling)
    require(sampling["condition"] == name, "condition uses another sampling transform")
    report_path = _file(root, name + "/task/report.json")
    report = _json(report_path)
    require(report.get("status") == "completed" and report.get("job_id") == job.job_id
            and report.get("object_id") == job.object_id, "completed task identity mismatch")
    require(report.get("job") == json.loads(json.dumps(job.to_dict())),
            "retained report input snapshot differs from actual files")
    require(summary.get("job_manifest_sha256") == job.manifest_sha256
            and summary.get("job_fingerprint") == job.fingerprint, "summary job identity differs")
    artifacts = summary.get("artifacts")
    require(isinstance(artifacts, dict) and _ARTIFACTS - {"mesh.obj"} <= artifacts.keys()
            and artifacts.keys() <= _ARTIFACTS, "condition artifact inventory is incomplete")
    for filename, record in artifacts.items():
        _same_record(record, identity(_file(root, name + "/task/" + filename)), filename)
    for stage in ("prediction", "fusion", "mesh"):
        stage_artifacts = report.get("artifacts", {}).get(stage)
        require(isinstance(stage_artifacts, dict) and stage_artifacts, "report artifacts missing")
        for filename, record in stage_artifacts.items():
            require(filename in artifacts, "report artifact missing from condition summary")
            _same_record(record, artifacts[filename], "report " + filename)
    meshes = {key: _mesh(_file(root, name + "/task/" + filename))
              for key, filename in (("raw", "raw_mesh.npz"), ("derived", "mesh.npz"))}
    result["retained_input"] = {
        "condition_summary": identity(_file(root, name + "/summary.json")),
        "job_manifest_sha256": job.manifest_sha256, "job_fingerprint": job.fingerprint,
        "sampling": identity(_file(root, name + "/inputs/sampling.json")),
        "report": identity(report_path), "artifacts": artifacts,
        "original_to_prepared_pixels_and_K_verified": True,
        "geometry_accuracy_verified": False, "physical_scale_verified": False,
    }
    review = summary.get("review", {})
    if not len(meshes["derived"][1]):
        require(not len(meshes["raw"][1]), "raw/derived empty-mesh status differs")
        require(review == {"status": "unavailable", "reason": "empty_mesh"},
                "empty mesh does not have an explicit unavailable review")
        require(not (root / name / "review.html").exists(), "empty mesh has a stale HTML review")
        result.update(status="unavailable_empty_mesh", browser_execution_performed=False,
                      reason="Raw and derived arrays contain zero faces; no controls checked.")
        return None
    require(len(meshes["raw"][1]) > 0, "nonempty derived mesh has empty raw mesh")
    require(review.get("status") == "ready" and review.get("file") == "review.html",
            "nonempty condition is missing a ready review")
    html_path = _file(root, name + "/review.html")
    _same_record({k: review.get(k) for k in ("size_bytes", "sha256")}, identity(html_path), "HTML")
    html = html_path.read_bytes()
    parser = legacy.PayloadParser()
    parser.feed(html.decode("utf-8"))
    require(len(parser.payloads) == 1, "expected exactly one review-data element")
    payload = json.loads(parser.payloads[0])
    require(payload.get("object_id") == job.object_id, "HTML object differs")
    require(payload["metadata"]["input_manifest_sha256"] == job.manifest_sha256
            and payload["metadata"]["engine"] == report["engine"], "HTML/report source differs")
    require(payload["topology"] == report["mesh"]["topology"]
            and payload["raw_topology"] == report["mesh"]["raw_topology"],
            "HTML topology records differ from report")
    require(payload["verified"] == {key: report[key] for key in (
        "physical_scale_verified", "whole_object_coverage_verified",
        "surface_accuracy_verified", "printability_verified",
    )}, "HTML quality-status labels differ from report")
    for key, filename in (("raw", "raw_mesh.npz"), ("derived", "mesh.npz")):
        rendered = payload["meshes"][key]
        require(rendered["sha256"] == artifacts[filename]["sha256"]
                and np.array_equal(meshes[key][0], np.asarray(rendered["vertices"]))
                and np.array_equal(meshes[key][1], np.asarray(rendered["faces"])),
                "HTML mesh arrays differ from retained NPZ")
    _bind_photos(payload, job)
    result["retained_input"].update(
        html=identity(html_path), html_npz_arrays_exact_equal=True,
        thumbnails_match_prepared_inputs=True, original_html_modified=False,
    )
    job.verify_inputs()
    return html, payload, meshes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-root", type=Path, required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-run-id", default=os.getenv("GITHUB_RUN_ID"))
    parser.add_argument("--expected-run-attempt", default=os.getenv("GITHUB_RUN_ATTEMPT"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "schema_version": "printforge-phase31-browser-review-v1", "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "conditions": {},
        "browser_execution_performed": False, "browser_download_performed": False,
        "new_model_inference_executed": False, "script": identity(Path(__file__)),
        "phase30_helper": identity(_HELPER_PATH),
        "limitations": [
            "Retained data/identity and browser behavior checks, not independent geometry accuracy",
            "One preinstalled headless Chrome version and two fixed viewport sizes",
            "Empty or failed reconstruction reviews are unavailable, never successful interactions",
            "Actual CJK glyph assertion covers h1; broader text needs screenshot inspection",
            "Research OBJ download is separate from pipeline topology-gated export acceptance",
        ],
    }
    legacy.write_result(args.output, result)
    try:
        require(not args.case_root.is_symlink(), "case root must not be a symlink")
        root = args.case_root.resolve(strict=True)
        case = bind_source(root, args.expected_source, args.expected_run_id,
                           args.expected_run_attempt, result)
        entries = case.get("conditions", {})
        require(isinstance(entries, dict) and entries.keys() <= set(_CONDITIONS),
                "unknown paired condition")
        if case.get("status") == "failed":
            for name, entry in entries.items():
                if "summary_identity" in entry:
                    _condition_summary(root, name, entry)
            result.update(status="unavailable_failed_case", case_status="failed",
                          reason="Producer retained a failed case; no browser interaction claimed.")
        else:
            require(case.get("status") == "completed" and set(entries) == set(_CONDITIONS),
                    "paired case is not complete")
            available = {}
            for name in _CONDITIONS:
                item = {"condition": name, "status": "running", "viewports": [],
                        "browser_execution_performed": False}
                result["conditions"][name] = item
                bound = bind_condition(root, name, entries[name], item)
                if bound is not None:
                    available[name] = bound
            if available:
                result["runtime"] = {
                    "python": platform.python_version(), "platform": platform.platform(),
                    **{name: importlib.metadata.version(name)
                       for name in ("playwright", "numpy", "Pillow")},
                }
                legacy.font_environment(result)
                executable = legacy.installed_browser(result)
                from playwright.sync_api import sync_playwright

                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(
                        executable_path=executable, headless=True,
                        args=["--disable-gpu", "--disable-dev-shm-usage",
                              "--disable-background-networking"], timeout=30000,
                    )
                    result["browser"] = {
                        "executable": executable, "version": browser.version, "headless": True,
                        "gpu_disabled": True, "fresh_contexts": True, "user_session_used": False,
                    }
                    result["browser_execution_performed"] = True
                    try:
                        for name, (html, payload, meshes) in available.items():
                            folder = args.output / name
                            folder.mkdir()
                            item = result["conditions"][name]
                            with legacy.retained_server(html) as base_url:
                                item.update(browser_execution_performed=True,
                                            served_html_sha256=legacy.digest(html),
                                            http_origin=base_url)
                                for label, viewport in (
                                    ("desktop", {"width": 1440, "height": 1000}),
                                    ("narrow", {"width": 390, "height": 844}),
                                ):
                                    legacy.exercise_page(browser, base_url, payload, meshes,
                                                         folder, item, label, viewport)
                            item["status"] = "passed"
                            legacy.write_result(folder, item)
                    finally:
                        browser.close()
            result["status"] = ("passed" if len(available) == len(_CONDITIONS)
                                else "completed_with_unavailable_reviews")
            result["successful_review_conditions"] = len(available)
            result["unavailable_review_conditions"] = len(_CONDITIONS) - len(available)
    except Exception as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error),
                           "traceback": traceback.format_exc()}
    result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    legacy.write_result(args.output, result)
    print(json.dumps({"status": result["status"], "output": str(args.output),
                      "browser_execution_performed": result["browser_execution_performed"]}))
    return 1 if result["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
