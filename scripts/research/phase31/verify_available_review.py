"""Supplementary browser audit of a completed condition in the failed NAVI case.

Read the exact retained full_frame HTML from the pinned producing run. Preserve
the paired case failure, the unavailable ROI and the original browser skip. This
invokes no model and writes only to a new directory outside the retained case.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import traceback
from datetime import datetime, timezone
from pathlib import Path

SOURCE = "8cbfbf1a3d339a162024ca556158a477884af989"
RUN_ID = "48784077545"
RUN_ATTEMPT = "1"
CASE_ID = "navi_rhino"
CONDITION = "full_frame"
_BINDER_PATH = Path(__file__).resolve().with_name("verify_reviews.py")
_SPEC = importlib.util.spec_from_file_location("phase31_retained_review", _BINDER_PATH)
binding = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(binding)
legacy = binding.legacy
require = binding.require


def retained_inventory(root):
    """Bind every original case file, including failed-condition evidence."""
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "retained case must not contain symlinks")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            result[relative] = binding.identity(binding._file(root, relative))
    require(bool(result), "retained case is empty")
    return result


def bind_available(root, condition, case, result):
    """Bind completed HTML without changing the parent case's failed status."""
    require(case.get("case_id") == CASE_ID and case.get("status") == "failed",
            "supplementary audit requires the retained failed NAVI case")
    require(condition == CONDITION, "this supplement is scoped to NAVI full_frame")
    entries = case.get("conditions")
    require(isinstance(entries, dict) and set(entries) == {"full_frame", "mask_roi"},
            "the original paired condition records are required")
    summaries = {name: binding._condition_summary(root, name, entry)
                 for name, entry in entries.items()}
    selected = summaries[condition]
    require(selected.get("status") == "completed"
            and selected.get("review", {}).get("status") == "ready",
            "selected condition must already be completed with ready HTML")
    require(summaries["mask_roi"].get("status") == "failed"
            and summaries["mask_roi"].get("review", {}).get("status") == "unavailable",
            "the retained failed/unavailable ROI status must remain unchanged")
    prior_path = binding._file(root, "browser/browser_validation.json")
    prior = binding._json(prior_path)
    require(prior.get("status") == "unavailable_failed_case"
            and prior.get("browser_execution_performed") is False,
            "the original case-level browser skip must be retained")
    prior_identity = prior.get("case_identity", {})
    require(prior_identity.get("production_commit") == SOURCE
            and prior_identity.get("production_run_id") == RUN_ID
            and prior_identity.get("production_run_attempt") == RUN_ATTEMPT
            and prior_identity.get("case_id") == CASE_ID,
            "the original browser skip belongs to another producer")
    for filename, key in (("case_summary.json", "case_summary"),
                          ("source_provenance.json", "source_provenance"),
                          ("protocol.json", "protocol")):
        require(prior_identity.get(key) == binding.identity(binding._file(root, filename)),
                "the original browser skip is not bound to these case bytes")
    result["original_outcome"] = {
        "case_id": CASE_ID, "case_status": "failed",
        "conditions": {name: {"status": summary["status"], "review": summary["review"]}
                       for name, summary in summaries.items()},
        "original_browser_result": binding.identity(prior_path),
        "original_browser_status": prior["status"],
        "paired_case_passed": False,
    }
    item = {"condition": condition, "status": "running", "viewports": [],
            "browser_execution_performed": False,
            "scope": "Supplementary completed-condition browser audit; not a paired-case pass"}
    result["conditions"] = {condition: item}
    available = binding.bind_condition(root, condition, entries[condition], item)
    require(available is not None, "selected ready HTML must have a nonempty retained mesh")
    return available, item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-root", type=Path, required=True)
    parser.add_argument("--condition", required=True, choices=(CONDITION,))
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument("--expected-run-attempt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.case_root.is_symlink(), "case root must not be a symlink")
    root = args.case_root.resolve(strict=True)
    require(root.is_dir(), "case root must be a directory")
    output = args.output.absolute()
    require(not output.exists() and not output.is_symlink(), "use a new output directory")
    require(not output.resolve().is_relative_to(root),
            "supplementary output must remain outside the original retained case")
    require(not any(parent.is_symlink() for parent in output.parents),
            "output parents must not contain symlinks")
    output.mkdir(parents=True)
    result = {
        "schema_version": "printforge-phase31-supplementary-browser-review-v1",
        "audit_kind": "supplementary_completed_condition_browser_audit",
        "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_condition": args.condition, "conditions": {},
        "paired_case_passed": False, "original_case_status": "failed",
        "original_failed_condition": "mask_roi", "original_failed_condition_repaired": False,
        "browser_execution_performed": False, "browser_download_performed": False,
        "new_model_inference_executed": False, "production_artifacts_modified": False,
        "original_html_modified": False, "script": binding.identity(Path(__file__)),
        "phase31_binding_helper": binding.identity(_BINDER_PATH),
        "phase30_browser_helper": binding.identity(Path(legacy.__file__)),
        "limitations": [
            "Only the completed NAVI full_frame condition is audited in this supplement",
            "Original paired case remains failed and ROI remains unavailable",
            "Browser/OBJ equality does not establish surface accuracy or physical printability",
            "One preinstalled headless Chrome and two desktop-browser viewport sizes",
            "Actual CJK glyph assertion covers h1; inspect remaining text in screenshots",
            "Research OBJ downloads are separate from pipeline export acceptance",
        ],
    }
    legacy.write_result(output, result)
    original_files = None
    try:
        require((args.expected_source, args.expected_run_id, args.expected_run_attempt)
                == (SOURCE, RUN_ID, RUN_ATTEMPT), "the producing source/run is not the pinned case")
        case = binding.bind_source(root, args.expected_source, args.expected_run_id,
                                   args.expected_run_attempt, result)
        original_files = retained_inventory(root)
        result["original_case_files"] = original_files
        (html, payload, meshes), item = bind_available(root, args.condition, case, result)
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
                      "--disable-background-networking"],
                timeout=30000,
            )
            result["browser"] = {
                "executable": executable, "version": browser.version, "headless": True,
                "gpu_disabled": True, "fresh_contexts": True, "user_session_used": False,
            }
            result["browser_execution_performed"] = True
            try:
                folder = output / args.condition
                folder.mkdir()
                with legacy.retained_server(html) as base_url:
                    item.update(browser_execution_performed=True,
                                served_html_sha256=legacy.digest(html), http_origin=base_url)
                    for label, viewport in (
                        ("desktop", {"width": 1440, "height": 1000}),
                        ("narrow", {"width": 390, "height": 844}),
                    ):
                        legacy.exercise_page(browser, base_url, payload, meshes,
                                             folder, item, label, viewport)
                item["status"] = "passed_supplementary_condition_review"
                legacy.write_result(folder, item)
            finally:
                browser.close()
        result["status"] = "passed_supplementary_completed_condition_review"
    except Exception as error:
        result["status"] = "failed_supplementary_condition_review"
        result["error"] = {"type": type(error).__name__, "message": str(error),
                           "traceback": traceback.format_exc()}
    finally:
        if original_files is not None:
            try:
                current_files = retained_inventory(root)
                result["production_artifacts_modified"] = current_files != original_files
                require(current_files == original_files,
                        "original retained case files changed during the supplementary audit")
                result["original_case_files_unchanged"] = True
                result["original_case_file_count_verified"] = len(original_files)
            except Exception as error:
                result["status"] = "failed_supplementary_condition_review"
                result["original_case_files_unchanged"] = False
                result["preservation_error"] = {"type": type(error).__name__, "message": str(error)}
        result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        legacy.write_result(output, result)
    print(json.dumps({"status": result["status"], "selected_condition": args.condition,
                      "paired_case_passed": False, "original_case_status": "failed",
                      "browser_execution_performed": result["browser_execution_performed"],
                      "output": str(output)}))
    return 0 if result["status"] == "passed_supplementary_completed_condition_review" else 1


if __name__ == "__main__":
    raise SystemExit(main())
