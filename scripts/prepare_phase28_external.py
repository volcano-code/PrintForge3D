"""Freeze two predeclared TUM selections without decoding image pixels."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# This acquisition step needs only the standard library and source metadata
# helpers; it deliberately does not install image/model extras.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from printforge.datasets.tum_external import (  # noqa: E402
    EXTERNAL_SCENE_IDS,
    prepare_external_selection,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=EXTERNAL_SCENE_IDS, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = prepare_external_selection(args.cache, args.scene, args.output)
    except Exception as error:
        failure = {
            "scene_id": args.scene, "status": "failed", "passed": False,
            "failure": {"type": type(error).__name__, "message": str(error)},
            "model_inference_executed": False, "algorithm_evaluation_executed": False,
        }
        # A separate failure file does not replace a previously published output.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        failure_file = args.output.parent / f"{args.scene}-failure.json"
        with failure_file.open("x", encoding="utf-8") as stream:
            json.dump(failure, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(failure, indent=2), flush=True)
        return 1
    print(json.dumps({
        "scene_id": report["scene_id"], "passed": report["passed"],
        "manifest": report["manifest"], "transport": report["transport"],
        "archive_scan": report["archive_scan"], "elapsed_seconds": report["elapsed_seconds"],
        "decoded_text_members": report["decoded_text_members"],
        "model_inference_executed": report["model_inference_executed"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
