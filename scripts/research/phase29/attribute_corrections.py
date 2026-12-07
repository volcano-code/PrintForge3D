"""Run the frozen four-way correction diagnosis on a complete retained artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from printforge.evaluation.correction_attribution import (  # noqa: E402
    attribute_spatial_artifact,
    attribution_markdown,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="reassembled spatial-summary")
    parser.add_argument("--protocol", type=Path,
                        default=ROOT / "docs/research/phase29/attribution_protocol.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, help="defaults to the output JSON's .md sibling")
    args = parser.parse_args()
    args.markdown = args.markdown or args.output.with_suffix(".md")
    if args.output.exists() or args.markdown.exists():
        parser.error("use fresh result paths; existing diagnostics are not overwritten")
    report = attribute_spatial_artifact(args.root, args.protocol)
    report["driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.markdown.write_text(attribution_markdown(report), encoding="utf-8")
    print(json.dumps({"status": report["status"], "rows": report["row_count"],
                      "max_published_rmse_difference_m": report["max_published_rmse_difference_m"],
                      "protocol_sha256": report["protocol_sha256"]}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
