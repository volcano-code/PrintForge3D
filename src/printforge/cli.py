"""Command-line interface for PrintForge3D."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from printforge import __version__
from printforge.reconstruction.colmap import run_colmap


def _doctor() -> int:
    checks = {
        "python": sys.version.split()[0],
        "colmap": shutil.which("colmap") or "not found (optional until reconstruction)",
    }
    for name in ("numpy", "open3d", "torch"):
        try:
            module = __import__(name)
            checks[name] = getattr(module, "__version__", "installed")
            if name == "torch":
                checks["cuda_available"] = str(module.cuda.is_available())
                if module.cuda.is_available():
                    checks["cuda_device_0"] = module.cuda.get_device_name(0)
        except ImportError:
            checks[name] = "not installed (optional)"
    print(json.dumps(checks, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="printforge", description="PrintForge3D toolkit")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="inspect optional local dependencies")
    colmap = sub.add_parser("colmap-run", help="run COLMAP sparse reconstruction")
    colmap.add_argument("--images", type=Path, required=True)
    colmap.add_argument("--workspace", type=Path, required=True)
    colmap.add_argument("--camera-model", default="OPENCV")
    colmap.add_argument("--single-camera", action="store_true")
    colmap.add_argument(
        "--quality", choices=("low", "medium", "high", "extreme"), default="high"
    )
    benchmark = sub.add_parser("synthetic-benchmark", help="evaluate analytic CPU geometry")
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--voxel-size", type=float, default=0.08)
    benchmark.add_argument("--image-size", type=int, default=48)
    visibility = sub.add_parser(
        "visibility-benchmark", help="compare visibility fusion under fixed analytic stress cases",
    )
    visibility.add_argument("--output", type=Path, required=True)
    consensus = sub.add_parser(
        "consensus-benchmark", help="compare three fusion policies and audit vertex-fan splitting",
    )
    consensus.add_argument("--output", type=Path, required=True)
    consensus.add_argument(
        "--require-baseline-hashes", action="store_true",
        help="require exact Phase 2.0 observation replay on its pinned CI runtime",
    )
    public = sub.add_parser(
        "public-rgbd-benchmark", help="fuse a fixed real TUM RGB-D sensor selection",
    )
    public.add_argument("--output", type=Path, required=True)
    public.add_argument("--cache", type=Path, required=True)
    public.add_argument("--offline", action="store_true", help="require verified cached data")
    model = sub.add_parser(
        "mapanything-smoke", help="run pinned real RGB-only MapAnything CPU integration",
    )
    model.add_argument("--output", type=Path, required=True)
    model.add_argument("--cache", type=Path, required=True, help="public RGB-D fixture cache")
    model.add_argument("--source-dir", type=Path, required=True)
    model.add_argument("--torch-home", type=Path, required=True)
    model.add_argument("--hf-home", type=Path, required=True)
    from printforge.evaluation.ablation_protocol import ablation_protocol

    ablation = sub.add_parser(
        "mapanything-ablation", help="run one fixed calibration/resolution/view CPU condition",
    )
    ablation.add_argument(
        "--case", required=True,
        choices=[case["case_id"] for case in ablation_protocol()["cases"]],
    )
    for name in ("output", "cache", "source-dir", "torch-home", "hf-home"):
        ablation.add_argument(f"--{name}", type=Path, required=True)
    summary = sub.add_parser(
        "mapanything-ablation-summary", help="compare the complete fixed eight-case experiment",
    )
    summary.add_argument("--inputs", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    from printforge.evaluation.captured_protocol import CASE_IDS, SCENE_IDS

    captured = sub.add_parser(
        "mapanything-captured", help="run a fixed captured-scene 3D model condition",
    )
    captured.add_argument("--scene", choices=SCENE_IDS, required=True)
    captured.add_argument("--case", choices=CASE_IDS, required=True)
    for name in ("output", "cache", "source-dir", "torch-home", "hf-home"):
        captured.add_argument(f"--{name}", type=Path, required=True)
    captured_summary = sub.add_parser(
        "mapanything-captured-summary", help="compare all twelve captured-scene conditions",
    )
    captured_summary.add_argument("--inputs", type=Path, required=True)
    captured_summary.add_argument("--output", type=Path, required=True)
    from printforge.evaluation.metric_protocol import NATIVE_CASE_IDS

    metric = sub.add_parser(
        "mapanything-metric", help="run fixed first-pair pose metric/nonmetric conditioning",
    )
    metric.add_argument("--scene", choices=SCENE_IDS, required=True)
    metric.add_argument("--case", choices=NATIVE_CASE_IDS, required=True)
    for name in ("output", "cache", "source-dir", "torch-home", "hf-home"):
        metric.add_argument(f"--{name}", type=Path, required=True)
    metric_summary = sub.add_parser(
        "mapanything-metric-summary", help="compare raw, baseline and native pose constraints",
    )
    metric_summary.add_argument("--inputs", type=Path, required=True)
    metric_summary.add_argument("--output", type=Path, required=True)
    geometric = sub.add_parser(
        "mapanything-geometric-summary",
        help="evaluate fixed hard camera constraints and RGB geometric refinement",
    )
    geometric.add_argument("--inputs", type=Path, required=True)
    geometric.add_argument("--output", type=Path, required=True)
    geometric.add_argument("--cache", type=Path, required=True)
    tracks = sub.add_parser(
        "mapanything-track-summary",
        help="evaluate fixed cross-view tracks and heldout RGB correction acceptance",
    )
    tracks.add_argument("--inputs", type=Path, required=True)
    tracks.add_argument("--output", type=Path, required=True)
    tracks.add_argument("--cache", type=Path, required=True)
    spatial = sub.add_parser(
        "mapanything-spatial-summary",
        help="compare unchanged candidates under spatial RGB validation on five fixed scenes",
    )
    for name in ("inputs", "output", "cache"):
        spatial.add_argument(f"--{name}", type=Path, required=True)
    from printforge.evaluation.spatial_protocol import EXTERNAL_SCENES

    external = sub.add_parser(
        "mapanything-external", help="run a pinned external-scene source condition on CPU",
    )
    external.add_argument("--scene", choices=EXTERNAL_SCENES, required=True)
    external.add_argument("--family", choices=("known_k", "pose_metric"), required=True)
    for name in ("output", "cache", "source-dir", "torch-home", "hf-home"):
        external.add_argument(f"--{name}", type=Path, required=True)
    from printforge.object_pipeline.cli import add_object_commands

    add_object_commands(sub)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command in {"object-validate", "object-run"}:
        from printforge.object_pipeline.cli import run_object_command

        return run_object_command(args, parser)
    if args.command == "mapanything-spatial-summary":
        from printforge.evaluation.spatial_summary import summarize_spatial

        try:
            report = summarize_spatial(args.inputs, args.output, args.cache)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print((args.output / "comparison.md").read_text(encoding="utf-8"))
        return 0 if report["passed"] else 1
    if args.command == "mapanything-external":
        from printforge.evaluation.model_external import run_external_case

        try:
            report = run_external_case(
                args.output, args.cache, scene_id=args.scene, family=args.family,
                source_dir=args.source_dir, torch_home=args.torch_home, hf_home=args.hf_home,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print(json.dumps({key: report.get(key) for key in (
            "protocol_version", "scene_id", "case", "status", "passed", "gates",
            "inference_seconds", "process_peak_rss_bytes",
        )}, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    if args.command == "mapanything-track-summary":
        from printforge.evaluation.track_summary import summarize_tracks

        try:
            report = summarize_tracks(args.inputs, args.output, args.cache)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print((args.output / "comparison.md").read_text(encoding="utf-8"))
        return 0 if report["passed"] else 1
    if args.command == "mapanything-geometric-summary":
        from printforge.evaluation.geometric_summary import summarize_geometric

        try:
            report = summarize_geometric(args.inputs, args.output, args.cache)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print((args.output / "comparison.md").read_text(encoding="utf-8"))
        return 0 if report["passed"] else 1
    if args.command == "doctor":
        return _doctor()
    if args.command == "mapanything-metric":
        from printforge.evaluation.model_metric import run_metric_case

        try:
            report = run_metric_case(
                args.output, args.cache, scene_id=args.scene, case_id=args.case,
                source_dir=args.source_dir, torch_home=args.torch_home, hf_home=args.hf_home,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print(json.dumps({key: report.get(key) for key in (
            "protocol_version", "scene_id", "case", "status", "passed", "gates",
            "inference_seconds", "process_peak_rss_bytes",
        )}, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    if args.command == "mapanything-metric-summary":
        from printforge.evaluation.metric_summary import summarize_metric

        try:
            report = summarize_metric(args.inputs, args.output)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print((args.output / "comparison.md").read_text(encoding="utf-8"))
        return 0 if report["passed"] else 1
    if args.command == "mapanything-captured":
        from printforge.evaluation.model_captured import run_captured_case

        try:
            report = run_captured_case(
                args.output, args.cache, scene_id=args.scene, case_id=args.case,
                source_dir=args.source_dir, torch_home=args.torch_home, hf_home=args.hf_home,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print(json.dumps({key: report.get(key) for key in (
            "protocol_version", "scene_id", "case", "status", "passed", "gates",
            "inference_seconds", "process_peak_rss_bytes",
        )}, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    if args.command == "mapanything-captured-summary":
        from printforge.evaluation.captured_summary import summarize_captured

        try:
            report = summarize_captured(args.inputs, args.output)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print((args.output / "comparison.md").read_text(encoding="utf-8"))
        return 0 if report["passed"] else 1
    if args.command == "mapanything-ablation":
        from printforge.evaluation.model_ablation import run_mapanything_ablation

        try:
            report = run_mapanything_ablation(
                args.output, args.cache, case_id=args.case, source_dir=args.source_dir,
                torch_home=args.torch_home, hf_home=args.hf_home,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print(json.dumps({key: report.get(key) for key in (
            "protocol_version", "case", "status", "passed", "gates", "inference_seconds",
            "process_peak_rss_bytes",
        )}, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    if args.command == "mapanything-ablation-summary":
        from printforge.evaluation.ablation_summary import summarize_ablation

        try:
            report = summarize_ablation(args.inputs, args.output)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print((args.output / "comparison.md").read_text(encoding="utf-8"))
        return 0 if report["passed"] else 1
    if args.command == "public-rgbd-benchmark":
        from printforge.evaluation.public_rgbd import run_public_rgbd_benchmark

        try:
            report = run_public_rgbd_benchmark(
                args.output, cache_dir=args.cache, download=not args.offline,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    if args.command == "mapanything-smoke":
        from printforge.evaluation.model_smoke import run_mapanything_smoke

        try:
            report = run_mapanything_smoke(
                args.output, args.cache, source_dir=args.source_dir,
                torch_home=args.torch_home, hf_home=args.hf_home,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    if args.command == "consensus-benchmark":
        from printforge.evaluation.consensus_benchmark import run_consensus_benchmark

        try:
            report = run_consensus_benchmark(
                args.output, require_baseline_hashes=args.require_baseline_hashes,
            )
        except (ValueError, OSError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    if args.command == "visibility-benchmark":
        from printforge.evaluation.visibility_benchmark import run_visibility_benchmark

        try:
            report = run_visibility_benchmark(args.output)
        except (ValueError, OSError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report["passed"] else 1
    if args.command == "synthetic-benchmark":
        from printforge.evaluation.synthetic import run_benchmark

        try:
            report = run_benchmark(
                args.output, voxel_size=args.voxel_size, image_size=args.image_size,
            )
        except (ValueError, OSError) as exc:
            parser.exit(2, f"printforge: error: {exc}\n")
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    if args.command == "colmap-run":
        try:
            result = run_colmap(
                args.images,
                args.workspace,
                args.camera_model,
                args.single_camera,
                args.quality,
            )
        except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
            parser.exit(2, f"printforge: error: {exc}\\n")
        print(json.dumps(result, indent=2))
        return 0
    parser.error("unknown command")
    return 2
