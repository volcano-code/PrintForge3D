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
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "doctor":
        return _doctor()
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
