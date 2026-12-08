"""Object task commands with lazy optional model loading."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path


def _read_object(path: Path) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                        parse_constant=reject)
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return result


def add_object_commands(sub: argparse._SubParsersAction) -> None:
    validate = sub.add_parser("object-validate", help="validate one object's input manifest")
    validate.add_argument("--manifest", type=Path, required=True)
    run = sub.add_parser("object-run", help="resume prediction, fusion, mesh and report stages")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--config", type=Path, help="PipelineConfig JSON; lengths are in metres")
    run.add_argument("--backend", choices=("npz", "mapanything"), default="npz")
    run.add_argument("--predictions", type=Path, help="retained prediction bundle for npz backend")
    run.add_argument("--prediction-metadata", type=Path,
                     help="explicit units, frames and identities for a legacy NPZ")
    run.add_argument("--model-config", type=Path,
                     help="MapAnything preprocessing JSON (optional; defaults to 518 mapping)")
    for name in ("source-dir", "torch-home", "hf-home"):
        run.add_argument(f"--{name}", type=Path, help="pinned CPU model runtime location")


def _model_options(values: dict) -> dict:
    """Reject unsupported preprocessing before preparing any model assets."""
    allowed = {"resolution", "norm_type", "resize_mode", "size", "mask_edges"}
    if set(values) - allowed:
        raise ValueError(f"unknown model configuration fields: {sorted(set(values) - allowed)}")
    if values.get("norm_type", "dinov2") != "dinov2":
        raise ValueError("the pinned CPU model requires norm_type=dinov2")
    if not isinstance(values.get("mask_edges", True), bool):
        raise ValueError("mask_edges must be boolean")
    resolution = values.get("resolution", 518)
    if type(resolution) is not int or resolution <= 0:
        raise ValueError("resolution must be a positive integer")
    mode, size = values.get("resize_mode", "fixed_mapping"), values.get("size")
    if not isinstance(mode, str):
        raise ValueError("resize_mode must be a string")
    if mode == "fixed_mapping":
        if resolution != 518 or size is not None:
            raise ValueError("fixed_mapping requires resolution=518 and no explicit size")
        sizes = ()
    elif mode in {"square", "longest_side"}:
        sizes = (size,)
    elif mode == "fixed_size":
        if not isinstance(size, list) or len(size) != 2:
            raise ValueError("fixed_size requires size=[width, height]")
        sizes = size
    else:
        raise ValueError("unsupported resize_mode")
    if any(type(value) is not int or value <= 0 or value % 14 for value in sizes):
        raise ValueError("model size dimensions must be positive multiples of 14")
    return values


class _LazyPinnedCPU:
    """Do not import Torch, load weights or access the network on a cache hit."""

    def __init__(self, source_dir: Path, torch_home: Path, hf_home: Path):
        from printforge.foundation_models.pinned_runtime import model_lock

        self.source_dir, self.torch_home, self.hf_home = source_dir, torch_home, hf_home
        self.threads = min(os.cpu_count() or 1, 4)
        self.identity = {
            "backend": "mapanything", "runtime": "pinned_cpu", "lock": model_lock(),
            "seed": 0, "torch_threads": self.threads, "torch_interop_threads": 1,
        }

    def predict(self, image_paths, *, config, **kwargs):
        from printforge.foundation_models.pinned_runtime import prepare_model_runtime

        runtime = prepare_model_runtime(self.source_dir, self.torch_home, self.hf_home)
        import torch

        from printforge.foundation_models.mapanything_adapter import MapAnythingAdapter

        torch.hub.set_dir(str(self.torch_home.resolve() / "hub"))
        torch.manual_seed(0)
        torch.set_num_threads(self.threads)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        adapter = MapAnythingAdapter(device="cpu", local_files_only=True,
                                     cache_dir=self.hf_home.resolve() / "hub")
        import dinov2

        lock = self.identity["lock"]
        encoder = self.torch_home.resolve() / "hub" / lock["encoder_source"]["hub_cache_name"]
        if Path(dinov2.__file__).resolve().parents[1] != encoder:
            raise ValueError("imported DINOv2 does not come from the pinned checkout")
        batch = adapter.predict(image_paths, config=config, **kwargs)
        return replace(batch, metadata={**batch.metadata, "object_inference_runtime": runtime,
                                        "object_inference_identity": self.identity})


def run_object_command(args, parser: argparse.ArgumentParser) -> int:
    from printforge.object_pipeline.contracts import load_object_job

    try:
        job = load_object_job(args.manifest)
        if args.command == "object-validate":
            print(json.dumps(job.to_dict(), indent=2, allow_nan=False))
            return 0
        from printforge.object_pipeline.runner import PipelineConfig, run_object_job

        values = {} if args.config is None else _read_object(args.config)
        try:
            config = PipelineConfig(**values)
        except TypeError as exc:
            raise ValueError(f"invalid pipeline configuration: {exc}") from exc
        if args.backend == "npz":
            if args.predictions is None:
                raise ValueError("npz backend requires --predictions")
            if any(value is not None for value in (
                args.model_config, args.source_dir, args.torch_home, args.hf_home,
            )):
                raise ValueError("model runtime options require --backend mapanything")
            metadata = (None if args.prediction_metadata is None
                        else _read_object(args.prediction_metadata))
            result = run_object_job(job, args.output, config=config,
                                    prediction_npz=args.predictions, prediction_metadata=metadata)
        else:
            if args.predictions is not None or args.prediction_metadata is not None:
                raise ValueError("prediction input options require --backend npz")
            if any(value is None for value in (args.source_dir, args.torch_home, args.hf_home)):
                raise ValueError("mapanything requires --source-dir, --torch-home and --hf-home")
            if len(job.views) > 12:
                raise ValueError("the initial CPU object runner supports at most 12 model views")
            options = _model_options(
                {} if args.model_config is None else _read_object(args.model_config)
            )
            if any(view.mask is not None for view in job.views):
                # Capture the actual upstream pixel mapping before applying source
                # masks. This effective option is part of the prediction cache key.
                options = {**options, "record_pixel_mapping": True}
            adapter = _LazyPinnedCPU(args.source_dir, args.torch_home, args.hf_home)
            result = run_object_job(job, args.output, config=config, adapter=adapter,
                                    adapter_config=options, adapter_identity=adapter.identity)
        print(json.dumps({
            "status": result["status"], "job_id": job.job_id,
            "report": str(args.output.resolve() / "report.json"),
            "mesh_exported": result.get("usable_mesh", False),
            "physical_scale_verified": result.get("physical_scale_verified", False),
            "printability_verified": result.get("printability_verified", False),
        }, indent=2, allow_nan=False))
        return 0 if result["status"] == "completed" else 1
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"printforge: error: {exc}\n")
