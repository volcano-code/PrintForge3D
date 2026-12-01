"""Reproducible CPU training smoke test for the synthetic CVRN starter."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

import torch

from printforge.reliability.features import FEATURE_NAMES
from printforge.reliability.fusion_evaluation import evaluate_fusion
from printforge.reliability.model import ReliabilityMLP, masked_bce
from printforge.reliability.synthetic import (
    GENERATOR_VERSION,
    TRAIN_SCENE_IDS,
    VALIDATION_SCENE_IDS,
    TrainingExample,
    make_scene,
    scene_examples,
    validate_scene_splits,
)


def _tensors(examples: Sequence[TrainingExample]) -> tuple[torch.Tensor, ...]:
    return (
        torch.tensor([item.features.values for item in examples], dtype=torch.float32),
        torch.tensor([item.labels for item in examples], dtype=torch.float32),
        torch.tensor([item.features.valid_mask for item in examples], dtype=torch.bool),
    )


def _scores(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    return {
        "bce": float(masked_bce(logits, labels, mask)),
        "brier": float(((torch.sigmoid(logits[mask]) - labels[mask]) ** 2).mean()),
    }


def load_model(checkpoint: Path) -> ReliabilityMLP:
    """Load this module's tensor-state checkpoint on CPU with weights_only=True."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1 or state.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("unsupported reliability checkpoint format or feature ordering")
    model = ReliabilityMLP(state["hidden_channels"])
    model.load_state_dict(state["state_dict"])
    return model.eval()


def train_baseline(output: Path, *, steps: int = 120, seed: int = 17) -> dict:
    """Train on fixed training scenes and evaluate on separately generated scenes.

    The held-out split is evaluated only, not used for checkpoint selection,
    normalization, optimization, or learning-rate scheduling. This is a pipeline
    smoke test on one procedural scene family, not a real-data accuracy result.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    validate_scene_splits(TRAIN_SCENE_IDS, VALIDATION_SCENE_IDS)
    output = Path(output)
    if output.exists():
        raise FileExistsError("output directory already exists; use a new run directory")
    start = time.perf_counter()
    scenes = {
        scene_id: make_scene(scene_id, seed=seed)
        for scene_id in (*TRAIN_SCENE_IDS, *VALIDATION_SCENE_IDS)
    }
    train = _tensors(
        tuple(item for scene_id in TRAIN_SCENE_IDS for item in scene_examples(scenes[scene_id]))
    )
    validation = _tensors(
        tuple(
            item for scene_id in VALIDATION_SCENE_IDS for item in scene_examples(scenes[scene_id])
        )
    )
    train_x, train_y, train_mask = train
    validation_x, validation_y, validation_mask = validation
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = ReliabilityMLP(hidden_channels=16)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            model.train()
            with torch.no_grad():
                initial_train = _scores(model(train_x), train_y, train_mask)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                loss = masked_bce(model(train_x), train_y, train_mask)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                train_scores = _scores(model(train_x), train_y, train_mask)
                validation_logits = model(validation_x)
                validation_scores = _scores(validation_logits, validation_y, validation_mask)
                training_prior = train_y[train_mask].mean().clamp(1e-6, 1 - 1e-6)
                prior_logits = torch.full_like(validation_y, float(torch.logit(training_prior)))
                prior_scores = _scores(prior_logits, validation_y, validation_mask)
                base_logits = torch.logit(validation_x[..., 3].clamp(1e-6, 1 - 1e-6))
                base_scores = _scores(base_logits, validation_y, validation_mask)
            output.mkdir(parents=True, exist_ok=False)
            checkpoint = output / "checkpoint.pt"
            torch.save(
                {
                    "format_version": 1,
                    "feature_names": list(FEATURE_NAMES),
                    "hidden_channels": model.hidden_channels,
                    "state_dict": model.state_dict(),
                    "seed": seed,
                },
                checkpoint,
            )
            reloaded = load_model(checkpoint)
            with torch.no_grad():
                reload_max_error = float((reloaded(validation_x) - validation_logits).abs().max())
            if reload_max_error != 0.0:
                raise RuntimeError("checkpoint reload changed CPU predictions")
            if not train_scores["bce"] < initial_train["bce"]:
                raise RuntimeError("training failed to reduce the synthetic training loss")
            fusion = evaluate_fusion(
                reloaded,
                tuple(scenes[scene_id] for scene_id in VALIDATION_SCENE_IDS),
                output=output / "meshes",
            )
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=False,
            )
            module_root = Path(__file__).parent
            source_hashes = {
                name: hashlib.sha256((module_root / name).read_bytes()).hexdigest()
                for name in (
                    "features.py",
                    "fusion_evaluation.py",
                    "model.py",
                    "synthetic.py",
                    "train.py",
                )
            }
            manifest = {
                "schema_version": 1,
                "experiment": "synthetic_cvrn_cpu_smoke",
                "scope": "software validation on analytic planes; no real-data quality claim",
                "generator": GENERATOR_VERSION,
                "seed": seed,
                "steps": steps,
                "learning_rate": 0.01,
                "hidden_channels": model.hidden_channels,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "feature_names": list(FEATURE_NAMES),
                "disagreement_scale": 0.05,
                "label_relative_error_threshold": 0.01,
                "train_scene_ids": list(TRAIN_SCENE_IDS),
                "validation_scene_ids": list(VALIDATION_SCENE_IDS),
                "scene_planes": {name: list(scene.plane) for name, scene in scenes.items()},
                "views_per_scene": 3,
                "image_width": 16,
                "image_height": 12,
                "train_valid_pixels": int(train_mask.sum()),
                "validation_valid_pixels": int(validation_mask.sum()),
                "train_positive_fraction": float(training_prior),
                "validation_positive_fraction": float(validation_y[validation_mask].mean()),
                "initial_train": initial_train,
                "final_train": train_scores,
                "validation": validation_scores,
                "validation_training_prior_baseline": prior_scores,
                "validation_input_confidence_baseline": base_scores,
                "heldout_fusion": fusion,
                "checkpoint": checkpoint.name,
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "reload_max_logit_error": reload_max_error,
                "environment": {
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                    "device": "cpu",
                    "threads": 1,
                    "platform": platform.platform(),
                    "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
                    "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
                    "source_sha256": source_hashes,
                },
                "elapsed_seconds": time.perf_counter() - start,
            }
            (output / "metrics.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            return manifest
    finally:
        torch.set_num_threads(original_threads)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    try:
        report = train_baseline(args.output, steps=args.steps, seed=args.seed)
    except (ValueError, FileExistsError) as error:
        parser.exit(2, f"printforge-cvrn: error: {error}\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
