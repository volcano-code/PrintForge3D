"""Seeded multi-camera slanted-plane fixtures for a CPU training smoke test."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from printforge.foundation_models.contracts import CameraIntrinsics, ViewPrediction
from printforge.reliability.features import ReprojectionFeatures, build_features

GENERATOR_VERSION = "slanted-plane-v1"
TRAIN_SCENE_IDS = tuple(f"train-plane-{index:03d}" for index in range(12))
VALIDATION_SCENE_IDS = tuple(f"validation-plane-{index:03d}" for index in range(4))


@dataclass(frozen=True)
class SyntheticScene:
    scene_id: str
    views: tuple[ViewPrediction, ...]
    labels: tuple[tuple[tuple[float, ...], ...], ...]
    plane: tuple[float, float, float]


@dataclass(frozen=True)
class TrainingExample:
    scene_id: str
    image_id: str
    features: ReprojectionFeatures
    labels: tuple[tuple[float, ...], ...]


def validate_scene_splits(train: tuple[str, ...], validation: tuple[str, ...]) -> None:
    if not train or not validation:
        raise ValueError("training and validation splits must both be nonempty")
    if len(set(train)) != len(train) or len(set(validation)) != len(validation):
        raise ValueError("scene IDs must be unique within each split")
    if set(train).intersection(validation):
        raise ValueError("training and validation scene IDs must be disjoint")


def make_scene(
    scene_id: str, *, seed: int = 17, width: int = 16, height: int = 12
) -> SyntheticScene:
    """Generate three calibrated noisy views of one analytic plane in meters.

    Each scene ID determines both the geometry and corruptions, independent of
    Python hash randomization and data iteration order. Outlier injection uses
    no model scores. Base confidence is independent uniform noise, so feature
    labels cannot leak through a synthetic confidence oracle.
    """
    if not scene_id:
        raise ValueError("scene_id must be nonempty")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in (width, height)
    ):
        raise ValueError("image dimensions must be positive integers")
    digest = hashlib.sha256(f"{GENERATOR_VERSION}:{seed}:{scene_id}".encode()).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    slope_x, slope_y = rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)
    offset = rng.uniform(0.8, 1.4)
    focal = float(max(width, height)) * 1.5
    intrinsics = CameraIntrinsics(focal, focal, (width - 1) / 2, (height - 1) / 2, width, height)
    views: list[ViewPrediction] = []
    all_labels: list[tuple[tuple[float, ...], ...]] = []
    for view_index, (tx, ty, tz) in enumerate(((-0.08, 0, 0), (0, 0.015, 0.02), (0.08, 0, 0))):
        depths, confidences, masks, labels = [], [], [], []
        for v in range(height):
            depth_row, confidence_row, mask_row, label_row = [], [], [], []
            for u in range(width):
                ray_x, ray_y = (u - intrinsics.cx) / focal, (v - intrinsics.cy) / focal
                clean = (offset + slope_x * tx + slope_y * ty - tz) / (
                    1 - slope_x * ray_x - slope_y * ray_y
                )
                observed = clean * (1 + rng.gauss(0, 0.001))
                if rng.random() < 0.25:
                    observed += clean * rng.choice((-1, 1)) * rng.uniform(0.04, 0.15)
                valid = rng.random() >= 0.05
                label_row.append(float(abs(observed - clean) / clean <= 0.01))
                depth_row.append(observed if valid else 0.0)
                confidence_row.append(rng.uniform(0.1, 0.9))
                mask_row.append(valid)
            depths.append(tuple(depth_row))
            confidences.append(tuple(confidence_row))
            masks.append(tuple(mask_row))
            labels.append(tuple(label_row))
        views.append(
            ViewPrediction(
                image_id=f"{scene_id}/view-{view_index}",
                width=width,
                height=height,
                depth=tuple(depths),
                confidence=tuple(confidences),
                valid_mask=tuple(masks),
                intrinsics=intrinsics,
                world_from_camera=((1, 0, 0, tx), (0, 1, 0, ty), (0, 0, 1, tz), (0, 0, 0, 1)),
            )
        )
        all_labels.append(tuple(labels))
    return SyntheticScene(scene_id, tuple(views), tuple(all_labels), (slope_x, slope_y, offset))


def scene_examples(scene: SyntheticScene) -> tuple[TrainingExample, ...]:
    return tuple(
        TrainingExample(
            scene.scene_id,
            view.image_id,
            build_features(view, tuple(source for source in scene.views if source is not view)),
            scene.labels[index],
        )
        for index, view in enumerate(scene.views)
    )
