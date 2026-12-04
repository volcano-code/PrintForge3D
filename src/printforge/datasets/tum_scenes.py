"""Fixed, captured multi-scene fixtures for the Phase 2.4 evaluation.

Only shipped scene identifiers are accepted. The historical cabinet selection
and public APIs retain their original default stride and download semantics.
No model output influences scene or frame selection.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from importlib.resources import files
from numbers import Integral
from pathlib import Path
from typing import Any

from printforge.datasets.tum_rgbd import (
    PublicRGBDFixture,
    _load_fixture_batch,
    _pose_at,
    _positive_integer,
    _prepare_manifest_fixture,
    _records,
    prepare_tum_fixture,
    tum_manifest,
)
from printforge.foundation_models.contracts import ReconstructionBatch

SCENE_IDS = ("cabinet", "structure_texture_far", "nostructure_texture_far")


def _scene_id(scene_id: str) -> str:
    if not isinstance(scene_id, str) or scene_id not in SCENE_IDS:
        raise ValueError(f"scene_id must be one of {SCENE_IDS}")
    return scene_id


def scene_manifest(scene_id: str) -> dict[str, Any]:
    """Return an independent copy of a named, pinned four-frame selection."""
    scene_id = _scene_id(scene_id)
    if scene_id == "cabinet":
        return tum_manifest()
    source = files("printforge.datasets").joinpath(f"tum_{scene_id}_manifest.json")
    return json.loads(source.read_text(encoding="utf-8"))


def prepare_scene_fixture(
    cache_dir: Path, scene_id: str, *, download: bool = True,
) -> PublicRGBDFixture:
    """Verify or download one scene without decoding sensor depths or poses."""
    scene_id = _scene_id(scene_id)
    if scene_id == "cabinet":
        return prepare_tum_fixture(cache_dir, download=download)
    return _prepare_manifest_fixture(
        cache_dir, scene_manifest(scene_id), f"tum-{scene_id.replace('_', '-')}-v1",
        download=download,
    )


def load_scene_batch(
    cache_dir: Path, scene_id: str, *, frame_indices: Sequence[int] = (0, 1, 2, 3),
    stride: int = 1, download: bool = False,
) -> ReconstructionBatch:
    """Decode a pinned scene's camera-Z sensor measurements after inference.

    The new evaluation API defaults to full resolution and offline replay.
    ``frame_indices`` indexes the four selected RGB rows, not the full archive.
    Sensor confidence is absent, and no scaling or geometric completion occurs.
    """
    scene_id = _scene_id(scene_id)
    stride = _positive_integer(stride, "stride")
    indices = tuple(frame_indices)
    if (not indices or len(set(indices)) != len(indices)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < 4
                   for i in indices)):
        raise ValueError("frame_indices must be a nonempty unique selection from 0,1,2,3")
    fixture = prepare_scene_fixture(cache_dir, scene_id, download=download)
    if scene_id != "cabinet":
        _verify_metadata_selection(fixture)
    return _load_fixture_batch(fixture, indices=indices, stride=stride)


def _select_metadata_frames(rgb, depth, poses, *, targets=(60, 120, 180, 240)):
    """Select by timestamps alone, before inspecting images or model outputs.

    All candidates are bounded to target..target+5. The same nearest-depth tie
    rule and pose interpolation validator are used by the sensor decoder.
    """
    frames, rejected = [], []
    for target in targets:
        for index in range(target, min(target + 6, len(rgb))):
            rgb_time, rgb_path = rgb[index]
            depth_time, depth_path = min(
                depth, key=lambda row: abs(float(row[0]) - float(rgb_time)),
            )
            delta = abs(float(rgb_time) - float(depth_time))
            reason = None
            if delta > 0.02:
                reason = "rgb_depth_delta_exceeds_0.02_seconds"
            else:
                try:
                    _pose_at(poses, float(depth_time), max_bracket=0.05)
                except ValueError as error:
                    reason = str(error)
            if reason is not None:
                rejection = {"target_rgb_index": target, "rgb_index": index, "reason": reason}
                if delta > 0.02:
                    rejection["absolute_rgb_depth_delta_seconds"] = delta
                rejected.append(rejection)
                continue
            frames.append({
                "target_rgb_index": target, "rgb_index": index,
                "rgb_timestamp": rgb_time, "rgb_path": rgb_path,
                "depth_timestamp": depth_time, "depth_path": depth_path,
                "absolute_rgb_depth_delta_seconds": delta,
            })
            break
        else:
            raise ValueError("no metadata-valid frame within five rows of a selection target")
    return frames, rejected


def _verify_metadata_selection(fixture: PublicRGBDFixture) -> None:
    manifest = fixture.manifest
    if (manifest["selection_targets"] != [60, 120, 180, 240]
            or manifest["selection_max_forward_rows"] != 5):
        raise ValueError("scene selection policy differs from the fixed protocol")
    frames, rejected = _select_metadata_frames(
        _records((fixture.root / "rgb.txt").read_text(), 2),
        _records((fixture.root / "depth.txt").read_text(), 2),
        _records((fixture.root / "groundtruth.txt").read_text(), 8),
    )
    if frames != manifest["frames"] or rejected != manifest["selection_rejections"]:
        raise ValueError("scene selection does not match the fixed metadata-only rule")
