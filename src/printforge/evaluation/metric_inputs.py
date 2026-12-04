"""Hash-bound pose conditions at RGB times, without decoding reference depth.

The public experiment simulates external pose measurements from TUM's reference
trajectory. These inputs are not independent measurements and do not establish
an RGB-only reconstruction capability. Only the first two selected cameras are
supplied; all remaining cameras keep their poses withheld from the model.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from math import dist, isfinite
from numbers import Integral
from pathlib import Path

from printforge.datasets.tum_rgbd import _pose_at, _records
from printforge.datasets.tum_scenes import prepare_scene_fixture, scene_manifest

MEASUREMENT_SOURCE = "tum_mocap_rgb_time_simulated_measurement"


def _frame_indices(frame_indices):
    try:
        indices = tuple(frame_indices)
    except TypeError as error:
        raise ValueError("frame_indices must be (0,1) or (0,1,2,3)") from error
    if (any(isinstance(i, bool) or not isinstance(i, Integral) for i in indices)
            or indices not in ((0, 1), (0, 1, 2, 3))):
        raise ValueError("frame_indices must be (0,1) or (0,1,2,3)")
    return tuple(int(i) for i in indices)


def metric_pose_inputs_from_source(
    source_bytes: bytes, scene_id: str, *, frame_indices: Sequence[int] = (0, 1, 2, 3),
) -> tuple[tuple, dict]:
    """Recreate exact pose inputs from a retained, verified groundtruth file.

    A summary can audit the saved source independently of the download cache.
    The immutable package manifest, rather than a caller-supplied manifest,
    identifies the accepted source and selected RGB timestamps. No images or
    depth arrays are read, and no result-dependent frame choice is allowed.
    """
    indices = _frame_indices(frame_indices)
    manifest = scene_manifest(scene_id)
    if not isinstance(source_bytes, bytes):
        raise ValueError("groundtruth source must be original bytes")
    expected = manifest["members"]["groundtruth.txt"]
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    if len(source_bytes) != expected["size_bytes"] or source_hash != expected["sha256"]:
        raise ValueError("groundtruth source size or SHA-256 differs from the pinned scene")
    try:
        records = _records(source_bytes.decode("utf-8"), 8)
    except UnicodeDecodeError as error:
        raise ValueError("groundtruth source is not UTF-8") from error
    poses = []
    details = []
    for view_index, frame_index in enumerate(indices[:2]):
        frame = manifest["frames"][frame_index]
        rgb_time = float(frame["rgb_timestamp"])
        depth_time = float(frame["depth_timestamp"])
        pose, interpolation = _pose_at(
            records, rgb_time, max_bracket=manifest["max_pose_bracket_seconds"],
        )
        poses.append(pose)
        details.append({
            "view_index": view_index,
            "frame_index": frame_index,
            "rgb_metadata_index": frame["rgb_index"],
            "rgb_timestamp": frame["rgb_timestamp"],
            "depth_timestamp": frame["depth_timestamp"],
            "rgb_minus_depth_seconds": rgb_time - depth_time,
            "interpolation": interpolation,
            "world_from_camera": [list(row) for row in pose],
        })
    baseline = dist(
        tuple(poses[0][axis][3] for axis in range(3)),
        tuple(poses[1][axis][3] for axis in range(3)),
    )
    if not isfinite(baseline) or baseline <= 1e-8:
        raise ValueError("reference pose pair has no nonzero finite baseline")
    poses.extend([None] * (len(indices) - 2))
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    record = {
        "schema_version": "metric-pose-inputs-v1",
        "measurement_source": MEASUREMENT_SOURCE,
        "scene_id": scene_id,
        "sequence": manifest["sequence"],
        "frame_indices": list(indices),
        "pose_view_indices": [0, 1],
        "camera_convention": "OpenCV cam2world",
        "pose_timestamp": "rgb",
        "length_unit": "meter",
        "source_file": {
            "path": "groundtruth.txt", "size_bytes": len(source_bytes), "sha256": source_hash,
        },
        "scene_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "reference_depth_decoded": False,
        "derived_from_reference_trajectory": True,
        "poses_are_independent_measurements": False,
        "pose_association": (
            "linear translation + shortest-path quaternion SLERP at RGB timestamp; "
            "no extrapolation"
        ),
        "max_pose_bracket_seconds": manifest["max_pose_bracket_seconds"],
        "views": details,
        "baseline_m": baseline,
    }
    return tuple(poses), record


def load_metric_pose_inputs(
    cache_dir: Path, scene_id: str, *, frame_indices: Sequence[int] = (0, 1, 2, 3),
    download: bool = False,
) -> tuple[tuple, dict]:
    """Read only the permitted trajectory after verifying the pinned fixture."""
    indices = _frame_indices(frame_indices)
    fixture = prepare_scene_fixture(cache_dir, scene_id, download=download)
    source = (fixture.root / "groundtruth.txt").read_bytes()
    return metric_pose_inputs_from_source(source, scene_id, frame_indices=indices)
