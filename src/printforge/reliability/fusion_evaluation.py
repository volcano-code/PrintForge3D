"""Held-out synthetic comparison connecting learned confidence to actual TSDF."""

from __future__ import annotations

from collections.abc import Sequence
from math import sqrt
from pathlib import Path

from printforge.fusion.depth_integration import integrate_depth_frame
from printforge.fusion.weighted_tsdf import VoxelGrid, WeightedTSDF
from printforge.mesh import extract_surface, write_obj
from printforge.reliability.features import build_features
from printforge.reliability.model import ReliabilityMLP, predict_confidence
from printforge.reliability.synthetic import SyntheticScene

VOXEL_SIZE = 0.04
TRUNCATION = 0.12
VOXEL_BOUNDS = ((-4, -3, 15), (4, 3, 40))


def evaluate_fusion(
    model: ReliabilityMLP,
    scenes: Sequence[SyntheticScene],
    *,
    output: Path | None = None,
) -> dict:
    """Compare uniform and learned fusion in a fixed scene-independent world ROI.

    Plane ground truth is used only after fusion/extraction to measure vertex
    distance. All modes share the same observed depths, poses, masks, voxel grid,
    band, and frame order. No evaluation score changes any setting or checkpoint.
    These one-sided errors measure surface accuracy, not geometric completeness.
    """
    if not scenes or len({scene.scene_id for scene in scenes}) != len(scenes):
        raise ValueError("fusion evaluation requires nonempty scenes with unique IDs")
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    results = []
    for scene_index, scene in enumerate(scenes):
        confidences = tuple(
            predict_confidence(
                model,
                build_features(
                    view,
                    tuple(source for source in scene.views if source is not view),
                ),
            )
            for view in scene.views
        )
        scene_result = {"scene_id": scene.scene_id}
        for mode in ("uniform", "learned"):
            volume = WeightedTSDF(truncation=TRUNCATION, grid=VoxelGrid(VOXEL_SIZE))
            observation_counts = []
            for index, view in enumerate(scene.views):
                if view.intrinsics is None or view.world_from_camera is None:
                    raise ValueError("fusion evaluation requires camera metadata")
                observation_counts.append(
                    integrate_depth_frame(
                        volume,
                        view.depth,
                        view.intrinsics,
                        view.world_from_camera,
                        valid_mask=view.valid_mask,
                        voxel_bounds=VOXEL_BOUNDS,
                        confidence=confidences[index] if mode == "learned" else None,
                    )
                )
            mesh = extract_surface(volume)
            a, b, c = scene.plane
            normal_length = sqrt(1 + a * a + b * b)
            distances = [abs(z - a * x - b * y - c) / normal_length for x, y, z in mesh.vertices]
            filename = f"scene-{scene_index:03d}-{mode}.obj"
            if output is not None:
                write_obj(mesh, output / filename)
            scene_result[mode] = {
                "observed_voxel_count": len(volume),
                "frame_observation_counts": observation_counts,
                "vertex_count": len(mesh.vertices),
                "face_count": len(mesh.faces),
                "vertex_plane_mae_m": sum(distances) / len(distances) if distances else None,
                "vertex_plane_rmse_m": sqrt(sum(d * d for d in distances) / len(distances))
                if distances
                else None,
                "vertex_plane_max_error_m": max(distances) if distances else None,
                "mesh": filename if output is not None else None,
            }
        uniform = scene_result["uniform"]["vertex_plane_rmse_m"]
        learned = scene_result["learned"]["vertex_plane_rmse_m"]
        scene_result["learned_minus_uniform_rmse_m"] = (
            learned - uniform if learned is not None and uniform is not None else None
        )
        results.append(scene_result)
    complete = [item for item in results if item["learned_minus_uniform_rmse_m"] is not None]
    return {
        "scope": "synthetic held-out one-sided surface accuracy; completeness not measured",
        "protocol": {
            "length_unit": "meter",
            "voxel_size": VOXEL_SIZE,
            "truncation": TRUNCATION,
            "voxel_bounds_lower_inclusive": list(VOXEL_BOUNDS[0]),
            "voxel_bounds_upper_exclusive": list(VOXEL_BOUNDS[1]),
            "world_roi_lower": [-0.16, -0.12, 0.60],
            "world_roi_upper": [0.16, 0.12, 1.60],
            "roi_selection": "fixed for every scene, independent of ground-truth plane",
            "frame_order": "generated view order; identical for both modes",
            "min_extraction_weight": 0.0,
            "metric": "distance of every extracted vertex to the analytic infinite plane",
            "aggregation": "equal scene weight; empty meshes excluded and explicitly counted",
        },
        "scenes": results,
        "scenes_with_two_nonempty_meshes": len(complete),
        "scenes_with_missing_mesh": len(results) - len(complete),
        "mean_scene_vertex_plane_rmse_m": {
            mode: sum(item[mode]["vertex_plane_rmse_m"] for item in complete) / len(complete)
            if complete
            else None
            for mode in ("uniform", "learned")
        },
    }
