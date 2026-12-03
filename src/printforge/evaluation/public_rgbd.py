"""Bounded captured RGB-D integration, with measured depth rather than model output."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from printforge.datasets import load_tum_batch, tum_manifest
from printforge.evaluation.consensus_benchmark import _derive_mesh
from printforge.evaluation.visibility_benchmark import _hash_payload, _provenance, _save_mesh
from printforge.foundation_models.fusion_bridge import integrate_reconstruction_batch
from printforge.fusion import VoxelGrid, WeightedTSDF
from printforge.mesh import analyze_triangle_mesh, extract_surface

PROTOCOL_VERSION = "tum-cabinet-sensor-fusion-v1"


def run_public_rgbd_benchmark(output: Path, *, cache_dir: Path, download: bool = True) -> dict:
    """Fuse four fixed, real sensor frames using the existing two CPU methods.

    Fixed limits are declared before execution: 80x60 integer-stride depth,
    6 cm voxels, 18 cm TSDF truncation, 3 m camera-Z range, and one million
    candidate voxels per frame. This is an integration smoke experiment, not
    a geometric accuracy benchmark or a model-inference/printability claim.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    batch = load_tum_batch(cache_dir, stride=8, download=download)
    grid = VoxelGrid(0.06)
    protocol = {
        "frame_indices": [0, 1, 2, 3], "input_stride": 8,
        "voxel_size_m": grid.voxel_size, "truncation_m": 0.18,
        "max_camera_z_m": 3.0, "max_candidate_voxels_per_frame": 1_000_000,
        "absolute_visibility_tolerance_m": 0.01, "relative_visibility_tolerance": 0.01,
        "methods": ["uniform", "consensus"],
    }
    input_hash = _hash_payload({
        "protocol": protocol, "views": [asdict(view) for view in batch.views],
        "source_metadata": dict(batch.metadata),
    })
    results, audits = {}, {}
    voxel_hashes = []
    for method in protocol["methods"]:
        method_started = perf_counter()
        volume = WeightedTSDF(0.18, max_weight=100.0, grid=grid)
        fusion = integrate_reconstruction_batch(
            volume, batch, method=method, max_depth_m=3.0, max_voxels=1_000_000,
            absolute_tolerance=0.01, relative_tolerance=0.01,
        )
        mesh = extract_surface(volume)
        topology = asdict(analyze_triangle_mesh(mesh.vertices, mesh.faces, area_epsilon=0.0))
        artifact = _save_mesh(mesh, output, f"tum_sensor_{method}_raw")
        derived, audit = _derive_mesh(mesh, output, f"tum_sensor_{method}")
        audits[method] = audit
        voxel_hash = _hash_payload(tuple(index for index, _ in volume.items()))
        voxel_hashes.append(voxel_hash)
        results[method] = {
            "fusion": asdict(fusion), "voxel_indices_sha256": voxel_hash,
            "topology": topology, "raw_artifact": artifact,
            "vertex_fan_split": derived,
            "runtime_seconds": perf_counter() - method_started,
        }
    checks = {
        "all_methods_integrated_each_frame": all(
            all(count > 0 for count in result["fusion"]["observation_counts"])
            for result in results.values()
        ),
        "all_raw_surfaces_nonempty": all(
            result["topology"]["face_count"] > 0 for result in results.values()
        ),
        "raw_faces_nondegenerate": all(
            result["topology"]["degenerate_face_count"] == 0 for result in results.values()
        ),
        "consensus_preserved_observed_voxels": len(set(voxel_hashes)) == 1,
        "derived_surfaces_preserved_geometry": all(
            result["vertex_fan_split"]["passed"] for result in results.values()
        ),
    }
    report = {
        "protocol_version": PROTOCOL_VERSION,
        "experiment_kind": "captured_sensor_depth_and_mocap_pose_integration",
        "model_inference": False, "protocol": protocol,
        "input_sha256": input_hash, "dataset": dict(batch.metadata),
        "provenance": _provenance(), "methods": results,
        "checks": checks, "passed": all(checks.values()),
        "limitations": [
            "Four frames from one real captured sequence; no held-out object/generalization claim.",
            "Depth is an imperfect sensor measurement, not a ground-truth surface mesh.",
            "Mocap poses are interpolated; registration and calibration errors remain.",
            "Sensor physical scale is not independently measured by this experiment.",
            "No model weights or learned depth predictions are used in this sensor experiment.",
            "No segmentation, hole filling, unseen-surface completion or printable-solid claim.",
            "6 cm voxels and stride-8 sampling are coarse CPU smoke settings.",
            "Topology splitting only changes indices; it does not remove geometric self-contact.",
        ],
        "runtime_seconds": perf_counter() - started,
    }
    (output / "manifest.json").write_text(json.dumps(tum_manifest(), indent=2) + "\n")
    (output / "topology_audit.json").write_text(json.dumps(audits, indent=2) + "\n")
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
