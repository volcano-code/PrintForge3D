"""Replay a byte-pinned run-73 TUM cabinet prediction through the object CLI.

This uses existing known-intrinsics MapAnything predictions, original RGB, and
one reference-derived camera baseline. It performs no new model inference,
feeds no sensor depth/XYZ to the pipeline, and is not a complete-object capture
or an independent physical-scale/accuracy validation.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

from synthetic_object_smoke import (
    cli_command,
    digest,
    fresh_directory,
    read_json,
    require,
    run_cycle,
    write_json,
)

SOURCE_COMMIT = "bad9c0cad0729788b60961c2f7c1fcf37133b7af"
SOURCE_RUN = "https://github.com/volcano-code/PrintForge3D/actions/runs/47330137099"
SOURCE_HASHES = {
    "baseline_source_report.json":
        "55f43d23272baf0a6701f7cea9aa20166c8552d52ef16bd6657ce05b41063d50",
    "baseline_source_predictions.npz":
        "aa5bdc80966a546cd59c254dad1476ca2b40bc61b1138b7be079d61a08695e92",
    "inputs/metric_inputs.json":
        "3cd2ef7851e3ada71f0008a5d73987baf1bfd5ba5a124d747f576fc6cd1ccd45",
}
CONFIG = {
    "voxel_size_m": 0.05, "truncation_m": 0.15, "fusion_stride": 4,
    "max_depth_m": 5.0, "max_voxels": 2_000_000, "split_vertex_fans": True,
}


def prepare_replay(source_root, destination):
    """Check original image order before adapting legacy metadata identities."""
    from PIL import Image

    scene = Path(source_root) / "scenes/cabinet"
    for name, expected in SOURCE_HASHES.items():
        require(digest(scene / name) == expected, f"retained run-73 source hash mismatch: {name}")
    report = read_json(scene / "baseline_source_report.json")
    require(report["provenance"]["source_commit"] == SOURCE_COMMIT, "wrong source commit")
    require(report["provenance"]["github_run_url"] == SOURCE_RUN, "wrong source run")
    require(report["case"]["case_id"] == "known_k_518_4v", "wrong source model condition")
    require(report["model_inference_executed"] is True, "source is not retained model inference")
    originals = copy.deepcopy(report["model_metadata"])
    require(originals["input_modalities"] == ["rgb", "intrinsics"],
            "source model condition unexpectedly used additional modalities")
    ids = [f"cabinet-{index}" for index in range(4)]
    require(len(originals["input_sha256"]) == len(originals["input_order"]) == len(ids),
            "source does not contain four ordered image identities")
    image_records, views = [], []
    for index, image_id in enumerate(ids):
        image = scene / "inputs" / f"rgb_{index}.png"
        checksum = digest(image)
        require(checksum == originals["input_sha256"][index],
                f"source model input SHA256 mismatch at ordered view {index}")
        require(report["output_views"][index]["image_id"] == originals["input_order"][index],
                f"source output/input identity mismatch at ordered view {index}")
        with Image.open(image) as pixels:
            width, height = pixels.size
        require([height, width] == originals["input_calibration_shapes_hw"][index],
                "source input calibration grid mismatch")
        camera = originals["input_intrinsics"][index]
        require(len(camera) == 3 and camera[0][1] == camera[1][0] == 0
                and camera[2] == [0, 0, 1], "unsupported retained input calibration")
        views.append({
            "image_id": image_id, "image": f"rgb_{index}.png",
            "intrinsics": {"fx": camera[0][0], "fy": camera[1][1],
                           "cx": camera[0][2], "cy": camera[1][2],
                           "width": width, "height": height},
        })
        image_records.append({"image_id": image_id, "source_index": index,
                              "source_input_order": originals["input_order"][index],
                              "sha256": checksum, "size_bytes": image.stat().st_size,
                              "input_grid_wh": [width, height],
                              "prediction_grid_hw": originals["processed_shapes_hw"][index]})
    metric = read_json(scene / "inputs/metric_inputs.json")
    require(metric["scene_id"] == "cabinet" and metric["length_unit"] == "meter",
            "wrong baseline scene or units")
    require(metric["derived_from_reference_trajectory"] is True
            and metric["poses_are_independent_measurements"] is False,
            "baseline provenance must remain explicitly reference assisted")
    require(metric["pose_view_indices"] == [0, 1], "unexpected baseline pair")
    destination = Path(destination)
    destination.mkdir(parents=True)
    for index, item in enumerate(image_records):
        copied = destination / f"rgb_{index}.png"
        shutil.copyfile(scene / "inputs" / copied.name, copied)
        require(digest(copied) == item["sha256"], "copied RGB bytes changed")
    shutil.copyfile(scene / "baseline_source_predictions.npz", destination / "predictions.npz")
    require(digest(destination / "predictions.npz")
            == SOURCE_HASHES["baseline_source_predictions.npz"], "copied model bundle changed")
    # Only the scalar and its provenance enter the manifest. Reference camera
    # matrices from metric_inputs.json are not supplied to the object pipeline.
    baseline = {
        "source_file": "scenes/cabinet/inputs/metric_inputs.json",
        "source_sha256": SOURCE_HASHES["inputs/metric_inputs.json"],
        "baseline_m": metric["baseline_m"], "image_ids": ids[:2],
        "measurement_source": metric["measurement_source"],
        "derived_from_reference_trajectory": True, "independent_measurement": False,
        "reference_pose_matrices_supplied": False, "sensor_depth_or_xyz_supplied": False,
    }
    write_json(destination / "baseline_evidence.json", baseline)
    write_json(destination / "manifest.json", {
        "schema_version": "printforge-object-job-v1", "job_id": "phase29-retained-cabinet",
        "object_id": "tum-cabinet-scene-not-complete-object",
        "mode": "reference_assisted_benchmark", "views": views,
        "scale": {"image_ids": ids[:2], "baseline_m": metric["baseline_m"],
                  "measurement_source": metric["measurement_source"],
                  "evidence_file": "baseline_evidence.json"},
    })
    adapted = {**originals, "input_order": ids,
               "source_input_order": copy.deepcopy(originals["input_order"]),
               "original_model_metadata": originals,
               "retained_source_commit": SOURCE_COMMIT, "retained_source_run": SOURCE_RUN,
               "retained_source_report_sha256": SOURCE_HASHES["baseline_source_report.json"],
               "object_replay_inference_executed": False,
               "pixel_grid": "model_preprocessed",
               "identity_adaptation": "ordered_original_RGB_SHA256_verified_then_manifest_IDs"}
    write_json(destination / "metadata.json", {
        "backend": "mapanything", "coordinate_frame": "world", "length_unit": "meter",
        "depth_convention": "camera_z", "image_ids": ids, "metadata": adapted,
    })
    write_json(destination / "config.json", CONFIG)
    return {
        "source_commit": SOURCE_COMMIT, "source_run": SOURCE_RUN, "scene": "cabinet",
        "case": "known_k_518_4v", "source_files_sha256": SOURCE_HASHES,
        "ordered_rgb_hash_checks": image_records, "baseline": baseline,
        "manifest_sha256": digest(destination / "manifest.json"),
        "legacy_sidecar_sha256": digest(destination / "metadata.json"),
        "config_sha256": digest(destination / "config.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="verified run-73 spatial-summary")
    parser.add_argument("--output", type=Path, required=True, help="new replay evidence directory")
    args = parser.parse_args()
    output = fresh_directory(args.output)
    inputs, pipeline = output / "inputs", output / "pipeline"
    provenance = prepare_replay(args.root, inputs)
    write_json(output / "source_provenance.json", provenance)
    command = cli_command(inputs / "manifest.json", inputs / "predictions.npz",
                          inputs / "config.json", pipeline, inputs / "metadata.json")
    result = run_cycle(command, pipeline, output / "evidence")
    report = read_json(pipeline / "report.json")
    require(report["mode"] == "reference_assisted_benchmark", "replay mode was lost")
    result.update({
        "schema_version": "phase29-retained-object-replay-v1",
        "fixture": "TUM cabinet scene reused from run 73; not a complete object capture",
        "provenance": provenance, "config": report["config"],
        "baseline_preparation": report["fusion"]["object_preparation"],
        "sensor_depth_or_xyz_supplied": False, "reference_pose_matrices_supplied": False,
        "new_model_inference_executed": False,
        "limitations": [
            "Four previously inspected TUM scene views, no object foreground masks",
            "Legacy learned model pointmaps are predictions, not sensor XYZ inputs",
            "Input K is a prior; fusion uses the retained model prediction calibration",
            "A reference-derived scalar rescales predictions, without physical-scale validation",
            "Coarse CPU integration and resumability smoke, not a reconstruction quality gate",
            "Open boundaries and unseen surfaces are not filled or certified for printing",
        ],
    })
    write_json(output / "replay_summary.json", result)
    print(json.dumps({"status": result["status"], "report": str(output / "replay_summary.json"),
                      "executed_stages": [run["executed_stages"] for run in result["runs"]],
                      "mesh": result["mesh"]["topology"]}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
