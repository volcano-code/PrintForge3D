"""Exercise the real object CLI with an analytic plane and retained checkpoints.

No model inference or reconstruction-quality benchmark is performed. The helper
functions also support the separately labelled retained TUM prediction replay.
Use a new output directory; this program never removes an existing experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STAGES = ["prediction", "fusion", "mesh", "report"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fresh_directory(path):
    path = Path(path).resolve()
    require(not path.exists(), "use a new output directory; existing evidence is not overwritten")
    path.mkdir(parents=True)
    return path


def cli_command(manifest, predictions, config, output, metadata=None):
    # A PATH console script may belong to a different Python environment. The
    # module entry point runs the same real CLI using the caller's interpreter.
    result = [sys.executable, "-m", "printforge", "object-run",
              "--manifest", str(manifest), "--output", str(output),
              "--config", str(config), "--predictions", str(predictions)]
    if metadata is not None:
        result.extend(["--prediction-metadata", str(metadata)])
    return result


def invoke_cli(command, *, timeout=600):
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(ROOT / "src"), environment.get("PYTHONPATH"),
    )))
    started = time.perf_counter()
    process = subprocess.run(command, capture_output=True, text=True, check=False,
                             timeout=timeout, cwd=ROOT, env=environment)
    return {
        "command": command, "returncode": process.returncode,
        "elapsed_seconds": time.perf_counter() - started,
        "stdout": process.stdout, "stderr": process.stderr,
    }


def snapshot(output):
    state = read_json(output / "state.json")
    require(state["status"] == "completed", "pipeline checkpoint is not completed")
    artifacts = {}
    for stage in STAGES:
        record = state["stages"][stage]
        require(record["status"] == "completed", f"incomplete {stage} checkpoint")
        for name, saved in record["artifacts"].items():
            path = output / name
            actual = {"sha256": digest(path), "size_bytes": path.stat().st_size}
            require(actual == saved, f"checkpoint disagrees with actual artifact: {name}")
            artifacts[name] = actual
    return {"state": state, "artifacts": artifacts}


def mesh_check(output, report):
    """Independently count array edges and check that fan splitting keeps faces."""
    import numpy as np

    result, triangles = {}, []
    for name, key in (("raw_mesh.npz", "raw_topology"), ("mesh.npz", "topology")):
        with np.load(output / name, allow_pickle=False) as values:
            vertices, faces = values["vertices"], values["faces"]
            require(np.isfinite(vertices).all(), f"nonfinite vertices in {name}")
            require(faces.ndim == 2 and faces.shape[1] == 3, "mesh faces must be triangles")
            require(len(faces) > 0, "smoke fixture must yield a nonempty mesh")
            require(faces.min() >= 0 and faces.max() < len(vertices), "invalid triangle index")
            triangles.append(vertices[faces])
            edges = np.sort(faces[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1)
            _, counts = np.unique(edges, axis=0, return_counts=True)
            measured = {
                "vertex_count": len(vertices), "face_count": len(faces),
                "boundary_edge_count": int(np.count_nonzero(counts == 1)),
                "non_manifold_edge_count": int(np.count_nonzero(counts > 2)),
            }
            for field, value in measured.items():
                require(report["mesh"][key][field] == value, f"mesh {key}.{field} mismatch")
            result[key] = measured
    require(np.array_equal(*triangles), "fan splitting changed ordered triangle coordinates")
    result["ordered_triangle_coordinates_preserved"] = True
    result["ordered_triangles_checked"] = len(triangles[0])
    return result


def run_cycle(command, output, evidence):
    """Fresh run, exact resume, then remove one mesh artifact and resume again.

    Cache decisions are inferred from actual stage attempt counts and artifact
    bytes, because the CLI's stdout is intentionally a brief task summary.
    """
    output, evidence = Path(output), Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    require(not output.exists(), "fresh pipeline output must not already exist")
    records, previous = [], None
    for label in ("fresh", "exact_resume", "missing_raw_mesh_resume"):
        if label == "missing_raw_mesh_resume":
            (output / "raw_mesh.npz").unlink()
        invocation = invoke_cli(command)
        write_json(evidence / f"{label}_process.json", invocation)
        require(invocation["returncode"] == 0,
                f"{label} CLI failed: {invocation['stderr'].strip()}")
        current = snapshot(output)
        report = read_json(output / "report.json")
        write_json(evidence / f"{label}_state.json", current["state"])
        write_json(evidence / f"{label}_report.json", report)
        attempts = {stage: current["state"]["stages"][stage]["attempts"] for stage in STAGES}
        if previous is None:
            require(all(value == 1 for value in attempts.values()), "fresh attempt count changed")
            executed, reused = STAGES, []
        else:
            before = previous["state"]["stages"]
            require(current["state"]["engine"] == previous["state"]["engine"],
                    "numerical source/runtime changed during the resume check")
            executed = [stage for stage in STAGES if attempts[stage] != before[stage]["attempts"]]
            reused = [stage for stage in STAGES if stage not in executed]
            expected = [] if label == "exact_resume" else ["mesh", "report"]
            require(executed == expected, f"unexpected stages rerun in {label}: {executed}")
            for stage in STAGES:
                require(attempts[stage] == before[stage]["attempts"] + (stage in executed),
                        f"unexpected attempt increment in {stage}")
            for stage in reused:
                for name in before[stage]["artifacts"]:
                    require(current["artifacts"][name] == previous["artifacts"][name],
                            f"reused {stage} artifact changed: {name}")
        require(report["prediction"]["adapter_predict_executed"] is False,
                "this smoke must not run model inference")
        for field in ("physical_scale_verified", "printability_verified",
                      "surface_accuracy_verified", "whole_object_coverage_verified"):
            require(report[field] is False, f"smoke cannot certify {field}")
        records.append({"step": label, "returncode": invocation["returncode"],
                        "elapsed_seconds": invocation["elapsed_seconds"], "attempts": attempts,
                        "executed_stages": executed, "reused_stages": reused,
                        "artifact_hashes": current["artifacts"]})
        previous = current
    checks = mesh_check(output, report)
    return {
        "status": "passed", "runs": records,
        "cache_observation": "stage_attempt_deltas_and_verified_artifact_hashes",
        "deleted_artifact": "raw_mesh.npz", "prediction_and_fusion_unchanged_on_resumes": True,
        "model_inference_executed": False, "physical_scale_verified": False,
        "whole_object_coverage_verified": False, "printability_verified": False,
        "surface_accuracy_verified": False, "mesh": report["mesh"],
        "independent_mesh_array_checks": checks, "engine": report["engine"],
    }


def prepare_plane(root):
    import numpy as np
    from PIL import Image

    root = Path(root)
    root.mkdir(parents=True)
    for index, color in enumerate(((20, 50, 80), (90, 50, 80))):
        Image.new("RGB", (9, 9), color).save(root / f"view_{index}.png")
    ids = ["analytic-0", "analytic-1"]
    write_json(root / "manifest.json", {
        "schema_version": "printforge-object-job-v1", "job_id": "numeric-cli-plane",
        "object_id": "analytic-plane", "mode": "rgb_only",
        "views": [{"image_id": image_id, "image": f"view_{index}.png"}
                  for index, image_id in enumerate(ids)],
    })
    arrays = {}
    for index in range(2):
        pose = np.eye(4)
        pose[0, 3] = index * 0.05
        values = {"depth": np.ones((9, 9)), "confidence": np.full((9, 9), 0.75),
                  "valid_mask": np.ones((9, 9), dtype=bool), "world_from_camera": pose,
                  "intrinsics": np.asarray(((8.0, 0, 4), (0, 8.0, 4), (0, 0, 1)))}
        arrays.update({f"view_{index}_{key}": value for key, value in values.items()})
    np.savez_compressed(root / "predictions.npz", **arrays)
    write_json(root / "metadata.json", {
        "backend": "analytic-plane-fixture", "coordinate_frame": "world",
        "length_unit": "meter", "depth_convention": "camera_z", "image_ids": ids,
        "metadata": {"fixture_kind": "analytic_plane_not_model_output", "input_order": ids,
                     "input_sha256": [digest(root / f"view_{i}.png") for i in range(2)]},
    })
    write_json(root / "config.json", {
        "voxel_size_m": 0.1, "truncation_m": 0.2,
        "voxel_bounds": [[-6, -6, 5], [7, 7, 16]], "max_voxels": 2000,
        "split_vertex_fans": True,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = fresh_directory(args.output)
    inputs, output = root / "inputs", root / "pipeline"
    prepare_plane(inputs)
    command = cli_command(inputs / "manifest.json", inputs / "predictions.npz",
                          inputs / "config.json", output, inputs / "metadata.json")
    result = run_cycle(command, output, root / "evidence")
    import numpy as np

    with np.load(output / "mesh.npz", allow_pickle=False) as mesh:
        require(np.allclose(mesh["vertices"][:, 2], 1.0, rtol=0, atol=1e-12),
                "analytic plane surface is not z=1 metre")
    result["fixture"] = "analytic z=1 metre plane; not learned-model evidence"
    result["analytic_z_m"] = 1.0
    result["analytic_z_absolute_tolerance_m"] = 1e-12
    write_json(root / "smoke_summary.json", result)
    print(json.dumps({"status": result["status"], "report": str(root / "smoke_summary.json"),
                      "executed_stages": [run["executed_stages"] for run in result["runs"]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
