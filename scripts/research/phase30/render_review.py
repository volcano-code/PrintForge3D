"""Build an offline review of actual object inputs and retained mesh arrays.

The viewer uses unmodified vertex/face arrays, has no external scripts, and
labels model-declared metre coordinates separately from verified physical scale.
Thumbnail overlays are visualizations; they do not replace pipeline inputs.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from printforge.object_pipeline.contracts import load_object_job


def _mesh(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 512 * 1024**2:
        raise ValueError("review mesh must be a regular bounded NPZ file")
    with zipfile.ZipFile(path) as archive:
        if sum(x.file_size for x in archive.infolist()) > 512 * 1024**2:
            raise ValueError("expanded review mesh exceeds the size bound")
    with np.load(path, allow_pickle=False) as arrays:
        vertices, faces = arrays["vertices"], arrays["faces"]
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
                or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"):
            raise ValueError("invalid review mesh arrays")
        if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("review mesh face index is outside the vertex array")
        return {"vertices": vertices.tolist(), "faces": faces.tolist(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def build_review(inputs, pipeline, output):
    inputs, pipeline, output = Path(inputs), Path(pipeline), Path(output)
    if output.exists():
        raise ValueError("use a new review output; existing evidence is retained")
    job = load_object_job(inputs / "job.json")
    report = json.loads((pipeline / "report.json").read_text())
    if (report.get("status") != "completed" or report.get("object_id") != job.object_id
            or report.get("job", {}).get("fingerprint") != job.fingerprint
            or report.get("job", {}).get("manifest_sha256") != job.manifest_sha256):
        raise ValueError("review inputs differ from the completed task report")
    meshes = {"raw": _mesh(pipeline / "raw_mesh.npz"),
              "derived": _mesh(pipeline / "mesh.npz")}
    for key, name in (("raw", "raw_mesh.npz"), ("derived", "mesh.npz")):
        identity = report.get("artifacts", {}).get("mesh", {}).get(name, {})
        if (identity.get("sha256") != meshes[key]["sha256"]
                or identity.get("size_bytes") != (pipeline / name).stat().st_size):
            raise ValueError("review mesh differs from the completed task artifact")
    photos = []
    for view in job.views:
        with Image.open(view.image.path) as source:
            rgb = source.convert("RGB")
        rgb.thumbnail((360, 220), Image.Resampling.LANCZOS)
        overlay = np.asarray(rgb).copy()
        if view.mask is not None:
            with Image.open(view.mask.path) as source:
                mask = np.asarray(source.resize(rgb.size, Image.Resampling.NEAREST)) > 0
            color = np.array([20, 185, 150], dtype=np.float64)
            overlay[mask] = np.rint(0.58 * overlay[mask] + 0.42 * color).astype(np.uint8)
        photos.append({"id": view.image_id, "rgb": _png(rgb),
                       "overlay": _png(Image.fromarray(overlay)),
                       "original_size": [view.image.width, view.image.height]})
    data = {
        "object_id": job.object_id, "photos": photos, "meshes": meshes,
        "topology": report["mesh"]["topology"], "raw_topology": report["mesh"]["raw_topology"],
        "verified": {k: report[k] for k in (
            "physical_scale_verified", "whole_object_coverage_verified",
            "surface_accuracy_verified", "printability_verified")},
        "metadata": {"input_manifest_sha256": job.manifest_sha256,
                     "engine": report["engine"], "quality_note": report.get("quality_note")},
    }
    # Escape data, even if a future report includes a literal closing script tag.
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(HTML.replace("__PAYLOAD__", payload))
    return {"output": str(output), "bytes": output.stat().st_size,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "views": len(photos), "vertices": len(meshes["derived"]["vertices"]),
            "faces": len(meshes["derived"]["faces"]), "external_scripts": False,
            "mesh_coordinates_modified": False}


HTML = Path(__file__).with_name("review_template.html").read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_review(args.inputs, args.pipeline, args.output), allow_nan=False))


if __name__ == "__main__":
    main()
