"""The offline review must display retained arrays and safely embed metadata."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "phase30_review", ROOT / "scripts/research/phase30/render_review.py",
)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


@pytest.fixture
def case(tmp_path):
    inputs, pipeline = tmp_path / "inputs", tmp_path / "pipeline"
    inputs.mkdir()
    pipeline.mkdir()
    for i in range(2):
        Image.new("RGB", (16, 12), (20 + i * 50, 70, 90)).save(inputs / f"{i}.png")
        mask = np.zeros((12, 16), dtype=np.uint8)
        mask[2:10, 4:12] = 255
        Image.fromarray(mask).save(inputs / f"{i}-mask.png")
    (inputs / "job.json").write_text(json.dumps({
        "schema_version": "printforge-object-job-v1", "job_id": "review-test",
        "object_id": "analytic-review-test", "mode": "rgb_only",
        "views": [{"image_id": f"v{i}", "image": f"{i}.png", "mask": f"{i}-mask.png"}
                  for i in range(2)],
    }))
    vertices = np.asarray([[0, 0, 0], [0.125, 0, 0], [0, 0.25, 0], [0, 0, 0.5]])
    faces = np.asarray([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
    for name in ("raw_mesh.npz", "mesh.npz"):
        np.savez_compressed(pipeline / name, vertices=vertices, faces=faces)
    topology = {"vertex_count": 4, "face_count": 4, "boundary_edge_count": 0,
                "watertight": True}
    report = {
        "status": "completed", "object_id": "analytic-review-test",
        "job": review.load_object_job(inputs / "job.json").to_dict(),
        "artifacts": {"mesh": {name: {
            "sha256": hashlib.sha256((pipeline / name).read_bytes()).hexdigest(),
            "size_bytes": (pipeline / name).stat().st_size,
        } for name in ("raw_mesh.npz", "mesh.npz")}},
        "mesh": {"topology": topology, "raw_topology": topology},
        "engine": {"note": "</script><script>alert(1)</script>"},
        **{name: False for name in ("physical_scale_verified", "whole_object_coverage_verified",
                                   "surface_accuracy_verified", "printability_verified")},
    }
    (pipeline / "report.json").write_text(json.dumps(report))
    return inputs, pipeline, tmp_path / "review.html", vertices, faces


def test_review_embeds_exact_arrays_and_escapes_script_text(case):
    inputs, pipeline, output, vertices, faces = case
    result = review.build_review(inputs, pipeline, output)
    html = output.read_text()
    payload = re.search(r'id="review-data">(.*?)</script>', html, re.S).group(1)
    data = json.loads(payload)
    for mesh in data["meshes"].values():
        np.testing.assert_array_equal(mesh["vertices"], vertices)
        np.testing.assert_array_equal(mesh["faces"], faces)
    assert len(data["photos"]) == 2
    assert all(p["rgb"].startswith("data:image/png;base64,") for p in data["photos"])
    assert data["metadata"]["engine"]["note"] == "</script><script>alert(1)</script>"
    assert "</script><script>alert(1)</script>" not in html
    assert "<script src" not in html and "fetch(" not in html
    assert result["mesh_coordinates_modified"] is False
    assert all(value is False for value in data["verified"].values())
    with pytest.raises(ValueError, match="existing evidence"):
        review.build_review(inputs, pipeline, output)


@pytest.mark.parametrize("bad", ("outside", "noninteger", "nonfinite"))
def test_review_rejects_invalid_geometry_before_publishing(case, bad):
    inputs, pipeline, output, vertices, faces = case
    if bad == "outside":
        faces[0, 0] = 4
    elif bad == "noninteger":
        faces = faces.astype(float)
    else:
        vertices[0, 0] = np.nan
    np.savez_compressed(pipeline / "mesh.npz", vertices=vertices, faces=faces)
    with pytest.raises(ValueError):
        review.build_review(inputs, pipeline, output)
    assert not output.exists()


def test_review_rejects_unrelated_input_identity(case):
    inputs, pipeline, output, _, _ = case
    manifest = json.loads((inputs / "job.json").read_text())
    manifest["views"].reverse()
    (inputs / "job.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="review inputs differ"):
        review.build_review(inputs, pipeline, output)


def test_review_rejects_valid_but_changed_mesh(case):
    inputs, pipeline, output, vertices, faces = case
    vertices[:, 0] += 0.1
    np.savez_compressed(pipeline / "mesh.npz", vertices=vertices, faces=faces)
    with pytest.raises(ValueError, match="review mesh differs"):
        review.build_review(inputs, pipeline, output)
