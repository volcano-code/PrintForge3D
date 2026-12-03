import json
from dataclasses import replace

import pytest

from printforge.evaluation.stress_scenes import Sphere, build_stress_case
from printforge.evaluation.visibility_benchmark import (
    _hash_payload,
    _save_mesh,
    evaluate_surface,
    experiments,
    run_visibility_benchmark,
)
from printforge.mesh import TriangleMesh


def test_empty_reconstruction_is_missing_geometry_not_zero_error():
    case = build_stress_case("empty", image_size=16, view_count=4)
    report = evaluate_surface(TriangleMesh((), ()), case)
    assert report["nonempty"] is False
    assert report["accuracy"] is None
    assert report["full_scene_completeness"] is None
    assert report["symmetric_rms_distance_m"] is None
    assert all(
        score["recall"] == score["precision"] == score["fscore"] == 0 for score in report["scores"]
    )
    assert all(obj["completeness"] is None for obj in report["per_object"])
    json.dumps(report, allow_nan=False)


def test_missing_entire_object_is_visible_in_full_scene_completeness():
    from printforge.evaluation.stress_scenes import reference_mesh

    spheres = (Sphere((-0.5, 0.0, 0.0), 0.2), Sphere((0.5, 0.0, 0.0), 0.2))
    case = replace(build_stress_case("partial", image_size=16, view_count=4), spheres=spheres)
    report = evaluate_surface(
        reference_mesh(spheres[:1], latitude_steps=8, longitude_steps=16), case
    )
    assert report["accuracy"]["rmse_m"] < 0.02
    assert report["full_scene_completeness"]["rmse_m"] > 0.4
    assert report["scores"][1]["recall"] == pytest.approx(0.5)
    assert report["per_object"][0]["recall_at_one_voxel"] == 1.0
    assert report["per_object"][1]["recall_at_one_voxel"] == 0.0


def test_input_hash_handles_invalid_sensor_values_and_distinguishes_them():
    first = _hash_payload({"depth": [float("nan"), float("inf"), 0.0]})
    assert first == _hash_payload({"depth": [float("nan"), float("inf"), 0.0]})
    assert first != _hash_payload({"depth": [float("nan"), float("-inf"), 0.0]})
    assert first != _hash_payload({"depth": [0.0, float("inf"), 0.0]})


def test_nonmanifold_diagnostic_preserves_mesh_without_weakening_obj_export(tmp_path):
    # Two tetrahedral surfaces share one vertex, producing a bow-tie vertex.
    vertices = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, -1, 0), (0, 0, -1))
    faces = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3), (0, 4, 5), (0, 6, 4), (0, 5, 6), (4, 6, 5))
    mesh = TriangleMesh(vertices, faces)
    artifact = _save_mesh(mesh, tmp_path, "diagnostic")
    assert artifact["obj_export_status"] == "diagnostic_json"
    saved = json.loads((tmp_path / artifact["file"]).read_text())
    assert saved["faces"] == [list(face) for face in faces]
    assert saved["vertices"] == [list(vertex) for vertex in vertices]
    assert not (tmp_path / "diagnostic.obj").exists()


def test_stress_protocol_preserves_tolerance_inputs_and_separate_far_failure():
    specs = {spec.name: spec for spec in experiments()}
    nominal = specs["pose_rotation_1p5deg"]
    tight, loose = specs["rotation_tight_tolerance"], specs["rotation_loose_tolerance"]
    assert tight.options == nominal.options == loose.options
    assert tight.fixture == nominal.fixture == loose.fixture
    assert tight.absolute_tolerance < nominal.absolute_tolerance < loose.absolute_tolerance
    assert specs["near_outliers"].options["corruption"] == "near_outliers"
    assert specs["far_outliers"].options["corruption"] == "far_outliers"
    assert sum(spec.clean_acceptance for spec in specs.values()) == 1


def test_benchmark_does_not_replace_existing_evidence(tmp_path):
    (tmp_path / "keep.txt").write_text("previous run")
    with pytest.raises(FileExistsError):
        run_visibility_benchmark(tmp_path)
    assert (tmp_path / "keep.txt").read_text() == "previous run"
