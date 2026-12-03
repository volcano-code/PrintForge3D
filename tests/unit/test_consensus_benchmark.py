import json

import pytest

from printforge.evaluation import consensus_benchmark as benchmark
from printforge.evaluation.visibility_benchmark import Experiment
from printforge.mesh import TriangleMesh, split_vertex_fans


def _pinched_mesh():
    return TriangleMesh(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
         (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        ((0, 1, 2), (0, 3, 4)),
    )


def test_triangle_hash_ignores_index_splits_but_detects_coordinate_or_winding_changes():
    original = _pinched_mesh()
    derived = split_vertex_fans(original).mesh
    original_hash = benchmark.triangle_geometry_sha256(original)
    assert benchmark.triangle_geometry_sha256(derived) == original_hash
    reversed_face = TriangleMesh(original.vertices, ((0, 2, 1), original.faces[1]))
    assert benchmark.triangle_geometry_sha256(reversed_face) != original_hash
    moved = TriangleMesh(((0.0, 0.0, 0.01),) + original.vertices[1:], original.faces)
    assert benchmark.triangle_geometry_sha256(moved) != original_hash


def test_derived_export_retains_audit_mapping_and_original_mesh(tmp_path):
    original = _pinched_mesh()
    summary, audit = benchmark._derive_mesh(original, tmp_path, "pinch")
    assert summary["passed"]
    assert summary["before"]["non_manifold_vertex_count"] == 1
    assert summary["after"]["non_manifold_vertex_count"] == 0
    assert summary["before"]["boundary_edge_count"] == summary["after"]["boundary_edge_count"]
    assert summary["triangle_geometry_unchanged"]
    assert audit["vertex_sources"][-1] == 0
    assert original == _pinched_mesh()
    assert (tmp_path / summary["artifact"]["file"]).is_file()
    json.dumps(summary, allow_nan=False)


def test_strict_baseline_mismatch_cannot_pass_but_cross_runtime_diagnostic_is_explicit():
    strict = benchmark._strict_baseline_check("changed", "original", True)
    assert strict["required"] and strict["exact_match"] is False and strict["passed"] is False
    diagnostic = benchmark._strict_baseline_check("changed", "original", False)
    assert diagnostic["exact_match"] is False and diagnostic["passed"] is True
    assert not diagnostic["required"]
    assert benchmark._strict_baseline_check("new-seed", None, True)["exact_match"] is None


def test_original_failure_cases_cannot_be_dropped_or_renamed(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark, "consensus_experiments",
                        lambda: (Experiment("renamed", "clean", {}),))
    with pytest.raises(ValueError, match="frozen baseline case set"):
        benchmark.run_consensus_benchmark(tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_benchmark_preserves_existing_artifacts_and_rejects_ambiguous_flag(tmp_path):
    (tmp_path / "keep.txt").write_text("evidence")
    with pytest.raises(FileExistsError):
        benchmark.run_consensus_benchmark(tmp_path)
    with pytest.raises(ValueError, match="boolean"):
        benchmark.run_consensus_benchmark(tmp_path / "another", require_baseline_hashes=1)
    assert (tmp_path / "keep.txt").read_text() == "evidence"
