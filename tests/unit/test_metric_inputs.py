"""Pose-only conditioning must remain hash-bound and independent of depths."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from printforge.evaluation import metric_inputs


@pytest.fixture
def source(monkeypatch):
    # The first RGB time lies inside a bracket while its associated depth time
    # lies at an endpoint. Using the wrong timestamp is observable in this test.
    payload = (
        b"# timestamp tx ty tz qx qy qz qw\n"
        b"1.000 0 0 0 0 0 0 1\n"
        b"1.020 2 0 0 0 0 0 1\n"
        b"2.000 4 0 0 0 0 0 1\n"
        b"2.020 6 0 0 0 0 1 0\n"
    )
    manifest = {
        "sequence": "synthetic-test-scene",
        "members": {"groundtruth.txt": {
            "size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
        }},
        "max_pose_bracket_seconds": 0.05,
        "frames": [
            {"rgb_index": 60, "rgb_timestamp": "1.010", "depth_timestamp": "1.020"},
            {"rgb_index": 120, "rgb_timestamp": "2.010", "depth_timestamp": "2.000"},
            {"rgb_index": 180, "rgb_timestamp": "100.000", "depth_timestamp": "100.000"},
            {"rgb_index": 240, "rgb_timestamp": "200.000", "depth_timestamp": "200.000"},
        ],
    }
    monkeypatch.setattr(metric_inputs, "scene_manifest", lambda _: deepcopy(manifest))
    return SimpleNamespace(payload=payload, manifest=manifest)


@pytest.mark.parametrize("indices", [(0, 1), (0, 1, 2, 3)])
def test_only_first_two_poses_use_rgb_times_and_retain_provenance(source, indices):
    poses, report = metric_inputs.metric_pose_inputs_from_source(
        source.payload, "cabinet", frame_indices=indices,
    )
    assert len(poses) == len(indices)
    assert poses[0][0][3] == pytest.approx(1.0)
    assert poses[1][0][3] == pytest.approx(5.0)
    # Halfway from identity to 180 degrees: a 90-degree rotation about Z.
    assert poses[1][0][:3] == pytest.approx((0, -1, 0), abs=1e-12)
    assert poses[1][1][:3] == pytest.approx((1, 0, 0), abs=1e-12)
    assert all(pose is None for pose in poses[2:])
    assert report["baseline_m"] == pytest.approx(4.0)
    assert report["measurement_source"] == "tum_mocap_rgb_time_simulated_measurement"
    assert report["pose_view_indices"] == [0, 1]
    assert report["frame_indices"] == list(indices)
    assert len(report["views"]) == 2
    assert report["reference_depth_decoded"] is False
    assert report["derived_from_reference_trajectory"] is True
    assert report["poses_are_independent_measurements"] is False
    assert report["pose_timestamp"] == "rgb"
    assert report["views"][0]["rgb_minus_depth_seconds"] == pytest.approx(-0.01)
    assert report["views"][0]["interpolation"]["interpolation_fraction"] == pytest.approx(0.5)
    assert report["views"][0]["world_from_camera"] == [list(row) for row in poses[0]]
    assert report["source_file"] == {"path": "groundtruth.txt", **source.manifest["members"][
        "groundtruth.txt"
    ]}
    canonical = json.dumps(source.manifest, sort_keys=True, separators=(",", ":")).encode()
    assert report["scene_manifest_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert json.loads(json.dumps(report)) == report


def test_pure_source_replay_is_deterministic_and_results_are_independent(source):
    first = metric_inputs.metric_pose_inputs_from_source(source.payload, "cabinet")
    second = metric_inputs.metric_pose_inputs_from_source(source.payload, "cabinet")
    assert first == second
    first[1]["views"][0]["world_from_camera"][0][3] = 99
    assert second[1]["views"][0]["world_from_camera"][0][3] == pytest.approx(1)


@pytest.mark.parametrize("indices", [
    (), (0,), (1, 0), (0, 1, 2), (0, 1, 3, 2), (0, 1, 2, 2),
    (0.0, 1), (False, 1), None, "01",
])
def test_fixed_frame_inventory_rejects_unplanned_or_ambiguous_indices(source, indices):
    with pytest.raises(ValueError, match="frame_indices"):
        metric_inputs.metric_pose_inputs_from_source(
            source.payload, "cabinet", frame_indices=indices,
        )


@pytest.mark.parametrize("kind", ["truncated", "changed_same_size", "text", "bytearray"])
def test_source_identity_is_checked_before_parsing(source, kind, monkeypatch):
    supplied = {
        "truncated": source.payload[:-1],
        "changed_same_size": b"!" + source.payload[1:],
        "text": source.payload.decode(),
        "bytearray": bytearray(source.payload),
    }[kind]

    def forbidden(*args, **kwargs):
        pytest.fail("unverified source reached parser")

    monkeypatch.setattr(metric_inputs, "_records", forbidden)
    with pytest.raises(ValueError, match="source"):
        metric_inputs.metric_pose_inputs_from_source(supplied, "cabinet")


@pytest.mark.parametrize("time,message", [
    ("0.5", "extrapolate"), ("1.5", "bracket"), ("nan", "extrapolate"),
])
def test_pose_association_cannot_extrapolate_or_cross_large_gaps(source, time, message):
    source.manifest["frames"][0]["rgb_timestamp"] = time
    with pytest.raises(ValueError, match=message):
        metric_inputs.metric_pose_inputs_from_source(source.payload, "cabinet")


def test_degenerate_input_baseline_is_rejected(source):
    source.manifest["frames"][1]["rgb_timestamp"] = "1.010"
    with pytest.raises(ValueError, match="baseline"):
        metric_inputs.metric_pose_inputs_from_source(source.payload, "cabinet")


def test_loader_reads_only_original_trajectory_bytes(source, monkeypatch, tmp_path):
    path = tmp_path / "groundtruth.txt"
    path.write_bytes(source.payload)
    calls = []

    def prepare(cache_dir, scene_id, *, download):
        calls.append((cache_dir, scene_id, download))
        return SimpleNamespace(root=tmp_path)

    monkeypatch.setattr(metric_inputs, "prepare_scene_fixture", prepare)
    expected = metric_inputs.metric_pose_inputs_from_source(
        source.payload, "cabinet", frame_indices=(0, 1),
    )
    actual = metric_inputs.load_metric_pose_inputs(
        tmp_path, "cabinet", frame_indices=(0, 1), download=False,
    )
    assert actual == expected
    assert calls == [(tmp_path, "cabinet", False)]
    assert list(tmp_path.iterdir()) == [path]  # No RGB or depth file was needed.


def test_metric_input_import_has_no_image_or_model_dependency():
    subprocess.run([
        sys.executable, "-c",
        "import sys; import printforge.evaluation.metric_inputs; "
        "assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules; "
        "assert 'PIL' not in sys.modules; assert 'mapanything' not in sys.modules",
    ], check=True)
