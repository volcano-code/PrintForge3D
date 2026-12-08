"""Independent audit tamper/geometry tests; all synthetic arrays are test fixtures."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL.Image")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts/research/phase30/audit_object_study.py"
PROTOCOL = Path(__file__).resolve().parents[2] / "docs/research/phase30/object_protocol.json"
spec = importlib.util.spec_from_file_location("object_study_audit_tests", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def camera():
    return {
        "fx": 1080.0,
        "fy": 1080.0,
        "cx": 642.0,
        "cy": 359.5,
        "width": 1284,
        "height": 719,
        "model": "PINHOLE",
        "distortion": [],
    }


def mapping_record(index=0):
    xs, ys, raw, processed = audit.known_k_sampling(camera())
    record = {
        "schema_version": "printforge-pixel-mapping-v1",
        "source_index": index,
        "source_sha256": f"{index + 1:064x}",
        "source_size_wh": [1284, 719],
        "output_size_wh": [518, 294],
        "source_mode": "RGB",
        "source_exif_orientation": 1,
        "decoded_mode": "RGB",
        "sampling": "opencv-inter-nearest",
        "source_x": xs.tolist(),
        "source_y": ys.tolist(),
        "raw_pixel_ids_sha256": audit.digest_bytes(
            (ys[:, None] * 1284 + xs[None, :]).astype("<i8").tobytes()
        ),
        "preprocessing": {
            "source_revision": "3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9",
            "source_files_sha256": audit._SOURCE_HASHES,
            "function": "preprocess_inputs",
            "options": {
                "resolution_set": 518,
                "norm_type": "dinov2",
                "patch_size": 14,
                "resize_mode": "fixed_mapping",
                "size": None,
            },
            "input_intrinsics": raw.tolist(),
            "processed_intrinsics": processed.tolist(),
        },
        "verification": {
            "method": "upstream-nearest-id-trace+exact-normalized-rgb",
            "processed_intrinsics_verified": True,
            "normalized_rgb_sha256": "0" * 64,
            "normalized_rgb_dtype": "float32-le-nchw",
            "runtime_versions": {
                name: "synthetic-test" for name in ("numpy", "Pillow", "opencv", "torch")
            },
        },
    }
    record["mapping_sha256"] = audit.digest_bytes(audit.canonical(record))
    return record


def test_fixed_known_k_grid_has_independently_specified_odd_crop_and_nearest_samples():
    xs, ys, _, processed = audit.known_k_sampling(camera())
    np.testing.assert_array_equal(xs, np.arange(4, 522, dtype=np.int64) * 1284 // 525)
    np.testing.assert_array_equal(ys, np.arange(294, dtype=np.int64) * 719 // 294)
    np.testing.assert_array_equal(
        processed,
        [
            [441.6133728027344, 0, 258.2044372558594],
            [0, 441.6133728027344, 146.70445251464844],
            [0, 0, 1],
        ],
    )
    with pytest.raises(ValueError, match="dimensions"):
        audit.known_k_sampling({**camera(), "width": 1283})


def test_independent_mask_intersection_does_not_restore_invalid_or_unsampled_foreground():
    xs = np.arange(4, 522, dtype=np.int64) * 1284 // 525
    ys = np.arange(294, dtype=np.int64) * 719 // 294
    source = np.zeros((719, 1284), dtype=bool)
    source[0, 9] = source[0, 12] = source[2, 14] = source[718, 1283] = True
    prior = np.ones((294, 518), dtype=bool)
    prior[0, 0] = prior[10, 10] = False
    retained, counts = audit.mask_statistics(source, xs, ys, prior)
    expected = np.zeros_like(prior)
    expected[0, 1] = expected[1, 2] = True
    np.testing.assert_array_equal(retained, expected)
    for field, value in {
        "source_foreground_pixels": 4,
        "sampled_source_foreground_pixels": 3,
        "mapped_foreground_pixels": 3,
        "model_valid_pixels": 294 * 518 - 2,
        "retained_valid_pixels": 2,
        "model_invalid_foreground_pixels": 1,
        "excluded_model_valid_pixels": 294 * 518 - 4,
    }.items():
        assert counts[field] == value
    assert counts["retained_valid_sha256"] == audit.digest_bytes(
        expected.astype(np.uint8).tobytes()
    )


def test_resealed_mapping_with_rgb_crop_instead_of_known_k_is_rejected():
    record = mapping_record()
    record["source_x"] = (np.arange(3, 521, dtype=np.int64) * 1284 // 525).tolist()
    ids = np.array(record["source_y"])[:, None] * 1284 + np.array(record["source_x"])[None, :]
    record["raw_pixel_ids_sha256"] = audit.digest_bytes(ids.astype("<i8").tobytes())
    record["mapping_sha256"] = audit.digest_bytes(
        audit.canonical({key: value for key, value in record.items() if key != "mapping_sha256"})
    )
    prepared = {
        "source": {"image": {"sha256": record["source_sha256"]}},
        "source_mode": "RGB",
        "job_view": {"intrinsics": camera()},
    }
    with pytest.raises(ValueError, match="independent known-K source_x"):
        audit.audit_mapping(record, prepared, 0, record["preprocessing"]["source_revision"])


def expected_topology(vertices, faces, *, boundary=0, bad_vertices=0, watertight=False):
    return {
        "vertex_count": vertices,
        "face_count": faces,
        "degenerate_face_count": 0,
        "duplicate_face_count": 0,
        "boundary_edge_count": boundary,
        "non_manifold_edge_count": 0,
        "inconsistent_winding_edge_count": 0,
        "non_manifold_vertex_count": bad_vertices,
        "watertight": watertight,
    }


def split_fixture():
    raw = {
        "vertices": np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]),
        "faces": np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64),
    }
    derived = {
        "vertices": np.concatenate((raw["vertices"], [[0.0, 0, 0]])),
        "faces": np.array([[0, 1, 2], [5, 3, 4]], dtype=np.int64),
    }
    before = expected_topology(5, 2, boundary=6, bad_vertices=1)
    after = expected_topology(6, 2, boundary=6)
    report = {
        "raw_topology": before,
        "topology": after,
        "obj_exported": True,
        "printability_verified": False,
        "geometry_or_holes_repaired": False,
        "vertex_fan_split": {
            "status": "split",
            "before": before,
            "after": after,
            "split_vertex_count": 1,
            "added_vertex_count": 1,
            "vertex_sources": [0, 1, 2, 3, 4, 0],
            "face_coordinates_preserved": True,
            "boundary_edges_preserved": True,
        },
    }
    return raw, derived, report


def test_independent_link_topology_detects_vertex_contact_and_open_boundary_preservation():
    raw, derived, report = split_fixture()
    assert audit.topology(raw["vertices"], raw["faces"]) == report["raw_topology"]
    assert audit.topology(derived["vertices"], derived["faces"]) == report["topology"]
    result = audit.audit_mesh(raw, derived, report)
    assert result["ordered_triangle_coordinates_identical"] is True
    assert result["derived"]["boundary_edge_count"] == 6
    assert result["derived"]["watertight"] is False


@pytest.mark.parametrize("change", ["moved_vertex", "reordered_faces", "reversed_triangle"])
def test_any_change_to_ordered_triangle_coordinates_is_rejected(change):
    raw, derived, report = split_fixture()
    if change == "moved_vertex":
        derived["vertices"][5, 0] += 0.01
    elif change == "reordered_faces":
        derived["faces"] = derived["faces"][::-1]
    else:
        derived["faces"][0] = derived["faces"][0][::-1]
    with pytest.raises(ValueError, match="ordered triangle coordinates"):
        audit.audit_mesh(raw, derived, report)


def test_closed_tetrahedron_duplicate_faces_and_very_small_geometry():
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    for scale in (1.0, 1e-200):
        result = audit.topology(vertices * scale, faces)
        assert result == expected_topology(4, 4, watertight=True)
    duplicate = audit.topology(vertices, np.array([[0, 1, 2], [0, 1, 2]], dtype=np.int64))
    assert duplicate["duplicate_face_count"] == 1
    assert duplicate["inconsistent_winding_edge_count"] == 3
    assert duplicate["watertight"] is False


@pytest.mark.parametrize(
    "faces",
    [
        np.array([[0.0, 1.0, 2.0]]),
        np.array([[False, True, True]]),
        np.array([[-1, 1, 2]]),
        np.array([[0, 1, 3]]),
        np.array([0, 1, 2]),
    ],
)
def test_malformed_mesh_indices_fail_closed(faces):
    with pytest.raises(ValueError, match="(indices|bounds)"):
        audit.topology(np.eye(3), faces)


@pytest.mark.parametrize("name", ["../secret", "/etc/passwd", "a/../../secret", "a\\b", "./a"])
def test_archive_or_json_paths_cannot_escape_their_root(tmp_path, name):
    with pytest.raises(ValueError, match="unsafe"):
        audit.safe_file(tmp_path, name)


def test_symlink_input_is_rejected_even_when_the_target_is_inside_the_root(tmp_path):
    target = tmp_path / "target"
    target.write_text("value")
    (tmp_path / "link").symlink_to(target)
    with pytest.raises(ValueError, match="symlinks"):
        audit.safe_file(tmp_path, "link")


def test_npz_object_dtype_and_large_truncated_shape_are_rejected_before_np_load(
    tmp_path, monkeypatch
):
    objects = tmp_path / "objects.npz"
    np.savez(objects, faces=np.array([[{}, {}, {}]], dtype=object))
    huge = tmp_path / "huge.npz"
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buffer,
        {"descr": "<i8", "fortran_order": False, "shape": (10**12, 3)},
    )
    with zipfile.ZipFile(huge, "w") as archive:
        archive.writestr("faces.npy", buffer.getvalue())

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid header reached array allocation")

    monkeypatch.setattr(np, "load", forbidden)
    for path, error in ((objects, "object or structured"), (huge, "header shape")):
        with pytest.raises(ValueError, match=error):
            audit.read_npz(path, {"faces": (None, 3)})


def test_npz_duplicate_and_traversal_members_are_rejected(tmp_path):
    payload = io.BytesIO()
    np.save(payload, np.zeros((1, 3), dtype=np.int64), allow_pickle=False)
    for names in (("faces.npy", "faces.npy"), ("../faces.npy",)):
        path = tmp_path / f"bad-{len(names)}.npz"
        with zipfile.ZipFile(path, "w") as archive:
            for name in names:
                if len(names) == 2 and name in archive.namelist():
                    with pytest.warns(UserWarning, match="Duplicate"):
                        archive.writestr(name, payload.getvalue())
                else:
                    archive.writestr(name, payload.getvalue())
        with pytest.raises(ValueError, match="(duplicate|unsafe)"):
            audit.read_npz(path, {"faces": (None, 3)})


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def stage_fixture(root):
    stages = {}
    for stage, names in audit._REQUIRED.items():
        artifacts = {}
        for name in names:
            path = root / name
            path.write_bytes(name.encode())
            artifacts[name] = {"sha256": audit.file_digest(path), "size_bytes": path.stat().st_size}
        stages[stage] = {
            "status": "completed",
            "attempts": 1,
            "key": "0" * 64,
            "artifacts": artifacts,
        }
    state = {
        "schema_version": "printforge-object-pipeline-v1",
        "status": "completed",
        "stages": stages,
    }
    write_json(root / "state.json", state)
    return state


@pytest.mark.parametrize("kind", ["modified", "missing", "unsafe_reference", "dropped_required"])
def test_every_required_state_artifact_is_verified(tmp_path, kind):
    state = stage_fixture(tmp_path)
    assert audit.audit_stage_artifacts(tmp_path)[0] == state
    if kind == "modified":
        (tmp_path / "raw_mesh.npz").write_bytes(b"changed")
    elif kind == "missing":
        (tmp_path / "fusion.npz").unlink()
    elif kind == "unsafe_reference":
        state["stages"]["mesh"]["artifacts"]["../outside"] = {"sha256": "0" * 64, "size_bytes": 1}
    else:
        state["stages"]["prediction"]["artifacts"].pop("prediction.json")
    write_json(tmp_path / "state.json", state)
    with pytest.raises((ValueError, FileNotFoundError)):
        audit.audit_stage_artifacts(tmp_path)


def test_output_is_fresh_exclusive_and_audit_failure_is_a_nonzero_result(tmp_path):
    result = tmp_path / "audit.json"
    code = audit.main(
        [
            "--inputs",
            str(tmp_path),
            "--pipeline",
            str(tmp_path),
            "--protocol",
            str(PROTOCOL),
            "--output",
            str(result),
        ]
    )
    assert code == 1
    record = json.loads(result.read_text())
    assert record["status"] == "failed" and record["correctness_passed"] is False
    original = result.read_bytes()
    with pytest.raises(ValueError, match="fresh"):
        audit.write_fresh(result, {"status": "incorrect-overwrite"})
    assert result.read_bytes() == original


def test_frozen_protocol_does_not_silently_accept_a_parameter_change(tmp_path):
    protocol = json.loads(PROTOCOL.read_text())
    protocol["pipeline"]["fusion_stride"] = 2
    path = tmp_path / "changed.json"
    write_json(path, protocol)
    with pytest.raises(ValueError, match="unsupported protocol bytes"):
        audit.load_protocol(path)


def test_empty_geometry_can_pass_coordinate_audit_without_becoming_a_quality_success():
    empty = {"vertices": np.empty((0, 3)), "faces": np.empty((0, 3), dtype=np.int64)}
    topology = expected_topology(0, 0)
    report = {
        "raw_topology": topology,
        "topology": topology,
        "obj_exported": False,
        "printability_verified": False,
        "geometry_or_holes_repaired": False,
        "vertex_fan_split": {
            "status": "unchanged",
            "before": topology,
            "after": topology,
            "split_vertex_count": 0,
            "added_vertex_count": 0,
            "vertex_sources": [],
            "face_coordinates_preserved": True,
            "boundary_edges_preserved": True,
        },
    }
    result = audit.audit_mesh(empty, copy.deepcopy(empty), report)
    assert result["ordered_triangle_coordinates_identical"] is True
    assert result["derived"]["face_count"] == 0
    assert result["derived"]["watertight"] is False


def test_whole_auditor_accepts_consistent_empty_support_and_keeps_quality_unverified(
    tmp_path,
    monkeypatch,
):
    """Only the prepared-input boundary/model are fixtures; audit every retained pipeline file.

    This tests artifact format integration, not model execution. The real
    prepared CO3D bytes are separately audited before the actual study run.
    """
    from PIL import Image

    from printforge.foundation_models.contracts import (
        CameraIntrinsics,
        ReconstructionBatch,
        ViewPrediction,
    )
    from printforge.object_pipeline.contracts import load_object_job
    from printforge.object_pipeline.runner import PipelineConfig, run_object_job

    protocol = audit.load_protocol(PROTOCOL)
    inputs, pipeline = tmp_path / "inputs", tmp_path / "task"
    (inputs / "images").mkdir(parents=True)
    (inputs / "masks").mkdir()
    views = []
    for index, frame in enumerate(audit.FRAME_NUMBERS):
        image_name, mask_name = f"images/view_{index:02d}.jpg", f"masks/view_{index:02d}.png"
        Image.new("RGB", audit.SOURCE_WH, (index * 25, 70, 110)).save(inputs / image_name)
        Image.new("L", audit.SOURCE_WH, 255).save(inputs / mask_name)
        views.append(
            {
                "image_id": f"co3d-581_86168_170640-{frame}",
                "image": image_name,
                "mask": mask_name,
                "intrinsics": camera(),
            }
        )
    write_json(
        inputs / "job.json",
        {"schema_version": "printforge-object-job-v1", **protocol["job"], "views": views},
    )
    job = load_object_job(inputs / "job.json")
    prepared, mappings, predictions = [], [], []
    shape = (294, 518)
    for index, source in enumerate(job.views):
        record = mapping_record(index)
        record["source_sha256"] = source.image.sha256
        record["mapping_sha256"] = audit.digest_bytes(
            audit.canonical(
                {key: value for key, value in record.items() if key != "mapping_sha256"}
            )
        )
        mappings.append(record)
        prepared.append(
            {
                "source_mode": "RGB",
                "mask": np.ones((719, 1284), dtype=bool),
                "source": {"image": source.image.to_dict(), "binary_mask": source.mask.to_dict()},
                "job_view": views[index],
            }
        )
        k = record["preprocessing"]["processed_intrinsics"]
        predictions.append(
            ViewPrediction(
                str(source.image.path),
                518,
                294,
                np.ones(shape, dtype=np.float32),
                confidence=np.full(shape, 0.75, dtype=np.float32),
                valid_mask=np.zeros(shape, dtype=bool),
                pointmap=np.zeros((*shape, 3), dtype=np.float32),
                intrinsics=CameraIntrinsics(k[0][0], k[1][1], k[0][2], k[1][2], 518, 294),
                world_from_camera=np.eye(4),
            )
        )
    metadata = {
        "fixture_kind": "synthetic_test_not_model_evidence",
        "checkpoint": protocol["model"]["checkpoint"],
        "checkpoint_revision": protocol["model"]["checkpoint_revision"],
        "adapter_source_contract_revision": protocol["model"]["source_revision"],
        "input_modalities": ["rgb", "intrinsics"],
        "metric_scale_verified": False,
        "pixel_grid": "mapanything-preprocessed",
        "preprocessing_function": "preprocess_inputs",
        "processed_shapes_hw": [[294, 518]] * 8,
        "pixel_mappings": mappings,
        "input_sha256": [view.image.sha256 for view in job.views],
        "input_order": [str(view.image.path) for view in job.views],
        "resolution": 518,
        "resize_mode": "fixed_mapping",
        "size": None,
        "norm_type": "dinov2",
        "mask_edges": True,
        "inference_use_amp": False,
    }
    batch = ReconstructionBatch("mapanything", "world", "meter", tuple(predictions), metadata)

    class AnalyticOnly:
        def predict(self, paths, **kwargs):
            return batch

    run_object_job(
        job,
        pipeline,
        adapter=AnalyticOnly(),
        adapter_identity={"fixture": "analytic-only"},
        adapter_config={"record_pixel_mapping": True},
        config=PipelineConfig(**protocol["pipeline"]),
    )
    monkeypatch.setattr(
        audit,
        "audit_inputs",
        lambda *args: {
            "job_snapshot": job.to_dict(),
            "views": prepared,
            "provenance_sha256": "0" * 64,
            "checks": {"synthetic_input_boundary_for_unit_test": True},
        },
    )
    result = audit.audit_study(inputs, pipeline, PROTOCOL)
    assert result["correctness_passed"] is True
    assert result["quality"]["empty_surface"] is True
    assert len(result["quality"]["empty_fusion_support_views"]) == 8
    assert result["quality"]["physical_scale_verified"] is False
    assert result["quality"]["printability_verified"] is False
    assert result["runtime"]["torch_loaded"] is False
