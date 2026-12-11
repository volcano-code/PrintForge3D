"""Small independent-auditor crosschecks and adversarial retained-data cases."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL.Image")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def audit():
    root = Path(__file__).resolve().parents[2]
    return load_module("independent_paired_audit_test", root / (
        "scripts/research/phase31/audit_paired_study.py"
    ))


@pytest.fixture(scope="module")
def construction():
    # Reuse only test data construction. The independent auditor does not import
    # this helper or production evaluator; comparison happens in this test.
    return load_module("reference_numeric_test_data", Path(__file__).with_name(
        "test_object_reference.py"
    ))


def rebuild(audit, data):
    references, batches, mappings = data
    samples = {name: [] for name in audit.CONDITIONS}
    information = {name: [] for name in audit.CONDITIONS}
    for name in audit.CONDITIONS:
        for index, (ref, pred, chain) in enumerate(zip(
            references, batches[name].views, mappings[name], strict=True,
        )):
            k = np.array([[ref.intrinsics.fx, 0, ref.intrinsics.cx],
                          [0, ref.intrinsics.fy, ref.intrinsics.cy], [0, 0, 1]])
            pk = np.array([[pred.intrinsics.fx, 0, pred.intrinsics.cx],
                           [0, pred.intrinsics.fy, pred.intrinsics.cy], [0, 0, 1]])
            ids = (np.asarray(chain["source_y"], dtype=np.int64)[:, None] * ref.intrinsics.width
                   + np.asarray(chain["source_x"], dtype=np.int64)[None, :])
            sample, info = audit.reference_samples(
                {"ids": ids, "depth": np.asarray(pred.depth), "valid": pred.valid_mask,
                 "k": pk, "pose": pred.world_from_camera},
                np.asarray(ref.depth, dtype=np.float64) * .001, ref.valid_mask, k,
                ref.world_from_camera, references[0].world_from_camera,
                batches[name].views[0].world_from_camera, index, 2,
            )
            samples[name].append(sample)
            information[name].append(info)
    shared, computed = audit.recompute_statistics(
        samples, [v.image_id for v in references], 2, 4,
    )
    return samples, information, shared, computed


def test_opencv_reciprocal_boundary_and_native_reference_decode(audit):
    k = np.array([[400., 0, 222.], [0, 400., 222.], [0, 0, 1.]])
    xs, ys, _, _ = audit.known_k_sampling((444, 444), (294, 294), k)
    # Exact rational arithmetic gives222, but the pinned OpenCV reciprocal is
    # slightly below it; the recorded pixel at147 must therefore be221.
    assert 147 * 444 // 294 == 222
    assert xs[147] == ys[147] == 221
    encoded = np.array([[0, 2000, 65535]], dtype=np.uint16)
    decoded = audit.native_depth(encoded)
    assert decoded[0, 0] == 0
    assert decoded[0, 1] == float(np.float32(327.675)) * .001
    assert decoded[0, 2] == .01


def test_independent_arrays_and_all_statistics_match_producer_on_heldout_regression(
    audit, construction, tmp_path,
):
    data = construction.fixture()
    y, x = np.indices((8, 8))
    for index in range(2):
        fit = ((x // 2 + y // 2 + index) % 2) == 0
        construction.change_prediction(data[1], "mask_roi", index,
                                       depth=np.where(fit, 4., 8.))
    path = tmp_path / "samples.npz"
    produced = construction.score(data, samples_output=path)
    samples, info, shared, computed = rebuild(audit, data)
    audit.close(produced["shared_domains"], shared, "shared source IDs")
    with np.load(path, allow_pickle=False) as arrays:
        for name in audit.CONDITIONS:
            audit.close(produced["conditions"][name]["domains"], info[name], "coverage")
            for key, expected in computed[name].items():
                audit.close(produced["conditions"][name][key], expected, key)
            for index, view in enumerate(samples[name]):
                for key, expected in view.items():
                    np.testing.assert_allclose(arrays[f"view_{index}_{name}_{key}"], expected,
                                               rtol=1e-12, atol=1e-12)
    roi = computed["mask_roi"]
    assert roi["evaluation_only_alignment"]["scale"] == pytest.approx(.5)
    assert roi["scale_aligned"]["joint_valid_shared_domain"]["pooled"]["depth_rmse"] == 2
    assert shared[0]["fit_ids_sha256"] != shared[0]["evaluation_ids_sha256"]


def test_invalid_first_duplicate_is_not_replaced_and_disables_global_fit(audit, construction):
    data = construction.fixture(views=1, width=4, height=4,
                                xs=[0, 0, 1, 1, 2, 2, 3, 3],
                                ys=[0, 0, 1, 1, 2, 2, 3, 3])
    valid = np.ones((8, 8), dtype=bool)
    valid[::2, ::2] = False
    construction.change_prediction(data[1], "mask_roi", 0, valid_mask=valid)
    _, info, shared, computed = rebuild(audit, data)
    assert info["mask_roi"][0]["duplicate_original_ids_not_counted_again"] == 48
    assert info["mask_roi"][0]["own_reference_domain_count"] == 16
    assert shared[0]["mask_roi_shared_eval_coverage"] == 0
    assert shared[0]["full_frame_shared_eval_coverage"] == 1
    assert shared[0]["joint_valid_fit_count"] == shared[0]["joint_valid_eval_count"] == 0
    for name in audit.CONDITIONS:
        assert computed[name]["evaluation_only_alignment"]["scale"] is None
        assert computed[name]["scale_aligned"]["own_domain"]["status"] == "unavailable"
    assert computed["full_frame"]["native"]["own_domain"]["pooled"]["count"] == 8


@pytest.mark.parametrize("tamper", ["partition", "reference_depth", "resealed_metric"])
def test_corrupt_metadata_reference_or_resealed_metric_is_detected(audit, construction, tamper):
    data = construction.fixture(views=1)
    samples, _, _, computed = rebuild(audit, data)
    if tamper == "resealed_metric":
        expected = computed["mask_roi"]["native"]["joint_valid_shared_domain"]["pooled"]
        changed = copy.deepcopy(expected)
        changed["depth_rmse"] += .125
        record = {"metrics": changed}
        record["sha256"] = audit.digest(audit.canonical(record))
        audit.seal(record, "sha256")  # A new checksum cannot prove the claimed metric.
        with pytest.raises(ValueError, match="numeric value differs"):
            audit.close(record["metrics"], expected, "reconstructed metrics")
        return
    key = "fit_partition" if tamper == "partition" else "reference_depth"
    corrupt = samples["mask_roi"][0][key]
    corrupt[0] = not corrupt[0] if tamper == "partition" else corrupt[0] + .01
    with pytest.raises(ValueError, match="paired split mismatch|paired reference mismatch"):
        audit.recompute_statistics(samples, [data[0][0].image_id], 2, 4)


def test_missing_case_writes_failure_evidence_without_claiming_a_pass(audit, tmp_path):
    case = tmp_path / "empty-case"
    case.mkdir()
    output = tmp_path / "failure.json"
    code = audit.main(["--case-dir", str(case), "--expected-protocol-sha256", "0" * 64,
                       "--case-id", "navi_rhino", "--output", str(output)])
    assert code == 1
    report = json.loads(output.read_text())
    assert report["status"] == "failed" and report["correctness_passed"] is False
    assert report["case_id"] == "navi_rhino"
    assert report["error"]["message"]
    assert report["auditor_sha256"] == audit.file_digest(Path(audit.__file__))
