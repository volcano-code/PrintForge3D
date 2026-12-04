"""Exercise the full new ladder, fixed domains and acceptance/evaluation boundary."""
from copy import deepcopy

import pytest

from printforge.evaluation.geometric_comparison import (
    aggregate_geometric_scenes,
    exact_geometric_comparison,
)
from printforge.evaluation.track_protocol import FAMILIES, STAGES, track_scenarios
from printforge.evaluation.track_summary import (
    _dense_acceptance_outcomes,
    _save_track_evidence,
    _track_ladder,
    summarize_tracks,
)


def _scenarios():
    from test_geometric_comparison import _view

    return {spec["scenario_id"]: [_view(i) for i in range(4)] for spec in track_scenarios()}


@pytest.mark.parametrize("family", FAMILIES)
def test_complete_production_ladder_and_rejected_views_preserve_source(family):
    np = pytest.importorskip("numpy")
    from test_track_acceptance import fixture

    batch, tracks, original, processed = fixture()
    before = deepcopy(batch)
    stages, previous_audit, audit = _track_ladder(
        batch, family=family, processed_intrinsics=processed, original_intrinsics=original,
        anchor_poses=tracks["camera_poses"][:2], sparse=tracks, tracks=tracks, baseline_m=.02,
    )
    assert tuple(stages) == STAGES
    assert len(audit["views"]) == len(previous_audit["views"]) == 4
    for view, saved in zip(batch.views, before.views, strict=True):
        for name in ("depth", "pointmap", "confidence", "valid_mask"):
            np.testing.assert_array_equal(getattr(view, name), getattr(saved, name))
    for derived in stages.values():
        for view, saved in zip(derived.views, before.views, strict=True):
            assert view.image_id == saved.image_id
            np.testing.assert_array_equal(view.confidence, saved.confidence)
            np.testing.assert_array_equal(view.valid_mask, saved.valid_mask)


@pytest.mark.parametrize("secondary", [False, True])
def test_new_comparison_inventory_same_mask_and_signed_residuals(secondary):
    pytest.importorskip("numpy")
    from printforge.datasets.tum_scenes import SCENE_IDS

    cases = _scenarios()
    result = exact_geometric_comparison(cases, secondary=secondary, experiment="track")
    assert len(result["cases"]) == 14
    assert len(result["contrasts"]) == 23
    macro = aggregate_geometric_scenes(
        {scene: result for scene in SCENE_IDS}, secondary=secondary, experiment="track",
    )
    assert len(macro["macro_cases"]) == 14
    assert len(macro["macro_contrasts"]) == 23
    treatment = "baseline_track_guarded_518_4v"
    cases[treatment][2 if secondary else 0]["mask"][0, 0] = False
    with pytest.raises(ValueError, match="source validity mask"):
        exact_geometric_comparison(cases, secondary=secondary, experiment="track")


def test_new_comparator_cannot_accept_partial_or_unnamed_studies():
    pytest.importorskip("numpy")
    cases = _scenarios()
    with pytest.raises(ValueError, match="unknown fixed"):
        exact_geometric_comparison(cases, experiment="choose-best")
    cases.pop("baseline_track_depth_candidate_518_4v")
    with pytest.raises(ValueError, match="complete fixed"):
        exact_geometric_comparison(cases, experiment="track")


def test_dense_outcome_annotation_keeps_every_decision_and_cannot_reselect():
    pytest.importorskip("numpy")
    cases = _scenarios()
    result = {
        "track_acceptance": {family: {"views": [
            {"decision": {"accepted": i % 2 == 0}, "status": "synthetic"} for i in range(4)
        ]} for family in FAMILIES},
        "comparison": {
            "anchors": exact_geometric_comparison(cases, experiment="track"),
            "unconditioned_views": exact_geometric_comparison(
                cases, secondary=True, experiment="track",
            ),
        },
    }
    before = deepcopy(result)
    rows = _dense_acceptance_outcomes(result)
    assert len(rows) == 8
    assert sum(row["accepted"] for row in rows) == 4
    assert all(not row["dense_values_used_to_choose_correction"] for row in rows)
    assert result == before


def test_track_bundle_keeps_unavailable_pose_observations_and_partition(tmp_path):
    np = pytest.importorskip("numpy")
    from test_track_acceptance import fixture

    _, tracks, _, _ = fixture()
    tracks["camera_poses"][3] = None
    bundles = _save_track_evidence(tmp_path, tracks)
    assert len(bundles) == 2
    with np.load(tmp_path / "track_geometry.npz", allow_pickle=False) as arrays:
        assert not arrays["view_3_pose_available"]
        assert "view_3_world_from_camera" not in arrays
        assert len(arrays["view_3_point_indices"]) == len(tracks["points_world"])
        np.testing.assert_array_equal(arrays["fit_mask"], tracks["fit_mask"])


def test_failed_track_execution_reports_failure_before_partial_quality_claim(tmp_path, monkeypatch):
    from printforge.evaluation import track_summary

    monkeypatch.setattr(track_summary, "version", lambda name: "wrong-runtime")
    report = summarize_tracks(tmp_path / "inputs", tmp_path / "out", tmp_path / "cache")
    assert not report["passed"]
    assert report["status"] == "failed_track_execution"
    assert "runtime differs" in report["failure"]["message"]
    assert "did not finish" in (tmp_path / "out/comparison.md").read_text()
