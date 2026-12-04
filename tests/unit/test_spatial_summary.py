"""Acceptance, source domains and external/regression aggregation boundaries."""
from copy import deepcopy

import pytest

from printforge.evaluation.geometric_comparison import exact_geometric_comparison
from printforge.evaluation.spatial_protocol import (
    FAMILIES,
    SCENE_GROUPS,
    SCENE_IDS,
    STAGES,
    spatial_scenarios,
)
from printforge.evaluation.spatial_summary import (
    _aggregate_scenes,
    _dense_acceptance_outcomes,
    _spatial_ladder,
    summarize_spatial,
)


def scenarios():
    from test_geometric_comparison import _view

    return {spec["scenario_id"]: [_view(i) for i in range(4)] for spec in spatial_scenarios()}


@pytest.mark.parametrize("family", FAMILIES)
def test_spatial_ladder_is_a_conservative_selection_of_identical_candidates(family):
    np = pytest.importorskip("numpy")
    from test_track_acceptance import fixture

    batch, tracks, original, processed = fixture()
    before = deepcopy(batch)
    stages, _, old, new = _spatial_ladder(
        batch, family=family, processed_intrinsics=processed, original_intrinsics=original,
        anchor_poses=tracks["camera_poses"][:2], sparse=tracks, tracks=tracks, baseline_m=.02,
    )
    assert tuple(stages) == STAGES
    for i, item in enumerate(new["views"]):
        accepted = item["decision"]["accepted"]
        assert not accepted or old["views"][i]["decision"]["accepted"]
        expected = stages["track_depth_candidate" if accepted else "hard_pair"].views[i]
        actual = stages["track_spatial_guarded"].views[i]
        for key in ("depth", "pointmap", "confidence", "valid_mask", "world_from_camera"):
            np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
    for view, saved in zip(batch.views, before.views, strict=True):
        np.testing.assert_array_equal(view.depth, saved.depth)
        np.testing.assert_array_equal(view.pointmap, saved.pointmap)


@pytest.mark.parametrize("secondary", [False, True])
def test_groups_preserve_complete_scene_inventory_and_source_pixel_domains(secondary):
    pytest.importorskip("numpy")
    cases = scenarios()
    result = exact_geometric_comparison(cases, secondary=secondary, experiment="spatial")
    assert len(result["cases"]) == 10
    assert len(result["contrasts"]) == 17
    domain = "unconditioned_views" if secondary else "anchors"
    for group, names in {"all": SCENE_IDS, **SCENE_GROUPS}.items():
        macro = _aggregate_scenes({scene: result for scene in names}, domain, group)
        assert macro["scene_count"] == len(names)
        assert len(macro["macro_cases"]) == 10
        assert len(macro["macro_contrasts"]) == 17
        with pytest.raises(ValueError, match="entire frozen scene group"):
            _aggregate_scenes({scene: result for scene in names[1:]}, domain, group)
    treatment = "baseline_track_spatial_guarded_518_4v"
    cases[treatment][2 if secondary else 0]["mask"][0, 0] = False
    with pytest.raises(ValueError, match="source validity mask"):
        exact_geometric_comparison(cases, secondary=secondary, experiment="spatial")


def test_dense_outcomes_never_rescue_legacy_rejections():
    pytest.importorskip("numpy")
    cases = scenarios()
    record = {
        "track_acceptance": {family: {"views": [
            {"decision": {"accepted": i < 3}} for i in range(4)
        ]} for family in FAMILIES},
        "spatial_acceptance": {family: {"views": [
            {"decision": {"accepted": i == 0}, "status": "synthetic"} for i in range(4)
        ]} for family in FAMILIES},
        "comparison": {
            "anchors": exact_geometric_comparison(cases, experiment="spatial"),
            "unconditioned_views": exact_geometric_comparison(
                cases, secondary=True, experiment="spatial",
            ),
        },
    }
    before = deepcopy(record)
    rows = _dense_acceptance_outcomes(record)
    assert len(rows) == 8
    assert sum(row["accepted"] for row in rows) == 2
    assert all(not row["dense_values_used_to_choose_correction"] for row in rows)
    assert record == before
    record["spatial_acceptance"]["baseline"]["views"][3]["decision"]["accepted"] = True
    with pytest.raises(ValueError, match="revived"):
        _dense_acceptance_outcomes(record)


def test_incomplete_spatial_run_does_not_claim_quality(tmp_path, monkeypatch):
    from printforge.evaluation import spatial_summary

    monkeypatch.setattr(spatial_summary, "version", lambda name: "wrong-runtime")
    result = summarize_spatial(tmp_path / "input", tmp_path / "out", tmp_path / "cache")
    assert not result["passed"]
    assert result["status"] == "failed_spatial_execution"
    assert "runtime differs" in result["failure"]["message"]
    assert "did not finish" in (tmp_path / "out/comparison.md").read_text()
