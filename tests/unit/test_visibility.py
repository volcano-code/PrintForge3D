import pytest

from printforge.foundation_models.contracts import CameraIntrinsics, ViewPrediction
from printforge.fusion import VoxelGrid, WeightedTSDF, integrate_visibility_aware_views
from printforge.reliability.visibility import (
    VisibilityClass,
    build_visibility_evidence,
    classify_visibility,
)

IDENTITY = (
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 1, 0),
    (0, 0, 0, 1),
)


def make_view(
    image_id,
    depth=2.0,
    *,
    pose=IDENTITY,
    confidence=None,
    valid_mask=None,
):
    return ViewPrediction(
        image_id=image_id,
        width=5,
        height=5,
        depth=tuple(tuple(depth for _ in range(5)) for _ in range(5)),
        confidence=confidence,
        valid_mask=valid_mask,
        intrinsics=CameraIntrinsics(10, 10, 2, 2, 5, 5),
        world_from_camera=pose,
    )


@pytest.mark.parametrize(
    ("projected", "observed", "expected"),
    [
        (2.0, 2.0, VisibilityClass.CONSISTENT),
        (2.0, 2.01, VisibilityClass.CONSISTENT),
        (2.0, 1.5, VisibilityClass.OCCLUDED),
        (2.0, 3.0, VisibilityClass.CONTRADICTED),
        (2.0, None, VisibilityClass.UNOBSERVED),
    ],
)
def test_visibility_classifier_separates_occlusion_from_contradiction(
    projected, observed, expected
):
    assert classify_visibility(
        projected,
        observed,
        absolute_tolerance=0.01,
        relative_tolerance=0.0,
    ) is expected


@pytest.mark.parametrize(
    ("projected", "observed"),
    [(0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0), (1.0, float("inf"))],
)
def test_visibility_classifier_rejects_invalid_depths(projected, observed):
    with pytest.raises(ValueError, match="finite and positive"):
        classify_visibility(projected, observed)


@pytest.mark.parametrize("tolerance", [-1.0, float("inf"), float("nan")])
def test_visibility_classifier_rejects_invalid_tolerances(tolerance):
    with pytest.raises(ValueError, match="finite and non-negative"):
        classify_visibility(1.0, 1.0, absolute_tolerance=tolerance)


def test_occlusion_does_not_reduce_confidence():
    reference = make_view("reference", 2.0)
    source = make_view("foreground", 1.0)
    evidence = build_visibility_evidence(reference, [source])
    assert evidence.counts[2][2] == (0, 1, 0, 0)
    assert evidence.confidence[2][2] == 1.0
    assert evidence.features[2][2][2] == 1.0


def test_visible_contradiction_reduces_confidence():
    reference = make_view("reference", 2.0)
    source = make_view("farther-surface", 3.0)
    evidence = build_visibility_evidence(reference, [source])
    assert evidence.counts[2][2] == (0, 0, 1, 0)
    assert evidence.confidence[2][2] == 0.0
    assert evidence.features[2][2][1] == 1.0


def test_unobserved_source_is_neutral_and_base_confidence_is_preserved():
    confidence = tuple(tuple(0.4 for _ in range(5)) for _ in range(5))
    reference = make_view("reference", 2.0, confidence=confidence)
    source = make_view("missing", 0.0)
    evidence = build_visibility_evidence(reference, [source])
    assert evidence.counts[2][2] == (0, 0, 0, 1)
    assert evidence.confidence[2][2] == pytest.approx(0.4)
    assert evidence.features[2][2][3] == 0.0


def test_mixed_evidence_excludes_occlusion_from_visible_agreement():
    reference = make_view("reference", 2.0)
    sources = [
        make_view("consistent", 2.0),
        make_view("occluder", 1.0),
        make_view("contradiction", 3.0),
        make_view("missing", 0.0),
    ]
    evidence = build_visibility_evidence(reference, sources)
    assert evidence.counts[2][2] == (1, 1, 1, 1)
    assert evidence.features[2][2][:4] == pytest.approx((0.5, 0.5, 0.25, 0.75))
    assert evidence.confidence[2][2] == pytest.approx(0.5)


def test_translated_camera_uses_camera_z_not_world_z():
    source_pose = (
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0.5),
        (0, 0, 0, 1),
    )
    reference = make_view("reference", 2.0)
    source = make_view("source", 1.5, pose=source_pose)
    evidence = build_visibility_evidence(reference, [source])
    assert evidence.counts[2][2] == (1, 0, 0, 0)
    assert evidence.confidence[2][2] == 1.0


def test_invalid_reference_pixels_remain_invalid():
    reference = make_view("reference", 0.0)
    evidence = build_visibility_evidence(reference, [make_view("source")])
    assert evidence.valid_mask[2][2] is False
    assert evidence.confidence[2][2] == 0.0
    assert evidence.counts[2][2] == (0, 0, 0, 1)


def test_self_and_duplicate_sources_are_rejected():
    reference = make_view("reference")
    with pytest.raises(ValueError, match="own sources"):
        build_visibility_evidence(reference, [reference])
    with pytest.raises(ValueError, match="unique"):
        build_visibility_evidence(reference, [make_view("source"), make_view("source")])


def test_visibility_aware_fusion_preserves_consistent_observations():
    views = (make_view("first", 2.0), make_view("second", 2.0))
    volume = WeightedTSDF(truncation=0.1, grid=VoxelGrid(0.1))
    report = integrate_visibility_aware_views(
        volume,
        views,
        voxel_bounds=((-2, -2, 19), (3, 3, 22)),
    )
    assert report.image_ids == ("first", "second")
    assert len(report.observation_counts) == 2
    assert all(count > 0 for count in report.observation_counts)
    assert report.evidence[0].counts[2][2] == (1, 0, 0, 0)
    assert len(volume) > 0


def test_visibility_aware_fusion_requires_grid_and_unique_views():
    with pytest.raises(ValueError, match="grid-bound"):
        integrate_visibility_aware_views(WeightedTSDF(), [make_view("one")])
    volume = WeightedTSDF(truncation=0.1, grid=VoxelGrid(0.1))
    with pytest.raises(ValueError, match="unique"):
        integrate_visibility_aware_views(volume, [make_view("one"), make_view("one")])
