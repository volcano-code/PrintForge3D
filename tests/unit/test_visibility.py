import pytest

from printforge.foundation_models.contracts import CameraIntrinsics, ViewPrediction
from printforge.fusion import VoxelGrid, WeightedTSDF, integrate_visibility_aware_views
from printforge.fusion.depth_integration import integrate_depth_frame
from printforge.fusion.weighted_tsdf import TSDFObservation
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


@pytest.mark.parametrize("depth", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_invalid_numeric_depth_is_unknown_and_never_free_space(depth):
    invalid = make_view("invalid", depth)
    valid = make_view("valid", 2.0)
    source_evidence = build_visibility_evidence(valid, [invalid])
    assert source_evidence.counts[2][2] == (0, 0, 0, 1)
    assert source_evidence.confidence[2][2] == 1.0
    reference_evidence = build_visibility_evidence(invalid, [valid])
    assert reference_evidence.valid_mask[2][2] is False
    assert reference_evidence.confidence[2][2] == 0.0


def test_rotated_source_camera_projects_world_point_to_its_own_z():
    # The reference centre is world (0, 0, 2). This source looks along +world X
    # from (-2, 0, 2), placing that point at source-camera (0, 0, 2).
    source_pose = ((0, 0, 1, -2), (0, 1, 0, 0), (-1, 0, 0, 2), (0, 0, 0, 1))
    evidence = build_visibility_evidence(
        make_view("reference"), [make_view("rotated", pose=source_pose)]
    )
    assert evidence.counts[2][2] == (1, 0, 0, 0)


@pytest.mark.parametrize(
    "source_pose",
    [
        ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 3), (0, 0, 0, 1)),
        ((1, 0, 0, 3), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
    ],
    ids=["behind-camera", "outside-image"],
)
def test_geometrically_unobserved_source_does_not_suppress_reference(source_pose):
    evidence = build_visibility_evidence(
        make_view("reference"), [make_view("source", pose=source_pose)]
    )
    assert evidence.counts[2][2] == (0, 0, 0, 1)
    assert evidence.confidence[2][2] == 1.0


@pytest.mark.parametrize("observed, expected", [
    (2.0, VisibilityClass.CONSISTENT),
    (2.0 + 1e-14, VisibilityClass.CONTRADICTED),
    (2.0 - 1e-14, VisibilityClass.OCCLUDED),
])
def test_zero_tolerance_means_exact_depth_agreement(observed, expected):
    assert classify_visibility(
        2.0, observed, absolute_tolerance=0.0, relative_tolerance=0.0
    ) is expected


def test_source_confidence_is_not_a_visibility_mask():
    zero_confidence = tuple((0.0,) * 5 for _ in range(5))
    source = make_view("source", 3.0, confidence=zero_confidence)
    evidence = build_visibility_evidence(make_view("reference"), [source])
    assert evidence.counts[2][2] == (0, 0, 1, 0)
    assert evidence.confidence[2][2] == 0.0
    excluded = make_view(
        "excluded", 3.0, confidence=zero_confidence,
        valid_mask=tuple((False,) * 5 for _ in range(5)),
    )
    evidence = build_visibility_evidence(make_view("reference"), [excluded])
    assert evidence.counts[2][2] == (0, 0, 0, 1)
    assert evidence.confidence[2][2] == 1.0


def test_two_view_false_far_ambiguity_can_suppress_the_correct_nearer_depth():
    # Ground truth is used only to name this negative control; inference sees
    # equally credible observations and cannot distinguish the two explanations.
    true_near = make_view("true-near", 2.0)
    false_far = make_view("false-far", 2.2)
    near_evidence = build_visibility_evidence(true_near, [false_far])
    far_evidence = build_visibility_evidence(false_far, [true_near])
    assert near_evidence.counts[2][2] == (0, 0, 1, 0)
    assert near_evidence.confidence[2][2] == 0.0
    assert far_evidence.counts[2][2] == (0, 1, 0, 0)
    assert far_evidence.confidence[2][2] == 1.0


@pytest.mark.parametrize("confidence", [-1.0, 2.0, float("nan"), float("inf")])
def test_invalid_reference_confidence_is_rejected_even_for_missing_depth(confidence):
    reference = make_view(
        "reference", 0.0, confidence=tuple((confidence,) * 5 for _ in range(5))
    )
    with pytest.raises(ValueError, match="base confidence"):
        build_visibility_evidence(reference, [])


def _one_pixel_view(image_id, depth, *, fx=1.0, cx=0.0):
    return ViewPrediction(
        image_id=image_id, width=1, height=1, depth=((depth,),),
        intrinsics=CameraIntrinsics(fx, 1.0, cx, 0.0, 1, 1),
        world_from_camera=IDENTITY,
    )


def test_finite_relative_tolerance_overflow_keeps_finite_normalized_residual():
    evidence = build_visibility_evidence(
        _one_pixel_view("reference", 5e307), [_one_pixel_view("source", 1e308)],
        absolute_tolerance=0.0, relative_tolerance=10.0,
    )
    assert evidence.counts[0][0] == (1, 0, 0, 0)
    assert evidence.features[0][0][4] == pytest.approx(0.05)


def test_unprojection_divides_before_multiplying_large_finite_depth():
    evidence = build_visibility_evidence(
        _one_pixel_view("reference", 1e308, fx=10.0, cx=-2.0),
        [_one_pixel_view("source", 1e308)],
    )
    assert evidence.counts[0][0] == (1, 0, 0, 0)


def test_projection_divides_before_multiplying_large_finite_coordinate():
    reference = _one_pixel_view("reference", 1e308, cx=-1.0)
    source = ViewPrediction(
        image_id="source", width=5, height=1, depth=((1e308,) * 5,),
        intrinsics=CameraIntrinsics(2.0, 1.0, 2.0, 0.0, 5, 1),
        world_from_camera=IDENTITY,
    )
    evidence = build_visibility_evidence(reference, [source])
    assert evidence.counts[0][0] == (1, 0, 0, 0)


def test_late_invalid_confidence_rolls_back_preexisting_volume():
    grid = VoxelGrid(0.1)
    volume = WeightedTSDF(truncation=0.1, max_weight=3.0, grid=grid)
    volume.integrate([TSDFObservation((0, 0, 19), 0.075, 2.0)])
    before = volume.items()
    invalid_confidence = tuple((float("nan"),) * 5 for _ in range(5))
    views = (
        make_view("first"),
        make_view("later", confidence=invalid_confidence),
    )
    with pytest.raises(ValueError, match="base confidence"):
        integrate_visibility_aware_views(
            volume, views, voxel_bounds=((-2, -2, 19), (3, 3, 22))
        )
    assert volume.items() == before
    assert volume.grid is grid
    assert (volume.truncation, volume.max_weight) == (0.1, 3.0)


def test_late_automatic_work_limit_failure_rolls_back_earlier_frame():
    grid = VoxelGrid(0.1)
    volume = WeightedTSDF(truncation=0.1, grid=grid)
    volume.integrate([TSDFObservation((0, 0, 19), 0.075, 2.0)])
    before = volume.items()
    far_pose = ((1, 0, 0, 100), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
    first = make_view("first", 2.0)
    later = make_view("later", 10.0, pose=far_pose)
    # The two cameras cannot observe each other's surfaces, retaining unit
    # confidence. The first ROI fits the cap; the much wider later ROI does not.
    control = WeightedTSDF(truncation=0.1, grid=grid)
    assert integrate_visibility_aware_views(
        control, [first], max_voxels=1000
    ).observation_counts[0] > 0
    with pytest.raises(ValueError, match="max_voxels"):
        integrate_visibility_aware_views(volume, [first, later], max_voxels=1000)
    assert volume.items() == before
    assert volume.grid is grid


def test_transactional_visibility_matches_sequential_integration_after_weight_saturation():
    grid = VoxelGrid(0.1)
    staged = WeightedTSDF(truncation=0.2, max_weight=1.0, grid=grid)
    sequential = WeightedTSDF(truncation=0.2, max_weight=1.0, grid=grid)
    initial = [TSDFObservation((0, 0, 19), -0.1, 1.0)]
    staged.integrate(initial)
    sequential.integrate(initial)
    views = tuple(make_view(str(index), depth) for index, depth in enumerate((2.0, 2.02, 1.99)))
    bounds = ((-2, -2, 18), (3, 3, 22))
    report = integrate_visibility_aware_views(
        staged, views, voxel_bounds=bounds, absolute_tolerance=0.1,
    )
    for view, evidence in zip(views, report.evidence, strict=True):
        integrate_depth_frame(
            sequential, view.depth, view.intrinsics, view.world_from_camera,
            confidence=evidence.confidence, voxel_bounds=bounds,
        )
    assert staged.items() == sequential.items()
