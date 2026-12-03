"""Negative controls and integration invariants for positive-support fusion."""
import math
from dataclasses import replace

import pytest

from printforge.foundation_models.contracts import CameraIntrinsics, ViewPrediction
from printforge.fusion import (
    TSDFObservation,
    VoxelGrid,
    WeightedTSDF,
    integrate_consensus_views,
    integrate_depth_frame,
)
from printforge.reliability import (
    ConsensusPolicy,
    build_consensus_evidence,
    build_visibility_evidence,
)

IDENTITY = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
BOUNDS = ((-2, -2, 16), (3, 3, 25))


def view(name, depth=2.0, *, confidence=1.0, valid=True):
    return ViewPrediction(
        image_id=name, width=5, height=5,
        depth=tuple((depth,) * 5 for _ in range(5)),
        confidence=tuple((confidence,) * 5 for _ in range(5)),
        valid_mask=tuple((valid,) * 5 for _ in range(5)),
        intrinsics=CameraIntrinsics(10, 10, 2, 2, 5, 5), world_from_camera=IDENTITY,
    )


def test_disagreeing_pair_no_longer_automatically_prefers_farther_depth():
    nearer, farther = view("near", 2.0), view("far", 2.2)
    legacy_near = build_visibility_evidence(nearer, [farther])
    legacy_far = build_visibility_evidence(farther, [nearer])
    assert legacy_near.confidence[2][2] == 0
    assert legacy_far.confidence[2][2] == 1
    near = build_consensus_evidence(nearer, [farther])
    far = build_consensus_evidence(farther, [nearer])
    assert near.confidence[2][2] == far.confidence[2][2] == pytest.approx(0.55)
    assert near.counts[2][2] == (0, 0, 1, 0)
    assert far.counts[2][2] == (0, 1, 0, 0)


@pytest.mark.parametrize("outlier_depth", [1.8, 2.2])
def test_positive_agreement_prefers_majority_for_either_depth_error_direction(outlier_depth):
    views = (view("a"), view("b"), view("c"), view("outlier", outlier_depth))
    evidences = [build_consensus_evidence(ref, [src for src in views if src is not ref])
                 for ref in views]
    clean_weights = [item.confidence[2][2] for item in evidences[:3]]
    assert clean_weights == pytest.approx([0.775] * 3)
    assert evidences[-1].confidence[2][2] == pytest.approx(0.325)
    assert min(clean_weights) > evidences[-1].confidence[2][2] > 0


def test_occlusion_keeps_its_label_but_requires_positive_support_for_full_weight():
    reference, occluder = view("behind"), view("occluder", 1.0)
    consensus = build_consensus_evidence(reference, [occluder])
    legacy = build_visibility_evidence(reference, [occluder])
    assert consensus.counts == legacy.counts
    assert consensus.features == legacy.features
    assert consensus.valid_mask == legacy.valid_mask
    assert consensus.counts[2][2] == (0, 1, 0, 0)
    assert 0 < consensus.confidence[2][2] < legacy.confidence[2][2]


@pytest.mark.parametrize("sources", [(), (view("missing", 0.0),),
                                     (view("masked", valid=False),)])
def test_missing_support_is_neutral(sources):
    reference = view("reference", confidence=0.4)
    evidence = build_consensus_evidence(reference, sources)
    assert evidence.confidence[2][2] == 0.4


def test_consistent_sources_preserve_base_confidence_exactly():
    reference = view("reference", confidence=0.4)
    evidence = build_consensus_evidence(reference, [view("a"), view("b")])
    assert evidence.confidence == reference.confidence


@pytest.mark.parametrize("reference", [view("zero", 0.0), view("negative", -1.0),
                                       view("nan", math.nan), view("infinite", math.inf),
                                       view("masked", valid=False),
                                       view("zero-weight", confidence=0.0)])
def test_invalid_or_zero_weight_reference_does_not_gain_support(reference):
    evidence = build_consensus_evidence(reference, [view("source")])
    assert all(weight == 0 for row in evidence.confidence for weight in row)


def test_positive_subnormal_confidence_does_not_underflow_to_deleted_support():
    minimum = math.ulp(0.0)
    evidence = build_consensus_evidence(
        view("reference", confidence=minimum), [view("far", 3.0)],
        support_prior=minimum, confidence_floor=minimum,
    )
    assert evidence.confidence[2][2] == minimum


@pytest.mark.parametrize("options", [
    {"support_prior": 0}, {"support_prior": -1}, {"support_prior": math.nan},
    {"support_prior": math.inf}, {"support_prior": True}, {"support_prior": "bad"},
    {"confidence_floor": 0}, {"confidence_floor": -1}, {"confidence_floor": 1.1},
    {"confidence_floor": math.nan}, {"confidence_floor": math.inf},
    {"confidence_floor": True},
])
def test_invalid_policy_rejected_without_mutating_existing_volume(options):
    volume = WeightedTSDF(0.3, grid=VoxelGrid(0.1))
    volume.integrate([TSDFObservation((0, 0, 19), 0.05, 2.0)])
    before = volume.items()
    with pytest.raises(ValueError):
        ConsensusPolicy(**options)
    with pytest.raises(ValueError):
        integrate_consensus_views(volume, [view("one")], **options)
    assert volume.items() == before


def test_consensus_preserves_raw_voxel_support_and_observation_counts():
    views = (view("first", 1.8), view("second", 2.2))
    uniform = WeightedTSDF(0.3, grid=VoxelGrid(0.1))
    expected_counts = tuple(integrate_depth_frame(
        uniform, image.depth, image.intrinsics, image.world_from_camera,
        confidence=image.confidence, valid_mask=image.valid_mask, voxel_bounds=BOUNDS,
    ) for image in views)
    consensus = WeightedTSDF(0.3, grid=VoxelGrid(0.1))
    report = integrate_consensus_views(consensus, views, voxel_bounds=BOUNDS)
    assert report.observation_counts == expected_counts
    assert tuple(index for index, _ in consensus.items()) == tuple(
        index for index, _ in uniform.items()
    )
    assert len(consensus) > 0
    assert all(value.weight > 0 for _, value in consensus.items())
    assert report.support_prior == 1.0 and report.confidence_floor == 0.1
    assert report.policy_version == "positive-support-v1"


def test_floor_one_matches_uniform_fusion_including_saturated_existing_volume():
    views = (view("first", 1.9, confidence=0.4), view("second", 2.0), view("third", 2.1))
    uniform = WeightedTSDF(0.3, max_weight=1.5, grid=VoxelGrid(0.1))
    consensus = WeightedTSDF(0.3, max_weight=1.5, grid=VoxelGrid(0.1))
    for volume in (uniform, consensus):
        volume.integrate([TSDFObservation((0, 0, 19), -0.15, 1.5)])
    for image in views:
        integrate_depth_frame(
            uniform, image.depth, image.intrinsics, image.world_from_camera,
            confidence=image.confidence, valid_mask=image.valid_mask, voxel_bounds=BOUNDS,
        )
    integrate_consensus_views(consensus, views, confidence_floor=1.0, voxel_bounds=BOUNDS)
    assert consensus.items() == uniform.items()


def test_fusion_uses_consensus_weights_not_legacy_zero_weight_map():
    volume = WeightedTSDF(0.5, grid=VoxelGrid(0.1))
    views = (view("near", 2.0), view("far", 2.2))
    report = integrate_consensus_views(volume, views, voxel_bounds=BOUNDS)
    result = volume.get((0, 0, 20))  # z=2.05, distances=-.05 and+.15
    assert result is not None
    assert result.signed_distance == pytest.approx(0.05)
    assert result.weight == pytest.approx(1.1)
    assert all(item.confidence[2][2] > 0 for item in report.evidence)


def test_late_confidence_error_rolls_back_whole_call():
    volume = WeightedTSDF(0.3, grid=VoxelGrid(0.1))
    volume.integrate([TSDFObservation((0, 0, 19), -0.1, 2.0)])
    before = volume.items()
    with pytest.raises(ValueError, match="base confidence"):
        integrate_consensus_views(
            volume, [view("valid"), view("late-invalid", confidence=math.nan)],
            voxel_bounds=BOUNDS,
        )
    assert volume.items() == before


def test_late_work_limit_error_rolls_back_whole_call():
    volume = WeightedTSDF(0.3, grid=VoxelGrid(0.1))
    volume.integrate([TSDFObservation((0, 0, 19), -0.1, 2.0)])
    before = volume.items()
    with pytest.raises(ValueError, match="max_voxels"):
        integrate_consensus_views(
            volume, [view("near", 2.0), view("far", 50.0)], max_voxels=5000,
        )
    assert volume.items() == before


def test_fusion_contract_rejects_unbound_empty_duplicate_and_missing_camera():
    with pytest.raises(ValueError, match="grid-bound"):
        integrate_consensus_views(WeightedTSDF(), [view("one")])
    volume = WeightedTSDF(0.3, grid=VoxelGrid(0.1))
    with pytest.raises(ValueError, match="at least one"):
        integrate_consensus_views(volume, [])
    with pytest.raises(ValueError, match="unique"):
        integrate_consensus_views(volume, [view("same"), view("same")])
    with pytest.raises(ValueError, match="intrinsics"):
        integrate_consensus_views(volume, [replace(view("one"), intrinsics=None)])
    assert len(volume) == 0
