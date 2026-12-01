from dataclasses import replace

import pytest

from printforge.foundation_models.contracts import CameraIntrinsics, DepthConvention, ViewPrediction
from printforge.reliability.features import build_features
from printforge.reliability.synthetic import make_scene, scene_examples, validate_scene_splits

IDENTITY = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))


def view(image_id, depth=2.0, pose=IDENTITY):
    return ViewPrediction(
        image_id,
        5,
        5,
        depth=tuple((depth,) * 5 for _ in range(5)),
        intrinsics=CameraIntrinsics(10, 10, 2, 2, 5, 5),
        world_from_camera=pose,
    )


def test_depth_reprojection_uses_relative_camera_translation():
    source = view(
        "source",
        depth=1.0,
        pose=(
            (1, 0, 0, 0),
            (0, 1, 0, 0),
            (0, 0, 1, 1),
            (0, 0, 0, 1),
        ),
    )
    features = build_features(view("reference"), [source])
    assert features.values[2][2] == (0.0, 0.0, 1.0, 1.0)
    assert features.valid_mask[2][2]


def test_depth_reprojection_handles_rotated_camera():
    source = view(
        "source",
        depth=1.0,
        pose=(
            (-1, 0, 0, 0),
            (0, 1, 0, 0),
            (0, 0, -1, 3),
            (0, 0, 0, 1),
        ),
    )
    assert build_features(view("reference"), [source]).values[2][2][:3] == (0.0, 0.0, 1.0)


def test_disagreement_and_missing_support_are_separate_features():
    reference = view("reference")
    disagreeing = build_features(reference, [view("source", depth=2.05)])
    assert disagreeing.values[2][2] == pytest.approx((0.5, 0.5, 1.0, 1.0))
    missing = build_features(reference, [view("source", depth=float("nan"))])
    assert missing.values[2][2] == (1.0, 1.0, 0.0, 1.0)
    invalid = build_features(view("reference", depth=0), [view("source")])
    assert invalid.values[2][2] == (1.0, 1.0, 0.0, 0.0)
    assert not invalid.valid_mask[2][2]


def test_reference_cannot_support_itself_and_ray_depth_is_rejected():
    reference = view("reference")
    with pytest.raises(ValueError, match="own sources"):
        build_features(reference, [reference])
    with pytest.raises(ValueError, match="camera-Z"):
        build_features(replace(reference, depth_convention=DepthConvention.ALONG_RAY), [])


def test_fixture_seed_and_scene_id_determine_geometry_and_noise():
    first = make_scene("one", seed=23)
    assert first == make_scene("one", seed=23)
    assert first.plane != make_scene("two", seed=23).plane
    assert first.plane != make_scene("one", seed=24).plane
    valid_labels = [
        label
        for index, prediction in enumerate(first.views)
        for v, row in enumerate(first.labels[index])
        for u, label in enumerate(row)
        if prediction.valid_mask[v][u]
    ]
    assert set(valid_labels) == {0.0, 1.0}


def test_features_do_not_read_ground_truth_labels():
    scene = make_scene("no-label-leak")
    changed_labels = tuple(
        tuple(tuple(1 - value for value in row) for row in image) for image in scene.labels
    )
    original = scene_examples(scene)
    changed = scene_examples(replace(scene, labels=changed_labels))
    assert tuple(item.features for item in original) == tuple(item.features for item in changed)
    assert original[0].labels != changed[0].labels


def test_scene_split_validation_rejects_leakage():
    validate_scene_splits(("train-a", "train-b"), ("validation-a",))
    with pytest.raises(ValueError, match="disjoint"):
        validate_scene_splits(("a", "b"), ("b", "c"))
    with pytest.raises(ValueError, match="unique"):
        validate_scene_splits(("a", "a"), ("b",))
