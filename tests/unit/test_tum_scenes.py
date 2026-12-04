"""Scene isolation and metadata-only selection boundaries, without downloads."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from printforge.datasets import tum_rgbd as legacy
from printforge.datasets import tum_scenes as scenes


def _pose_records(times):
    return tuple((str(t), "0", "0", "0", "0", "0", "0", "1") for t in times)


def _image_records(times, kind):
    return tuple((str(t), f"{kind}/{t}.png") for t in times)


def test_cabinet_manifest_is_unchanged_and_all_manifests_are_independent():
    assert scenes.scene_manifest("cabinet") == legacy.tum_manifest()
    for scene_id in scenes.SCENE_IDS:
        original = scenes.scene_manifest(scene_id)
        original["frames"][0]["rgb_index"] = -1
        assert scenes.scene_manifest(scene_id)["frames"][0]["rgb_index"] == 60
    assert scenes.scene_manifest("cabinet")["archive"]["sha256"] == (
        "2689527652c3443b373c2c016125210baba32192566cce76a1d5f04f7c0ba1d4"
    )


@pytest.mark.parametrize("scene_id", ["../cabinet", "", "unknown", None, 1, ["cabinet"]])
def test_unknown_scene_is_rejected_before_network_or_cache_creation(
    tmp_path, monkeypatch, scene_id,
):
    def unexpected(*args, **kwargs):
        pytest.fail("unknown scene must not attempt a download")
    monkeypatch.setattr(legacy, "_download_archive", unexpected)
    for call in (
        lambda: scenes.scene_manifest(scene_id),
        lambda: scenes.prepare_scene_fixture(tmp_path / "cache", scene_id),
        lambda: scenes.load_scene_batch(tmp_path / "cache", scene_id),
    ):
        with pytest.raises(ValueError, match="scene_id"):
            call()
    assert not (tmp_path / "cache").exists()


def test_new_scene_selections_record_the_real_timestamp_rejection():
    structure = scenes.scene_manifest("structure_texture_far")
    plane = scenes.scene_manifest("nostructure_texture_far")
    assert [frame["rgb_index"] for frame in structure["frames"]] == [60, 120, 180, 241]
    assert [frame["rgb_index"] for frame in plane["frames"]] == [60, 120, 180, 240]
    assert structure["selection_rejections"] == [{
        "target_rgb_index": 240, "rgb_index": 240,
        "reason": "rgb_depth_delta_exceeds_0.02_seconds",
        "absolute_rgb_depth_delta_seconds": 0.02499103546142578,
    }]
    assert plane["selection_rejections"] == []
    for manifest in (structure, plane):
        assert manifest["selection_targets"] == [60, 120, 180, 240]
        assert manifest["selection_max_forward_rows"] == 5
        assert len(manifest["members"]) == 11
        assert all(frame["absolute_rgb_depth_delta_seconds"] <= 0.02
                   for frame in manifest["frames"])
        assert manifest["camera"] == legacy.tum_manifest()["camera"]


def test_first_valid_forward_row_is_selected_and_bad_timestamp_is_recorded():
    frames, rejected = scenes._select_metadata_frames(
        _image_records((0.0, 0.05, 0.1), "rgb"),
        _image_records((0.05, 0.1), "depth"), _pose_records((0.05, 0.1)), targets=(0,),
    )
    assert [frame["rgb_index"] for frame in frames] == [1]
    assert rejected == [{
        "target_rgb_index": 0, "rgb_index": 0,
        "reason": "rgb_depth_delta_exceeds_0.02_seconds",
        "absolute_rgb_depth_delta_seconds": 0.05,
    }]


def test_pose_gap_rejects_a_candidate_even_with_exact_rgb_depth_timestamps():
    frames, rejected = scenes._select_metadata_frames(
        _image_records((0.025, 0.1), "rgb"), _image_records((0.025, 0.1), "depth"),
        _pose_records((0.0, 0.1)), targets=(0,),
    )
    assert frames[0]["rgb_index"] == 1
    assert rejected[0]["reason"] == "pose association bracket exceeds maximum timestamp gap"


def test_pose_extrapolation_is_not_allowed_to_rescue_a_frame():
    frames, rejected = scenes._select_metadata_frames(
        _image_records((0.0, 0.1), "rgb"), _image_records((0.0, 0.1), "depth"),
        _pose_records((0.1, 0.15)), targets=(0,),
    )
    assert frames[0]["rgb_index"] == 1
    assert "cannot extrapolate" in rejected[0]["reason"]


def test_forward_search_allows_exactly_five_rows_but_not_six():
    rgb = _image_records(range(7), "rgb")
    frames, rejected = scenes._select_metadata_frames(
        rgb, _image_records((5,), "depth"), _pose_records((5,)), targets=(0,),
    )
    assert frames[0]["rgb_index"] == 5
    assert len(rejected) == 5
    with pytest.raises(ValueError, match="within five rows"):
        scenes._select_metadata_frames(
            rgb, _image_records((6,), "depth"), _pose_records((6,)), targets=(0,),
        )


def test_end_of_sequence_does_not_wrap_or_select_an_earlier_frame():
    with pytest.raises(ValueError, match="within five rows"):
        scenes._select_metadata_frames(
            _image_records((0,), "rgb"), _image_records((0,), "depth"),
            _pose_records((0,)), targets=(1,),
        )


def test_equal_depth_distances_choose_the_earlier_metadata_record():
    frames, _ = scenes._select_metadata_frames(
        _image_records((1.0,), "rgb"), _image_records((0.99, 1.01), "depth"),
        _pose_records((0.99, 1.01)), targets=(0,),
    )
    assert frames[0]["depth_timestamp"] == "0.99"


@pytest.mark.parametrize("indices", [(), (0, 0), (4,), (True,), (1.5,)])
def test_invalid_indices_fail_before_preparing_a_scene(tmp_path, monkeypatch, indices):
    monkeypatch.setattr(scenes, "prepare_scene_fixture", lambda *_a, **_k: pytest.fail("prepared"))
    with pytest.raises(ValueError, match="frame_indices"):
        scenes.load_scene_batch(tmp_path, "structure_texture_far", frame_indices=indices)


def test_scene_loading_defaults_to_offline_full_resolution(tmp_path, monkeypatch):
    calls = []
    sentinel = object()

    def prepare(cache, scene_id, *, download):
        calls.append((Path(cache), scene_id, download))
        return sentinel

    monkeypatch.setattr(scenes, "prepare_scene_fixture", prepare)
    monkeypatch.setattr(scenes, "_verify_metadata_selection", lambda fixture: None)
    monkeypatch.setattr(scenes, "_load_fixture_batch", lambda fixture, **kwargs: (fixture, kwargs))
    fixture, arguments = scenes.load_scene_batch(tmp_path, "structure_texture_far")
    assert calls == [(tmp_path, "structure_texture_far", False)]
    assert fixture is sentinel
    assert arguments == {"indices": (0, 1, 2, 3), "stride": 1}


def test_two_scene_caches_cannot_cross_contaminate(tmp_path, monkeypatch):
    manifests = {}
    for scene_id in scenes.SCENE_IDS[1:]:
        manifest = scenes.scene_manifest(scene_id)
        root = tmp_path / f"tum-{scene_id.replace('_', '-')}-v1"
        root.mkdir()
        payload = scene_id.encode()
        (root / "marker").write_bytes(payload)
        manifest["members"] = {"marker": {
            "size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
        }}
        manifests[scene_id] = manifest
    monkeypatch.setattr(scenes, "scene_manifest", manifests.__getitem__)
    first = scenes.prepare_scene_fixture(tmp_path, scenes.SCENE_IDS[1], download=False)
    second = scenes.prepare_scene_fixture(tmp_path, scenes.SCENE_IDS[2], download=False)
    assert first.root != second.root
    assert (first.root / "marker").read_bytes() != (second.root / "marker").read_bytes()
    (first.root / "marker").write_bytes((second.root / "marker").read_bytes())
    with pytest.raises(ValueError, match="size mismatch"):
        scenes.prepare_scene_fixture(tmp_path, scenes.SCENE_IDS[1], download=False)
    scenes.prepare_scene_fixture(tmp_path, scenes.SCENE_IDS[2], download=False)


def test_preparation_hashes_members_without_decoding_sensor_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(scenes, "_verify_metadata_selection",
                        lambda *_a: pytest.fail("decoded pose"))
    manifest = scenes.scene_manifest("structure_texture_far")
    manifest["members"] = {"rgb.txt": {
        "size_bytes": 3, "sha256": hashlib.sha256(b"raw").hexdigest(),
    }}
    monkeypatch.setattr(scenes, "scene_manifest", lambda _: manifest)
    root = tmp_path / "tum-structure-texture-far-v1"
    root.mkdir()
    (root / "rgb.txt").write_bytes(b"raw")
    fixture = scenes.prepare_scene_fixture(tmp_path, "structure_texture_far", download=False)
    assert fixture.root == root


@pytest.fixture
def metadata_fixture(tmp_path):
    rgb = _image_records((i / 1000 for i in range(250)), "rgb")
    depth = _image_records((i / 1000 for i in range(250)), "depth")
    poses = _pose_records(i / 1000 for i in range(250))
    for name, rows in (("rgb.txt", rgb), ("depth.txt", depth), ("groundtruth.txt", poses)):
        (tmp_path / name).write_text("\n".join(" ".join(row) for row in rows))
    frames, rejected = scenes._select_metadata_frames(rgb, depth, poses)
    manifest = {
        "selection_targets": [60, 120, 180, 240], "selection_max_forward_rows": 5,
        "frames": frames, "selection_rejections": rejected,
    }
    return legacy.PublicRGBDFixture(tmp_path, (), (), manifest)


def test_replayed_selection_must_choose_first_valid_row(metadata_fixture):
    scenes._verify_metadata_selection(metadata_fixture)
    last = metadata_fixture.manifest["frames"][-1]
    last.update(rgb_index=241, rgb_timestamp="0.241", depth_timestamp="0.241",
                rgb_path="rgb/0.241.png", depth_path="depth/0.241.png")
    with pytest.raises(ValueError, match="fixed metadata-only rule"):
        scenes._verify_metadata_selection(metadata_fixture)


def test_replayed_rejections_cannot_be_added_or_omitted(metadata_fixture):
    metadata_fixture.manifest["selection_rejections"] = [{"rgb_index": 240}]
    with pytest.raises(ValueError, match="fixed metadata-only rule"):
        scenes._verify_metadata_selection(metadata_fixture)


def test_search_window_cannot_expand_after_manifest_selection(metadata_fixture):
    metadata_fixture.manifest["selection_max_forward_rows"] = 6
    with pytest.raises(ValueError, match="fixed protocol"):
        scenes._verify_metadata_selection(metadata_fixture)
