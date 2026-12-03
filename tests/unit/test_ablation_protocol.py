from collections import Counter

import pytest

from printforge.evaluation.ablation_protocol import (
    ablation_case,
    ablation_protocol,
    factorial_contrasts,
    protocol_sha256,
)

CASE_IDS = {
    "rgb_224_2v", "rgb_224_4v", "known_k_224_2v", "known_k_224_4v",
    "rgb_518_2v", "rgb_518_4v", "known_k_518_2v", "known_k_518_4v",
}


def test_fixed_factorial_has_all_eight_conditions_and_same_anchor_frames():
    protocol = ablation_protocol()
    cases = protocol["cases"]
    assert len(cases) == 8
    assert {case["case_id"] for case in cases} == CASE_IDS
    assert protocol["anchor_frame_indices"] == [0, 1]
    assert protocol["comparison"]["scale_or_offset_alignment"] == "none"
    assert protocol["comparison"]["quality_threshold"] is None
    for case in cases:
        assert case["frame_indices"] in ([0, 1], [0, 1, 2, 3])
        assert case["frame_indices"][:2] == protocol["anchor_frame_indices"]
        if case["resolution_label"] == 224:
            assert case["resize_mode"] == "fixed_size"
            assert case["size_wh"] == case["expected_output_wh"] == [224, 168]
        else:
            assert case["resolution_label"] == 518
            assert case["resize_mode"] == "fixed_mapping"
            assert case["size_wh"] is None
            assert case["expected_output_wh"] == [518, 392]
        assert case["input_modalities"] == (
            ["rgb", "intrinsics"] if case["known_intrinsics"] else ["rgb"]
        )


def test_protocol_and_case_nested_copies_do_not_change_fixed_hash():
    before = protocol_sha256()
    assert len(before) == 64
    assert all(character in "0123456789abcdef" for character in before)
    protocol = ablation_protocol()
    protocol["cases"][0]["frame_indices"].append(100)
    protocol["comparison"]["scale_or_offset_alignment"] = "fit"
    protocol["fusion"]["voxel_size_m"] = 999
    case = ablation_case("known_k_224_2v")
    case["input_modalities"].append("sensor_depth")
    case["expected_output_wh"][0] = 1
    assert ablation_case("known_k_224_2v")["input_modalities"] == ["rgb", "intrinsics"]
    assert ablation_case("known_k_224_2v")["expected_output_wh"] == [224, 168]
    assert ablation_protocol()["comparison"]["scale_or_offset_alignment"] == "none"
    assert protocol_sha256() == before


@pytest.mark.parametrize("case_id", ["rgb_224_3v", "rgb_512_2v", "known_k_518_8v", ""])
def test_undeclared_condition_cannot_be_selected(case_id):
    with pytest.raises(ValueError, match="unknown fixed ablation"):
        ablation_case(case_id)


def test_all_twelve_contrasts_change_one_factor_in_declared_direction():
    contrasts = factorial_contrasts()
    factors = ("resolution_label", "known_intrinsics", "frame_indices")
    assert len(contrasts) == 12
    assert Counter(edge["factor"] for edge in contrasts) == dict.fromkeys(factors, 4)
    assert len({(edge["control"], edge["treatment"]) for edge in contrasts}) == 12
    degree = Counter()
    for edge in contrasts:
        control, treatment = ablation_case(edge["control"]), ablation_case(edge["treatment"])
        assert [factor for factor in factors if control[factor] != treatment[factor]] == [
            edge["factor"],
        ]
        if edge["factor"] == "resolution_label":
            assert (control["resolution_label"], treatment["resolution_label"]) == (224, 518)
        elif edge["factor"] == "known_intrinsics":
            assert control["known_intrinsics"] is False
            assert treatment["known_intrinsics"] is True
        else:
            assert control["frame_indices"] == [0, 1]
            assert treatment["frame_indices"] == [0, 1, 2, 3]
        degree.update((edge["control"], edge["treatment"]))
    assert degree == dict.fromkeys(CASE_IDS, 3)
    contrasts[0]["control"] = "mutated"
    assert factorial_contrasts()[0]["control"] != "mutated"
