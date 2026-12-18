"""Session 17: N4+ setup rule. Synthetic inputs only; no record or model is read."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")

import nav_n4_plus_decision as d  # noqa: E402


def test_delta_of_exactly_0_020_is_accepted_and_just_below_is_not():
    assert d.setup_rule(0.020, 0.001)["delta"]
    assert not d.setup_rule(0.0199999999, 0.001)["delta"]
    assert not d.setup_rule(0.01995, 0.001)["delta"]  # would round to 0.020; values are never rounded


def test_lower_end_of_zero_does_not_pass():
    assert not d.setup_rule(0.05, 0.0)["ci_low"]
    assert d.setup_rule(0.05, 1e-12)["ci_low"]


def test_both_conditions_are_required_on_the_same_model():
    per_model = {"h7": d.setup_rule(0.03, -0.001),  # delta passes, interval does not
                 "h8": d.setup_rule(0.01, 0.002)}   # interval passes, delta does not
    assert not any(r["passes"] for r in per_model.values())
    assert d.decide(per_model) == "KOŞUL SAĞLANMADI"
    assert d.decide(per_model | {"h7": d.setup_rule(0.021, 0.0001)}) == "KOŞUL SAĞLANDI"


def test_layers_weigh_equally():
    assert d.combined_delta(0.80, 0.70, 0.60, 0.60) == pytest.approx(0.05)
    assert d.combined_delta(0.60, 0.60, 0.80, 0.70) == pytest.approx(0.05)
    # no weighting by layer size: the same differences give the same delta whatever the state counts are
    assert d.combined_delta(0.75, 0.71, 0.73, 0.76) == pytest.approx(0.5 * (0.04 - 0.03))


def test_hit_at_10_uses_stable_ties_and_counts_states_without_correct_as_zero():
    scores = np.r_[np.zeros(12), np.ones(3)]
    correct = np.zeros(15, bool)
    correct[10] = True  # tied with 9 earlier candidates: link order puts it 11th
    offsets = np.array([0, 12, 15])
    got = d.hit_at_k(scores, correct, offsets)
    assert got.tolist() == [0.0, 0.0]
    correct[9] = True
    assert d.hit_at_k(scores, correct, offsets).tolist() == [1.0, 0.0]


def test_model_file_info_reads_names_and_categorical_columns():
    text = "tree\nfeature_names=a b c d\n...\nparameters:\n[categorical_feature: 1,3]\n"
    assert d.model_file_info(text) == {"feature_names": ["a", "b", "c", "d"], "categorical": ["b", "d"]}
    assert d.model_file_info("feature_names=a b\n[categorical_feature: ]\n")["categorical"] == []
