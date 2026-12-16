"""Analyses of the pre-RL studies (nav_pre_rl_report) on hand-made decision rows."""
import numpy as np
import pytest

import nav_pre_rl_report as pr
from nav_pre_rl import DECISION_COLUMNS
from nav_rankers_report import target_groups


def rows(**values):
    n = len(next(iter(values.values())))
    col = {c: np.zeros(n) for c in DECISION_COLUMNS}
    col.update({k: np.asarray(v, dtype=np.float64) for k, v in values.items()})
    return col


def test_start_states_cells_and_same_pool():
    labels = np.array(["2", "2", "2", "2", "3", "4", "5+", "2"])
    col = rows(game=[0, 1, 2, 3, 4, 5, 6, 7], step=[0] * 8, d_current=[2, 2, 2, 2, 3, 4, 5, 2],
               d_a0=[1, 1, 2, 2, 2, 3, 4, 1], d_a1=[1, 2, 1, 3, 3, 3, 4, 1],
               good_in_pool=[1, 1, 1, 0, 1, 1, 1, 1], agree=[1, 0, 0, 0, 0, 1, 1, 1])
    out = pr.start_states(col, labels, target_groups(np.arange(8)), n_boot=20)
    assert (out["2"]["both"], out["2"]["only_a0"], out["2"]["only_a1"], out["2"]["neither"]) == (2, 1, 1, 1)
    assert out["2"]["pool_with_optimal"] == 4 and out["2"]["a1_minus_a0"][0] == pytest.approx(0.0)
    assert pr.same_pool(col, rows(**{k: v for k, v in col.items()}))


def test_decision_states_split_disagreements_and_weights():
    labels = np.array(["2", "3"])
    col = rows(game=[0, 1, 1, 1], step=[0, 0, 1, 2], d_current=[2, 3, 2, 2], d_a0=[1, 2, 2, 3],
               d_a1=[2, 3, 1, 3], agree=[0, 0, 0, 1], good_in_pool=[1, 1, 1, 0])
    out = pr.decision_states(col, labels)
    d2 = out["d2"]
    assert d2["states"] == 3 and d2["disagreements"] == 2
    assert d2["at_disagreements"] == {"only_a0": 1, "only_a1": 1, "both": 0, "neither": 0, "no_optimal_in_pool": 0}
    assert d2["game_weighted"]["disagreement_rate"] == pytest.approx((1 + 0.5) / 2)
    assert out["d2_later"]["states"] == 2 and out["d3plus_first"]["states"] == 1
    assert out["decision_d_by_start_stratum"]["3"] == {"2": 2, "3": 1}


def test_weighted_auc_and_proximity():
    score = np.array([0.1, 0.4, 0.35, 0.8])
    pos = np.array([False, False, True, True])
    assert pr.weighted_auc(score, pos) == pytest.approx(0.75)
    assert pr.weighted_auc(score, pos, np.array([1, 1, 2, 2])) == pytest.approx(0.75)
    assert pr.weighted_auc(score, pos, np.array([1, 3, 1, 1])) == pytest.approx(5 / 8)
    col = rows(game=[0, 0, 1, 1], step=[0, 1, 0, 1], d_current=[3, 2, 3, 2], estimate=[3.0, 1.0, 2.5, 1.5],
               agree=[1, 0, 0, 0], d_a0=[2, 2, 2, 1], d_a1=[3, 1, 2, 2])
    out = pr.proximity_auc(col, np.array([True, False]))
    assert out["all"]["auc"] == 1.0 and out["won_games"]["decisions"] == 2
    one = out["a1_only_correct_vs_a0_only"]
    assert one["decisions"] == 2 and one["share_a1"] == 0.5 and one["auc"] == pytest.approx(1.0)


def test_final_step_choice_optimistic_and_reward_audit():
    col = rows(game=[0, 0, 1, 2], step=[0, 1, 0, 99], d_current=[2, 2, 2, 2], d_chosen=[2, 1, 1, 1])
    out = pr.final_step_choice(col)
    assert out["states"] == 3 and out["state_weighted"] == pytest.approx(2 / 3)
    assert out["game_weighted"] == pytest.approx((0.5 + 1) / 2)
    labels = np.array(["2", "3", "4", "5+"])
    values = {"a0": {"spl": np.array([1, 0, 0.5, 0.2]), "success": np.array([1, 0, 1, 1.0])},
              "a1": {"spl": np.array([0.5, 0.4, 0.5, 0.1]), "success": np.array([1, 1, 1, 1.0])}}
    assert pr.optimistic(values, labels)["spl"] == pytest.approx((1 + 0.4 + 0.5 + 0.2) / 4)
    d0 = np.array([2, 3, 4, 5])
    audit = pr.reward_audit({"short": (np.ones(4), d0, d0 + 1), "long": (np.ones(4), d0, d0 + 20)})
    assert audit["order"]["r2_spl"] == ["short", "long"] and audit["kendall_tau_vs_spl"]["r1"] == 1.0
