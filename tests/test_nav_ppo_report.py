"""Helpers of the PPO pilot report (nav_ppo_report) on synthetic arrays; nothing is trained or played."""
import numpy as np
import pytest

from nav_ppo_report import better_same_worse, describe, per_game, quartile_rates


def test_per_game_metrics():
    d = np.array([2, 3, 4, 5])
    m = per_game([1, 1, 1, 0], [2, 4, 6, 5], d)
    assert m["spl"].tolist() == pytest.approx([1, 0.75, 4 / 6, 0])
    assert m["optimal"].tolist() == [1, 0, 0, 0] and m["within1"].tolist() == [1, 1, 0, 0]


def test_describe_averages_seeds_within_tasks_first():
    d = np.array([2, 3, 4, 5, 2, 3, 4, 5])
    targets = np.repeat([0, 1], 4)
    won = {"reached": np.ones(8, bool), "clicks": d.copy(), "reason": np.zeros(8, int)}
    lost = {"reached": np.array([0, 0, 0, 0, 1, 1, 1, 1], bool), "clicks": np.full(8, 100),
            "reason": np.array([1, 1, 1, 1, 0, 0, 0, 0])}
    out = describe([won, lost], d, targets)
    assert out["success"] == pytest.approx(0.75) and out["optimal"] == pytest.approx(0.5)
    assert out["targets_lost_4_of_4_per_seed"] == [0, 1]
    assert out["reasons_per_seed_mean"]["budget"] == pytest.approx(2.0)
    assert out["won_games_pooled_over_seeds"] == 12


def test_quartiles_and_comparison_counts():
    values = np.arange(8, dtype=float)
    actions = np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=bool)
    q = quartile_rates(values, actions)
    assert [r["decisions"] for r in q] == [2, 2, 2, 2] and [r["a1_rate"] for r in q] == [0, 0.5, 1, 1]
    assert quartile_rates(np.array([]), np.array([], bool)) == []
    assert better_same_worse(np.array([1, 0, 2]), np.array([0, 0, 3])) == {"better": 1, "same": 1, "worse": 1}
