"""Reward options for a future RL experiment (nav_reward): formulas, hand games and transitions."""
import numpy as np
import pytest

import nav_reward as nr


def test_r1_and_spl_prefer_different_policies():
    ex = nr.two_policy_example()
    assert ex["A"]["r1"] == pytest.approx(0.89) and ex["B"]["r1"] == pytest.approx(0.95)
    assert ex["A"]["spl"] == pytest.approx(0.55) and ex["B"]["spl"] == pytest.approx(0.40)
    assert ex["B"]["r1"] > ex["A"]["r1"] and ex["A"]["spl"] > ex["B"]["spl"]


def test_spl_can_trade_success_away_and_r1_does_not_here():
    ex = nr.success_tradeoff_example()
    assert ex["P"]["spl"] > ex["Q"]["spl"] and ex["P"]["success"] < ex["Q"]["success"]
    assert ex["Q"]["r1"] > ex["P"]["r1"]


def test_hand_games():
    t = nr.hand_table()
    assert t["optimal"] == pytest.approx({"r1": 0.97, "r1_full_budget_loss": 0.97, "r2_spl": 1.0, "r3": 1 / 3})
    assert t["win_on_the_last_allowed_click"]["r1"] == pytest.approx(0.0)
    assert t["win_on_the_last_allowed_click"]["r2_spl"] == pytest.approx(0.03)
    assert t["early_dead_end"]["r1"] == pytest.approx(-0.04)  # cheaper than a budget loss under R1 ...
    assert t["budget_loss"]["r1"] == pytest.approx(-1.0)
    assert t["early_dead_end"]["r1_full_budget_loss"] == pytest.approx(-1.0)  # ... unless losses count the budget
    assert all(t[g]["r2_spl"] == 0 and t[g]["r3"] == 0 for g in ("early_dead_end", "budget_loss"))
    # every win beats every loss under R1 (worst win 0.0 > best loss -0.01)
    assert nr.r1(1, 100) > nr.r1(0, 1)


def test_forced_clicks_add_no_policy_step_and_no_extra_reward_with_gamma_one():
    events = ["agree", "choice", "agree", "agree", "choice", "auto_target"]
    for reward, expected in (("r1", 1 - 0.06), ("r2", 2 / 6), ("r3", 1 / 6)):
        initial, steps = nr.transitions(events, True, 2, reward)
        assert len(steps) == 2  # only the two choices are policy steps
        assert nr.discounted(initial, steps, 1.0) == pytest.approx(expected)
    # the same game with the forced clicks grouped differently: same return with gamma = 1, not with gamma < 1
    other = ["choice", "choice", "choice", "choice", "choice", "auto_target"]
    a = nr.transitions(events, True, 2, "r1")
    b = nr.transitions(other, True, 2, "r1")
    assert nr.discounted(*a, 1.0) == pytest.approx(nr.discounted(*b, 1.0))
    assert nr.discounted(*a, 0.999) != pytest.approx(nr.discounted(*b, 0.999), abs=1e-6)
    with pytest.raises(ValueError):
        nr.transitions(["jump"], True, 2, "r1")


def test_r2_and_r3_order_the_outcomes_of_one_task_alike_and_rescoring():
    clicks = np.array([3, 5, 9, 100])
    assert np.argsort(nr.r2(1, 3, clicks)).tolist() == np.argsort(nr.r3(1, clicks)).tolist()
    assert np.allclose(nr.r2(1, 3, clicks), 3 * nr.r3(1, clicks))
    d0 = np.array([2, 3, 4, 5])
    out = nr.rescore(np.array([1, 1, 0, 1]), d0, np.array([2, 6, 100, 5]))
    assert out["r2_spl"] == pytest.approx((1 + 0.5 + 0 + 1) / 4)
    assert out["success"] == pytest.approx(0.75)
    assert nr.kendall_tau([1, 2, 3], [1, 2, 3]) == 1.0 and nr.kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0
    g = nr.gamma_table()
    assert g["optimal"]["r2_gamma1.0"] == pytest.approx(1.0) and g["optimal"]["r2_gamma0.999"] < 1.0


def test_terminal_return_counts_policy_steps_only():
    from nav_reward import terminal_return

    # m = 0 keeps the reward, m = 1 is not discounted, m = 3 is discounted twice
    out = terminal_return(np.array([0.5, 0.5, 0.5, 0.0]), np.array([0, 1, 3, 5]), 0.9)
    assert out == pytest.approx([0.5, 0.5, 0.405, 0.0])
    # regression: a game of 6 forward choices of which 2 were disagreements is discounted once, not five times
    assert terminal_return(1.0, 2, 0.999) == pytest.approx(0.999)
    assert terminal_return(1.0, 2, 1.0) == 1.0
