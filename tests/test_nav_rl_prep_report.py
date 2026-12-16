"""Analysis helpers of the final RL preparation (nav_rl_prep_report) on synthetic arrays; nothing is trained."""
import numpy as np
import pytest

from nav_metrics import NavRecords
from nav_rl_prep_report import auc, label_cells, random_first_click


def test_auc_ties_weights_and_a_single_class():
    assert auc(np.array([1.0, 2, 3, 4]), np.array([False, False, True, True])) == 1.0
    assert auc(np.array([1.0, 1, 1, 1]), np.array([False, True, False, True])) == 0.5
    # positive 2 beats negative 1, ties negative 2, loses to negative 3: (1 + 0.5 + 0) / 3
    assert auc(np.array([2.0, 1, 2, 3]), np.array([True, False, False, False])) == pytest.approx(0.5)
    # with weights the second negative counts twice: (1 + 2 * 0.5) / 3
    assert auc(np.array([2.0, 1, 2]), np.array([True, False, False]), np.array([1, 1, 2])) == pytest.approx(2 / 3)
    assert np.isnan(auc(np.array([1.0, 2]), np.array([True, True])))


def test_one_step_label_keeps_only_finite_single_optimum_disagreements():
    inf = np.inf
    agree = np.array([1, 0, 0, 0, 0, 0])
    d_cur = np.array([3, 3, 3, 3, 3, inf])
    d_a0 = np.array([2, 2, 4, 2, 4, inf])
    d_a1 = np.array([2, 4, 2, 2, 4, inf])
    good = np.array([1, 1, 1, 2, 0, 0])
    cell = label_cells(agree, d_cur, d_a0, d_a1, good)
    assert cell["usable"].tolist() == [False, True, True, False, False, False]
    assert cell["positive"][cell["usable"]].tolist() == [False, True]
    assert cell["counts"] == {"decisions": 6, "agreements": 1, "disagreements": 5, "only_a1": 1, "only_a0": 1,
                              "both": 1, "neither": 2, "no_optimal_in_pool": 2}


def test_random_first_click_difference_within_tasks():
    n = 4  # four tasks of two targets; three seeds
    d = np.array([2, 3, 2, 3])

    def seed(actions, clicks):
        z = np.zeros(n, int)
        rec = NavRecords(task=np.arange(n), target=np.array([0, 0, 1, 1]), seed=z, d=d, clicks=np.array(clicks),
                         reached=np.ones(n, bool), reason=np.array(["reached"] * n), backs=z, forced_backs=z,
                         max_depth=z, decisions=np.ones(n, int), deviations=z, seconds=np.zeros(n))
        col = {"game": np.arange(n, dtype=float), "step": np.zeros(n), "action": np.array(actions, float)}
        for k in ("d_current", "n_candidates", "agree", "estimate", "d_a0", "d_a1", "good_in_pool"):
            col[k] = np.zeros(n)
        col["a1_index"] = np.array([1, 2, 1, 2], float)
        return rec, col

    seeds = [seed([1, 1, 0, 0], [2, 3, 2, 3]), seed([0, 1, 0, 0], [4, 6, 2, 3]), seed([0, 0, 0, 1], [4, 3, 2, 6])]
    out = random_first_click(seeds, None, np.array([0, 0, 1, 1]), n_boot=50)
    # task 0: a1 seed SPL 1, a0 seeds 0.5 -> +0.5; task 1: a1 seeds (1, 0.5), a0 seed 1 -> -0.25; task 3: -0.5
    assert out["all"]["games"] == 3 and out["all"]["mean"] == pytest.approx((0.5 - 0.25 - 0.5) / 3)
    assert out["a1_second"]["games"] == 1 and out["a1_second"]["mean"] == pytest.approx(0.5)
    assert out["d0_2"]["games"] == 1
    bad = seed([0, 0, 0, 0], [2, 3, 2, 3])
    bad[1]["estimate"] = np.ones(n)
    with pytest.raises(ValueError):
        random_first_click([seeds[0], bad], None, np.array([0, 0, 1, 1]), n_boot=5)
