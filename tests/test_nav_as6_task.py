"""Session 19A: task-weighted AS6 sensitivity on synthetic rows only."""
import numpy as np

import nav_as6 as a
from nav_as6_task import task_weighted


def test_tasks_weigh_equally_and_absent_tasks_are_not_zeros():
    # task 0: 4 rows (mean +1); task 1: 1 row (mean -1); task 2 has no rows and must not enter as a zero
    diff = np.array([1.0, 1, 1, 1, -1])
    task = np.array([0, 0, 0, 0, 1])
    task_target = np.array([0, 1, 1])
    w = a.draw_counts(2, reps=200)
    out = task_weighted(diff, task, task_target, 2, w)
    assert out["tasks"] == 2 and out["rows"] == 5 and out["targets"] == 2
    assert out["value_points"] == 0.0  # (1 + -1) / 2 tasks, not the visit mean 0.6 and not (1 - 1 + 0) / 3
    assert diff.mean() == 0.6


def test_bootstrap_divides_by_the_drawn_task_count():
    diff = np.array([1.0, 0, 0])
    task = np.array([0, 1, 2])
    task_target = np.array([0, 0, 1])  # target 0 has two tasks, target 1 one
    w = np.array([[2.0, 0], [0, 2], [1, 1]])
    out = task_weighted(diff, task, task_target, 2, w)
    # replicates: (2 * 1) / (2 * 2) = 0.5, 0 / 2 = 0, 1 / 3
    assert np.isclose(out["value_points"], 100 / 3)
    lo, hi = np.percentile([0.5, 0.0, 1 / 3], [2.5, 97.5]) * 100
    assert np.allclose(out["ci95_points"], [lo, hi]) and out["empty_reps"] == 0
