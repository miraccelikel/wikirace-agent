"""Synthetic test of the second-generation game breakdown (no project data)."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")

import nav_v2_behaviour as vb  # noqa: E402


def _states(rows):
    cols = ("game", "clicks", "d", "pool_ok", "a0_ok", "a1_ok")
    a = np.array(rows)
    return {c: (a[:, i].astype(bool) if c.endswith("_ok") else a[:, i].astype(np.int64)) for i, c in enumerate(cols)}


def test_lost_near_target_counts_only_lost_games():
    reached = np.array([True, False, False, False])
    d0 = np.array([2, 3, 2, 4])
    states = _states([
        (0, 0, 2, 1, 1, 0),          # won game: ignored
        (1, 0, 3, 1, 1, 0), (1, 1, 2, 1, 0, 1),  # lost, at distance two, offered (a1) but not chosen
        (2, 0, 2, 0, 0, 0),          # lost, starts at distance two, never in the top 10
        (3, 0, 4, 1, 1, 0), (3, 1, 3, 1, 0, 0),  # lost, never at distance two
    ])
    out = vb.lost_near_target(reached, states, d0)
    assert out["lost"] == 3 and out["eq2"] == 2
    assert out["lost_d0_gt2"] == 2 and out["eq2_d0_gt2"] == 1
    assert out["classes"] == {"not_in_top10": 1, "not_offered": 0, "offered_not_chosen": 1}


def test_summarise_pools_runs():
    d0 = np.array([2, 3])
    stratum = np.array(["2", "3"])
    empty = _states([(0, 0, 2, 1, 1, 0)])
    runs = [(np.array([True, False]), np.array([2, 100]), empty),
            (np.array([True, True]), np.array([3, 3]), empty)]
    out = vb.summarise(runs, d0, stratum)
    assert out["games"] == 4 and out["won"] == 3
    assert out["spl"] == pytest.approx((1 + 0 + 2 / 3 + 1) / 4)
    assert out["by_stratum"] == {"2": 1.0, "3": 0.5}
    assert out["all_games"]["optimal"] == pytest.approx(0.5)
