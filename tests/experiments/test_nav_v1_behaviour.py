"""Synthetic tests of the v1 behaviour summary helpers (no project data)."""
import nav_v1_behaviour as vb


def test_excess_bins_cover_every_game_once():
    excess = [0, 0, 1, 2, 3, 5, 6, 10, 11, 20, 21, 99]
    rows = vb.excess_table(excess)
    assert sum(r["games"] for r in rows) == len(excess)
    assert [r["games"] for r in rows] == [2, 1, 1, 2, 2, 2, 2]


def test_near_target_class():
    # no state at distance two
    assert vb.near_target_class([4, 3], [0, 1], [1, 1], [1, 1]) is None
    # at distance two, but only when the budget is already spent
    assert vb.near_target_class([2], [99], [1], [1]) is None
    assert vb.near_target_class([3, 2, 2], [0, 1, 5], [1, 0, 0], [1, 0, 0]) == "not_in_top10"
    assert vb.near_target_class([2, 2], [1, 5], [0, 1], [0, 0]) == "not_offered"
    assert vb.near_target_class([2, 2], [1, 5], [1, 1], [0, 1]) == "offered_not_chosen"
