"""Session 11: last-approach analysis helpers. Synthetic inputs only; no selection records are read."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")  # nav_last_approach imports the PPO environment modules

from nav_last_approach import completable, order_links, outcome_group, per_state  # noqa: E402
from nav_last_approach_report import expected_rows, section_type  # noqa: E402


def test_ties_keep_graph_order_like_the_v1_replay():
    links = np.array([7, 3, 9, 5])
    assert order_links(np.array([1.0, 2.0, 2.0, 0.5]), links).tolist() == [3, 9, 7, 5]


def test_completable_follows_only_allowed_descending_links_and_keeps_the_visited_prefix():
    # Target 0. Distances: 1 -> 1, 2 -> 1, 3 -> 2, 4 -> 2, 5 -> 3
    dist = np.array([0, 1, 1, 2, 2, 3])
    links = {5: [4, 3], 3: [2], 4: [1, 3]}

    def allowed(path):
        return [v for v in links.get(path[-1], []) if v not in path][:1]  # only the first proposal

    memo = {}
    assert completable((5,), dist, allowed, memo)  # 5 -> 4 -> 1
    assert completable((5, 3), dist, allowed, {})  # 3 -> 2
    # From 4 the only proposal is 1 unless it was visited; a visited page is never proposed again
    assert not completable((1, 5, 4), dist, lambda p: [v for v in links.get(p[-1], []) if v not in p][:1], {})
    assert completable((2,), dist, allowed, {})  # distance one finishes automatically


def test_outcome_groups_use_extra_clicks_and_give_losses_no_length():
    assert outcome_group(True, 12, 2) == "short_win"
    assert outcome_group(True, 13, 2) == "long_win"
    assert outcome_group(False, 100, 2) == "loss"


def test_state_weighting_gives_each_state_one_vote_and_skips_missing_values():
    state = np.array([0, 0, 0, 0, 1, 1])
    correct = np.array([True, False, False, False, True, False])
    value = np.array([1.0, 0.0, 0.0, np.nan, 0.0, 1.0])
    out = per_state(state, correct, value)
    assert out["correct"]["pooled"] == 0.5 and out["wrong"]["pooled"] == pytest.approx(1 / 3)
    assert out["wrong"]["pairs"] == 4 and out["wrong"]["with_value"] == 3
    assert out["wrong"]["state_weighted"] == pytest.approx(0.5)  # state 0: 0, state 1: 1
    assert out["difference_state_weighted"] == pytest.approx(0.0)  # (1 - 0 + 0 - 1) / 2
    assert out["difference_states"] == 2


def test_expected_rows_keep_losses_whole_and_wins_up_to_the_first_error():
    won = np.array([[True, False]])
    r = {"seed": np.zeros(7), "game": np.array([0, 0, 0, 0, 1, 1, 1]),
         "clicks": np.array([0, 1, 2, 3, 0, 1, 2]), "first_error": np.array([0, 2, 0, 0, 1, 0, 0])}
    assert expected_rows(r, won) == 2 + 3


def test_section_types():
    assert section_type(0, "", 0) == "intro" and section_type(1, "Tarih", 1) == "intro"
    assert section_type(3, "Kaynakça", 0) == "end" and section_type(2, "Ayrıca bakınız", 0) == "end"
    assert section_type(2, "Tarih", 0) == "body"
