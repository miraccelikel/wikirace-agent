"""Synthetic tests of the 20B action-space helpers (no project data)."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")

import nav_action_space as nas  # noqa: E402
from nav_env import FEATURES  # noqa: E402


def test_membership_nested_dedup_and_short_lists():
    # a1 equals N4 first (same proposal), TF-IDF top equals N4 second: no backfill, sets stay small
    m = nas.membership([10], [0], [1])
    assert [int(m[s].sum()) for s in nas.SETS] == [1, 2, 2, 10]
    # distinct proposals
    m = nas.membership([10], [5], [7])
    assert np.flatnonzero(m[2][0]).tolist() == [0, 5]
    assert np.flatnonzero(m[3][0]).tolist() == [0, 1, 5]
    assert np.flatnonzero(m[4][0]).tolist() == [0, 1, 5, 7]
    # short list of one candidate: every set is that candidate
    m = nas.membership([1], [0], [0])
    assert all(np.flatnonzero(m[s][0]).tolist() == [0] for s in nas.SETS)
    # nested everywhere
    rng = np.random.default_rng(0)
    n = rng.integers(1, 11, 200)
    a1, tf = (rng.integers(0, 10, 200) % n for _ in range(2))
    m = nas.membership(n, a1, tf)
    for a, b in nas.EXPANSIONS:
        assert not np.any(m[a] & ~m[b])
    with pytest.raises(ValueError):
        nas.membership([3], [3], [0])


def test_candidate_correct_multiple_branches_unreachable_and_padding():
    d_top = np.array([[2, 2, -1, 3, -2, -2, -2, -2, -2, -2],
                      [0, -1, 1, 1, 1, 1, 1, 1, 1, 1]])
    c = nas.candidate_correct(d_top, [3, 0], [4, 10])
    assert np.flatnonzero(c[0]).tolist() == [0, 1]  # two optimal branches
    assert not c[1].any()  # d - 1 = -1 is the unreachable code, never optimal


def test_smallest_set_and_no_positive():
    m = nas.membership([10, 10, 10, 10, 10], [5, 5, 5, 5, 5], [7, 7, 7, 7, 7])
    correct = np.zeros((5, 10), bool)
    correct[0, 5] = True  # binary
    correct[1, 1] = True  # N4 second
    correct[2, 7] = True  # TF-IDF top
    correct[3, 9] = True  # elsewhere in the top 10
    assert nas.smallest_set(correct, m).tolist() == [2, 3, 4, 10, 0]


def test_ties_keep_n4_order():
    s = np.array([[1.0, 3.0, 3.0, 2.0]])
    assert nas.first_max(s, [4]).tolist() == [1]
    assert nas.ranks_desc(s, [4]).tolist() == [[3, 0, 1, 2]]
    mask = np.array([[True, False, True, True]])
    assert nas.choose(s, mask).tolist() == [2]
    assert nas.choose(np.array([[1.0, 1.0, 1.0, 1.0]]), mask).tolist() == [0]
    # padding never ranks before a candidate and is never chosen
    assert nas.ranks_desc(np.array([[1.0, 9.0, 5.0]]), [2]).tolist() == [[1, 0, 2]]


def test_candidate_matrix_margins_and_missing_values():
    raw = np.zeros((1, len(FEATURES)))
    raw[0, FEATURES.index("n_candidates")] = 3
    n4 = np.array([[5.0, 4.0, 1.0, 0, 0, 0, 0, 0, 0, 0]])
    bil = np.array([[0.1, 0.9, 0.5, 0, 0, 0, 0, 0, 0, 0]])
    tf = np.array([[0.0, 2.0, 2.0] + [np.nan] * 7])
    x, valid = nas.candidate_matrix(n4, bil, tf, raw, [3])
    assert x.shape == (3, len(nas.CAND_FEATURES)) and valid.sum() == 3
    col = {c: i for i, c in enumerate(nas.CAND_FEATURES)}
    assert x[:, col["n4_margin"]].tolist() == [0.0, 1.0, 4.0]
    assert x[:, col["bilge_rank"]].tolist() == [2.0, 0.0, 1.0]
    assert x[:, col["tfidf_rank"]].tolist() == [2.0, 0.0, 1.0]
    assert np.allclose(x[:, col["bilge_margin"]], [0.8, 0.0, 0.4])
    tf[0, 1] = np.nan
    with pytest.raises(ValueError):
        nas.candidate_matrix(n4, bil, tf, raw, [3])


def test_candidate_weights_task_totals():
    task = np.array([0, 0, 0, 1, 2, 2])
    elig = np.array([True, True, False, True, False, False])
    n = np.array([2, 4, 3, 10, 5, 5])
    w = nas.candidate_weights(task, elig, n, scale=6.0)
    per_task = np.bincount(task, weights=w * n)
    assert np.allclose(per_task, [6.0, 6.0, 0.0])
    assert w[2] == 0 and w[4] == 0
    assert np.isclose(w[0] * 2, w[1] * 4)  # equal per state, then per candidate


def test_inner_targets_disjoint():
    t = np.array([1, 1, 2, 3, 3])
    assert nas.inner_targets(t, np.array([2, 2, 0, 1, 1])).tolist() == [1]
    with pytest.raises(ValueError):
        nas.inner_targets(t, np.array([2, 0, 0, 1, 1]))


def test_net_table_identity():
    hn = np.array([0, 1, 0, 1, 0, 0], bool)
    hw = np.array([1, 0, 1, 1, 0, 0], bool)
    cn = np.array([1, 1, 0, 1, 1, 0], bool)
    cw = np.array([1, 1, 1, 1, 1, 0], bool)
    t = nas.net_table(hn, hw, cn, cw)
    assert t["new_coverage"].sum() == 1 and t["new_coverage_chosen"].sum() == 1
    assert t["corrected"].sum() == 1 and t["broken"].sum() == 1 and t["kept_right"].sum() == 1
    assert t["net"].sum() == hw.sum() - hn.sum()
    with pytest.raises(ValueError):
        nas.net_table(hn, hw, cw, cn)


def test_spl_parts_sum_and_within():
    spl_a, spl_b = np.array([1.0, 0.5, 0.0, 0.0]), np.array([0.5, 0.0, 0.4, 0.0])
    won_a, won_b = np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool)
    p = nas.spl_parts(spl_a, spl_b, won_a, won_b)
    assert p["common"].tolist() == [0.5, 0, 0, 0] and p["only_a"].tolist() == [0, 0.5, 0, 0]
    assert p["only_b"].tolist() == [0, 0, -0.4, 0]
    assert np.allclose(p["common"] + p["only_a"] + p["only_b"], p["total"])
    reached, d0, clicks = np.array([1, 1, 1, 0], bool), np.array([2, 2, 3, 2]), np.array([2, 3, 14, 100])
    assert nas.within(reached, d0, clicks, 0).tolist() == [1, 0, 0, 0]
    assert nas.within(reached, d0, clicks, 1).tolist() == [1, 1, 0, 0]
    assert nas.within(reached, d0, clicks, 10).tolist() == [1, 1, 0, 0]
    assert nas.within(reached, d0, clicks, None).tolist() == [1, 1, 1, 0]


def test_first_loss_local_opportunity_differs_from_full_route():
    """A locally optimal N4 second at the first loss does not make the whole route reachable with three proposals."""
    from nav_route_limits import route_limit

    # 0 -> {1, 2} (both d = 2); 1 -> {3} only through position 9; 2 -> {4} only through position 9; 3, 4 -> target 5
    dist = np.array([3, 2, 2, 1, 1, 0])
    lists = {0: [6, 1] + [7] * 7 + [2], 1: [8] * 9 + [3], 2: [8] * 9 + [4]}
    costs = np.array([2, 3, 4, 10, 10, 10, 10, 10, 10, 10])

    def proposals(path, target):
        links = np.array(lists[path[-1]])
        keep = ~np.isin(links, path)
        return links[keep], costs[: keep.sum()]

    dist_ext = np.r_[dist, 9, 9, 9]  # nodes 6, 7, 8 are far away
    assert route_limit(0, 5, dist_ext, proposals) == 10
    # at the start the N4 second (node 1) is optimal: the local class is 3, the task needs 10
    correct = nas.candidate_correct(dist_ext[np.array(lists[0])][None, :], [3], [10])
    m = nas.membership([10], [0], [2])
    assert nas.smallest_set(correct, m).tolist() == [3]


def test_at_risk_layers():
    states = {"version": np.array([0, 0, 0, 1, 1]), "game": np.array([0, 0, 0, 0, 0]),
              "clicks": np.array([0, 1, 2, 0, 1]), "d": np.array([4, 3, 4, 4, 4])}
    r = nas.at_risk_layers(states, np.array([4]))
    assert r == {"2": 0, "3": 1, "4+": 2, "first_click": 2, "all": 2}
