"""Session 18A: R1 pool helpers. Synthetic inputs only; no selection data, record or model is read."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")

import nav_h7_h8 as h14  # noqa: E402
import nav_r1_pools as r  # noqa: E402
from graph import Graph  # noqa: E402
from nav_r0_pools import pool_metrics, reachable  # noqa: E402


def test_t_to_v_reads_only_the_targets_own_intro():
    indptr = np.array([0, 2, 3, 3])  # page 0's intro links to 1 and 2; page 1's intro links to 0
    indices = np.array([1, 2, 0])
    assert h14.t_to_v(indptr, indices, 0, np.array([1, 2])).tolist() == [1.0, 1.0]
    # candidate 0 links to the target 1 (v -> t) only through page 1's intro: not t -> v for target 2
    assert h14.t_to_v(indptr, indices, 2, np.array([0, 1])).tolist() == [0.0, 0.0]


def test_visited_prefix_is_filtered_and_link_order_kept():
    g = Graph(np.array([0, 4, 4, 4, 4, 4]), np.array([1, 2, 3, 4]))
    valid, edges = h14.candidate_rows(g, (2, 0))
    assert valid.tolist() == [1, 3, 4] and edges.tolist() == [0, 2, 3]


def test_ties_keep_the_graph_link_order_and_top_10():
    links = np.arange(100, 115)
    scores = np.r_[np.ones(12), 2.0, 2.0, 0.0]
    pool = r.top_pool(scores, links)
    assert pool.tolist() == [112, 113, *range(100, 108)]


def test_missing_context_rows_are_kept_in_14s_order():
    x_n4 = np.ones((3, 10))
    ctx = np.full((3, 8), np.nan, dtype=np.float32)
    x = r.assemble(x_n4, np.array([0.0, 1.0, 0.0]), ctx)
    assert x.shape == (3, 19) and x.dtype == np.float32 and np.isnan(x[:, 11:]).all() and x[1, 10] == 1


def test_short_list_and_no_optimal_denominator():
    dist = np.array([0, 1, 2, 1, 3])
    assert pool_metrics(np.array([1, 2]), dist, 2, 2) == (1, 0.5, 1)  # short list, one of two optimal covered
    assert pool_metrics(np.array([2, 4]), dist, 2, 0)[0] == 0  # no optimal valid link: left out by the rule
    rows = {"optimal": np.array([0, 2, 1]), "links": np.array([5, 5, 30]), "X_any": np.array([0, 1, 0]),
            "X_covered": np.array([np.nan, 0.5, 0.0]), "X_rank": np.array([0, 1, 0])}
    cov = r.coverage(rows, np.ones(3, bool), ("X",))
    assert cov["without_optimal_link"] == 1 and cov["X"]["any"] == 0.5 and cov["short_lists"] == 1
    assert cov["X"]["any_long_lists"] == 0.0


def test_reachability_tries_another_optimal_branch_after_a_failing_one():
    # 0 -> {1, 2} at distance 2; 1 is a dead end in its pool, 2 reaches 3 (distance 1)
    dist = np.array([3, 2, 2, 1])
    pools = {(0,): [1, 2], (0, 1): [], (0, 2): [3]}
    assert reachable(0, dist, lambda path: pools.get(path, []))[0] == 1


def test_same_page_with_different_histories_is_not_merged():
    # page 3 (distance 2) is reached via 1 or via 2; only the history through 2 has an optimal link onward
    dist = np.array([4, 3, 3, 2, 0, 1])
    pools = {(0,): [1, 2], (0, 1): [3], (0, 2): [3], (0, 1, 3): [], (0, 2, 3): [5]}
    seen = []
    assert reachable(0, dist, lambda p: seen.append(p) or pools.get(p, []))[0] == 1
    assert (0, 1, 3) in seen and (0, 2, 3) in seen  # both histories expanded separately, no page-level memo


def test_expansion_budget_gives_unresolved_not_unreachable():
    dist = np.array([5, 4, 3, 2, 1])
    chain = {(0,): [1], (0, 1): [2], (0, 1, 2): [3], (0, 1, 2, 3): [4]}
    assert reachable(0, dist, lambda p: chain.get(p, []), budget=2) == (-1, 3)
    assert reachable(0, dist, lambda p: chain.get(p, []), budget=10)[0] == 1


def test_paired_bootstrap_uses_shared_draws_and_excludes_unresolved():
    draws = r.shared_draws(3, reps=200)
    assert np.array_equal(draws, r.shared_draws(3, reps=200))
    a = np.array([1, 1, 0, 1, -1, 1])
    b = np.array([0, 1, 1, 1, 1, 0])
    t = np.array([0, 0, 1, 1, 2, 2])
    out = r.paired(a, b, t, 3, draws)
    assert out["tasks_compared"] == 5 and out["unresolved_excluded"] == 1
    assert out["difference_tasks"] == 1 and out["only_first"] == 2 and out["only_second"] == 1
    assert (out["targets_better"], out["targets_equal"], out["targets_worse"]) == (2, 0, 1)
    swapped = r.paired(b, a, t, 3, draws)
    assert swapped["ci95_tasks"] == [-out["ci95_tasks"][1], -out["ci95_tasks"][0]]


def test_selection_order_uses_coverage_only_on_an_exact_reachability_tie():
    reach = {"A": 10, "B": 10, "C": 11}
    cov = {"A": 0.5, "B": 0.6, "C": 0.1}
    lat = {"A": 1.0, "B": 9.0, "C": 5.0}
    assert r.selection_order(("A", "B", "C"), reach, cov, lat) == ["C", "B", "A"]
    assert r.selection_order(("A", "B"), reach, {"A": 0.5, "B": 0.5}, lat) == ["A", "B"]
