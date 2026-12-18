"""Session 12: R0 pool helpers. Synthetic inputs only; no selection records are read."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")  # nav_r0_pools imports the PPO environment modules

from nav_r0_pools import make_pools, pool_metrics, reachable, round_robin, stable_order  # noqa: E402
from nav_r0_pools_report import bootstrap_total, rank_bucket  # noqa: E402


def test_stable_order_keeps_link_order_on_ties():
    assert stable_order(np.array([0.5, 0.9, 0.9, 0.1]), np.array([4, 8, 2, 6])).tolist() == [8, 2, 4, 6]


def test_round_robin_takes_the_highest_unused_candidate_in_turn():
    n4, bilge, tfidf = np.array([1, 2, 3, 4]), np.array([1, 5, 2, 6]), np.array([7, 1, 2, 3])
    assert round_robin([n4, bilge], 4).tolist() == [1, 5, 2, 6]
    assert round_robin([n4, bilge, tfidf], 5).tolist() == [1, 5, 7, 2, 6]
    assert round_robin([n4, bilge], 10).tolist() == [1, 5, 2, 6, 3, 4]  # short list: all links, no repeats


def test_pools_have_the_preregistered_sizes():
    order = np.arange(60)
    pools = make_pools(order, order[::-1], order)
    assert [len(pools[p]) for p in ("H1", "H2", "H3", "H4", "H5", "H6")] == [10, 20, 50, 10, 10, 10]
    assert pools["H4"].tolist() == list(range(59, 49, -1))
    assert pools["H5"].tolist()[:4] == [0, 59, 1, 58]


def test_pool_metrics():
    dist = np.array([0, 1, 1, 2, 2, 3])
    assert pool_metrics(np.array([3, 1, 2]), dist, 2, 2) == (1, 1.0, 2)
    assert pool_metrics(np.array([3, 4]), dist, 2, 2) == (0, 0.0, 0)
    out = pool_metrics(np.array([3]), dist, 2, 0)
    assert out[0] == 0 and np.isnan(out[1]) and out[2] == 0


def _brute(start, dist, pool_of):
    """Exhaustive enumeration of every strictly descending route through the pools."""
    def walk(path):
        if dist[path[-1]] <= 1:
            yield path
            return
        for v in pool_of(path):
            if dist[v] == dist[path[-1]] - 1:
                yield from walk((*path, int(v)))
    return int(next(walk((start,)), None) is not None)


@pytest.mark.parametrize("seed", range(40))
def test_reachability_matches_exhaustive_search_on_small_graphs_with_history_dependent_pools(seed):
    rng = np.random.default_rng(seed)
    layers = [[0], list(range(1, 4)), list(range(4, 8)), list(range(8, 12)), list(range(12, 15))]
    dist = np.zeros(15, dtype=int)
    for d, layer in enumerate(layers):
        dist[layer] = d
    links = {u: [v for v in range(15) if v != u and rng.random() < 0.45] for u in range(15)}

    def pool_of(path):
        # Not nested: the pool depends on the visited prefix and step, and keeps two pseudo-random links
        valid = [v for v in links[path[-1]] if v not in path]
        r = np.random.default_rng([seed, len(path), *path])
        return r.permutation(valid)[:2] if valid else np.array([], dtype=int)

    for start in layers[4]:
        assert reachable(start, dist, pool_of)[0] == _brute(start, dist, pool_of)


def test_budget_gives_unresolved_not_unreachable():
    dist = np.array([0, 1] + [2] * 4 + [3] * 4 + [4] * 4)
    pool = {i: [j for j in range(len(dist)) if dist[j] == dist[i] - 1 and j > 1] for i in range(len(dist))}
    result, expanded = reachable(13, dist, lambda p: [v for v in pool[p[-1]] if v not in p], budget=3)
    assert result == -1 and expanded == 4


def test_rank_buckets_and_target_bootstrap():
    assert [rank_bucket(r) for r in (0, 1, 2, 3, 5, 6, 10, 11, 20, 21, 50)] == \
        ["none", "1", "2", "3-5", "3-5", "6-10", "6-10", "11-20", "11-20", "21-50", "21-50"]
    diff = np.array([1, 0, 0, 1, -1, 0, 2, 0])
    low, high = bootstrap_total(diff, reps=500, seed=0)
    assert low <= diff.sum() <= high
    assert bootstrap_total(np.zeros(5, dtype=int), reps=100, seed=0) == (0.0, 0.0)
