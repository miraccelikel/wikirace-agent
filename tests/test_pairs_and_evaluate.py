import numpy as np
import pytest

from agents import BfsAgent, IntroGreedyAgent, RandomAgent, TitleGreedyAgent
from conftest import random_graph
from evaluate import human_missions, run_agent, summarize, summarize_games
from graph import Graph
from information import TfidfInformation
from pairs import random_pairs, stratified_pairs
from tfidf import TfidfModel


@pytest.fixture
def graph():
    return random_graph(200, 900, seed=7)


@pytest.fixture
def information(graph):
    """Each node's intro carries its own and its neighbours' words (homophily); the title is one word."""
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    return TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)


def test_random_pairs_are_solvable_and_reproducible(graph):
    pairs = random_pairs(graph, 300, np.random.default_rng(1))
    scc = set(graph.largest_scc().tolist())
    assert all(s != t and s in scc and t in scc for s, t, _ in pairs)
    assert all(d == graph.distances_to(t)[s] for s, t, d in pairs)
    again = random_pairs(graph, 300, np.random.default_rng(1))
    assert np.array_equal(pairs.starts, again.starts) and np.array_equal(pairs.targets, again.targets)


def test_random_pairs_with_a_distance_limit_keep_only_short_paths(graph):
    targets = graph.largest_scc()[:40]
    pairs = random_pairs(graph, 200, np.random.default_rng(2), target_nodes=targets, max_distance=2)
    assert len(pairs) == 200
    assert pairs.distances.max() <= 2 and set(pairs.targets.tolist()) <= set(targets.tolist())
    assert all(d == graph.distances_to(t)[s] for s, t, d in pairs)
    # Short pairs are those of unrestricted random pairs that are short, in the order they are drawn
    unrestricted = random_pairs(graph, 200, np.random.default_rng(2), target_nodes=targets)
    short = unrestricted.distances <= 2
    assert np.array_equal(pairs.starts[: short.sum()], unrestricted.starts[short])


def test_stratified_pairs_fill_each_level(graph):
    pairs = stratified_pairs(graph, per_level=20, rng=np.random.default_rng(2), levels=range(1, 5))
    assert np.bincount(pairs.distances, minlength=5)[1:].tolist() == [20, 20, 20, 20]
    assert all(d == graph.distances_to(t)[s] for s, t, d in pairs)


def test_summarize_definitions():
    clicks = np.array([3.0, 4.0, 9.0, 50.0, 2.0])
    peeks = np.array([0.0, 10.0, 20.0, 5.0, 0.0])
    distances = np.array([3.0, 2.0, 3.0, 2.0, 1.0])
    reached = np.array([True, True, True, False, False])
    gave_up = np.array([False, False, False, False, True])
    s = summarize("x", clicks, peeks, distances, reached, gave_up, costs=[0.5])
    # Successful games: clicks 3, 4, 9; overhead 1, 2, 3; the abandoned game leaves the denominator
    assert s.success_rate == pytest.approx(3 / 4)
    assert s.mean_clicks == pytest.approx(16 / 3)
    assert s.mean_peeks == pytest.approx(10.0)
    assert s.mean_costs[0.5] == pytest.approx((3 + 4 + 9 + 0.5 * 30) / 3)
    assert s.mean_overhead == pytest.approx(2.0)
    assert s.median_overhead == pytest.approx(2.0)
    assert s.long_rate == pytest.approx(1 / 3)  # only 3 > 2


def test_bfs_agent_is_optimal(graph, information):
    pairs = random_pairs(graph, 200, np.random.default_rng(3))
    results = run_agent(graph, information, BfsAgent(graph), pairs, max_clicks=100, seed=0)
    assert [r.clicks for r in results] == pairs.distances.tolist()
    assert all(r.peeks == 0 for r in results)


def test_evaluation_is_reproducible_with_same_seed(graph, information):
    pairs = random_pairs(graph, 100, np.random.default_rng(4))
    first = run_agent(graph, information, RandomAgent(), pairs, max_clicks=50, seed=5)
    second = run_agent(graph, information, RandomAgent(), pairs, max_clicks=50, seed=5)
    assert [r.path for r in first] == [r.path for r in second]
    other = run_agent(graph, information, RandomAgent(), pairs, max_clicks=50, seed=6)
    assert [r.path for r in first] != [r.path for r in other]


def test_peeking_helps_on_homophilous_graph(graph, information):
    # Intros carry neighbourhood information, so the always-peek agent should win more games
    pairs = random_pairs(graph, 300, np.random.default_rng(8))
    title = summarize_games("t", run_agent(graph, information, TitleGreedyAgent(), pairs, 50, 0), pairs.distances)
    intro = summarize_games("i", run_agent(graph, information, IntroGreedyAgent(), pairs, 50, 0), pairs.distances)
    assert title.mean_peeks == 0 and intro.mean_peeks > 0
    assert intro.success_rate > title.success_rate


def test_human_missions_count_back_clicks_and_filter_rare_missions():
    graph = Graph.from_edges(4, [0, 1, 2, 0], [1, 2, 3, 2])
    ids = {"A": 0, "B": 1, "C": 2, "D": 3}
    paths = [
        ["A", "C", "D"],              # 2 clicks
        ["A", "B", "<", "C", "D"],    # 4 including the back click
        ["A", "B", "C", "D"],         # 3
        ["B", "C", "D"],              # mission played only once
    ]
    missions = human_missions(graph, ids, paths, min_plays=3)
    assert len(missions.clicks) == 1
    assert missions.clicks[0] == 3  # median(2, 4, 3)
    assert missions.pairs.distances.tolist() == [2]
    assert missions.plays.tolist() == [3]
    assert missions.summary().mean_peeks == 0


def test_paired_comparison_and_break_even_cost():
    from evaluate import paired
    from game import GameResult

    def result(clicks, peeks, reached):
        return GameResult(0, 1, list(range(clicks + 1)), peeks, reached)

    title = [result(5, 0, True), result(6, 0, True), result(10, 0, False)]
    intro = [result(3, 20, True), result(4, 20, True), result(7, 30, True)]
    p = paired(title, intro)
    assert (p.only_a, p.only_b, p.both) == (0, 1, 2)
    assert p.clicks_a == pytest.approx(5.5) and p.clicks_b == pytest.approx(3.5)
    assert p.peeks_b == pytest.approx(20)
    # 5.5 + c·0 = 3.5 + c·20  =>  c* = 0.1
    assert p.break_even_cost == pytest.approx(0.1)


def test_oracle_follows_intro_greedy_with_fewer_peeks(graph, information):
    from agents import OracleAgent

    pairs = random_pairs(graph, 150, np.random.default_rng(9))
    intro = run_agent(graph, information, IntroGreedyAgent(), pairs, 50, 0)
    oracle = run_agent(graph, information, OracleAgent(information), pairs, 50, 0)
    assert [r.path for r in oracle] == [r.path for r in intro]
    assert all(o.peeks <= i.peeks for o, i in zip(oracle, intro, strict=True))
    assert sum(o.peeks for o in oracle) < sum(i.peeks for i in intro)


def test_paired_penalized_cost_counts_lost_games_and_their_peeks():
    from evaluate import paired_penalized_cost
    from game import GameResult

    def result(clicks, peeks, reached):
        return GameResult(0, 1, list(range(clicks + 1)), peeks, reached)

    a = [result(3, 10, True), result(7, 20, False)]  # penalized at c = 0.1: 4 and 100 + 2
    b = [result(5, 0, True), result(4, 0, True)]  # 5 and 4
    mean, half = paired_penalized_cost(a, b, c=0.1, failure_clicks=100)
    assert mean == pytest.approx((-1 + 98) / 2)
    assert half == pytest.approx(1.96 * (99 / np.sqrt(2)) / np.sqrt(2))
