import numpy as np
import pytest

from conftest import random_graph
from wikirace.agents import BfsAgent, GreedyTfidfAgent, RandomAgent
from wikirace.evaluate import human_missions, run_agent, summarize, summarize_games
from wikirace.graph import Graph
from wikirace.pairs import random_pairs, stratified_pairs
from wikirace.tfidf import TfidfIndex


@pytest.fixture
def graph():
    return random_graph(200, 900, seed=7)


def test_random_pairs_are_solvable_and_reproducible(graph):
    pairs = random_pairs(graph, 300, np.random.default_rng(1))
    scc = set(graph.largest_scc().tolist())
    assert all(s != t and s in scc and t in scc for s, t, _ in pairs)
    assert all(d == graph.distances_to(t)[s] for s, t, d in pairs)
    again = random_pairs(graph, 300, np.random.default_rng(1))
    assert np.array_equal(pairs.starts, again.starts) and np.array_equal(pairs.targets, again.targets)


def test_stratified_pairs_fill_each_level(graph):
    pairs = stratified_pairs(graph, per_level=20, rng=np.random.default_rng(2), levels=range(1, 5))
    assert np.bincount(pairs.distances, minlength=5)[1:].tolist() == [20, 20, 20, 20]
    assert all(d == graph.distances_to(t)[s] for s, t, d in pairs)


def test_summarize_definitions():
    lengths = np.array([3.0, 4.0, 9.0, 50.0, 2.0])
    distances = np.array([3.0, 2.0, 3.0, 2.0, 1.0])
    reached = np.array([True, True, True, False, False])
    gave_up = np.array([False, False, False, False, True])
    s = summarize("x", lengths, distances, reached, gave_up)
    # Başarılı oyunlarda ek yük: 1, 2, 3; bırakılan oyun paydadan çıkar
    assert s.success_rate == pytest.approx(3 / 4)
    assert s.mean_overhead == pytest.approx(2.0)
    assert s.median_overhead == pytest.approx(2.0)
    assert s.long_rate == pytest.approx(1 / 3)  # yalnızca 3 > 2


def test_bfs_agent_is_optimal(graph):
    pairs = random_pairs(graph, 200, np.random.default_rng(3))
    results = run_agent(graph, BfsAgent(graph), pairs, max_steps=100, seed=0)
    assert [r.length for r in results] == pairs.distances.tolist()


def test_evaluation_is_reproducible_with_same_seed(graph):
    pairs = random_pairs(graph, 100, np.random.default_rng(4))
    first = run_agent(graph, RandomAgent(), pairs, max_steps=300, seed=5, give_up_prob=0.01)
    second = run_agent(graph, RandomAgent(), pairs, max_steps=300, seed=5, give_up_prob=0.01)
    assert [r.path for r in first] == [r.path for r in second]
    other = run_agent(graph, RandomAgent(), pairs, max_steps=300, seed=6, give_up_prob=0.01)
    assert [r.path for r in first] != [r.path for r in other]


def test_greedy_beats_random_on_homophilous_graph():
    # Komşu düğümler ortak sözcük taşıyor: benzerlik hedefe doğru yol gösterir
    n = 60
    sources = [i for i in range(n)] + [i for i in range(n)]
    targets = [(i + 1) % n for i in range(n)] + [(i * 7 + 3) % n for i in range(n)]
    graph = Graph.from_edges(n, sources, targets)
    index = TfidfIndex.fit([" ".join(f"t{(i + k) % n}" for k in range(4)) for i in range(n)])
    pairs = random_pairs(graph, 200, np.random.default_rng(8))
    greedy = summarize_games("g", run_agent(graph, GreedyTfidfAgent(index, True), pairs, 500, 0), pairs.distances)
    random = summarize_games("r", run_agent(graph, RandomAgent(), pairs, 500, 0), pairs.distances)
    assert greedy.mean_overhead < random.mean_overhead


def test_human_missions_count_back_clicks_and_filter_rare_missions():
    graph = Graph.from_edges(4, [0, 1, 2, 0], [1, 2, 3, 2])
    ids = {"A": 0, "B": 1, "C": 2, "D": 3}
    paths = [
        ["A", "C", "D"],              # 2 tıklama
        ["A", "B", "<", "C", "D"],    # geri tıklama dahil 4
        ["A", "B", "C", "D"],         # 3
        ["B", "C", "D"],              # yalnızca bir kez oynanmış görev
    ]
    missions = human_missions(graph, ids, paths, min_plays=3)
    assert len(missions.lengths) == 1
    assert missions.lengths[0] == 3  # medyan(2, 4, 3)
    assert missions.pairs.distances.tolist() == [2]
    assert missions.plays.tolist() == [3]
