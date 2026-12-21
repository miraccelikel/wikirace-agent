import numpy as np
import pytest

from candidate_analysis import (
    ALL_LINKS,
    AllLinksRandomAgent,
    TieBrokenInformation,
    candidate_rates,
    in_degree_by_node_quarter,
    tie_cut_share,
)
from conftest import random_graph
from evaluate import run_agent
from graph import Graph
from pairs import random_pairs


class FixedScores:
    """Title scores given per node; intro scores are the same."""

    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float64)

    def title_scores(self, candidates, target, current=-1, step=0):
        return self.scores[candidates]

    def intro_scores(self, candidates, target, current=-1, step=0):
        return self.scores[candidates]


class CloserFirst:
    """Knows the distances: scores a link by how close it is to the target (an upper bound for any representation)."""

    def __init__(self, graph):
        self.graph = graph

    def title_scores(self, candidates, target, current=-1, step=0):
        return -self.graph.distances_to(target)[candidates].astype(np.float64)

    intro_scores = title_scores


@pytest.fixture
def graph():
    return random_graph(300, 3000, seed=3)


def test_tie_breaking_reorders_only_exact_ties():
    scores = np.array([0.0, 0.5, 0.0, 0.2, 0.0, 0.5])
    broken = TieBrokenInformation(FixedScores(scores), seed=0)
    candidates = np.arange(6)
    orders = {tuple(np.argsort(-broken.title_scores(candidates, 0), kind="stable")) for _ in range(30)}
    assert len(orders) > 1  # ties are no longer broken by position
    for order in orders:
        # The two 0.5s come first, then 0.2, then the three zeros, in some order
        assert set(order[:2]) == {1, 5} and order[2] == 3 and set(order[3:]) == {0, 2, 4}
    np.testing.assert_array_equal(broken.intro_scores(candidates, 0), scores)


def test_all_links_random_agent_plays_reproducible_games(graph):
    pairs = random_pairs(graph, 40, np.random.default_rng(0))
    agent = AllLinksRandomAgent()
    assert agent.sees_all_links
    games = run_agent(graph, FixedScores(np.arange(graph.n_nodes)), agent, pairs, 100, seed=0)
    assert len(games) == 40 and all(r.peeks == 0 for r in games)
    # Reproducible with the same seed
    again = run_agent(graph, FixedScores(np.arange(graph.n_nodes)), agent, pairs, 100, seed=0)
    assert [r.path for r in games] == [r.path for r in again]


def test_a_single_distance_aware_candidate_always_moves_closer(graph):
    # A page at distance d always has a link at distance d - 1, and the selector puts it first
    rates = candidate_rates(graph, {"uzaklık": CloserFirst(graph)}, np.random.default_rng(0), n_targets=30,
                            distances=(2, 3), n_candidates=1)
    for d in (2, 3):
        closer, further, states = rates[("uzaklık", d)]
        assert states > 0 and closer == 1.0 and further == 0.0
        assert rates[(ALL_LINKS, d)][0] < 1.0


def test_candidate_rates_rank_a_distance_aware_selector_first(graph):
    informations = {"sabit": FixedScores(np.random.default_rng(1).random(graph.n_nodes)), "uzaklık": CloserFirst(graph)}
    rates = candidate_rates(graph, informations, np.random.default_rng(0), n_targets=40, distances=(2, 3),
                            n_candidates=3)
    for d in (2, 3):
        closer_all, further_all, _ = rates[(ALL_LINKS, d)]
        closer_best, further_best, _ = rates[("uzaklık", d)]
        assert closer_best >= closer_all and further_best <= further_all
        # Every representation is measured on the same states
        assert rates[("sabit", d)][2] == rates[("uzaklık", d)][2] == rates[(ALL_LINKS, d)][2]


def test_tie_cut_share_sees_ties_only_when_scores_repeat(graph):
    constant = FixedScores(np.zeros(graph.n_nodes))
    distinct = FixedScores(np.random.default_rng(2).random(graph.n_nodes))
    assert tie_cut_share(graph, constant, np.random.default_rng(0), n_states=50) == 1.0
    assert tie_cut_share(graph, distinct, np.random.default_rng(0), n_states=50) == 0.0


def test_in_degree_by_node_quarter():
    # Nodes 0..7; every node links to node 0 and node 7 links to node 4
    sources = [1, 2, 3, 4, 5, 6, 7, 7]
    targets = [0, 0, 0, 0, 0, 0, 0, 4]
    assert in_degree_by_node_quarter(Graph.from_edges(8, sources, targets)) == [3.5, 0.0, 0.5, 0.0]
