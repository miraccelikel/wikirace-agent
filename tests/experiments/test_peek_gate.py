import numpy as np
import pytest

from agents import IntroGreedyAgent, TitleGreedyAgent
from conftest import random_graph
from evaluate import paired_penalized_cost, run_agent
from information import TfidfInformation
from pairs import random_pairs
from peek_gate import Games, GatedPeekAgent, paired_difference
from tfidf import TfidfModel


class ConstantClassifier:
    """Stands in for the LightGBM classifier: the same probability for every state."""

    def __init__(self, probability: float):
        self.probability = probability
        self.calls = 0

    def predict(self, features, num_threads=1):
        self.calls += 1
        assert features.shape[0] == 1
        return np.array([self.probability])


@pytest.fixture
def graph():
    return random_graph(200, 1600, seed=5)


@pytest.fixture
def information(graph):
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    return TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)


def gated(information, graph, probability, theta, mode):
    log_degree = np.log1p(graph.out_degree()).astype(np.float32)
    return GatedPeekAgent(ConstantClassifier(probability), information, log_degree, theta, mode)


def paths(results):
    return [(r.path, r.peeks) for r in results]


def test_gate_closed_plays_like_never_peek_and_open_like_always_peek(graph, information):
    pairs = random_pairs(graph, 40, np.random.default_rng(0))
    never = run_agent(graph, information, TitleGreedyAgent(), pairs, 100, seed=0)
    always = run_agent(graph, information, IntroGreedyAgent(), pairs, 100, seed=0)
    closed = gated(information, graph, probability=0.1, theta=0.5, mode="all")
    opened = gated(information, graph, probability=0.9, theta=0.5, mode="all")
    assert paths(run_agent(graph, information, closed, pairs, 100, seed=0)) == paths(never)
    assert paths(run_agent(graph, information, opened, pairs, 100, seed=0)) == paths(always)
    assert closed.classifier.calls > 0  # the classifier is asked at every decision


def test_top3_mode_peeks_at_most_three_per_page(graph, information):
    pairs = random_pairs(graph, 40, np.random.default_rng(1))
    agent = gated(information, graph, probability=0.9, theta=0.5, mode="top3")
    results = run_agent(graph, information, agent, pairs, 100, seed=0)
    assert all(r.peeks <= 3 * r.clicks for r in results)
    assert sum(r.peeks for r in results) > 0


def test_paired_difference_matches_evaluate():
    rng = np.random.default_rng(0)
    a = Games(rng.integers(1, 100, 50).astype(float), rng.integers(0, 30, 50).astype(float))
    b = Games(rng.integers(1, 100, 50).astype(float), rng.integers(0, 30, 50).astype(float))

    class Result:
        def __init__(self, clicks, peeks):
            self.clicks, self.peeks, self.reached = clicks, peeks, True

    def results(games):
        return [Result(c, p) for c, p in zip(games.clicks, games.peeks, strict=True)]

    expected = paired_penalized_cost(results(a), results(b), 0.02, 100)
    assert paired_difference(a, b, 0.02) == pytest.approx(expected)
    assert a.cost(0.02) == pytest.approx(np.mean(a.clicks + 0.02 * a.peeks))
