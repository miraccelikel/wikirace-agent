"""Regression checks for the paired benchmark and HTTP body measurement."""
import gzip
from unittest.mock import MagicMock

import numpy as np
import pytest

from data import peek_cost
from graph import Graph
from learning_steps import sarsa
from learning_steps.navigation import DistanceScorer, evaluate, examples
from learning_steps.ranking import RankScorer, SemanticFeatures
from pairs import Pairs


def test_distance_priority_uses_the_shorter_route():
    graph = Graph.from_edges(4, [0, 0, 1, 2], [1, 2, 2, 3])
    model = MagicMock()
    model.predict.side_effect = lambda rows, num_threads: rows[:, 0]

    def features(candidates, current, target):
        return (target - candidates)[:, None]

    pairs = Pairs(np.array([0]), np.array([3]), np.array([2]))
    ratios, reached = evaluate(graph, features, DistanceScorer(model), pairs, 0)
    assert reached.tolist() == [True]
    assert ratios.tolist() == [1.0]


def test_summary_counts_encoded_bytes_even_without_a_transport_counter(monkeypatch):
    monkeypatch.setattr(peek_cost, "REQUEST_DELAY", 0)
    session = MagicMock()
    response = session.get.return_value.__enter__.return_value
    response.history = []
    response.headers = {"Content-Type": "application/json", "Content-Encoding": "gzip"}
    payload = gzip.compress(b'{"extract":"Text"}')
    response.raw.read.return_value = payload
    response.raw.tell.return_value = 0
    size, _ = peek_cost.measure(session, "Test", "summary")
    assert size == len(payload)
    response.raw.read.assert_called_once_with(decode_content=False)
    response.raw.read.return_value = b""
    with pytest.raises(ValueError, match="Empty response"):
        peek_cost.measure(session, "Test", "summary")


def test_ranking_groups_exclude_forced_clicks_and_demote_unreachable_nodes():
    graph = Graph.from_edges(5, [0, 0, 0, 1, 2, 2], [1, 2, 4, 3, 1, 0])
    pairs = Pairs(np.array([0, 1, 2]), np.array([3, 3, 3]), np.array([2, 1, 2]))
    data = examples(graph, lambda candidates, current, target: candidates[:, None], pairs, ranking=True)
    assert data.group == [3, 2]
    assert data.label.tolist() == [2, 1, 0, 1, 2]


def test_semantic_columns_and_highest_rank_first():
    vectors = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    features = SemanticFeatures(lambda candidates, current, target: candidates[:, None], vectors)
    assert features(np.array([1, 2]), 0, 3).tolist() == [[1, 1, 0, 0], [2, 0, 1, 0]]
    model = MagicMock()
    model.predict.side_effect = lambda rows, num_threads: rows[:, 1]
    graph = Graph.from_edges(4, [0, 0, 1, 2], [1, 2, 3, 0])
    pairs = Pairs(np.array([0]), np.array([3]), np.array([2]))
    traces = [None]
    evaluate(graph, features, RankScorer(model), pairs, 0, traces)
    assert traces == [[0, 1, 3]]


def test_revisit_filter_skips_cycles_and_stale_entries_before_td_and_dropout():
    # Node 2 is pending twice. The older copy must not hide the next real choice, node 1.
    graph = Graph.from_edges(5, [0, 0, 0, 3, 3, 2, 1], [1, 2, 3, 0, 2, 3, 4])
    agent = MagicMock()
    agent.values.side_effect = lambda rows, position: rows[..., 0]
    rng = MagicMock()
    rng.random.return_value = 0.9

    def features(candidates, current, target):
        return candidates[:, None]

    original, _, _ = sarsa.play(graph, features, agent, 0, 4, rng)
    assert original == [0, 3, 2, 3, 0, 2, 1, 4]
    sequence, reached, gave_up = sarsa.play(graph, features, agent, 0, 4, rng, give_up_prob=0.1,
                                          learn=True, max_steps=5, skip_revisits=True)
    assert sequence == [0, 3, 2, 1, 4]
    assert reached and not gave_up
    assert rng.random.call_count == 4
    assert [call.args[3] for call in agent.update.call_args_list] == [2, 1, 4, 0]


def test_revisit_filter_exhausts_unreachable_cycle_without_giving_up():
    graph = Graph.from_edges(3, [0, 1], [1, 0])
    agent = sarsa.LinearSarsa(1)
    result = sarsa.play(graph, lambda nodes, current, target: nodes[:, None], agent, 0, 2,
                        np.random.default_rng(0), max_steps=2, skip_revisits=True)
    assert result == ([0, 1], False, False)
