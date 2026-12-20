import numpy as np
import pytest

from conftest import random_graph
from information import TfidfInformation
from learnability import (
    States,
    auc,
    bootstrap_auc,
    capture,
    collect,
    extended_names,
    observation_names,
    state_features,
)
from pairs import random_pairs
from tfidf import TfidfModel


@pytest.fixture
def graph():
    return random_graph(200, 1600, seed=11)


@pytest.fixture
def information(graph):
    """Homophilous texts: each node's intro carries its own and its neighbours' words; the title is one word."""
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    return TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)


def brute_force_auc(scores, labels):
    pos, neg = scores[labels], scores[~labels]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return wins / (len(pos) * len(neg))


def test_auc_matches_pairwise_counting_with_ties():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 5, 300).astype(float)  # many ties
    labels = rng.random(300) < 0.3
    assert auc(scores, labels) == pytest.approx(brute_force_auc(scores, labels))
    assert auc(np.arange(10.0), np.arange(10) >= 5) == 1.0
    assert auc(-np.arange(10.0), np.arange(10) >= 5) == 0.0
    assert np.isnan(auc(np.arange(3.0), np.zeros(3, dtype=bool)))


def test_state_features_pad_missing_candidates():
    features = state_features(np.array([-1.0, -2.0, -4.0]), np.array([3.0, 2.0, 1.0]), -2.5, 4, k=5)
    names = observation_names(5)
    assert len(features) == len(names)
    row = dict(zip(names, features.tolist(), strict=True))
    assert row["title_0"] == -1.0 and row["gap_0_1"] == 1.0 and row["gap_0_2"] == 3.0
    assert np.isnan(row["title_3"]) and np.isnan(row["gap_0_4"]) and np.isnan(row["log_degree_4"])
    assert row["candidates"] == 3 and row["page_score"] == -2.5 and row["clicks"] == 4


def test_collected_labels_are_consistent(graph, information):
    pairs = random_pairs(graph, 30, np.random.default_rng(0))
    states = collect(graph, information, {"tfidf": information}, pairs, k=5)
    assert len(states) > 30
    assert states.observation.shape == (len(states), len(observation_names(5)))
    assert states.extended.shape == (len(states), len(extended_names(["tfidf"], 5)))
    # Peeking can only help when it changes the click, and helping means a positive one-step gain
    assert not np.any(states.helps & ~states.changes)
    np.testing.assert_array_equal(states.helps, states.gain > 0)
    assert np.all(states.gain[~states.changes] == 0)
    assert set(states.game.tolist()) <= set(range(len(pairs)))
    # The first state of a game is at its start with no clicks
    assert np.all(states.observation[:, observation_names(5).index("clicks")] >= 0)


def test_states_save_and_load(tmp_path, graph, information):
    states = collect(graph, information, {"tfidf": information}, random_pairs(graph, 5, np.random.default_rng(1)))
    states.save(tmp_path / "s.npz")
    loaded = States.load(tmp_path / "s.npz")
    for name in ("observation", "extended", "gap", "changes", "helps", "gain", "game"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(states, name))


def test_capture_and_bootstrap():
    gain = np.array([3, 0, 1, -1, 0, 0, 0, 0, 0, 0])
    # Ranking by the true gain collects everything in the top 20%; the reverse ranking loses a click first
    assert capture(gain.astype(float), gain, fractions=(0.2,)) == [(0.2, 1.0)]
    assert capture(-gain.astype(float), gain, fractions=(0.1,)) == [(0.1, -0.25)]

    # Three copies of the states, each in its own 5 games of 2 states; a perfect score keeps AUC 1 in every
    # resample that has both classes
    scores = np.tile(gain.astype(float), 3)
    labels = scores > 0
    groups = np.arange(30) // 2
    boot = bootstrap_auc({"perfect": scores}, labels, groups, np.random.default_rng(0), n_boot=50)
    finite = boot["perfect"][~np.isnan(boot["perfect"])]
    assert len(finite) > 0 and np.all(finite == 1.0)
