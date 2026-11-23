"""Phase 4: split by target, features, distance models and the threshold rule."""
import math

import numpy as np
import pytest

import distance
from agents import ThresholdAgent
from conftest import random_graph
from features import FeatureBuilder
from game import GameState, play
from information import TfidfInformation
from pairs import random_pairs
from splits import SPLITS, split_targets
from tfidf import TfidfModel


def test_split_is_a_disjoint_cover_with_requested_sizes():
    nodes = np.arange(1000) * 3
    parts = split_targets(nodes, seed=1)
    assert list(parts) == list(SPLITS)
    joined = np.concatenate(list(parts.values()))
    assert sorted(joined.tolist()) == nodes.tolist()  # each node is in exactly one split
    assert [len(p) for p in parts.values()] == [700, 150, 150]


def test_split_is_reproducible_and_depends_on_seed():
    nodes = np.arange(500)
    first, again, other = split_targets(nodes, 7), split_targets(nodes, 7), split_targets(nodes, 8)
    assert all(np.array_equal(first[s], again[s]) for s in SPLITS)
    assert not np.array_equal(first["test"], other["test"])
    # The order of the nodes does not change the result
    shuffled = split_targets(np.random.default_rng(0).permutation(nodes), 7)
    assert all(np.array_equal(first[s], shuffled[s]) for s in SPLITS)


def test_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        split_targets(np.arange(10), 0, (0.5, 0.5))


def test_pairs_never_leak_test_targets_into_training():
    graph = random_graph(300, 1500, seed=3)
    parts = split_targets(graph.largest_scc(), seed=0)
    rng = np.random.default_rng(0)
    train = random_pairs(graph, 500, rng, target_nodes=parts["train"])
    test = random_pairs(graph, 500, rng, target_nodes=parts["test"])
    assert set(train.targets.tolist()) <= set(parts["train"].tolist())
    assert set(test.targets.tolist()) <= set(parts["test"].tolist())
    assert not set(train.targets.tolist()) & set(test.targets.tolist())
    assert np.all(train.starts != train.targets)


@pytest.fixture
def setup():
    graph = random_graph(150, 900, seed=5)
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    info = TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)
    return graph, info, FeatureBuilder(graph, {"tfidf": info})


def test_feature_sets(setup):
    graph, info, builder = setup
    assert builder.names("title") == ["tfidf_title_sim", "tfidf_page_sim", "log_degree", "step"]
    assert builder.names("intro") == ["tfidf_title_sim", "tfidf_page_sim", "tfidf_intro_sim", "log_degree", "step"]
    candidates = graph.neighbors(0)
    title = builder.build(0, candidates, 7, 3, "title")
    intro = builder.build(0, candidates, 7, 3, "intro")
    assert title.shape == (len(candidates), 4) and intro.shape == (len(candidates), 5)
    np.testing.assert_allclose(intro[:, [0, 1, 3, 4]], title)  # title features are a subset of the intro features
    np.testing.assert_allclose(intro[:, 2], info.intro_scores(candidates, 7), rtol=1e-6)
    assert np.all(title[:, 3] == 3)


class DistanceSignal:
    """Information source whose scores carry the true distance: exact for intros, noisy for titles."""

    def __init__(self, graph, noise):
        self.graph = graph
        self.noise = np.random.default_rng(0).normal(0, noise, graph.n_nodes)
        self.cache = {}

    def _distance(self, candidates, target):
        if target not in self.cache:
            self.cache[target] = self.graph.distances_to(target).astype(float)
        return self.cache[target][candidates]

    def title_scores(self, candidates, target, current=-1, step=0):
        return -self._distance(candidates, target) + self.noise[candidates]

    def intro_scores(self, candidates, target, current=-1, step=0):
        return -self._distance(candidates, target)


def test_distance_pipeline_learns_and_uses_intro_information():
    graph = random_graph(200, 1000, seed=5)
    signal = DistanceSignal(graph, noise=1.0)
    builder = FeatureBuilder(graph, {"signal": signal})
    parts = split_targets(graph.largest_scc(), seed=0)
    rng = np.random.default_rng(0)
    sizes = (("train", 300), ("validation", 100), ("test", 100))
    pairs = {s: random_pairs(graph, n, rng, target_nodes=parts[s]) for s, n in sizes}
    examples = {s: distance.build_examples(builder, graph, distance.collect_states(graph, signal, p, 0), 50, 0)
                for s, p in pairs.items()}
    assert np.all(examples["train"].distance >= 0)
    models = {level: distance.train(examples["train"], examples["validation"], level, builder.names(level), 0)
              for level in ("title", "intro")}
    test = examples["test"]
    prediction = {level: m.predict(test.features[level]) for level, m in models.items()}
    metrics = distance.evaluate(test, prediction["title"], prediction["intro"], test.features["title"][:, 0], 0)
    constant = np.abs(test.distance - np.median(examples["train"].distance)).mean()
    assert metrics.title_mae < constant  # noisy title information still helps
    assert metrics.intro_mae < 0.2 < metrics.title_mae  # intro information gives the distance almost exactly
    assert metrics.mae_difference_ci[0] > 0
    assert metrics.intro_precision_at_1 > metrics.title_precision_at_1

    information = distance.ModelInformation(builder, models["title"], models["intro"])
    start, target = int(pairs["test"].starts[0]), int(pairs["test"].targets[0])
    result = play(graph, information, ThresholdAgent(math.inf), start, target, 50, np.random.default_rng(0))
    assert result.reached and result.clicks == graph.distances_to(target)[start]


def test_evaluate_counts_recall_and_precision_per_state():
    # Three states; a good link is one step closer to the target than the current page
    # state 0: current distance 3, good link = row 2. Title ranking keeps rows 0, 1 -> recall miss
    # state 1: current distance 2, good link = row 0. Title ranking keeps it and ranks it first
    # state 2: current distance 2, no good link -> the state is skipped
    examples = distance.Examples(
        features={},
        distance=np.array([4, 3, 2, 1, 3, 2, 3], dtype=np.float32),
        state=np.array([0, 0, 0, 1, 1, 2, 2]),
        target=np.array([7, 7, 7, 8, 8, 9, 9]),
        current_distance=np.array([3, 2, 2]),
    )
    title = np.array([1.0, 2.0, 3.0, 0.5, 1.5, 1.0, 2.0])
    intro = np.array([5.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0])
    baseline = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    m = distance.evaluate(examples, title, intro, baseline, seed=0, n_candidates=2)
    assert m.states == 2
    assert m.recall_at_10 == pytest.approx(0.5)
    assert m.baseline_recall_at_10 == pytest.approx(1.0)
    assert m.title_precision_at_1 == pytest.approx(0.5)
    # The intro model picks among the title model's 2 candidates: row 1 in state 0, row 4 in state 1
    assert m.intro_precision_at_1 == pytest.approx(0.0)
    assert m.title_mae == pytest.approx(np.abs(title - examples.distance).mean())


class CountingPeek:
    def __init__(self, intro):
        self.intro = intro
        self.asked = []

    def __call__(self, i):
        self.asked.append(i)
        return self.intro[i]


def state(title_scores):
    n = len(title_scores)
    return GameState(0, 1, np.arange(n), np.array(title_scores), 0, np.random.default_rng(0))


def test_threshold_zero_never_peeks():
    peek = CountingPeek([0.0, 9.0, 9.0])
    assert ThresholdAgent(0.0).act(state([-1.0, -1.0, -3.0]), peek) == 0 and peek.asked == []


def test_threshold_peeks_only_close_candidates():
    # Predicted distances 1.0, 1.1, 2.0: with τ=0.5 only the first two are peeked at
    peek = CountingPeek([-1.5, -0.5, -0.1])
    assert ThresholdAgent(0.5).act(state([-1.0, -1.1, -2.0]), peek) == 1
    assert peek.asked == [0, 1]


def test_threshold_infinite_peeks_everything():
    peek = CountingPeek([-3.0, -2.0, -1.0])
    assert ThresholdAgent(math.inf).act(state([-1.0, -2.0, -3.0]), peek) == 2
    assert peek.asked == [0, 1, 2]


def test_thresholds_are_chosen_per_cost_from_cost_free_quantities():
    from training import choose_thresholds, upgrade_table

    # τ=0 never peeks; τ=1 peeks at every step and reduces clicks
    table = {"0": {"success": 0.7, "penalized_clicks": 30.0, "peeks": 0.0},
             "1": {"success": 0.8, "penalized_clicks": 25.0, "peeks": 200.0}}
    # Break-even cost c* = 5 / 200 = 0.025
    assert choose_thresholds(table, [0.01, 0.025, 0.05]) == {"0.01": 1.0, "0.025": 0.0, "0.05": 0.0}
    # The old format (cost per c) is converted into the same quantities
    old = {"1": {"success": 0.8, "cost_0.05": 25.0 + 0.05 * 200, "cost_0.2": 25.0 + 0.2 * 200}}
    assert upgrade_table(old)["1"] == pytest.approx({"success": 0.8, "penalized_clicks": 25.0, "peeks": 200.0})
