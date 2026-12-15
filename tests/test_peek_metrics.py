"""Phase 5 evaluation metrics (peek_metrics) and the final-test pairs (rl_evaluation)."""
import numpy as np
import pytest

from agents import OracleAgent, ThresholdAgent
from conftest import random_graph
from game import play as play_game
from information import TfidfInformation
from pairs import random_pairs
from peek_metrics import GameMetrics, agent_policy, paired_breakdown, play_measured, summary
from tfidf import TfidfModel


@pytest.fixture
def world():
    graph = random_graph(200, 1600, seed=7)
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    info = TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)
    return graph, info, random_pairs(graph, 40, np.random.default_rng(0))


def make_env(graph, info, pairs):
    pytest.importorskip("gymnasium")  # the rl extra is not installed in CI
    from peek_env import PeekEnv

    return PeekEnv(graph, info, 0.02, lambda rng: (int(pairs.starts[0]), int(pairs.targets[0])), max_clicks=100)


@pytest.mark.parametrize("make_agent", [lambda info: ThresholdAgent(0.0), lambda info: ThresholdAgent(0.2),
                                        lambda info: ThresholdAgent(np.inf), OracleAgent])
def test_game_agents_play_the_same_games_in_the_environment(world, make_agent):
    graph, info, pairs = world
    env = make_env(graph, info, pairs)
    m = play_measured(env, agent_policy(env, make_agent(info)), pairs.starts, pairs.targets)
    for i, (start, target) in enumerate(zip(pairs.starts.tolist(), pairs.targets.tolist(), strict=True)):
        result = play_game(graph, info, make_agent(info), start, target, 100, np.random.default_rng(0))
        assert (m.reached[i], m.clicks[i], m.peeks[i]) == (result.reached, result.clicks, result.peeks)


def test_decision_metrics(world):
    graph, info, pairs = world
    env = make_env(graph, info, pairs)
    never = play_measured(env, agent_policy(env, ThresholdAgent(0.0)), pairs.starts, pairs.targets)
    assert never.peeks.sum() == never.peek_pages.sum() == never.changed.sum() == 0
    assert np.all(never.decisions <= never.clicks)  # forced clicks on the target's link are not decisions

    always = play_measured(env, agent_policy(env, ThresholdAgent(np.inf)), pairs.starts, pairs.targets)
    assert np.all(always.helped + always.hurt <= always.changed)
    assert np.all(always.wasted_peeks <= always.peeks)
    assert always.changed.sum() > 0
    # Every decision with at least two candidates is a peek page for the always-peek agent
    assert np.all(always.peek_pages <= always.decisions)

    # The oracle peeks only at the candidate it clicks, and only when that is not the first one
    oracle = play_measured(env, agent_policy(env, OracleAgent(info)), pairs.starts, pairs.targets)
    np.testing.assert_array_equal(oracle.peeks, oracle.changed)
    assert oracle.wasted_peeks.sum() == 0
    s = summary(oracle, 0.02)
    assert s["wasted_peek_share"] == 0 and 0 <= s["helped_share"] <= 1


def test_paired_breakdown_parts_add_up():
    def metrics(reached, clicks, peeks):
        n = len(reached)
        zeros = np.zeros(n, dtype=np.int64)
        return GameMetrics(np.array(reached), np.array(clicks), np.array(peeks), *[zeros] * 6, max_clicks=100)

    a = metrics([True, True, False, True], [5, 7, 30, 4], [10, 0, 50, 3])
    b = metrics([True, False, True, True], [6, 40, 9, 4], [0, 2, 8, 30])
    c = 0.02
    out = paired_breakdown(a, b, c)
    assert out["difference"] == pytest.approx(out["peek_cost"] + out["clicks_both_won"] + out["outcome"])
    assert out["difference"] == pytest.approx(np.mean(a.penalized(c) - b.penalized(c)))
    # Both won games 0 and 3: clicks 5 - 6 and 4 - 4; games 1 and 2: 7 - 100 and 100 - 9
    assert out["clicks_both_won"] == pytest.approx(-1 / 4)
    assert out["outcome"] == pytest.approx((7 - 100 + 100 - 9) / 4)


def test_final_pairs_skip_the_old_test_pairs(world):
    pytest.importorskip("sb3_contrib")  # rl_evaluation plays RL models
    from rl_evaluation import final_pairs

    graph, _info, _pairs = world
    splits = {"test": np.arange(0, 200, 3)}
    old = random_pairs(graph, 300, np.random.default_rng(1), target_nodes=splits["test"], max_distance=3)
    new = final_pairs(graph, splits, 200, seed=0, max_distance=3, exclude=old)
    assert len(new) == 200 and np.all(new.distances <= 3) and np.isin(new.targets, splits["test"]).all()
    old_set = set(zip(old.starts.tolist(), old.targets.tolist(), strict=True))
    assert not old_set & set(zip(new.starts.tolist(), new.targets.tolist(), strict=True))
    again = final_pairs(graph, splits, 200, seed=0, max_distance=3, exclude=old)
    np.testing.assert_array_equal(new.starts, again.starts)


def test_round2_sets_do_not_overlap_each_other_or_the_earlier_pairs(world):
    pytest.importorskip("sb3_contrib")
    from rl_evaluation import round2_pairs, validation_halves

    graph, _info, _pairs = world
    splits = {"validation": np.arange(1, 200, 3), "test": np.arange(0, 200, 3)}
    earlier = {"validation": [random_pairs(graph, 100, np.random.default_rng(1), target_nodes=splits["validation"],
                                           max_distance=3)],
               "test": [random_pairs(graph, 100, np.random.default_rng(2), target_nodes=splits["test"],
                                     max_distance=3),
                        random_pairs(graph, 60, np.random.default_rng(3), target_nodes=splits["test"],
                                     max_distance=3)]}
    sizes = {"selection": 60, "confirmation": 60, "test": 80}
    sets = round2_pairs(graph, splits, seed=0, max_distance=3, earlier=earlier, sizes=sizes)

    def as_set(p):
        return set(zip(p.starts.tolist(), p.targets.tolist(), strict=True))

    a, b = validation_halves(splits, 0)
    assert not np.intersect1d(a, b).size and np.array_equal(np.union1d(a, b), splits["validation"])
    assert np.isin(sets["selection"].targets, a).all() and np.isin(sets["confirmation"].targets, b).all()
    assert np.isin(sets["test"].targets, splits["test"]).all()
    for key, size in sizes.items():
        assert len(sets[key]) == size and np.all(sets[key].distances <= 3)
    for key in ("selection", "confirmation"):
        assert not as_set(sets[key]) & as_set(earlier["validation"][0])
    for old in earlier["test"]:
        assert not as_set(sets["test"]) & as_set(old)
    again = round2_pairs(graph, splits, seed=0, max_distance=3, earlier=earlier, sizes=sizes)
    for key in sizes:
        np.testing.assert_array_equal(sets[key].starts, again[key].starts)


def test_thresholds_file_must_match_the_validation_pairs(tmp_path):
    import json

    pytest.importorskip("sb3_contrib")
    from rl_evaluation import THRESHOLDS, load_thresholds

    (tmp_path / THRESHOLDS).write_text(json.dumps({"pair_seed": 0, "pairs": 2000, "max_distance": 3,
                                                   "taus": {"0.03": 0.3}}))
    assert load_thresholds(tmp_path, 0, 2000, 3) == {"0.03": 0.3}
    with pytest.raises(SystemExit):
        load_thresholds(tmp_path, 1, 2000, 3)
    with pytest.raises(SystemExit):
        load_thresholds(tmp_path / "missing", 0, 2000, 3)


def test_gate_decision_averages_the_seeds_game_by_game():
    pytest.importorskip("sb3_contrib")
    from rl_evaluation import gate_decision

    def metrics(clicks, peeks):
        n = len(clicks)
        zeros = np.zeros(n, dtype=np.int64)
        return GameMetrics(np.ones(n, dtype=bool), np.array(clicks), np.array(peeks), *[zeros] * 6)

    seeds = [metrics([4, 6, 8], [10, 0, 0]), metrics([6, 6, 4], [0, 10, 0])]
    reference = metrics([5, 7, 7], [0, 0, 0])
    out = gate_decision(0.1, seeds, reference)
    # Seed average per game: 5.5, 6.5, 6; minus 5, 7, 7
    assert out["rl"] == pytest.approx(6.0) and out["reference_cost"] == pytest.approx(19 / 3)
    assert out["difference"] == pytest.approx((0.5 - 0.5 - 1) / 3)
