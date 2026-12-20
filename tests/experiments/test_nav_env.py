"""The step-wise G1 core for the binary a0/a1 decision (nav_env) and its Gymnasium adapter (nav_gym), on small
hand-made graphs. Fixed actions only; nothing is trained."""
import numpy as np
import pytest

from conftest import random_graph
from graph import Graph
from nav_env import FEATURES, NavCore, decision_features, fixed_policy, observation, play_core
from nav_game import play
from nav_pre_rl import SwitchPolicy


class Table:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def title_scores(self, candidates, target, current=-1, step=0):
        return self.values[np.asarray(candidates)]


def graph_of(n, edges):
    s, t = zip(*edges, strict=True)
    return Graph.from_edges(n, list(s), list(t))


def core_of(graph, rank, bilge, est=None, budget=100, **kw):
    phase4 = Table(-np.asarray(est if est is not None else np.full(graph.n_nodes, 2.0)))
    return NavCore(graph, Table(rank), Table(bilge), phase4, budget=budget, **kw)


# 0 -> {1, 2}; ranking prefers 1, Bilge prefers 2: a disagreement at the start
# 1 -> 3 -> 5 (target), 2 -> 5 ; 4 isolated
FORK = [(0, 1), (0, 2), (1, 3), (3, 5), (2, 5), (4, 0)]


def test_disagreement_actions_and_the_automatic_target_click():
    g = graph_of(6, FORK)
    rank, bilge = [0, 0.9, 0.1, 0, 0, 0], [0, 0.1, 0.9, 0, 0, 0]
    core = core_of(g, rank, bilge)
    point = core.reset(0, 5)
    assert point is not None and point.clicks == 0 and point.a1 == 1 and list(point.candidates) == [1, 2]
    assert core.step(1) is None  # a1 = node 2, whose link to the target is clicked automatically
    assert (core.reached, core.reason, core.clicks, core.policy_steps, core.forward_choices) == (True, "reached",
                                                                                                 2, 1, 1)
    assert core.path == [0, 2, 5]
    point = core.reset(0, 5)  # a repeated reset starts from scratch
    assert core.step(0) is None and core.path == [0, 1, 3, 5] and core.clicks == 3
    assert (core.policy_steps, core.forward_choices) == (1, 2)  # 1 -> 3 is an agreement inside the core
    with pytest.raises(RuntimeError):
        core.step(0)
    core.reset(0, 5)
    with pytest.raises(ValueError):
        core.step(2)


def test_direct_target_single_candidate_and_games_without_any_decision():
    g = graph_of(6, FORK)
    core = core_of(g, [0] * 6, [0] * 6)
    assert core.reset(3, 5) is None and (core.reached, core.clicks, core.policy_steps) == (True, 1, 0)
    assert core.reset(1, 5) is None and core.path == [1, 3, 5] and core.forward_choices == 1  # single candidate
    # equal ranking scores keep the node order and equal Bilge scores keep the ranking order: an agreement
    assert core.reset(0, 5) is None and core.path == [0, 1, 3, 5]
    assert core.reset(4, 5) is None and core.reached  # only agreements from the start to the target
    lost = graph_of(4, [(0, 1), (1, 2)])
    core = core_of(lost, [0] * 4, [0] * 4)
    assert core.reset(0, 3) is None and (core.reached, core.reason, core.clicks) == (False, "dead_end", 2)
    assert core.reset(3, 0) is None and core.reason == "no_options"


def test_first_decision_after_agreements_and_an_automatic_chain_between_decisions():
    # 0 -> 1 (agreement) -> {2, 3} decision; 3 -> 4 (agreement) -> {5, 6} decision; 6 -> 7 target
    g = graph_of(8, [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5), (4, 6), (6, 7), (2, 0), (5, 0)])
    rank = [0, 0, 0.9, 0.1, 0, 0.9, 0.1, 0]
    bilge = [0, 0, 0.1, 0.9, 0, 0.1, 0.9, 0]
    core = core_of(g, rank, bilge)
    first = core.reset(0, 7)
    assert first.clicks == 1 and first.current == 1
    second = core.step(1)
    assert second.current == 4 and second.clicks == 3  # 3 -> 4 was clicked inside the core
    assert core.step(1) is None and core.path == [0, 1, 3, 4, 6, 7] and core.clicks == 5
    assert (core.policy_steps, core.forward_choices) == (2, 4)


def test_visited_links_are_never_offered_again():
    # 0 -> {1, 2}; 1 -> {0, 2, 3}; after 0 -> 1 only 2 and 3 remain
    g = graph_of(5, [(0, 1), (0, 2), (1, 0), (1, 2), (1, 3), (3, 4), (2, 3)])
    rank, bilge = [0.99, 0.9, 0.1, 0.5, 0], [0.99, 0.1, 0.9, 0.2, 0]
    core = core_of(g, rank, bilge)
    core.reset(0, 4)
    core.step(0)  # to 1
    assert core.pending is not None and set(core.pending.candidates.tolist()) == {2, 3}


def test_click_limit_success_on_the_last_click_and_budget_loss():
    chain = graph_of(12, [(i, i + 1) for i in range(11)])
    core = core_of(chain, [0] * 12, [0] * 12, budget=5)
    assert core.reset(0, 5) is None and (core.reached, core.clicks) == (True, 5)  # the 5th (last) click reaches it
    assert core.reset(0, 6) is None and (core.reached, core.reason, core.clicks) == (False, "budget", 5)
    assert core.reset(0, 4) is None and (core.reached, core.clicks) == (True, 4)
    long_chain = graph_of(103, [(i, i + 1) for i in range(102)])
    core = core_of(long_chain, [0] * 103, [0] * 103)  # the real limit of 100 clicks
    assert core.reset(0, 99) is None and (core.reached, core.clicks) == (True, 99)
    assert core.reset(0, 100) is None and (core.reached, core.reason, core.clicks) == (True, "reached", 100)
    assert core.reset(0, 101) is None and (core.reached, core.reason, core.clicks) == (False, "budget", 100)


def test_features_and_observation():
    g = graph_of(6, FORK)
    seen = []
    core = core_of(g, [0, 0.9, 0.1, 0, 0, 0], [0, 0.2, 0.7, 0, 0, 0], est=[0, 1.5, 3, 0, 0, 0],
                   on_choice=seen.append)
    point = core.reset(0, 5)
    raw = dict(zip(FEATURES, decision_features(point), strict=True))
    assert raw == pytest.approx({"estimate": 1.5, "lr_gap12": 0.8, "lr_gap_a0_a1": 0.8, "bilge_a0": 0.2,
                                 "bilge_a1": 0.7, "bilge_gap": 0.5, "a1_lr_rank": 1, "a0_bilge_rank": 1,
                                 "first_click": 1, "clicks": 0, "n_links": 2, "n_candidates": 2})
    obs = observation(decision_features(point))
    assert obs.dtype == np.float32 and obs.shape == (len(FEATURES),) and np.isfinite(obs).all()
    core.step(0)
    assert len(seen) == 2 and seen[1].agree  # the hook also sees the agreement at node 1


def test_the_core_replays_the_old_engine_for_fixed_policies():
    graph = random_graph(150, 1200, seed=4)
    rng = np.random.default_rng(1)
    rank, bilge, est = rng.random(150), rng.random(150), 4 * rng.random(150)
    core = core_of(graph, rank, bilge, est)
    nodes = graph.largest_scc()
    for kind, mode in (("a0", "a0"), ("a1", "a1"), ("threshold", "threshold")):
        for g in range(20):
            s, t = (int(x) for x in np.random.default_rng(g).choice(nodes, 2, replace=False))
            old = play(graph, Table(rank), SwitchPolicy(Table(bilge), Table(-est), mode, tau=2.0), s, t, "g1", 100,
                       10)
            play_core(core, fixed_policy(kind, 2.0), s, t)
            assert (core.path, core.clicks, core.reached, core.reason, core.forward_choices) == (
                old.path, old.clicks, old.reached, old.reason, old.decisions)


def test_first_click_policy_switches_only_at_the_start():
    policy = fixed_policy("first_click", 2.0)

    class P:
        def __init__(self, clicks, estimate):
            self.clicks, self.estimate = clicks, estimate

    assert [policy(P(0, 1.0)), policy(P(0, 2.0)), policy(P(0, 2.1)), policy(P(1, 0.5))] == [1, 1, 0, 0]
    with pytest.raises(ValueError):
        fixed_policy("threshold")


# --- Gymnasium adapter ---------------------------------------------------------------------------------------------
def test_gym_terminal_reward_terminated_and_no_d0_leak():
    gym = pytest.importorskip("gymnasium")
    from nav_gym import BinaryNavEnv

    g = graph_of(6, FORK)
    rank, bilge = [0, 0.9, 0.1, 0, 0, 0], [0, 0.1, 0.9, 0, 0, 0]
    runs = []
    for d0 in (2, 3):  # an artificial d0: only the terminal reward may change
        env = BinaryNavEnv(core_of(g, rank, bilge), [(0, 5, d0)])
        obs, info = env.reset(seed=0)
        assert isinstance(env.action_space, gym.spaces.Discrete) and env.action_space.n == 2
        assert info == {}
        obs2, reward, terminated, truncated, info = env.step(0)
        assert (terminated, truncated) == (True, False) and "d0" not in info
        runs.append((obs.tolist(), obs2.tolist(), reward))
    assert runs[0][:2] == runs[1][:2]
    assert runs[0][2] == pytest.approx(2 / 3) and runs[1][2] == pytest.approx(1.0)  # 3 clicks: S d0 / max(d0, L)


def test_gym_skips_decision_free_games_and_stops_on_a_finite_list():
    pytest.importorskip("gymnasium")
    from nav_gym import BinaryNavEnv, TasksExhausted

    g = graph_of(6, FORK)
    rank, bilge = [0, 0.9, 0.1, 0, 0, 0], [0, 0.1, 0.9, 0, 0, 0]
    env = BinaryNavEnv(core_of(g, rank, bilge), [(3, 5, 1), (1, 5, 2), (0, 5, 2)])
    env.reset()  # the first two tasks need no decision: recorded, not returned
    assert [r["reached"] for r in env.decisionless] == [True, True] and env.decisionless[1]["clicks"] == 2
    assert all(r["policy_steps"] == 0 for r in env.decisionless)
    _, reward, terminated, _, _ = env.step(1)
    assert terminated and reward == pytest.approx(1.0) and len(env.finished) == 1
    with pytest.raises(TasksExhausted):
        env.reset()
    only_free = BinaryNavEnv(core_of(g, rank, bilge), [(3, 5, 1), (1, 5, 2)])
    with pytest.raises(TasksExhausted):  # every task decision-free: no endless loop
        only_free.reset()
    assert len(only_free.decisionless) == 2
    sampler = BinaryNavEnv(core_of(g, rank, bilge), lambda rng: (3, 5, 1), max_skips=5)
    with pytest.raises(RuntimeError, match="consecutive"):
        sampler.reset(seed=0)
    with pytest.raises(RuntimeError):
        BinaryNavEnv(core_of(g, rank, bilge), [(0, 5, 2)]).step(0)


def test_runner_chunk_records_actions_and_checks_paths_against_the_old_engine():
    import nav_pre_rl
    from nav_rl_prep import CHOICE_COLUMNS, GAME_COLUMNS, _play_chunk

    graph = random_graph(150, 1200, seed=6)
    rng = np.random.default_rng(2)
    nav_pre_rl._WORLD.update(graph=graph, ranking=Table(rng.random(150)), bilge=Table(rng.random(150)),
                             phase4=Table(-4 * rng.random(150)))
    nodes = graph.largest_scc()
    pairs = [tuple(int(x) for x in np.random.default_rng(100 + g).choice(nodes, 2, replace=False)) for g in range(8)]
    for kind in ("threshold", "first_click"):
        games, rows = _play_chunk((kind, 2.0, list(range(8)), [p[0] for p in pairs], [p[1] for p in pairs], True))
        g = {c: np.array([r[i] for r in games]) for i, c in enumerate(GAME_COLUMNS)}
        col = {c: np.array([r[i] for r in rows]) for i, c in enumerate(CHOICE_COLUMNS)}
        disagree = col["agree"] == 0
        assert (col["action"][~disagree] == 0).all()
        assert np.array_equal(np.bincount(col["game"].astype(int), weights=disagree, minlength=8), g["policy_steps"])
        assert np.array_equal(g["a1_first"] + g["a1_later"],
                              np.bincount(col["game"].astype(int), weights=col["action"], minlength=8))
        if kind == "threshold":
            assert (g["path_checked"] == 1).all() and (g["path_equal"] == 1).all()
            assert np.array_equal(col["action"][disagree], (col["estimate"][disagree] <= 2.0).astype(float))
        else:
            assert (g["path_checked"] == 0).all() and (g["a1_later"] == 0).all()
    nav_pre_rl._WORLD.clear()


def test_adapter_chunk_with_fixed_actions_matches_the_core():
    pytest.importorskip("gymnasium")
    import nav_pre_rl
    from nav_rl_prep import _adapter_chunk, _play_chunk

    graph = random_graph(150, 1200, seed=8)
    rng = np.random.default_rng(3)
    nav_pre_rl._WORLD.update(graph=graph, ranking=Table(rng.random(150)), bilge=Table(rng.random(150)),
                             phase4=Table(-4 * rng.random(150)))
    nodes = graph.largest_scc()
    pairs = [tuple(int(x) for x in np.random.default_rng(200 + g).choice(nodes, 2, replace=False)) for g in range(8)]
    starts, targets = [p[0] for p in pairs], [p[1] for p in pairs]
    d0 = [int(graph.distances_to(t)[s]) for s, t in pairs]
    for kind in ("a0", "threshold"):
        rows, nonterminal, flags = _adapter_chunk((kind, 2.0, list(range(8)), starts, targets, d0))
        games, _ = _play_chunk((kind, 2.0, list(range(8)), starts, targets, False))
        assert nonterminal == 0.0 and flags and sorted(rows) == list(range(8))
        for g in games:
            assert rows[g[0]][:3] == [g[1], g[3], g[5]]  # reached, clicks, policy steps
    nav_pre_rl._WORLD.clear()


def test_reward_check_fails_on_a_broken_reward():
    from nav_rl_prep import reward_check

    reached, d0, clicks = np.array([1, 1, 0]), np.array([2, 3, 4]), np.array([2, 5, 100])
    assert reward_check(reached, d0, clicks)
    assert not reward_check(reached, d0, clicks, reward=lambda s, d, c: s * d / np.maximum(d, c) + 1e-6)
    assert not reward_check(reached, d0, clicks, reward=lambda s, d, c: np.full(len(d), np.nan))
    assert not reward_check(reached, d0, clicks, reward=lambda s, d, c: (s * d / np.maximum(d, c))[:2])


def test_task_check_uses_real_start_and_target_nodes():
    from nav_metrics import task_id
    from nav_rl_prep import task_check

    class Old:
        task = np.array([task_id(1, 9), task_id(2, 9), task_id(3, 8)])
        target = np.array([9, 9, 8])
        d = np.array([2, 3, 2])

    assert all(task_check([1, 2, 3], [9, 9, 8], [2, 3, 2], Old).values())
    swapped = task_check([2, 1, 3], [9, 9, 8], [2, 3, 2], Old)  # starts exchanged within the same target
    assert not swapped["task_ids"] and swapped["targets"] and swapped["d0"]
    assert not task_check([1, 1, 3], [9, 9, 8], [2, 3, 2], Old)["unique"]


def test_read_choices_old_and_new_layouts():
    from nav_rl_prep import CHOICE_COLUMNS, read_choices

    assert CHOICE_COLUMNS.count("clicks") == 1
    new = {"choice_columns": np.array(["game", "clicks", "action"]), "choices": np.array([[0, 3, 1.0]])}
    assert read_choices(new)["clicks"].tolist() == [3]
    old = {"choice_columns": np.array(["game", "clicks", "action", "clicks"]), "choices": np.array([[0, 3, 1, 3.0]])}
    assert list(read_choices(old)) == ["game", "clicks", "action"]
    bad = {"choice_columns": old["choice_columns"], "choices": np.array([[0, 3, 1, 4.0]])}
    with pytest.raises(ValueError):
        read_choices(bad)
