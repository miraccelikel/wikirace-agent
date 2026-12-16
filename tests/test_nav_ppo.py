"""PPO pilot plumbing (nav_ppo) on small hand-made graphs and fake counters. No model is trained here."""
import numpy as np
import pytest

from conftest import random_graph
from nav_env import NavCore, decision_features, observation
from nav_ppo import (
    CHECKPOINTS,
    DECISION_COLUMNS,
    GAME_COLUMNS,
    N_ENVS,
    N_STEPS,
    PPO_SETTINGS,
    STRATA,
    TaskStream,
    checkpoint_due,
    choose_checkpoint,
    first_click_rule,
    seed_mean,
)


class Table:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def title_scores(self, candidates, target, current=-1, step=0):
        return self.values[np.asarray(candidates)]


def world_of(graph, seed=0):
    rng = np.random.default_rng(seed)
    n = graph.n_nodes
    return {"graph": graph, "ranking": Table(rng.random(n)), "bilge": Table(rng.random(n)),
            "phase4": Table(-4 * rng.random(n))}


def pool_of(graph, n_targets=6, seed=0):
    rng = np.random.default_rng(seed)
    nodes = graph.largest_scc()
    starts, targets, distances, strata = [], [], [], []
    while len(starts) < 4 * n_targets:
        s, t = (int(x) for x in rng.choice(nodes, 2, replace=False))
        d = int(graph.distances_to(t)[s])
        label = "5+" if d >= 5 else str(d)
        if d >= 2 and strata.count(label) < n_targets:
            starts.append(s), targets.append(t), distances.append(d), strata.append(label)
        if len(set(strata)) < 4 and len(starts) > 200:
            break
    return {"starts": np.array(starts), "targets": np.array(targets), "distances": np.array(distances),
            "strata": np.array(strata)}


def test_checkpoints_follow_completed_optimisations():
    rollout = N_ENVS * N_STEPS
    epochs = PPO_SETTINGS["n_epochs"]
    due = {k: checkpoint_due(k * rollout, k * epochs, epochs) for k in range(151)}
    assert {k: v for k, v in due.items() if v} == {25: "050k", 50: "100k", 100: "200k"}
    assert CHECKPOINTS[150] == "300k" and due[150] is None  # written after learn() returns
    with pytest.raises(RuntimeError):
        checkpoint_due(25 * rollout, 25 * epochs - 1, epochs)  # an optimisation still running
    with pytest.raises(RuntimeError):
        checkpoint_due(25 * rollout + 4, 25 * epochs, epochs)


def test_checkpoint_choice_guard_ties_and_failure():
    rows = [{"name": "050k", "order": 0, "spl": 0.46, "success": 0.70, "success_diff": -0.05},
            {"name": "100k", "order": 1, "spl": 0.45, "success": 0.78, "success_diff": 0.00},
            {"name": "200k", "order": 2, "spl": 0.45, "success": 0.79, "success_diff": 0.01},
            {"name": "300k", "order": 3, "spl": 0.45, "success": 0.79, "success_diff": 0.01}]
    pick = choose_checkpoint(rows)
    assert pick["chosen"] == "200k" and pick["passed_success_guard"]  # 050k fails the guard; tie -> earlier
    assert choose_checkpoint(rows[:2])["chosen"] == "100k"
    edge = [{"name": "a", "order": 0, "spl": 0.5, "success": 0.7, "success_diff": -0.02}]
    assert choose_checkpoint(edge)["passed_success_guard"]  # the bound itself is allowed
    failed = choose_checkpoint([dict(r, success_diff=-0.03) for r in rows])
    assert failed == {"chosen": "300k", "passed_success_guard": False, "reason": failed["reason"]}


def test_seed_mean_and_first_click_rule():
    assert seed_mean([[1.0, 0.0], [0.0, 0.0], [0.5, 0.3]]).tolist() == pytest.approx([0.5, 0.1])
    with pytest.raises(ValueError):
        seed_mean([1.0, 2.0])
    calls = []

    def decide():
        calls.append(1)
        return 1

    assert first_click_rule(0, decide) == 1 and first_click_rule(3, decide) == 0 and len(calls) == 1


def test_task_stream_is_balanced_reproducible_and_separate_per_environment():
    pool = {"starts": np.arange(12), "targets": np.arange(12) + 100, "distances": np.repeat([2, 3, 4, 6], 3),
            "strata": np.repeat(STRATA, 3)}
    a = TaskStream(pool["starts"], pool["targets"], pool["distances"], pool["strata"], seed=0, env_index=0)
    b = TaskStream(pool["starts"], pool["targets"], pool["distances"], pool["strata"], seed=0, env_index=0)
    c = TaskStream(pool["starts"], pool["targets"], pool["distances"], pool["strata"], seed=0, env_index=1)
    ta, tb, tc = ([s() for _ in range(40)] for s in (a, b, c))
    assert ta == tb and ta != tc
    for block in range(10):
        d = sorted(min(t[2], 5) for t in ta[4 * block:4 * block + 4])
        assert d == [2, 3, 4, 5]  # one task of every stratum in each block
    assert a.plays.sum() == 40
    with pytest.raises(ValueError):
        TaskStream([1], [2], [2], ["2"], 0, 0)


def test_vector_env_matches_single_games_with_automatic_reset():
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.vec_env import DummyVecEnv

    from nav_ppo import make_env_fns

    graph = random_graph(120, 700, seed=11)
    world = world_of(graph, 1)
    pool = pool_of(graph, 5, 2)
    venv = DummyVecEnv(make_env_fns(world, pool, seed=3, n_envs=2))
    obs = venv.reset()
    assert obs.shape == (2, 12) and obs.dtype == np.float32
    finals = 0
    for _ in range(300):
        obs, rewards, dones, infos = venv.step(np.array([0, 1]))
        assert np.isfinite(obs).all()
        for i, done in enumerate(dones):
            if done:
                finals += 1
                assert "terminal_observation" in infos[i] and not infos[i].get("TimeLimit.truncated", False)
                env = venv.envs[i]
                # the returned observation already belongs to the next game: it is that game's first decision
                assert np.array_equal(obs[i], observation(decision_features(env.core.pending)))
            else:
                assert rewards[i] == 0.0
    assert finals > 0
    # replay every recorded game with a fresh single core and the same fixed action
    for i, env in enumerate(venv.envs):
        finished, free = env.drain()
        assert len(finished) == env.n_finished and len(free) == env.n_decisionless
        assert env.drain() == ([], [])
        core = NavCore(world["graph"], world["ranking"], world["bilge"], world["phase4"])
        for r in finished + free:
            point = core.reset(r["start"], r["target"])
            while point is not None:
                point = core.step(i)
            assert (core.reached, core.clicks, core.policy_steps) == (r["reached"], r["clicks"], r["policy_steps"])
            d0 = r["d0"]
            assert r["r2"] == pytest.approx(core.reached * d0 / max(d0, core.clicks))
            assert r["a1_first"] + r["a1_later"] == (core.policy_steps if i == 1 else 0)


class StubModel:
    """Deterministic stand-in for a PPO model: a1 when the Bilge gap is large (observation index 5)."""

    def predict(self, obs, deterministic=True):
        assert deterministic
        return np.int64(obs[5] > 0.2), None


def test_evaluation_counts_every_task_once_and_ppo_first_shares_the_start_decision(tmp_path):
    import nav_ppo
    import nav_pre_rl

    graph = random_graph(150, 1200, seed=8)
    nav_pre_rl._WORLD.update(world_of(graph, 4))
    nav_ppo._MODELS["stub"] = StubModel()
    pool = pool_of(graph, 6, 5)

    class Serial:
        map = staticmethod(map)

    full = nav_ppo.evaluate(Serial, "stub", "full", pool, tmp_path / "full.npz")
    first = nav_ppo.evaluate(Serial, "stub", "first", pool, tmp_path / "first.npz")
    n4 = nav_ppo.evaluate(Serial, None, "full", pool, tmp_path / "n4.npz")
    col = {m: {c: g[:, i] for i, c in enumerate(GAME_COLUMNS)} for m, g in (("full", full), ("first", first),
                                                                                ("n4", n4))}
    n = len(pool["starts"])
    for m in col.values():
        assert m["game"].tolist() == list(range(n))
    assert np.array_equal(col["full"]["first_action"], col["first"]["first_action"])
    assert (col["first"]["a1_later"] == 0).all() and (col["n4"]["a1_first"] + col["n4"]["a1_later"] == 0).all()
    assert (col["first"]["model_calls"] <= 1).all() and (col["n4"]["model_calls"] == 0).all()
    same = col["full"]["a1_later"] == 0
    for k in ("reached", "clicks", "policy_steps"):
        assert np.array_equal(col["full"][k][same], col["first"][k][same])
    with np.load(tmp_path / "first.npz") as z:
        assert list(z["decision_columns"]) == list(DECISION_COLUMNS)
    with pytest.raises(SystemExit):
        nav_ppo.evaluate(Serial, "stub", "full", pool, tmp_path / "full.npz")
    nav_ppo._MODELS.clear()
    nav_pre_rl._WORLD.clear()


def test_evaluation_keeps_a_decision_free_last_task(tmp_path):
    import nav_ppo
    import nav_pre_rl
    from graph import Graph

    graph = Graph.from_edges(6, [0, 0, 1, 3, 2, 4], [1, 2, 3, 5, 5, 0])
    nav_pre_rl._WORLD.update(graph=graph, ranking=Table([0, 0.9, 0.1, 0, 0, 0]), bilge=Table([0, 0.1, 0.9, 0, 0, 0]),
                             phase4=Table(np.zeros(6)))
    nav_ppo._MODELS["stub"] = StubModel()

    class Serial:
        map = staticmethod(map)

    pool = {"starts": np.array([0, 3]), "targets": np.array([5, 5]), "distances": np.array([2, 1])}
    games = nav_ppo.evaluate(Serial, "stub", "full", pool, tmp_path / "e.npz")
    g = {c: games[:, i] for i, c in enumerate(GAME_COLUMNS)}
    assert g["game"].tolist() == [0, 1] and g["policy_steps"].tolist() == [1, 0] and g["reached"].tolist() == [1, 1]
    assert g["first_action"].tolist()[1] == -1 and g["model_calls"].tolist() == [1, 0]
    nav_ppo._MODELS.clear()
    nav_pre_rl._WORLD.clear()
