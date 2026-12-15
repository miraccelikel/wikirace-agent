"""Phase 5 RL agent (rl_agent); skipped where the rl extra is not installed."""
import numpy as np
import pytest

pytest.importorskip("sb3_contrib")

import gymnasium as gym  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from agents import ThresholdAgent  # noqa: E402
from candidate_policy import CandidateNetwork, CandidatePolicy  # noqa: E402
from conftest import random_graph  # noqa: E402
from game import play as play_game  # noqa: E402
from information import TfidfInformation  # noqa: E402
from pairs import random_pairs  # noqa: E402
from peek_env import PeekEnv, feature_scaling  # noqa: E402
from rl_agent import behaviour_cloning, demonstrations, play, pool_sampler, threshold_expert  # noqa: E402
from tfidf import TfidfModel  # noqa: E402


@pytest.fixture
def world():
    graph = random_graph(200, 1600, seed=7)
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    info = TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)
    pairs = random_pairs(graph, 30, np.random.default_rng(0))
    return graph, info, pairs


def make_env(graph, info, pairs, c=0.02, seed=0):
    return PeekEnv(graph, info, c, pool_sampler(pairs.starts, pairs.targets), max_clicks=100, seed=seed)


@pytest.mark.parametrize("tau", [0.0, 0.05, 0.2, np.inf])
def test_threshold_expert_plays_the_threshold_agents_games(world, tau):
    graph, info, pairs = world
    env = make_env(graph, info, pairs)
    clicks, peeks = play(env, threshold_expert(tau), pairs)
    for i, (start, target) in enumerate(zip(pairs.starts.tolist(), pairs.targets.tolist(), strict=True)):
        result = play_game(graph, info, ThresholdAgent(tau), start, target, 100, np.random.default_rng(0))
        assert clicks[i] == (result.clicks if result.reached else 100)
        assert peeks[i] == result.peeks


def test_demonstrations_follow_the_masks_and_discount_the_rewards(world):
    graph, info, pairs = world
    env = make_env(graph, info, pairs)
    data = demonstrations(env, threshold_expert(0.2), n_games=10, reward_scale=100.0, gamma=0.9)
    n = len(data["actions"])
    assert data["obs"].shape == (n, env.observation_space.shape[0]) and data["masks"].shape == (n, 20)
    assert np.all(data["masks"][np.arange(n), data["actions"]])  # every action was allowed
    # A return is the scaled reward of that step plus gamma times the next return, within a game; every return
    # is negative because every step costs something
    assert np.all(data["returns"] < 0)
    assert np.all(data["returns"] >= -1.0 / (1 - 0.9) - 1e-6)


def test_undiscounted_demonstration_returns_are_minus_the_penalized_cost(world):
    graph, info, pairs = world
    env = make_env(graph, info, pairs, c=0.03)
    costs = []
    for _ in range(12):
        data = demonstrations(env, threshold_expert(np.inf), n_games=1, reward_scale=100.0, gamma=1.0)
        # With gamma = 1 the return from the first step is the whole game's scaled return
        assert data["returns"][0] == pytest.approx(-env.penalized_cost() / 100.0, abs=1e-6)
        costs.append(env.penalized_cost())
    assert len(set(costs)) > 1  # different games, some with peeks


def test_privileged_label_is_the_helps_label_and_changes_nothing_else(world):
    graph, info, pairs = world
    plain = make_env(graph, info, pairs)
    privileged = PeekEnv(graph, info, 0.02, pool_sampler(pairs.starts, pairs.targets), max_clicks=100,
                         privileged=True)
    assert privileged.observation_space.shape[0] == plain.observation_space.shape[0] + 1
    expert = threshold_expert(0.2)
    labels = []
    for start, target in zip(pairs.starts.tolist(), pairs.targets.tolist(), strict=True):
        a, info_a = plain.reset(options={"start": start, "target": target})
        b, _ = privileged.reset(options={"start": start, "target": target})
        distance = graph.distances_to(target).astype(float)
        distance[distance < 0] = np.inf
        done = info_a["done"]
        while not done:
            np.testing.assert_array_equal(a, b[:-1])  # the label is the only difference
            if privileged.page_peeks == 0:
                candidates = privileged.candidates
                intro = info.intro_scores(candidates, target, privileged.current, privileged.clicks)
                helps = distance[candidates[int(np.argmax(intro))]] < distance[candidates[0]]
                assert b[-1] == float(helps)
                labels.append(helps)
            action = expert(a, plain.action_masks())
            a, _, done, _, _ = plain.step(action)
            b, _, done_b, _, _ = privileged.step(action)
            assert done == done_b
    assert any(labels) and not all(labels)


def test_labelled_rule_peeks_only_where_the_label_says_so(world):
    from rl_agent import label_use, labelled_expert

    graph, info, pairs = world
    env = PeekEnv(graph, info, 0.02, pool_sampler(pairs.starts, pairs.targets), max_clicks=100, privileged=True)
    use = label_use(env, labelled_expert(), pairs)
    assert use["pages_label"] > 0 and use["pages_no_label"] > 0
    assert use["peek_share_label"] == 1.0 and use["peek_share_no_label"] == 0.0
    # The threshold rule ignores the label
    use = label_use(env, threshold_expert(np.inf), pairs)
    assert use["peek_share_label"] == 1.0 and use["peek_share_no_label"] > 0.5


def test_candidate_policy_reads_the_extra_privileged_feature(world):
    graph, info, pairs = world
    env = PeekEnv(graph, info, 0.02, pool_sampler(pairs.starts, pairs.targets), max_clicks=100, privileged=True)
    loc, scale = feature_scaling(env, games=5)
    assert loc.shape == (FEATURES := 5 + 4,) and scale.shape == (FEATURES,)
    vec_env = DummyVecEnv([lambda: env])
    model = MaskablePPO(CandidatePolicy, vec_env, n_steps=64, batch_size=32, seed=0, device="cpu",
                        policy_kwargs={"feature_loc": loc, "feature_scale": scale, "relative_title": True})
    assert model.policy.mlp_extractor.n_extra == 4
    obs, _ = env.reset()
    labelled, unlabelled = obs.copy(), obs.copy()
    labelled[-1], unlabelled[-1] = 1.0, 0.0
    import torch as th

    logits = model.policy.mlp_extractor.forward_actor(th.as_tensor(np.stack([labelled, unlabelled])))
    assert not th.allclose(logits[0], logits[1])  # the label reaches the actor


@pytest.mark.parametrize("tau", [0.0, np.inf])
def test_page_mode_never_and_always_peek_play_the_same_games(world, tau):
    from rl_agent import page_expert

    graph, info, pairs = world
    single = make_env(graph, info, pairs)
    page = PeekEnv(graph, info, 0.02, pool_sampler(pairs.starts, pairs.targets), max_clicks=100, peek_mode="page")
    assert page.action_space.n == 11
    np.testing.assert_array_equal(np.stack(play(page, page_expert(tau), pairs)),
                                  np.stack(play(single, threshold_expert(tau), pairs)))


def test_page_mode_peeks_at_every_candidate_once_per_page(world):
    from rl_agent import page_expert

    graph, info, pairs = world
    env = PeekEnv(graph, info, 0.03, pool_sampler(pairs.starts, pairs.targets), max_clicks=100, peek_mode="page")
    expert = page_expert(0.2)
    peek_pages = 0
    for start, target in zip(pairs.starts.tolist(), pairs.targets.tolist(), strict=True):
        obs, info_ = env.reset(options={"start": start, "target": target})
        done = info_["done"]
        while not done:
            mask = env.action_masks()
            assert mask.shape == (11,) and mask[env.k] == (env.page_peeks == 0 and len(env.candidates) >= 2)
            action = expert(obs, mask)
            assert mask[action]
            n, before = len(env.candidates), env.peeks
            obs, reward, done, _, _ = env.step(action)
            if action == env.k:
                peek_pages += 1
                assert env.peeks - before == n and reward == pytest.approx(-0.03 * n)
                assert np.all(obs[3 * env.k : 3 * env.k + n] == 1)  # every candidate revealed
                assert not env.action_masks()[env.k]  # once per page
    assert peek_pages > 0


def test_page_mode_policy_and_labelled_rule(world):
    import torch as th

    from rl_agent import label_use, labelled_expert, page_expert

    graph, info, pairs = world
    env = PeekEnv(graph, info, 0.02, pool_sampler(pairs.starts, pairs.targets), max_clicks=100, privileged=True,
                  peek_mode="page")
    use = label_use(env, labelled_expert(env.k, page_mode=True), pairs)
    assert use["peek_share_label"] == 1.0 and use["peek_share_no_label"] == 0.0
    loc, scale = feature_scaling(env, games=5)
    model = MaskablePPO(CandidatePolicy, DummyVecEnv([lambda: env]), n_steps=64, batch_size=32, seed=0, device="cpu",
                        policy_kwargs={"feature_loc": loc, "feature_scale": scale, "relative_title": True,
                                       "page_peek": True})
    obs, _ = env.reset()
    assert model.policy.mlp_extractor.forward_actor(th.as_tensor(obs[None])).shape == (1, 11)
    data = demonstrations(env, page_expert(np.inf), n_games=20)
    assert np.any(data["actions"] == env.k) and np.all(data["masks"][np.arange(len(data["actions"])),
                                                                     data["actions"]])
    agreement = behaviour_cloning(model, data, epochs=20, batch_size=64, lr=3e-3, seed=0)
    assert agreement > 0.9


def test_checkpoints_keep_the_best_and_the_cloned_policy(tmp_path):
    from rl_agent import CheckpointEvaluation

    path = tmp_path / "ppo_c0.02_seed0"
    callback = CheckpointEvaluation(workers=None, c=0.02, pairs=None, at=[], path=path, best={})
    for steps in (0, 100, 200):
        file = path.with_name(f"{path.name}_step{steps}.zip")
        file.write_bytes(str(steps).encode())
        callback.files.append(file)
    callback.best.update(cost=4.0, steps=100, file=callback.files[1])
    final = callback.keep_best()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ppo_c0.02_seed0.zip", "ppo_c0.02_seed0_bc.zip"]
    assert final.read_bytes() == b"100"
    assert (tmp_path / "ppo_c0.02_seed0_bc.zip").read_bytes() == b"0"


def test_behaviour_cloning_learns_the_never_peek_rule(world):
    graph, info, pairs = world
    env = make_env(graph, info, pairs)
    loc, scale = feature_scaling(env, games=5)
    vec_env = DummyVecEnv([lambda: gym.wrappers.TransformReward(make_env(graph, info, pairs), lambda r: r / 100)])
    model = MaskablePPO(CandidatePolicy, vec_env, n_steps=64, batch_size=32, seed=0, device="cpu",
                        policy_kwargs={"feature_loc": loc, "feature_scale": scale, "relative_title": True})
    data = demonstrations(env, threshold_expert(0.0), n_games=20)
    assert np.all(data["actions"] == 0)
    agreement = behaviour_cloning(model, data, epochs=20, batch_size=64, lr=3e-3, seed=0)
    assert agreement > 0.95


def test_relative_title_input_is_the_gap_to_the_best_and_ignores_empty_slots():
    import torch as th

    k = 10
    net = CandidateNetwork(k, relative_title=True)
    obs = th.zeros(1, 5 * k + 3)
    obs[0, :3] = th.tensor([-1.0, -1.5, -3.0])  # title scores (minus predicted distance), best first
    obs[0, 2 * k : 2 * k + 3] = 1.0
    x, exists = net.candidates(obs)
    assert x.shape[-1] == 5 + 1 + 3 + 2
    assert x[0, :4, -2].tolist() == pytest.approx([0.0, -0.5, -2.0, 0.0])  # gap to the best title
    assert x[0, :4, -1].tolist() == pytest.approx([0.0, -0.5, -2.0, 0.0])  # nothing peeked: value = title
    assert exists[0].tolist() == [True] * 3 + [False] * 7
    # Peeking reveals that the third candidate is the best: its value gap becomes 0, the others' negative
    peeked = obs.clone()
    peeked[0, 3 * k + 2] = 1.0
    peeked[0, 4 * k + 2] = -0.5
    x, _ = net.candidates(peeked)
    assert x[0, :3, -1].tolist() == pytest.approx([-0.5, -1.0, 0.0])
    assert x[0, :3, -2].tolist() == pytest.approx([0.0, -0.5, -2.0])
    noisy = obs.clone()
    noisy[0, 8] = 7.0  # an empty slot's title is never read for the existing candidates
    existing = list(range(3)) + list(range(k, k + 3))
    assert th.allclose(net.forward_actor(obs)[0, existing], net.forward_actor(noisy)[0, existing])


def test_parallel_play_and_demonstrations_match_one_process(world, tmp_path):
    from concurrent.futures import ProcessPoolExecutor

    from rl_agent import Workers, _init_worker, model_policy

    graph, info, pairs = world
    env = make_env(graph, info, pairs)
    loc, scale = feature_scaling(env, games=5)
    vec_env = DummyVecEnv([lambda: gym.wrappers.TransformReward(make_env(graph, info, pairs), lambda r: r / 100)])
    model = MaskablePPO(CandidatePolicy, vec_env, n_steps=64, batch_size=32, seed=0, device="cpu",
                        policy_kwargs={"feature_loc": loc, "feature_scale": scale, "relative_title": True})
    model.save(tmp_path / "model.zip")

    demos = {}
    for n_workers in (1, 2):
        with ProcessPoolExecutor(n_workers, initializer=_init_worker,
                                 initargs=((graph, info), pairs.starts, pairs.targets, False)) as executor:
            workers = Workers(executor, chunk=7)  # several chunks for 30 pairs
            if n_workers == 2:
                np.testing.assert_array_equal(np.stack(workers.play(("expert", 0.2), 0.02, pairs)),
                                              np.stack(play(env, threshold_expert(0.2), pairs)))
                loaded = MaskablePPO.load(tmp_path / "model.zip", device="cpu")
                parallel = workers.play(("model", str(tmp_path / "model.zip")), 0.02, pairs)
                np.testing.assert_array_equal(np.stack(parallel), np.stack(play(env, model_policy(loaded), pairs)))
            demos[n_workers] = workers.demonstrations(0.2, 0.02, seed=3, n_games=16)
    for key in demos[1]:
        np.testing.assert_array_equal(demos[1][key], demos[2][key])


def test_workers_play_page_level_models_in_their_own_mode_next_to_the_references(world, tmp_path):
    from concurrent.futures import ProcessPoolExecutor

    from peek_metrics import play_measured
    from rl_agent import Workers, _init_worker, model_peek_mode, model_policy

    graph, info, pairs = world
    page = PeekEnv(graph, info, 0.02, pool_sampler(pairs.starts, pairs.targets), max_clicks=100, peek_mode="page")
    loc, scale = feature_scaling(page, games=5)
    model = MaskablePPO(CandidatePolicy, DummyVecEnv([lambda: page]), n_steps=64, batch_size=32, seed=0,
                        device="cpu", policy_kwargs={"feature_loc": loc, "feature_scale": scale,
                                                     "relative_title": True, "page_peek": True})
    model.save(tmp_path / "page.zip")
    loaded = MaskablePPO.load(tmp_path / "page.zip", device="cpu")
    assert model_peek_mode(loaded) == "page"
    single = make_env(graph, info, pairs)
    with ProcessPoolExecutor(2, initializer=_init_worker, initargs=((graph, info), pairs.starts, pairs.targets,
                                                                    False)) as executor:
        workers = Workers(executor, chunk=7)
        measured = workers.measure(("model", str(tmp_path / "page.zip")), 0.02, pairs)
        reference = workers.measure(("expert", 0.2), 0.02, pairs)
    expected = play_measured(page, model_policy(loaded), pairs.starts, pairs.targets)
    np.testing.assert_array_equal(measured.penalized(0.02), expected.penalized(0.02))
    np.testing.assert_array_equal(
        reference.penalized(0.02),
        play_measured(single, threshold_expert(0.2), pairs.starts, pairs.targets).penalized(0.02))


def test_confirmation_and_gate_rules():
    from rl_evaluation import confirmation_passed, gate_passed

    def d(x, h=0.5):
        return {"difference": x, "half_width": h}

    assert confirmation_passed({"reference": d(-0.1), "teacher": d(-0.01)})
    assert not confirmation_passed({"reference": d(-0.1), "teacher": d(0.01)})
    assert not confirmation_passed({"reference": d(0.0), "teacher": d(-1.0)})
    assert gate_passed(d(-0.6, 0.5)) and not gate_passed(d(-0.4, 0.5)) and not gate_passed(d(-0.5, 0.5))


def test_parallel_measurement_of_the_oracle_matches_one_process(world):
    from concurrent.futures import ProcessPoolExecutor

    from agents import OracleAgent
    from peek_metrics import agent_policy, play_measured
    from rl_agent import Workers, _init_worker

    graph, info, pairs = world
    env = make_env(graph, info, pairs)
    single = play_measured(env, agent_policy(env, OracleAgent(info)), pairs.starts, pairs.targets)
    with ProcessPoolExecutor(2, initializer=_init_worker, initargs=((graph, info), pairs.starts, pairs.targets,
                                                                    False)) as executor:
        parallel = Workers(executor, chunk=7).measure(("oracle",), 0.02, pairs)
    for name in ("reached", "clicks", "peeks", "decisions", "changed", "helped", "hurt", "wasted_peeks"):
        np.testing.assert_array_equal(getattr(parallel, name), getattr(single, name))


def test_cached_pairs_are_drawn_once_and_read_back(world, tmp_path):
    from rl_agent import cached_pairs

    graph, _info, _pairs = world
    calls = []

    def make():
        calls.append(1)
        return random_pairs(graph, 25, np.random.default_rng(3), max_distance=3)

    first = cached_pairs(tmp_path / "pairs.npz", make)
    second = cached_pairs(tmp_path / "pairs.npz", make)
    assert len(calls) == 1 and [p.name for p in tmp_path.iterdir()] == ["pairs.npz"]
    for field in ("starts", "targets", "distances"):
        np.testing.assert_array_equal(getattr(first, field), getattr(second, field))
