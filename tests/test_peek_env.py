"""Information-cost Gymnasium environment (peek_env); skipped where the rl extra is not installed."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")

from agents import IntroGreedyAgent, TitleGreedyAgent  # noqa: E402
from conftest import random_graph  # noqa: E402
from game import play  # noqa: E402
from information import TfidfInformation  # noqa: E402
from peek_env import PeekEnv, feature_scaling, play_policy  # noqa: E402
from tfidf import TfidfModel  # noqa: E402

K = 10


@pytest.fixture
def world():
    graph = random_graph(200, 1600, seed=7)
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    info = TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)
    core = graph.largest_scc()
    pairs = [tuple(int(x) for x in np.random.default_rng(i).choice(core, 2, replace=False)) for i in range(30)]
    return graph, info, pairs


def never_peek(obs, mask):
    return 0


def always_peek(obs, mask):
    exists, peeked, intro = obs[2 * K : 3 * K] > 0, obs[3 * K : 4 * K] > 0, obs[4 * K : 5 * K]
    waiting = np.flatnonzero(exists & ~peeked)
    if waiting.size:
        return K + int(waiting[0])
    return int(np.argmax(np.where(exists, intro, -np.inf)))


def sampler(rng):
    raise AssertionError("pairs are given explicitly in these tests")


def test_environment_plays_the_games_of_game_play(world):
    graph, info, pairs = world
    env = PeekEnv(graph, info, c=0.05, sample_pair=sampler, max_clicks=30)
    for policy, agent in ((never_peek, TitleGreedyAgent()), (always_peek, IntroGreedyAgent())):
        for start, target in pairs:
            total = play_policy(env, policy, start, target)
            expected = play(graph, info, agent, start, target, 30, np.random.default_rng(0))
            assert (env.clicks, env.peeks, env.reached) == (expected.clicks, expected.peeks, expected.reached)
            # The return is minus the penalized cost
            assert total == pytest.approx(-env.penalized_cost())


def test_shaping_adds_minus_the_start_potential(world):
    graph, info, pairs = world
    potential = lambda page, target: -float(graph.distances_to(target)[page])  # noqa: E731
    plain = PeekEnv(graph, info, c=0.05, sample_pair=sampler, max_clicks=30)
    shaped = PeekEnv(graph, info, c=0.05, sample_pair=sampler, max_clicks=30, potential=potential)
    for start, target in pairs:
        base = play_policy(plain, always_peek, start, target)
        total = play_policy(shaped, always_peek, start, target)
        if plain.clicks > 1 or not plain.reached:  # the game had at least one decision
            assert total - base == pytest.approx(-potential(start, target))


def test_masks_and_observation(world):
    graph, info, pairs = world
    env = PeekEnv(graph, info, c=0.05, sample_pair=sampler)
    start, target = next((s, t) for s, t in pairs if not env.reset(options={"start": s, "target": t})[1]["done"])
    obs, _ = env.reset(options={"start": start, "target": target})
    assert obs.shape == env.observation_space.shape
    n = int(obs[2 * K : 3 * K].sum())
    mask = env.action_masks()
    assert mask[:n].all() and not mask[n:K].any() and mask[K : K + n].all()
    obs, reward, done, _, _ = env.step(K + 1)  # peek at the second candidate
    assert reward == pytest.approx(-0.05) and not done
    assert obs[3 * K + 1] == 1 and obs[4 * K + 1] == pytest.approx(env.revealed[1])
    assert not env.action_masks()[K + 1]
    with pytest.raises(ValueError):
        env.step(K + 1)


def test_sampled_pairs_come_from_the_sampler(world):
    graph, info, pairs = world
    env = PeekEnv(graph, info, c=0.0, sample_pair=lambda rng: pairs[int(rng.integers(len(pairs)))], seed=3)
    seen = set()
    for _ in range(20):
        env.reset()
        seen.add((env.start, env.target))
    assert seen <= set(pairs) and len(seen) > 1


def test_feature_scaling_measures_the_continuous_features_only(world):
    graph, info, pairs = world
    env = PeekEnv(graph, info, c=0.05, sample_pair=lambda rng: pairs[int(rng.integers(len(pairs)))], max_clicks=30)
    loc, scale = feature_scaling(env, games=10, seed=0)
    assert loc.shape == scale.shape == (8,)
    # Flags and fractions are left as they are
    assert loc[[2, 3, 6, 7]].tolist() == [0, 0, 0, 0] and scale[[2, 3, 6, 7]].tolist() == [1, 1, 1, 1]
    assert np.all(scale > 0) and loc[1] > 0  # log degrees are positive
