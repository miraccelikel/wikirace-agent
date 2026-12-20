"""RL learning steps (learning_steps package); skipped where the rl extra is not installed (e.g. in CI)."""
import pytest

pytest.importorskip("stable_baselines3")

from learning_steps import cartpole  # noqa: E402


def test_cartpole_evaluation_is_reproducible_and_random_policy_is_weak():
    first = cartpole.evaluate(cartpole.random_policy(0), episodes=5, seed=100)
    again = cartpole.evaluate(cartpole.random_policy(0), episodes=5, seed=100)
    assert first.returns == again.returns
    # A random policy keeps the pole up for a few dozen steps at most
    assert 5 <= first.mean < 100


def test_cartpole_short_training_runs_and_is_reproducible():
    returns = []
    for _ in range(2):
        model = cartpole.train(timesteps=2048, seed=0)
        policy = lambda obs, m=model: int(m.predict(obs, deterministic=True)[0])  # noqa: E731
        returns.append(cartpole.evaluate(policy, episodes=3, seed=100).returns)
    assert returns[0] == returns[1]


# --- Step 2: small information-cost environment and tabular Q-learning ------------------------------------

import numpy as np  # noqa: E402

from agents import IntroGreedyAgent, TitleGreedyAgent  # noqa: E402
from conftest import random_graph  # noqa: E402
from game import play  # noqa: E402
from learning_steps import q_learning, tiny_env  # noqa: E402


@pytest.fixture
def tiny():
    """30-node graph whose intro scores carry the true distance and whose title scores are noisy."""
    full = random_graph(60, 300, seed=4)
    graph = tiny_env.induced(full, tiny_env.tiny_subgraph(full, size=30))
    distance = np.stack([graph.distances_to(t) for t in range(graph.n_nodes)], axis=1).astype(float)
    noise = np.random.default_rng(0).normal(0, 1.0, distance.shape)
    return graph, tiny_env.MatrixInformation(-distance + noise, -distance)


def test_tiny_subgraph_is_strongly_connected_and_large_enough():
    full = random_graph(60, 300, seed=4)
    nodes = tiny_env.tiny_subgraph(full, size=30)
    sub = tiny_env.induced(full, nodes)
    assert sub.n_nodes >= 30 and len(sub.largest_scc()) == sub.n_nodes
    for i, u in enumerate(nodes.tolist()):
        for j in sub.neighbors(i).tolist():
            assert full.has_edge(u, int(nodes[j]))


def test_environment_follows_the_game_rules(tiny):
    # Never and always peeking in the environment play exactly the games of game.play with 3 candidates
    graph, info = tiny
    env = tiny_env.TinyPeekEnv(graph, info, c=0.1, max_clicks=12)
    for policy, agent in ((q_learning.never_peek, TitleGreedyAgent()), (q_learning.always_peek, IntroGreedyAgent())):
        for start, target in [(0, 5), (3, 17), (8, 2), (11, 29), (20, 1)]:
            _, info_ = env.reset(options={"start": start, "target": target})
            done, total = info_["done"], info_["reward"]
            while not done:
                _, reward, done, _, _ = env.step(policy(env))
                total += reward
            expected = play(graph, info, agent, start, target, 12, np.random.default_rng(0), n_candidates=3)
            assert (env.clicks, env.peeks, env.reached) == (expected.clicks, expected.peeks, expected.reached)
            # The return is minus the penalized cost
            assert total == pytest.approx(-((env.clicks if env.reached else 12) + 0.1 * env.peeks))


def test_masks_forbid_peeking_twice(tiny):
    graph, info = tiny
    env = tiny_env.TinyPeekEnv(graph, info, c=0.1)
    env.reset(options={"start": 0, "target": 5})
    env.step(tiny_env.N_CANDIDATES)  # peek at the first candidate
    assert not env.action_masks()[tiny_env.N_CANDIDATES]
    with pytest.raises(ValueError):
        env.step(tiny_env.N_CANDIDATES)


def test_q_update_moves_towards_the_target_value():
    agent = q_learning.QLearning(alpha=0.5)
    agent.q[7, 1] = 2.0
    mask = np.array([True, True, False, False, False, False])
    agent.update(3, 0, reward=-1.0, next_state=7, next_mask=mask, done=False)
    assert agent.q[3, 0] == pytest.approx(0.5 * (-1.0 + 2.0))
    agent.update(4, 2, reward=-1.0, next_state=7, next_mask=mask, done=True)
    assert agent.q[4, 2] == pytest.approx(-0.5)


def test_q_learning_peeks_less_as_peeking_gets_expensive(tiny):
    graph, info = tiny
    peeks = []
    for c in (0.0, 5.0):
        env = tiny_env.TinyPeekEnv(graph, info, c, max_clicks=12, seed=0)
        agent = q_learning.QLearning(seed=0).train(env, episodes=3000)
        peeks.append(q_learning.evaluate(env, agent.policy()).peeks)
    assert peeks[0] > 0.5 and peeks[1] < 0.1


# --- Step 3: West and Leskovec's linear SARSA agent -----------------------------------------------------------

from graph import Graph  # noqa: E402
from learning_steps import sarsa  # noqa: E402
from westleskovec import play_algorithm1  # noqa: E402


def distance_features(graph):
    """Bias plus minus the true distance to the target: a perfect signal for testing the learner."""
    cache = {}

    def features(candidates, current, target):
        if target not in cache:
            cache[target] = graph.distances_to(target).astype(float)
        return np.column_stack([np.ones(len(candidates)), -cache[target][candidates]])

    return features


def test_sarsa_search_is_algorithm_1():
    # With fixed weights the agent ranks by w · f, so it must visit pages exactly like Algorithm 1
    graph = random_graph(80, 400, seed=2)
    features = distance_features(graph)
    agent = sarsa.LinearSarsa(2)
    agent.weights[:] = [0.0, 1.0]

    def scorer(candidates, target, rng):
        return features(candidates, -1, target)[:, 1]

    for start, target in [(0, 7), (5, 60), (33, 12), (70, 3)]:
        sequence, reached, _ = sarsa.play(graph, features, agent, start, target, np.random.default_rng(0))
        expected = play_algorithm1(graph, scorer, start, target, np.random.default_rng(0))
        assert sequence == expected.path and reached == expected.reached


def test_sarsa_update_is_the_td_rule():
    agent = sarsa.LinearSarsa(2, positions=3, alpha=0.5)
    agent.weights[:] = 0.0
    agent.weights[1] = [1.0, 2.0]
    f = np.array([1.0, 0.5])
    agent.update(f, position=2, reward=-1.0, next_value=3.0)  # prediction 1 + 1 = 2, target 2, no change
    assert agent.weights[1] == pytest.approx([1.0, 2.0])
    agent.update(f, position=9, reward=-1.0, next_value=0.0)  # positions past the last share the last vector
    assert agent.weights[2] == pytest.approx(0.5 * -1.0 * f)


def test_sarsa_learns_to_follow_a_good_feature():
    graph = random_graph(120, 600, seed=6)
    features = distance_features(graph)
    core = graph.largest_scc()
    rng = np.random.default_rng(0)
    pairs = [tuple(int(x) for x in rng.choice(core, 2, replace=False)) for _ in range(40)]

    def mean_steps(agent):
        return np.mean([len(sarsa.play(graph, features, agent, s, t, rng)[0]) - 1 for s, t in pairs])

    agent = sarsa.LinearSarsa(2, alpha=0.01, seed=1)
    agent.weights[:, 1] = -1.0  # start by preferring pages far from the target
    before = mean_steps(agent)
    for _ in range(300):
        s, t = (int(x) for x in rng.choice(core, 2, replace=False))
        sarsa.play(graph, features, agent, s, t, rng, learn=True, max_steps=200)
    assert np.all(agent.weights[:3, 1] > 0)  # the distance feature now counts positively
    assert mean_steps(agent) < before


def test_taxonomic_distance_counts_tree_edges():
    categories = [[("subject", "Science", "Biology")], [("subject", "Science", "Physics")],
                  [("subject", "History"), ("subject", "Science", "Biology")], []]
    article_categories, to_category = sarsa.taxonomy(categories)
    # Biology and Physics are siblings: 2 edges apart, plus one edge from each article to its category
    biology, physics = article_categories[0][0], article_categories[1][0]
    assert to_category[0, physics] + 2 == 4
    assert to_category[2, biology] == 0  # article 2 is also filed under Biology
    assert to_category[0, biology] == 0


def test_link_cosine_uses_idf_weighted_out_links():
    graph = Graph.from_edges(4, [0, 0, 1, 1, 2], [2, 3, 2, 3, 3])
    cosine = sarsa.link_cosine(graph)
    assert cosine[0, 1] == pytest.approx(1.0)  # same out-links
    assert cosine[0, 3] == pytest.approx(0.0)  # page 3 has no out-links
    assert 0 < cosine[0, 2] < 1


# --- Step 4: masked PPO in the information-cost environment ------------------------------------------------

from evaluate import run_agent, summarize_games  # noqa: E402
from information import TfidfInformation  # noqa: E402
from learning_steps import wikispeedia_ppo  # noqa: E402
from pairs import random_pairs  # noqa: E402
from tfidf import TfidfModel  # noqa: E402


@pytest.fixture
def tfidf_world():
    graph = random_graph(150, 1000, seed=9)
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    info = TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)
    return graph, info, graph.largest_scc()


class ClickFirst:
    """Stands in for a trained model: always clicks the candidate with the best title score."""

    def predict(self, obs, action_masks=None, deterministic=True):
        return 0, None


def test_ppo_evaluation_matches_run_agent(tfidf_world):
    # Evaluating a policy in the environment gives the penalized cost the evaluation tool gives
    graph, info, core = tfidf_world
    pairs = random_pairs(graph, 40, np.random.default_rng(1))
    env = wikispeedia_ppo.make_env(graph, info, 0.05, core, seed=0)
    result = wikispeedia_ppo.evaluate_model(env, ClickFirst(), pairs)
    games = run_agent(graph, info, TitleGreedyAgent(), pairs, wikispeedia_ppo.MAX_CLICKS, seed=0)
    expected = summarize_games("x", games, pairs.distances, [0.05], wikispeedia_ppo.MAX_CLICKS)
    assert result["cost"] == pytest.approx(expected.penalized_costs[0.05])
    assert result["peeks"] == 0


def test_ppo_short_training_runs_and_is_reproducible(tfidf_world):
    graph, info, core = tfidf_world
    pairs = random_pairs(graph, 20, np.random.default_rng(2))
    results = []
    for _ in range(2):
        env = wikispeedia_ppo.make_env(graph, info, 0.05, core, seed=0)
        model = wikispeedia_ppo.train(env, timesteps=256, seed=0)
        results.append(wikispeedia_ppo.evaluate_model(env, model, pairs))
    assert results[0] == results[1]
    assert 0 <= results[0]["success"] <= 1


def test_candidate_network_ignores_empty_slots_and_gives_one_logit_per_action():
    import torch as th

    from candidate_policy import CandidateNetwork

    k = 10
    net = CandidateNetwork(k)
    obs = th.zeros(1, 5 * k + 3)
    obs[0, :4] = th.tensor([0.9, 0.5, 0.2, 0.1])  # four candidates, by title score
    obs[0, 2 * k : 2 * k + 4] = 1.0  # they exist
    logits = net.forward_actor(obs)
    assert logits.shape == (1, 2 * k)
    noisy = obs.clone()
    noisy[0, 7] = 5.0  # an empty slot's title score is never read for the existing candidates
    changed = net.forward_actor(noisy)
    existing = list(range(4)) + list(range(k, k + 4))
    assert th.allclose(logits[0, existing], changed[0, existing])


def test_candidate_network_scales_known_features_only():
    import torch as th

    from candidate_policy import CandidateNetwork

    k = 10
    loc = np.array([0.01, 3.0, 0, 0, 0.02, 0.02, 0, 0], dtype=np.float32)
    scale = np.array([0.02, 0.5, 1, 1, 0.01, 0.01, 1, 1], dtype=np.float32)
    net = CandidateNetwork(k, loc, scale)
    obs = th.zeros(1, 5 * k + 3)
    obs[0, [0, 1]] = th.tensor([0.05, 0.01])  # title scores of two candidates
    obs[0, [k, k + 1]] = th.tensor([4.0, 3.0])  # log degrees
    obs[0, [2 * k, 2 * k + 1]] = 1.0  # both exist
    obs[0, 3 * k] = 1.0  # the first one was peeked at
    obs[0, 4 * k] = 0.04
    own, page = net.scaled(obs)
    assert own[0, 0].tolist() == pytest.approx([2.0, 2.0, 1.0, 1.0, 2.0])
    assert own[0, 1, 4] == 0  # not peeked at: no intro score
    assert th.all(own[0, 2:] == 0)  # empty slots stay empty
    assert page[0, 0] == pytest.approx(-2.0)
