"""Navigation diagnosis (nav_diagnosis); skipped where the rl extra is not installed."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")

import nav_diagnosis as nd  # noqa: E402
from conftest import random_graph  # noqa: E402
from graph import Graph  # noqa: E402
from information import TfidfInformation  # noqa: E402
from peek_env import PeekEnv, play_policy  # noqa: E402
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
    extra = {"tfidf": info, "pagerank": nd.pagerank(graph), "out_degree": graph.out_degree(),
             "in_degree": np.bincount(graph.indices, minlength=graph.n_nodes)}
    return graph, info, pairs, extra


def sampler(rng):
    raise AssertionError("pairs are given explicitly in these tests")


def never_peek(obs, mask):
    return 0


def second_choice(obs, mask):
    """Clicks the second candidate when there is one: a policy that deviates on every page."""
    return 1 if mask[1] else 0


def make_env(graph, info, max_clicks=30):
    env = PeekEnv(graph, info, c=0.02, sample_pair=sampler, max_clicks=max_clicks)
    env.info = nd.LastScores(env.info)
    return env


def test_pagerank_is_a_distribution_and_uniform_on_a_cycle():
    cycle = Graph.from_edges(4, [0, 1, 2, 3], [1, 2, 3, 0])
    assert nd.pagerank(cycle) == pytest.approx(np.full(4, 0.25))
    graph = random_graph(100, 500, seed=1)
    pr = nd.pagerank(graph)
    assert pr.sum() == pytest.approx(1.0) and (pr > 0).all()


def test_last_scores_reuses_only_the_same_call(world):
    graph, info, _pairs, _extra = world
    calls = []

    class Counting:
        def title_scores(self, candidates, target, current=-1, step=0):
            calls.append((target, current, step))
            return info.title_scores(candidates, target, current, step)

    cached = nd.LastScores(Counting())
    links = graph.neighbors(0)
    first = cached.title_scores(links, 5, 0, 0)
    assert cached.title_scores(links, 5, 0, 0) is first and len(calls) == 1
    cached.title_scores(links, 5, 0, 1)
    assert len(calls) == 2


def test_recorded_games_match_the_environment_and_decisions_are_described(world):
    graph, info, pairs, extra = world
    env = make_env(graph, info)
    starts, targets = [p[0] for p in pairs], [p[1] for p in pairs]
    distances = [float(graph.distances_to(t)[s]) for s, t in pairs]
    for policy in (never_peek, second_choice):
        games, decisions = nd.play_recorded(env, policy, list(range(len(pairs))), starts, targets, distances, extra)
        g = {c: np.array([r[i] for r in games]) for i, c in enumerate(nd.GAME_COLUMNS)}
        dec = np.array(decisions)
        col = {c: dec[:, i] for i, c in enumerate(nd.DECISION_COLUMNS)}
        for i, (s, t) in enumerate(pairs):
            play_policy(env, policy, s, t)
            assert (g["clicks"][i], g["reached"][i]) == (env.clicks, env.reached)
            # every click is a decision except the automatic click on the target's link that ends each win
            assert g["decisions"][i] == env.clicks - int(env.reached)
        assert (col["d_first"] >= col["d_current"] - 1).all() and (col["d_chosen"] >= col["d_current"] - 1).all()
        has_good = col["good_topk"] > 0
        assert (col["best_good_rank"][has_good] < K).all()
        assert ((col["good_all"] > 0) == (col["best_good_rank"] >= 0)).all()
        wrong = g["wrong"]
        assert ((g["first_wrong_step"] >= 0) == (wrong > 0)).all()
        if policy is never_peek:
            assert (col["action"] == 0).all() and (col["score_first"] == col["score_chosen"]).all()


def test_counterfactual_branches_reproduce_the_game_and_force_the_first_candidate(world):
    graph, info, pairs, _extra = world
    env = make_env(graph, info, max_clicks=40)
    assert nd.counterfactual_game(env, never_peek, *pairs[0], np.random.default_rng(0))["sampled"] is False
    sampled = 0
    for i, (s, t) in enumerate(pairs):
        row = nd.counterfactual_game(env, second_choice, s, t, np.random.default_rng([nd.CF_SEED, i]))
        if not row["sampled"]:
            continue
        sampled += 1
        assert row["reproduced"]
        assert row["d_chosen"] >= row["d_current"] - 1
        # the forced branch: replay to the sampled decision, click the first candidate, continue with the policy
        env.reset(options={"start": s, "target": t})
        for _ in range(row["index"]):
            env.step(second_choice(None, env.action_masks()))
        assert env.clicks == row["step"]
        obs, _, done, _, _ = env.step(0)
        assert nd.finish(env, second_choice, obs, done)[:3] == row["first"][:3]
    assert sampled > 5


def test_snapshot_and_restore_give_the_same_continuation(world):
    graph, info, pairs, _extra = world
    env = make_env(graph, info)
    env.reset(options={"start": pairs[3][0], "target": pairs[3][1]})
    env.step(1 if env.action_masks()[1] else 0)
    state = nd.snapshot(env)
    a = nd.finish(env, never_peek, None, env.done)
    nd.restore(env, state)
    assert nd.finish(env, never_peek, None, env.done) == a


def test_rule_runs_log_back_decisions_and_the_all_links_oracle_is_optimal(world):
    graph, info, pairs, _extra = world
    nd._R.update(graph=graph, info=info)
    games = list(range(len(pairs)))
    starts, targets = [p[0] for p in pairs], [p[1] for p in pairs]
    _g, results, hashes, logs = nd._rules_task(("g2b", "greedy", 10, games, starts, targets))
    assert len(results) == len(hashes) == len(pairs)
    assert len(logs) >= sum(r.decisions for r in results)
    assert all(len(entry) == 5 for entry in logs)
    went_back = sum(entry[4] for entry in logs)
    assert went_back == sum(r.backs - r.forced_backs for r in results)
    _g, oracle, _h, _l = nd._rules_task(("g1", "oracle", None, games, starts, targets))
    for r, (s, t) in zip(oracle, pairs, strict=True):
        assert r.reached and r.clicks == graph.distances_to(t)[s]


# --- Report ------------------------------------------------------------------------------------------------------
def _write_agent(tmp_path, graph, info, pairs, extra, policy, name):
    env = make_env(graph, info)
    starts, targets = [p[0] for p in pairs], [p[1] for p in pairs]
    distances = [float(graph.distances_to(t)[s]) for s, t in pairs]
    games, decisions = nd.play_recorded(env, policy, list(range(len(pairs))), starts, targets, distances, extra)
    path = tmp_path / f"{name}.npz"
    np.savez_compressed(path, games=np.array(games), decisions=np.array(decisions, dtype=np.float32),
                        game_columns=np.array(nd.GAME_COLUMNS), decision_columns=np.array(nd.DECISION_COLUMNS),
                        agent='{"name": "%s"}' % name)
    return path, np.array(targets), np.array(distances)


def test_report_rates_keep_denominators_and_kinds_partition_decisions(world, tmp_path):
    import nav_diagnosis_report as rep

    graph, info, pairs, extra = world
    path, targets, _ = _write_agent(tmp_path, graph, info, pairs, extra, second_choice, "dev")
    _agent, games, dec = rep.load_agent(path)
    kinds = rep.decision_kinds(dec)
    total = sum(v.astype(int) for v in kinds.values())
    assert (total == 1).all()  # every decision has exactly one kind
    cov = rep.coverage(dec, games=games)
    assert cov["top1"]["k"] <= cov["top10"]["k"] <= cov["top50"]["k"] <= cov["all"]["k"]
    assert cov["all"]["k"] + cov["history_none"]["k"] == cov["states"]
    dev = rep.deviation_analysis(games, dec, np.asarray(targets))
    assert dev["no_peek"]["deviation"]["n"] + dev["peek"]["deviation"]["n"] == dev["all_decisions"]
    assert rep.rate(np.array([True, False, True]), np.array([True, True, False])) == {"k": 1, "n": 2, "rate": 0.5}


def test_cluster_mean_resamples_whole_clusters():
    import nav_diagnosis_report as rep

    values = np.array([1.0, 1.0, 0.0, 0.0])
    same = rep.cluster_mean(values, np.array([0, 0, 1, 1]), n_boot=200)
    assert same["mean"] == 0.5 and same["low"] == 0.0 and same["high"] == 1.0
    one = rep.cluster_mean(np.array([2.0, 2.0]), np.array([5, 5]))
    assert one["low"] == one["high"] == 2.0


def test_counterfactual_report_reads_branch_results(world, tmp_path):
    import json

    import nav_diagnosis_report as rep

    graph, info, pairs, _extra = world
    env = make_env(graph, info, max_clicks=40)
    rows = [{"game": i, **nd.counterfactual_game(env, second_choice, s, t, np.random.default_rng([nd.CF_SEED, i]))}
            for i, (s, t) in enumerate(pairs)]
    path = tmp_path / "cf.json"
    path.write_text(json.dumps({"agent": {}, "rows": rows}, default=float), encoding="utf-8")
    distances = np.array([graph.distances_to(t)[s] for s, t in pairs])
    out = rep.counterfactual_report(path, distances, np.array([t for _s, t in pairs]))
    assert out["reproduced"]["rate"] == 1.0
    assert out["all"]["n"] == out["with_no_peek_deviation"] == sum(r["sampled"] for r in rows)


def test_target_difficulty_counts_lost_games_per_target(world, tmp_path):
    import nav_diagnosis_report as rep

    graph, info, pairs, extra = world
    path, targets, _ = _write_agent(tmp_path, graph, info, pairs, extra, never_peek, "greedy")
    _agent, games, dec = rep.load_agent(path)
    in_degree = np.bincount(graph.indices, minlength=graph.n_nodes)
    out = rep.target_difficulty(games, dec, targets, in_degree)
    assert sum(out["targets_by_lost_games"].values()) == out["targets"] == len(set(targets.tolist()))
    lost = int((games["reached"] == 0).sum())
    assert sum(v["k"] for v in out["loss_by_target_in_degree"].values()) == lost
    assert sum(out["lost_closest_distance"].values()) == lost
