"""Navigation diagnosis (protocol v2, package 2): where do existing agents lose clicks, and what would fix it?

Only the selection set is used (nav_sets.load_development_set); no model is trained. Stages:

    python -m nav_diagnosis agents          # Phase 4/5 agents: per-game and per-decision records
    python -m nav_diagnosis counterfactual  # B2 deviations: the RL's click vs the forced first candidate
    python -m nav_diagnosis rules           # G1, G2a, G2b and top-k BFS oracles with the Phase 4 ranker

Agents (all in the game and peek mode they were trained or tuned in, k = 10, budget 100):

- never-peek, always-peek and the threshold τ = 0.2 (the c = 0.02 reference and the teacher of both c), with the
  Phase 4 LightGBM title ranking; the classifier-gated agent of each c;
- the RL models of rounds 2 and 3 (B2) for c = 0.02 and 0.03, three seeds each. They were trained on pairs with
  d <= 3; their results at d >= 4 are out-of-distribution generalisation. None of them knows a back move; they are
  played in G1 (the PeekEnv game) only;
- never-peek greedy agents with the TF-IDF and the Bilge title score instead of LightGBM (references).

Diagnostic quantities (BFS distances, PageRank, degrees, the full ranking of all unvisited links) are computed
next to the game and never enter an observation or a policy.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

VERSION = "diagnosis_v1"
COSTS = (0.02, 0.03)
CF_SEED = 50  # counterfactual sampling stream: default_rng([CF_SEED, game index])
ORACLE_K = (5, 10, 20, 50, None)
REASONS = ("reached", "budget", "dead_end", "no_options")
DECISION_COLUMNS = (
    "game", "step", "peeked", "action", "n_candidates", "n_links", "d_current", "d_first", "d_chosen",
    "good_all", "good_topk", "best_good_rank", "tie_at_k", "score_first", "score_chosen", "tfidf_first",
    "tfidf_chosen", "out_first", "out_chosen", "in_first", "in_chosen", "pr_first", "pr_chosen", "usable_first",
    "usable_chosen", "cand_mean_log_out", "cand_mean_pr")
GAME_COLUMNS = ("game", "d", "reached", "clicks", "peeks", "reason", "seconds", "decisions", "first_wrong_step",
                "wrong", "pool_miss", "history_miss", "choice_miss")


def pagerank(graph, damping: float = 0.85, iterations: int = 100, tol: float = 1e-10) -> np.ndarray:
    """Power-iteration PageRank of the directed graph (dangling mass spread uniformly)."""
    n = graph.n_nodes
    out = graph.out_degree().astype(np.float64)
    sources = np.repeat(np.arange(n), graph.out_degree())
    pr = np.full(n, 1.0 / n)
    for _ in range(iterations):
        share = np.divide(pr, out, out=np.zeros(n), where=out > 0)
        new = np.bincount(graph.indices, weights=share[sources], minlength=n) * damping
        new += (1.0 - damping + damping * pr[out == 0].sum()) / n
        if np.abs(new - pr).sum() < tol:
            return new
        pr = new
    return pr


def target_distances(graph, target: int) -> np.ndarray:
    d = graph.distances_to(target).astype(np.float64)
    d[d < 0] = np.inf
    return d


class LastScores:
    """Wraps an Information and remembers its last title_scores call, so the diagnosis reuses the ranking the
    environment has just computed for the same page instead of scoring every link twice."""

    def __init__(self, information):
        self.information = information
        self._key, self._scores = None, None

    def title_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        key = (target, current, step, len(candidates))
        if key != self._key:
            self._key, self._scores = key, self.information.title_scores(candidates, target, current, step)
        return self._scores

    def intro_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.information.intro_scores(candidates, target, current, step)


# --- Recording one game in PeekEnv -----------------------------------------------------------------------------
def decision_row(env, action: int, dist: np.ndarray, world: dict, game: int) -> list[float]:
    """The diagnostic description of one click decision (computed beside the game, never given to the policy)."""
    graph, cur, target = env.graph, env.current, env.target
    links = graph.neighbors(cur)
    links = links[~env.visited[links]]
    d_cur = dist[cur]
    good = dist[links] == d_cur - 1
    scores = env.info.title_scores(links, target, cur, env.clicks)
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(links), dtype=np.int64)
    ranks[order] = np.arange(len(links))
    best_good_rank = int(ranks[good].min()) if good.any() else -1
    k = env.k
    tie = len(links) > k and scores[order[k - 1]] == scores[order[k]]
    cand = env.candidates
    first, chosen = int(cand[0]), int(cand[action])
    sims = world["tfidf"].title_scores(np.array([first, chosen]), target, cur, env.clicks)
    out_deg, in_deg, pr = world["out_degree"], world["in_degree"], world["pagerank"]

    def usable(node: int) -> int:
        return int(np.count_nonzero(~env.visited[graph.neighbors(node)]))

    return [game, env.clicks, env.page_peeks > 0, action, len(cand), len(links), d_cur, dist[first], dist[chosen],
            int(good.sum()), int(np.count_nonzero(dist[cand] == d_cur - 1)), best_good_rank, tie,
            float(env.title[0]), float(env.title[action]), float(sims[0]), float(sims[1]), out_deg[first],
            out_deg[chosen], in_deg[first], in_deg[chosen], pr[first], pr[chosen], usable(first), usable(chosen),
            float(np.log1p(out_deg[cand]).mean()), float(pr[cand].mean())]


def play_recorded(env, policy, games: list[int], starts, targets, distances: list[float], world: dict):
    """Plays the games in order; returns (game rows, decision rows). Distances are cached per target."""
    game_rows, decision_rows = [], []
    cached = (None, None)
    for g, start, target, d in zip(games, starts, targets, distances, strict=True):
        began = time.perf_counter()
        if cached[0] != target:
            cached = (target, target_distances(env.graph, target))
        dist = cached[1]
        obs, info = env.reset(options={"start": int(start), "target": int(target)})
        done = info["done"]
        rows = []
        while not done:
            action = policy(obs, env.action_masks())
            if action < env.k:
                rows.append(decision_row(env, action, dist, world, g))
            obs, _, done, _, _ = env.step(action)
        if env.reached:
            reason = "reached"
        elif env.clicks >= env.max_clicks:
            reason = "budget"
        else:
            reason = "dead_end" if env.clicks > 0 else "no_options"
        arr = np.array(rows, dtype=np.float64).reshape(-1, len(DECISION_COLUMNS))
        col = {c: arr[:, i] for i, c in enumerate(DECISION_COLUMNS)}
        wrong = col["d_chosen"] >= col["d_current"]
        first_wrong = int(col["step"][wrong][0]) if wrong.any() else -1
        game_rows.append([g, d, env.reached, env.clicks, env.peeks, REASONS.index(reason),
                          time.perf_counter() - began, len(rows), first_wrong, int(wrong.sum()),
                          int(((col["good_all"] > 0) & (col["good_topk"] == 0)).sum()),
                          int((col["good_all"] == 0).sum()),
                          int(((col["good_topk"] > 0) & (col["d_chosen"] != col["d_current"] - 1)).sum())])
        decision_rows.extend(rows)
    return game_rows, decision_rows


# --- Counterfactual branching ------------------------------------------------------------------------------------
STATE_FIELDS = ("current", "clicks", "peeks", "reached", "done", "page_peeks")
STATE_ARRAYS = ("visited", "candidates", "title", "revealed")


def snapshot(env) -> dict:
    return {**{f: getattr(env, f) for f in STATE_FIELDS}, **{a: getattr(env, a).copy() for a in STATE_ARRAYS}}


def restore(env, state: dict) -> None:
    for f in STATE_FIELDS:
        setattr(env, f, state[f])
    for a in STATE_ARRAYS:
        setattr(env, a, state[a].copy())


def finish(env, policy, obs, done: bool) -> tuple[bool, int, int, bool]:
    while not done:
        obs, _, done, _, _ = env.step(policy(obs, env.action_masks()))
    dead_end = (not env.reached) and env.clicks < env.max_clicks
    return env.reached, env.clicks, env.peeks, dead_end


def counterfactual_game(env, policy, start: int, target: int, rng: np.random.Generator) -> dict | None:
    """Samples one non-peek deviation (click on a candidate other than the first, on a page without peeks) and
    plays two branches from the copied state: the policy's own click, and the forced first candidate; both then
    continue with the same frozen policy. None if the game has no non-peek deviation. The sample is chosen from
    the decisions' kinds only, before any branch is played."""
    obs, info = env.reset(options={"start": start, "target": target})
    done = info["done"]
    decisions = []  # (peeked, action) of every click
    while not done:
        action = policy(obs, env.action_masks())
        if action < env.k:
            decisions.append((env.page_peeks > 0, action))
        obs, _, done, _, _ = env.step(action)
    original = (env.reached, env.clicks, env.peeks)
    eligible = [i for i, (peeked, a) in enumerate(decisions) if a != 0 and not peeked]
    peek_deviations = sum(1 for peeked, a in decisions if a != 0 and peeked)
    if not eligible:
        return {"sampled": False, "peek_deviations": peek_deviations, "decisions": len(decisions)}
    j = int(rng.choice(eligible))
    obs, info = env.reset(options={"start": start, "target": target})
    done, seen = info["done"], 0
    while True:
        action = policy(obs, env.action_masks())
        if action < env.k:
            if seen == j:
                break
            seen += 1
        obs, _, done, _, _ = env.step(action)
    state, step = snapshot(env), env.clicks
    dist = target_distances(env.graph, target)
    d_cur, d_first, d_chosen = dist[env.current], dist[env.candidates[0]], dist[env.candidates[action]]
    obs_a, _, done_a, _, _ = env.step(action)
    a = finish(env, policy, obs_a, done_a)
    restore(env, state)
    obs_b, _, done_b, _, _ = env.step(0)
    b = finish(env, policy, obs_b, done_b)
    return {"sampled": True, "peek_deviations": peek_deviations, "decisions": len(decisions), "index": j,
            "step": step, "d_current": d_cur, "d_first": d_first, "d_chosen": d_chosen, "rl": a, "first": b,
            "reproduced": a[:3] == original}


# --- Worker processes ---------------------------------------------------------------------------------------------
_W: dict = {}


def _init(starts, targets, classifier_path: str, pr: np.ndarray) -> None:
    import datasets
    import rl_agent

    rl_agent._init_worker("trwiki", starts, targets, False, classifier_path)
    graph = rl_agent._worker["graph"]
    tfidf = datasets.load_information("trwiki", "tfidf", [])  # trwiki texts do not need the article names
    bilge = datasets.load_information("trwiki", "bilge", [])
    _W.update(graph=graph, tfidf=tfidf, bilge=bilge, pagerank=pr, out_degree=graph.out_degree(),
              in_degree=np.bincount(graph.indices, minlength=graph.n_nodes))


def _env_and_policy(agent: dict):
    import rl_agent
    from peek_env import PeekEnv

    if agent["information"] == "lgbm":
        env = rl_agent._spec_env(tuple(agent["spec"]), agent["c"])
        policy = rl_agent._worker_policy(tuple(agent["spec"]), env)
    else:
        env = PeekEnv(_W["graph"], _W[agent["information"]], agent["c"], rl_agent._worker["sample"],
                      max_clicks=rl_agent.MAX_CLICKS)
        policy = rl_agent.expert_for(0.0, False)
    env.info = LastScores(env.info)
    return env, policy


def _agents_task(task):
    agent, games, starts, targets, distances = task
    env, policy = _env_and_policy(agent)
    return play_recorded(env, policy, games, starts, targets, distances, _W)


def _cf_task(task):
    agent, games, starts, targets = task
    env, policy = _env_and_policy(agent)
    out = []
    for g, s, t in zip(games, starts, targets, strict=True):
        row = counterfactual_game(env, policy, int(s), int(t), np.random.default_rng([CF_SEED, g]))
        out.append({"game": g, **row})
    return out


def agent_list(model_dir: Path, round3_dir: Path) -> list[dict]:
    from rl_evaluation import THRESHOLDS

    selection = json.loads((model_dir / "selection.json").read_text(encoding="utf-8"))
    chosen = json.loads((round3_dir / "selection_round3.json").read_text(encoding="utf-8"))["models"]
    taus = json.loads((model_dir / THRESHOLDS).read_text(encoding="utf-8"))["taus"]
    agents = [{"name": "never_peek", "spec": ["expert", 0.0], "c": 0.02, "information": "lgbm"},
              {"name": "always_peek", "spec": ["expert", float("inf")], "c": 0.02, "information": "lgbm"},
              {"name": "tfidf_greedy", "spec": ["expert", 0.0], "c": 0.02, "information": "tfidf"},
              {"name": "bilge_greedy", "spec": ["expert", 0.0], "c": 0.02, "information": "bilge"}]
    tau_set = sorted({float(taus[f"{c:g}"]) for c in COSTS})
    agents += [{"name": f"threshold_tau{t:g}", "spec": ["expert", t], "c": 0.02, "information": "lgbm"}
               for t in tau_set]
    for c in COSTS:
        key = f"{c:g}"
        agents.append({"name": f"gated_c{key}", "spec": list(selection["gate"][key]), "c": c, "information": "lgbm"})
        for group, label in (("round2", "rl2"), ("round3", "b2")):
            for seed, m in enumerate(chosen[key][group]):
                agents.append({"name": f"{label}_c{key}_seed{seed}", "spec": ["model", m["path"]], "c": c,
                               "information": "lgbm"})
    return agents


def _pool(workers: int, pairs, classifier_path: str, pr: np.ndarray):
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(workers, initializer=_init, initargs=(pairs.starts, pairs.targets, classifier_path, pr))


def _chunks(pairs, size: int = 40):
    """Tasks in target order (so that each worker reuses its BFS); results are put back by game index."""
    order = np.argsort(pairs.targets, kind="stable")
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        yield (idx.tolist(), pairs.starts[idx].tolist(), pairs.targets[idx].tolist(),
               pairs.distances[idx].astype(float).tolist())


def stage_agents(args, out: Path, pairs, classifier_path: str, pr: np.ndarray, model_dir: Path,
                 round3_dir: Path) -> None:
    agents = agent_list(model_dir, round3_dir)
    if args.only:
        agents = [a for a in agents if a["name"] in args.only.split(",")]
    (out / "agents").mkdir(parents=True, exist_ok=True)
    with _pool(args.workers, pairs, classifier_path, pr) as pool:
        for agent in agents:
            target = out / "agents" / f"{agent['name']}.npz"
            if target.exists():
                print(f"{agent['name']}: exists, skipped", flush=True)
                continue
            t0 = time.perf_counter()
            parts = list(pool.map(_agents_task, [(agent, *c) for c in _chunks(pairs)]))
            games = np.array([r for p in parts for r in p[0]], dtype=np.float64)
            decisions = np.array([r for p in parts for r in p[1]], dtype=np.float64)
            games = games[np.argsort(games[:, 0], kind="stable")]
            np.savez_compressed(target, games=games, decisions=decisions.astype(np.float32),
                                game_columns=np.array(GAME_COLUMNS), decision_columns=np.array(DECISION_COLUMNS),
                                agent=json.dumps(agent))
            won = games[:, 2] > 0
            print(f"{agent['name']}: success {won.mean():.3f}, clicks (won) {games[won, 3].mean():.1f}, "
                  f"{len(decisions)} decisions ({time.perf_counter() - t0:.0f} s)", flush=True)


def stage_counterfactual(args, out: Path, pairs, classifier_path: str, pr: np.ndarray, model_dir: Path,
                         round3_dir: Path) -> None:
    agents = [a for a in agent_list(model_dir, round3_dir) if a["name"].startswith("b2_")]
    (out / "counterfactual").mkdir(parents=True, exist_ok=True)
    with _pool(args.workers, pairs, classifier_path, pr) as pool:
        for agent in agents:
            target = out / "counterfactual" / f"{agent['name']}.json"
            if target.exists():
                continue
            t0 = time.perf_counter()
            tasks = [(agent, c[0], c[1], c[2]) for c in _chunks(pairs)]
            rows = sorted((r for part in pool.map(_cf_task, tasks) for r in part), key=lambda r: r["game"])
            target.write_text(json.dumps({"agent": agent, "rows": rows}, default=float), encoding="utf-8")
            sampled = [r for r in rows if r["sampled"]]
            print(f"{agent['name']}: {len(sampled)} sampled, reproduced "
                  f"{sum(r['reproduced'] for r in sampled)} ({time.perf_counter() - t0:.0f} s)", flush=True)


# --- Rules and candidate oracles with nav_game --------------------------------------------------------------------
_R: dict = {}


def _init_rules() -> None:
    import training

    graph, _articles, info, _meta, _splits = training.load_trained("trwiki")
    _R.update(graph=graph, info=info)


def _rules_task(task):
    import hashlib

    from nav_game import DistanceOracle, backtrack_rule, first_candidate, play

    mode, kind, k, games, starts, targets = task
    graph, info = _R["graph"], _R["info"]
    log: list = []
    if kind == "oracle":
        policy = DistanceOracle(graph)
    elif mode == "g2b":
        policy = backtrack_rule(log=log)
    else:
        policy = first_candidate
    results, hashes, logs = [], [], []
    for g, s, t in zip(games, starts, targets, strict=True):
        log.clear()
        r = play(graph, info, policy, int(s), int(t), mode, 100, k)
        results.append(r)
        hashes.append(hashlib.sha256(np.asarray(r.path, dtype=np.int64).tobytes()).hexdigest()[:16])
        logs.extend((g, *entry) for entry in log)
    return games, results, hashes, logs


def stage_rules(args, out: Path, pairs) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from nav_metrics import NavRecords

    runs = [("g1", "greedy", 10), ("g2a", "greedy", 10), ("g2b", "greedy", 10)]
    runs += [("g1", "oracle", k) for k in ORACLE_K]
    (out / "rules").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=_init_rules) as pool:
        for mode, kind, k in runs:
            name = f"{mode}_{kind}_k{k if k else 'all'}"
            target = out / "rules" / f"{name}.npz"
            if target.exists():
                continue
            t0 = time.perf_counter()
            tasks = [(mode, kind, k, *c[:3]) for c in _chunks(pairs)]
            parts = list(pool.map(_rules_task, tasks))
            games = np.concatenate([np.array(p[0]) for p in parts])
            results = [r for p in parts for r in p[1]]
            hashes = np.array([h for p in parts for h in p[2]])
            order = np.argsort(games, kind="stable")
            results = [results[i] for i in order]
            records = NavRecords.from_results(results, pairs.distances)
            records.save(target)
            np.savez_compressed(out / "rules" / f"{name}_extra.npz", path_hash=hashes[order],
                                log=np.array([x for p in parts for x in p[3]], dtype=np.float64).reshape(-1, 5))
            print(f"{name}: success {records.reached.mean():.3f} ({time.perf_counter() - t0:.0f} s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    import datasets
    import training
    from nav_metrics import manifest, sha256, write_json
    from nav_sets import ACTIVE, load_development_set, nav_root
    from rl_evaluation import ROUND3_DIR, STATES

    parser = argparse.ArgumentParser(description="Navigation diagnosis on the selection set (protocol v2)")
    parser.add_argument("stage", choices=["agents", "counterfactual", "rules"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", default="", help="comma-separated agent names (agents stage)")
    parser.add_argument("--limit", type=int, default=0, help="first n selection pairs only (timing runs)")
    parser.add_argument("--version", default=VERSION)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    out = nav_root() / args.version
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_development_set("selection")
    if args.limit:
        pairs = SimpleNamespace(starts=pairs.starts[:args.limit], targets=pairs.targets[:args.limit],
                                distances=pairs.distances[:args.limit])
    model_dir = datasets.model_dir("trwiki") / "rl"
    round3_dir = datasets.model_dir("trwiki") / ROUND3_DIR
    classifier_path = str(datasets.model_dir("trwiki") / STATES / "gate_classifier.txt")
    if args.stage == "rules":
        stage_rules(args, out, pairs)
    else:
        graph = training.load_trained("trwiki")[0]
        pr_path = out / "pagerank.npy"
        if not pr_path.exists():
            np.save(pr_path, pagerank(graph))
        pr = np.load(pr_path)
        stage = stage_agents if args.stage == "agents" else stage_counterfactual
        stage(args, out, pairs, classifier_path, pr, model_dir, round3_dir)
    selection_file = nav_root() / ACTIVE["selection"][0] / ACTIVE["selection"][1]
    write_json(out / f"manifest_{args.stage}.json",
               manifest({"selection": selection_file, "phase4_title_model": datasets.model_dir("trwiki") / "title.txt"},
                        {**vars(args), "selection_sha256": sha256(selection_file)}, started))
    print(f"Saved: {out} ({time.perf_counter() - started:.0f} s)")


if __name__ == "__main__":
    main()
