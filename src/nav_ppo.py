"""Navigation PPO pilot (prompt 07; protocol v2.1 addendum; nav/ppo_pilot_v1/preregistration.md).

    python -m nav_ppo draw            # checkpoint set (validation half A, [0, 61]) and training pool ([0, 62])
    python -m nav_ppo check           # untrained: vector env vs single env with fixed actions; throughput
    python -m nav_ppo lock            # training lock: preregistration, data, settings and code hashes
    python -m nav_ppo train --seed S  # one seed, exactly 300,000 policy steps; checkpoints 50k/100k/200k/300k
    python -m nav_ppo checkpoints     # 12 checkpoints and N4 on the checkpoint set; per-seed choice; lock
    python -m nav_ppo selection       # the three chosen models, PPO-Full and PPO-First, 3,200 selection games each

Binary decision of nav_env: a0 = first N4 (C_lambdarank) candidate, a1 = best Bilge candidate among the same top 10.
A policy step is a disagreement only. Reward R2 at the end of the game, gamma = 1 (nav_gym.BinaryNavEnv). The
diagnostics hook is off in training. d0 is used for the terminal reward and for off-policy evaluation only.
Confirmation and test sets are never loaded here. Outputs go to nav/ppo_pilot_v1; nothing is overwritten.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from nav_env import FEATURES, NavCore, decision_features, observation

VERSION = "ppo_pilot_v1"
PREREGISTRATION = "preregistration.md"
SEEDS = (0, 1, 2)
N_ENVS, N_STEPS = 4, 500  # 2,000 policy steps per rollout
UPDATES = 150  # rollouts (one optimisation each): 300,000 policy steps
TOTAL_STEPS = N_ENVS * N_STEPS * UPDATES
CHECKPOINTS = {25: "050k", 50: "100k", 100: "200k", 150: "300k"}  # optimisations completed -> name
PPO_SETTINGS = {"learning_rate": 3e-4, "n_steps": N_STEPS, "batch_size": 200, "n_epochs": 5, "gamma": 1.0,
                "gae_lambda": 0.97, "clip_range": 0.2, "ent_coef": 0.01, "vf_coef": 0.5, "max_grad_norm": 0.5,
                "normalize_advantage": True}
NET = {"pi": [64, 64], "vf": [64, 64], "activation": "tanh"}
TORCH_THREADS = 4
CHECKPOINT_DRAW = {"targets": 200, "generator": 61, "per_stratum": 1}
TRAIN_POOL = {"targets": 5000, "generator": 62, "per_stratum": 1}
TASK_STREAM = 63  # per seed and environment: default_rng([seed, 63, env_index])
STOP_PAIRS = {"pairs": 1000, "generator": 40}  # the rankers' early-stopping pairs (regenerated in memory)
MAX_SUCCESS_LOSS = 0.02
STRATA = ("2", "3", "4", "5+")
GAME_COLUMNS = ("game", "reached", "reason", "clicks", "forward_choices", "policy_steps", "model_calls", "a1_first",
                "a1_later", "first_action")
DECISION_COLUMNS = ("game", "clicks", "action", "model_called", "estimate", "lr_gap_a0_a1", "a1_lr_rank")
REASON_CODES = {"reached": 0, "budget": 1, "dead_end": 2, "no_options": 3}
CODE_FILES = ("nav_ppo.py", "nav_ppo_report.py", "nav_env.py", "nav_gym.py", "nav_reward.py", "nav_pre_rl.py",
              "nav_pairs.py", "nav_sets.py", "nav_metrics.py", "nav_rankers.py", "nav_game.py")


def out_dir() -> Path:
    from nav_sets import nav_root

    return nav_root() / VERSION


def code_hashes() -> dict[str, str]:
    from nav_metrics import sha256

    here = Path(__file__).resolve().parent
    return {f: sha256(here / f) for f in CODE_FILES if (here / f).exists()}


# --- Task streams ---------------------------------------------------------------------------------------------------
class TaskStream:
    """Endless training tasks for one environment: blocks of four tasks, one per stratum in a shuffled order, each
    drawn uniformly (with replacement) from that stratum of the shared pool. The stratum balance holds in the
    original task stream; decision-free games are not replaced. plays counts how often each pool task was used."""

    def __init__(self, starts, targets, distances, strata, seed: int, env_index: int):
        self.starts, self.targets, self.distances = (np.asarray(x) for x in (starts, targets, distances))
        strata = np.asarray(strata).astype(str)
        self.by_stratum = [np.flatnonzero(strata == s) for s in STRATA]
        if any(len(x) == 0 for x in self.by_stratum):
            raise ValueError("every stratum needs tasks")
        self.rng = np.random.default_rng([seed, TASK_STREAM, env_index])
        self.block: list[int] = []
        self.plays = np.zeros(len(self.starts), dtype=np.int64)

    def __call__(self, _env_rng=None) -> tuple[int, int, int]:
        if not self.block:
            order = self.rng.permutation(len(STRATA))
            self.block = [int(self.rng.choice(self.by_stratum[s])) for s in order]
        i = self.block.pop(0)
        self.plays[i] += 1
        return int(self.starts[i]), int(self.targets[i]), int(self.distances[i])


def make_env_fns(world: dict, pool: dict, seed: int, n_envs: int = N_ENVS):
    """Gymnasium environments sharing the read-only models of one process; separate game states and streams."""
    from nav_gym import BinaryNavEnv

    def make(i):
        def fn():
            core = NavCore(world["graph"], world["ranking"], world["bilge"], world["phase4"])
            return BinaryNavEnv(core, TaskStream(pool["starts"], pool["targets"], pool["distances"], pool["strata"],
                                                 seed, i))
        return fn
    return [make(i) for i in range(n_envs)]


# --- Checkpoint timing and choice (pure functions, tested) ----------------------------------------------------------
def checkpoint_due(num_timesteps: int, n_updates: int, n_epochs: int, rollout: int = N_ENVS * N_STEPS) -> str | None:
    """Name of the checkpoint to write at the start of a rollout, after the previous optimisation has finished.
    num_timesteps counts policy steps; n_updates is SB3's gradient-epoch counter (n_epochs per optimisation)."""
    done, rest = divmod(num_timesteps, rollout)
    if rest or n_updates != done * n_epochs:
        raise RuntimeError(f"rollout and optimisation counters disagree: {num_timesteps} steps, {n_updates} updates")
    name = CHECKPOINTS.get(done)
    return None if done == UPDATES else name  # the last one is written after learn() returns


def choose_checkpoint(rows: list[dict]) -> dict:
    """rows: per checkpoint {'name', 'order', 'spl', 'success', 'success_diff'} (unrounded, stratum-equal; the
    difference is against N4 on the same tasks). Eligible: success_diff >= -0.02. Highest SPL; exact ties: higher
    success, then the earlier checkpoint. None eligible: the last checkpoint, flagged as failing the guard."""
    eligible = [r for r in rows if r["success_diff"] >= -MAX_SUCCESS_LOSS]
    if not eligible:
        last = max(rows, key=lambda r: r["order"])
        return {"chosen": last["name"], "passed_success_guard": False,
                "reason": "no checkpoint met the success guard; the last checkpoint is carried forward"}
    best = sorted(eligible, key=lambda r: (-r["spl"], -r["success"], r["order"]))[0]
    return {"chosen": best["name"], "passed_success_guard": True,
            "reason": "highest stratum-equal SPL among checkpoints with success difference >= -0.02"}


def seed_mean(values: np.ndarray) -> np.ndarray:
    """Task-wise mean over seeds (rows = seeds, columns = tasks in the same order)."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("expected seeds x tasks")
    return values.mean(axis=0)


def first_click_rule(clicks: int, decide) -> int:
    """PPO-First: the model decides only on the start page (clicks == 0); a0 everywhere else."""
    return int(decide()) if clicks == 0 else 0


# --- Draws ----------------------------------------------------------------------------------------------------------
def stop_targets(graph, splits, meta, selection, pilot) -> np.ndarray:
    """Unique targets of the rankers' 1,000 early-stopping pairs, regenerated exactly as nav_rankers.stage_train."""
    from nav_pilot import validation_halves
    from pairs import random_pairs

    half_a, _ = validation_halves(splits, meta["seed"])
    stop_pool = np.setdiff1d(half_a, np.union1d(selection.targets, pilot.targets))
    stop = random_pairs(graph, STOP_PAIRS["pairs"], np.random.default_rng([meta["seed"], STOP_PAIRS["generator"]]),
                        target_nodes=stop_pool)
    return np.unique(stop.targets)


def eligible_targets(graph, start_pool, targets) -> int:
    """Targets with at least one start in every stratum (no random numbers used)."""
    from nav_metrics import stratum

    ok = np.zeros(graph.n_nodes, dtype=bool)
    ok[np.asarray(start_pool)] = True
    n = 0
    for t in np.asarray(targets).tolist():
        d = graph.distances_to(t)
        labels = stratum(np.maximum(d, 1))
        usable = ok & (d > 0)
        n += all(np.any(usable & (labels == s)) for s in STRATA)
    return n


def stage_draw(args) -> None:
    import training
    from nav_metrics import manifest, sha256, write_json
    from nav_pairs import fingerprint, stratified_draw
    from nav_pilot import validation_halves
    from nav_rankers import ranker_dir
    from nav_sets import load_development_set, load_pairs, nav_root

    started = time.perf_counter()
    out = out_dir()
    prereg = check_preregistration(out)
    for name in ("checkpoint_set.npz", "train_pool.npz"):
        if (out / name).exists():
            raise SystemExit(f"{out / name} already exists: the draws are frozen")
    graph, _articles, _info, meta, splits = training.load_trained("trwiki")
    selection = load_development_set("selection")
    pilot = load_pairs(ranker_dir("pilot_v1") / "pairs.npz")
    calibration = load_pairs(nav_root() / "pre_rl_v1" / "calibration" / "pairs.npz")
    scc = graph.largest_scc()
    half_a, half_b = validation_halves(splits, meta["seed"])
    stops = stop_targets(graph, splits, meta, selection, pilot)
    candidates = np.setdiff1d(half_a, np.union1d(np.union1d(selection.targets, pilot.targets), stops))
    report: dict = {"checkpoint_set": {
        "half_a_targets": int(len(half_a)), "selection_targets": int(len(np.unique(selection.targets))),
        "pilot_targets": int(len(np.unique(pilot.targets))), "stop_pairs": STOP_PAIRS["pairs"],
        "stop_unique_targets": int(len(stops)), "candidates_after_exclusions": int(len(candidates)),
        "eligible_every_stratum": eligible_targets(graph, scc, candidates),
        "order": "stratified_draw: rng.permutation of the sorted candidate targets, then each target is checked "
                 "for starts in every stratum in that order; the eligibility count above uses no random numbers"}}
    print(f"checkpoint set: {report['checkpoint_set']}", flush=True)
    if report["checkpoint_set"]["eligible_every_stratum"] < CHECKPOINT_DRAW["targets"]:
        write_json(out / "draw_report.json", report)
        raise SystemExit("fewer than 200 eligible targets: no draw, no training (report written)")
    drawn = stratified_draw(graph, scc, candidates, CHECKPOINT_DRAW["targets"], dict.fromkeys(STRATA, 1),
                            np.random.default_rng([meta["seed"], CHECKPOINT_DRAW["generator"]]))
    p = drawn.pairs
    np.savez(out / "checkpoint_set.npz", starts=p.starts, targets=p.targets, distances=p.distances,
             strata=drawn.strata)
    report["checkpoint_set"]["draw"] = drawn.report
    # training pool: original training targets without the 200 calibration targets
    train_targets = np.setdiff1d(splits["train"], calibration.targets)
    pool = stratified_draw(graph, scc, train_targets, TRAIN_POOL["targets"], dict.fromkeys(STRATA, 1),
                           np.random.default_rng([meta["seed"], TRAIN_POOL["generator"]]))
    q = pool.pairs
    np.savez(out / "train_pool.npz", starts=q.starts, targets=q.targets, distances=q.distances, strata=pool.strata)
    report["train_pool"] = {"train_targets_without_calibration": int(len(train_targets)), "draw": pool.report}

    def pair_set(x):
        return set(zip(x.starts.tolist(), x.targets.tolist(), strict=True))

    ck_t, tr_t = set(p.targets.tolist()), set(q.targets.tolist())
    sets = {"selection": selection, "pilot": pilot, "calibration": calibration}
    report["separation"] = {
        "checkpoint_targets_in_half_a": ck_t <= set(half_a.tolist()),
        "checkpoint_targets_in_half_b": len(ck_t & set(half_b.tolist())),
        "checkpoint_targets_in_train_or_test_split": len(ck_t & (set(splits["train"].tolist())
                                                                 | set(splits["test"].tolist()))),
        "checkpoint_and_stop_targets": len(ck_t & set(stops.tolist())),
        **{f"checkpoint_and_{k}_targets": len(ck_t & set(v.targets.tolist())) for k, v in sets.items()},
        **{f"checkpoint_and_{k}_pairs": len(pair_set(p) & pair_set(v)) for k, v in sets.items()},
        "pool_targets_in_train_split": tr_t <= set(splits["train"].tolist()),
        "pool_targets_in_validation_or_test": len(tr_t & (set(splits["validation"].tolist())
                                                          | set(splits["test"].tolist()))),
        **{f"pool_and_{k}_targets": len(tr_t & set(v.targets.tolist())) for k, v in sets.items()},
        "pool_and_checkpoint_targets": len(tr_t & ck_t), "pool_and_stop_targets": len(tr_t & set(stops.tolist())),
        "checkpoint_unique_pairs": len(pair_set(p)) == len(p.starts),
        "checkpoint_strata": {s: int((drawn.strata == s).sum()) for s in STRATA},
        "pool_strata": {s: int((pool.strata == s).sum()) for s in STRATA}}
    report["fingerprints"] = {"checkpoint_set": {k: len(v) for k, v in fingerprint(p).items()}}
    report["sha256"] = {"checkpoint_set": sha256(out / "checkpoint_set.npz"),
                        "train_pool": sha256(out / "train_pool.npz")}
    sep = report["separation"]
    bad = [k for k, v in sep.items() if (isinstance(v, bool) and not v and k != "checkpoint_targets_in_half_a")
           or (isinstance(v, int) and not isinstance(v, bool) and v != 0)]
    if not sep["checkpoint_targets_in_half_a"] or not sep["pool_targets_in_train_split"] or bad:
        write_json(out / "draw_report.json", report)
        raise SystemExit(f"separation failed: {bad}")
    write_json(out / "draw_report.json", report)
    write_json(out / "draw_manifest.json", manifest(
        {"checkpoint_set": out / "checkpoint_set.npz", "train_pool": out / "train_pool.npz",
         "preregistration": out / PREREGISTRATION},
        {**vars(args), "preregistration_sha256": prereg["sha256"], "code_sha256": code_hashes()}, started))
    print(json.dumps(sep, indent=1), flush=True)


def check_preregistration(out: Path) -> dict:
    from nav_metrics import sha256

    reg = json.loads((out / "preregistration.json").read_text(encoding="utf-8"))
    if sha256(out / reg["file"]) != reg["sha256"]:
        raise SystemExit("the preregistration changed after it was recorded")
    return reg


def load_npz_pairs(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in ("starts", "targets", "distances", "strata")}


# --- Untrained environment check -------------------------------------------------------------------------------------
def stage_check(args) -> None:
    """Fixed actions through SB3's DummyVecEnv (4 environments, automatic reset) on the first calibration tasks,
    against single-environment games; then the throughput of the vector environment. No model is trained."""
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv

    import nav_pre_rl
    from nav_gym import BinaryNavEnv, TasksExhausted
    from nav_metrics import write_json
    from nav_sets import load_pairs, nav_root

    out = out_dir()
    target = out / "env_check.json"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    torch.set_num_threads(TORCH_THREADS)
    nav_pre_rl._init_worker(args.rankers)
    world = nav_pre_rl._WORLD
    cal = load_pairs(nav_root() / "pre_rl_v1" / "calibration" / "pairs.npz")
    n = args.check_games
    tasks = list(zip(cal.starts[:n].tolist(), cal.targets[:n].tolist(), cal.distances[:n].tolist(), strict=True))
    result: dict = {"games": n}
    for kind in ("a0", "a1"):
        action = 0 if kind == "a0" else 1
        single = BinaryNavEnv(NavCore(world["graph"], world["ranking"], world["bilge"], world["phase4"]), tasks)
        expected = {}
        for t in tasks:
            single.tasks = iter([t])
            try:
                single.reset()
            except TasksExhausted:  # a decision-free task
                expected[t[:2]] = single.decisionless[-1]
                continue
            done = False
            while not done:
                _, _, done, _, _ = single.step(action)
            expected[t[:2]] = single.finished[-1]
        # four environments, each with its own share of the tasks; automatic reset after every game
        shares = [tasks[i::N_ENVS] for i in range(N_ENVS)]

        def fn(share):
            def make():
                return BinaryNavEnv(NavCore(world["graph"], world["ranking"], world["bilge"], world["phase4"]),
                                    share)
            return make
        venv = DummyVecEnv([fn(s) for s in shares])
        got, steps, terminal_obs_ok = {}, 0, True
        try:
            obs = venv.reset()
            while True:
                obs, rewards, dones, infos = venv.step(np.full(N_ENVS, action))
                steps += 1
                for i, d in enumerate(dones):
                    if d:
                        terminal_obs_ok &= "terminal_observation" in infos[i]
                        terminal_obs_ok &= not infos[i].get("TimeLimit.truncated", False)
        except TasksExhausted:  # the first environment that runs out of tasks ends the check
            result[f"{kind}_stopped_by"] = "TasksExhausted"
        for env in venv.envs:
            for r in env.finished + env.decisionless:
                got[(r["start"], r["target"])] = r
        compared = [k for k in got if k in expected]
        same = all({f: got[k][f] for f in ("reached", "clicks", "policy_steps", "r2")}
                   == {f: expected[k][f] for f in ("reached", "clicks", "policy_steps", "r2")} for k in compared)
        result[kind] = {"single_games": len(expected), "vector_games_completed": len(got),
                        "compared": len(compared), "identical": bool(same),
                        "terminal_observation_kept": terminal_obs_ok, "vector_steps_called": steps}
        print(f"  {kind}: {result[kind]}", flush=True)
    # throughput on the training pool with alternating fixed actions (no learning)
    pool = load_npz_pairs(out / "train_pool.npz")
    venv = DummyVecEnv(make_env_fns(world, pool, seed=99))
    venv.reset()
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    for _ in range(args.throughput_steps):
        venv.step(rng.integers(0, 2, N_ENVS))
    seconds = time.perf_counter() - t0
    steps = args.throughput_steps * N_ENVS
    result["throughput"] = {"policy_steps": steps, "seconds": seconds, "steps_per_second": steps / seconds,
                            "estimated_hours_per_seed_env_only": TOTAL_STEPS / (steps / seconds) / 3600,
                            "note": "random fixed actions (p = 0.5), seed 99 stream, not a training stream"}
    print(f"  throughput: {result['throughput']}", flush=True)
    result["ok"] = all(result[k]["identical"] and result[k]["terminal_observation_kept"] for k in ("a0", "a1"))
    write_json(target, result)


# --- Training -----------------------------------------------------------------------------------------------------
def stage_lock(args) -> None:
    from nav_metrics import sha256, write_json

    out = out_dir()
    target = out / "train_lock.json"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    prereg = check_preregistration(out)
    check = json.loads((out / "env_check.json").read_text(encoding="utf-8"))
    if not check["ok"]:
        raise SystemExit("environment check failed")
    import stable_baselines3
    import torch

    write_json(target, {
        "preregistration_sha256": prereg["sha256"], "code_sha256": code_hashes(),
        "data_sha256": {"checkpoint_set": sha256(out / "checkpoint_set.npz"),
                        "train_pool": sha256(out / "train_pool.npz"), "env_check": sha256(out / "env_check.json")},
        "settings": {"ppo": PPO_SETTINGS, "net": NET, "n_envs": N_ENVS, "updates": UPDATES,
                     "total_policy_steps": TOTAL_STEPS, "checkpoints": CHECKPOINTS, "seeds": SEEDS,
                     "task_stream": TASK_STREAM, "torch_threads": TORCH_THREADS, "vec_env": "DummyVecEnv"},
        "versions": {"torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__},
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"Saved: {target}")


def check_lock(out: Path) -> dict:
    lock = json.loads((out / "train_lock.json").read_text(encoding="utf-8"))
    check_preregistration(out)
    now = code_hashes()
    changed = [f for f in ("nav_ppo.py", "nav_env.py", "nav_gym.py", "nav_reward.py", "nav_pre_rl.py", "nav_game.py")
               if now.get(f) != lock["code_sha256"].get(f)]
    if changed:
        raise SystemExit(f"code changed after the lock: {changed}")
    return lock


def stage_train(args) -> None:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv

    import nav_pre_rl
    from nav_metrics import sha256, write_json

    out = out_dir()
    check_lock(out)
    seed = args.seed
    if seed not in SEEDS:
        raise SystemExit(f"seed {seed} is not preregistered")
    run = out / "seeds" / f"seed{seed}"
    if run.exists():
        raise SystemExit(f"{run} already exists: no second run of a seed (resume needs a separate decision)")
    run.mkdir(parents=True)
    started = time.perf_counter()
    torch.set_num_threads(TORCH_THREADS)
    nav_pre_rl._init_worker(args.rankers)
    pool = load_npz_pairs(out / "train_pool.npz")
    venv = DummyVecEnv(make_env_fns(nav_pre_rl._WORLD, pool, seed))
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0,
                policy_kwargs={"net_arch": {"pi": NET["pi"], "vf": NET["vf"]}, "activation_fn": torch.nn.Tanh},
                **PPO_SETTINGS)
    model.set_logger(configure(str(run / "sb3"), ["csv"]))
    log = (run / "episodes.jsonl").open("w", encoding="utf-8")
    saved: dict[str, dict] = {}

    def save(name: str) -> None:
        path = run / f"checkpoint_{name}.zip"
        model.save(path)
        updates = model.num_timesteps // (N_ENVS * N_STEPS)
        saved[name] = {"path": str(path), "sha256": sha256(path), "policy_steps": int(model.num_timesteps),
                       "optimisations": int(updates), "sb3_n_updates": int(model._n_updates),
                       "seconds": time.perf_counter() - started}
        print(f"  seed {seed}: checkpoint {name} at {model.num_timesteps} steps "
              f"({saved[name]['seconds'] / 60:.1f} min)", flush=True)

    class Log(BaseCallback):
        def _on_rollout_start(self) -> None:
            name = checkpoint_due(self.model.num_timesteps, self.model._n_updates, PPO_SETTINGS["n_epochs"])
            if name is not None:
                save(name)

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            finished, free = [], []
            for f, d in self.training_env.env_method("drain"):
                finished += f
                free += d
            games = finished + free
            row = {"rollout": int(self.model.num_timesteps // (N_ENVS * N_STEPS)),
                   "policy_steps": int(self.model.num_timesteps), "games": len(games),
                   "decision_free": len(free), "seconds": time.perf_counter() - started}
            if games:
                d0 = np.array([g["d0"] for g in games])
                labels = np.where(d0 >= 5, "5+", d0.astype(str))
                r2 = np.array([g["r2"] for g in games])
                reached = np.array([g["reached"] for g in games], dtype=float)
                row.update({
                    "strata": {s: int((labels == s).sum()) for s in STRATA},
                    "mean_r2": float(r2.mean()), "success": float(reached.mean()),
                    "spl_stratum_equal": float(np.mean([r2[labels == s].mean() for s in STRATA]))
                    if all((labels == s).any() for s in STRATA) else None,
                    "clicks": int(sum(g["clicks"] for g in games)),
                    "game_policy_steps": int(sum(g["policy_steps"] for g in games)),
                    "a1_first": int(sum(g["a1_first"] for g in games)),
                    "a1_later": int(sum(g["a1_later"] for g in games))})
            log.write(json.dumps(row) + "\n")
            log.flush()

    model.learn(total_timesteps=TOTAL_STEPS, callback=Log(), log_interval=1, progress_bar=False)
    model.logger.dump(model.num_timesteps)
    log.close()
    if model.num_timesteps != TOTAL_STEPS or model._n_updates != UPDATES * PPO_SETTINGS["n_epochs"]:
        raise SystemExit(f"unexpected counters: {model.num_timesteps} steps, {model._n_updates} updates")
    save(CHECKPOINTS[UPDATES])
    reloaded = PPO.load(run / f"checkpoint_{CHECKPOINTS[UPDATES]}.zip", device="cpu")
    same = all(torch.equal(a, b) for a, b in zip(model.policy.state_dict().values(),
                                                  reloaded.policy.state_dict().values(), strict=True))
    plays = np.sum([env.sampler.plays for env in venv.envs], axis=0)
    counters = {"finished": int(sum(env.n_finished for env in venv.envs)),
                "decision_free": int(sum(env.n_decisionless for env in venv.envs))}
    write_json(run / "manifest.json", {
        "seed": seed, "checkpoints": saved, "final_equals_last_update": bool(same),
        "policy_steps": int(model.num_timesteps), "sb3_n_updates": int(model._n_updates),
        "games_completed": counters, "pool_tasks_played": int((plays > 0).sum()),
        "pool_plays_total": int(plays.sum()), "pool_max_plays_per_task": int(plays.max()),
        "games_in_progress_at_end": N_ENVS, "seconds": time.perf_counter() - started,
        "code_sha256": code_hashes(), "lock_sha256": sha256(out / "train_lock.json"),
        "seeds": {"sb3_seed": seed, "task_streams": [[seed, TASK_STREAM, i] for i in range(N_ENVS)]}})
    if not same:
        raise SystemExit("the 300k file differs from the last updated parameters")
    print(f"seed {seed} done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


# --- Evaluation (no learning, deterministic actions) ---------------------------------------------------------------
_MODELS: dict = {}


def _eval_init(version: str, threads: int = 1) -> None:
    import torch

    import nav_pre_rl

    torch.set_num_threads(threads)
    nav_pre_rl._init_worker(version)


def _eval_chunk(task):
    """task = (model path or None for N4, mode 'full' | 'first', games, starts, targets)."""
    from nav_pre_rl import _WORLD

    path, mode, games, starts, targets = task
    model = None
    if path is not None:
        if path not in _MODELS:
            from stable_baselines3 import PPO

            _MODELS[path] = PPO.load(path, device="cpu")
        model = _MODELS[path]
    core = NavCore(_WORLD["graph"], _WORLD["ranking"], _WORLD["bilge"], _WORLD["phase4"])
    rows, decisions = [], []
    i_est, i_gap, i_rank = (FEATURES.index(f) for f in ("estimate", "lr_gap_a0_a1", "a1_lr_rank"))
    for g, s, t in zip(games, starts, targets, strict=True):
        calls = a1_first = a1_later = 0
        first = -1
        point = core.reset(s, t)
        while point is not None:
            raw = decision_features(point)

            def decide(raw=raw):
                action, _ = model.predict(observation(raw), deterministic=True)
                return int(action)

            if model is None:
                action, called = 0, 0
            elif mode == "first":
                called = int(point.clicks == 0)
                action = first_click_rule(point.clicks, decide)
            else:
                action, called = decide(), 1
            calls += called
            if point.clicks == 0:
                first = action
            if action == 1:
                a1_first += point.clicks == 0
                a1_later += point.clicks > 0
            decisions.append([g, point.clicks, action, called, raw[i_est], raw[i_gap], raw[i_rank]])
            point = core.step(action)
        rows.append([g, int(core.reached), REASON_CODES[core.reason], core.clicks, core.forward_choices,
                     core.policy_steps, calls, a1_first, a1_later, first])
    return rows, decisions


def evaluate(pool, path: str | None, mode: str, pairs: dict, file: Path) -> np.ndarray:
    if file.exists():
        raise SystemExit(f"{file} already exists")
    n = len(pairs["starts"])
    chunks = [(path, mode, list(range(i, min(i + 50, n))), pairs["starts"][i:i + 50].tolist(),
               pairs["targets"][i:i + 50].tolist()) for i in range(0, n, 50)]
    parts = list(pool.map(_eval_chunk, chunks))
    games = np.array(sorted((r for p in parts for r in p[0]), key=lambda r: r[0]), dtype=np.int64)
    decisions = np.array([r for p in parts for r in p[1]], dtype=np.float64).reshape(-1, len(DECISION_COLUMNS))
    if not np.array_equal(games[:, 0], np.arange(n)):
        raise RuntimeError("every task must be counted exactly once")
    np.savez_compressed(file, games=games, game_columns=np.array(GAME_COLUMNS), decisions=decisions,
                        decision_columns=np.array(DECISION_COLUMNS), starts=pairs["starts"],
                        targets=pairs["targets"], distances=pairs["distances"])
    return games


def summary(games: np.ndarray, d: np.ndarray) -> dict:
    from nav_metrics import spl, stratum

    g = {c: games[:, i] for i, c in enumerate(GAME_COLUMNS)}
    labels = stratum(d)
    v = spl(g["reached"].astype(bool), d, g["clicks"])
    return {"spl": float(np.mean([v[labels == s].mean() for s in STRATA])),
            "success": float(np.mean([g["reached"][labels == s].mean() for s in STRATA])),
            "policy_steps": int(g["policy_steps"].sum()), "a1_first": int(g["a1_first"].sum()),
            "a1_later": int(g["a1_later"].sum()), "decision_free": int((g["policy_steps"] == 0).sum())}


def stage_checkpoints(args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from nav_metrics import sha256, write_json

    out = out_dir()
    target = out / "checkpoint_choice.json"
    if target.exists():
        raise SystemExit(f"{target} already exists: the choice is locked")
    started = time.perf_counter()
    pairs = load_npz_pairs(out / "checkpoint_set.npz")
    d = pairs["distances"]
    ev = out / "checkpoint_eval"
    ev.mkdir(exist_ok=True)
    manifests = {s: json.loads((out / "seeds" / f"seed{s}" / "manifest.json").read_text(encoding="utf-8"))
                 for s in SEEDS}
    with ProcessPoolExecutor(args.workers, initializer=_eval_init, initargs=(args.rankers,)) as pool:
        n4 = summary(evaluate(pool, None, "full", pairs, ev / "n4.npz"), d)
        print(f"  N4 on the checkpoint set: {n4}", flush=True)
        choice = {"n4": n4, "seeds": {}}
        for s in SEEDS:
            rows = []
            for order, name in enumerate(CHECKPOINTS.values()):
                info = manifests[s]["checkpoints"][name]
                if sha256(Path(info["path"])) != info["sha256"]:
                    raise SystemExit(f"checkpoint file changed: seed {s} {name}")
                res = summary(evaluate(pool, info["path"], "full", pairs, ev / f"seed{s}_{name}.npz"), d)
                rows.append({"name": name, "order": order, **res, "success_diff": res["success"] - n4["success"],
                             "spl_diff": res["spl"] - n4["spl"], "sha256": info["sha256"]})
                print(f"  seed {s} {name}: {rows[-1]}", flush=True)
            pick = choose_checkpoint(rows)
            chosen = next(r for r in rows if r["name"] == pick["chosen"])
            choice["seeds"][str(s)] = {"rows": rows, **pick, "model_path": manifests[s]["checkpoints"][
                pick["chosen"]]["path"], "model_sha256": chosen["sha256"]}
    choice.update({"evaluation": "deterministic (argmax) actions, no learning, the same 800 tasks and frozen N4",
                   "seconds": time.perf_counter() - started, "code_sha256": code_hashes(),
                   "checkpoint_set_sha256": sha256(out / "checkpoint_set.npz")})
    write_json(target, choice)
    print(f"Saved: {target}")


def stage_selection(args) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from nav_metrics import manifest, sha256
    from nav_sets import load_development_set, nav_root

    out = out_dir()
    started = time.perf_counter()
    choice = json.loads((out / "checkpoint_choice.json").read_text(encoding="utf-8"))
    sel = load_development_set("selection")
    pairs = {"starts": sel.starts, "targets": sel.targets, "distances": sel.distances}
    ev = out / "selection"
    ev.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers, initializer=_eval_init, initargs=(args.rankers,)) as pool:
        for s in SEEDS:
            info = choice["seeds"][str(s)]
            if sha256(Path(info["model_path"])) != info["model_sha256"]:
                raise SystemExit(f"chosen model changed: seed {s}")
            for mode in ("full", "first"):
                t0 = time.perf_counter()
                games = evaluate(pool, info["model_path"], mode, pairs, ev / f"seed{s}_{mode}.npz")
                print(f"  seed {s} {mode}: {summary(games, sel.distances)} ({time.perf_counter() - t0:.0f} s)",
                      flush=True)
    files = {"checkpoint_choice": out / "checkpoint_choice.json",
             "selection_set": nav_root() / "sets_v1" / "selection.npz"}
    from nav_metrics import write_json

    write_json(ev / "manifest.json", manifest(files, {**vars(args), "code_sha256": code_hashes()}, started))
    print(f"Saved: {ev}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Navigation PPO pilot (binary a0/a1 decision)")
    parser.add_argument("stage", choices=("draw", "check", "lock", "train", "checkpoints", "selection"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rankers", default="rankers_v1")
    parser.add_argument("--check-games", type=int, default=200)
    parser.add_argument("--throughput-steps", type=int, default=500)
    args = parser.parse_args(argv)
    {"draw": stage_draw, "check": stage_check, "lock": stage_lock, "train": stage_train,
     "checkpoints": stage_checkpoints, "selection": stage_selection}[args.stage](args)


if __name__ == "__main__":
    main()
