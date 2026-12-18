"""Four agents on the same two proposals: A = N4, B / B' = supervised selectors, C = imitation trees, D = PPO-Full
(P4.1, session 20A). R0, G1, H1, budget 100; CPU only. No training, no new RL, no confirmation or final test.

A (N4 always a0) and D (three frozen PPO-Full seeds) are the verified selection records of v1; they are not replayed
(a small sample is replayed once in `check` to verify the engine and the world). B, B', C0, C1 and C2 play the
3,200 selection tasks with their own decisions: 16,000 new games, 28,800 game records in all.

- Engine: nav_env.NavCore (as nav_ppo._eval_chunk for D). a0 = N4 first, a1 = the first Bilge maximum inside N4's
  top 10; an agreement advances without a decision; the target's link is clicked automatically.
- Selectors: the 12 raw nav_env.FEATURES fields of the decision point, in order; a non-finite field stops the game
  (nothing is filled). B / B': LightGBM p(a1) > 0.5 -> a1; C_s: the JSON copy of seed s's tree. Every worker loads
  its models once. True distances are computed per target by the recorder of session 13 for labels only; the R1
  fields of that recorder get an empty intro index (no R1 data is read).
- Metrics (plan, "Ölçütler"): per game S, d0, L (automatic target click included); SPL = S d0 / max(d0, L),
  Optimal@0 = S and L = d0, Optimal@1 = S and L <= d0 + 1, heavy deviation = loss or a win with L - d0 > 10.
  Agents with three versions are averaged within the task first; the strata d0 = 2, 3, 4, 5+ weigh the same.
  Paired target bootstrap: 800 targets with their four tasks and every agent, shared draws, 2,000 reps, seed 0,
  percentile 95% intervals. Selection results are descriptive.

    python -m nav_four_agents check      # 19 records, 13 split, N4 / Bilge / G1 / A / D identities, replay sample
    python -m nav_four_agents common     # common states of 13's inner validation: a0, a1, B, B', D
    python -m nav_four_agents register   # plan.json before any selection game
    python -m nav_four_agents play [--workers N]   # chunked games, resumable
    python -m nav_four_agents report     # metrics and exploratory route analysis (only when every chunk exists)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import nav_selectors as ns
from nav_env import BUDGET, FEATURES, K
from nav_r0_pools import sha256, working_set_mb, write_json

OUT = ("v2_local", "20A")
AGENTS = ("B", "B_prime", "C0", "C1", "C2")
VERSION = {"B": 0, "B_prime": 0, "C0": 0, "C1": 1, "C2": 2}
CHUNK_TARGETS = 50
STRATA = ("2", "3", "4", "5+")
BOOTSTRAP = {"reps": 2000, "seed": 0}
HEAVY_EXTRA = 10
LAYERS = ("2", "3", "4+")
SAMPLE_TARGETS = 25  # replay check: the first 25 selection targets (100 tasks) for A and every D seed
LOADER_SAMPLE = {"rows": 2000, "seed": [20261218, 20]}
EXPECTED_19 = {"settings.json": "76d00176a032b898ca64dd526ed443b63d690803d27156a6898dc46989249f98",
               "training.json": "7eda18c88c92917cb8b0ed56836713536fc3e4d8a46437b6882b06643702e57c",
               "inner_validation.json": "f6f1e93ce17268872510fc17dc7f45737e7a9940cb811dbda13ed1a489963e0f",
               "verify.json": "369a05d0ac241b9063821bddf1989040bb6e6dbc51e777fb14c2a45af29776f0"}
CODE_19 = {"settings": "b6115103", "training": "d004f7ea", "final": "4f1c9b40"}
EXPECTED_13 = {"sample.npz": "eb60c004", "manifest.json": "5f129a65"}
BILGE_18B = {"title": "8e36f8939cadb426bb5f2018f4de2fceb9179d0294cb8b1d99870d5ecdd5cbaa",
             "intro": "b7e888155d48b48c2851ce6fdf92b8b7f57fc72067b767506204930ad01d4e3f"}
SELECTION_SET_SHA = "5cfd7ce3510ea5268bfab3667a8978320110efa9d23ed2a14100f45b415e4600"
CHECKPOINT_CHOICE_SHA = "4b6916477a12ef14a5d05266fd8caee1877d2673d003cf7d7a96099164f0aaab"


def nav_dir() -> Path:
    from nav_sets import nav_root

    return nav_root()


def out_dir() -> Path:
    return nav_dir().joinpath(*OUT)


# ---------------------------------------------------------------- pure helpers

def game_metrics(reached, d0, clicks) -> dict:
    """Per-game success, SPL, Optimal@0, Optimal@1, heavy deviation and extra clicks (losses: 0 / nan extra)."""
    s = np.asarray(reached, bool)
    d0 = np.asarray(d0, np.float64)
    L = np.asarray(clicks, np.float64)
    if np.any(d0 <= 0):
        raise ValueError("d0 must be positive")
    extra = np.where(s, L - d0, np.nan)
    return {"success": s.astype(np.float64), "spl": np.where(s, d0 / np.maximum(d0, L), 0.0),
            "optimal0": (s & (L == d0)).astype(np.float64), "optimal1": (s & (L <= d0 + 1)).astype(np.float64),
            "heavy": (~s | (s & (L - d0 > HEAVY_EXTRA))).astype(np.float64), "extra": extra}


def stratum_labels(d0) -> np.ndarray:
    d0 = np.asarray(d0)
    return np.where(d0 >= 5, "5+", d0.astype(str)).astype("<U2")


def draws(n_targets: int, reps: int = BOOTSTRAP["reps"], seed: int = BOOTSTRAP["seed"]) -> np.ndarray:
    """Target multiplicities of the shared bootstrap draws (reps x n_targets)."""
    idx = np.random.default_rng(seed).integers(0, n_targets, (reps, n_targets))
    return np.stack([np.bincount(r, minlength=n_targets) for r in idx]).astype(np.float64)


def strata_mean(values, strata, target_idx, n_targets, w=None) -> tuple[float, np.ndarray | None, dict]:
    """Equal-weight mean of the four stratum means (tasks weighted by their target's multiplicity).
    Returns the point value, the bootstrap reps (if w is given) and the per-stratum point values."""
    values = np.asarray(values, np.float64)
    per, reps = {}, []
    for s in STRATA:
        m = strata == s
        num = np.bincount(target_idx[m], weights=values[m], minlength=n_targets)
        den = np.bincount(target_idx[m], minlength=n_targets).astype(np.float64)
        per[s] = float(num.sum() / den.sum()) if den.sum() else float("nan")
        if w is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                reps.append((w @ num) / (w @ den))
    point = float(np.mean([per[s] for s in STRATA]))
    return point, (np.mean(reps, axis=0) if w is not None else None), per


def ci(reps: np.ndarray) -> list:
    r = reps[np.isfinite(reps)]
    return np.percentile(r, [2.5, 97.5]).tolist() if len(r) else [float("nan")] * 2


def task_weighted_ratio(correct, task, target_idx, n_targets, w=None):
    """Accuracy with every task (its rows of all seeds together) weighing 1. Returns point, reps, empty reps, the
    numbers of tasks and rows."""
    correct = np.asarray(correct, np.float64)
    if len(correct) == 0:
        return float("nan"), (np.full(len(w), np.nan) if w is not None else None), (len(w) if w is not None else 0), 0
    tasks, inv = np.unique(task, return_inverse=True)
    means = np.bincount(inv, weights=correct) / np.bincount(inv)
    t_of = np.zeros(len(tasks), dtype=np.int64)
    t_of[inv] = target_idx
    num = np.bincount(t_of, weights=means, minlength=n_targets)
    den = np.bincount(t_of, minlength=n_targets).astype(np.float64)
    point = float(num.sum() / den.sum())
    if w is None:
        return point, None, 0, len(tasks)
    d = w @ den
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = np.where(d > 0, (w @ num) / np.where(d > 0, d, 1), np.nan)
    return point, reps, int((d == 0).sum()), len(tasks)


def win_split(a_won, b_won, a_clicks, b_clicks) -> dict:
    """Common wins, wins of only one side and common losses on paired games; paired click difference a - b on
    common wins."""
    a_won, b_won = np.asarray(a_won, bool), np.asarray(b_won, bool)
    both = a_won & b_won
    diff = (np.asarray(a_clicks, np.float64) - np.asarray(b_clicks, np.float64))[both]
    return {"pairs": int(len(a_won)), "both_won": int(both.sum()), "only_a": int((a_won & ~b_won).sum()),
            "only_b": int((~a_won & b_won).sum()), "both_lost": int((~a_won & ~b_won).sum()),
            "common_click_diff_mean": float(diff.mean()) if diff.size else float("nan"),
            "common_click_diff_median": float(np.median(diff)) if diff.size else float("nan")}


ERROR_CLASSES = ("wrong_choice", "outside_proposals_agreement", "outside_proposals_disagreement",
                 "outside_h1", "no_valid_optimum")


def first_loss(states: dict, d0_of_game: np.ndarray) -> dict:
    """First departure from every optimal branch per (version, game).

    states: arrays version, game, clicks, d (remaining before the decision), agree, a0_ok, a1_ok, pool_ok, action,
    valid_ok (some unvisited link is optimal; None if unknown). A state is on the optimal prefix when
    clicks + d == d0; its click loses the optimum when the chosen proposal is not optimal. Classes: wrong_choice
    (disagreement, exactly one proposal optimal, the other chosen), outside_proposals_* (an optimal candidate is in
    the top 10 but neither proposal is optimal; agreements kept apart: automatic, not a policy error), outside_h1 (no
    optimal candidate in the top 10, but one among the unvisited links), no_valid_optimum (no unvisited optimal link).
    Returns per (version, game) the first loss (step, d, class) and the at-risk counts per remaining d."""
    v, g = np.asarray(states["version"]), np.asarray(states["game"])
    clicks, d = np.asarray(states["clicks"]), np.asarray(states["d"])
    on = clicks + d == d0_of_game[g]
    chosen_ok = np.where(np.asarray(states["action"]) == 1, states["a1_ok"], states["a0_ok"]).astype(bool)
    lose = on & ~chosen_ok
    a0_ok, a1_ok = np.asarray(states["a0_ok"], bool), np.asarray(states["a1_ok"], bool)
    agree, pool = np.asarray(states["agree"], bool), np.asarray(states["pool_ok"], bool)
    valid = np.ones(len(v), bool) if states.get("valid_ok") is None else np.asarray(states["valid_ok"], bool)
    cls = np.where(~agree & (a0_ok ^ a1_ok), 0,
                   np.where(pool & agree, 1, np.where(pool, 2, np.where(valid, 3, 4))))
    key = v.astype(np.int64) * 1_000_000 + g
    order = np.lexsort((clicks, key))
    losses = {}
    for i in order[lose[order]]:
        losses.setdefault(int(key[i]), (int(clicks[i]), int(d[i]), ERROR_CLASSES[int(cls[i])]))
    at_risk = {}
    for k_, dd in zip(key[on].tolist(), d[on].tolist(), strict=True):
        at_risk.setdefault(int(dd), set()).add(k_)
    return {"losses": losses, "at_risk": {dd: len(s) for dd, s in at_risk.items()}}


def layer_of(d) -> np.ndarray:
    d = np.asarray(d)
    return np.where(d >= 4, "4+", d.astype(str)).astype("<U2")


# ---------------------------------------------------------------- records of A and D

def selection():
    from nav_sets import load_development_set

    sel = load_development_set("selection")
    return {"starts": np.asarray(sel.starts), "targets": np.asarray(sel.targets),
            "d0": np.asarray(sel.distances, np.int64)}


def load_a(sel: dict) -> dict:
    from nav_metrics import task_id

    base = nav_dir() / "pre_rl_v1" / "selection"
    with np.load(base / "a0_games.npz") as z:
        g = {k: z[k] for k in z.files}
    ids = np.array([task_id(int(s), int(t)) for s, t in zip(sel["starts"], sel["targets"], strict=True)])
    if not (np.array_equal(g["task"], ids) and np.array_equal(g["target"], sel["targets"])
            and np.array_equal(g["d"], sel["d0"])):
        raise SystemExit("A records do not match the selection set order")
    with np.load(base / "a0_decisions.npz") as z:
        dec, cols = z["decisions"], [str(c) for c in z["columns"]]
    c = {n: dec[:, i] for i, n in enumerate(cols)}
    return {"reached": g["reached"].astype(bool), "clicks": g["clicks"].astype(np.int64),
            "seconds": g["seconds"], "decisions": g["decisions"], "states": {
                "version": np.zeros(len(dec), np.int64), "game": c["game"].astype(np.int64),
                "clicks": c["step"].astype(np.int64), "d": c["d_current"].astype(np.int64),
                "agree": c["agree"].astype(bool), "a0_ok": c["d_a0"] == c["d_current"] - 1,
                "a1_ok": c["d_a1"] == c["d_current"] - 1, "pool_ok": c["good_in_pool"].astype(bool),
                "action": c["action"].astype(np.int64), "valid_ok": None}}


def load_d(sel: dict) -> dict:
    base = nav_dir() / "ppo_pilot_v1" / "selection"
    games, decisions = [], []
    for s in ns.SEEDS:
        with np.load(base / f"seed{s}_full.npz") as z:
            for n in ("starts", "targets", "distances"):
                if not np.array_equal(z[n], sel[{"starts": "starts", "targets": "targets", "distances": "d0"}[n]]):
                    raise SystemExit(f"D seed {s}: {n} differs from the selection set")
            cols = [str(c) for c in z["game_columns"]]
            g = z["games"]
            if not np.array_equal(g[:, 0], np.arange(len(g))):
                raise SystemExit(f"D seed {s}: game rows out of order")
            games.append({n: g[:, i] for i, n in enumerate(cols)})
            decisions.append(z["decisions"])
    with np.load(nav_dir() / "route_audit_v1" / "replay.npz") as z:
        r, cols = z["records"], [str(c) for c in z["columns"]]
    c = {n: r[:, i] for i, n in enumerate(cols)}
    states = {"version": c["seed"].astype(np.int64), "game": c["game"].astype(np.int64),
              "clicks": c["clicks"].astype(np.int64), "d": c["remaining"].astype(np.int64),
              "agree": c["agree"].astype(bool), "a0_ok": c["a0_ok"].astype(bool), "a1_ok": c["a1_ok"].astype(bool),
              "pool_ok": c["pool_ok"].astype(bool), "action": c["action"].astype(np.int64),
              "valid_ok": c["n4_best_rank"] > 0}
    return {"reached": np.stack([g["reached"] for g in games]).astype(bool),
            "clicks": np.stack([g["clicks"] for g in games]).astype(np.int64),
            "policy_steps": np.stack([g["policy_steps"] for g in games]), "decisions": decisions, "states": states}


# ---------------------------------------------------------------- 19 models, loaded once

def load_models() -> dict:
    import lightgbm as lgb

    models = {}
    for m in ns.MODELS:
        f = ns.out_dir() / "models" / (f"{m}.txt" if m in ("B", "B_prime") else f"{m}.json")
        models[m] = lgb.Booster(model_file=str(f)) if f.suffix == ".txt" else json.loads(f.read_text(encoding="utf-8"))
    return models


def proba(models: dict, m: str, x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(np.asarray(x, np.float64))
    if not np.isfinite(x).all():
        raise ValueError("non-finite observation field")
    if m in ("B", "B_prime"):
        return models[m].predict(x, num_threads=1)
    return ns.tree_proba(models[m], x)


# ---------------------------------------------------------------- playing

_W: dict = {}


def _init_worker() -> None:
    from nav_pre_rl import _WORLD
    from nav_pre_rl import _init_worker as world

    world("rankers_v1")
    n = _WORLD["graph"].n_nodes
    _WORLD["intro_indptr"], _WORLD["intro_indices"] = np.zeros(n + 1, np.int64), np.zeros(0, np.int32)  # no R1
    t0 = time.perf_counter()
    _W.update(world=_WORLD, models=load_models(), load_seconds=None)
    _W["load_seconds"] = time.perf_counter() - t0


def play_tasks(world: dict, decide, version: int, games, starts, targets) -> dict:
    """Plays tasks with decide(raw) -> (action, p); 13's recorder keeps states, labels and paths apart."""
    from nav_env import NavCore, decision_features
    from nav_ppo import REASON_CODES
    from nav_training_states import Recorder

    rec = Recorder(world["graph"], world["intro_indptr"], world["intro_indices"])
    core = NavCore(world["graph"], world["ranking"], world["bilge"], world["phase4"], on_choice=rec)
    rec.core = core
    rows, probs, latency, seconds = [], [], [], []
    for g, s, t in zip(games, starts, targets, strict=True):
        t0 = time.perf_counter()
        rec.start_game(version, int(g), int(t))
        point = core.reset(int(s), int(t))
        calls = a1_first = a1_later = 0
        first = -1
        while point is not None:
            raw = decision_features(point)
            if not np.isfinite(raw).all():
                raise ValueError(f"non-finite observation in game {g}")
            t1 = time.perf_counter()
            action, p = decide(raw)
            latency.append(time.perf_counter() - t1)
            probs.append(p)
            rec.set_action(point, action)
            calls += 1
            if point.clicks == 0:
                first = action
            if action == 1:
                a1_first += point.clicks == 0
                a1_later += point.clicks > 0
            point = core.step(action)
        rec.end_game(core.path)
        seconds.append(time.perf_counter() - t0)
        rows.append([version, int(g), int(core.reached), REASON_CODES[core.reason], core.clicks,
                     core.forward_choices, core.policy_steps, calls, a1_first, a1_later, first])
    arrays = rec.arrays(rows)
    for k in [k for k in arrays if k.startswith("r1_")]:
        del arrays[k]
    arrays |= {"p": np.asarray(probs, np.float64), "latency": np.asarray(latency, np.float64),
               "game_seconds": np.asarray(seconds, np.float64)}
    return arrays


def selector_decide(models: dict, agent: str):
    def decide(raw):
        p = float(proba(models, agent, raw)[0])
        return int(ns.decide(np.array([p]))[0]), p
    return decide


def _play_chunk(task):
    agent, chunk, games, starts, targets = task
    t0 = time.perf_counter()
    arrays = play_tasks(_W["world"], selector_decide(_W["models"], agent), VERSION[agent], games, starts, targets)
    return agent, chunk, arrays, time.perf_counter() - t0, working_set_mb()[1], _W["load_seconds"]


def chunk_plan(targets: np.ndarray) -> list[np.ndarray]:
    """Task indices per chunk: CHUNK_TARGETS whole targets in selection order."""
    uniq = list(dict.fromkeys(targets.tolist()))
    groups = [uniq[i:i + CHUNK_TARGETS] for i in range(0, len(uniq), CHUNK_TARGETS)]
    return [np.flatnonzero(np.isin(targets, g)) for g in groups]


GAME_FIELDS = ("version", "game", "reached", "reason", "clicks", "forward_choices", "policy_steps", "calls",
               "a1_first", "a1_later", "first_action")  # the order of nav_training_states.GAME_FIELDS


def check_chunk(arrays: dict, agent: str, tasks: np.ndarray) -> None:
    g = arrays["games"]
    if not np.array_equal(g[:, 1], tasks) or not np.all(g[:, 0] == VERSION[agent]):
        raise ValueError(f"{agent}: task or version keys differ")
    keys = arrays["keys"]
    if (keys[:, 7] == 0).sum() != g[:, 6].sum() or len(arrays["p"]) != g[:, 6].sum():
        raise ValueError(f"{agent}: decisions do not match the policy steps")
    if not np.array_equal((keys[keys[:, 7] == 0, 9] == 1).astype(int), (arrays["p"] > ns.THRESHOLD).astype(int)):
        raise ValueError(f"{agent}: actions do not follow p > 0.5")


# ---------------------------------------------------------------- stages

def _json(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def stage_check() -> None:
    started = time.perf_counter()
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    errors, rec = [], {"date": time.strftime("%Y-%m-%d %H:%M:%S")}
    # 19 records
    d19 = ns.out_dir()
    files19 = {f: sha256(d19 / f) for f in EXPECTED_19}
    training = json.loads((d19 / "training.json").read_text(encoding="utf-8"))
    settings = json.loads((d19 / "settings.json").read_text(encoding="utf-8"))
    inner = json.loads((d19 / "inner_validation.json").read_text(encoding="utf-8"))
    models19 = {m: {"recorded": training["models"][m]["sha256"],
                    "actual": sha256(d19 / "models" / training["models"][m]["file"])} for m in ns.MODELS}
    rec["records_19"] = {"files": files19, "models": models19, "code_versions": {
        "settings": settings["code_sha256"], "training": training["code_sha256"],
        "inner_validation": inner["code_sha256"], "current_nav_selectors": sha256(Path(ns.__file__).resolve())},
        "training_settings_sha": training["settings_sha256"], "inner_training_sha": inner["training_sha256"]}
    for f, v in files19.items():
        if v != EXPECTED_19[f]:
            errors.append(f"19 {f} changed")
    if any(v["recorded"] != v["actual"] for v in models19.values()):
        errors.append("19 model file changed")
    if training["settings_sha256"] != files19["settings.json"] or inner["training_sha256"] != files19["training.json"]:
        errors.append("19 record chain broken")
    cv = rec["records_19"]["code_versions"]
    if not (cv["settings"].startswith(CODE_19["settings"]) and cv["training"].startswith(CODE_19["training"])
            and cv["inner_validation"].startswith(CODE_19["training"])):
        errors.append("19 code versions differ from the report")
    rec["records_19"]["current_code_is_reported_final"] = cv["current_nav_selectors"].startswith(CODE_19["final"])
    # 13 split
    d13 = ns.dir13()
    s13 = {f: sha256(d13 / f) for f in EXPECTED_13}
    rec["records_13"] = s13
    if any(not s13[f].startswith(p) for f, p in EXPECTED_13.items()):
        errors.append("13 records changed")
    with np.load(d13 / "sample.npz") as z:
        tp = ns.target_parts(z["targets"], z["part"])
        sizes = [int(len(z[f"part_{p}"])) for p in ns.PARTS]
    if not all(len(v) == 1 for v in tp.values()) or sizes != [560, 80, 160]:
        errors.append("13 split check failed")
    rec["split_13"] = {"targets_per_part": sizes, "one_part_per_target": True}
    # frozen models and world
    m13 = json.loads((d13 / "manifest.json").read_text(encoding="utf-8"))["identities"]
    n4 = sha256(Path(m13["n4"]["path"]))
    ppo = {s: sha256(Path(v["path"])) for s, v in m13["ppo_models"].items()}
    from data.embeddings import embedding_path

    bilge = {lv: sha256(embedding_path("bilge", lv)) for lv in ("title", "intro")}
    import datasets

    phase4 = {f: sha256(datasets.model_dir("trwiki") / f) for f in ("title.txt", "intro.txt", "meta.json")}
    sel_file = nav_dir() / "sets_v1" / "selection.npz"
    rec["identities"] = {"n4": n4, "ppo": ppo, "bilge": bilge, "phase4_models_recorded_now": phase4,
                         "selection_set": sha256(sel_file),
                         "checkpoint_choice": sha256(nav_dir() / "ppo_pilot_v1" / "checkpoint_choice.json"),
                         "g1": {"k": K, "budget": BUDGET, "back": False, "peek": False}}
    if n4 != ns.N4_SHA or any(not ppo[str(s)].startswith(p) for s, p in ns.PPO_SHA.items()):
        errors.append("N4 or PPO identity differs")
    if bilge != BILGE_18B:
        errors.append("Bilge vectors differ from 18B")
    if rec["identities"]["selection_set"] != SELECTION_SET_SHA:
        errors.append("selection set file differs")
    if rec["identities"]["checkpoint_choice"] != CHECKPOINT_CHOICE_SHA:
        errors.append("checkpoint choice differs")
    if (K, BUDGET) != (10, 100):
        errors.append("G1 settings differ")
    # selection set structure, A and D records
    sel = selection()
    labels = stratum_labels(sel["d0"])
    tasks_per_target = {t: sorted(labels[sel["targets"] == t].tolist()) for t in np.unique(sel["targets"])}
    if len(sel["d0"]) != 3200 or len(tasks_per_target) != 800 or \
            any(v != sorted(STRATA) for v in tasks_per_target.values()):
        errors.append("selection set is not 800 targets x one task per stratum")
    a, d = load_a(sel), load_d(sel)
    rec_files = {"a0_games": nav_dir() / "pre_rl_v1" / "selection" / "a0_games.npz",
                 "a0_decisions": nav_dir() / "pre_rl_v1" / "selection" / "a0_decisions.npz",
                 **{f"d_seed{s}": nav_dir() / "ppo_pilot_v1" / "selection" / f"seed{s}_full.npz" for s in ns.SEEDS},
                 "route_audit_replay": nav_dir() / "route_audit_v1" / "replay.npz"}
    rec["records_a_d"] = {k: sha256(v) for k, v in rec_files.items()}
    a_states = len(a["states"]["game"])
    a_auto = int(a["reached"].sum())
    dst = d["states"]
    d_checks = {}
    for s in ns.SEEDS:
        m = dst["version"] == s
        d_checks[s] = {"states": int(m.sum()), "clicks_minus_auto": int(d["clicks"][s].sum() - d["reached"][s].sum()),
                       "policy_rows": int(len(d["decisions"][s])), "disagreements": int((~dst["agree"][m]).sum()),
                       "policy_steps": int(d["policy_steps"][s].sum())}
        c = d_checks[s]
        if c["states"] != c["clicks_minus_auto"] or not (c["policy_rows"] == c["disagreements"] == c["policy_steps"]):
            errors.append(f"D seed {s} states inconsistent")
    rec["a_check"] = {"states": a_states, "clicks_minus_auto": int(a["clicks"].sum()) - a_auto,
                      "decisions_sum": int(a["decisions"].sum()), "won": a_auto}
    if not (a_states == rec["a_check"]["clicks_minus_auto"] == rec["a_check"]["decisions_sum"]):
        errors.append("A states inconsistent")
    rec["d_check"] = d_checks
    # loader check: once-loaded models vs the 19 loader on a fixed inner sample
    rows13 = ns.load13()
    inner_dis = np.flatnonzero((rows13["part"] == 2) & (rows13["keys"]["agree"] == 0))
    pick = np.sort(np.random.default_rng(LOADER_SAMPLE["seed"]).choice(inner_dis, LOADER_SAMPLE["rows"], False))
    x = ns.features(rows13["rec"])[pick]
    models = load_models()
    loader = {}
    for m in ns.MODELS:
        p_once = np.array([proba(models, m, row)[0] for row in x])
        p19 = ns.predict(m, x)
        loader[m] = {"rows": len(pick), "decision_differences": int((ns.decide(p_once) != ns.decide(p19)).sum()),
                     "max_abs_proba_diff": float(np.abs(p_once - p19).max())}
        if loader[m]["decision_differences"]:
            errors.append(f"loader differs for {m}")
    rec["loader_check"] = loader
    # replay sample: A and the three D seeds on the first SAMPLE_TARGETS targets
    import nav_ppo

    nav_ppo._eval_init("rankers_v1", 1)
    from nav_pre_rl import _WORLD

    world = dict(_WORLD)
    n = world["graph"].n_nodes
    world["intro_indptr"], world["intro_indices"] = np.zeros(n + 1, np.int64), np.zeros(0, np.int32)
    tasks = chunk_plan(sel["targets"])[0][:4 * SAMPLE_TARGETS]
    starts, targets = sel["starts"][tasks].tolist(), sel["targets"][tasks].tolist()
    replay = {}
    arr = play_tasks(world, lambda raw: (0, 0.0), 0, tasks.tolist(), starts, targets)
    g = arr["games"]
    keys = arr["keys"]
    a_rows = np.isin(a["states"]["game"], tasks)
    mine = np.c_[keys[:, 1], keys[:, 2], keys[:, 7]].astype(np.int64)
    ref = np.c_[a["states"]["game"][a_rows], a["states"]["clicks"][a_rows],
                a["states"]["agree"][a_rows].astype(int)].astype(np.int64)
    same_states = bool(np.array_equal(mine[np.lexsort((mine[:, 1], mine[:, 0]))],
                                      ref[np.lexsort((ref[:, 1], ref[:, 0]))]))
    replay["A"] = {"games": len(tasks),
                   "reached_equal": bool(np.array_equal(g[:, 2].astype(bool), a["reached"][tasks])),
                   "clicks_equal": bool(np.array_equal(g[:, 4], a["clicks"][tasks])), "states_equal": same_states}
    choice = json.loads((nav_dir() / "ppo_pilot_v1" / "checkpoint_choice.json").read_text(encoding="utf-8"))
    for s in ns.SEEDS:
        model_path = choice["seeds"][str(s)]["model_path"]
        rows, decs = nav_ppo._eval_chunk((model_path, "full", tasks.tolist(), starts, targets))
        rows = np.array(rows, np.int64)
        with np.load(nav_dir() / "ppo_pilot_v1" / "selection" / f"seed{s}_full.npz") as z:
            ref_g, ref_d = z["games"][tasks], z["decisions"]
        ref_d = ref_d[np.isin(ref_d[:, 0], tasks)]
        replay[f"D{s}"] = {"games": len(tasks), "game_rows_equal": bool(np.array_equal(rows, ref_g)),
                           "decision_rows_equal": bool(np.array_equal(np.array(decs, np.float64), ref_d))}
    rec["replay_sample"] = replay
    if not all(all(v2 for k2, v2 in v.items() if k2 != "games") for v in replay.values()):
        errors.append("replay sample differs from the records")
    rec["errors"] = errors
    rec["seconds"] = round(time.perf_counter() - started, 1)
    rec["code_sha256"] = sha256(Path(__file__).resolve())
    path = out / ("check.json" if not errors else f"check_failed_{time.strftime('%H%M%S')}.json")
    if path.exists():
        raise FileExistsError(path)
    write_json(path, _json(rec))
    print(json.dumps(_json({"errors": errors, "replay": replay, "loader": loader, "a": rec["a_check"],
                            "d": d_checks, "seconds": rec["seconds"]})), flush=True)
    if errors:
        raise SystemExit(2)


def stage_common() -> None:
    """Common states of 13's inner validation: rows with two different proposals of which exactly one is optimal."""
    started = time.perf_counter()
    path = out_dir() / "common_states.json"
    if path.exists():
        raise FileExistsError(path)
    d = ns.load13()
    keys, rec, part = d["keys"], d["rec"], d["part"]
    ds = ns.datasets(d)
    mask = ds["B"]["mask"] & (part == 2)
    y = ds["B"]["y"][mask].astype(np.int64)
    x = ns.features(rec)[mask]
    models = load_models()
    pred = {"a0": np.zeros(len(y), np.int64), "a1": np.ones(len(y), np.int64),
            "B": ns.decide(proba(models, "B", x)).astype(np.int64),
            "B_prime": ns.decide(proba(models, "B_prime", x)).astype(np.int64),
            "D": keys["action"][mask].astype(np.int64)}
    if not np.all((pred["D"] == 0) | (pred["D"] == 1)):
        raise SystemExit("teacher actions missing")
    task = d["task"][mask]
    dc = rec["label_d_current"].astype(np.int64)[mask]
    clicks = keys["clicks"][mask]
    d0 = d["sample"]["distances"][task]
    targets = np.unique(d["target"][part == 2])
    t_idx = np.searchsorted(targets, d["target"][mask])
    w = draws(len(targets))
    subsets = {"all": np.ones(len(y), bool), "d2": dc == 2, "d3": dc == 3, "d4+": dc >= 4, "first_click": clicks == 0,
               "optimal_prefix": clicks + dc == d0}
    pairs = (("B", "D"), ("B", "a0"), ("B_prime", "D"), ("B_prime", "B"), ("D", "a0"))
    res = {}
    for name, sub in subsets.items():
        block = {"rows": int(sub.sum()), "tasks": int(len(np.unique(task[sub]))),
                 "targets": int(len(np.unique(t_idx[sub]))), "accuracy": {}, "a1_share_raw": {}, "differences": {}}
        reps = {}
        for m, p in pred.items():
            corr = (p[sub] == y[sub]).astype(float)
            pt, rp, empty, _n = task_weighted_ratio(corr, task[sub], t_idx[sub], len(targets), w)
            block["accuracy"][m] = {"raw": float(corr.mean()), "task_weighted": pt, "empty_reps": empty}
            block["a1_share_raw"][m] = float(p[sub].mean())
            reps[m] = rp
        for a_, b_ in pairs:
            diff = block["accuracy"][a_]["task_weighted"] - block["accuracy"][b_]["task_weighted"]
            block["differences"][f"{a_}-{b_}"] = {"value_points": 100 * diff,
                                                  "ci95_points": (100 * np.array(ci(reps[a_] - reps[b_]))).tolist(),
                                                  "raw_points": 100 * (block["accuracy"][a_]["raw"]
                                                                       - block["accuracy"][b_]["raw"])}
        res[name] = block
    record = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "inner_targets": int(len(targets)),
              "definition": "13 inner validation, disagreements with exactly one optimal proposal (B labels); "
                            "task = start-target pair, the three seeds' rows together; D = the row's own seed",
              "bootstrap": BOOTSTRAP | {"unit": "inner target, all 160 drawn, task denominator rebuilt per draw"},
              "results": res, "code_sha256": sha256(Path(__file__).resolve()),
              "seconds": round(time.perf_counter() - started, 1)}
    write_json(path, _json(record))
    a = res["all"]
    print(json.dumps(_json({k: (v["rows"], v["tasks"], round(v["differences"]["B-D"]["value_points"], 2))
                            for k, v in res.items()} | {"B-a0": a["differences"]["B-a0"],
                                                         "B-D": a["differences"]["B-D"],
                                                         "a1": a["a1_share_raw"]})), flush=True)


def plan() -> dict:
    import lightgbm

    return {
        "agents": {"A": "N4, a0 at every disagreement (v1 selection record pre_rl_v1/selection/a0_*)",
                   "B": "19 B LightGBM, p > 0.5 -> a1", "B_prime": "19 B' LightGBM, p > 0.5 -> a1",
                   "C_s": "19 C_s depth-3 tree (JSON copy), seed s", "D_s": "PPO-Full seed s (v1 selection record "
                   "ppo_pilot_v1/selection/seed{s}_full.npz)"},
        "new_games": {a: 3200 for a in AGENTS}, "records_total": 28800,
        "engine": "nav_env.NavCore; R0, G1, H1, k 10, budget 100, visited links removed, automatic target click, "
                  "agreements advance without a decision",
        "observation": list(FEATURES), "threshold": ns.THRESHOLD,
        "models_19": {m: sha256(ns.out_dir() / "models" / (f"{m}.txt" if m in ("B", "B_prime") else f"{m}.json"))
                      for m in ns.MODELS},
        "seeds": {"B": "deterministic", "B_prime": "deterministic", "C_s": "tree of PPO seed s", "games": "none"},
        "chunks": {"unit": f"{CHUNK_TARGETS} selection targets x 4 tasks in selection order", "per_agent": 16,
                   "files": "chunks/{agent}_chunk{NN}.npz, written atomically; manifest.json after each chunk",
                   "resume": "a chunk listed in the manifest with a matching SHA-256 is kept and never replayed; a "
                             "chunk file without a manifest entry is checked (keys, decisions) and recorded as "
                             "adopted; a listed chunk with a different hash stops the run"},
        "metrics": {"per_game": "S, d0, L with the automatic target click; SPL = S d0 / max(d0, L); Optimal@0 = S "
                                "and L = d0; Optimal@1 = S and L <= d0 + 1; heavy = loss or win with L - d0 > 10",
                    "aggregation": "versions averaged within the task; strata 2, 3, 4, 5+ equal weight",
                    "differences": ["D-B (main, SPL first)", "D-C (same seed)", "D-A", "B-A", "C-A", "B_prime-B"],
                    "bootstrap": BOOTSTRAP | {"unit": "selection target with its 4 tasks and every agent",
                                              "draws": "shared", "interval": "percentile 95%"},
                    "status": "selection results are descriptive"},
        "exploratory": "route statistics by remaining d, first loss of the optimum, outcome after deviation; they do "
                       "not change the main comparison",
        "versions": {"lightgbm": lightgbm.__version__, "numpy": np.__version__}}


def stage_register() -> None:
    path = out_dir() / "plan.json"
    record = {"plan": plan(), "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
              "code_sha256": sha256(Path(__file__).resolve()), "check_sha256": sha256(out_dir() / "check.json")}
    if json.loads((out_dir() / "check.json").read_text(encoding="utf-8"))["errors"]:
        raise SystemExit("check has errors")
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["plan"] != _json(record["plan"]):
            raise SystemExit("plan.json differs: frozen")
        print("plan already registered and unchanged", flush=True)
        return
    write_json(path, _json(record))
    print(f"registered {path} ({sha256(path)[:16]})", flush=True)


def _check_plan() -> None:
    path = out_dir() / "plan.json"
    if not path.exists() or json.loads(path.read_text(encoding="utf-8"))["plan"] != _json(plan()):
        raise SystemExit("20A plan not registered or changed")


def _manifest() -> dict:
    p = out_dir() / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"chunks": {}, "runs": []}


def stage_play(workers: int) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _check_plan()
    sel = selection()
    plan_chunks = chunk_plan(sel["targets"])
    (out_dir() / "chunks").mkdir(parents=True, exist_ok=True)
    manifest = _manifest()
    todo = []
    for agent in AGENTS:
        for c, tasks in enumerate(plan_chunks):
            name = f"{agent}_chunk{c:02d}"
            file = out_dir() / "chunks" / f"{name}.npz"
            if name in manifest["chunks"]:
                if sha256(file) != manifest["chunks"][name]["sha256"]:
                    raise SystemExit(f"{name}: file differs from the manifest")
                continue
            if file.exists():
                with np.load(file) as z:
                    check_chunk({k: z[k] for k in z.files}, agent, tasks)
                manifest["chunks"][name] = {"sha256": sha256(file), "adopted": True}
                continue
            todo.append((agent, c, tasks))
    started = time.perf_counter()
    run = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "workers": workers, "chunks": [],
           "code_sha256": sha256(Path(__file__).resolve())}
    manifest["runs"].append(run)
    write_json(out_dir() / "manifest.json", manifest)
    print(f"{len(todo)} chunks to play", flush=True)
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        futures = [pool.submit(_play_chunk, (a, c, t.tolist(), sel["starts"][t].tolist(), sel["targets"][t].tolist()))
                   for a, c, t in todo]
        tasks_of = {(a, c): t for a, c, t in todo}
        for i, f in enumerate(as_completed(futures), 1):
            agent, c, arrays, seconds, peak, load_s = f.result()
            check_chunk(arrays, agent, tasks_of[(agent, c)])
            name = f"{agent}_chunk{c:02d}"
            file = out_dir() / "chunks" / f"{name}.npz"
            ns_tmp = file.with_name(file.stem + ".tmp.npz")
            np.savez_compressed(ns_tmp, **arrays)
            ns_tmp.replace(file)
            manifest["chunks"][name] = {"sha256": sha256(file), "seconds": round(seconds, 1),
                                        "games": int(len(arrays["games"])), "policy_steps": int(len(arrays["p"])),
                                        "peak_worker_mb": round(peak, 1), "worker_model_load_s": round(load_s, 3)}
            run["chunks"].append(name)
            run["seconds"] = round(time.perf_counter() - started, 1)
            write_json(out_dir() / "manifest.json", manifest)
            el = time.perf_counter() - started
            print(f"{name}: {seconds:.0f} s, peak {peak:.0f} MB ({i}/{len(todo)}, "
                  f"{el / 60:.1f} min, ~{el / i * (len(todo) - i) / 60:.0f} min left)", flush=True)
    manifest["complete"] = len(manifest["chunks"]) == len(AGENTS) * len(plan_chunks)
    write_json(out_dir() / "manifest.json", manifest)


def load_agent(agent: str, sel: dict) -> dict:
    """Concatenated chunks of one new agent in selection order (hashes checked)."""
    manifest = _manifest()
    parts = {}
    for c in range(len(chunk_plan(sel["targets"]))):
        name = f"{agent}_chunk{c:02d}"
        file = out_dir() / "chunks" / f"{name}.npz"
        if name not in manifest["chunks"] or sha256(file) != manifest["chunks"][name]["sha256"]:
            raise SystemExit(f"{name} missing or changed: the report needs every chunk")
        with np.load(file) as z:
            for k in z.files:
                if k not in ("path_nodes", "path_offsets"):
                    parts.setdefault(k, []).append(z[k])
    a = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(a["games"][:, 1], kind="stable")
    g = a["games"][order]
    if not np.array_equal(g[:, 1], np.arange(len(sel["d0"]))):
        raise SystemExit(f"{agent}: missing or repeated games")
    keys = a["keys"]
    dc = a["label_d_current"].astype(np.int64)
    d_top = a["label_d_top"].astype(np.int64)
    rows = np.arange(len(keys))
    a1 = keys[:, 8].astype(np.int64)
    ncand = keys[:, 6]
    pool = np.any((d_top == (dc - 1)[:, None]) & (np.arange(K) < ncand[:, None]), axis=1)
    states = {"version": keys[:, 0].astype(np.int64), "game": keys[:, 1].astype(np.int64),
              "clicks": keys[:, 2].astype(np.int64), "d": dc, "agree": keys[:, 7].astype(bool),
              "a0_ok": d_top[:, 0] == dc - 1, "a1_ok": d_top[rows, a1] == dc - 1, "pool_ok": pool,
              "action": np.where(keys[:, 9] < 0, 0, keys[:, 9]).astype(np.int64),
              "valid_ok": a["label_n_optimal"] > 0}
    return {"reached": g[:, 2].astype(bool), "clicks": g[:, 4].astype(np.int64), "policy_steps": g[:, 6],
            "states": states, "latency": a["latency"], "game_seconds": a["game_seconds"][order], "p": a["p"]}


def _metric_table(per_game: dict, strata, t_idx, n_t, w) -> dict:
    out = {}
    for m in ("success", "spl", "optimal0", "optimal1", "heavy"):
        point, reps, per = strata_mean(per_game[m], strata, t_idx, n_t, w)
        out[m] = {"overall": point, "ci95": ci(reps), "by_stratum": per}
    return out


def _route_stats(states: dict, d0_of_game, task_target, n_t, w) -> dict:
    """Own-route statistics by remaining d (2, 3, 4+): a1 share at disagreements and accuracy where exactly one
    proposal is optimal (agent, all-a0, all-a1); raw and task-weighted (versions together within the task)."""
    out = {}
    dis = ~states["agree"]
    one = dis & (states["a0_ok"] ^ states["a1_ok"])
    lay = layer_of(states["d"])
    for L in ("all",) + LAYERS:
        sel = np.ones(len(lay), bool) if L == "all" else lay == L
        m1 = sel & one
        y = states["a1_ok"][m1].astype(int)
        act = states["action"][m1]
        tw = {}
        for name, pred in (("agent", act), ("all_a0", np.zeros(len(y), int)), ("all_a1", np.ones(len(y), int))):
            pt, _r, _e, n_tasks = task_weighted_ratio((pred == y).astype(float), states["game"][m1],
                                                       task_target[states["game"][m1]], n_t, None)
            tw[name] = {"raw": float((pred == y).mean()) if len(y) else float("nan"), "task_weighted": pt}
        ms = sel & dis
        a1_tw, _r, _e, n_dis_tasks = task_weighted_ratio(states["action"][ms].astype(float), states["game"][ms],
                                                          task_target[states["game"][ms]], n_t, None)
        out[L] = {"states": int(sel.sum()), "agreements": int((sel & ~dis).sum()), "disagreements": int(ms.sum()),
                  "both_optimal": int((ms & states["a0_ok"] & states["a1_ok"]).sum()),
                  "neither_optimal": int((ms & ~states["a0_ok"] & ~states["a1_ok"]).sum()),
                  "one_optimal_rows": int(m1.sum()), "one_optimal_tasks": n_tasks if m1.any() else 0,
                  "a1_share": {"raw": float(states["action"][ms].mean()) if ms.any() else float("nan"),
                               "task_weighted": a1_tw, "tasks": n_dis_tasks if ms.any() else 0},
                  "conditional_accuracy": tw}
    return out


def stage_report() -> None:
    started = time.perf_counter()
    path = out_dir() / "results.json"
    if path.exists():
        raise FileExistsError(path)
    _check_plan()
    sel = selection()
    d0 = sel["d0"]
    strata = stratum_labels(d0)
    targets = np.unique(sel["targets"])
    t_idx = np.searchsorted(targets, sel["targets"])
    n_t = len(targets)
    w = draws(n_t)
    A, D = load_a(sel), load_d(sel)
    new = {a: load_agent(a, sel) for a in AGENTS}
    # per-game metrics; versions: A (1), B (1), B' (1), C (3: C0-C2), D (3)
    games = {"A": [game_metrics(A["reached"], d0, A["clicks"])],
             "B": [game_metrics(new["B"]["reached"], d0, new["B"]["clicks"])],
             "B_prime": [game_metrics(new["B_prime"]["reached"], d0, new["B_prime"]["clicks"])],
             "C": [game_metrics(new[f"C{s}"]["reached"], d0, new[f"C{s}"]["clicks"]) for s in ns.SEEDS],
             "D": [game_metrics(D["reached"][s], d0, D["clicks"][s]) for s in ns.SEEDS]}
    keys = ("success", "spl", "optimal0", "optimal1", "heavy")
    task_mean = {a: {m: np.mean([v[m] for v in vs], axis=0) for m in keys} for a, vs in games.items()}
    res = {"agents": {a: _metric_table(task_mean[a], strata, t_idx, n_t, w) for a in task_mean}}
    res["versions"] = {f"{a}{s}": _metric_table(games[a][s], strata, t_idx, n_t, w)
                       for a in ("C", "D") for s in ns.SEEDS}
    diffs = {"D-B": (task_mean["D"], task_mean["B"]),
             "D-C": ({m: np.mean([games["D"][s][m] - games["C"][s][m] for s in ns.SEEDS], axis=0) for m in keys},
                     None),
             "D-A": (task_mean["D"], task_mean["A"]), "B-A": (task_mean["B"], task_mean["A"]),
             "C-A": (task_mean["C"], task_mean["A"]), "B_prime-B": (task_mean["B_prime"], task_mean["B"])}
    for s in ns.SEEDS:
        diffs[f"D{s}-B"] = (games["D"][s], games["B"][0])
        diffs[f"D{s}-C{s}"] = (games["D"][s], games["C"][s])
    res["differences"] = {}
    for name, (x, y) in diffs.items():
        block = {}
        for m in keys:
            v = x[m] if y is None else x[m] - y[m]
            point, reps, per = strata_mean(v, strata, t_idx, n_t, w)
            block[m] = {"overall": point, "ci95": ci(reps), "by_stratum": per}
        res["differences"][name] = block
    # wins, extra clicks, heavy deviation
    won = {"A": [A["reached"]], "B": [new["B"]["reached"]], "B_prime": [new["B_prime"]["reached"]],
           "C": [new[f"C{s}"]["reached"] for s in ns.SEEDS], "D": [D["reached"][s] for s in ns.SEEDS]}
    clk = {"A": [A["clicks"]], "B": [new["B"]["clicks"]], "B_prime": [new["B_prime"]["clicks"]],
           "C": [new[f"C{s}"]["clicks"] for s in ns.SEEDS], "D": [D["clicks"][s] for s in ns.SEEDS]}
    res["wins"] = {}
    for a in won:
        extra = np.concatenate([np.asarray(c, float)[r] - d0[r] for r, c in zip(won[a], clk[a], strict=True)])
        res["wins"][a] = {"games": int(sum(len(r) for r in won[a])), "won": int(sum(r.sum() for r in won[a])),
                          "extra_median": float(np.median(extra)), "extra_p90": float(np.percentile(extra, 90)),
                          "extra_mean": float(extra.mean()),
                          "extra_hist": {str(k): int((extra == k).sum()) for k in range(0, 11)} | {
                              ">10": int((extra > 10).sum())}}

    def pair(a, b, same_seed=False):
        ra, rb, ca, cb = [], [], [], []
        for i in range(len(won[a])):
            js = [i] if same_seed else range(len(won[b]))
            for j in js:
                ra.append(won[a][i])
                rb.append(won[b][j])
                ca.append(clk[a][i])
                cb.append(clk[b][j])
        return win_split(np.concatenate(ra), np.concatenate(rb), np.concatenate(ca), np.concatenate(cb))

    res["win_pairs"] = {"D-B": pair("D", "B"), "D-C": pair("D", "C", True), "D-A": pair("D", "A"),
                        "B-A": pair("B", "A"), "C-A": pair("C", "A"), "B_prime-B": pair("B_prime", "B")}
    # timing
    res["timing"] = {a: {"game_seconds_mean": float(new[a]["game_seconds"].mean()),
                         "game_seconds_p95": float(np.percentile(new[a]["game_seconds"], 95)),
                         "decision_latency_ms_mean": 1000 * float(new[a]["latency"].mean()),
                         "decision_latency_ms_p95": 1000 * float(np.percentile(new[a]["latency"], 95)),
                         "policy_steps": int(len(new[a]["latency"]))} for a in AGENTS}
    res["timing"]["A_record"] = {"game_seconds_mean": float(A["seconds"].mean()),
                                 "game_seconds_p95": float(np.percentile(A["seconds"], 95))}
    manifest = _manifest()
    chunks = manifest["chunks"].values()
    res["timing"]["chunks"] = {"peak_worker_mb": max(c.get("peak_worker_mb", 0) for c in chunks),
                               "chunk_seconds_sum": float(sum(c.get("seconds", 0) for c in chunks)),
                               "runs": manifest["runs"]}
    # exploratory: route statistics, first loss, outcome after deviation
    task_target = t_idx
    route_states = {"A": A["states"], "D": D["states"], **{a: new[a]["states"] for a in AGENTS}}
    res["routes"] = {a: _route_stats(st, d0, task_target, n_t, None) for a, st in route_states.items()}
    res["first_loss"] = {}
    fl = {}
    for a, st in route_states.items():
        f = first_loss(st, d0)
        fl[a] = f
        n_versions = 3 if a == "D" else 1
        n_games = n_versions * len(d0)
        reached = D["reached"] if a == "D" else (A["reached"][None] if a == "A" else new[a]["reached"][None])
        clicks = D["clicks"] if a == "D" else (A["clicks"][None] if a == "A" else new[a]["clicks"][None])
        optimal = (reached & (clicks == d0[None])).sum()
        by_class = {c: sum(1 for v in f["losses"].values() if v[2] == c) for c in ERROR_CLASSES}
        by_d = {}
        for _step, dd, c in f["losses"].values():
            key_d = str(dd) if dd < 5 else "5+"
            by_d.setdefault(key_d, {}).setdefault(c, 0)
            by_d[key_d][c] += 1
        by_stratum = {s: sum(1 for k_, v in f["losses"].items() if strata[k_ % 1_000_000] == s) for s in STRATA}
        res["first_loss"][a] = {"games": n_games, "with_loss": len(f["losses"]), "never_lost_optimal_win": int(optimal),
                                "unclassified": int(n_games - len(f["losses"]) - optimal),
                                "by_class": by_class, "by_remaining_d": by_d, "by_start_stratum": by_stratum,
                                "at_risk_by_remaining_d": {str(k_): v for k_, v in sorted(f["at_risk"].items())},
                                "first_click_losses": sum(1 for v in f["losses"].values() if v[0] == 0)}
    # outcome after deviation: D seed s vs B on the same task, both lost the optimum
    after = {}
    for s in ns.SEEDS:
        dl = {k_ % 1_000_000 for k_ in fl["D"]["losses"] if k_ // 1_000_000 == s}
        bl = set(fl["B"]["losses"])
        both = np.array(sorted(dl & bl), dtype=np.int64)
        after[str(s)] = {"tasks": int(len(both)), "D_success": float(D["reached"][s][both].mean()),
                         "B_success": float(new["B"]["reached"][both].mean()),
                         **win_split(D["reached"][s][both], new["B"]["reached"][both], D["clicks"][s][both],
                                     new["B"]["clicks"][both])}
    res["after_deviation_D_vs_B"] = after
    record = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "results": res,
              "plan_sha256": sha256(out_dir() / "plan.json"), "manifest_sha256": sha256(out_dir() / "manifest.json"),
              "code_sha256": sha256(Path(__file__).resolve()), "seconds": round(time.perf_counter() - started, 1)}
    write_json(path, _json(record))
    short = {a: {m: round(v[m]["overall"], 4) for m in keys} for a, v in res["agents"].items()}
    print(json.dumps({"agents": short, "D-B": {m: [round(res["differences"]["D-B"][m]["overall"], 4)]
                                              + [round(c, 4) for c in res["differences"]["D-B"][m]["ci95"]]
                                              for m in keys}}), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("check", "common", "register", "play", "report"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.stage == "play":
        stage_play(args.workers)
    else:
        {"check": stage_check, "common": stage_common, "register": stage_register, "report": stage_report}[
            args.stage]()


if __name__ == "__main__":
    main(sys.argv[1:])
