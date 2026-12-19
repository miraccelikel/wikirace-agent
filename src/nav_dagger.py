"""Optional DAgger selector G (P4.3, session 20C) and the exploratory 2 -> 10 appendix of 20B. CPU only.

G0 is session 19's frozen B. In round r = 1, 2, 3, G(r-1) plays the 2,240 training tasks of 13 with its own
decisions (beta = 0: the expert never acts); the partial expert of B labels its states (only when the two different
proposals differ in being optimal); G(r) is LightGBM trained from scratch on 13's B training rows plus every
labeled rollout row so far, with B's 12 raw R0 fields, settings, seed, stop data and threshold. G1-G3 play 13's 640
inner tasks; the highest equal-strata inner SPL (earlier round on an exact tie) is frozen and alone plays the 3,200
selection tasks. B and D come from the 20A / v1 records. True distances are labels and diagnostics only.

    python -m nav_dagger check                  # identities: 13, 19 B, 20A, A / D records, 20B scorer, splits
    python -m nav_dagger appendix               # 20B scorer, set 2 vs set 10 on 13's inner states (no game)
    python -m nav_dagger register               # plan.json before the first new game
    python -m nav_dagger speed                  # round 1, first 16 training targets (64 games) + estimate
    python -m nav_dagger rollout --round R [--workers N]
    python -m nav_dagger train --round R
    python -m nav_dagger inner --round R [--workers N]
    python -m nav_dagger select                 # one version by inner SPL, frozen with hashes
    python -m nav_dagger selection [--workers N]
    python -m nav_dagger report
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import nav_action_space as nas
import nav_four_agents as fa
import nav_selectors as ns
from nav_env import FEATURES, K
from nav_r0_pools import sha256, working_set_mb, write_json

OUT = ("v2_local", "20C")
ROUNDS = (1, 2, 3)
CHUNK_TARGETS = 16
B19_SHA = "1e57afb94da75534d5f3548cdea6325c2aa6d94e5c0b203d71a5f1a17f15703a"
SCORER20B_SHA = "9199a97da7d9ed326c12d551972a0002298758bdcdc728ef285c263ab9eacc89"
GAMES = {"rollout": 6720, "inner": 1920, "selection": 3200}


def out_dir() -> Path:
    return fa.nav_dir().joinpath(*OUT)


def _write(name: str, record: dict, overwrite: bool = False) -> None:
    path = out_dir() / name
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    plan = out_dir() / "plan.json"
    record |= {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": sha256(Path(__file__).resolve()),
               "plan_sha256": sha256(plan) if plan.exists() else None}
    write_json(path, json.loads(json.dumps(nas._strip(record), default=float)))
    print(f"Saved {path}", flush=True)


# ---------------------------------------------------------------- pure helpers

def target_chunks(targets_sorted, tasks_target, size: int = CHUNK_TARGETS) -> list:
    """Task index arrays of consecutive groups of `size` targets (fixed order), tasks sorted inside a chunk."""
    targets_sorted = np.asarray(targets_sorted)
    tasks_target = np.asarray(tasks_target)
    return [np.flatnonzero(np.isin(tasks_target, targets_sorted[i:i + size]))
            for i in range(0, len(targets_sorted), size)]


def b_rows(d_current, d_top, a1, agree) -> tuple[np.ndarray, np.ndarray, dict]:
    """Partial expert of B: label 1 if only a1 is optimal, 0 if only a0 is; disagreements only. Returns the labeled
    mask, labels and class counts (only_a1, only_a0, both, neither, agreements)."""
    d_current, d_top, a1 = (np.asarray(x, np.int64) for x in (d_current, d_top, a1))
    agree = np.asarray(agree, bool)
    rows = np.arange(len(a1))
    ok0 = (d_top[:, 0] >= 0) & (d_top[:, 0] == d_current - 1)
    ok1 = (d_top[rows, a1] >= 0) & (d_top[rows, a1] == d_current - 1)
    lab = np.where(ok1 & ~ok0, 1, np.where(ok0 & ~ok1, 0, -1))
    mask = ~agree & (lab >= 0)
    dis = ~agree
    counts = {"only_a1": int((dis & ok1 & ~ok0).sum()), "only_a0": int((dis & ok0 & ~ok1).sum()),
              "both": int((dis & ok0 & ok1).sum()), "neither": int((dis & ~ok0 & ~ok1).sum()),
              "agreements": int(agree.sum())}
    return mask, lab.astype(np.int8), counts


def merged_weights(task, scale: float | None = None) -> tuple[np.ndarray, float]:
    """Every task with rows weighs SCALE (rows / tasks unless given), split equally over its rows."""
    task = np.asarray(task)
    if scale is None:
        scale = len(task) / len(np.unique(task))
    return ns.task_weights(task, scale), float(scale)


def pick_version(spl: dict) -> int:
    """Highest inner SPL; the earlier round on an exact tie."""
    best = max(spl.values())
    return min(r for r, v in spl.items() if v == best)


def prefix_keys(games: np.ndarray, path_offsets, path_nodes, keys_game, keys_clicks, game_rows: dict) -> list:
    """(task, visited prefix) of every state: the full history up to the decision, so equal pages with different
    histories are different states."""
    out = []
    for g, c in zip(np.asarray(keys_game).tolist(), np.asarray(keys_clicks).tolist(), strict=True):
        r = game_rows[g]
        path = path_nodes[path_offsets[r]:path_offsets[r + 1]][:c + 1]
        out.append((g, path.tobytes()))
    return out


# ---------------------------------------------------------------- data

def sample13() -> dict:
    with np.load(ns.dir13() / "sample.npz") as z:
        return {k: z[k] for k in z.files}


def task_sets() -> dict:
    s = sample13()
    out = {}
    for name in ns.PARTS:
        out[name] = {"chunks": target_chunks(np.sort(s[f"part_{name}"]), s["targets"]),
                     "targets": np.sort(s[f"part_{name}"])}
    sel = fa.selection()
    out["selection"] = {"chunks": target_chunks(np.unique(sel["targets"]), sel["targets"]),
                        "targets": np.unique(sel["targets"])}
    return out


def model_path(r: int) -> Path:
    return ns.out_dir() / "models" / "B.txt" if r == 0 else out_dir() / "models" / f"G{r}.txt"


# ---------------------------------------------------------------- check and appendix

def stage_check() -> None:
    started = time.perf_counter()
    out_dir().mkdir(parents=True, exist_ok=True)
    rec: dict = {"errors": []}
    s = sample13()
    parts = {p: np.unique(s["targets"][s["part"] == i]) for i, p in enumerate(ns.PARTS)}
    sel = fa.selection()
    inter = {f"{a}&{b}": int(np.intersect1d(parts[a], parts[b]).size)
             for a, b in (("train", "stop"), ("train", "inner"), ("stop", "inner"))}
    inter |= {f"{p}&selection": int(np.intersect1d(parts[p], np.unique(sel["targets"])).size) for p in parts}
    sizes = {p: [int(len(v)), int((s["part"] == i).sum())] for i, (p, v) in enumerate(parts.items())}
    rec["split"] = {"targets_tasks": sizes, "intersections": inter}
    if any(inter.values()) or [v[0] for v in sizes.values()] != [560, 80, 160]:
        rec["errors"].append("13 split")
    m13 = json.loads((ns.dir13() / "manifest.json").read_text(encoding="utf-8"))
    bad13 = [n for n, e in m13["chunks"].items() if sha256(ns.dir13() / "chunks" / f"{n}.npz") != e["sha256"]]
    rec["13"] = {"sample": sha256(ns.dir13() / "sample.npz"), "manifest": sha256(ns.dir13() / "manifest.json"),
                 "bad_chunks": bad13}
    if bad13 or not rec["13"]["sample"].startswith("eb60c004"):
        rec["errors"].append("13 records")
    t19 = json.loads((ns.out_dir() / "training.json").read_text(encoding="utf-8"))
    b = sha256(model_path(0))
    rec["G0"] = {"file": str(model_path(0)), "sha256": b, "19_training_sha": t19["models"]["B"]["sha256"],
                 "best_iteration": t19["models"]["B"]["best_iteration"], "scale": t19["models"]["B"]["scale"]}
    if b != B19_SHA or b != t19["models"]["B"]["sha256"]:
        rec["errors"].append("19 B model")
    c20 = json.loads((nas.out_dir() / "check.json").read_text(encoding="utf-8"))
    man20 = fa._manifest()
    badB = [n for n, e in man20["chunks"].items() if n.startswith("B_chunk")
            and sha256(fa.out_dir() / "chunks" / f"{n}.npz") != e["sha256"]]
    rec["20A"] = {"manifest": sha256(fa.out_dir() / "manifest.json"), "results": sha256(fa.out_dir() / "results.json"),
                  "bad_B_chunks": badB, "same_as_20B_check": sha256(fa.out_dir() / "manifest.json")
                  == c20["20A"]["files"]["manifest.json"]}
    nav = fa.nav_dir()
    now = {**{f"d_seed{s_}": sha256(nav / "ppo_pilot_v1" / "selection" / f"seed{s_}_full.npz") for s_ in ns.SEEDS},
           "route_audit_replay": sha256(nav / "route_audit_v1" / "replay.npz")}
    rec["D_records"] = {"now": now, "same": all(c20["records_a_d"]["now"][k] == v for k, v in now.items())}
    if badB or not rec["20A"]["same_as_20B_check"] or not rec["D_records"]["same"]:
        rec["errors"].append("20A / D records")
    t20b = json.loads((nas.out_dir() / "training.json").read_text(encoding="utf-8"))
    sc = sha256(nas.out_dir() / "models" / "scorer.txt")
    fm = json.loads((nas.out_dir() / "features" / "manifest.json").read_text(encoding="utf-8"))
    badF = [n for n, e in fm["chunks"].items() if sha256(nas.out_dir() / "features" / f"{n}.npz") != e["sha256"]
            or e["source_sha256"] != m13["chunks"][n]["sha256"]]
    rec["20B"] = {"scorer": sc, "training_json_sha": t20b["sha256"], "plan": sha256(nas.out_dir() / "plan.json"),
                  "feature_chunks": len(fm["chunks"]), "bad_feature_chunks": badF}
    if sc != SCORER20B_SHA or sc != t20b["sha256"] or badF or len(fm["chunks"]) != 48:
        rec["errors"].append("20B scorer / features")
    rec["selection_set"] = c20["identities"]["selection_set"]
    rec["seconds"] = round(time.perf_counter() - started, 1)
    rec["memory_free_note"] = "recorded in the report"
    name = "check.json" if not rec["errors"] else f"check_failed_{time.strftime('%H%M%S')}.json"
    _write(name, rec)
    if rec["errors"]:
        raise SystemExit(rec["errors"])


def stage_appendix() -> None:
    """20B's scorer: set 2 against set 10 on the same inner states (direct, no intermediate sets summed)."""
    import lightgbm as lgb

    nas._check_plan()
    started = time.perf_counter()
    c = nas.load_candidates()
    rec, part, task = c["d"]["rec"], c["d"]["part"], c["d"]["task"]
    inner = part == 2
    s = c["d"]["sample"]
    targets = nas.inner_targets(s["targets"], s["part"])
    t_of = np.searchsorted(targets, s["targets"][task][inner])
    n_t = len(targets)
    w = fa.draws(n_t)
    x, valid = nas.candidate_matrix(rec["top_n4"][inner], rec["top_bilge"][inner], c["tfidf"][inner],
                                    rec["raw"][inner], c["n"][inner])
    p = np.full(valid.shape, -np.inf)
    p[valid] = lgb.Booster(model_file=str(nas.out_dir() / "models" / "scorer.txt")).predict(x, num_threads=1)
    corr = c["correct"][inner]
    m2, m10 = c["masks"][2][inner], c["masks"][10][inner]
    rows = np.arange(len(p))
    hit2, hit10 = corr[rows, nas.choose(p, m2)], corr[rows, nas.choose(p, m10)]
    cov2, cov10 = (corr & m2).any(axis=1), (corr & m10).any(axis=1)
    nt = nas.net_table(hit2, hit10, cov2, cov10)
    tk = task[inner]
    clicks = c["d"]["keys"]["clicks"][inner]
    dc = c["dc"][inner]
    prefix = clicks + dc == s["distances"][tk]
    subsets = {"all": np.ones(len(p), bool), "optimal_prefix": prefix, "d2": dc == 2,
               "optimal_prefix_d2": prefix & (dc == 2), "first_click": clicks == 0}
    out = {"model_sha256": sha256(nas.out_dir() / "models" / "scorer.txt"), "subsets": {}}
    for name, m in subsets.items():
        cov = nas._tw(cov10.astype(float) - cov2, m, tk, t_of, n_t, w)
        hit = nas._tw(hit10.astype(float) - hit2, m, tk, t_of, n_t, w)
        cnt = {k: (int(v[m].sum()) if k == "net" else int((v[m] != 0).sum())) for k, v in nt.items()}
        out["subsets"][name] = {
            "rows": int(m.sum()), "tasks": cov["tasks"], "targets": int(len(np.unique(t_of[m]))),
            "coverage_diff": cov, "hit_diff": hit, "counts": cnt,
            "identity": cnt["new_coverage_chosen"] + cnt["corrected"] - cnt["broken"] == cnt["net"]
            == int(hit10[m].sum() - hit2[m].sum()),
            "levels": {n_: fa.task_weighted_ratio(np.asarray(v, float)[m], tk[m], t_of[m], n_t, None)[0]
                       for n_, v in (("cov2", cov2), ("cov10", cov10), ("hit2", hit2), ("hit10", hit10))}}
    out["chosen_share_of_new_coverage"] = out["subsets"]["all"]["counts"]["new_coverage_chosen"] / max(
        1, out["subsets"]["all"]["counts"]["new_coverage"])
    out["seconds"] = round(time.perf_counter() - started, 1)
    _write("appendix_20B.json", out)


# ---------------------------------------------------------------- register

def plan() -> dict:
    return {
        "selected_in": "the 20C prompt (not preregistered earlier)",
        "question": "does B trained further on the states its own decisions visit (DAgger, beta = 0) win more or "
                    "find shorter routes on the selection games",
        "split": "13's targets: train 560 (2,240 tasks), stop 80, inner 160 (640 tasks); not redrawn",
        "G0": {"model": "19 B (models/B.txt)", "sha256": B19_SHA},
        "engine": "nav_env.NavCore as 20A: R0, G1 game rule, H1, k = 10, budget 100; a0 = N4 first, a1 = first "
                  "Bilge maximum in the top 10 (N4 order on ties); agreement advances; target clicked automatically",
        "observation": list(FEATURES),
        "decision": "a1 iff p > 0.5 (ties and below: a0); a non-finite field stops the game",
        "rounds": {"count": 3, "beta": 0, "rollout": "G(r-1) plays every training task once (deterministic)",
                   "chunks": f"{CHUNK_TARGETS} targets x 4 tasks, fixed sorted target order; the speed check is "
                             "round 1 chunk 0 and is not replayed"},
        "expert": "B's partial expert: only for different proposals of which exactly one reduces the true distance "
                  "by one (1 = a1); both / neither / agreements unlabeled and counted apart; unreachable (-1) never "
                  "optimal; no B' label",
        "training": {"rows": "13's B train rows (3 PPO seeds) + all labeled rollout rows of rounds <= r (kept, "
                             "repeats across rounds kept; a chunk is added once)",
                     "weights": "each training task weighs SCALE = current train rows / train tasks with rows, "
                                "equal over its rows; 13's stop rows with the same SCALE",
                     "lightgbm": {"params": ns.PARAMS, "rounds": ns.ROUNDS, "early_stopping": ns.EARLY_STOP},
                     "from_scratch": True, "inner_and_selection_labels": "never used for training"},
        "version_choice": "G1-G3 each play the 640 inner tasks; highest equal-strata (d0 = 2, 3, 4, 5+) inner SPL, "
                          "the earlier round on an exact tie; G0 is the control, not a candidate; the inner results "
                          "used for the choice may be optimistic; no search, no extra round",
        "selection": "the chosen G alone plays the 3,200 selection tasks; B (20A chunks) and D0-D2 (v1 records) "
                     "reused, never replayed",
        "metrics": "20A: success, SPL, Optimal@0/1, heavy deviation; versions averaged within the task, strata "
                   "equal, 800 targets, shared draws (2,000, seed 0), paired percentile 95%; main G - B SPL, "
                   "second D - G; D - G + G - B = D - B checked in the point and every rep",
        "novelty": "state = (task, full visited prefix); new = not visited in earlier rounds or 13's PPO routes",
        "budget": "user: no session time limit; speed check and estimate recorded before the heavy work",
    }


def stage_register() -> None:
    path = out_dir() / "plan.json"
    if path.exists():
        raise FileExistsError(path)
    if not (out_dir() / "check.json").exists():
        raise SystemExit("run check first")
    write_json(path, {"plan": plan(), "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "code_sha256": sha256(Path(__file__).resolve()),
                      "check_sha256": sha256(out_dir() / "check.json")})
    print(f"Saved {path}", flush=True)


def _check_plan() -> None:
    p = json.loads((out_dir() / "plan.json").read_text(encoding="utf-8"))
    if p["plan"] != json.loads(json.dumps(plan(), default=float)):
        raise SystemExit("plan.json differs from the code")


# ---------------------------------------------------------------- playing

_W: dict = {}


def _init_worker() -> None:
    t0 = time.perf_counter()
    fa._init_worker()
    _W.update(world=fa._W["world"], boosters={}, load_seconds=time.perf_counter() - t0)


def _booster(path: str, sha: str):
    import lightgbm as lgb

    if path not in _W["boosters"]:
        if sha256(Path(path)) != sha:
            raise ValueError(f"model {path} changed")
        _W["boosters"][path] = lgb.Booster(model_file=path)
    return _W["boosters"][path]


def g_decide(booster):
    def decide(raw):
        x = np.asarray(raw, np.float64)[None, :]
        if not np.isfinite(x).all():
            raise ValueError("non-finite observation field")
        p = float(booster.predict(x, num_threads=1)[0])
        return int(ns.decide(np.array([p]))[0]), p
    return decide


def _play(task):
    name, r, path, sha, games, starts, targets = task
    t0 = time.perf_counter()
    arrays = fa.play_tasks(_W["world"], g_decide(_booster(path, sha)), r, games, starts, targets)
    return name, arrays, time.perf_counter() - t0, working_set_mb()[1], _W["load_seconds"]


def check_chunk(arrays: dict, r: int, tasks: np.ndarray) -> None:
    g = arrays["games"]
    if not np.array_equal(np.sort(g[:, 1]), np.sort(tasks)) or np.any(g[:, 0] != r):
        raise ValueError("chunk tasks or version differ")
    keys = arrays["keys"]
    dis = keys[:, 7] == 0
    if int(g[:, 6].sum()) != int(dis.sum()) or len(arrays["p"]) != int(dis.sum()):
        raise ValueError("policy steps differ from disagreement rows")
    if not np.array_equal(keys[dis, 9], ns.decide(arrays["p"])):
        raise ValueError("recorded actions do not follow p > 0.5")


def _manifest() -> dict:
    p = out_dir() / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"chunks": {}}


def run_chunks(kind: str, r: int, chunk_ids: list, workers: int) -> dict:
    """Plays the listed chunks of one kind (rollout / inner / selection) with G(r); resumable and atomic."""
    _check_plan()
    sets = task_sets()
    part = {"rollout": "train", "inner": "inner", "selection": "selection"}[kind]
    chunks = sets[part]["chunks"]
    if kind == "selection":
        sel = fa.selection()
        starts, targets = sel["starts"], sel["targets"]
    else:
        s = sample13()
        starts, targets = s["starts"], s["targets"]
    path = model_path(r if kind != "rollout" else r - 1)
    sha = sha256(path)
    version = r if kind != "rollout" else r - 1
    manifest = _manifest()
    (out_dir() / "chunks").mkdir(parents=True, exist_ok=True)
    todo = []
    for c in chunk_ids:
        name = f"{kind}{r if kind != 'selection' else ''}_G{version}_chunk{c:02d}"
        f = out_dir() / "chunks" / f"{name}.npz"
        e = manifest["chunks"].get(name)
        if e:
            if sha256(f) != e["sha256"] or e["model_sha256"] != sha:
                raise SystemExit(f"{name} changed")
            continue
        if f.exists():
            with np.load(f) as z:
                arrays = {k: z[k] for k in z.files}
            check_chunk(arrays, version, chunks[c])
            manifest["chunks"][name] = {"sha256": sha256(f), "model_sha256": sha, "games": int(len(chunks[c])),
                                        "adopted": True}
            continue
        todo.append((name, version, str(path), sha, chunks[c], starts[chunks[c]], targets[chunks[c]]))
    print(f"{kind} G{version}: {len(todo)} chunks to play", flush=True)
    started = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            for i, (name, arrays, seconds, peak, load) in enumerate(pool.map(_play, todo), 1):
                c = int(name[-2:])
                check_chunk(arrays, version, chunks[c])
                tmp = out_dir() / "chunks" / f"{name}.tmp.npz"
                np.savez_compressed(tmp, **arrays)
                tmp.replace(out_dir() / "chunks" / f"{name}.npz")
                manifest["chunks"][name] = {"sha256": sha256(out_dir() / "chunks" / f"{name}.npz"),
                                            "model_sha256": sha, "games": int(len(chunks[c])),
                                            "seconds": round(seconds, 1), "peak_mb": round(peak),
                                            "worker_load_s": round(load, 1), "workers": workers}
                write_json(out_dir() / "manifest.json", manifest)
                el = time.perf_counter() - started
                print(f"{name}: {seconds:.0f} s, peak {peak:.0f} MB ({i}/{len(todo)}, "
                      f"~{el / i * (len(todo) - i) / 60:.1f} min left)", flush=True)
    write_json(out_dir() / "manifest.json", manifest)
    return {"wall_seconds": round(time.perf_counter() - started, 1), "chunks": len(chunk_ids), "played": len(todo)}


def load_chunks(kind: str, r: int, version: int, n_chunks: int, with_paths: bool = False) -> dict:
    manifest = _manifest()
    parts: dict = {}
    base = 0
    for c in range(n_chunks):
        name = f"{kind}{r if kind != 'selection' else ''}_G{version}_chunk{c:02d}"
        f = out_dir() / "chunks" / f"{name}.npz"
        if name not in manifest["chunks"] or sha256(f) != manifest["chunks"][name]["sha256"]:
            raise SystemExit(f"{name} missing or changed")
        with np.load(f) as z:
            a = {k: z[k] for k in z.files}
        if with_paths:
            a["path_offsets"] = a["path_offsets"][:-1] + base
            base += len(a["path_nodes"])
        else:
            a.pop("path_offsets"), a.pop("path_nodes")
        for k, v in a.items():
            parts.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if with_paths:
        out["path_offsets"] = np.r_[out["path_offsets"], base]
    return out


def states_of(a: dict) -> dict:
    """first_loss / route states of new chunks (as nav_four_agents.load_agent)."""
    keys = a["keys"]
    dc = a["label_d_current"].astype(np.int64)
    d_top = a["label_d_top"].astype(np.int64)
    rows = np.arange(len(keys))
    a1 = keys[:, 8].astype(np.int64)
    pool = np.any((d_top == (dc - 1)[:, None]) & (np.arange(K) < keys[:, 6][:, None]), axis=1)
    return {"version": keys[:, 0].astype(np.int64), "game": keys[:, 1].astype(np.int64),
            "clicks": keys[:, 2].astype(np.int64), "d": dc, "agree": keys[:, 7].astype(bool),
            "a0_ok": d_top[:, 0] == dc - 1, "a1_ok": d_top[rows, a1] == dc - 1, "pool_ok": pool,
            "action": np.where(keys[:, 9] < 0, 0, keys[:, 9]).astype(np.int64),
            "valid_ok": a["label_n_optimal"] > 0}


def stage_speed(workers: int) -> None:
    if (out_dir() / "speed.json").exists():
        raise FileExistsError(out_dir() / "speed.json")
    free0 = _free_mb()
    t0 = time.perf_counter()
    info = run_chunks("rollout", 1, [0], workers)
    wall = time.perf_counter() - t0
    e = _manifest()["chunks"]["rollout1_G0_chunk00"]
    per_game = e["seconds"] / e["games"]
    left_games = GAMES["rollout"] - e["games"] + GAMES["inner"] + GAMES["selection"]
    est = {"games_left": left_games, "game_seconds_per_worker": per_game,
           "play_minutes_1_worker": left_games * per_game / 60, "play_minutes_2_workers": left_games * per_game / 120,
           "training_minutes": "3 x < 1 min (19 trained B in 0.4 s; more rows now)",
           "checks_and_report_minutes": "15-30 (estimate)"}
    _write("speed.json", {"chunk": "rollout1_G0_chunk00", "games": e["games"], "chunk_seconds": e["seconds"],
                          "wall_seconds": round(wall, 1), "worker_load_seconds": e["worker_load_s"],
                          "peak_mb": e["peak_mb"], "free_mb_before": free0, "free_mb_after": _free_mb(),
                          "workers": workers, "estimate": est, "run": info})


def _free_mb() -> float:
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.ullAvailPhys / 2 ** 20)


def stage_rollout(r: int, workers: int) -> None:
    if r > 1 and not (out_dir() / f"training_G{r - 1}.json").exists():
        raise SystemExit(f"train G{r - 1} first")
    n = len(task_sets()["train"]["chunks"])
    info = run_chunks("rollout", r, list(range(n)), workers)
    print(json.dumps(info), flush=True)


# ---------------------------------------------------------------- training

def rollout_rows(r: int) -> dict:
    """Labeled rows of the rollout of round r (G(r-1)'s own states), with per-round statistics."""
    n = len(task_sets()["train"]["chunks"])
    a = load_chunks("rollout", r, r - 1, n, with_paths=True)
    keys = a["keys"]
    mask, lab, counts = b_rows(a["label_d_current"], a["label_d_top"], keys[:, 8], keys[:, 7])
    return {"a": a, "mask": mask, "y": lab, "counts": counts, "x": ns.features(a), "task": keys[:, 1].astype(np.int64)}


def stage_train(r: int) -> None:
    import lightgbm as lgb

    _check_plan()
    started = time.perf_counter()
    if (out_dir() / f"training_G{r}.json").exists():
        raise FileExistsError(out_dir() / f"training_G{r}.json")
    d = ns.load13()
    ds = ns.datasets(d)["B"]
    x13 = ns.features(d["rec"])
    part = d["part"]
    tr13, st13 = ds["mask"] & (part == 0), ds["mask"] & (part == 1)
    xs, ys, ts, srcs = [x13[tr13]], [ds["y"][tr13]], [d["task"][tr13]], [np.zeros(int(tr13.sum()), np.int8)]
    per_round = {}
    for q in range(1, r + 1):
        rr = rollout_rows(q)
        if np.any(d["sample"]["part"][rr["task"]] != 0):  # part of each task (not of each 13 state)
            raise SystemExit("rollout rows outside the training part")
        xs.append(rr["x"][rr["mask"]])
        ys.append(rr["y"][rr["mask"]])
        ts.append(rr["task"][rr["mask"]])
        srcs.append(np.full(int(rr["mask"].sum()), q, np.int8))
        per_round[q] = int(rr["mask"].sum())
    x, y, task, src = (np.concatenate(v) for v in (xs, ys, ts, srcs))
    w, scale = merged_weights(task)
    sums = np.bincount(np.unique(task, return_inverse=True)[1], weights=w)
    w_st = ns.task_weights(d["task"][st13], scale)
    train = lgb.Dataset(x, label=y.astype(np.float32), weight=w, feature_name=list(FEATURES), free_raw_data=False,
                        params={"verbose": -1})
    stop = lgb.Dataset(x13[st13], label=ds["y"][st13].astype(np.float32), weight=w_st, reference=train,
                       free_raw_data=False)
    evals: dict = {}
    booster = lgb.train(ns.PARAMS, train, num_boost_round=ns.ROUNDS, valid_sets=[stop], valid_names=["stop"],
                        callbacks=[lgb.early_stopping(ns.EARLY_STOP, verbose=False), lgb.record_evaluation(evals)])
    (out_dir() / "models").mkdir(exist_ok=True)
    f = model_path(r)
    if f.exists():
        raise FileExistsError(f)
    booster.save_model(str(f), num_iteration=booster.best_iteration)
    probe = np.flatnonzero(ds["mask"] & (part == 2))
    mem = ns.decide(booster.predict(x13[probe], num_iteration=booster.best_iteration))
    disk = ns.decide(lgb.Booster(model_file=str(f)).predict(x13[probe], num_threads=1))
    rec = {"round": r, "rows": {"13_train": int(tr13.sum()), **{f"rollout{q}": v for q, v in per_round.items()},
                                "total": int(len(y))},
           "tasks": int(len(sums)), "scale": scale, "max_abs_task_dev": float(np.abs(sums - scale).max()),
           "positive_share": float(y.mean()), "weighted_positive_share": float((w * y).sum() / w.sum()),
           "stop_rows": int(st13.sum()), "best_iteration": int(booster.best_iteration),
           "stop_logloss": float(evals["stop"]["binary_logloss"][booster.best_iteration - 1]),
           "file": f.name, "sha256": sha256(f), "reload_same_decisions": bool(np.array_equal(mem, disk)),
           "reload_rows": int(len(probe)), "seconds": round(time.perf_counter() - started, 1),
           "memory_mb": working_set_mb()}
    if not rec["reload_same_decisions"]:
        raise SystemExit("reload check failed")
    print(json.dumps({k: rec[k] for k in ("rows", "best_iteration", "stop_logloss", "scale")}), flush=True)
    _write(f"training_G{r}.json", rec)


# ---------------------------------------------------------------- inner, choice, selection

def stage_inner(r: int, workers: int) -> None:
    if not (out_dir() / f"training_G{r}.json").exists():
        raise SystemExit(f"train G{r} first")
    n = len(task_sets()["inner"]["chunks"])
    print(json.dumps(run_chunks("inner", r, list(range(n)), workers)), flush=True)


def inner_metrics(r: int, w=None) -> dict:
    s = sample13()
    sets = task_sets()
    a = load_chunks("inner", r, r, len(sets["inner"]["chunks"]))
    g = a["games"][np.argsort(a["games"][:, 1])]
    tasks = np.flatnonzero(s["part"] == 2)
    if not np.array_equal(g[:, 1], tasks):
        raise SystemExit("inner games incomplete")
    d0 = s["distances"][tasks]
    m = fa.game_metrics(g[:, 2].astype(bool), d0, g[:, 4])
    targets = sets["inner"]["targets"]
    t_idx = np.searchsorted(targets, s["targets"][tasks])
    strata = fa.stratum_labels(d0)
    out = {}
    for k in ("success", "spl", "optimal0", "optimal1", "heavy"):
        point, reps, per = fa.strata_mean(m[k], strata, t_idx, len(targets), w)
        out[k] = {"point": point, "ci95": fa.ci(reps) if w is not None else None, "by_stratum": per}
    return out


def stage_select() -> None:
    _check_plan()
    if (out_dir() / "selection_choice.json").exists():
        raise FileExistsError(out_dir() / "selection_choice.json")
    w = fa.draws(160)
    metrics = {r: inner_metrics(r, w) for r in ROUNDS}
    spl = {r: metrics[r]["spl"]["point"] for r in ROUNDS}
    chosen = pick_version(spl)
    import lightgbm as lgb

    d = ns.load13()
    ds = ns.datasets(d)["B"]
    x = ns.features(d["rec"])[ds["mask"] & (d["part"] == 2)]
    f = model_path(chosen)
    a = ns.decide(lgb.Booster(model_file=str(f)).predict(x, num_threads=1))
    b = ns.decide(lgb.Booster(model_file=str(f)).predict(x))
    t = json.loads((out_dir() / f"training_G{chosen}.json").read_text(encoding="utf-8"))
    _write("selection_choice.json", {
        "rule": plan()["version_choice"], "inner_spl": spl, "inner": metrics, "chosen": chosen,
        "model_file": f.name, "model_sha256": sha256(f), "training_sha256": t["sha256"],
        "same_as_training": sha256(f) == t["sha256"],
        "reload_check": {"rows": int(len(x)), "same_decisions_1_vs_default_threads": bool(np.array_equal(a, b))},
        "note": "inner results used for the choice may be optimistic"})


def stage_selection(workers: int) -> None:
    c = json.loads((out_dir() / "selection_choice.json").read_text(encoding="utf-8"))
    r = int(c["chosen"])
    if sha256(model_path(r)) != c["model_sha256"]:
        raise SystemExit("chosen model changed")
    n = len(task_sets()["selection"]["chunks"])
    print(json.dumps(run_chunks("selection", r, list(range(n)), workers)), flush=True)


# ---------------------------------------------------------------- report

def _round_stats(r: int, seen: set, prev_routes: dict) -> tuple[dict, set, dict]:
    rr = rollout_rows(r)
    a = rr["a"]
    keys = a["keys"]
    s = sample13()
    g = a["games"]
    order = np.argsort(g[:, 1])
    tasks = g[order, 1]
    d0 = s["distances"][tasks]
    targets = np.sort(s["part_train"])
    t_idx = np.searchsorted(targets, s["targets"][tasks])
    m = fa.game_metrics(g[order, 2].astype(bool), d0, g[order, 4])
    strata = fa.stratum_labels(d0)
    game_rows = {int(x): i for i, x in enumerate(g[:, 1])}
    pk = prefix_keys(g, a["path_offsets"], a["path_nodes"], keys[:, 1], keys[:, 2], game_rows)
    dis = keys[:, 7] == 0
    new = np.array([k not in seen for k in pk])
    routes = {int(x): a["path_nodes"][a["path_offsets"][i]:a["path_offsets"][i + 1]].tobytes()
              for i, x in enumerate(g[:, 1])}
    same_route = sum(prev_routes.get(t) == v for t, v in routes.items()) if prev_routes else None
    pred = keys[:, 9]
    err = rr["mask"] & (pred != rr["y"])
    lab_tasks = np.unique(rr["task"][rr["mask"]])
    out = {"games": int(len(g)), "success": float(m["success"].mean()),
           "spl_equal_strata": fa.strata_mean(m["spl"], strata, t_idx, len(targets), None)[0],
           "states": int(len(keys)), "disagreements": int(dis.sum()), "labeled": int(rr["mask"].sum()),
           "labeled_share_of_disagreements": float(rr["mask"].sum() / dis.sum()), "classes": rr["counts"],
           "a1_share": float(pred[dis].mean()), "label_a1_share": float(rr["y"][rr["mask"]].mean()),
           "selector_error_on_labeled": float(err.sum() / rr["mask"].sum()), "tasks_with_labels": int(len(lab_tasks)),
           "new_states": int(new.sum()), "new_disagreements": int((new & dis).sum()),
           "new_labeled": int((new & rr["mask"]).sum()), "same_route_as_previous_round": same_route}
    return out, seen | set(pk), routes


def stage_report() -> None:
    _check_plan()
    started = time.perf_counter()
    if (out_dir() / "results.json").exists():
        raise FileExistsError(out_dir() / "results.json")
    choice = json.loads((out_dir() / "selection_choice.json").read_text(encoding="utf-8"))
    r = int(choice["chosen"])
    rec: dict = {"chosen": r}
    # rounds: labelability, novelty against 13's PPO routes of the same tasks and earlier rounds
    d = ns.load13()
    rec13 = d["rec"]
    game_rows13 = {}
    for i, gm in enumerate(rec13["games"][:, 1]):
        game_rows13.setdefault(int(gm), []).append(i)
    seen = set()
    tr = d["part"] == 0
    kk = d["keys"]
    for i in np.flatnonzero(tr):
        gm, c = int(kk["game"][i]), int(kk["clicks"][i])
        row = [j for j in game_rows13[gm] if int(rec13["games"][j, 0]) == int(kk["seed"][i])][0]
        seen.add((gm, rec13["path_nodes"][rec13["path_offsets"][row]:rec13["path_offsets"][row + 1]][:c + 1]
                  .tobytes()))
    rounds, prev = {}, {}
    for q in ROUNDS:
        st, seen, prev = _round_stats(q, seen, prev)
        t = json.loads((out_dir() / f"training_G{q}.json").read_text(encoding="utf-8"))
        st["training_G"] = {k: t[k] for k in ("rows", "tasks", "scale", "max_abs_task_dev", "best_iteration",
                                              "stop_logloss", "positive_share", "sha256", "seconds")}
        rounds[q] = st
    rec["rounds"] = rounds
    rec["inner"] = choice["inner"]
    # selection comparison
    sel, strata, t_idx, n_t, w = nas._setup()
    d0 = sel["d0"]
    n = len(task_sets()["selection"]["chunks"])
    ga = load_chunks("selection", r, r, n)
    order = np.argsort(ga["games"][:, 1], kind="stable")
    gg = ga["games"][order]
    if not np.array_equal(gg[:, 1], np.arange(len(d0))):
        raise SystemExit("selection games incomplete")
    G = {"reached": gg[:, 2].astype(bool), "clicks": gg[:, 4].astype(np.int64), "states": states_of(ga),
         "game_seconds": ga["game_seconds"], "latency": ga["latency"], "policy_steps": gg[:, 6]}
    B, D = fa.load_agent("B", sel), fa.load_d(sel)
    mG = fa.game_metrics(G["reached"], d0, G["clicks"])
    mB = fa.game_metrics(B["reached"], d0, B["clicks"])
    mD = [fa.game_metrics(D["reached"][s], d0, D["clicks"][s]) for s in ns.SEEDS]
    agents = {"G": [mG], "B": [mB], "D": mD}
    rec["agents"] = {}
    for a_, ms in agents.items():
        rec["agents"][a_] = {}
        for k in ("success", "spl", "optimal0", "optimal1", "heavy"):
            point, reps, per = fa.strata_mean(nas._per_task([m[k] for m in ms]), strata, t_idx, n_t, w)
            rec["agents"][a_][k] = {"point": point, "ci95": fa.ci(reps), "by_stratum": per}
    rec["differences"] = {}
    sums_ok = {}
    for k in ("success", "spl", "optimal0", "optimal1", "heavy"):
        gb = nas._diff([mG[k]], [mB[k]], strata, t_idx, n_t, w)
        dg = nas._diff([m[k] for m in mD], [mG[k]], strata, t_idx, n_t, w)
        db = nas._diff([m[k] for m in mD], [mB[k]], strata, t_idx, n_t, w)
        rec["differences"].setdefault("G-B", {})[k] = gb
        rec["differences"].setdefault("D-G", {})[k] = dg
        rec["differences"].setdefault("D-B", {})[k] = db
        for s in ns.SEEDS:
            rec["differences"].setdefault(f"D{s}-G", {})[k] = nas._diff([mD[s][k]], [mG[k]], strata, t_idx, n_t, w)
        sums_ok[k] = {"point": abs(dg["point"] + gb["point"] - db["point"]) < 1e-12,
                      "reps_max_abs": float(np.abs(dg["_reps"] + gb["_reps"] - db["_reps"]).max())}
    rec["sum_check"] = sums_ok
    # wins, curve, decomposition
    exG, exB = (G["clicks"] - d0).astype(float), (B["clicks"] - d0).astype(float)
    rec["wins"] = {"G": nas.extra_stats(exG[G["reached"]]), "B": nas.extra_stats(exB[B["reached"]]),
                   "D": nas.extra_stats(np.concatenate([(D["clicks"][s] - d0)[D["reached"][s]] for s in ns.SEEDS]))}
    rec["pairs"] = {"G-B": fa.win_split(G["reached"], B["reached"], G["clicks"], B["clicks"]),
                    "D-G": fa.win_split(np.concatenate([D["reached"][s] for s in ns.SEEDS]), np.tile(G["reached"], 3),
                                        np.concatenate([D["clicks"][s] for s in ns.SEEDS]), np.tile(G["clicks"], 3))}
    rec["only_wins_extra"] = {"G_vs_B": nas.extra_stats(exG[G["reached"] & ~B["reached"]]),
                              "B_vs_G": nas.extra_stats(exB[B["reached"] & ~G["reached"]])}
    curve = {}
    for k in nas.CURVE_K:
        cg = nas.within(G["reached"], d0, G["clicks"], k)
        cb = nas.within(B["reached"], d0, B["clicks"], k)
        cd = [nas.within(D["reached"][s], d0, D["clicks"][s], k) for s in ns.SEEDS]
        curve["any" if k is None else str(k)] = {
            "G": fa.strata_mean(cg, strata, t_idx, n_t, None)[0], "B": fa.strata_mean(cb, strata, t_idx, n_t, None)[0],
            "D": fa.strata_mean(nas._per_task(cd), strata, t_idx, n_t, None)[0],
            "G-B": nas._diff([cg], [cb], strata, t_idx, n_t, w), "D-G": nas._diff(cd, [cg], strata, t_idx, n_t, w)}
    rec["curve"] = curve
    parts = nas.spl_parts(mG["spl"], mB["spl"], G["reached"], B["reached"])
    rec["spl_decomposition_G-B"] = {}
    for n_ in ("common", "only_a", "only_b", "total"):
        point, reps, per = fa.strata_mean(parts[n_], strata, t_idx, n_t, w)
        rec["spl_decomposition_G-B"][n_] = {"point": point, "ci95": fa.ci(reps), "by_stratum": per}
    # first loss of G and B (20A definition)
    fl = {}
    for name, st, games in (("G", G["states"], 3200), ("B", B["states"], 3200)):
        f_ = fa.first_loss(st, d0)
        cls = np.array([v[2] for v in f_["losses"].values()])
        dd = np.array([v[1] for v in f_["losses"].values()])
        cc = np.array([v[0] for v in f_["losses"].values()])
        risk = nas.at_risk_layers(st, d0)
        tab = {}
        for L, m in nas._layer_first(dd, cc).items():
            tab[L] = {"losses": int(m.sum()), "at_risk_games": risk[L],
                      "wrong_choice": int((m & (cls == "wrong_choice")).sum()),
                      "other_h1_ranks": int((m & np.isin(cls, ["outside_proposals_agreement",
                                                               "outside_proposals_disagreement"])).sum()),
                      "outside_h1": int((m & (cls == "outside_h1")).sum()),
                      "no_valid_optimum": int((m & (cls == "no_valid_optimum")).sum()),
                      "by_class": {c_: int((m & (cls == c_)).sum()) for c_ in fa.ERROR_CLASSES}}
        fl[name] = {"games": games, "losses": len(f_["losses"]), "never_lost": games - len(f_["losses"]), "tables": tab,
                    "lost_games": sorted(k % 1_000_000 for k in f_["losses"])}
    lostG, lostB = np.zeros(3200, bool), np.zeros(3200, bool)
    lostG[fl["G"].pop("lost_games")] = True
    lostB[fl["B"].pop("lost_games")] = True
    both = lostG & lostB
    ws = fa.win_split(G["reached"][both], B["reached"][both], G["clicks"][both], B["clicks"][both])
    rec["first_loss"] = fl
    rec["both_deviated"] = {"tasks": int(both.sum()), "G_success": float(G["reached"][both].mean()),
                            "B_success": float(B["reached"][both].mean()), **ws,
                            "only_G_lost_optimum": int((lostG & ~lostB).sum()),
                            "only_B_lost_optimum": int((~lostG & lostB).sum())}
    # timing
    rec["timing"] = {"game_seconds_mean": float(G["game_seconds"].mean()),
                     "game_seconds_p95": float(np.percentile(G["game_seconds"], 95)),
                     "latency_ms_mean": float(G["latency"].mean() * 1e3),
                     "latency_ms_p95": float(np.percentile(G["latency"], 95) * 1e3),
                     "policy_steps": int(G["policy_steps"].sum()),
                     "a1_share": float(G["states"]["action"][~G["states"]["agree"]].mean())}
    rec["seconds"] = round(time.perf_counter() - started, 1)
    _write("results.json", rec)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "appendix", "register", "speed", "rollout", "train", "inner",
                                          "select", "selection", "report"))
    parser.add_argument("--round", type=int, choices=ROUNDS)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    a = parser.parse_args(argv)
    if a.stage in ("rollout", "train", "inner") and a.round is None:
        parser.error("--round is required")
    {"check": stage_check, "appendix": stage_appendix, "register": stage_register,
     "speed": lambda: stage_speed(a.workers), "rollout": lambda: stage_rollout(a.round, a.workers),
     "train": lambda: stage_train(a.round), "inner": lambda: stage_inner(a.round, a.workers),
     "select": stage_select, "selection": lambda: stage_selection(a.workers), "report": stage_report}[a.stage]()


if __name__ == "__main__":
    sys.exit(main())
