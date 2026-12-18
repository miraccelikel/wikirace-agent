"""R1 pools H7 and H8 on the recorded selection states, against the R0 pools of session 12 (P3, session 18A).

CPU only; no training, no new games, no PPO inference. Measurement on the selection set (development finding).

- audit     read-only checks of the session 17 records (the fixed nav_n4_plus_decision checks, no rescoring); the
            17 file hashes before and after are recorded. Any broken check stops the session before selection data.
- register  the measurement plan, fixed before the first selection result (settings.json).
- run       every recorded state of the three PPO-Full seeds (route_audit_v1) is rebuilt from the saved actions as in
            session 12; at each state all valid links (visited prefix removed) are scored by the frozen N4, H7 and H8
            (features exactly as in session 14) and the top 10 by a stable descending sort form H1, H7 and H8.
            Full optimal-route reachability of H7 and H8 is searched on each pool's own branches (nav_r0_pools.
            reachable: memo per full path, never per page; 20,000 expansions; over budget = unresolved).
- report    rows matched by key (seed, game, clicks) to the session 12 rows (R0 pools H1-H6 reused), coverage tables
            with session 12's denominators, reachability, paired differences with one shared target bootstrap.

    python -m nav_r1_pools audit
    python -m nav_r1_pools register
    python -m nav_r1_pools run
    python -m nav_r1_pools report
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import nav_h7_h8 as h14
from nav_r0_pools import EXPANSION_BUDGET, pool_metrics, reachable, sha256, stable_order, working_set_mb, write_json

OUT = "18A"
K = 10
R0_SAME_BUDGET = ("H1", "H4", "H5", "H6")
R0_REFERENCE = ("H2", "H3")
R1 = ("H7", "H8")
MODEL_OF = {"H7": "h7", "H8": "h8"}
PAIRS = (("H7", "H1"), ("H8", "H1"), ("H7", "H6"), ("H8", "H6"), ("H8", "H7"))
CHUNK_TARGETS = 50
WORKERS = 2
BOOTSTRAP = {"reps": 2000, "seed": 0, "unit": "selection target with its 4 tasks"}
EXPECTED_12 = {"starts": 3200, "optimal_prefix": 19525, "visits": 274217, "without_optimal": 15675,
               "eligible_visits": 258542, "reach": {"H1": 2137, "H5": 2286, "H6": 2296}}
ROW_FIELDS = ("seed", "game", "clicks", "remaining", "on_path", "links", "optimal") + tuple(
    f"{p}_{m}" for p in ("H1", *R1) for m in ("any", "covered", "rank"))
TIME_FIELDS = ("links", "t_build", "t_n4", "t_tv", "t_context", "t_h7", "t_h8", "t_sort")
REACH_FIELDS = ("game", "target", "distance") + tuple(f"{p}_{m}" for p in R1 for m in ("reach", "expanded", "ms"))
WORLD: dict = {}


def nav_dir() -> Path:
    return h14.out_dir().parents[1]


def out_dir() -> Path:
    return h14.out_dir().parent / OUT


def dir12() -> Path:
    return h14.out_dir().parent / "12"


def dir17() -> Path:
    return h14.out_dir().parent / "17"


# ---------------------------------------------------------------- pure helpers

def assemble(x_n4: np.ndarray, tv: np.ndarray, context: np.ndarray) -> np.ndarray:
    """14's feature row order (10 N4 + t -> v + 8 context) in float32, as stored in session 14; NaN rows kept."""
    return np.column_stack([x_n4, tv, context]).astype(np.float32)


def top_pool(scores: np.ndarray, links: np.ndarray, k: int = K) -> np.ndarray:
    return stable_order(scores, links)[:k]


def shared_draws(n_targets: int, reps: int = BOOTSTRAP["reps"], seed: int = BOOTSTRAP["seed"]) -> np.ndarray:
    """One reps x n_targets index matrix used by every paired comparison."""
    return np.random.default_rng(seed).integers(0, n_targets, size=(reps, n_targets))


def paired(a: np.ndarray, b: np.ndarray, target_index: np.ndarray, n_targets: int, draws: np.ndarray) -> dict:
    """Paired reachability difference a - b over tasks resolved in both (1 reachable, 0 not, -1 unresolved)."""
    both = (a >= 0) & (b >= 0)
    diff_t = np.bincount(target_index[both], weights=(a[both] - b[both]), minlength=n_targets)
    totals = diff_t[draws].sum(axis=1)
    lo, hi = np.percentile(totals, [2.5, 97.5])
    n = int(both.sum())
    return {"tasks_compared": n, "unresolved_excluded": int((~both).sum()),
            "difference_tasks": int(round(diff_t.sum())), "difference_points": float(diff_t.sum() / n * 100),
            "ci95_tasks": [float(lo), float(hi)], "ci95_points": [float(lo / n * 100), float(hi / n * 100)],
            "only_first": int((both & (a == 1) & (b == 0)).sum()),
            "only_second": int((both & (a == 0) & (b == 1)).sum()),
            "targets_better": int((diff_t > 0).sum()), "targets_equal": int((diff_t == 0).sum()),
            "targets_worse": int((diff_t < 0).sum())}


def coverage(rows: dict, mask: np.ndarray, pools) -> dict:
    """Session 12's coverage (nav_r0_pools_report.coverage) for any list of pools: states without an optimal valid
    link leave the denominator and are counted apart; short lists (<= 10 links) are counted apart."""
    from nav_r0_pools_report import BUCKETS, rank_bucket

    has_opt = mask & (rows["optimal"] > 0)
    out = {"states": int(mask.sum()), "without_optimal_link": int((mask & (rows["optimal"] == 0)).sum()),
           "short_lists": int((has_opt & (rows["links"] <= 10)).sum())}
    long = has_opt & (rows["links"] > 10)
    for p in pools:
        buckets = {b: 0 for b in BUCKETS}
        for r in rows[f"{p}_rank"][has_opt].astype(int).tolist():
            buckets[rank_bucket(r)] += 1
        out[p] = {"any": float(rows[f"{p}_any"][has_opt].mean()) if has_opt.any() else None,
                  "any_count": int(rows[f"{p}_any"][has_opt].sum()),
                  "any_long_lists": float(rows[f"{p}_any"][long].mean()) if long.any() else None,
                  "covered": float(np.nanmean(rows[f"{p}_covered"][has_opt])) if has_opt.any() else None,
                  "first_rank": buckets}
    return out


def selection_order(pools, reach: dict, cov23: dict, latency: dict) -> list:
    """Preregistration section 8: reachable tasks, then (only on an exact tie) d2/d3 coverage, then lower latency."""
    return sorted(pools, key=lambda p: (-reach[p], -cov23[p], latency[p]))


# ---------------------------------------------------------------- audit and register

def stage_audit() -> dict:
    import nav_n4_plus_decision as dec

    files = ("verify.json", "decision.json", "models.json")
    before = {f: sha256(dir17() / f) for f in files}
    started = time.perf_counter()
    summary, errors = dec.audit_existing(dir17())
    after = {f: sha256(dir17() / f) for f in files}
    if before != after:
        errors.append("17 files changed during the audit")
    if errors:
        dec.fail(errors)
    record = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "read_only": True, "rescored": False,
              "code_sha256": sha256(Path(dec.__file__).resolve()), "hashes_before": before, "hashes_after": after,
              "unchanged": before == after, **summary, "seconds": round(time.perf_counter() - started, 1)}
    out_dir().mkdir(parents=True, exist_ok=True)
    write_json(out_dir() / "audit_17.json", json.loads(json.dumps(record, default=float)))
    print(json.dumps({"ok": True, "status_n4_plus": summary["status_n4_plus"], "unchanged": before == after}),
          flush=True)
    return record


def plan() -> dict:
    models = json.loads((dir17() / "models.json").read_text(encoding="utf-8"))
    return {"scope": "selection set only: 800 targets x 4 start distances (2, 3, 4, 5+) = 3,200 tasks; the recorded "
                     "states of the three PPO-Full seeds (route_audit_v1), rebuilt from the saved actions",
            "models": {m: models["models"][m] for m in ("n4", "h7", "h8")},
            "pools": {"H1": "N4 top 10 (R0)", "H4": "Bilge top 10 (R0)", "H5": "N4 / Bilge round robin, 10 (R0)",
                      "H6": "N4 / Bilge / TF-IDF round robin, 10 (R0, chosen in 12)",
                      "H2": "N4 top 20 (R0 reference)", "H3": "N4 top 50 (R0 reference)",
                      "H7": "H7 top 10 (R1)", "H8": "H8 top 10 (R1)"},
            "r0_source": "12 chunks (rows and reach), matched by (seed, game, clicks); H1 recomputed and compared",
            "candidates": "all valid links of the current page minus the visited prefix; every step; a page at "
                          "distance one finishes automatically (no row)",
            "ranking": "stable descending score, ties keep the graph link order; top 10",
            "features": "14's: N4's 10 (FeatureBuilder C, step = clicks so far), t_to_v_intro (target's own intro, "
                        "t -> v), 8 context columns of the edge u -> v (14/edge_context.npy); float32; NaN kept",
            "coverage": {"metrics": ["any optimal in the pool", "share of optimal valid links covered",
                                     "rank of the first optimal link"],
                         "denominator": "states with at least one optimal valid link (session 12 rule); states "
                                        "without one counted apart", "scopes": ["start", "optimal_prefix",
                                                                                 "all_visits"],
                         "layers": "remaining distance 2 and 3 apart; short lists (<= 10 valid links) apart",
                         "weights": "states equal (as in 12)"},
            "reachability": {"rule": "nav_r0_pools.reachable on each pool's own branches, memo per full path",
                             "expansion_budget": EXPANSION_BUDGET, "unresolved": "kept apart, never unreachable",
                             "h2_h3": "from 12 (v1 route limits)"},
            "pairs": [f"{a}-{b}" for a, b in PAIRS], "bootstrap": BOOTSTRAP | {
                "draws": "one index matrix over the 800 sorted targets, shared by every pair"},
            "selection_rule": "same 10-candidate budget: reachable tasks, then (exact tie only) mean of all-visit "
                              "coverage at remaining 2 and 3, then lower latency; R1 winner between H7 and H8",
            "latency": "per recorded unique state in this run: N4 feature build, N4 / H7 / H8 predict, t -> v, "
                       "context lookup, sorting; R0 latencies of 12 are a separate earlier run",
            "not_applied": "N4+ transition test (+2 points, +64 tasks, 1,228 / 3,200) and greedy N4+ games: no N4+",
            "expected_12": EXPECTED_12, "workers": WORKERS, "chunk_targets": CHUNK_TARGETS}


def stage_register() -> None:
    audit = json.loads((out_dir() / "audit_17.json").read_text(encoding="utf-8"))
    if not audit.get("ok"):
        raise SystemExit("audit not passed")
    path = out_dir() / "settings.json"
    record = {"plan": plan(), "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
              "code_sha256": sha256(Path(__file__).resolve()), "audit_sha256": sha256(out_dir() / "audit_17.json")}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["plan"] != json.loads(json.dumps(record["plan"])):
            raise SystemExit("settings.json differs: the plan is frozen")
        print("plan already registered and unchanged", flush=True)
        return
    write_json(path, record)
    print(f"registered {path} ({sha256(path)[:16]})", flush=True)


AUDITED_17 = ("verify.json", "decision.json", "models.json")


def check_audit(settings_path: Path, audit_path: Path, d17: Path) -> list[str]:
    """Errors of the 17 audit chain (session 18B): the audit file is the one registered in settings.json, passed,
    was read-only and left the three 17 files unchanged, and those files still have the audited hashes. Nothing is
    written; a new audit is never accepted in place of the registered one."""
    errors = []
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        registered = settings["audit_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"settings.json missing, unreadable or without audit_sha256: {settings_path} ({e!r})"]
    if not audit_path.exists():
        return [f"audit record missing: {audit_path}"]
    if sha256(audit_path) != registered:
        errors.append(f"audit record changed: sha256 {sha256(audit_path)[:16]} != registered {str(registered)[:16]}")
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    except ValueError as e:
        return [*errors, f"audit record unreadable ({e!r})"]
    if not isinstance(audit, dict):
        return [*errors, "audit record is not an object"]
    errors += [f"audit field {k} is not true" for k in ("ok", "read_only", "unchanged") if audit.get(k) is not True]
    before, after = audit.get("hashes_before"), audit.get("hashes_after")
    if not isinstance(before, dict) or not isinstance(after, dict) or set(before) != set(AUDITED_17) \
            or set(after) != set(AUDITED_17):
        return [*errors, "audit hashes before / after missing or incomplete"]
    if before != after:
        errors.append("audit hashes before and after differ")
    for name in AUDITED_17:
        file = d17 / name
        if not file.exists():
            errors.append(f"17 file missing: {name}")
        elif sha256(file) != after[name]:
            errors.append(f"17 file changed since the audit: {name}")
    return errors


def _check_plan() -> None:
    path = out_dir() / "settings.json"
    if not path.exists() or json.loads(path.read_text(encoding="utf-8"))["plan"] != json.loads(json.dumps(plan())):
        raise SystemExit("plan not registered or changed")
    errors = check_audit(path, out_dir() / "audit_17.json", dir17())
    if errors:
        print("18A AUDIT CHECK FAILED; no selection record or R2 data is opened:\n  " + "\n  ".join(errors),
              file=sys.stderr, flush=True)
        raise SystemExit(2)


# ---------------------------------------------------------------- run (selection data)

def init() -> None:
    import lightgbm as lgb

    from nav_pre_rl import _WORLD
    from nav_r0_pools import COL
    from nav_route_audit import OUT as AUDIT
    from nav_route_audit import originals
    from nav_route_limits import init_limits

    init_limits()  # N4 ranker, Bilge texts, TF-IDF ranker, selection pairs (load_development_set("selection"))
    WORLD.update(_WORLD)
    WORLD["runs"] = [g for _p, g, _d in originals()]
    with np.load(nav_dir() / AUDIT / "replay.npz") as f:
        rec = f["records"]
    key = rec[:, COL["seed"]].astype(np.int64) * 10_000 + rec[:, COL["game"]].astype(np.int64)
    order = np.argsort(key, kind="stable")
    WORLD["rows"] = rec[order], np.searchsorted(key[order], np.arange(3 * 10_000 + 1, dtype=np.int64))
    WORLD["col"] = COL
    with np.load(h14.out_dir().parent / "10" / "intro_links.npz") as z:
        WORLD["intro"] = (z["indptr"], z["indices"])
    WORLD["edges"] = np.load(h14.out_dir() / "edge_context.npy", mmap_mode="r")
    WORLD["boosters"] = {p: lgb.Booster(model_file=str(h14.out_dir() / "models" / f"{m}.txt"))
                         for p, m in MODEL_OF.items()}


def evaluate_target(group: list[int]):
    from nav_rankers import scores_from

    graph, pairs, ranking, bilge = WORLD["graph"], WORLD["pairs"], WORLD["ranking"], WORLD["bilge"]
    col, boosters = WORLD["col"], WORLD["boosters"]
    target = int(pairs.targets[group[0]])
    dist = graph.distances_to(target)
    cache: dict = {}
    state_ids: dict = {}
    state_rows: list = []
    n7 = len(h14.MODELS["h7"])

    def ranked(path: tuple, timed: bool = False):
        if path not in cache:
            cur, step = path[-1], len(path) - 1
            links, edges = h14.candidate_rows(graph, path)
            times = [0.0] * 7
            if links.size:
                t0 = time.perf_counter()
                x_n4 = ranking.builder.build(cur, links, target, step, "title")
                t1 = time.perf_counter()
                s_n4 = scores_from(ranking.model, x_n4, ranking.objective)
                t2 = time.perf_counter()
                tv = h14.t_to_v(*WORLD["intro"], target, links)
                t3 = time.perf_counter()
                ctx = np.asarray(WORLD["edges"][edges])
                t4 = time.perf_counter()
                x = assemble(x_n4, tv, ctx)
                s7 = boosters["H7"].predict(x[:, :n7], num_threads=1)
                t5 = time.perf_counter()
                s8 = boosters["H8"].predict(x, num_threads=1)
                t6 = time.perf_counter()
                pools = {"H1": top_pool(s_n4, links), "H7": top_pool(s7, links), "H8": top_pool(s8, links)}
                order_n4 = stable_order(s_n4, links)
                t7 = time.perf_counter()
                times = [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6]
            else:
                pools = {p: links for p in ("H1", *R1)}
                order_n4 = links
            cache[path] = links, order_n4, pools, times
        if timed and path not in state_ids:
            links, _o, _p, times = cache[path]
            state_ids[path] = len(state_rows)
            state_rows.append((len(links), *times))
        return cache[path]

    rows = []
    for game in group:
        start = int(pairs.starts[game])
        for seed in range(3):
            rec, bounds = WORLD["rows"]
            saved = rec[bounds[seed * 10_000 + game]:bounds[seed * 10_000 + game + 1]]
            path = (start,)
            for row in saved:
                cur, step = path[-1], len(path) - 1
                links, nodes, pools, _t = ranked(path, timed=True)
                ok = dist[nodes] == dist[cur] - 1
                rank = int(np.argmax(ok)) + 1 if ok.any() else 0
                a1 = int(np.argmax(bilge.title_scores(nodes[:K], target, cur, step)))
                expect = (step, dist[cur], ok[0], ok[a1], 0 < rank <= K, rank, a1)
                got = tuple(row[col[c]] for c in ("clicks", "remaining", "a0_ok", "a1_ok", "pool_ok",
                                                  "n4_best_rank", "a1_rank"))
                if not np.allclose(np.asarray(expect, dtype=float), np.asarray(got, dtype=float)):
                    raise ValueError(f"Rebuild mismatch: seed {seed}, game {game}, step {step}")
                n_opt = int(ok.sum())
                metrics = [m for p in ("H1", *R1) for m in pool_metrics(pools[p], dist, dist[cur], n_opt)]
                rows.append((seed, game, step, dist[cur], row[col["on_path"]], len(links), n_opt, *metrics))
                path = (*path, int(nodes[a1 if row[col["action"]] else 0]))
            games = WORLD["runs"][seed]
            if (dist[path[-1]] != 1 or len(saved) + 1 != games[game, 3]) if games[game, 1] else \
                    (len(saved) != 100 or games[game, 3] != 100):
                raise ValueError(f"Outcome mismatch: seed {seed}, game {game}")
    reach = []
    for game in group:
        start = int(pairs.starts[game])
        out = [game, target, int(dist[start])]
        for p in R1:
            t0 = time.perf_counter()
            r, e = reachable(start, dist, lambda path, p=p: ranked(path)[2][p])
            out += [r, e, round((time.perf_counter() - t0) * 1000)]
        reach.append(out)
    return rows, state_rows, reach, working_set_mb()


def inputs() -> dict:
    from nav_rankers import ranker_dir
    from nav_route_audit import OUT as AUDIT

    return {"replay_sha256": sha256(nav_dir() / AUDIT / "replay.npz"),
            "n4_sha256": sha256(ranker_dir("rankers_v1") / "C_lambdarank.txt"),
            "h7_sha256": sha256(h14.out_dir() / "models" / "h7.txt"),
            "h8_sha256": sha256(h14.out_dir() / "models" / "h8.txt"),
            "edge_context_sha256": sha256(h14.out_dir() / "edge_context.npy"),
            "intro_links_sha256": sha256(h14.out_dir().parent / "10" / "intro_links.npz"),
            "settings_sha256": sha256(out_dir() / "settings.json"),
            "code_sha256": {p.name: sha256(p) for p in (Path(__file__).resolve(), Path(h14.__file__).resolve())},
            "expansion_budget": EXPANSION_BUDGET}


def stage_run(workers: int = WORKERS) -> None:
    from nav_sets import load_development_set

    _check_plan()
    pairs = load_development_set("selection")
    targets = np.unique(pairs.targets)
    groups = [np.flatnonzero(pairs.targets == t).tolist() for t in targets]
    out = out_dir()
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    ins = inputs()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else \
        {"inputs": ins, "chunks": [], "memory_mb": None}
    if manifest["inputs"] != ins:
        raise ValueError("Inputs or code changed since the completed chunks; refusing to mix versions")
    for entry in manifest["chunks"]:
        if sha256(out / "chunks" / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {entry['file']}")
    executor = ProcessPoolExecutor(max_workers=workers, initializer=init)
    peak = 0.0
    started = time.perf_counter()
    for c in range(len(manifest["chunks"]), (len(groups) + CHUNK_TARGETS - 1) // CHUNK_TARGETS):
        t0 = time.perf_counter()
        rows, states, reach = [], [], []
        for r, s, h, memory in executor.map(evaluate_target, groups[c * CHUNK_TARGETS:(c + 1) * CHUNK_TARGETS]):
            rows += r
            states += s
            reach += h
            peak = max(peak, memory[1])
        name = f"chunk_{c:02d}.npz"
        tmp = out / "chunks" / f"chunk_{c:02d}.tmp.npz"
        np.savez_compressed(tmp, rows=np.asarray(rows, dtype=np.float64), states=np.asarray(states),
                            reach=np.asarray(reach, dtype=np.int64))
        os.replace(tmp, out / "chunks" / name)
        manifest["chunks"].append({"file": name, "sha256": sha256(out / "chunks" / name),
                                   "targets": len(groups[c * CHUNK_TARGETS:(c + 1) * CHUNK_TARGETS]),
                                   "seconds": round(time.perf_counter() - t0, 1)})
        manifest["memory_mb"] = {"workers": workers, "peak_worker_working_set": round(peak)}
        write_json(manifest_path, manifest)
        print(f"Chunk {c}: {len(rows)} rows, {len(states)} states, {time.perf_counter() - t0:.0f} s "
              f"({time.perf_counter() - started:.0f} s), worker peak {peak:.0f} MB", flush=True)
    executor.shutdown()
    print("All chunks done", flush=True)


# ---------------------------------------------------------------- report

def _load_chunks(folder: Path) -> tuple[dict, dict]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    parts = []
    for entry in manifest["chunks"]:
        file = folder / "chunks" / entry["file"]
        if sha256(file) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {file}")
        with np.load(file) as f:
            parts.append({k: f[k] for k in f.files})
    if sum(e["targets"] for e in manifest["chunks"]) != 800:
        raise ValueError(f"Measurement incomplete: {folder}")
    return manifest, {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def stage_report() -> None:
    from nav_r0_pools import REACH_FIELDS as REACH12
    from nav_r0_pools import ROW_FIELDS as ROWS12
    from nav_r0_pools import STATE_FIELDS as STATES12
    from nav_r0_pools_report import NEEDS, POOLS
    from nav_sets import load_development_set

    _check_plan()
    started = time.perf_counter()
    path = out_dir() / "pools.json"
    if path.exists():
        raise FileExistsError(path)
    m12, c12 = _load_chunks(dir12())
    m18, c18 = _load_chunks(out_dir())
    p12 = json.loads((dir12() / "pools.json").read_text(encoding="utf-8"))
    pairs = load_development_set("selection")
    r12 = {n: c12["rows"][:, i] for i, n in enumerate(ROWS12)}
    r18 = {n: c18["rows"][:, i] for i, n in enumerate(ROW_FIELDS)}
    # match rows by key, never by position
    k12 = (r12["seed"] * 10_000 + r12["game"]) * 1_000 + r12["clicks"]
    k18 = (r18["seed"] * 10_000 + r18["game"]) * 1_000 + r18["clicks"]
    o12, o18 = np.argsort(k12, kind="stable"), np.argsort(k18, kind="stable")
    if len(np.unique(k12)) != len(k12) or not np.array_equal(k12[o12], k18[o18]):
        raise ValueError("Row keys of 12 and 18A differ")
    r12 = {k: v[o12] for k, v in r12.items()}
    r18 = {k: v[o18] for k, v in r18.items()}
    match = {f: bool(np.array_equal(r12[f], r18[f])) for f in ("remaining", "on_path", "links", "optimal")}
    match.update({f"H1_{m}": bool(np.array_equal(r12[f"H1_{m}"], r18[f"H1_{m}"], equal_nan=True))
                  for m in ("any", "covered", "rank")})
    if not all(match.values()):
        raise ValueError(f"Rows of 12 and 18A disagree: {match}")
    rows = dict(r12) | {f"{p}_{m}": r18[f"{p}_{m}"] for p in R1 for m in ("any", "covered", "rank")}
    has_opt = rows["optimal"] > 0
    consistency = {"starts": int(((rows["clicks"] == 0) & (rows["seed"] == 0)).sum()),
                   "optimal_prefix": int((rows["on_path"] == 1).sum()), "visits": int(len(k12)),
                   "without_optimal": int((~has_opt).sum()), "eligible_visits": int(has_opt.sum())}
    if {k: v for k, v in EXPECTED_12.items() if k != "reach"} != consistency:
        raise ValueError(f"Denominators differ from 12: {consistency}")
    scopes = {"start": (rows["clicks"] == 0) & (rows["seed"] == 0), "optimal_prefix": rows["on_path"] == 1,
              "all_visits": np.ones(len(k12), bool)}
    pools_all = (*POOLS, *R1)
    tables = {s: {"all": coverage(rows, m, pools_all),
                  **{f"remaining_{d}": coverage(rows, m & (rows["remaining"] == d), pools_all) for d in (2, 3)}}
              for s, m in scopes.items()}
    # latency: this run (R1 and N4) and the earlier session 12 run (R0), never presented as one
    s18 = {n: c18["states"][:, i] for i, n in enumerate(TIME_FIELDS)}
    base = s18["t_build"] + s18["t_tv"]
    lat = {"N4 (build + predict)": s18["t_build"] + s18["t_n4"],
           "H7": base + s18["t_h7"] + s18["t_sort"], "H8": base + s18["t_context"] + s18["t_h8"] + s18["t_sort"]}
    latency = {p: {"mean_ms": float(v.mean() * 1000), "p50_ms": float(np.percentile(v, 50) * 1000),
                   "p95_ms": float(np.percentile(v, 95) * 1000)} for p, v in lat.items()}
    latency_parts = {n: {"mean_ms": float(s18[n].mean() * 1000), "p95_ms": float(np.percentile(s18[n], 95) * 1000)}
                     for n in TIME_FIELDS[1:]}
    s12 = {n: c12["states"][:, i] for i, n in enumerate(STATES12)}
    latency_12 = {p: {"mean_ms": float(sum(s12[n] for n in NEEDS[p]).mean() * 1000)} for p in R0_SAME_BUDGET}
    # reachability
    reach12 = {n: c12["reach"][:, i] for i, n in enumerate(REACH12)}
    reach18 = {n: c18["reach"][:, i] for i, n in enumerate(REACH_FIELDS)}
    o12, o18 = np.argsort(reach12["game"]), np.argsort(reach18["game"])
    reach12 = {k: v[o12] for k, v in reach12.items()}
    reach18 = {k: v[o18] for k, v in reach18.items()}
    n_tasks = len(pairs.starts)
    for r in (reach12, reach18):
        if not np.array_equal(r["game"], np.arange(n_tasks)):
            raise ValueError("Missing reachability tasks")
    if not (np.array_equal(reach12["target"], reach18["target"]) and np.array_equal(reach12["target"], pairs.targets)
            and np.array_equal(reach18["distance"], pairs.distances)):
        raise ValueError("Reachability keys differ")
    result = {p: reach12[f"{p}_reach"] for p in R0_SAME_BUDGET} | {p: reach18[f"{p}_reach"] for p in R1}
    for p, want in EXPECTED_12["reach"].items():
        if int((result[p] == 1).sum()) != want:
            raise ValueError(f"12 reachability of {p} differs from the reference")
    strata = np.minimum(pairs.distances, 5)
    reach_table = {}
    for p, r in result.items():
        src = reach18 if p in R1 else reach12
        reach_table[p] = {"reachable": int((r == 1).sum()), "unreachable": int((r == 0).sum()),
                          "unresolved": int((r == -1).sum()), "rate": float((r == 1).mean()),
                          "by_start_distance": {str(d): {"reachable": int(((r == 1) & (strata == d)).sum()),
                                                         "tasks": int((strata == d).sum())} for d in (2, 3, 4, 5)},
                          "median_expanded": float(np.median(src[f"{p}_expanded"])),
                          "p95_expanded": float(np.percentile(src[f"{p}_expanded"], 95)),
                          "max_expanded": int(src[f"{p}_expanded"].max())}
        if p in R1:
            ms = reach18[f"{p}_ms"]
            reach_table[p]["search_ms"] = {"total_s": float(ms.sum() / 1000), "mean": float(ms.mean()),
                                           "p95": float(np.percentile(ms, 95)), "max": int(ms.max())}
    for p in R0_REFERENCE:
        reach_table[p] = {"reachable": p12["reachability"][p]["reachable"], "source": "12 (v1 route limits)",
                          "budget": 20 if p == "H2" else 50}
    targets = np.unique(pairs.targets)
    t_index = np.searchsorted(targets, pairs.targets)
    draws = shared_draws(len(targets))
    paired_all = {f"{a}-{b}": paired(result[a], result[b], t_index, len(targets), draws) for a, b in PAIRS}
    paired_strata = {f"{a}-{b}": {str(d): {k: v for k, v in paired(
        np.where(strata == d, result[a], -1), np.where(strata == d, result[b], -1), t_index, len(targets),
        draws).items() if k in ("tasks_compared", "difference_tasks", "difference_points", "ci95_tasks",
                                 "only_first", "only_second")} for d in (2, 3, 4, 5)} for a, b in PAIRS}
    av = tables["all_visits"]
    cov23 = {p: (av["remaining_2"][p]["any"] + av["remaining_3"][p]["any"]) / 2 for p in (*R0_SAME_BUDGET, *R1)}
    reach_n = {p: reach_table[p]["reachable"] for p in (*R0_SAME_BUDGET, *R1)}
    unresolved_any = {p: reach_table[p]["unresolved"] for p in (*R0_SAME_BUDGET, *R1)}
    r1_order = selection_order(R1, reach_n, cov23, {p: latency[p]["mean_ms"] for p in R1})
    all_order = selection_order((*R0_SAME_BUDGET, *R1), reach_n, cov23,
                                {**{p: latency_12[p]["mean_ms"] for p in R0_SAME_BUDGET},
                                 **{p: latency[p]["mean_ms"] for p in R1}})
    report = {
        "rows": int(len(k12)), "unique_states_18A": int(len(c18["states"])), "tasks": n_tasks,
        "row_match_12": match, "consistency": consistency, "coverage": tables, "cov23_all_visits": cov23,
        "latency_this_run": latency, "latency_parts_this_run": latency_parts,
        "latency_12_separate_run": latency_12, "reachability": reach_table, "paired": paired_all,
        "paired_by_start_distance": paired_strata, "unresolved": unresolved_any,
        "definitive_ranking": not any(unresolved_any.values()),
        "selection_rule": {"r1_order": r1_order, "r1_first": r1_order[0], "all_same_budget_order": all_order,
                           "note": "latency only breaks an exact tie; R0 latencies come from 12's earlier run"},
        "memory_mb": m18["memory_mb"], "run_seconds": sum(e["seconds"] for e in m18["chunks"]),
        "inputs_12": m12["inputs"], "inputs_18A": m18["inputs"], "seconds": round(time.perf_counter() - started, 1)}
    write_json(path, json.loads(json.dumps(report, default=float)))
    print(json.dumps({"consistency": consistency, "reach": reach_n, "unresolved": unresolved_any,
                      "paired": {k: (v["difference_tasks"], v["ci95_tasks"]) for k, v in paired_all.items()},
                      "r1_order": r1_order}, default=float), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("audit", "register", "run", "report"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args(argv)
    out_dir().mkdir(parents=True, exist_ok=True)
    if args.stage == "run":
        stage_run(args.workers)
    else:
        {"audit": stage_audit, "register": stage_register, "report": stage_report}[args.stage]()


if __name__ == "__main__":
    main(sys.argv[1:])
