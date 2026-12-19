"""One-off final test of the frozen PPO-Full policies (protocol v2 decision rule and the v2.1 secondary family).

    python -m nav_ppo_final precheck   # opens no closed data: verifies the frozen identities, writes registration
    python -m nav_ppo_final run        # the only stage that opens sets_v2/test.npz; plays every game once
    python -m nav_ppo_final report     # decision and summaries from the saved records only; plays nothing

Approved by the user after the confirmation passed (docs/2-navigasyon-v1/navigasyon-ppo-teyit.md). The test set
(3,000 test
targets x strata 2/3/4/5+) is opened once, by `run`, after its resolved path and SHA-256 match the registration and
nav/active_sets.json; there is no option for another set, data path or model. Five frozen policies play the same
12,000 tasks with the pilot's deterministic engine (nav_env.NavCore): N4 (always a0), the three PPO-Full models
(nav_ppo._eval_chunk) and the frozen full threshold rule (a1 iff estimate <= tau, tau from pre_rl_v1/threshold.json),
which is needed for the third secondary effect. 60,000 games in all, written in finished chunks with a journal.

Primary decision (protocol v2, section 6): per game the seeds' SPL and success are averaged, N4 is subtracted;
nav_metrics.target_bootstrap (targets resampled with their four strata, 2,000 draws, seed 0, percentile interval)
gives two-sided 95% intervals of the stratum-equal effects. PASSED iff the SPL lower bound > 0 and the success
lower bound >= -0.02. "At least +0.03 SPL" is claimed only if the SPL lower bound exceeds 0.03.

Secondary family (v2.1; tested only if the primary decision passes): E1 far = (d4 + d5+)/2 and E2 H = E1 -
(d2 + d3)/2 of PPO-Full - N4, E3 = stratum-equal PPO-Full - threshold SPL. One-sided H0: E <= 0, target-cluster
bootstrap with B = 10,000 draws (generator seed 1, all three effects on the same draws), p = (1 + #{E* <= 0}) /
(B + 1); Holm at family-wise alpha 0.025: the i-th smallest p (i = 1, 2, 3) is rejected if p <= 0.025 / (4 - i),
stopping at the first non-rejection. Superiority is read only from a positive, rejected effect.
"""
import argparse
import io
import json
import os
import time
from pathlib import Path

import numpy as np

from nav_metrics import MAIN_STRATA, stratum, target_bootstrap, task_id
from nav_ppo_confirm import (
    PPO_MODELS,
    align,
    anonymous_target,
    check_set,
    common_won_by_stratum,
    describe,
    pending_chunks,
    per_game,
    stratum_equal,
    verify_file,
)

VERSION = "ppo_final_v1"
TEST = ("sets_v2", "test.npz")
TEST_SHA256 = "21c2bbafb9b39d860959a65f43e1775397e890bf69a7c3f5c5f55b2c6ec5a556"
THRESHOLD = ("pre_rl_v1", "threshold.json", "837ca78508c0f5fabd65f20476d419c77a9e9b85f7d8aebb9b177fcadb333da3")
POLICIES = ("n4", "ppo_full_seed0", "ppo_full_seed1", "ppo_full_seed2", "threshold")
N_TARGETS = 3000
CHUNK = 50
PRIMARY = {"n_boot": 2000, "seed": 0, "level": 0.95, "spl_lower_above": 0.0, "success_lower_at_least": -0.02,
           "practical": 0.03, "tie_tolerance": 1e-12}
# averaging seeds in floating point can leave ~1e-17 where the exact value is a bound; values within
# tie_tolerance of a bound count as equal to it (so an exact 0 SPL bound fails and an exact -0.02 passes)
SECONDARY = {"n_boot": 10000, "seed": 1, "alpha": 0.025, "effects": ("far", "interaction", "vs_threshold")}
EXTRA_CODE = ("nav_ppo_final.py", "nav_ppo_confirm.py", "nav_pilot.py", "features.py", "information.py",
              "distance.py", "training.py", "datasets.py", "graph.py", "splits.py", "pairs.py", "data/embeddings.py")
GAME_FIELDS = ("reached", "reason", "clicks", "forward_choices", "policy_steps", "model_calls", "a1_first",
               "a1_later", "first_action")
WEIGHTS = {"overall": np.array([0.25, 0.25, 0.25, 0.25]), "far": np.array([0.0, 0.0, 0.5, 0.5]),
           "interaction": np.array([-0.5, -0.5, 0.5, 0.5])}


# --- Pure helpers (tested on synthetic arrays) ----------------------------------------------------------------------
def target_matrix(values: np.ndarray, labels: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """(targets x 4 strata) matrix of per-game values; every target must have exactly one game per stratum."""
    uniq, index = np.unique(targets, return_inverse=True)
    out = np.full((len(uniq), len(MAIN_STRATA)), np.nan)
    for k, s in enumerate(MAIN_STRATA):
        rows = np.flatnonzero(labels == s)
        if len(np.unique(index[rows])) != len(rows) or len(rows) != len(uniq):
            raise ValueError("every target needs exactly one game per stratum")
        out[index[rows], k] = values[rows]
    return out


def cluster_draws(matrices: dict[str, np.ndarray], weights: dict[str, np.ndarray], n_boot: int,
                  seed: int) -> dict[str, np.ndarray]:
    """Bootstrap draws of weighted stratum effects; every draw resamples targets (rows) with replacement and all
    effects share the draws. With one game per target and stratum, a stratum mean of a resample is the
    count-weighted row mean."""
    n = next(iter(matrices.values())).shape[0]
    rng = np.random.default_rng(seed)
    out = {name: np.empty(n_boot) for name in weights}
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        for name, w in weights.items():
            source = matrices[name]
            out[name][b] = float(counts @ source @ w) / n
    return out


def one_sided_p(draws: np.ndarray) -> float:
    """p = (1 + #{E* <= 0}) / (B + 1) for H0: E <= 0."""
    return float((1 + np.sum(draws <= 0)) / (len(draws) + 1))


def holm(p_values: dict[str, float], alpha: float) -> dict[str, dict]:
    """Holm step-down: the i-th smallest p (i = 1..m) is rejected if p <= alpha / (m + 1 - i); stops at the first
    non-rejection (all later hypotheses are kept)."""
    m = len(p_values)
    out, stopped = {}, False
    for i, (name, p) in enumerate(sorted(p_values.items(), key=lambda kv: (kv[1], kv[0])), start=1):
        limit = alpha / (m + 1 - i)
        rejected = (not stopped) and p <= limit
        stopped = stopped or not rejected
        out[name] = {"p": p, "order": i, "limit": limit, "rejected": bool(rejected)}
    return out


def primary_decision(n4: dict, ppo: list[dict], d: np.ndarray, targets: np.ndarray, n_boot: int = PRIMARY["n_boot"],
                     seed: int = PRIMARY["seed"]) -> dict:
    """Seed-averaged per-game differences against N4 and their target-bootstrap intervals."""
    spl_ppo = np.mean([per_game(p["reached"], p["clicks"], d)["spl"] for p in ppo], axis=0)
    succ_ppo = np.mean([np.asarray(p["reached"], float) for p in ppo], axis=0)
    n4_m = per_game(n4["reached"], n4["clicks"], d)
    spl_ci = target_bootstrap(spl_ppo - n4_m["spl"], d, targets, n_boot, seed)
    succ_ci = target_bootstrap(succ_ppo - n4_m["success"], d, targets, n_boot, seed)
    spl_est, spl_lo, spl_hi = spl_ci["overall"]
    succ_est, succ_lo, succ_hi = succ_ci["overall"]
    tol = PRIMARY["tie_tolerance"]
    spl_pass = spl_lo > PRIMARY["spl_lower_above"] + tol
    succ_pass = succ_lo >= PRIMARY["success_lower_at_least"] - tol
    return {"spl": {"estimate": spl_est, "lower": spl_lo, "upper": spl_hi, "passed": bool(spl_pass)},
            "success": {"estimate": succ_est, "lower": succ_lo, "upper": succ_hi, "passed": bool(succ_pass),
                        "estimate_pp": 100 * succ_est, "lower_pp": 100 * succ_lo, "upper_pp": 100 * succ_hi},
            "at_least_003": bool(spl_lo > PRIMARY["practical"] + tol),
            "spl_effects": {k: list(v) for k, v in spl_ci.items()},
            "success_effects": {k: list(v) for k, v in succ_ci.items()},
            "verdict": "passed" if spl_pass and succ_pass else "not_passed"}


def secondary_family(n4: dict, ppo: list[dict], threshold: dict, d: np.ndarray, targets: np.ndarray,
                     n_boot: int = SECONDARY["n_boot"], seed: int = SECONDARY["seed"]) -> dict:
    labels = stratum(d)
    spl_ppo = np.mean([per_game(p["reached"], p["clicks"], d)["spl"] for p in ppo], axis=0)
    vs_n4 = target_matrix(spl_ppo - per_game(n4["reached"], n4["clicks"], d)["spl"], labels, targets)
    vs_thr = target_matrix(spl_ppo - per_game(threshold["reached"], threshold["clicks"], d)["spl"], labels, targets)
    matrices = {"far": vs_n4, "interaction": vs_n4, "vs_threshold": vs_thr}
    weights = {"far": WEIGHTS["far"], "interaction": WEIGHTS["interaction"], "vs_threshold": WEIGHTS["overall"]}
    point = {name: float(matrices[name].mean(axis=0) @ w) for name, w in weights.items()}
    draws = cluster_draws(matrices, weights, n_boot, seed)
    p = {name: one_sided_p(draws[name]) for name in weights}
    tests = holm(p, SECONDARY["alpha"])
    return {name: {"estimate": point[name], **tests[name],
                   "superiority": bool(tests[name]["rejected"] and point[name] > 0)} for name in weights}


# --- Stages ---------------------------------------------------------------------------------------------------------
def out_dir() -> Path:
    from nav_sets import nav_root

    return nav_root() / VERSION


def _src() -> Path:
    return Path(__file__).resolve().parent


def _identities() -> dict:
    from nav_metrics import sha256
    from nav_ppo_confirm import _identities as confirm_identities
    from nav_ppo_confirm import out_dir as confirm_dir
    from nav_sets import nav_root

    nav = nav_root()
    base = confirm_identities()  # models, pilot lock, N4, success guards (no closed data)
    decision = json.loads((confirm_dir() / "decision.json").read_text(encoding="utf-8"))["decision"]
    if decision["verdict"] != "passed":
        raise SystemExit("the confirmation did not pass: the final test stays closed")
    thr_path = nav / THRESHOLD[0] / THRESHOLD[1]
    if sha256(thr_path) != THRESHOLD[2]:
        raise SystemExit("threshold.json changed")
    tau = json.loads(thr_path.read_text(encoding="utf-8"))["tau"]
    active = json.loads((nav / "active_sets.json").read_text(encoding="utf-8"))["active"]["test"]
    if active["file"] != "/".join(TEST) or active["sha256"] != TEST_SHA256:
        raise SystemExit("active_sets.json does not register the expected test set")
    return {"models": base["models"], "pilot_lock_sha256": base["pilot_lock_sha256"],
            "pilot_code_sha256": base["pilot_code_sha256"],
            "extra_code_sha256": {f: sha256(_src() / f) for f in EXTRA_CODE},
            "threshold": {"path": str(thr_path), "sha256": THRESHOLD[2], "tau": tau},
            "confirmation_decision_sha256": sha256(confirm_dir() / "decision.json"),
            "test": {"file": "/".join(TEST), "resolved": str((nav / Path(*TEST)).resolve()), "sha256": TEST_SHA256,
                     "manifest": "nav/active_sets.json"},
            "checkpoint_choice_sha256": base["checkpoint_choice_sha256"]}


def stage_precheck(args) -> None:
    import importlib.metadata as md
    import sys

    from nav_metrics import write_json
    from nav_ppo_confirm import _git

    out = out_dir()
    if any((out / name).exists() for name in ("run.lock", "journal.jsonl", "parts", "results.npz")):
        raise SystemExit("a final-test run already started; the registration is frozen")
    out.mkdir(parents=True, exist_ok=True)
    registration = {
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_head": _git("rev-parse", "HEAD"),
        "git_status_src": _git("status", "--porcelain", "--", "."), **_identities(),
        "approval": "user, 17 December 2026, after the confirmation passed (docs/navigasyon-ppo-teyit.md)",
        "command": "cd src; python -m nav_ppo_final run (then: python -m nav_ppo_final report)",
        "evaluation": "G1, k = 10, budget 100, auto click on a target link; N4 always a0; PPO-Full deterministic "
                      "(argmax) with the 12 frozen features (nav_ppo._eval_chunk); threshold: a1 iff the Phase 4 "
                      "estimate <= tau (nav_env.fixed_policy) at every a0/a1 disagreement",
        "primary": {**PRIMARY, "method": "nav_metrics.target_bootstrap on per-game differences with seeds averaged "
                    "within the game; two-sided percentile interval; PASSED iff SPL lower > 0 and success lower "
                    ">= -0.02 (values within 1e-12 of a bound count as equal to it)"},
        "secondary": {**SECONDARY, "method": "only if the primary passes; E1 far and E2 H of PPO-Full - N4, E3 "
                      "stratum-equal PPO-Full - threshold; targets resampled with their four strata, the three "
                      "effects on the same draws; one-sided p = (1 + #{E* <= 0}) / (B + 1); Holm step-down, "
                      "i-th smallest p rejected if p <= 0.025 / (4 - i)"},
        "output_scope": {"games": len(POLICIES) * N_TARGETS * 4, "policies": POLICIES,
                         "files": ["registration.json", "integrity.json", "journal.jsonl", "parts/*.npz",
                                   "results.npz", "run_manifest.json", "decision.json"],
                         "stored_per_game": ["task id (anonymous)", "target id (anonymous)", "stratum", "d0",
                                             *GAME_FIELDS, "SPL", "optimal", "within one extra click"]},
        "chunk": CHUNK, "workers": args.workers,
        "versions": {p: md.version(p) for p in ("numpy", "torch", "stable_baselines3", "lightgbm", "gymnasium")}
                    | {"python": sys.version.split()[0]},
    }
    write_json(out / "registration.json", registration)
    print(f"Saved: {out / 'registration.json'}")


def _load_test(registration: dict) -> dict:
    """The only place that opens the final test set: resolved path and SHA-256 must equal the registration."""
    from nav_sets import nav_root

    data = verify_file(nav_root() / Path(*TEST), Path(registration["test"]["resolved"]), TEST_SHA256)
    with np.load(io.BytesIO(data)) as z:
        return {k: z[k] for k in ("starts", "targets", "distances", "strata")}


def _world_checks(pairs: dict) -> dict:
    """Distances against BFS; targets in the test split; separation from the development records (allowed files)
    and, through the existing manifest only, from the confirmation set."""
    import datasets
    from nav_ppo import out_dir as pilot_dir
    from nav_sets import load_development_set, nav_root
    from splits import split_targets

    graph, _ = datasets.load_graph("trwiki")
    meta = json.loads((datasets.model_dir("trwiki") / "meta.json").read_text(encoding="utf-8"))
    splits = split_targets(graph.largest_scc(), meta["seed"], tuple(meta["fractions"]))
    starts, targets, d = pairs["starts"], pairs["targets"], pairs["distances"]
    bfs_ok = all(np.array_equal(graph.distances_to(int(t))[starts[targets == t]], d[targets == t])
                 for t in np.unique(targets))
    tset = set(targets.tolist())
    sel = load_development_set("selection")
    pilot = pilot_dir()
    with np.load(pilot / "checkpoint_set.npz") as z:
        ck = set(z["targets"].tolist())
    with np.load(pilot / "train_pool.npz") as z:
        pool = set(z["targets"].tolist())
    between = json.loads((nav_root() / "active_sets.json").read_text(encoding="utf-8"))["overlap_between"]
    out = {"distances_equal_bfs": bool(bfs_ok), "targets_in_test_split": bool(tset <= set(splits["test"].tolist())),
           "targets_in_train": len(tset & set(splits["train"].tolist())),
           "targets_in_validation": len(tset & set(splits["validation"].tolist())),
           "target_overlap_selection": len(tset & set(sel.targets.tolist())),
           "pair_overlap_selection": len(set(zip(starts.tolist(), targets.tolist(), strict=True))
                                         & set(zip(sel.starts.tolist(), sel.targets.tolist(), strict=True))),
           "target_overlap_checkpoint_set": len(tset & ck), "target_overlap_train_pool": len(tset & pool),
           "confirmation_test_overlap_from_manifest": between["confirmation-test"],
           "starts_in_largest_scc": bool(np.isin(starts, graph.largest_scc()).all())}
    ok = (out["distances_equal_bfs"] and out["targets_in_test_split"] and out["starts_in_largest_scc"]
          and not any(out[k] for k in ("targets_in_train", "targets_in_validation", "target_overlap_selection",
                                       "pair_overlap_selection", "target_overlap_checkpoint_set",
                                       "target_overlap_train_pool"))
          and not any(out["confirmation_test_overlap_from_manifest"].values()))
    return {**out, "all_ok": bool(ok)}


def _threshold_chunk(task):
    """The frozen full threshold rule on NavCore; rows in nav_ppo.GAME_COLUMNS layout (no model calls)."""
    from nav_env import NavCore, fixed_policy
    from nav_ppo import REASON_CODES
    from nav_pre_rl import _WORLD

    tau, games, starts, targets = task
    rule = fixed_policy("threshold", tau)
    core = NavCore(_WORLD["graph"], _WORLD["ranking"], _WORLD["bilge"], _WORLD["phase4"])
    rows = []
    for g, s, t in zip(games, starts, targets, strict=True):
        a1_first = a1_later = 0
        first = -1
        point = core.reset(s, t)
        while point is not None:
            action = rule(point)
            if point.clicks == 0:
                first = action
            a1_first += action == 1 and point.clicks == 0
            a1_later += action == 1 and point.clicks > 0
            point = core.step(action)
        rows.append([g, int(core.reached), REASON_CODES[core.reason], core.clicks, core.forward_choices,
                     core.policy_steps, 0, a1_first, a1_later, first])
    return rows, []


def stage_run(args) -> None:
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    from nav_metrics import sha256, write_json
    from nav_ppo import GAME_COLUMNS, _eval_chunk, _eval_init
    from nav_ppo_confirm import _journal, _read_journal, _save_part

    out = out_dir()
    reg_path = out / "registration.json"
    if not reg_path.exists():
        raise SystemExit("run precheck first")
    if (out / "results.npz").exists():
        raise SystemExit("the final test has already been played; use `report`")
    registration = json.loads(reg_path.read_text(encoding="utf-8"))
    active = out / "active.lock"
    fd = os.open(active, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # one run at a time
    os.write(fd, f"pid {os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n".encode())
    os.close(fd)
    started = time.perf_counter()
    try:
        if (out / "run.lock").exists() and not args.resume:
            raise SystemExit("a run started before: pass --resume to fill never-dispatched chunks only")
        if args.resume and not (out / "run.lock").exists():
            raise SystemExit("nothing to resume")
        current = _identities()
        for key in ("models", "pilot_lock_sha256", "pilot_code_sha256", "extra_code_sha256", "threshold", "test",
                    "checkpoint_choice_sha256", "confirmation_decision_sha256"):
            if current[key] != registration[key]:
                raise SystemExit(f"identity differs from the registration: {key}")
        if not args.resume:
            (out / "run.lock").write_text(json.dumps({"registration_sha256": sha256(reg_path),
                                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}),
                                          encoding="utf-8")
        pairs = _load_test(registration)
        integrity = {"set": check_set(**pairs, n_targets=N_TARGETS), "world": _world_checks(pairs),
                     "test_sha256_verified": True}
        if not integrity["world"]["all_ok"]:
            write_json(out / "integrity_failed.json", integrity)
            raise SystemExit("integrity check failed: NO DECISION")
        if not (out / "integrity.json").exists():
            write_json(out / "integrity.json", integrity)
        n = len(pairs["starts"])
        chunks = [(p, i) for p in POLICIES for i in range(0, n, CHUNK)]
        todo = pending_chunks(_read_journal(out), chunks)
        print(f"Final test: {len(todo)} of {len(chunks)} chunks to play ({args.workers} workers)", flush=True)
        tau = registration["threshold"]["tau"]

        def job(policy, idx):
            starts, targets = pairs["starts"][idx].tolist(), pairs["targets"][idx].tolist()
            if policy == "threshold":
                return _threshold_chunk, (tau, idx, starts, targets)
            path = None if policy == "n4" else registration["models"][policy]["path"]
            return _eval_chunk, (path, "full", idx, starts, targets)

        with ProcessPoolExecutor(args.workers, initializer=_eval_init, initargs=("rankers_v1",)) as pool:
            running, queue, finished = {}, list(todo), len(chunks) - len(todo)
            while queue or running:
                while queue and len(running) < args.workers:
                    policy, i = queue.pop(0)
                    fn, task = job(policy, list(range(i, min(i + CHUNK, n))))
                    _journal(out, event="start", policy=policy, chunk=i)
                    running[pool.submit(fn, task)] = (policy, i)
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in done:
                    policy, i = running.pop(fut)
                    rows, _decisions = fut.result()
                    digest = _save_part(out, policy, i, rows)
                    _journal(out, event="done", policy=policy, chunk=i, games=len(rows), sha256=digest)
                    finished += 1
                    if finished % 40 == 0 or finished == len(chunks):
                        print(f"  {finished}/{len(chunks)} chunks ({time.perf_counter() - started:.0f} s)",
                              flush=True)
        _assemble(out, pairs, registration, GAME_COLUMNS, time.perf_counter() - started)
    finally:
        active.unlink(missing_ok=True)


def _assemble(out: Path, pairs: dict, registration: dict, columns, seconds: float) -> None:
    from nav_metrics import sha256, write_json

    n = len(pairs["starts"])
    ids = np.array([task_id(int(s), int(t)) for s, t in zip(pairs["starts"], pairs["targets"], strict=True)])
    d = pairs["distances"].astype(np.int64)
    result = {"task_id": ids, "target_id": np.array([anonymous_target(int(t)) for t in pairs["targets"]]),
              "stratum": stratum(d), "d0": d}
    for policy in POLICIES:
        rows = np.concatenate([np.load(out / "parts" / f"{policy}_c{i:03d}.npz")["rows"] for i in range(0, n, CHUNK)])
        rows = rows[align(ids, ids[rows[:, 0]])]  # every task exactly once
        g = {c: rows[:, k] for k, c in enumerate(columns)}
        metrics = per_game(g["reached"], g["clicks"], d)
        for f in GAME_FIELDS:
            result[f"{policy}__{f}"] = g[f]
        for f in ("spl", "optimal", "within1"):
            result[f"{policy}__{f}"] = metrics[f]
    np.savez_compressed(out / "results.npz", **result)
    models = {**registration["models"], "threshold": {"sha256": registration["threshold"]["sha256"]}}
    write_json(out / "run_manifest.json", {
        "results_sha256": sha256(out / "results.npz"), "games": n * len(POLICIES), "tasks": n,
        "policies": {p: {"model_sha256": models[p]["sha256"],
                         "seed": int(p[-1]) if p.startswith("ppo") else None} for p in POLICIES},
        "registration_sha256": sha256(out / "registration.json"), "seconds": seconds,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"Saved: {out / 'results.npz'} ({n * len(POLICIES)} games)")


def stage_report(args) -> None:
    from nav_metrics import sha256, write_json

    out = out_dir()
    target = out / "decision.json"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    run = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    if sha256(out / "results.npz") != run["results_sha256"]:
        raise SystemExit("results.npz changed after the run")
    with np.load(out / "results.npz") as z:
        r = {k: z[k] for k in z.files}
    d, targets, labels = r["d0"], r["target_id"], stratum(r["d0"])
    runs = {p: {f: r[f"{p}__{f}"] for f in ("reached", "clicks", "reason", "policy_steps", "a1_first", "a1_later")}
            for p in POLICIES}
    for p in runs.values():
        p["reached"] = p["reached"].astype(bool)
    ppo = [runs[f"ppo_full_seed{s}"] for s in PPO_MODELS]
    primary = primary_decision(runs["n4"], ppo, d, targets)
    secondary = (secondary_family(runs["n4"], ppo, runs["threshold"], d, targets)
                 if primary["verdict"] == "passed" else "not tested: the primary decision did not pass")
    n4_spl = per_game(runs["n4"]["reached"], runs["n4"]["clicks"], d)["spl"]
    per_seed = {}
    for s, p in zip(PPO_MODELS, ppo, strict=True):
        diff = per_game(p["reached"], p["clicks"], d)["spl"] - n4_spl
        ci = target_bootstrap(diff, d, targets, PRIMARY["n_boot"], PRIMARY["seed"])
        succ = target_bootstrap(p["reached"].astype(float) - runs["n4"]["reached"].astype(float), d, targets,
                                PRIMARY["n_boot"], PRIMARY["seed"])
        per_seed[str(s)] = {"spl": list(ci["overall"]), "success": list(succ["overall"]),
                            "far": list(ci["far"]), "interaction": list(ci["interaction"])}
    thr_spl = per_game(runs["threshold"]["reached"], runs["threshold"]["clicks"], d)["spl"]
    report = {
        "primary": primary, "secondary": secondary,
        "policies": {"n4": describe([runs["n4"]], d), "ppo_full_mean": describe(ppo, d),
                     "threshold": describe([runs["threshold"]], d),
                     **{f"ppo_full_seed{s}": describe([runs[f"ppo_full_seed{s}"]], d) for s in PPO_MODELS}},
        "per_seed_vs_n4": per_seed,
        "ppo_minus_threshold_point": stratum_equal(np.mean([per_game(p["reached"], p["clicks"], d)["spl"]
                                                            for p in ppo], axis=0) - thr_spl, labels),
        "threshold_minus_n4_point": stratum_equal(thr_spl - n4_spl, labels),
        "common_won_vs_n4": {str(s): common_won_by_stratum(p, runs["n4"], labels)
                             for s, p in zip(PPO_MODELS, ppo, strict=True)},
        "a1_decisions": {p: {"first": int(runs[p]["a1_first"].sum()), "later": int(runs[p]["a1_later"].sum()),
                             "decisions": int(runs[p]["policy_steps"].sum())} for p in POLICIES},
        "decision_free_games": {p: int((runs[p]["policy_steps"] == 0).sum()) for p in POLICIES}}
    write_json(target, json.loads(json.dumps(report, default=float)))
    verdict = {"passed": "FINAL TEST PASSED", "not_passed": "FINAL TEST NOT PASSED"}[primary["verdict"]]
    print(f"{verdict}: SPL {primary['spl']['estimate']:+.4f} [{primary['spl']['lower']:+.4f}, "
          f"{primary['spl']['upper']:+.4f}], success {primary['success']['estimate']:+.4f} "
          f"[{primary['success']['lower']:+.4f}, {primary['success']['upper']:+.4f}]")
    print(f"Saved: {target}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One-off PPO-Full final test (protocol v2 / v2.1)")
    parser.add_argument("stage", choices=("precheck", "run", "report"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="run: fill never-dispatched chunks only")
    args = parser.parse_args(argv)
    {"precheck": stage_precheck, "run": stage_run, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
