"""One-off confirmation of the three frozen PPO-Full policies against N4 (prompt 08; protocol v2, decision 7).

    python -m nav_ppo_confirm precheck   # opens no closed data: verifies the frozen identities, writes registration
    python -m nav_ppo_confirm run        # the only stage that opens sets_v1/confirmation.npz; plays every game once
    python -m nav_ppo_confirm report     # decision and summaries from the saved records only; plays nothing

The confirmation set (validation half B, 800 targets x strata 2/3/4/5+) is opened once, by `run`, after its resolved
path and SHA-256 match the registration; there is no option for another set, data path or model. N4 (always a0)
and the three PPO-Full models chosen in the pilot play the same 3,200 tasks with the pilot's deterministic
evaluation (nav_ppo._eval_chunk, locked code), 12,800 games in all. Results are written in finished chunks with a
journal; an interrupted run can only fill chunks that were never dispatched.

Decision (fixed before the run): per task, average the three seeds' own SPL and success, subtract N4's, average the
800 differences within each stratum and weight the four strata equally. PASSED iff the unrounded overall
ΔSPL > 0 and Δsuccess >= -0.02; with 800 tasks per stratum the success condition is the integer check
PPO wins - 3 x N4 wins >= -192. No intervals, effect-size floors, per-seed conditions or distance interactions.
"""
import argparse
import io
import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from nav_metrics import MAIN_STRATA, common_won, spl, stratum, task_id

VERSION = "ppo_confirmation_v1"
CONFIRMATION = ("sets_v1", "confirmation.npz")
CONFIRMATION_SHA256 = "420fd007fd52b436ac8a777ed39635149e874ff632336d154097f8633503b158"
N4_MODEL = ("rankers_v1", "C_lambdarank.txt", "f02cecbb109fdc7168a9720a8faf23c0fdd72d76dc9aefa032925a6a6e1cb094")
PPO_MODELS = {
    0: ("seed0/checkpoint_200k.zip", "3bcf3f77cd992998a3bc3097a6e26b8862e6147db4f8ec5839308b0cf8e224e6"),
    1: ("seed1/checkpoint_300k.zip", "9d5f88dd726d4d68cfd6d858d28de7613cfe5077509eae4fadb1f26473e86d17"),
    2: ("seed2/checkpoint_300k.zip", "ba03b7c1ac3ca77216772ff56012ba2c567e09a4e2f2962192dad10be1e1d517"),
}
POLICIES = ("n4", "ppo_full_seed0", "ppo_full_seed1", "ppo_full_seed2")
N_TARGETS, PER_STRATUM = 800, 800
CHUNK = 50
MAX_SUCCESS_LOSS = Fraction(2, 100)
# code the evaluation depends on beyond the pilot's lock (hashed at registration, re-checked by `run`)
EXTRA_CODE = ("nav_ppo_confirm.py", "nav_pilot.py", "features.py", "information.py", "distance.py", "training.py",
              "datasets.py", "graph.py", "splits.py", "pairs.py", "data/embeddings.py")
GAME_FIELDS = ("reached", "reason", "clicks", "forward_choices", "policy_steps", "model_calls", "a1_first",
               "a1_later", "first_action")


# --- Pure helpers (tested on synthetic arrays) ----------------------------------------------------------------------
def anonymous_target(target: int) -> str:
    import hashlib

    return hashlib.sha256(f"target:{target}".encode()).hexdigest()[:16]


def verify_file(path: Path, expected_path: Path, expected_sha: str) -> bytes:
    """The bytes of path, only if its resolved path equals expected_path and its SHA-256 equals expected_sha."""
    import hashlib

    if Path(path).resolve() != Path(expected_path).resolve():
        raise PermissionError(f"refused path: {path}")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise PermissionError(f"SHA-256 mismatch: {path}")
    return data


def check_set(starts, targets, distances, strata, n_targets: int = N_TARGETS) -> dict:
    """Structural integrity of a 4-strata set; raises on any failure, returns aggregate counts only."""
    starts, targets, distances = np.asarray(starts), np.asarray(targets), np.asarray(distances)
    strata = np.asarray(strata).astype(str)
    n = n_targets * len(MAIN_STRATA)
    if not (len(starts) == len(targets) == len(distances) == len(strata) == n):
        raise ValueError(f"expected {n} records")
    ids = [task_id(int(s), int(t)) for s, t in zip(starts, targets, strict=True)]
    if len(set(ids)) != n:
        raise ValueError("duplicate directed pairs")
    if np.any(starts == targets) or np.any(distances < 2):
        raise ValueError("start equals target or d0 < 2")
    if not np.array_equal(stratum(distances), strata):
        raise ValueError("stored strata disagree with the stored distances")
    uniq, counts = np.unique(targets, return_counts=True)
    if len(uniq) != n_targets or np.any(counts != len(MAIN_STRATA)):
        raise ValueError("every target needs exactly four tasks")
    order = np.argsort(targets, kind="stable")
    per_target = strata[order].reshape(n_targets, len(MAIN_STRATA))
    if any(sorted(row) != sorted(MAIN_STRATA) for row in per_target):
        raise ValueError("every target needs one task per stratum")
    far = distances[strata == "5+"]
    return {"records": n, "unique_pairs": n, "targets": n_targets, "one_task_per_stratum": True,
            "d_in_5plus": {str(int(k)): int(v) for k, v in zip(*np.unique(far, return_counts=True), strict=True)}}


def align(reference_ids: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Index into ids for every reference task (matching by task id, not row order); raises on a missing,
    duplicate or extra record."""
    reference_ids, ids = np.asarray(reference_ids), np.asarray(ids)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("duplicate task records")
    if len(ids) != len(reference_ids) or set(ids.tolist()) != set(reference_ids.tolist()):
        raise ValueError("missing or extra task records")
    where = {k: i for i, k in enumerate(ids.tolist())}
    return np.array([where[k] for k in reference_ids.tolist()])


def per_game(reached, clicks, d) -> dict[str, np.ndarray]:
    """SPL = S d0 / max(d0, L) (0 for a loss); optimal: won with L = d0; within1: won with L <= d0 + 1. The
    denominators are all tasks."""
    reached, clicks, d = np.asarray(reached, bool), np.asarray(clicks, np.int64), np.asarray(d, np.int64)
    return {"spl": spl(reached, d, clicks), "success": reached.astype(float),
            "optimal": (reached & (clicks == d)).astype(float), "within1": (reached & (clicks <= d + 1)).astype(float)}


def stratum_equal(values: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean([values[labels == s].mean() for s in MAIN_STRATA]))


def decide(n4: dict, ppo: list[dict], d: np.ndarray) -> dict:
    """The preregistered decision. n4 and each ppo entry hold aligned 'reached' and 'clicks' arrays over the same
    tasks (d = d0). Seeds are averaged within each task first; strata weigh equally."""
    labels = stratum(d)
    counts = {s: int((labels == s).sum()) for s in MAIN_STRATA}
    ppo_spl = np.mean([per_game(p["reached"], p["clicks"], d)["spl"] for p in ppo], axis=0)
    ppo_succ = np.mean([np.asarray(p["reached"], float) for p in ppo], axis=0)
    n4_m = per_game(n4["reached"], n4["clicks"], d)
    d_spl = stratum_equal(ppo_spl - n4_m["spl"], labels)
    d_succ = stratum_equal(ppo_succ - n4_m["success"], labels)
    balanced = len(set(counts.values())) == 1
    wins_ppo = int(sum(np.asarray(p["reached"], bool).sum() for p in ppo))
    wins_n4 = int(np.asarray(n4["reached"], bool).sum())
    integer = None
    if balanced:
        # Δsuccess = (wins_ppo / k - wins_n4) / n with k seeds and n tasks, so the condition is
        # wins_ppo - k wins_n4 >= -0.02 k n (= -192 for k = 3, n = 3,200)
        bound = -MAX_SUCCESS_LOSS * len(ppo) * len(d)
        integer = {"value": wins_ppo - len(ppo) * wins_n4, "bound": float(bound),
                   "passed": wins_ppo - len(ppo) * wins_n4 >= bound}
    exact = exact_deltas(n4, ppo, d)
    spl_pass = exact["spl"] > 0
    succ_pass = exact["success"] >= -MAX_SUCCESS_LOSS
    consistent = (abs(float(exact["spl"]) - d_spl) < 1e-12 and abs(float(exact["success"]) - d_succ) < 1e-12
                  and (integer is None or integer["passed"] == succ_pass))
    if not consistent:
        raise ValueError("the two computations of the decision disagree")
    return {"delta_spl": d_spl, "delta_success": d_succ, "delta_success_pp": 100 * d_succ,
            "delta_spl_exact": str(exact["spl"]), "delta_success_exact": str(exact["success"]),
            "spl_condition": {"rule": "> 0", "passed": bool(spl_pass)},
            "success_condition": {"rule": ">= -0.02", "passed": bool(succ_pass), "integer_check": integer},
            "wins": {"ppo_total": wins_ppo, "n4": wins_n4, "seeds": len(ppo)}, "tasks_per_stratum": counts,
            "verdict": "passed" if spl_pass and succ_pass else "not_passed"}


def exact_deltas(n4: dict, ppo: list[dict], d: np.ndarray) -> dict[str, Fraction]:
    """An independent second computation in exact rationals, straight from the records: stratum means of all
    seed records minus the stratum mean of N4 (identical to averaging seeds within tasks first)."""
    labels = stratum(d)
    k = len(ppo)

    def game_spl(r, c, dd):
        return Fraction(int(dd), max(int(dd), int(c))) if r else Fraction(0)

    out = {"spl": Fraction(0), "success": Fraction(0)}
    for s in MAIN_STRATA:
        idx = np.flatnonzero(labels == s)
        n = len(idx)
        p_spl = sum(game_spl(p["reached"][i], p["clicks"][i], d[i]) for p in ppo for i in idx) / (k * n)
        b_spl = sum(game_spl(n4["reached"][i], n4["clicks"][i], d[i]) for i in idx) / n
        p_succ = Fraction(int(sum(np.asarray(p["reached"], bool)[idx].sum() for p in ppo)), k * n)
        b_succ = Fraction(int(np.asarray(n4["reached"], bool)[idx].sum()), n)
        out["spl"] += (p_spl - b_spl) / len(MAIN_STRATA)
        out["success"] += (p_succ - b_succ) / len(MAIN_STRATA)
    return out


def common_won_by_stratum(a: dict, b: dict, labels: np.ndarray) -> dict:
    """nav_metrics.common_won of a against b overall and per stratum (own-won means and both-won differences kept
    apart; both_won is the denominator of the paired difference)."""
    masks = {"all": np.ones(len(labels), bool), **{s: labels == s for s in MAIN_STRATA}}
    return {k: common_won(a["reached"][m], a["clicks"][m], b["reached"][m], b["clicks"][m])
            for k, m in masks.items()}


def describe(runs: list[dict], d: np.ndarray) -> dict:
    """Seed-averaged rates (overall stratum-equal and per stratum), median extra clicks over won games (pooled
    over seeds) and loss reasons (mean count per seed)."""
    labels = stratum(d)
    m = [per_game(r["reached"], r["clicks"], d) for r in runs]
    mean = {k: np.mean([x[k] for x in m], axis=0) for k in m[0]}
    out = {k: stratum_equal(v, labels) for k, v in mean.items()}
    out["by_stratum"] = {s: {k: float(v[labels == s].mean()) for k, v in mean.items()} for s in MAIN_STRATA}
    extra = np.concatenate([(np.asarray(r["clicks"]) - d)[np.asarray(r["reached"], bool)] for r in runs])
    out["won_games"] = int(len(extra))
    out["median_extra_clicks_won"] = float(np.median(extra)) if len(extra) else float("nan")
    out["median_extra_clicks_won_by_stratum"] = {
        s: float(np.median(np.concatenate([(np.asarray(r["clicks"]) - d)[np.asarray(r["reached"], bool)
                                                                        & (labels == s)] for r in runs])))
        for s in MAIN_STRATA}
    names = ("reached", "budget", "dead_end", "no_options")
    out["reasons_mean_per_run"] = {n: float(np.mean([(np.asarray(r["reason"]) == i).sum() for r in runs]))
                                   for i, n in enumerate(names)}
    out["runs"] = len(runs)
    return out


# --- Stages ---------------------------------------------------------------------------------------------------------
def out_dir() -> Path:
    from nav_sets import nav_root

    return nav_root() / VERSION


def _src() -> Path:
    return Path(__file__).resolve().parent


def _code_hashes() -> dict[str, str]:
    from nav_metrics import sha256

    return {f: sha256(_src() / f) for f in EXTRA_CODE}


def _git(*args) -> str:
    import subprocess

    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=_src()).stdout.strip()


def _identities() -> dict:
    """Every frozen identity, verified against the pilot records; opens no closed data."""
    from nav_metrics import sha256
    from nav_ppo import check_lock
    from nav_ppo import out_dir as pilot_dir
    from nav_sets import nav_root

    pilot, nav = pilot_dir(), nav_root()
    lock = check_lock(pilot)  # aborts if the pilot's preregistration or core code changed
    changed = [f for f, h in lock["code_sha256"].items() if sha256(_src() / f) != h]
    if changed or sha256(pilot / "preregistration.md") != lock["preregistration_sha256"]:
        raise SystemExit(f"pilot lock differs: {changed or 'preregistration'}")
    choice = json.loads((pilot / "checkpoint_choice.json").read_text(encoding="utf-8"))
    models = {}
    for seed, (rel, expected) in PPO_MODELS.items():
        path = pilot / "seeds" / rel
        info = choice["seeds"][str(seed)]
        seed_manifest = json.loads((pilot / "seeds" / f"seed{seed}" / "manifest.json").read_text(encoding="utf-8"))
        checks = {"file": sha256(path) == expected, "choice": info["model_sha256"] == expected,
                  "choice_path": Path(info["model_path"]).resolve() == path.resolve(),
                  "success_guard": info["passed_success_guard"] is True,
                  "manifest": seed_manifest["checkpoints"][info["chosen"]]["sha256"] == expected,
                  "trained_300k": seed_manifest["policy_steps"] == 300000 and seed_manifest["final_equals_last_update"]}
        if not all(checks.values()):
            raise SystemExit(f"PPO-Full seed {seed}: {checks}")
        models[f"ppo_full_seed{seed}"] = {"path": str(path), "sha256": expected, "checkpoint": info["chosen"]}
    n4 = nav / N4_MODEL[0] / N4_MODEL[1]
    if sha256(n4) != N4_MODEL[2]:
        raise SystemExit("N4 model changed")
    models["n4"] = {"path": str(n4), "sha256": N4_MODEL[2]}
    active = json.loads((nav / "active_sets.json").read_text(encoding="utf-8"))["active"]["confirmation"]
    if active["file"] != "/".join(CONFIRMATION) or active["sha256"] != CONFIRMATION_SHA256:
        raise SystemExit("active_sets.json does not register the expected confirmation set")
    return {"models": models, "pilot_lock_sha256": sha256(pilot / "train_lock.json"),
            "pilot_code_sha256": lock["code_sha256"], "extra_code_sha256": _code_hashes(),
            "confirmation": {"file": "/".join(CONFIRMATION), "resolved": str((nav / Path(*CONFIRMATION)).resolve()),
                             "sha256": CONFIRMATION_SHA256, "manifest": "nav/active_sets.json"},
            "checkpoint_choice_sha256": sha256(pilot / "checkpoint_choice.json")}


def stage_precheck(args) -> None:
    from nav_metrics import write_json

    out = out_dir()
    if any((out / name).exists() for name in ("run.lock", "journal.jsonl", "parts", "results.npz")):
        raise SystemExit("a confirmation run already started; the registration is frozen")
    out.mkdir(parents=True, exist_ok=True)
    import importlib.metadata as md

    registration = {
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_head": _git("rev-parse", "HEAD"),
        "git_status_src": _git("status", "--porcelain", "--", "."), **_identities(),
        "command": "cd src; python -m nav_ppo_confirm run (then: python -m nav_ppo_confirm report)",
        "evaluation": "G1, k = 10, budget 100, auto click on a target link; N4 always a0; PPO-Full deterministic "
                      "(argmax) at every a0/a1 disagreement with the 12 frozen features; nav_ppo._eval_chunk",
        "decision_rule": "per task mean of the 3 seeds' SPL and success minus N4; mean over the 800 tasks of each "
                         "stratum; strata 2/3/4/5+ equal weight. PASSED iff unrounded dSPL > 0 and dSuccess >= "
                         "-0.02 (integer check: PPO wins - 3 N4 wins >= -192). Otherwise NOT PASSED; NO DECISION "
                         "if technical integrity fails.",
        "output_scope": {"games": 4 * 3200, "files": ["registration.json", "integrity.json", "journal.jsonl",
                                                        "parts/*.npz", "results.npz", "run_manifest.json",
                                                        "decision.json"],
                         "stored_per_game": ["task id (anonymous)", "target id (anonymous)", "stratum", "d0",
                                             "policy", "seed", "model sha256", *GAME_FIELDS, "SPL", "optimal",
                                             "within one extra click"]},
        "chunk": CHUNK, "workers": args.workers,
        "versions": {p: md.version(p) for p in ("numpy", "torch", "stable_baselines3", "lightgbm", "gymnasium")}
                    | {"python": sys.version.split()[0]},
    }
    write_json(out / "registration.json", registration)
    print(f"Saved: {out / 'registration.json'}")


def _load_confirmation(registration: dict) -> dict:
    """The only place that opens the confirmation set: resolved path and SHA-256 must equal the registration."""
    from nav_sets import nav_root

    path = nav_root() / Path(*CONFIRMATION)
    expected = registration["confirmation"]
    data = verify_file(path, Path(expected["resolved"]), CONFIRMATION_SHA256)
    with np.load(io.BytesIO(data)) as z:
        return {k: z[k] for k in ("starts", "targets", "distances", "strata")}


def _world_checks(pairs: dict) -> dict:
    """Distances against BFS and target/pair separation from the development records (allowed files only)."""
    import datasets
    from nav_pilot import validation_halves
    from nav_ppo import out_dir as pilot_dir
    from nav_sets import load_development_set
    from splits import split_targets

    graph, _ = datasets.load_graph("trwiki")
    meta = json.loads((datasets.model_dir("trwiki") / "meta.json").read_text(encoding="utf-8"))
    splits = split_targets(graph.largest_scc(), meta["seed"], tuple(meta["fractions"]))
    half_a, half_b = validation_halves(splits, 0)
    starts, targets, d = pairs["starts"], pairs["targets"], pairs["distances"]
    bfs_ok = all(np.array_equal(graph.distances_to(int(t))[starts[targets == t]], d[targets == t])
                 for t in np.unique(targets))
    tset = set(targets.tolist())
    sel = load_development_set("selection")
    pilot = pilot_dir()
    with np.load(pilot / "checkpoint_set.npz") as z:
        ck_targets = set(z["targets"].tolist())
    with np.load(pilot / "train_pool.npz") as z:
        pool_targets = set(z["targets"].tolist())
    pairs_set = set(zip(starts.tolist(), targets.tolist(), strict=True))
    out = {"distances_equal_bfs": bool(bfs_ok),
           "targets_in_validation_half_b": bool(tset <= set(half_b.tolist())),
           "targets_in_half_a": len(tset & set(half_a.tolist())), "targets_in_train": len(tset & set(
               splits["train"].tolist())),
           "target_overlap_selection": len(tset & set(sel.targets.tolist())),
           "pair_overlap_selection": len(pairs_set & set(zip(sel.starts.tolist(), sel.targets.tolist(), strict=True))),
           "target_overlap_checkpoint_set": len(tset & ck_targets),
           "target_overlap_train_pool": len(tset & pool_targets),
           "starts_in_largest_scc": bool(np.isin(starts, graph.largest_scc()).all())}
    ok = (out["distances_equal_bfs"] and out["targets_in_validation_half_b"] and out["starts_in_largest_scc"]
          and not any(out[k] for k in ("targets_in_half_a", "targets_in_train", "target_overlap_selection",
                                       "pair_overlap_selection", "target_overlap_checkpoint_set",
                                       "target_overlap_train_pool")))
    return {**out, "all_ok": bool(ok)}


def _journal(out: Path, **event) -> None:
    with (out / "journal.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%H:%M:%S"), **event}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_journal(out: Path) -> list[dict]:
    path = out / "journal.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def pending_chunks(journal: list[dict], all_chunks: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Chunks that were never dispatched; raises if any dispatched chunk has no saved result (ambiguous)."""
    started = {(e["policy"], e["chunk"]) for e in journal if e.get("event") == "start"}
    done = {(e["policy"], e["chunk"]) for e in journal if e.get("event") == "done"}
    if started - done:
        raise RuntimeError(f"dispatched chunks without a saved result: {sorted(started - done)}")
    return [c for c in all_chunks if c not in started]


def _save_part(out: Path, policy: str, chunk: int, rows) -> str:
    from nav_metrics import sha256

    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    final = parts / f"{policy}_c{chunk:03d}.npz"
    if final.exists():
        raise RuntimeError(f"{final} already exists")
    tmp = parts / f"{policy}_c{chunk:03d}.tmp.npz"
    np.savez(tmp, rows=np.asarray(rows, dtype=np.int64))
    os.replace(tmp, final)
    return sha256(final)


def stage_run(args) -> None:
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    from nav_metrics import sha256, write_json
    from nav_ppo import GAME_COLUMNS, _eval_chunk, _eval_init

    out = out_dir()
    reg_path = out / "registration.json"
    if not reg_path.exists():
        raise SystemExit("run precheck first")
    if (out / "results.npz").exists():
        raise SystemExit("the confirmation has already been played; use `report`")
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
        for key in ("models", "pilot_lock_sha256", "pilot_code_sha256", "extra_code_sha256", "confirmation",
                    "checkpoint_choice_sha256"):
            if current[key] != registration[key]:
                raise SystemExit(f"identity differs from the registration: {key}")
        if not args.resume:
            (out / "run.lock").write_text(json.dumps({"registration_sha256": sha256(reg_path),
                                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}),
                                          encoding="utf-8")
        pairs = _load_confirmation(registration)
        integrity = {"set": check_set(**pairs), "world": _world_checks(pairs),
                     "confirmation_sha256_verified": True}
        if not integrity["world"]["all_ok"]:
            write_json(out / "integrity_failed.json", integrity)
            raise SystemExit("integrity check failed: NO DECISION")
        if not (out / "integrity.json").exists():
            write_json(out / "integrity.json", integrity)
        n = len(pairs["starts"])
        chunks = [(p, i) for p in POLICIES for i in range(0, n, CHUNK)]
        todo = pending_chunks(_read_journal(out), chunks)
        print(f"Confirmation: {len(todo)} of {len(chunks)} chunks to play ({args.workers} workers)", flush=True)
        model_path = {p: registration["models"][p]["path"] if p != "n4" else None for p in POLICIES}
        with ProcessPoolExecutor(args.workers, initializer=_eval_init, initargs=("rankers_v1",)) as pool:
            running, queue, finished = {}, list(todo), len(chunks) - len(todo)
            while queue or running:
                while queue and len(running) < args.workers:
                    policy, i = queue.pop(0)
                    idx = list(range(i, min(i + CHUNK, n)))
                    _journal(out, event="start", policy=policy, chunk=i)
                    fut = pool.submit(_eval_chunk, (model_path[policy], "full", idx,
                                                    pairs["starts"][idx].tolist(), pairs["targets"][idx].tolist()))
                    running[fut] = (policy, i)
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for fut in done:
                    policy, i = running.pop(fut)
                    rows, _decisions = fut.result()
                    digest = _save_part(out, policy, i, rows)
                    _journal(out, event="done", policy=policy, chunk=i, games=len(rows), sha256=digest)
                    finished += 1
                    if finished % 16 == 0 or finished == len(chunks):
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
        index = align(ids, ids[rows[:, 0]])  # every task exactly once
        rows = rows[index]
        g = {c: rows[:, k] for k, c in enumerate(columns)}
        metrics = per_game(g["reached"], g["clicks"], d)
        for f in GAME_FIELDS:
            result[f"{policy}__{f}"] = g[f]
        for f in ("spl", "optimal", "within1"):
            result[f"{policy}__{f}"] = metrics[f]
    np.savez_compressed(out / "results.npz", **result)
    write_json(out / "run_manifest.json", {
        "results_sha256": sha256(out / "results.npz"), "games": n * len(POLICIES), "tasks": n,
        "policies": {p: {"model_sha256": registration["models"][p]["sha256"],
                         "seed": None if p == "n4" else int(p[-1])} for p in POLICIES},
        "registration_sha256": sha256(out / "registration.json"), "seconds": seconds,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"Saved: {out / 'results.npz'} ({n * len(POLICIES)} games)")


def load_results(out: Path) -> tuple[dict, np.ndarray]:
    from nav_metrics import sha256

    run = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    if sha256(out / "results.npz") != run["results_sha256"]:
        raise SystemExit("results.npz changed after the run")
    with np.load(out / "results.npz") as z:
        r = {k: z[k] for k in z.files}
    runs = {p: {f: r[f"{p}__{f}"] for f in ("reached", "clicks", "reason", "policy_steps")} for p in POLICIES}
    for p in runs.values():
        p["reached"] = p["reached"].astype(bool)
    return {"runs": runs, "meta": r}, r["d0"]


def stage_report(args) -> None:
    from nav_metrics import write_json

    out = out_dir()
    target = out / "decision.json"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    data, d = load_results(out)
    runs = data["runs"]
    ppo = [runs[f"ppo_full_seed{s}"] for s in PPO_MODELS]
    decision = decide(runs["n4"], ppo, d)
    labels = stratum(d)
    report = {"decision": decision,
              "policies": {"n4": describe([runs["n4"]], d), "ppo_full_mean": describe(ppo, d),
                           **{f"ppo_full_seed{s}": describe([runs[f"ppo_full_seed{s}"]], d) for s in PPO_MODELS}},
              "by_stratum_delta": {s: {"spl": float(np.mean([per_game(p["reached"], p["clicks"], d)["spl"]
                                                                for p in ppo], axis=0)[labels == s].mean()
                                                     - per_game(runs["n4"]["reached"], runs["n4"]["clicks"],
                                                                d)["spl"][labels == s].mean()),
                                       "success": float(np.mean([p["reached"] for p in ppo], axis=0)[labels == s]
                                                        .mean() - runs["n4"]["reached"][labels == s].mean())}
                                   for s in MAIN_STRATA},
              "common_won_vs_n4": {str(s): common_won_by_stratum(p, runs["n4"], labels)
                                   for s, p in zip(PPO_MODELS, ppo, strict=True)},
              "per_seed_delta": {str(s): {"spl": stratum_equal(per_game(p["reached"], p["clicks"], d)["spl"]
                                                               - per_game(runs["n4"]["reached"], runs["n4"]["clicks"],
                                                                          d)["spl"], labels),
                                          "success": stratum_equal(p["reached"].astype(float)
                                                                   - runs["n4"]["reached"].astype(float), labels)}
                                 for s, p in zip(PPO_MODELS, ppo, strict=True)},
              "decision_free_games": {p: int((runs[p]["policy_steps"] == 0).sum()) for p in POLICIES}}
    write_json(target, json.loads(json.dumps(report, default=float)))
    verdict = {"passed": "CONFIRMATION PASSED", "not_passed": "CONFIRMATION NOT PASSED"}[decision["verdict"]]
    print(f"{verdict}: dSPL = {decision['delta_spl']:+.6f}, dSuccess = {decision['delta_success']:+.6f}")
    print(f"Saved: {target}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="One-off PPO-Full vs N4 confirmation (protocol v2, prompt 08)")
    parser.add_argument("stage", choices=("precheck", "run", "report"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="run: fill never-dispatched chunks only")
    args = parser.parse_args(argv)
    {"precheck": stage_precheck, "run": stage_run, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
