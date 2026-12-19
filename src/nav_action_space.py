"""Action space and learnability diagnosis (P4.2, session 20B). No new games, no new RL, no confirmation or test.

1. 20A closed from its records: D - B pairs (each D seed with B's same task), extra clicks of own, common and
   one-sided wins, the success-and-L <= d0 + k curve and the SPL decomposition over common / only-D / only-B wins.
2. First loss of the optimum on B's and D's recorded routes, and which nested expansion of the two proposals
   (2 -> 3 -> 4 -> 10) first offers an optimal candidate there; task-level full-route reachability of the nested
   sets from v1's limits.npz, with 12's H6 and 18A's H8 as separate references.
3. Learnability: one candidate scorer (LightGBM, binary) on 13's training targets over H1, its scores used inside
   the allowed subsets 2, 3, 4 and 10 on 13's inner validation states; fixed rules, random and a rank control.

Sets (indices into N4's top 10 of the state; no backfill when proposals coincide):
  2 = {N4 first, first Bilge maximum in the top 10}; 3 = 2 + N4 second; 4 = 3 + first maximum of the frozen
  A LambdaRank (TF-IDF ranker) in the same top 10; 10 = the whole top 10 (H1). The same encoding as
  nav_route_limits.proposal_costs.

D's records hold no routes: the states up to D's first loss are rebuilt from the graph and D's recorded actions
(as nav_route_audit.replay does); no policy is run and no new route is played. True distances are labels only.

    python -m nav_action_space check       # identities of 20A, 13, v1 records, 12 / 18A chunks and rankers
    python -m nav_action_space register    # plan.json before any new result
    python -m nav_action_space close       # section 1 (20A records only)
    python -m nav_action_space routes [--workers N]    # section 2
    python -m nav_action_space features [--workers N]  # TF-IDF ranker scores of 13's top-10 lists (resumable)
    python -m nav_action_space train       # the candidate scorer (train / stop targets of 13)
    python -m nav_action_space evaluate    # section 3 tables on 13's inner targets
    python -m nav_action_space cost        # timing and memory on a fixed sample of inner states
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import nav_four_agents as fa
import nav_selectors as ns
from nav_env import K
from nav_r0_pools import sha256, working_set_mb, write_json

OUT = ("v2_local", "20B")
SETS = (2, 3, 4, 10)
EXPANSIONS = ((2, 3), (3, 4), (4, 10))
CURVE_K = (0, 1, 3, 5, 10, 20, 50, None)  # None: any win within the budget of 100 clicks
CAND_FEATURES = ("n4_rank", "n4_score", "n4_margin", "bilge", "bilge_rank", "bilge_margin", "tfidf", "tfidf_rank",
                 "tfidf_margin", "estimate", "first_click", "clicks", "n_links", "n_candidates")
COST_SAMPLE = {"states": 2000, "seed": [20261218, 31]}
TFIDF_SHA = "25d6e446d76ca501170c2c93ad15ad452885376889e1074a8d16a1c304094560"
LIMITS_SHA_NOTE = "recorded in check.json (v1 route_audit_v1/limits.npz)"
EXPECTED = {"targets": 800, "tasks": 3200, "game_records": 28800, "reach": {2: 1228, 3: 1468, 4: 1494, 10: 2137},
            "new_tasks": {3: 240, 4: 26, 10: 643}, "H6": 2296, "H8": 2353}
EXP_CLASSES = ("binary_had_optimum", "3", "4", "10", "outside_h1")


def out_dir() -> Path:
    return fa.nav_dir().joinpath(*OUT)


# ---------------------------------------------------------------- pure helpers

def membership(n, a1, tfidf_top, k: int = K) -> dict:
    """Boolean (states x k) masks of the nested sets 2, 3, 4, 10 over N4's top-k positions."""
    n, a1, tf = (np.atleast_1d(np.asarray(v, np.int64)) for v in (n, a1, tfidf_top))
    j = np.arange(k)[None, :]
    if np.any(n < 1) or np.any(a1 >= n) or np.any(tf >= n) or np.any(a1 < 0) or np.any(tf < 0):
        raise ValueError("proposal index outside the list")
    two = (j == 0) | (j == a1[:, None])
    three = two | ((j == 1) & (n[:, None] > 1))
    four = three | (j == tf[:, None])
    return {2: two, 3: three, 4: four, 10: j < n[:, None]}


def candidate_correct(d_top, d_current, n) -> np.ndarray:
    """Optimal candidates: the true distance falls by exactly one; padding (-2) and unreachable (-1) never count."""
    d_top = np.atleast_2d(np.asarray(d_top, np.int64))
    dc = np.atleast_1d(np.asarray(d_current, np.int64))
    j = np.arange(d_top.shape[1])[None, :]
    return (j < np.atleast_1d(n)[:, None]) & (d_top >= 0) & (d_top == dc[:, None] - 1)


def smallest_set(correct, masks: dict) -> np.ndarray:
    """Smallest nested set holding an optimal candidate (2, 3, 4, 10); 0 when none is in the top 10."""
    out = np.zeros(len(correct), np.int64)
    for s in reversed(SETS):
        out = np.where((correct & masks[s]).any(axis=1), s, out)
    return out


def ranks_desc(scores, n) -> np.ndarray:
    """Rank 0 = highest score among the first n; ties keep N4 order; padding ranks after every candidate."""
    scores = np.atleast_2d(np.asarray(scores, np.float64))
    valid = np.arange(scores.shape[1])[None, :] < np.atleast_1d(n)[:, None]
    order = np.argsort(np.where(valid, -scores, np.inf), axis=1, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(scores.shape[1])[None, :].repeat(len(scores), 0), axis=1)
    return r


def first_max(scores, n) -> np.ndarray:
    """Index of the first maximum among the first n entries (N4 order on ties)."""
    scores = np.atleast_2d(np.asarray(scores, np.float64))
    valid = np.arange(scores.shape[1])[None, :] < np.atleast_1d(n)[:, None]
    return np.where(valid, scores, -np.inf).argmax(axis=1)


def candidate_matrix(top_n4, top_bilge, tfidf, raw, n) -> tuple[np.ndarray, np.ndarray]:
    """Per-candidate R0 features (CAND_FEATURES) of the valid top-10 positions, and the (state, position) mask.
    Raw state fields come from nav_env.FEATURES: estimate, first_click, clicks, n_links, n_candidates."""
    from nav_env import FEATURES

    top_n4, top_bilge, tfidf = (np.atleast_2d(np.asarray(a, np.float64)) for a in (top_n4, top_bilge, tfidf))
    raw = np.atleast_2d(np.asarray(raw, np.float64))
    n = np.atleast_1d(np.asarray(n, np.int64))
    k = top_n4.shape[1]
    valid = np.arange(k)[None, :] < n[:, None]
    for a in (top_n4, top_bilge, tfidf):
        if not np.isfinite(a[valid]).all():
            raise ValueError("non-finite candidate score")
    if not np.isfinite(raw).all():
        raise ValueError("non-finite state field")
    cols = {}
    cols["n4_rank"] = np.broadcast_to(np.arange(k, dtype=np.float64), top_n4.shape)
    cols["n4_score"] = top_n4
    cols["n4_margin"] = top_n4[:, :1] - top_n4
    for name, s in (("bilge", top_bilge), ("tfidf", tfidf)):
        cols[name] = s
        cols[f"{name}_rank"] = ranks_desc(s, n).astype(np.float64)
        cols[f"{name}_margin"] = np.where(valid, s, -np.inf).max(axis=1, keepdims=True) - s
    f = {name: i for i, name in enumerate(FEATURES)}
    for name in ("estimate", "first_click", "clicks", "n_links", "n_candidates"):
        cols[name] = np.broadcast_to(raw[:, f[name]][:, None], top_n4.shape)
    x = np.stack([cols[c][valid] for c in CAND_FEATURES], axis=1)
    return x, valid


def candidate_weights(task, eligible, n, scale: float = 1.0) -> np.ndarray:
    """Every task weighs `scale` in all; split equally over its eligible states, then over each state's n
    candidates. Returns per-state candidate weights (0 for ineligible states)."""
    task = np.asarray(task)
    eligible = np.asarray(eligible, bool)
    w = np.zeros(len(task))
    if eligible.any():
        _u, inv = np.unique(task[eligible], return_inverse=True)
        per_state = scale / np.bincount(inv)[inv]
        w[eligible] = per_state / np.asarray(n)[eligible]
    return w


def choose(scores, mask) -> np.ndarray:
    """Highest score inside the allowed mask; the first (N4-order) position on ties."""
    return np.where(mask, np.asarray(scores, np.float64), -np.inf).argmax(axis=1)


def net_table(hit_narrow, hit_wide, cov_narrow, cov_wide) -> dict:
    """Per-state indicators of a nested expansion; gain + corrected - broken equals hit_wide - hit_narrow."""
    hn, hw, cn, cw = (np.asarray(v, bool) for v in (hit_narrow, hit_wide, cov_narrow, cov_wide))
    if np.any(cn & ~cw):
        raise ValueError("sets are not nested")
    new = ~cn & cw
    both = cn & cw
    parts = {"new_coverage": new, "new_coverage_chosen": new & hw, "both_cover": both,
             "corrected": both & ~hn & hw, "broken": both & hn & ~hw, "kept_right": both & hn & hw,
             "net": hw.astype(np.int64) - hn.astype(np.int64)}
    if not np.array_equal(parts["net"], parts["new_coverage_chosen"].astype(np.int64)
                          + parts["corrected"].astype(np.int64) - parts["broken"].astype(np.int64)):
        raise AssertionError("net identity failed")
    return parts


def spl_parts(spl_a, spl_b, won_a, won_b) -> dict:
    """Per-pair SPL difference split by common wins, wins of a only and wins of b only (common losses add 0)."""
    d = np.asarray(spl_a, np.float64) - np.asarray(spl_b, np.float64)
    a, b = np.asarray(won_a, bool), np.asarray(won_b, bool)
    return {"common": d * (a & b), "only_a": d * (a & ~b), "only_b": d * (~a & b), "total": d}


def within(reached, d0, clicks, k) -> np.ndarray:
    """Success with L <= d0 + k (k None: any win)."""
    s = np.asarray(reached, bool)
    if k is None:
        return s.astype(np.float64)
    return (s & (np.asarray(clicks) - np.asarray(d0) <= k)).astype(np.float64)


def extra_stats(extra) -> dict:
    e = np.asarray(extra, np.float64)
    if not e.size:
        return {"n": 0}
    return {"n": int(e.size), "mean": float(e.mean()), "median": float(np.median(e)),
            "p90": float(np.percentile(e, 90)), "zero": int((e == 0).sum()), "le1": int((e <= 1).sum()),
            "gt10": int((e > 10).sum())}


def inner_targets(targets, part, inner: int = 2) -> np.ndarray:
    """Sorted inner-validation targets; stops if a target also has tasks in another part."""
    targets, part = np.asarray(targets), np.asarray(part)
    t = np.unique(targets[part == inner])
    if np.intersect1d(t, np.unique(targets[part != inner])).size:
        raise ValueError("inner targets overlap other parts")
    return t


# ---------------------------------------------------------------- shared selection setup

def _setup():
    sel = fa.selection()
    targets = np.unique(sel["targets"])
    t_idx = np.searchsorted(targets, sel["targets"])
    return sel, fa.stratum_labels(sel["d0"]), t_idx, len(targets), fa.draws(len(targets))


def _per_task(values_by_version) -> np.ndarray:
    return np.mean(np.stack([np.asarray(v, np.float64) for v in values_by_version]), axis=0)


def _diff(a_by_version, b_by_version, strata, t_idx, n_t, w) -> dict:
    point, reps, per = fa.strata_mean(_per_task(a_by_version) - _per_task(b_by_version), strata, t_idx, n_t, w)
    return {"point": point, "ci95": fa.ci(reps), "by_stratum": per, "_reps": reps}


def _strip(x):
    if isinstance(x, dict):
        return {str(k): _strip(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_strip(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _write(name: str, record: dict) -> None:
    path = out_dir() / name
    if path.exists():
        raise FileExistsError(path)
    record |= {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": sha256(Path(__file__).resolve()),
               "plan_sha256": sha256(out_dir() / "plan.json") if (out_dir() / "plan.json").exists() else None}
    write_json(path, json.loads(json.dumps(_strip(record), default=float)))
    print(f"Saved {path}", flush=True)


# ---------------------------------------------------------------- check

def _limits_path() -> Path:
    return fa.nav_dir() / "route_audit_v1" / "limits.npz"


def _pool_reach(session: str, pools: tuple) -> dict:
    base = fa.nav_dir() / "v2_local" / session
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    reach = []
    for c in manifest["chunks"]:
        f = base / "chunks" / c["file"]
        if sha256(f) != c["sha256"]:
            raise SystemExit(f"{session} chunk {c['file']} changed")
        with np.load(f) as z:
            reach.append(z["reach"])
    r = np.concatenate(reach)
    r = r[np.argsort(r[:, 0], kind="stable")]
    width = (len(r[0]) - 3) // len(pools)
    out = {"game": r[:, 0], "target": r[:, 1], "distance": r[:, 2]}
    for i, p in enumerate(pools):
        out[p] = r[:, 3 + i * width]
    return out


def stage_check() -> None:
    started = time.perf_counter()
    out_dir().mkdir(parents=True, exist_ok=True)
    rec: dict = {"errors": []}
    d20 = fa.out_dir()
    plan20 = json.loads((d20 / "plan.json").read_text(encoding="utf-8"))
    man20 = json.loads((d20 / "manifest.json").read_text(encoding="utf-8"))
    res20 = json.loads((d20 / "results.json").read_text(encoding="utf-8"))
    files = {n: sha256(d20 / n) for n in ("plan.json", "manifest.json", "results.json", "check.json",
                                           "common_states.json", "play_log.txt")}
    bad = [n for n, e in man20["chunks"].items() if sha256(d20 / "chunks" / f"{n}.npz") != e["sha256"]]
    code = sha256(Path(fa.__file__).resolve())
    rec["20A"] = {"files": files, "chunks": len(man20["chunks"]), "bad_chunks": bad, "complete": man20.get("complete"),
                  "nav_four_agents_sha256": code, "plan_code_sha256": plan20["code_sha256"],
                  "results_code_sha256": res20.get("code_sha256")}
    if bad or code != plan20["code_sha256"] or len(man20["chunks"]) != 80 or not man20.get("complete"):
        rec["errors"].append("20A records or code differ")
    sel = fa.selection()
    targets, counts = np.unique(sel["targets"], return_counts=True)
    strata = fa.stratum_labels(sel["d0"])
    one_each = all(sorted(strata[sel["targets"] == t].tolist()) == list(fa.STRATA) for t in targets)
    games = {"A": 3200, "B": 3200, "B_prime": 3200, "C": 9600, "D": 9600}
    rec["selection"] = {"targets": int(len(targets)), "tasks": int(len(sel["d0"])), "one_task_per_stratum": one_each,
                        "game_records": int(sum(games.values())), "by_agent": games}
    if len(targets) != 800 or len(sel["d0"]) != 3200 or not one_each:
        rec["errors"].append("selection set shape")
    chk20 = json.loads((d20 / "check.json").read_text(encoding="utf-8"))
    nav = fa.nav_dir()
    now = {"a0_games": sha256(nav / "pre_rl_v1" / "selection" / "a0_games.npz"),
           "a0_decisions": sha256(nav / "pre_rl_v1" / "selection" / "a0_decisions.npz"),
           **{f"d_seed{s}": sha256(nav / "ppo_pilot_v1" / "selection" / f"seed{s}_full.npz") for s in ns.SEEDS},
           "route_audit_replay": sha256(nav / "route_audit_v1" / "replay.npz")}
    rec["records_a_d"] = {"now": now, "same_as_20A": now == chk20["records_a_d"]}
    if now != chk20["records_a_d"]:
        rec["errors"].append("A / D records differ from 20A")
    with np.load(_limits_path()) as z:
        limit, levels = z["limit"], z["levels"]
    rec["limits"] = {"sha256": sha256(_limits_path()), "levels": levels.tolist(),
                     "reach": {s: int((limit <= s).sum()) for s in SETS}}
    if rec["limits"]["reach"] != EXPECTED["reach"]:
        rec["errors"].append("limits.npz reach counts differ from the v1 report")
    r12, r18 = _pool_reach("12", ("H1", "H4", "H5", "H6")), _pool_reach("18A", ("H7", "H8"))
    rec["pools"] = {"12_H1_equals_limit10": bool(np.array_equal(r12["H1"] == 1, limit <= 10)),
                    "12_games_ordered": bool(np.array_equal(r12["game"], np.arange(3200))),
                    "18A_games_ordered": bool(np.array_equal(r18["game"], np.arange(3200))),
                    "targets_match": bool(np.array_equal(r12["target"], sel["targets"])
                                          and np.array_equal(r18["target"], sel["targets"])),
                    "H1": int((r12["H1"] == 1).sum()), "H6": int((r12["H6"] == 1).sum()),
                    "H8": int((r18["H8"] == 1).sum()),
                    "unresolved": {p: int((r[p] < 0).sum()) for r, p in ((r12, "H6"), (r18, "H8"), (r12, "H1"))}}
    p = rec["pools"]
    if not (p["12_H1_equals_limit10"] and p["12_games_ordered"] and p["18A_games_ordered"] and p["targets_match"]
            and p["H6"] == EXPECTED["H6"] and p["H8"] == EXPECTED["H8"]):
        rec["errors"].append("12 / 18A reach records")
    from nav_rankers import ranker_dir
    m13 = json.loads((ns.dir13() / "manifest.json").read_text(encoding="utf-8"))
    rec["identities"] = {"n4": sha256(Path(m13["identities"]["n4"]["path"])),
                         "tfidf_ranker": sha256(ranker_dir() / "A_lambdarank.txt"),
                         "route_limits_code": sha256(Path(__file__).resolve().parent / "nav_route_limits.py"),
                         "selection_set": chk20["identities"]["selection_set"],
                         "13": {"sample": sha256(ns.dir13() / "sample.npz"),
                                "distances": sha256(ns.dir13() / "labels" / "distances.npz"),
                                "manifest": sha256(ns.dir13() / "manifest.json")}}
    if rec["identities"]["n4"] != ns.N4_SHA or rec["identities"]["tfidf_ranker"] != TFIDF_SHA:
        rec["errors"].append("ranker identities")
    bad13 = [n for n, e in m13["chunks"].items() if sha256(ns.dir13() / "chunks" / f"{n}.npz") != e["sha256"]]
    rec["identities"]["13"]["bad_chunks"] = bad13
    if bad13:
        rec["errors"].append("13 chunks changed")
    rec["seconds"] = round(time.perf_counter() - started, 1)
    name = "check.json" if not rec["errors"] else f"check_failed_{time.strftime('%H%M%S')}.json"
    _write(name, rec)
    if rec["errors"]:
        raise SystemExit(f"check failed: {rec['errors']}")


# ---------------------------------------------------------------- register

def plan() -> dict:
    from nav_env import FEATURES

    return {
        "scope": "20B only: closing 20A from records, first loss vs full-route reachability, offline learnability "
                 "of one candidate scorer. No game, no RL, no change to A-D, 19 models or 20A results.",
        "section1": {
            "pairs": "each D seed with B's game on the same task (9,600 pairs; not independent tasks)",
            "aggregation": "D seeds averaged within the task, strata d0 = 2, 3, 4, 5+ equal; shared target "
                           "bootstrap of 20A (800 targets, 2,000 reps, seed 0, percentile 95%)",
            "curve": "success and L <= d0 + k for k = 0, 1, 3, 5, 10, 20, 50 and any win (budget 100); controls: "
                     "k = 0 -> Optimal@0, k = 1 -> Optimal@1, k = 10 -> 1 - heavy deviation, any -> success",
            "spl_decomposition": "per pair Delta SPL x common win, x only D, x only B; same weights as the main "
                                 "difference; sum equals the main difference in the point and in every rep",
            "no_threshold": "no winner threshold, no superiority or equivalence claim"},
        "section2": {
            "first_loss": "nav_four_agents.first_loss on B's 20A states and D's v1 replay states; on the optimal "
                          "prefix (clicks + d = d0) the first chosen proposal that is not optimal; every optimal "
                          "branch counts; agreements are automatic, never policy errors",
            "expansion_class": "at each first loss the smallest nested set holding an optimal candidate; wrong "
                               "choices (the binary already held one) are never counted as new coverage",
            "d_reconstruction": "D's states up to its first loss rebuilt from the graph and D's recorded actions "
                                "(nav_route_audit.replay); checked against replay.npz (remaining d, a0 / a1 ok, "
                                "best optimal N4 rank, first_error)",
            "sets": "2 = {N4 1st, Bilge 1st in top 10}; 3 = + N4 2nd; 4 = + A LambdaRank (TF-IDF) 1st in the same "
                    "top 10; 10 = top 10; first maximum on ties; no backfill",
            "task_level": "v1 limits.npz: reachable with set s iff limit <= s; H6 (12) and H8 (18A) per task as "
                          "references, not nested; no pool re-selection or new search",
            "bootstrap": "800 selection targets, shared draws, 2,000 reps, seed 0"},
        "section3": {
            "data": "13's states (hash-checked); train / stop / inner = 560 / 80 / 160 targets of 13; selection "
                    "states never used; R2, H6 and H8 not inputs",
            "candidates": "every valid top-10 position of a state (unique pages; short lists as recorded)",
            "label": "1 iff the candidate's true distance is d - 1; unreachable (-1) and padding never positive",
            "features": list(CAND_FEATURES),
            "features_source": "recorded N4 score and order, recorded Bilge similarity, A LambdaRank (TF-IDF) score "
                               "computed on the same top 10 with the frozen model; margins to the best in the list; "
                               "state fields estimate, first_click, clicks, n_links, n_candidates of nav_env "
                               f"{list(FEATURES)}; no id, BFS, teacher action, future route, outcome or true d",
            "missing": "a non-finite field stops the stage; nothing is filled",
            "training_states": "train part states with at least one optimal candidate in the top 10; states "
                               "without one are left out of training and of early stopping, and kept in every "
                               "evaluation denominator",
            "weights": "each task (target x stratum, three seeds together) weighs SCALE = train candidate rows / "
                       "train tasks; equal over its eligible states, then equal over each state's candidates",
            "model": {"lightgbm_params": ns.PARAMS, "rounds": ns.ROUNDS, "early_stopping": ns.EARLY_STOP,
                      "stop": "stop part, same weighting, weighted logloss", "search": "none"},
            "decision": "highest score inside the allowed set, N4 order on ties",
            "evaluation": "all inner states (agreements included); per set: first-choice hit over all states, "
                          "hit given at least one optimal candidate in the set, perfect-choice coverage; methods: "
                          "N4 first, Bilge first, expected hit of a uniform random choice, rank control (smallest "
                          "sum of N4, Bilge and TF-IDF ranks inside the set, N4 order on ties), scorer; class "
                          "frequency of optimal candidates per set; raw and task-weighted; overall and d = 2, 3, 4+",
            "net_table": "per expansion 2->3, 3->4, 4->10 for the scorer: new coverage, chosen, corrected, broken, "
                         "kept right, net = hit(wide) - hit(narrow)",
            "bootstrap": "160 inner targets, 2,000 reps, seed 0, paired, percentile 95%, empty reps recorded",
            "not_used_for": "no setting or model choice depends on inner results"},
        "cost": {"sample": COST_SAMPLE, "what": "per state from scratch: valid links and N4 ranking of all links, "
                 "Bilge on the top 10, A LambdaRank on the top 10, phase-4 estimate, feature assembly and scorer "
                 "inference; cache reads timed apart; memory as working set"},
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
        raise SystemExit("plan.json differs from the code: registered rules may not change")


# ---------------------------------------------------------------- section 1

def stage_close() -> None:
    _check_plan()
    started = time.perf_counter()
    sel, strata, t_idx, n_t, w = _setup()
    d0 = sel["d0"]
    B, D = fa.load_agent("B", sel), fa.load_d(sel)
    mB = fa.game_metrics(B["reached"], d0, B["clicks"])
    mD = [fa.game_metrics(D["reached"][s], d0, D["clicks"][s]) for s in ns.SEEDS]
    res20 = json.loads((fa.out_dir() / "results.json").read_text(encoding="utf-8"))["results"]
    rec: dict = {"main": {}, "check_20A": {}}
    for m in ("success", "spl", "optimal0", "optimal1", "heavy"):
        r = _diff([x[m] for x in mD], [mB[m]], strata, t_idx, n_t, w)
        rec["main"][m] = r
        ref = res20["differences"]["D-B"][m]
        rec["check_20A"][m] = abs(r["point"] - ref["overall"]) < 1e-12 and np.allclose(r["ci95"], ref["ci95"])
    # pairs, wins and extra clicks
    wonD = np.concatenate([D["reached"][s] for s in ns.SEEDS])
    wonB = np.tile(B["reached"], 3)
    exD = np.concatenate([D["clicks"][s] - d0 for s in ns.SEEDS]).astype(np.float64)
    exB = np.tile(B["clicks"] - d0, 3).astype(np.float64)
    rec["pairs"] = fa.win_split(wonD, wonB, np.concatenate([D["clicks"][s] for s in ns.SEEDS]),
                                np.tile(B["clicks"], 3))
    rec["extra_clicks"] = {
        "own_wins": {"D": extra_stats(exD[wonD]), "B": extra_stats((B["clicks"] - d0)[B["reached"]])},
        "common_wins": {"D": extra_stats(exD[wonD & wonB]), "B": extra_stats(exB[wonD & wonB]),
                        "D_minus_B": extra_stats(exD[wonD & wonB] - exB[wonD & wonB])},
        "only_D": extra_stats(exD[wonD & ~wonB]), "only_B": extra_stats(exB[~wonD & wonB])}
    # success and L <= d0 + k
    curve = {}
    for k in CURVE_K:
        r = _diff([within(D["reached"][s], d0, D["clicks"][s], k) for s in ns.SEEDS],
                  [within(B["reached"], d0, B["clicks"], k)], strata, t_idx, n_t, w)
        pd = fa.strata_mean(_per_task([within(D["reached"][s], d0, D["clicks"][s], k) for s in ns.SEEDS]),
                            strata, t_idx, n_t, None)[0]
        pb = fa.strata_mean(within(B["reached"], d0, B["clicks"], k), strata, t_idx, n_t, None)[0]
        curve["any" if k is None else str(k)] = r | {"D": pd, "B": pb}
    main = rec["main"]
    rec["curve"] = curve
    rec["curve_controls"] = {
        "k0_is_optimal0": abs(curve["0"]["point"] - main["optimal0"]["point"]) < 1e-12,
        "k1_is_optimal1": abs(curve["1"]["point"] - main["optimal1"]["point"]) < 1e-12,
        "k10_is_minus_heavy": abs(curve["10"]["point"] + main["heavy"]["point"]) < 1e-12,
        "any_is_success": abs(curve["any"]["point"] - main["success"]["point"]) < 1e-12}
    # SPL decomposition
    parts = [spl_parts(mD[s]["spl"], mB["spl"], D["reached"][s], B["reached"]) for s in ns.SEEDS]
    dec = {}
    for name in ("common", "only_a", "only_b", "total"):
        point, reps, per = fa.strata_mean(_per_task([p[name] for p in parts]), strata, t_idx, n_t, w)
        dec[name] = {"point": point, "ci95": fa.ci(reps), "by_stratum": per, "_reps": reps}
    total_reps = dec["common"]["_reps"] + dec["only_a"]["_reps"] + dec["only_b"]["_reps"]
    rec["spl_decomposition"] = {"common_wins": dec["common"], "only_D": dec["only_a"], "only_B": dec["only_b"],
                                "sum": dec["total"],
                                "sum_equals_main_point": abs(dec["common"]["point"] + dec["only_a"]["point"]
                                                             + dec["only_b"]["point"] - main["spl"]["point"]) < 1e-12,
                                "sum_equals_main_reps_max_abs": float(np.abs(total_reps - main["spl"]["_reps"]).max())}
    # per seed (single seeds, B's same task)
    rec["per_seed"] = {}
    for s in ns.SEEDS:
        ps = spl_parts(mD[s]["spl"], mB["spl"], D["reached"][s], B["reached"])
        rec["per_seed"][str(s)] = {
            "pairs": fa.win_split(D["reached"][s], B["reached"], D["clicks"][s], B["clicks"]),
            **{n: fa.strata_mean(ps[n], strata, t_idx, n_t, None)[0] for n in ("common", "only_a", "only_b", "total")}}
    rec["seconds"] = round(time.perf_counter() - started, 1)
    _write("close_20A.json", rec)


# ---------------------------------------------------------------- section 2 (workers)

_W: dict = {}


def _init_world() -> None:
    import lightgbm as lgb

    from features import FeatureBuilder
    from nav_pre_rl import _WORLD
    from nav_pre_rl import _init_worker as world
    from nav_rankers import RankerInformation, ranker_dir

    t0 = time.perf_counter()
    world("rankers_v1")
    texts = {"tfidf": _WORLD["ranking"].builder.texts["tfidf"]}
    model = lgb.Booster(model_file=str(ranker_dir() / "A_lambdarank.txt"))
    _WORLD["tfidf"] = RankerInformation(FeatureBuilder(_WORLD["graph"], texts), model, "lambdarank")
    _W.update(world=_WORLD, load_seconds=time.perf_counter() - t0)


def _init_routes() -> None:
    _init_world()
    sel = fa.selection()
    _W["sel"] = sel
    _W["dec"] = []
    for s in ns.SEEDS:
        with np.load(fa.nav_dir() / "ppo_pilot_v1" / "selection" / f"seed{s}_full.npz") as z:
            dec = z["decisions"]
        by_game = [[] for _ in sel["d0"]]
        for row in dec:
            by_game[int(row[0])].append(row)
        _W["dec"].append(by_game)


def tfidf_scores(world: dict, top, n, target, current, clicks) -> np.ndarray:
    s = np.full(K, np.nan)
    s[:n] = world["tfidf"].title_scores(np.asarray(top[:n]), int(target), int(current), int(clicks))
    return s


def _d_prefix(group):
    """D's states up to its first loss for one target's tasks (all seeds)."""
    W, sel = _W["world"], _W["sel"]
    graph = W["graph"]
    target = int(sel["targets"][group[0]])
    dist = graph.distances_to(target)
    rows = []
    for game in group:
        start = int(sel["starts"][game])
        if dist[start] != sel["d0"][game]:
            raise ValueError("start distance mismatch")
        for seed in ns.SEEDS:
            decisions = iter(_W["dec"][seed][game])
            path = [start]
            while True:
                cur, step = path[-1], len(path) - 1
                if dist[cur] == 1:
                    rows.append({"seed": seed, "game": game, "lost": False, "clicks": step + 1})
                    break
                links = graph.neighbors(cur)
                links = links[~np.isin(links, path)]
                scores = W["ranking"].title_scores(links, target, cur, step)
                order = np.argsort(-scores, kind="stable")
                nodes = links[order]
                cand = nodes[:K]
                a1 = int(np.argmax(W["bilge"].title_scores(cand, target, cur, step)))
                ok = dist[nodes] == dist[cur] - 1
                rank = int(np.argmax(ok)) + 1 if np.any(ok) else 0
                action = 0
                if a1:
                    rec = next(decisions)
                    if rec[1] != step or rec[6] != a1:
                        raise ValueError(f"replay mismatch {seed} {game} {step}")
                    action = int(rec[2])
                if not ok[a1 if action else 0]:
                    n = len(cand)
                    top = np.full(K, -1, np.int64)
                    top[:n] = cand
                    d_top = np.full(K, -2, np.int64)
                    d_top[:n] = dist[cand]
                    tf = tfidf_scores(W, top, n, target, cur, step)
                    rows.append({"seed": seed, "game": game, "lost": True, "clicks": step, "d": int(dist[cur]),
                                 "agree": a1 == 0, "a1": a1, "action": action, "n": n, "a0_ok": bool(ok[0]),
                                 "a1_ok": bool(ok[a1]), "rank": rank, "tfidf_top": int(first_max(tf, n)[0]),
                                 "d_top": d_top.tolist()})
                    break
                path.append(int(nodes[a1 if action else 0]))
    return rows


def _b_tfidf(items):
    W = _W["world"]
    return [(i, int(first_max(tfidf_scores(W, top, n, t, c, k), n)[0])) for i, top, n, t, c, k in items]


def _expansion_rows(correct, n, a1, tf, cls) -> np.ndarray:
    """EXP_CLASSES label per first loss: wrong choices keep 'binary_had_optimum'."""
    masks = membership(n, a1, tf)
    small = smallest_set(correct, masks)
    lab = np.where(small == 0, "outside_h1", small.astype(str)).astype("<U20")
    lab = np.where(small == 2, "binary_had_optimum", lab)
    if np.any((cls == "wrong_choice") != (small == 2)):
        raise AssertionError("wrong choices must be exactly the losses whose binary set held an optimum")
    if np.any((cls == "outside_h1") != (small == 0)):
        raise AssertionError("outside-H1 losses must have no optimal candidate in the top 10")
    return lab, masks


def _layer_first(d, clicks) -> dict:
    return {"2": d == 2, "3": d == 3, "4+": d >= 4, "first_click": clicks == 0, "all": np.ones(len(d), bool)}


def at_risk_layers(states: dict, d0_of_game) -> dict:
    """Games (version x game) with a state on the optimal prefix at remaining d = 2, 3, 4+ and at the first click."""
    v, g = np.asarray(states["version"], np.int64), np.asarray(states["game"], np.int64)
    clicks, d = np.asarray(states["clicks"]), np.asarray(states["d"])
    on = clicks + d == np.asarray(d0_of_game)[g]
    key = v * 1_000_000 + g
    return {name: int(len(np.unique(key[on & m]))) for name, m in _layer_first(d, clicks).items()}


def _loss_table(cls, exp, d, clicks, risk: dict) -> dict:
    out = {}
    for name, m in _layer_first(np.asarray(d), np.asarray(clicks)).items():
        out[name] = {"losses": int(m.sum()), "at_risk_games": risk[name],
                     "by_class": {c: int((m & (cls == c)).sum()) for c in fa.ERROR_CLASSES},
                     "by_expansion": {c: int((m & (exp == c)).sum()) for c in EXP_CLASSES}}
    return out


def stage_routes(workers: int) -> None:
    _check_plan()
    started = time.perf_counter()
    if (out_dir() / "routes.json").exists():
        raise FileExistsError(out_dir() / "routes.json")
    sel, strata, t_idx, n_t, w = _setup()
    d0 = sel["d0"]
    B, D = fa.load_agent("B", sel), fa.load_d(sel)
    # B's recorded states at its first losses
    with np.load(_limits_path()) as z:
        limit = z["limit"]
    fl_b = fa.first_loss(B["states"], d0)
    st = B["states"]
    keys = _b_keys(sel)
    lossB = sorted(fl_b["losses"].items())
    rowsB = []
    for key, (clicks, d, cls) in lossB:
        g = key % 1_000_000
        i = keys["index"][(g, clicks)]
        rowsB.append((i, g, clicks, d, cls))
    items = [(i, keys["top"][i], int(keys["n"][i]), int(sel["targets"][g]), int(keys["current"][i]), c)
             for i, g, c, _d, _cls in rowsB]
    groups = [np.flatnonzero(sel["targets"] == t).tolist() for t in np.unique(sel["targets"])]
    chunks = [items[i::max(1, workers * 4)] for i in range(max(1, workers * 4))]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_routes) as pool:
        tfB = dict(r for part in pool.map(_b_tfidf, chunks) for r in part)
        t_b = time.perf_counter() - t0
        d_rows = [r for part in pool.map(_d_prefix, groups) for r in part]
        t_d = time.perf_counter() - t0 - t_b
    # B expansion classes
    idx = np.array([r[0] for r in rowsB])
    clsB = np.array([r[4] for r in rowsB])
    corrB = candidate_correct(keys["d_top"][idx], st["d"][idx], keys["n"][idx])
    expB, masksB = _expansion_rows(corrB, keys["n"][idx], keys["a1"][idx], np.array([tfB[i] for i in idx]), clsB)
    # D: reconstruction checked against replay.npz and the first_loss classes
    fl_d = fa.first_loss(D["states"], d0)
    lost = [r for r in d_rows if r["lost"]]
    clsD = np.array([fl_d["losses"][r["seed"] * 1_000_000 + r["game"]][2] for r in lost])
    mismatch = sum(fl_d["losses"][r["seed"] * 1_000_000 + r["game"]][:2] != (r["clicks"], r["d"]) for r in lost)
    rep = _replay_first(D)
    rep_bad = sum(rep[(r["seed"], r["game"])] != (r["clicks"], r["d"], r["a0_ok"], r["a1_ok"], r["rank"], r["agree"])
                  for r in lost)
    never = {(r["seed"], r["game"]) for r in d_rows if not r["lost"]}
    corrD = candidate_correct(np.array([r["d_top"] for r in lost]), [r["d"] for r in lost], [r["n"] for r in lost])
    expD, masksD = _expansion_rows(corrD, [r["n"] for r in lost], [r["a1"] for r in lost],
                                   [r["tfidf_top"] for r in lost], clsD)
    first_error_codes = {"outside_h1": 1, "outside_proposals_agreement": 2, "outside_proposals_disagreement": 2,
                         "wrong_choice": 3}
    rec: dict = {"reconstruction": {
        "D_losses": len(lost), "D_never_lost": len(never), "D_games": len(d_rows),
        "first_loss_mismatch": int(mismatch), "replay_field_mismatch": int(rep_bad),
        "first_error_code_mismatch": int(sum(first_error_codes[c] != rep[("code", r["seed"], r["game"])]
                                             for c, r in zip(clsD, lost, strict=True))),
        "never_lost_equals_optimal_wins": len(never) == int(sum(
            (D["reached"][s] & (D["clicks"][s] == d0)).sum() for s in ns.SEEDS)),
        "seconds": {"B_tfidf": round(t_b, 1), "D_prefix": round(t_d, 1)}}}
    if mismatch or rep_bad or rec["reconstruction"]["first_error_code_mismatch"]:
        raise SystemExit(f"D reconstruction differs from the records: {rec['reconstruction']}")
    # loss tables (deviation counts and at-risk numbers)
    for name, fl, cls, exp, dd, cc, games in (
            ("B", fl_b, clsB, expB, np.array([r[3] for r in rowsB]), np.array([r[2] for r in rowsB]), 3200),
            ("D", fl_d, clsD, expD, np.array([r["d"] for r in lost]), np.array([r["clicks"] for r in lost]), 9600)):
        never_lost = games - len(fl["losses"])
        states = B["states"] if name == "B" else D["states"]
        rec[name] = {"games": games, "losses": len(fl["losses"]), "never_lost_optimal_win": never_lost,
                     "candidate_limited_share": float(np.isin(cls, ["outside_proposals_agreement",
                                                                    "outside_proposals_disagreement",
                                                                    "outside_h1"]).mean()),
                     "at_risk_by_d": fl["at_risk"], "tables": _loss_table(cls, exp, dd, cc, at_risk_layers(states, d0))}
    # unique set sizes at the first losses
    rec["unique_sizes_at_losses"] = {
        name: {s: {int(k): int(v) for k, v in zip(*np.unique(m[s].sum(axis=1), return_counts=True), strict=True)}
               for s in SETS} for name, m in (("B", masksB), ("D", masksD))}
    # wrong choices: extra candidates that are also optimal (not counted as new coverage)
    rec["wrong_choice_extra_optimal"] = {}
    for name, corr, masks, exp in (("B", corrB, masksB, expB), ("D", corrD, masksD, expD)):
        m = exp == "binary_had_optimum"
        rec["wrong_choice_extra_optimal"][name] = {
            "losses": int(m.sum()),
            **{f"set{s}_adds_optimal": int((m & (corr & masks[s] & ~masks[2]).any(axis=1)).sum()) for s in (3, 4, 10)}}
    # task level
    rec["task_level"] = _task_level(sel, strata, t_idx, n_t, w, limit)
    # intersection: local class at the first loss x the task's limit
    lim_cat = np.where(limit <= 2, "2", np.where(limit <= 3, "3", np.where(limit <= 4, "4",
                       np.where(limit <= 10, "10", ">10"))))
    inter = {}
    for name, games_of, exp, versions in (
            ("B", [r[1] for r in rowsB], expB, 1), ("D", [r["game"] for r in lost], expD, 3)):
        games_of = np.asarray(games_of)
        tab = {c: {L: int(((exp == c) & (lim_cat[games_of] == L)).sum()) for L in ("2", "3", "4", "10", ">10")}
               for c in EXP_CLASSES}
        never_games = (np.flatnonzero(B["reached"] & (B["clicks"] == d0)) if name == "B"
                       else np.array([g for _s, g in never]))
        tab["never_lost"] = {L: int((lim_cat[never_games] == L).sum()) for L in ("2", "3", "4", "10", ">10")}
        inter[name] = {"versions": versions, "table": tab}
    rec["intersection"] = inter
    rec["seconds"] = round(time.perf_counter() - started, 1)
    rec["memory_mb"] = working_set_mb()
    _write("routes.json", rec)


def _b_keys(sel) -> dict:
    """B's 20A state rows with their top-10 lists (chunk hashes checked)."""
    from nav_training_states import KEY_FIELDS

    manifest = fa._manifest()
    parts = {}
    for c in range(len(fa.chunk_plan(sel["targets"]))):
        name = f"B_chunk{c:02d}"
        f = fa.out_dir() / "chunks" / f"{name}.npz"
        if sha256(f) != manifest["chunks"][name]["sha256"]:
            raise SystemExit(f"{name} changed")
        with np.load(f) as z:
            for k in ("keys", "top_nodes", "label_d_top"):
                parts.setdefault(k, []).append(z[k])
    a = {k: np.concatenate(v) for k, v in parts.items()}
    kf = {n: a["keys"][:, i].astype(np.int64) for i, n in enumerate(KEY_FIELDS)}
    index = {(int(g), int(c)): i for i, (g, c) in enumerate(zip(kf["game"], kf["clicks"], strict=True))}
    return {"index": index, "top": a["top_nodes"].astype(np.int64), "n": kf["n_cand"], "a1": kf["a1"],
            "current": kf["current"], "d_top": a["label_d_top"].astype(np.int64)}


def _replay_first(D) -> dict:
    """Per (seed, game): the replay.npz fields of the first loss state, and its first_error code."""
    with np.load(fa.nav_dir() / "route_audit_v1" / "replay.npz") as z:
        r, cols = z["records"], [str(c) for c in z["columns"]]
    c = {n: r[:, i] for i, n in enumerate(cols)}
    out = {}
    for i in np.flatnonzero(c["first_error"] > 0):
        s, g = int(c["seed"][i]), int(c["game"][i])
        out[(s, g)] = (int(c["clicks"][i]), int(c["remaining"][i]), bool(c["a0_ok"][i]), bool(c["a1_ok"][i]),
                       int(c["n4_best_rank"][i]), bool(c["agree"][i]))
        out[("code", s, g)] = int(c["first_error"][i])
    return out


def _task_level(sel, strata, t_idx, n_t, w, limit) -> dict:
    r12, r18 = _pool_reach("12", ("H1", "H4", "H5", "H6")), _pool_reach("18A", ("H7", "H8"))
    reach = {str(s): (limit <= s).astype(np.float64) for s in SETS}
    reach |= {"H6": (r12["H6"] == 1).astype(np.float64), "H8": (r18["H8"] == 1).astype(np.float64)}
    if np.any(r12["H6"] < 0) or np.any(r18["H8"] < 0):
        raise SystemExit("unresolved H6 / H8 tasks")
    nested = all(np.all(reach[str(a)] <= reach[str(b)]) for a, b in EXPANSIONS)
    out = {"nested_per_task": bool(nested), "counts": {}, "share": {}, "paired": {}, "by_stratum_counts": {}}
    for name, v in reach.items():
        point, reps, per = fa.strata_mean(v, strata, t_idx, n_t, w)
        out["counts"][name] = int(v.sum())
        out["share"][name] = {"point": point, "ci95": fa.ci(reps), "by_stratum": per}
        out["by_stratum_counts"][name] = {s: int(v[strata == s].sum()) for s in fa.STRATA}
    for a, b in (("3", "2"), ("4", "3"), ("10", "4"), ("H6", "10"), ("H8", "10"), ("H8", "H6")):
        point, reps, per = fa.strata_mean(reach[a] - reach[b], strata, t_idx, n_t, w)
        out["paired"][f"{a}-{b}"] = {"point": point, "ci95": fa.ci(reps), "by_stratum": per,
                                    "gained": int(((reach[a] == 1) & (reach[b] == 0)).sum()),
                                    "lost": int(((reach[a] == 0) & (reach[b] == 1)).sum())}
    out["new_tasks"] = {b: int(((reach[str(b)] == 1) & (reach[str(a)] == 0)).sum()) for a, b in EXPANSIONS}
    out["transitions"] = {}
    for ref in ("H6", "H8"):
        for base in ("10", "4"):
            x, y = reach[base] == 1, reach[ref] == 1
            out["transitions"][f"{ref}_vs_{base}"] = {
                "both": int((x & y).sum()), "only_" + base: int((x & ~y).sum()),
                "only_" + ref: int((~x & y).sum()), "neither": int((~x & ~y).sum())}
    return out


# ---------------------------------------------------------------- section 3: features

def _features_manifest() -> dict:
    p = out_dir() / "features" / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"chunks": {}}


def _feature_chunk(name: str):
    from nav_training_states import KEY_FIELDS

    W = _W["world"]
    f = ns.dir13() / "chunks" / f"{name}.npz"
    with np.load(f) as z:
        keys, top = z["keys"], z["top_nodes"]
    kf = {n: keys[:, i] for i, n in enumerate(KEY_FIELDS)}
    t0 = time.perf_counter()
    scores = np.full((len(keys), K), np.nan, np.float32)
    secs = np.zeros(len(keys), np.float32)
    for i in range(len(keys)):
        t1 = time.perf_counter()
        scores[i] = tfidf_scores(W, top[i], int(kf["n_cand"][i]), kf["target"][i], kf["current"][i], kf["clicks"][i])
        secs[i] = time.perf_counter() - t1
    return name, sha256(f), scores, secs, time.perf_counter() - t0, working_set_mb()[1], _W["load_seconds"]


def stage_features(workers: int) -> None:
    _check_plan()
    m13 = json.loads((ns.dir13() / "manifest.json").read_text(encoding="utf-8"))
    d = out_dir() / "features"
    d.mkdir(exist_ok=True)
    manifest = _features_manifest()
    for name, e in manifest["chunks"].items():
        if sha256(d / f"{name}.npz") != e["sha256"] or e["source_sha256"] != m13["chunks"][name]["sha256"]:
            raise SystemExit(f"feature chunk {name} changed")
    todo = [n for n in sorted(m13["chunks"]) if n not in manifest["chunks"]]
    print(f"{len(todo)} feature chunks to compute", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_world) as pool:
        for i, (name, src, scores, secs, seconds, peak, load) in enumerate(pool.map(_feature_chunk, todo), 1):
            if src != m13["chunks"][name]["sha256"]:
                raise SystemExit(f"13 chunk {name} changed")
            tmp = d / f"{name}.tmp.npz"
            np.savez_compressed(tmp, tfidf=scores, seconds=secs)
            tmp.replace(d / f"{name}.npz")
            manifest["chunks"][name] = {"sha256": sha256(d / f"{name}.npz"), "source_sha256": src,
                                        "states": int(len(scores)), "seconds": round(seconds, 1),
                                        "peak_mb": round(peak), "worker_load_s": round(load, 1)}
            manifest |= {"workers": workers, "code_sha256": sha256(Path(__file__).resolve())}
            write_json(d / "manifest.json", manifest)
            el = time.perf_counter() - started
            print(f"{name}: {seconds:.0f} s, peak {peak:.0f} MB ({i}/{len(todo)}, ~{el / i * (len(todo) - i) / 60:.0f}"
                  f" min left)", flush=True)
    manifest["complete"] = len(manifest["chunks"]) == len(m13["chunks"])
    write_json(d / "manifest.json", manifest)


def load_candidates() -> dict:
    """13's states with TF-IDF scores; per-state masks, labels and proposal indices."""
    d = ns.load13()
    rec = d["rec"]
    manifest = _features_manifest()
    m13 = d["manifest"]
    if not manifest.get("complete"):
        raise SystemExit("features incomplete")
    tf, secs = [], []
    for name in sorted(m13["chunks"]):
        f = out_dir() / "features" / f"{name}.npz"
        e = manifest["chunks"][name]
        if sha256(f) != e["sha256"] or e["source_sha256"] != m13["chunks"][name]["sha256"]:
            raise SystemExit(f"feature chunk {name} changed")
        with np.load(f) as z:
            tf.append(z["tfidf"])
            secs.append(z["seconds"])
    tfidf = np.concatenate(tf).astype(np.float64)
    keys = d["keys"]
    n = keys["n_cand"]
    a1 = keys["a1"]
    if not np.array_equal(a1, first_max(rec["top_bilge"], n)):
        raise SystemExit("recorded a1 is not the first Bilge maximum")
    tft = first_max(tfidf, n)
    dc = rec["label_d_current"].astype(np.int64)
    correct = candidate_correct(rec["label_d_top"], dc, n)
    return {"d": d, "tfidf": tfidf, "tfidf_seconds": np.concatenate(secs), "n": n, "a1": a1, "tfidf_top": tft,
            "dc": dc, "correct": correct, "masks": membership(n, a1, tft)}


def stage_train() -> None:
    import lightgbm as lgb

    _check_plan()
    started = time.perf_counter()
    if (out_dir() / "training.json").exists():
        raise FileExistsError(out_dir() / "training.json")
    c = load_candidates()
    rec, part, task = c["d"]["rec"], c["d"]["part"], c["d"]["task"]
    x, valid = candidate_matrix(rec["top_n4"], rec["top_bilge"], c["tfidf"], rec["raw"], c["n"])
    y = c["correct"][valid].astype(np.float32)
    state_of = np.nonzero(valid)[0]
    has_pos = c["correct"].any(axis=1)
    out: dict = {"states": {}}
    w_state = {}
    tr_rows = (part[state_of] == 0) & has_pos[state_of]
    scale = tr_rows.sum() / len(np.unique(task[(part == 0) & has_pos]))
    for p, pname in enumerate(ns.PARTS):
        elig = (part == p) & has_pos
        w_state[p] = candidate_weights(task, elig, c["n"], scale)
        sums = np.bincount(np.unique(task[elig], return_inverse=True)[1],
                           weights=(w_state[p] * c["n"])[elig])
        out["states"][pname] = {"states": int((part == p).sum()), "eligible": int(elig.sum()),
                                "no_optimal_in_top10": int(((part == p) & ~has_pos).sum()),
                                "candidates": int(((part[state_of] == p) & has_pos[state_of]).sum()),
                                "tasks": int(len(sums)), "max_abs_task_dev": float(np.abs(sums - scale).max()),
                                "positive_share": float(y[(part[state_of] == p) & has_pos[state_of]].mean())}
    st_rows = (part[state_of] == 1) & has_pos[state_of]
    wr = (w_state[0] + w_state[1])[state_of]
    train = lgb.Dataset(x[tr_rows], label=y[tr_rows], weight=wr[tr_rows], feature_name=list(CAND_FEATURES),
                        free_raw_data=False, params={"verbose": -1})
    stop = lgb.Dataset(x[st_rows], label=y[st_rows], weight=wr[st_rows], reference=train, free_raw_data=False)
    evals: dict = {}
    t0 = time.perf_counter()
    booster = lgb.train(ns.PARAMS, train, num_boost_round=ns.ROUNDS, valid_sets=[stop], valid_names=["stop"],
                        callbacks=[lgb.early_stopping(ns.EARLY_STOP, verbose=False), lgb.record_evaluation(evals)])
    fit_s = time.perf_counter() - t0
    (out_dir() / "models").mkdir(exist_ok=True)
    f = out_dir() / "models" / "scorer.txt"
    booster.save_model(str(f), num_iteration=booster.best_iteration)
    probe = np.flatnonzero(part[state_of] == 2)
    p_mem = booster.predict(x[probe], num_iteration=booster.best_iteration)
    p_disk = lgb.Booster(model_file=str(f)).predict(x[probe], num_threads=1)
    out |= {"scale": float(scale), "best_iteration": int(booster.best_iteration),
            "stop_logloss": float(evals["stop"]["binary_logloss"][booster.best_iteration - 1]),
            "fit_seconds": round(fit_s, 1), "file": f.name, "sha256": sha256(f),
            "reload_max_abs_diff": float(np.abs(p_mem - p_disk).max()),
            "feature_importance_gain": dict(zip(CAND_FEATURES, booster.feature_importance(
                "gain", iteration=booster.best_iteration).tolist(), strict=True)),
            "train_rows": int(tr_rows.sum()), "stop_rows": int(st_rows.sum()),
            "seconds": round(time.perf_counter() - started, 1), "memory_mb": working_set_mb()}
    print(json.dumps({k: out[k] for k in ("best_iteration", "stop_logloss", "train_rows", "reload_max_abs_diff")}),
          flush=True)
    _write("training.json", out)


# ---------------------------------------------------------------- section 3: evaluation

def _tw(values, mask, task, t_of_task, n_t, w) -> dict:
    v = np.asarray(values, np.float64)[mask]
    pt, reps, empty, n_tasks = fa.task_weighted_ratio(v, task[mask], t_of_task[mask], n_t, w)
    return {"raw": float(v.mean()) if v.size else float("nan"), "task_weighted": pt, "ci95": fa.ci(reps),
            "states": int(mask.sum()), "tasks": n_tasks, "empty_reps": empty, "_reps": reps}


def stage_evaluate() -> None:
    import lightgbm as lgb

    _check_plan()
    started = time.perf_counter()
    if (out_dir() / "learnability.json").exists():
        raise FileExistsError(out_dir() / "learnability.json")
    c = load_candidates()
    rec, part, task = c["d"]["rec"], c["d"]["part"], c["d"]["task"]
    inner = part == 2
    sample = c["d"]["sample"]
    tgt = sample["targets"][task]
    targets = inner_targets(sample["targets"], sample["part"])
    t_of = np.searchsorted(targets, np.where(inner, tgt, targets[0]))
    n_t = len(targets)
    w = fa.draws(n_t)
    x, valid = candidate_matrix(rec["top_n4"][inner], rec["top_bilge"][inner], c["tfidf"][inner], rec["raw"][inner],
                                c["n"][inner])
    model = lgb.Booster(model_file=str(out_dir() / "models" / "scorer.txt"))
    t0 = time.perf_counter()
    p = np.full(valid.shape, -np.inf)
    p[valid] = model.predict(x, num_threads=1)
    pred_s = time.perf_counter() - t0
    corr = c["correct"][inner]
    masks = {s: m[inner] for s, m in c["masks"].items()}
    n = c["n"][inner]
    rank_sum = (np.arange(K)[None, :] + ranks_desc(rec["top_bilge"][inner], n) + ranks_desc(c["tfidf"][inner], n))
    a1 = c["a1"][inner]
    rows = np.arange(len(n))
    tk, tt = task[inner], t_of[inner]
    layers = {"all": np.ones(len(n), bool), "2": c["dc"][inner] == 2, "3": c["dc"][inner] == 3,
              "4+": c["dc"][inner] >= 4}
    hits, cov = {}, {}
    out: dict = {"states": int(inner.sum()), "targets": n_t, "tasks": int(len(np.unique(tk))),
                 "predict_seconds": round(pred_s, 2), "sets": {}}
    for s in SETS:
        m = masks[s]
        cov[s] = (corr & m).any(axis=1)
        h = {"n4_first": corr[:, 0], "bilge_first": corr[rows, a1],
             "random_expected": (corr & m).sum(axis=1) / m.sum(axis=1),
             "rank_control": corr[rows, choose(-rank_sum, m)], "scorer": corr[rows, choose(p, m)],
             "perfect": cov[s]}
        hits[s] = h
        blk = {"unique_candidates": {int(k): int(v) for k, v in zip(*np.unique(m.sum(axis=1), return_counts=True),
                                                                   strict=True)},
               "class_frequency": float(corr[m].mean()), "layers": {}}
        for L, lm in layers.items():
            e = {"coverage": _tw(cov[s], lm, tk, tt, n_t, w)}
            for name, v in h.items():
                if name == "perfect":
                    continue
                e[f"hit_all_{name}"] = _tw(v, lm, tk, tt, n_t, w)
                e[f"hit_given_cover_{name}"] = _tw(v, lm & cov[s], tk, tt, n_t, w)
            for name in ("n4_first", "bilge_first", "rank_control", "random_expected"):
                e[f"scorer_minus_{name}"] = _tw(h["scorer"].astype(float) - h[name], lm, tk, tt, n_t, w)
            e["class_frequency"] = float(corr[lm][m[lm]].mean())
            blk["layers"][L] = e
        out["sets"][str(s)] = blk
    out["net"] = {}
    for a, b in EXPANSIONS:
        nt = net_table(hits[a]["scorer"], hits[b]["scorer"], cov[a], cov[b])
        e = {}
        for L, lm in layers.items():
            cnt = {k: int((v[lm] != 0).sum()) if k != "net" else int(v[lm].sum()) for k, v in nt.items()}
            e[L] = {"counts": cnt, "check": cnt["new_coverage_chosen"] + cnt["corrected"] - cnt["broken"] == cnt["net"],
                    "net_hit": _tw(nt["net"], lm, tk, tt, n_t, w),
                    "coverage_gain": _tw(cov[b].astype(float) - cov[a], lm, tk, tt, n_t, w),
                    "random_net": _tw(hits[b]["random_expected"] - hits[a]["random_expected"], lm, tk, tt, n_t, w),
                    "rank_control_net": _tw(hits[b]["rank_control"].astype(float) - hits[a]["rank_control"], lm, tk,
                                            tt, n_t, w),
                    **{f"{k}_tw": _tw(v.astype(float), lm, tk, tt, n_t, w)
                       for k, v in nt.items() if k in ("new_coverage", "new_coverage_chosen", "corrected", "broken")}}
        out["net"][f"{a}->{b}"] = e
    out["seconds"] = round(time.perf_counter() - started, 1)
    out["memory_mb"] = working_set_mb()
    _write("learnability.json", out)


# ---------------------------------------------------------------- cost

def stage_cost() -> None:
    import lightgbm as lgb

    from nav_env import FEATURES
    from nav_training_states import valid_links

    _check_plan()
    if (out_dir() / "cost.json").exists():
        raise FileExistsError(out_dir() / "cost.json")
    t_load = time.perf_counter()
    _init_world()
    load_s = time.perf_counter() - t_load
    W = _W["world"]
    t_c = time.perf_counter()
    c = load_candidates()
    cache_s = time.perf_counter() - t_c
    rec, part = c["d"]["rec"], c["d"]["part"]
    keys = c["d"]["keys"]
    rng = np.random.default_rng(COST_SAMPLE["seed"])
    idx = np.sort(rng.choice(np.flatnonzero(part == 2), COST_SAMPLE["states"], replace=False))
    games = rec["games"]
    row_of = {(int(s), int(g)): i for i, (s, g) in enumerate(zip(games[:, 0], games[:, 1], strict=True))}
    model = lgb.Booster(model_file=str(out_dir() / "models" / "scorer.txt"))
    f = {name: i for i, name in enumerate(FEATURES)}
    times = {k: [] for k in ("valid_links", "n4_all_links", "bilge_top10", "tfidf_top10", "estimate", "assemble",
                             "scorer", "cache_read")}
    bad = {"n4_top10": 0, "bilge": 0, "tfidf": 0, "estimate": 0}
    for i in idx:
        s, g, clicks = int(keys["seed"][i]), int(keys["game"][i]), int(keys["clicks"][i])
        cur, tgt = int(keys["current"][i]), int(keys["target"][i])
        r = row_of[(s, g)]
        path = rec["path_nodes"][rec["path_offsets"][r]:rec["path_offsets"][r + 1]][:clicks + 1]
        t = time.perf_counter()
        links = valid_links(W["graph"], path)
        times["valid_links"].append(time.perf_counter() - t)
        t = time.perf_counter()
        sc = np.asarray(W["ranking"].title_scores(links, tgt, cur, clicks), np.float64)
        top = links[np.argsort(-sc, kind="stable")[:K]]
        times["n4_all_links"].append(time.perf_counter() - t)
        n = len(top)
        bad["n4_top10"] += not np.array_equal(top, rec["top_nodes"][i, :n])
        t = time.perf_counter()
        bil = np.asarray(W["bilge"].title_scores(top, tgt, cur, clicks), np.float64)
        times["bilge_top10"].append(time.perf_counter() - t)
        bad["bilge"] += not np.allclose(bil, rec["top_bilge"][i, :n], atol=1e-5)
        t = time.perf_counter()
        tf = tfidf_scores(W, top, n, tgt, cur, clicks)
        times["tfidf_top10"].append(time.perf_counter() - t)
        bad["tfidf"] += not np.allclose(tf[:n], c["tfidf"][i, :n], atol=1e-6)
        t = time.perf_counter()
        est = float(-W["phase4"].title_scores(top[:1], tgt, cur, clicks)[0])
        times["estimate"].append(time.perf_counter() - t)
        bad["estimate"] += abs(est - rec["raw"][i, f["estimate"]]) > 1e-6
        t = time.perf_counter()
        x, _v = candidate_matrix(rec["top_n4"][i:i + 1], rec["top_bilge"][i:i + 1], c["tfidf"][i:i + 1],
                                 rec["raw"][i:i + 1], c["n"][i:i + 1])
        times["assemble"].append(time.perf_counter() - t)
        t = time.perf_counter()
        model.predict(x, num_threads=1)
        times["scorer"].append(time.perf_counter() - t)
        t = time.perf_counter()
        _ = (rec["top_nodes"][i], rec["top_n4"][i], rec["top_bilge"][i], c["tfidf"][i])
        times["cache_read"].append(time.perf_counter() - t)
    ms = {k: {"mean_ms": float(np.mean(v) * 1e3), "p95_ms": float(np.percentile(v, 95) * 1e3)}
          for k, v in times.items()}
    tf_all = c["tfidf_seconds"]
    out = {"sample": COST_SAMPLE, "states": int(len(idx)), "per_state": ms, "audit_mismatches": bad,
           "world_load_seconds": round(load_s, 1), "cached_records_load_seconds": round(cache_s, 1),
           "features_stage_tfidf": {"states": int(len(tf_all)), "mean_ms": float(tf_all.mean() * 1e3),
                                    "p95_ms": float(np.percentile(tf_all, 95) * 1e3),
                                    "total_seconds": float(tf_all.sum())},
           "memory_mb": working_set_mb()}
    if any(bad.values()):
        print(f"audit mismatches: {bad}", flush=True)
    _write("cost.json", out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("check", "register", "close", "routes", "features", "train", "evaluate",
                                          "cost"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args(argv)
    {"check": stage_check, "register": stage_register, "close": stage_close, "train": stage_train,
     "evaluate": stage_evaluate, "cost": stage_cost,
     "routes": lambda: stage_routes(args.workers), "features": lambda: stage_features(args.workers)}[args.stage]()


if __name__ == "__main__":
    sys.exit(main())
