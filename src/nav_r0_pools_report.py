"""Tables of the R0 pool measurement (P3, session 12) from the saved chunks. Selection results are exploratory."""
import json
import time

import numpy as np

from nav_r0_pools import POOLS, REACH_FIELDS, REACH_POOLS, ROW_FIELDS, STATE_FIELDS, out_dir, sha256, write_json
from nav_route_audit import OUT as AUDIT
from nav_sets import load_development_set, nav_root

BUCKETS = ("1", "2", "3-5", "6-10", "11-20", "21-50", "none")
NEEDS = {"H1": ("t_n4",), "H2": ("t_n4",), "H3": ("t_n4",), "H4": ("t_bilge",),
         "H5": ("t_n4", "t_bilge", "t_turns"), "H6": ("t_n4", "t_bilge", "t_tfidf", "t_turns")}
BOOTSTRAP = 2000


def rank_bucket(rank: int) -> str:
    if rank == 0:
        return "none"
    for limit, name in ((1, "1"), (2, "2"), (5, "3-5"), (10, "6-10"), (20, "11-20"), (50, "21-50")):
        if rank <= limit:
            return name
    return "none"


def bootstrap_total(diff: np.ndarray, reps: int = BOOTSTRAP, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the summed per-target difference, resampling targets."""
    rng = np.random.default_rng(seed)
    totals = diff[rng.integers(0, len(diff), size=(reps, len(diff)))].sum(axis=1)
    return float(np.percentile(totals, 2.5)), float(np.percentile(totals, 97.5))


def coverage(rows: dict, mask: np.ndarray) -> dict:
    has_opt = mask & (rows["optimal"] > 0)
    out = {"states": int(mask.sum()), "without_optimal_link": int((mask & (rows["optimal"] == 0)).sum()),
           "short_lists": int((has_opt & (rows["links"] <= 10)).sum())}
    long = has_opt & (rows["links"] > 10)
    for p in POOLS:
        ranks = rows[f"{p}_rank"][has_opt].astype(int)
        buckets = {b: 0 for b in BUCKETS}
        for r in ranks.tolist():
            buckets[rank_bucket(r)] += 1
        out[p] = {"any": float(rows[f"{p}_any"][has_opt].mean()) if has_opt.any() else None,
                  "any_count": int(rows[f"{p}_any"][has_opt].sum()),
                  "any_long_lists": float(rows[f"{p}_any"][long].mean()) if long.any() else None,
                  "covered": float(np.nanmean(rows[f"{p}_covered"][has_opt])) if has_opt.any() else None,
                  "first_rank": buckets}
    return out


def stage_report() -> None:
    started = time.perf_counter()
    out = out_dir()
    path = out / "pools.json"
    if path.exists():
        raise FileExistsError(path)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    parts = []
    for entry in manifest["chunks"]:
        file = out / "chunks" / entry["file"]
        if sha256(file) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {file}")
        with np.load(file) as f:
            parts.append({k: f[k] for k in f.files})
    if sum(e["targets"] for e in manifest["chunks"]) != 800:
        raise ValueError("Measurement incomplete")
    pairs = load_development_set("selection")
    rows_arr = np.concatenate([p["rows"] for p in parts])
    states = np.concatenate([p["states"] for p in parts])
    reach_arr = np.concatenate([p["reach"] for p in parts])
    with np.load(nav_root() / AUDIT / "replay.npz") as f:
        if len(f["records"]) != len(rows_arr):
            raise ValueError("Not every recorded state was measured")
    rows = {name: rows_arr[:, i] for i, name in enumerate(ROW_FIELDS)}
    reach = {name: reach_arr[:, i] for i, name in enumerate(REACH_FIELDS)}
    order = np.argsort(reach["game"])
    reach = {k: v[order] for k, v in reach.items()}
    if not np.array_equal(reach["game"], np.arange(len(pairs.starts))):
        raise ValueError("Missing reachability tasks")

    scopes = {"start": (rows["clicks"] == 0) & (rows["seed"] == 0), "optimal_prefix": rows["on_path"] == 1,
              "all_visits": np.ones(len(rows_arr), bool)}
    tables = {}
    for scope, mask in scopes.items():
        tables[scope] = {"all": coverage(rows, mask)}
        for d in (2, 3):
            tables[scope][f"remaining_{d}"] = coverage(rows, mask & (rows["remaining"] == d))

    s = {name: states[:, i] for i, name in enumerate(STATE_FIELDS)}
    latency = {}
    for p in POOLS:
        ms = sum(s[name] for name in NEEDS[p]) * 1000
        latency[p] = {"mean_ms": float(ms.mean()), "p50_ms": float(np.percentile(ms, 50)),
                      "p95_ms": float(np.percentile(ms, 95))}
    sources = {name: {"mean_ms": float(s[name].mean() * 1000), "p95_ms": float(np.percentile(s[name], 95) * 1000)}
               for name in ("t_n4", "t_bilge", "t_tfidf", "t_turns")}

    with np.load(nav_root() / AUDIT / "limits.npz") as f:
        limit = f["limit"]
    strata = np.minimum(pairs.distances, 5)
    result = {p: reach[f"{p}_reach"] for p in REACH_POOLS}
    result["H2"] = (limit <= 20).astype(int)
    result["H3"] = (limit <= 50).astype(int)
    h1_v1 = (limit <= 10).astype(int)
    reach_table = {}
    for p in POOLS:
        r = result[p]
        reach_table[p] = {"reachable": int((r == 1).sum()), "unresolved": int((r == -1).sum()),
                          "rate": float((r == 1).mean()),
                          "by_start_distance": {str(d): int(((r == 1) & (strata == d)).sum()) for d in (2, 3, 4, 5)},
                          "median_expanded": float(np.median(reach[f"{p}_expanded"])) if p in REACH_POOLS else None,
                          "max_expanded": int(reach[f"{p}_expanded"].max()) if p in REACH_POOLS else None}
    targets = np.unique(pairs.targets)
    index = np.searchsorted(targets, pairs.targets)
    paired = {}
    for p in POOLS:
        if p == "H1":
            continue
        both = (result[p] >= 0) & (result["H1"] >= 0)
        diff = np.bincount(index[both], weights=(result[p][both] - result["H1"][both]), minlength=len(targets))
        low, high = bootstrap_total(diff.astype(int))
        paired[p] = {"tasks_compared": int(both.sum()), "difference_tasks": int(diff.sum()),
                     "difference_points": float(diff.sum() / both.sum() * 100), "ci95_tasks": [low, high],
                     "targets_better": int((diff > 0).sum()), "targets_worse": int((diff < 0).sum())}
    same_budget = ("H1", "H4", "H5", "H6")
    cov23 = {p: (tables["all_visits"]["remaining_2"][p]["any"] + tables["all_visits"]["remaining_3"][p]["any"]) / 2
             for p in same_budget}
    best = sorted(same_budget, key=lambda p: (-reach_table[p]["reachable"], -cov23[p], latency[p]["mean_ms"]))
    report = {
        "rows": int(len(rows_arr)), "unique_states": int(len(states)), "tasks": int(len(reach["game"])),
        "coverage": tables, "latency_by_pool": latency, "latency_by_source": sources,
        "memory_mb": manifest["memory_mb"], "run_seconds": sum(e["seconds"] for e in manifest["chunks"]),
        "reachability": reach_table,
        "h1_matches_v1_limits": int((result["H1"] == h1_v1).sum()),
        "paired_vs_h1": paired,
        "selection_rule": {"order": best, "coverage_d2_d3": cov23, "best_r0": best[0]},
        "seconds": round(time.perf_counter() - started, 1),
    }
    write_json(path, report)
    print(f"Saved {path}; best R0 by the preregistered rule: {best[0]}")
