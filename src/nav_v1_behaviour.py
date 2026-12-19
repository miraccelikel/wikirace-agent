"""Describe what the frozen PPO-Full v1 agent does in its games (read-only, no replay).

Inputs are existing records only:
- final test results (``ppo_final_v1/results.npz``, 12,000 tasks x 3 seeds), for outcomes and route lengths;
- selection-set PPO games (``ppo_pilot_v1/selection``) and their decision audit (``route_audit_v1/replay.npz``),
  for what happens near the target in lost games. Final test records keep no per-step distances.

Writes ``nav/v1_behaviour/summary.json``. Nothing is trained, replayed or re-scored.
"""
import json

import numpy as np

from nav_sets import nav_root

SEEDS = range(3)
BUDGET = 100
EXCESS_BINS = ((0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, None))
STRATA = ("2", "3", "4", "5+")


def excess_table(excess):
    """Share of games in each excess-click bin (bins from EXCESS_BINS)."""
    excess = np.asarray(excess)
    rows = []
    for lo, hi in EXCESS_BINS:
        hit = (excess >= lo) & (excess <= (np.inf if hi is None else hi))
        rows.append({"from": lo, "to": hi, "games": int(hit.sum()), "share": float(hit.mean())})
    return rows


def near_target_class(remaining, clicks, pool_ok, offered, budget=BUDGET):
    """Classify one lost game by its states two clicks from the target with enough budget left.

    Returns None if there is no such state, else 'not_in_top10', 'not_offered' or 'offered_not_chosen'.
    """
    at = (np.asarray(remaining) == 2) & (np.asarray(clicks) + 2 <= budget)
    if not at.any():
        return None
    if not np.asarray(pool_ok)[at].any():
        return "not_in_top10"
    if not np.asarray(offered)[at].any():
        return "not_offered"
    return "offered_not_chosen"


def final_test(root):
    z = np.load(root / "ppo_final_v1" / "results.npz")
    d = np.tile(z["d0"], len(SEEDS))
    stratum = np.tile(z["stratum"], len(SEEDS))
    won = np.concatenate([z[f"ppo_full_seed{s}__reached"] for s in SEEDS]).astype(bool)
    clicks = np.concatenate([z[f"ppo_full_seed{s}__clicks"] for s in SEEDS])
    excess = (clicks - d)[won]
    out = {
        "games": int(len(won)), "won": int(won.sum()), "win_rate": float(won.mean()),
        "excess_won": excess_table(excess),
        "cumulative_won": {k: float((excess <= k).mean()) for k in (0, 1, 2, 5, 10)},
        "route_won": {"optimal_mean": float(d[won].mean()), "mean": float(clicks[won].mean()),
                      "excess_mean": float(excess.mean()), "median": float(np.median(clicks[won])),
                      "excess_median": float(np.median(excess)),
                      "ratio_median": float(np.median(clicks[won] / d[won])),
                      "excess_p75_p90_p95": np.percentile(excess, [75, 90, 95]).tolist()},
        "by_stratum": {},
    }
    for s in STRATA:
        m = stratum == s
        e = (clicks - d)[m & won]
        out["by_stratum"][s] = {"win_rate": float(won[m].mean()), "optimal_won": float((e == 0).mean()),
                                "within1_won": float((e <= 1).mean()),
                                "route_mean_won": float(clicks[m & won].mean())}
    all_games = np.full(len(won), -1)
    all_games[won] = clicks[won] - d[won]
    out["all_games"] = {"optimal": float((all_games == 0).mean()), "plus1": float((all_games == 1).mean()),
                        "plus2": float((all_games == 2).mean()),
                        "plus3_5": float(((all_games >= 3) & (all_games <= 5)).mean()),
                        "plus6_10": float(((all_games >= 6) & (all_games <= 10)).mean()),
                        "plus11": float((all_games >= 11).mean()), "lost": float((~won).mean())}
    return out


def selection_losses(root):
    z = np.load(root / "route_audit_v1" / "replay.npz")
    col = {str(k): i for i, k in enumerate(z["columns"])}
    r = z["records"]
    key = (r[:, col["seed"]] * 10_000 + r[:, col["game"]]).astype(int)
    order = np.argsort(key, kind="stable")
    keys, starts = np.unique(key[order], return_index=True)
    rows = dict(zip(keys, np.split(order, starts[1:]), strict=True))
    counts = {"lost": 0, "le3": 0, "eq2": 0, "eq2_after_first": 0, "lost_d0_gt2": 0, "eq2_d0_gt2": 0}
    classes = {"not_in_top10": 0, "not_offered": 0, "offered_not_chosen": 0}
    visits = []
    for s in SEEDS:
        with np.load(root / "ppo_pilot_v1" / "selection" / f"seed{s}_full.npz") as f:
            games, d0 = f["games"], f["distances"]
        for g, reached in games[:, :2]:
            if reached:
                continue
            idx = rows[s * 10_000 + int(g)]
            rem, clk = r[idx, col["remaining"]], r[idx, col["clicks"]]
            counts["lost"] += 1
            counts["le3"] += bool((rem <= 3).any())
            counts["eq2"] += bool((rem == 2).any())
            counts["eq2_after_first"] += bool(((rem == 2) & (clk >= 1)).any())
            if d0[g] != 2:
                counts["lost_d0_gt2"] += 1
                counts["eq2_d0_gt2"] += bool((rem == 2).any())
            visits.append(int(((rem == 2) & (clk + 2 <= BUDGET)).sum()))
            offered = (r[idx, col["a0_ok"]] + r[idx, col["a1_ok"]]) > 0
            c = near_target_class(rem, clk, r[idx, col["pool_ok"]], offered)
            if c:
                classes[c] += 1
    visits = np.array(visits)
    return {**counts, "classes": classes,
            "d2_visits_mean_all_losses": float(visits.mean()),
            "d2_visits_mean_reaching": float(visits[visits > 0].mean())}


def main():
    root = nav_root()
    out = {"final_test": final_test(root), "selection_losses": selection_losses(root)}
    folder = root / "v1_behaviour"
    folder.mkdir(exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
