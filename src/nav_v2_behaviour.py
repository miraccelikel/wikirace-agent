"""Game results of the second-generation agents on the selection set (read-only, no replay).

Same breakdown as nav_v1_behaviour, for the agents compared in 20A and 20C on the 3,200 selection tasks:
A (N4 greedy), B (supervised selector), B' (extra labels), C (tree imitating PPO, 3 seeds), G (DAgger, 20C)
and D (PPO-Full v1, 3 seeds). All agents choose between the same two proposals (a0, a1) in regime R0.

Inputs are the existing game records (hash-checked by the loaders of nav_four_agents and nav_dagger).
Writes ``nav/v2_behaviour/summary.json``. Selection-set results are exploratory.
"""
import json
import sys

import numpy as np

import nav_dagger as dg
import nav_four_agents as fa
from nav_sets import nav_root
from nav_v1_behaviour import BUDGET, STRATA, excess_table, near_target_class


def g_selection(sel: dict) -> dict:
    choice = json.loads((dg.out_dir() / "selection_choice.json").read_text(encoding="utf-8"))
    n = len(dg.task_sets()["selection"]["chunks"])
    a = dg.load_chunks("selection", 0, int(choice["chosen"]), n)
    order = np.argsort(a["games"][:, 1], kind="stable")
    g = a["games"][order]
    if not np.array_equal(g[:, 1], np.arange(len(sel["d0"]))):
        raise SystemExit("G: missing or repeated games")
    return {"reached": g[:, 2].astype(bool), "clicks": g[:, 4].astype(np.int64), "states": dg.states_of(a)}


def runs(sel: dict) -> dict:
    """agent -> list of (reached, clicks, states-of-that-run) with one entry per seed/version."""
    out = {}
    a = fa.load_a(sel)
    out["A"] = [(a["reached"], a["clicks"], a["states"])]
    for name in ("B", "B_prime"):
        x = fa.load_agent(name, sel)
        out[name] = [(x["reached"], x["clicks"], x["states"])]
    out["C"] = []
    for name in ("C0", "C1", "C2"):
        x = fa.load_agent(name, sel)
        out["C"].append((x["reached"], x["clicks"], x["states"]))
    g = g_selection(sel)
    out["G"] = [(g["reached"], g["clicks"], g["states"])]
    d = fa.load_d(sel)
    st = d["states"]
    out["D"] = []
    for s in range(d["reached"].shape[0]):
        m = st["version"] == s
        out["D"].append((d["reached"][s], d["clicks"][s], {k: (v[m] if v is not None else None)
                                                          for k, v in st.items()}))
    return out


def lost_near_target(reached, states, d0) -> dict:
    game = states["game"]
    order = np.argsort(game, kind="stable")
    keys, starts = np.unique(game[order], return_index=True)
    rows = dict(zip(keys.tolist(), np.split(order, starts[1:]), strict=True))
    c = {"lost": 0, "eq2": 0, "eq2_d0_gt2": 0, "lost_d0_gt2": 0}
    classes = {"not_in_top10": 0, "not_offered": 0, "offered_not_chosen": 0}
    for g in np.flatnonzero(~reached):
        idx = rows.get(int(g), np.array([], int))
        rem, clk = states["d"][idx], states["clicks"][idx]
        c["lost"] += 1
        c["eq2"] += bool((rem == 2).any())
        if d0[g] != 2:
            c["lost_d0_gt2"] += 1
            c["eq2_d0_gt2"] += bool((rem == 2).any())
        offered = states["a0_ok"][idx] | states["a1_ok"][idx]
        k = near_target_class(rem, clk, states["pool_ok"][idx], offered, BUDGET)
        if k:
            classes[k] += 1
    return {**c, "classes": classes}


def summarise(agent_runs, d0, stratum) -> dict:
    won = np.concatenate([r for r, _, _ in agent_runs])
    clicks = np.concatenate([c for _, c, _ in agent_runs])
    d = np.tile(d0, len(agent_runs))
    s = np.tile(stratum, len(agent_runs))
    excess = (clicks - d)[won]
    out = {"games": int(len(won)), "won": int(won.sum()), "win_rate": float(won.mean()),
           "spl": float(np.where(won, d / np.maximum(d, clicks), 0).mean()),
           "excess_won": excess_table(excess),
           "cumulative_won": {k: float((excess <= k).mean()) for k in (0, 1, 2, 5, 10)},
           "route_won": {"mean": float(clicks[won].mean()), "median": float(np.median(clicks[won])),
                         "excess_mean": float(excess.mean()),
                         "excess_p75_p90_p95": np.percentile(excess, [75, 90, 95]).tolist()},
           "all_games": {"optimal": float(((clicks == d) & won).mean()),
                         "within1": float(((clicks <= d + 1) & won).mean()),
                         "plus11": float(((clicks >= d + 11) & won).mean()), "lost": float((~won).mean())},
           "by_stratum": {k: float(won[s == k].mean()) for k in STRATA if (s == k).any()}}
    near = [lost_near_target(r, st, d0) for r, _, st in agent_runs]
    tot = {k: sum(n[k] for n in near) for k in ("lost", "eq2", "eq2_d0_gt2", "lost_d0_gt2")}
    tot["classes"] = {k: sum(n["classes"][k] for n in near) for k in near[0]["classes"]}
    out["lost_near_target"] = tot
    return out


def main(argv=None):
    sel = fa.selection()
    d0 = sel["d0"]
    stratum = np.array([str(x) if x < 5 else "5+" for x in d0])
    out = {name: summarise(r, d0, stratum) for name, r in runs(sel).items()}
    folder = nav_root() / "v2_behaviour"
    folder.mkdir(exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
