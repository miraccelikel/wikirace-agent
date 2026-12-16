"""Analyses of the pre-RL studies (prompt 05): a0/a1 on the same states, the frozen threshold rule against N4 and
the random control, the proximity estimate's AUC, and the reward audit on recorded games.

    python -m nav_pre_rl_report      # reads nav/pre_rl_v1, writes nav/pre_rl_v1/report.json

Development findings on the selection set; intervals are exploratory (targets resampled with all their games).
"""
import argparse
import json

import numpy as np

from nav_metrics import MAIN_STRATA, NavRecords, common_won, spl, stratum
from nav_pre_rl import DECISION_COLUMNS, RANDOM_SEEDS, columns
from nav_rankers_report import bootstrap, candidate_table, stratum_equal, target_groups, within

POLICIES = ("a0", "a1", "threshold")


def correct(col: dict, which: str) -> np.ndarray:
    """The candidate is one click closer to the target than the current page (several such links may exist)."""
    return col[which] == col["d_current"] - 1


# --- Same start states ---------------------------------------------------------------------------------------------
def start_states(col: dict, labels: np.ndarray, groups: list[np.ndarray], n_boot: int = 2000) -> dict:
    """First decisions (identical for every policy): a0 against a1 in each stratum."""
    first = col["step"] == 0
    game = col["game"][first].astype(int)
    a0, a1 = correct(col, "d_a0")[first], correct(col, "d_a1")[first]
    pool = col["good_in_pool"][first] > 0
    out = {}
    n = len(labels)
    for s in MAIN_STRATA:
        m = labels[game] == s
        v0, v1 = np.zeros(n), np.zeros(n)
        v0[game], v1[game] = a0, a1
        out[s] = {"states": int(m.sum()), "a0": int(a0[m].sum()), "a1": int(a1[m].sum()),
                  "both": int((a0 & a1 & m).sum()), "only_a0": int((a0 & ~a1 & m).sum()),
                  "only_a1": int((~a0 & a1 & m).sum()), "neither": int((~a0 & ~a1 & m).sum()),
                  "pool_with_optimal": int((pool & m).sum()), "disagreements": int((col["agree"][first] == 0)[m].sum()),
                  "a1_minus_a0": bootstrap(within(v1 - v0, labels == s), groups, n_boot)}
    return out


def same_pool(col_a: dict, col_b: dict) -> bool:
    """Recall@10 of the first page is the same for two policies: same games, same pools."""
    fa, fb = col_a["step"] == 0, col_b["step"] == 0
    oa, ob = np.argsort(col_a["game"][fa]), np.argsort(col_b["game"][fb])
    return bool(np.array_equal(col_a["game"][fa][oa], col_b["game"][fb][ob])
                and np.array_equal(col_a["good_in_pool"][fa][oa], col_b["good_in_pool"][fb][ob]))


# --- Decision states of the reference's own routes ---------------------------------------------------------------
def decision_states(col: dict, labels: np.ndarray, budget: int = 100) -> dict:
    """a0 and a1 scored side by side at the decisions of the always-a0 routes. State and game weights apart."""
    game = col["game"].astype(int)
    d = col["d_current"]
    c0, c1 = correct(col, "d_a0"), correct(col, "d_a1")
    disagree = col["agree"] == 0
    no_optimal = col["good_in_pool"] == 0
    cells = {"all": np.ones(len(d), bool), "d2": d == 2, "d3plus": d >= 3,
             "d2_first": (d == 2) & (col["step"] == 0), "d2_later": (d == 2) & (col["step"] > 0),
             "d3plus_first": (d >= 3) & (col["step"] == 0), "d3plus_later": (d >= 3) & (col["step"] > 0),
             "final_approach": (d == 2) & (col["step"] <= budget - 2)}
    out = {}
    for name, m in cells.items():
        dm = m & disagree
        row = {"states": int(m.sum()), "games": int(np.unique(game[m]).size),
               "disagreement_rate": float(disagree[m].mean()) if m.any() else float("nan"),
               "disagreements": int(dm.sum()),
               "at_disagreements": {"only_a0": int((dm & c0 & ~c1).sum()), "only_a1": int((dm & ~c0 & c1).sum()),
                                    "both": int((dm & c0 & c1).sum()), "neither": int((dm & ~c0 & ~c1).sum()),
                                    "no_optimal_in_pool": int((dm & no_optimal).sum())},
               "a0_correct": float(c0[m].mean()) if m.any() else float("nan"),
               "a1_correct": float(c1[m].mean()) if m.any() else float("nan"),
               "at_least_one_correct": float((c0 | c1)[m].mean()) if m.any() else float("nan")}
        if m.any():
            g = game[m]
            _, inv = np.unique(g, return_inverse=True)
            counts = np.bincount(inv)
            row["game_weighted"] = {
                k: float((np.bincount(inv, weights=v[m].astype(float)) / counts).mean())
                for k, v in (("disagreement_rate", disagree), ("a0_correct", c0), ("a1_correct", c1),
                             ("at_least_one_correct", c0 | c1))}
        out[name] = row
    start = labels[game]
    out["decision_d_by_start_stratum"] = {
        s: {str(int(k)) if np.isfinite(k) else "inf": int(v)
            for k, v in zip(*np.unique(np.minimum(d[start == s], 9), return_counts=True), strict=True)}
        for s in MAIN_STRATA}
    return out


# --- Proximity estimate ---------------------------------------------------------------------------------------------
def weighted_auc(score: np.ndarray, positive: np.ndarray, weight: np.ndarray | None = None) -> float:
    """P(score of a positive > score of a negative), ties one half, each item counted with its weight."""
    w = np.ones(len(score)) if weight is None else np.asarray(weight, dtype=np.float64)
    order = np.argsort(score, kind="stable")
    s, p, w = score[order], positive[order], w[order]
    _, start, counts = np.unique(s, return_index=True, return_counts=True)
    pos_w, neg_w = np.where(p, w, 0.0), np.where(p, 0.0, w)
    total = 0.0
    neg_below = 0.0
    for i, c in zip(start.tolist(), counts.tolist(), strict=True):
        pos_here, neg_here = pos_w[i:i + c].sum(), neg_w[i:i + c].sum()
        total += pos_here * (neg_below + 0.5 * neg_here)
        neg_below += neg_here
    return float(total / (pos_w.sum() * neg_w.sum()))


def proximity_auc(col: dict, reached_by_game: np.ndarray) -> dict:
    """Score = -estimate (higher = predicted closer). Positive: the decision page is at distance 2 (against >= 3)."""
    d = col["d_current"]
    keep = np.isfinite(d) & (d >= 2)
    score, positive = -col["estimate"], d == 2
    game = col["game"].astype(int)
    _, inv = np.unique(game, return_inverse=True)
    per_game = 1.0 / np.bincount(inv)[inv]
    cells = {"all": keep, "disagreements": keep & (col["agree"] == 0), "first_20_steps": keep & (col["step"] < 20),
             "won_games": keep & reached_by_game[game], "lost_games": keep & ~reached_by_game[game]}
    out = {name: {"decisions": int(m.sum()), "share_d2": float(positive[m].mean()),
                  "auc": weighted_auc(score[m], positive[m])} for name, m in cells.items()}
    out["all_game_weighted"] = {"auc": weighted_auc(score[keep], positive[keep], per_game[keep])}
    # recognising the decisions where a1 is the better action (exactly one of the two is optimal)
    c0, c1 = correct(col, "d_a0"), correct(col, "d_a1")
    one = (col["agree"] == 0) & (c0 ^ c1)
    out["a1_only_correct_vs_a0_only"] = {"decisions": int(one.sum()), "share_a1": float(c1[one].mean()),
                                         "auc": weighted_auc(score[one], c1[one]),
                                         "share_at_d2": float((d[one] == 2).mean())}
    return out


# --- Policies over whole games -----------------------------------------------------------------------------------
def final_step_choice(col: dict, budget: int = 100) -> dict:
    """On a policy's own routes: at d = 2 with two clicks left, how often the clicked candidate is optimal."""
    m = (col["d_current"] == 2) & (col["step"] <= budget - 2)
    ok = col["d_chosen"] == 1
    game = col["game"].astype(int)[m]
    _, inv = np.unique(game, return_inverse=True)
    return {"states": int(m.sum()), "state_weighted": float(ok[m].mean()),
            "game_weighted": float((np.bincount(inv, weights=ok[m].astype(float)) / np.bincount(inv)).mean())}


def comparisons(values: dict[str, dict[str, np.ndarray]], labels: np.ndarray, groups: list[np.ndarray],
                pairs: list[tuple[str, str]], n_boot: int = 2000) -> dict:
    """b - a per pair: SPL (absolute) and success (percentage points), stratum-equal and per stratum."""
    out = {}
    for a, b in pairs:
        d_spl = values[b]["spl"] - values[a]["spl"]
        d_succ = 100 * (values[b]["success"] - values[a]["success"])
        row = {"spl": bootstrap(stratum_equal(d_spl, labels), groups, n_boot),
               "success_pp": bootstrap(stratum_equal(d_succ, labels), groups, n_boot)}
        for s in MAIN_STRATA:
            row[f"spl_{s}"] = bootstrap(within(d_spl, labels == s), groups, n_boot)
            row[f"success_pp_{s}"] = bootstrap(within(d_succ, labels == s), groups, n_boot)
        out[f"{b}-{a}"] = row
    return out


def optimistic(values: dict[str, dict[str, np.ndarray]], labels: np.ndarray) -> dict:
    """Hindsight choice of the better fixed policy per task (a0 or a1): not a policy, not a proven bound."""
    best = np.maximum(values["a0"]["spl"], values["a1"]["spl"])
    won = np.maximum(values["a0"]["success"], values["a1"]["success"])
    return {"spl": float(np.mean([best[labels == s].mean() for s in MAIN_STRATA])),
            "success": float(np.mean([won[labels == s].mean() for s in MAIN_STRATA])),
            "spl_by_stratum": {s: float(best[labels == s].mean()) for s in MAIN_STRATA}}


# --- Reward audit on recorded games ------------------------------------------------------------------------------
def reward_audit(games: dict[str, tuple]) -> dict:
    """games: name -> (success, d0, clicks). Stratum-equal means under each reward, the policy order per reward and
    Kendall's tau of each order against the SPL order."""
    import nav_reward as nr

    table = {name: nr.rescore(*g) for name, g in games.items()}
    by_stratum = {}
    for name, (s, d0, c) in games.items():
        labels = stratum(np.asarray(d0))
        by_stratum[name] = {k: {st: float(f[labels == st].mean()) for st in MAIN_STRATA}
                            for k, f in (("r1", nr.r1(s, c)), ("r2_spl", nr.r2(s, d0, c)), ("r3", nr.r3(s, c)))}
    names = list(table)
    rewards = ("r1", "r1_full_budget_loss", "r2_spl", "r3", "success")
    order = {r: sorted(names, key=lambda n: -table[n][r]) for r in rewards}
    tau = {r: nr.kendall_tau([table[n]["r2_spl"] for n in names], [table[n][r] for n in names]) for r in rewards}
    return {"table": table, "by_stratum": by_stratum, "order": order, "kendall_tau_vs_spl": tau,
            "hand_games": nr.hand_table(), "two_policy_example": nr.two_policy_example(),
            "success_tradeoff_example": nr.success_tradeoff_example(), "gamma": nr.gamma_table()}


def main(argv: list[str] | None = None) -> None:
    import training
    from nav_metrics import write_json
    from nav_pre_rl import VERSION
    from nav_rankers import candidate_order, ranker_dir
    from nav_sets import load_development_set, nav_root

    parser = argparse.ArgumentParser(description="Analyses of the pre-RL studies")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)
    out = nav_root() / VERSION
    target = out / "report.json"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    sel = out / "selection"
    frozen = json.loads((out / "threshold.json").read_text(encoding="utf-8"))
    pairs = load_development_set("selection")
    labels = stratum(np.asarray(pairs.distances))
    groups = target_groups(np.asarray(pairs.targets))
    graph = training.load_trained("trwiki")[0]
    in_degree = np.bincount(graph.indices, minlength=graph.n_nodes)

    def load(name):
        with np.load(sel / f"{name}_decisions.npz") as z:
            assert tuple(z["columns"].tolist()) == DECISION_COLUMNS
            return NavRecords.load(sel / f"{name}_games.npz"), columns(z["decisions"])

    names = [n for n in POLICIES if (sel / f"{n}_games.npz").exists()]
    runs = {n: load(n) for n in names}
    randoms = [load(f"random_seed{s}") for s in RANDOM_SEEDS if (sel / f"random_seed{s}_games.npz").exists()]
    values = {n: {"spl": spl(r.reached, r.d, r.clicks), "success": r.reached.astype(float)}
              for n, (r, _) in runs.items()}

    def eq(v):
        return float(stratum_equal(np.asarray(v, dtype=np.float64), labels)(np.arange(len(labels))))

    if randoms:
        values["random"] = {"spl": np.mean([spl(r.reached, r.d, r.clicks) for r, _ in randoms], axis=0),
                            "success": np.mean([r.reached.astype(float) for r, _ in randoms], axis=0)}
    a0_rec, a0_col = runs["a0"]
    report: dict = {"threshold": {k: frozen[k] for k in ("tau", "fallback_always_a0", "random_control_p")},
                    "same_first_pool_a0_a1": same_pool(a0_col, runs["a1"][1]),
                    "start_states": start_states(a0_col, labels, groups, args.n_boot),
                    "decision_states_a0_routes": decision_states(a0_col, labels),
                    "proximity_auc_a0_routes": proximity_auc(a0_col, a0_rec.reached),
                    "candidates": {n: candidate_table(r, in_degree) for n, (r, _) in runs.items()},
                    "final_step_choice": {n: final_step_choice(c) for n, (_, c) in runs.items()},
                    "switches": {n: {"switches": int(r.deviations.sum()), "decisions": int(r.decisions.sum()),
                                     "disagreements": int((c["agree"] == 0).sum())} for n, (r, c) in runs.items()}}
    if randoms:
        report["random_seeds"] = [{"spl": eq(spl(r.reached, r.d, r.clicks)), "success": eq(r.reached),
                                   "switches": int(r.deviations.sum()),
                                   "disagreements": int((c["agree"] == 0).sum())} for r, c in randoms]
        report["final_step_choice"]["random"] = [final_step_choice(c) for _, c in randoms]
    pairs_to_compare = [("a0", "a1")]
    if "threshold" in values:
        pairs_to_compare += [("a0", "threshold"), ("a1", "threshold")]
    if "random" in values:
        pairs_to_compare += [("a0", "random"), ("random", "threshold")]
    report["comparisons"] = comparisons(values, labels, groups, pairs_to_compare, args.n_boot)
    report["common_won_clicks"] = {
        f"{b}-{a}": {s: common_won(runs[b][0].reached[labels == s], runs[b][0].clicks[labels == s],
                                   runs[a][0].reached[labels == s], runs[a][0].clicks[labels == s])
                     for s in MAIN_STRATA}
        for a, b in pairs_to_compare if a in runs and b in runs}
    report["optimistic_a0_a1"] = optimistic(values, labels)
    print("policy analyses done", flush=True)

    # reward audit over recorded no-peek games (package 2 agents, the nine rankers, these policies)
    games = {}
    agents = nav_root() / "diagnosis_v1" / "agents"
    for name in ("never_peek", "tfidf_greedy", "bilge_greedy"):
        with np.load(agents / f"{name}.npz", allow_pickle=True) as z:
            g = {str(c): z["games"][:, i] for i, c in enumerate(z["game_columns"])}
        idx = g["game"].astype(int)
        s, c = np.zeros(len(pairs)), np.zeros(len(pairs))
        s[idx], c[idx] = g["reached"], g["clicks"]
        games[name] = (s, np.asarray(pairs.distances), c)
    for name in candidate_order():
        r = NavRecords.load(ranker_dir() / f"selection_games_{name}.npz")
        games[name] = (r.reached, r.d, r.clicks)
    for name in ("a1", "threshold"):
        if name in runs:
            r = runs[name][0]
            games[f"pre_rl_{name}"] = (r.reached, r.d, r.clicks)
    report["reward_audit"] = reward_audit(games)
    import nav_reward as nr

    factor = 0.999 ** np.maximum(a0_rec.decisions - 1, 0)
    report["reward_audit"]["gamma_0999_on_a0"] = {
        "r2_gamma1": eq(nr.r2(a0_rec.reached, a0_rec.d, a0_rec.clicks)),
        "r2_gamma0999": eq(factor * nr.r2(a0_rec.reached, a0_rec.d, a0_rec.clicks)),
        "note": "terminal reward discounted by 0.999^(decisions - 1); every click of a0 except the automatic one is "
                "a decision"}
    # Correction (2026-12-16): 'decisions' counts every forward choice, agreements included. Policy steps are the
    # disagreements only; the corrected value is kept in a separate field (see nav_rl_prep_report, B1).
    steps = np.bincount(a0_col["game"].astype(int), weights=a0_col["agree"] == 0, minlength=len(a0_rec))
    report["reward_audit"]["gamma_0999_on_a0"]["r2_gamma0999_policy_steps"] = eq(
        nr.terminal_return(nr.r2(a0_rec.reached, a0_rec.d, a0_rec.clicks), steps, 0.999))
    write_json(target, json.loads(json.dumps(report, default=float)))
    print(f"Saved: {target}")


if __name__ == "__main__":
    main()
