"""Summaries of the navigation diagnosis (the outputs of nav_diagnosis) for docs/2-navigasyon-v1/navigasyon-tani.md.

    python -m nav_diagnosis_report      # writes nav/diagnosis_v1/report.json

Every rate is reported with its numerator and denominator. Uncertainty is a bootstrap over targets (all games and
decisions of a target together), since the four games of a target are not independent.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from nav_diagnosis import GAME_COLUMNS, REASONS, VERSION
from nav_metrics import MAIN_STRATA, STRATA, NavRecords, common_won, spl, stratum, summary

STEP_BINS = ((0, 0), (1, 1), (2, 2), (3, 5), (6, 99))
FEATURES = ("out", "in", "pr", "usable")
COVERAGE_K = (1, 3, 5, 10, 20, 50)


def columns(array: np.ndarray, names) -> dict[str, np.ndarray]:
    return {str(n): array[:, i] for i, n in enumerate(names)}


def load_agent(path: Path) -> tuple[dict, dict, dict]:
    with np.load(path) as z:
        return (json.loads(str(z["agent"])), columns(z["games"], z["game_columns"]),
                columns(z["decisions"].astype(np.float64), z["decision_columns"]))


def records(games: dict, targets: np.ndarray) -> NavRecords:
    """NavRecords of the PeekEnv games (no back moves in that game)."""
    n = len(games["game"])
    zeros = np.zeros(n, dtype=np.int64)
    idx = games["game"].astype(np.int64)
    return NavRecords(task=idx.astype(str), target=targets[idx], seed=zeros, d=games["d"].astype(np.int64),
                      clicks=games["clicks"].astype(np.int64), reached=games["reached"] > 0,
                      reason=np.array(REASONS)[games["reason"].astype(np.int64)], backs=zeros, forced_backs=zeros,
                      max_depth=zeros, decisions=games["decisions"].astype(np.int64), deviations=zeros,
                      seconds=games["seconds"])


def cluster_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean of values with a 95% percentile interval from resampling whole clusters (targets)."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"n": 0, "mean": float("nan"), "low": float("nan"), "high": float("nan")}
    unique, index = np.unique(clusters, return_inverse=True)
    sums = np.bincount(index, weights=values, minlength=len(unique))
    counts = np.bincount(index, minlength=len(unique)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), (n_boot, len(unique)))
    boot = sums[draws].sum(axis=1) / np.maximum(counts[draws].sum(axis=1), 1)
    return {"n": int(values.size), "mean": float(values.mean()), "low": float(np.percentile(boot, 2.5)),
            "high": float(np.percentile(boot, 97.5))}


def rate(mask: np.ndarray, within: np.ndarray | None = None) -> dict:
    mask = np.asarray(mask, bool)
    within = np.ones_like(mask) if within is None else np.asarray(within, bool)
    k, n = int((mask & within).sum()), int(within.sum())
    return {"k": k, "n": n, "rate": k / n if n else float("nan")}


def game_strata(games: dict) -> np.ndarray:
    return stratum(games["d"].astype(np.int64))


def decision_context(games: dict, dec: dict) -> dict[str, np.ndarray]:
    """Per decision: the game's stratum, whether it was won, and its target index (joined by game index)."""
    order = {int(g): i for i, g in enumerate(games["game"])}
    rows = np.array([order[int(g)] for g in dec["game"]], dtype=np.int64)
    labels = game_strata(games)
    return {"stratum": labels[rows], "won": games["reached"][rows] > 0, "row": rows}


def decision_kinds(dec: dict) -> dict[str, np.ndarray]:
    """Mutually exclusive kinds of a click decision.

    optimal: the chosen link is one step closer; unreachable: the current page cannot reach the target;
    history: no unvisited link is one step closer (all such links were visited); pool: such a link exists but
    the ranking left it outside the k candidates; choice: one was among the candidates but was not chosen."""
    d_cur = dec["d_current"]
    optimal = dec["d_chosen"] == d_cur - 1
    unreachable = ~np.isfinite(d_cur)
    history = ~optimal & ~unreachable & (dec["good_all"] == 0)
    pool = ~optimal & ~unreachable & (dec["good_all"] > 0) & (dec["good_topk"] == 0)
    choice = ~optimal & ~unreachable & (dec["good_topk"] > 0)
    return {"optimal": optimal, "unreachable": unreachable, "history": history, "pool": pool, "choice": choice}


def loss_localisation(games: dict, dec: dict) -> dict:
    """Where clicks are lost, per main stratum: kinds of decisions in won and lost games, the first non-optimal
    step, and the loss reasons."""
    ctx = decision_context(games, dec)
    kinds = decision_kinds(dec)
    labels = game_strata(games)
    won = games["reached"] > 0
    out = {}
    for s in STRATA:
        g_in = labels == s
        d_in = ctx["stratum"] == s
        entry = {"games": int(g_in.sum())}
        for name, game_mask, dec_mask in (("won", won, ctx["won"]), ("lost", ~won, ~ctx["won"])):
            sel = d_in & dec_mask
            entry[f"{name}_decisions"] = int(sel.sum())
            entry[f"{name}_kinds"] = {k: rate(v, sel) for k, v in kinds.items()}
            first = games["first_wrong_step"][g_in & game_mask]
            entry[f"{name}_first_wrong"] = {
                "games": int(first.size), "none": int((first < 0).sum()),
                "at_step": {str(i): int((first == i).sum()) for i in range(4)},
                "median_when_any": float(np.median(first[first >= 0])) if (first >= 0).any() else float("nan")}
        entry["reasons"] = {r: rate(games["reason"] == i, g_in) for i, r in enumerate(REASONS)}
        out[s] = entry
    return out


def deviation_analysis(games: dict, dec: dict, targets: np.ndarray) -> dict:
    """Clicks on a candidate other than the first: shares with denominators, on pages with and without peeks;
    the three closeness measures for deviations and for the first candidate on the same pages; candidate
    features of the chosen, the first and the average candidate; by absolute step and by stratum."""
    ctx = decision_context(games, dec)
    tgt = targets[games["game"].astype(np.int64)][ctx["row"]]
    dev = dec["action"] > 0
    peeked = dec["peeked"] > 0
    out = {"all_decisions": int(dev.size)}
    for page, mask in (("no_peek", ~peeked), ("peek", peeked)):
        entry = {"deviation": rate(dev, mask),
                 "deviation_ci": cluster_mean(dev[mask].astype(float), tgt[mask])}
        sel = dev & mask
        d_cur, d_first, d_chosen = dec["d_current"][sel], dec["d_first"][sel], dec["d_chosen"][sel]
        entry["chosen"] = {"closer_than_current": rate(d_chosen < d_cur),
                           "closer_than_first": rate(d_chosen < d_first),
                           "worse_than_first": rate(d_chosen > d_first),
                           "on_shortest_path": rate(d_chosen == d_cur - 1)}
        entry["first_on_same_pages"] = {"closer_than_current": rate(d_first < d_cur),
                                        "on_shortest_path": rate(d_first == d_cur - 1)}
        entry["features"] = {
            f: {"chosen": float(np.nanmean(np.log1p(dec[f"{f}_chosen"][sel]) if f != "pr" else
                                           np.log(dec["pr_chosen"][sel]))) if sel.any() else float("nan"),
                "first": float(np.nanmean(np.log1p(dec[f"{f}_first"][sel]) if f != "pr" else
                                          np.log(dec["pr_first"][sel]))) if sel.any() else float("nan")}
            for f in FEATURES}
        entry["features"]["candidates_mean_log_out"] = float(dec["cand_mean_log_out"][sel].mean()) if sel.any() \
            else float("nan")
        gap = (dec["score_first"] - dec["score_chosen"])[sel]
        entry["score_gap"] = float(gap.mean()) if sel.any() else float("nan")
        entry["tfidf"] = {"chosen": float(dec["tfidf_chosen"][sel].mean()) if sel.any() else float("nan"),
                          "first": float(dec["tfidf_first"][sel].mean()) if sel.any() else float("nan")}
        entry["by_step"] = {f"{a}-{b}": {"deviation": rate(dev, mask & (dec["step"] >= a) & (dec["step"] <= b)),
                                         "closer_than_first": rate(dec["d_chosen"] < dec["d_first"],
                                                                   sel & (dec["step"] >= a) & (dec["step"] <= b)),
                                         "worse_than_first": rate(dec["d_chosen"] > dec["d_first"],
                                                                  sel & (dec["step"] >= a) & (dec["step"] <= b))}
                            for a, b in STEP_BINS}
        entry["by_stratum"] = {s: {"deviation": rate(dev, mask & (ctx["stratum"] == s)),
                                   "closer_than_first": rate(dec["d_chosen"] < dec["d_first"],
                                                             sel & (ctx["stratum"] == s)),
                                   "worse_than_first": rate(dec["d_chosen"] > dec["d_first"],
                                                            sel & (ctx["stratum"] == s)),
                                   "won_games_only": rate(dev, mask & (ctx["stratum"] == s) & ctx["won"])}
                               for s in MAIN_STRATA}
        out[page] = entry
    return out


def coverage(dec: dict, ks=COVERAGE_K, games: dict | None = None) -> dict:
    """On the decision states of one agent: how often an unvisited one-step-closer link is within the top k of
    the full ranking (all equally good links count), kept apart from states where history left none.

    Long lost games contribute many states; with games given, the first decision of every game (by stratum) and a
    game-weighted rate (every game's states weighted equally) are added."""
    reachable = np.isfinite(dec["d_current"])
    any_good = dec["good_all"] > 0
    rank = dec["best_good_rank"]
    out = {"states": int(reachable.sum()), "history_none": rate(~any_good, reachable),
           "tie_at_10": rate(dec["tie_at_k"] > 0, reachable)}
    for k in ks:
        out[f"top{k}"] = rate((rank >= 0) & (rank < k), reachable)
    out["all"] = rate(any_good, reachable)
    has10 = dec["good_topk"] > 0
    out["chosen_good_given_in_candidates"] = rate(dec["d_chosen"] == dec["d_current"] - 1, has10 & reachable)
    if games is not None:
        ctx = decision_context(games, dec)
        first = dec["step"] == 0
        out["first_decision"] = {s: {f"top{k}": rate((rank >= 0) & (rank < k), first & (ctx["stratum"] == s))
                                     for k in ks} for s in MAIN_STRATA}
        in10 = ((rank >= 0) & (rank < 10) & reachable).astype(float)
        per_game = np.bincount(ctx["row"], weights=in10, minlength=len(games["game"]))
        n_states = np.bincount(ctx["row"], weights=reachable.astype(float), minlength=len(games["game"]))
        has = n_states > 0
        out["game_weighted_top10"] = float((per_game[has] / n_states[has]).mean()) if has.any() else float("nan")
        won = games["reached"] > 0
        out["game_weighted_top10_won"] = float((per_game[has & won] / n_states[has & won]).mean())
        out["game_weighted_top10_lost"] = float((per_game[has & ~won] / n_states[has & ~won]).mean()) \
            if (has & ~won).any() else float("nan")
    return out


IN_DEGREE_BINS = ((1, 1), (2, 2), (3, 5), (6, 10), (11, 30), (31, 10**9))


def target_difficulty(games: dict, dec: dict, targets: np.ndarray, in_degree: np.ndarray) -> dict:
    """Are losses a property of the target? Lost games per target (0-4 of its four games), loss rate by the
    target's in-degree, the closest distance a lost game reached, and on pages at distance 2 in lost games the
    rank of the best one-step-closer link in the full ranking."""
    idx = games["game"].astype(np.int64)
    tgt = targets[idx]
    lost = games["reached"] == 0
    unique, inv = np.unique(tgt, return_inverse=True)
    per_target = np.bincount(inv, weights=lost.astype(float)).astype(np.int64)
    deg = in_degree[tgt]
    ctx = decision_context(games, dec)
    closest = np.full(len(idx), np.inf)
    np.minimum.at(closest, ctx["row"], dec["d_current"])
    at2 = ~ctx["won"] & (dec["d_current"] == 2)
    ranks = dec["best_good_rank"][at2 & (dec["best_good_rank"] >= 0)]
    return {
        "targets": int(len(unique)),
        "targets_by_lost_games": {str(k): int((per_target == k).sum()) for k in range(5)},
        "loss_by_target_in_degree": {f"{a}-{b}" if b < 10**9 else f">{a - 1}": rate(lost, (deg >= a) & (deg <= b))
                                     for a, b in IN_DEGREE_BINS},
        "lost_closest_distance": {str(k): int((closest[lost] == k).sum()) for k in (2, 3, 4)}
        | {">4": int((closest[lost] > 4).sum())},
        "lost_at_distance_2": {"states": int(at2.sum()), "good_in_candidates": rate(dec["good_topk"] > 0, at2),
                               "good_links_median": float(np.median(dec["good_all"][at2])) if at2.any() else np.nan,
                               "links_median": float(np.median(dec["n_links"][at2])) if at2.any() else np.nan,
                               "best_good_rank_quartiles": [float(np.percentile(ranks, q)) for q in (25, 50, 75)]
                               if ranks.size else []},
    }


def agent_report(path: Path, targets: np.ndarray, in_degree: np.ndarray | None = None) -> dict:
    agent, games, dec = load_agent(path)
    rec = records(games, targets)
    labels = stratum(rec.d)
    main = np.isin(labels, MAIN_STRATA)
    strata = {s: summary(rec.subset(labels == s)) for s in STRATA}
    for s in STRATA:
        won = rec.reached & (labels == s)
        strata[s]["optimal_among_won"] = rate(rec.clicks == rec.d, won)
        strata[s]["near_optimal_among_won"] = rate(rec.clicks <= rec.d + 1, won)
    spl_main = float(np.mean([strata[s]["spl"] for s in MAIN_STRATA]))
    success_main = float(np.mean([strata[s]["success"] for s in MAIN_STRATA]))
    difficulty = target_difficulty(games, dec, targets, in_degree) if in_degree is not None else None
    return {"agent": agent, "by_stratum": strata, "target_difficulty": difficulty,
            "spl_equal": spl_main, "success_equal": success_main,
            "main_games": int(main.sum()), "seconds_per_game": float(games["seconds"].mean()),
            "loss": loss_localisation(games, dec), "deviation": deviation_analysis(games, dec, targets),
            "coverage": coverage(dec, games=games)}


def paired(a: Path, b: Path) -> dict:
    """Click difference a - b on the games both won, per main stratum."""
    _, ga, _ = load_agent(a)
    _, gb, _ = load_agent(b)
    labels = game_strata(ga)
    return {s: common_won(ga["reached"][labels == s] > 0, ga["clicks"][labels == s],
                          gb["reached"][labels == s] > 0, gb["clicks"][labels == s]) for s in MAIN_STRATA}


def counterfactual_report(path: Path, distances: np.ndarray, targets: np.ndarray) -> dict:
    """RL's own click vs the forced first candidate from the same state, both continued by the same policy."""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    sampled = [r for r in rows if r["sampled"]]
    out = {"games": len(rows), "with_no_peek_deviation": len(sampled),
           "reproduced": rate(np.array([r["reproduced"] for r in sampled], bool)),
           "peek_deviations_total": int(sum(r["peek_deviations"] for r in rows))}
    if not sampled:
        return out
    game = np.array([r["game"] for r in sampled], dtype=np.int64)
    d = distances[game].astype(np.float64)
    tgt = targets[game]
    rl = np.array([r["rl"] for r in sampled], dtype=np.float64)
    first = np.array([r["first"] for r in sampled], dtype=np.float64)
    step = np.array([r["step"] for r in sampled], dtype=np.float64)
    d_cur = np.array([r["d_current"] for r in sampled], dtype=np.float64)
    d_first = np.array([r["d_first"] for r in sampled], dtype=np.float64)
    d_chosen = np.array([r["d_chosen"] for r in sampled], dtype=np.float64)
    labels = stratum(d.astype(np.int64))

    def block(mask: np.ndarray) -> dict:
        both = mask & (rl[:, 0] > 0) & (first[:, 0] > 0)
        return {
            "n": int(mask.sum()),
            "success_rl_minus_first": cluster_mean(rl[mask, 0] - first[mask, 0], tgt[mask]),
            "spl_rl_minus_first": cluster_mean(spl(rl[mask, 0] > 0, d[mask], rl[mask, 1]) -
                                               spl(first[mask, 0] > 0, d[mask], first[mask, 1]), tgt[mask]),
            "remaining_clicks_rl_minus_first_common_won": cluster_mean(rl[both, 1] - first[both, 1], tgt[both]),
            "dead_end": {"rl": rate(rl[:, 3] > 0, mask), "first": rate(first[:, 3] > 0, mask)},
            "chosen_closer_than_first": rate(d_chosen < d_first, mask),
            "chosen_worse_than_first": rate(d_chosen > d_first, mask),
        }

    out["all"] = block(np.ones(len(sampled), bool))
    out["by_stratum"] = {s: block(labels == s) for s in MAIN_STRATA}
    out["by_step"] = {f"{a}-{b}": block((step >= a) & (step <= b)) for a, b in STEP_BINS}
    out["by_kind"] = {"chosen_closer": block(d_chosen < d_first), "same": block(d_chosen == d_first),
                      "chosen_worse": block(d_chosen > d_first)}
    out["far_from_target"] = block(d_cur >= 3)
    return out


def rules_report(rules_dir: Path, targets: np.ndarray) -> dict:
    out = {}
    recs = {p.stem: NavRecords.load(p) for p in sorted(rules_dir.glob("*.npz")) if not p.stem.endswith("_extra")}
    for name, r in recs.items():
        labels = stratum(r.d)
        out[name] = {"by_stratum": {s: summary(r.subset(labels == s)) for s in STRATA},
                     "spl_equal": float(np.mean([spl(r.reached, r.d, r.clicks)[labels == s].mean()
                                                 for s in MAIN_STRATA]))}
    g1, g2a, g2b = recs.get("g1_greedy_k10"), recs.get("g2a_greedy_k10"), recs.get("g2b_greedy_k10")
    if g1 is not None and g2a is not None:
        h1 = np.load(rules_dir / "g1_greedy_k10_extra.npz")["path_hash"]
        h2 = np.load(rules_dir / "g2a_greedy_k10_extra.npz")["path_hash"]
        out["g1_vs_g2a"] = {
            "g1_won_same_route": rate(h1 == h2, g1.reached),
            "g1_budget_unchanged": rate((g2a.reason == "budget") & (h1 == h2), g1.reason == "budget"),
            "g1_dead_ends": int((g1.reason == "dead_end").sum()),
            "dead_ends_rescued": rate(g2a.reached, g1.reason == "dead_end"),
            "back_moves_in_rescued": float(g2a.backs[(g1.reason == "dead_end") & g2a.reached].mean())
            if ((g1.reason == "dead_end") & g2a.reached).any() else float("nan"),
            "clicks_in_rescued": float(g2a.clicks[(g1.reason == "dead_end") & g2a.reached].mean())
            if ((g1.reason == "dead_end") & g2a.reached).any() else float("nan"),
        }
    if g2a is not None and g2b is not None:
        log = np.load(rules_dir / "g2b_greedy_k10_extra.npz")["log"]
        valid = log[:, 1] > 0
        gap = (log[:, 3] - log[:, 2])[valid]  # back estimate - forward estimate (negative: going back looks better)
        out["g2b"] = {
            "decisions": int(len(log)), "with_parent_alternative": rate(valid),
            "went_back": rate(log[:, 4] > 0, valid),
            "gap_quantiles": {q: float(np.percentile(gap, q)) for q in (1, 5, 25, 50, 75, 95, 99)} if gap.size else {},
            "optional_backs": int(g2b.backs.sum() - g2b.forced_backs.sum()),
            "forced_backs": int(g2b.forced_backs.sum()),
            "games_with_optional_back": rate(g2b.backs > g2b.forced_backs),
            "wins_vs_g2a": {"g2b_only": int((g2b.reached & ~g2a.reached).sum()),
                            "g2a_only": int((g2a.reached & ~g2b.reached).sum())},
            "common_won": common_won(g2b.reached, g2b.clicks, g2a.reached, g2a.clicks),
        }
    oracle = recs.get("g1_oracle_kall")
    if oracle is not None:
        out["all_links_oracle_optimal"] = rate(oracle.reached & (oracle.clicks == oracle.d))
    return out


REFERENCES = {"0.02": "threshold_tau0.2", "0.03": "never_peek"}


def main(argv: list[str] | None = None) -> None:
    import training
    from nav_metrics import write_json
    from nav_sets import load_development_set, nav_root

    parser = argparse.ArgumentParser(description="Summaries of the navigation diagnosis")
    parser.add_argument("--version", default=VERSION)
    args = parser.parse_args(argv)
    root = nav_root() / args.version
    pairs = load_development_set("selection")
    targets, distances = np.asarray(pairs.targets), np.asarray(pairs.distances)
    report: dict = {"game_columns": list(GAME_COLUMNS), "agents": {}, "paired": {}, "counterfactual": {}}
    graph = training.load_trained("trwiki")[0]
    in_degree = np.bincount(graph.indices, minlength=graph.n_nodes)
    for path in sorted((root / "agents").glob("*.npz")):
        report["agents"][path.stem] = agent_report(path, targets, in_degree)
        print(f"{path.stem}: SPL {report['agents'][path.stem]['spl_equal']:.3f}", flush=True)
    for c, ref in REFERENCES.items():
        for path in sorted((root / "agents").glob(f"*_c{c}_seed*.npz")):
            report["paired"][f"{path.stem}-{ref}"] = paired(path, root / "agents" / f"{ref}.npz")
    for path in sorted((root / "counterfactual").glob("*.json")):
        report["counterfactual"][path.stem] = counterfactual_report(path, distances, targets)
    if (root / "rules").exists():
        report["rules"] = rules_report(root / "rules", targets)
    write_json(root / "report.json", report)
    print(f"Saved: {root / 'report.json'}")


if __name__ == "__main__":
    main()
