"""Package 3 analyses of the ranker evaluation on the selection set (protocol v2, N1, N2, N4).

    python -m nav_rankers_report           # reads nav/rankers_v1/selection_*.npz, writes selection_analysis.json
    python -m nav_rankers_report --bilge   # reference vs the package 2 Bilge greedy agent (existing records only)

All numbers are development findings on the selection set. Intervals are exploratory: targets are resampled with
all their games (every stratum together), never single pairs. Ranks shown to people are one-based (1 = first
candidate); the stored ranks are zero-based and -1 means that no one-step-closer link exists.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from nav_metrics import MAIN_STRATA, NavRecords, common_won, spl, stratum, summary

NAMES = ("A_regression", "A_lambdarank", "B_regression", "B_lambdarank", "C_regression", "C_lambdarank",
         "D_regression", "D_lambdarank", "phase4_B_regression")
CONTRASTS = {  # name -> {model: weight}; game-level differences of the named models
    "C-B regression (Bilge)": {"C_regression": 1, "B_regression": -1},
    "C-B lambdarank (Bilge)": {"C_lambdarank": 1, "B_lambdarank": -1},
    "lambdarank-regression B": {"B_lambdarank": 1, "B_regression": -1},
    "lambdarank-regression C": {"C_lambdarank": 1, "C_regression": -1},
    "difference of differences (C-B)lr-(C-B)reg": {"C_lambdarank": 1, "B_lambdarank": -1, "C_regression": -1,
                                                   "B_regression": 1},
    "D-A regression (Bilge, extra)": {"D_regression": 1, "A_regression": -1},
    "D-A lambdarank (Bilge, extra)": {"D_lambdarank": 1, "A_lambdarank": -1},
    "B_regression-phase4 (retraining)": {"B_regression": 1, "phase4_B_regression": -1},
    "C_lambdarank-phase4": {"C_lambdarank": 1, "phase4_B_regression": -1},
}
TOP_K = (1, 5, 10, 20, 50)
IN_DEGREE_BINS = ((1, 1), (2, 2), (3, 5), (6, 10), (11, 30), (31, 10**9))


# --- Loading ---------------------------------------------------------------------------------------------------
def load_decisions(path: Path) -> tuple[dict, dict]:
    with np.load(path) as z:
        dec = {str(c): z["decisions"][:, i] for i, c in enumerate(z["decision_columns"])}
        starts = {str(c): z["starts"][:, i] for i, c in enumerate(z["start_columns"])} if z["starts"].size else \
            {str(c): np.empty(0, np.int64) for c in z["start_columns"]}
    return dec, starts


# --- Uncertainty -----------------------------------------------------------------------------------------------
def target_groups(targets: np.ndarray) -> list[np.ndarray]:
    _, index = np.unique(targets, return_inverse=True)
    return [np.flatnonzero(index == i) for i in range(index.max() + 1)]


def bootstrap(stat, groups: list[np.ndarray], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """stat(rows) -> float on all rows, then on resampled targets (each with all its games)."""
    rng = np.random.default_rng(seed)
    point = stat(np.concatenate(groups))
    draws = [stat(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
             for _ in range(n_boot)]
    draws = np.asarray(draws, dtype=np.float64)
    if np.isnan(draws).all():
        return float(point), float("nan"), float("nan")
    return float(point), float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))


def stratum_equal(values: np.ndarray, labels: np.ndarray):
    def stat(rows):
        return float(np.mean([values[rows][labels[rows] == s].mean() for s in MAIN_STRATA]))
    return stat


def within(values: np.ndarray, mask: np.ndarray):
    def stat(rows):
        m = mask[rows]
        return float(values[rows][m].mean()) if m.any() else float("nan")
    return stat


# --- Tables ----------------------------------------------------------------------------------------------------
def candidate_table(rec: NavRecords, in_degree: np.ndarray) -> dict:
    labels = stratum(rec.d)
    values = spl(rec.reached, rec.d, rec.clicks)
    out = {"spl_equal": float(np.mean([values[labels == s].mean() for s in MAIN_STRATA])),
           "success_equal": float(np.mean([rec.reached[labels == s].mean() for s in MAIN_STRATA])),
           "seconds_per_game": float(rec.seconds.mean()), "by_stratum": {}}
    for s in MAIN_STRATA:
        sub = rec.subset(labels == s)
        won = sub.reached
        row = summary(sub)
        row["optimal_among_won"] = float((sub.clicks == sub.d)[won].mean()) if won.any() else float("nan")
        row["near_optimal_among_won"] = float((sub.clicks <= sub.d + 1)[won].mean()) if won.any() else float("nan")
        out["by_stratum"][s] = row
    lost = ~rec.reached
    unique, inv = np.unique(rec.target, return_inverse=True)
    per_target = np.bincount(inv, weights=lost.astype(float)).astype(int)
    out["targets_all_lost"] = int((per_target == np.bincount(inv)).sum())
    out["targets_by_lost_games"] = {str(k): int((per_target == k).sum()) for k in range(5)}
    out["budget_losses"] = int((rec.reason == "budget").sum())
    out["other_losses"] = int((lost & (rec.reason != "budget")).sum())
    deg = in_degree[rec.target]
    out["loss_by_target_in_degree"] = {
        f"{a}-{b}" if b < 10**9 else f">{a - 1}": {"games": int(m.sum()), "targets": int(np.unique(rec.target[m]).size),
                                                  "lost": int((lost & m).sum()),
                                                  "rate": float(lost[m].mean()) if m.any() else float("nan")}
        for a, b in IN_DEGREE_BINS for m in [(deg >= a) & (deg <= b)]}
    return out


def contrast_table(records: dict[str, NavRecords], n_boot: int = 2000) -> dict:
    ref = records[NAMES[0]]
    labels = stratum(ref.d)
    groups = target_groups(ref.target)
    spl_of = {n: spl(r.reached, r.d, r.clicks) for n, r in records.items()}
    out = {}
    for name, weights in CONTRASTS.items():
        d_spl = sum(w * spl_of[m] for m, w in weights.items())
        d_succ = sum(w * records[m].reached.astype(float) for m, w in weights.items())
        row = {"spl": bootstrap(stratum_equal(d_spl, labels), groups, n_boot),
               "success": bootstrap(stratum_equal(d_succ, labels), groups, n_boot)}
        for s in MAIN_STRATA:
            mask = labels == s
            row[f"spl_{s}"] = bootstrap(within(d_spl, mask), groups, n_boot)
            row[f"success_{s}"] = bootstrap(within(d_succ, mask), groups, n_boot)
        if len(weights) == 2:
            (a, _), (b, _) = sorted(weights.items(), key=lambda kv: -kv[1])
            row["common_won_clicks"] = {s: common_won(records[a].reached[labels == s], records[a].clicks[labels == s],
                                                      records[b].reached[labels == s], records[b].clicks[labels == s])
                                        for s in MAIN_STRATA}
        out[name] = row
    return out


# --- Same start states -----------------------------------------------------------------------------------------
def start_coverage(dec: dict, starts: dict, rec: NavRecords) -> dict:
    """First decisions of every game (the same start state for every ranker): how often a one-step-closer link is
    within the top k (several good links count), how often the first candidate is one, ties, and for the far
    strata whether the first choice lowers the distance."""
    labels = stratum(rec.d)
    first = dec["step"] == 0
    game = dec["game"][first].astype(int)
    rank = dec["best_good_rank"][first]
    out = {}
    for s in MAIN_STRATA:
        m = labels[game] == s
        entry = {"states": int(m.sum())}
        for k in TOP_K:
            entry[f"top{k}"] = float(((rank >= 0) & (rank < k))[m].mean())
        in10 = m & (rank >= 0) & (rank < 10)
        entry["first_good_given_top10"] = {"k": int((in10 & (rank == 0)).sum()), "n": int(in10.sum())}
        entry["first_reduces_distance"] = float((dec["d_first"][first] < dec["d_current"][first])[m].mean())
        entry["best_good_tied"] = float((dec["best_good_ties"][first] > 1)[m & (rank >= 0)].mean())
        entry["good_links_median"] = float(np.median(dec["good_all"][first][m]))
        out[s] = entry
    return out


def start_sets(starts: dict, games: np.ndarray, k: int = 10) -> dict[int, set]:
    """game -> set of one-step-closer start links within the top k."""
    sel = np.isin(starts["game"], games) & (starts["rank"] < k)
    out: dict[int, set] = {int(g): set() for g in games}
    for g, link in zip(starts["game"][sel].tolist(), starts["link"][sel].tolist(), strict=True):
        out[int(g)].add(int(link))
    return out


def complementarity(starts_a: dict, starts_b: dict, games: np.ndarray, k: int = 10) -> dict:
    """On the same start states: covered by both, only a, only b, neither; and how many distinct good links the two
    top-k lists hold together (the union has at most 2k links; it is not a k = 10 policy)."""
    sa, sb = start_sets(starts_a, games, k), start_sets(starts_b, games, k)
    a = np.array([bool(sa[g]) for g in games.tolist()])
    b = np.array([bool(sb[g]) for g in games.tolist()])
    union = np.array([len(sa[g] | sb[g]) for g in games.tolist()])
    return {"states": int(len(games)), "both": int((a & b).sum()), "only_a": int((a & ~b).sum()),
            "only_b": int((~a & b).sum()), "neither": int((~a & ~b).sum()),
            "distinct_good_in_union_mean": float(union.mean()),
            "distinct_good_a_mean": float(np.mean([len(sa[g]) for g in games.tolist()])),
            "distinct_good_b_mean": float(np.mean([len(sb[g]) for g in games.tolist()]))}


def paired_start_difference(dec_a: dict, dec_b: dict, rec: NavRecords, s: str, n_boot: int = 2000) -> dict:
    """b - a on the same start states of stratum s: top-10 coverage, first candidate good, and game SPL."""
    labels = stratum(rec.d)
    out = {}
    for name, fn in (("top10", lambda dec: (dec["best_good_rank"] >= 0) & (dec["best_good_rank"] < 10)),
                     ("first_good", lambda dec: dec["best_good_rank"] == 0)):
        va, vb = np.zeros(len(rec)), np.zeros(len(rec))
        for dec, v in ((dec_a, va), (dec_b, vb)):
            first = dec["step"] == 0
            v[dec["game"][first].astype(int)] = fn(dec)[first]
        mask = labels == s
        out[name] = bootstrap(within(vb - va, mask), target_groups(rec.target), n_boot)
    return out


# --- Final approach on the agents' own routes ------------------------------------------------------------------
def final_approach(dec: dict, rec: NavRecords, budget: int = 100) -> dict:
    """Decisions at BFS distance 2 with at least two clicks of budget left, split into the start of a d = 2 game and
    later arrivals; lost games split into three disjoint groups. State, game and target weights are kept apart."""
    at2 = (dec["d_current"] == 2) & (dec["step"] <= budget - 2)
    game = dec["game"].astype(int)
    offered = at2 & (dec["good_topk"] > 0)
    chosen = offered & (dec["d_first"] == 1)
    start = at2 & (dec["step"] == 0)
    later = at2 & (dec["step"] > 0)
    out = {}
    for name, m in (("start", start), ("later", later)):
        out[name] = {"states": int(m.sum()), "games": int(np.unique(game[m]).size),
                     "offered_state_share": float(offered[m].mean()) if m.any() else float("nan"),
                     "chosen_given_offered": float(chosen[m].sum() / max(offered[m].sum(), 1))}
        if m.any():
            per_game = np.bincount(game[m], weights=offered[m].astype(float), minlength=len(rec))
            n = np.bincount(game[m], minlength=len(rec))
            has = n > 0
            out[name]["offered_game_weighted"] = float((per_game[has] / n[has]).mean())
            tg = rec.target[has]
            share = per_game[has] / n[has]
            _, inv = np.unique(tg, return_inverse=True)
            out[name]["offered_target_weighted"] = float((np.bincount(inv, weights=share) / np.bincount(inv)).mean())
    lost = np.flatnonzero(~rec.reached)
    reached2 = set(np.unique(game[at2]).tolist())
    offered_games = set(np.unique(game[offered]).tolist())
    groups = {"never_at_2": 0, "at_2_never_offered": 0, "offered_not_chosen": 0}
    for g in lost.tolist():
        if g not in reached2:
            groups["never_at_2"] += 1
        elif g not in offered_games:
            groups["at_2_never_offered"] += 1
        else:
            groups["offered_not_chosen"] += 1
    out["lost_games"] = {"total": int(len(lost)), **groups}
    return out


# --- B2 counterfactual records (package 2) ----------------------------------------------------------------------
def counterfactual_split(path: Path, distances: np.ndarray, targets: np.ndarray, n_boot: int = 2000) -> dict:
    """SPL difference (RL's click - forced first candidate) at decision-time distance 2 and >= 3, with and without
    the first decision, and by the budget left. One sampled deviation per game; seeds can share tasks."""
    rows = [r for r in json.loads(path.read_text(encoding="utf-8"))["rows"] if r["sampled"]]
    game = np.array([r["game"] for r in rows], dtype=np.int64)
    d = distances[game].astype(float)
    step = np.array([r["step"] for r in rows], dtype=float)
    d_cur = np.array([r["d_current"] for r in rows], dtype=float)

    def branch(name):
        a = np.array([r[name] for r in rows], dtype=float)
        return spl(a[:, 0] > 0, d, a[:, 1])

    diff = branch("rl") - branch("first")
    groups = target_groups(targets[game])
    out = {"samples": int(len(rows))}
    cells = {"d2": d_cur == 2, "d3plus": d_cur >= 3, "d2_after_first": (d_cur == 2) & (step > 0),
             "d3plus_after_first": (d_cur >= 3) & (step > 0), "first_decision": step == 0, "later": step > 0,
             "left_90_plus": step <= 10, "left_50_89": (step > 10) & (step <= 50), "left_under_50": step > 50}
    for name, mask in cells.items():
        out[name] = {"n": int(mask.sum()), "spl_diff": bootstrap(within(diff, mask), groups, n_boot)}
    return out


# --- Reference vs the pure Bilge ranking (package 2 records) ---------------------------------------------------
def first_ranks(dec: dict, n_games: int) -> np.ndarray:
    """Zero-based rank of the best one-step-closer link at each game's first decision (-1: none)."""
    out = np.full(n_games, -1.0)
    first = dec["step"] == 0
    out[dec["game"][first].astype(int)] = dec["best_good_rank"][first]
    return out


def start_comparison(rank_a: np.ndarray, rank_b: np.ndarray, labels: np.ndarray, groups: list[np.ndarray],
                     n_boot: int = 2000) -> dict:
    """Same start states: top-1 and top-10 of a and b per stratum, the coverage split, and b - a for top-1."""
    out = {}
    for s in MAIN_STRATA:
        m = labels == s
        ta, tb = (rank_a >= 0) & (rank_a < 10), (rank_b >= 0) & (rank_b < 10)
        both = ta & tb & m
        out[s] = {"top1_a": float((rank_a == 0)[m].mean()), "top1_b": float((rank_b == 0)[m].mean()),
                  "top10_a": float(ta[m].mean()), "top10_b": float(tb[m].mean()),
                  "both": int(both.sum()), "only_a": int((ta & ~tb & m).sum()), "only_b": int((~ta & tb & m).sum()),
                  "neither": int((~ta & ~tb & m).sum()),
                  "first_good_when_both_cover": {"a": int((both & (rank_a == 0)).sum()),
                                                 "b": int((both & (rank_b == 0)).sum()), "n": int(both.sum())},
                  "top1_b_minus_a": bootstrap(within((rank_b == 0).astype(float) - (rank_a == 0), m), groups,
                                              n_boot)}
    return out


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney, ties count one half): P(score of a positive > score of a negative)."""
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    sorted_scores = score[order]
    _, first, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    ranks[order] = np.repeat(first + (counts + 1) / 2.0, counts)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def stage_signal(dec: dict) -> dict:
    """Can the stage be told without the true distance? AUC of observable scores of the first candidate for
    'the page is at distance 2' against 'distance >= 3', on the decisions of an agent's own routes (state-weighted;
    long lost games contribute many states)."""
    m = dec["d_current"] >= 2
    y = dec["d_current"][m] == 2
    return {"decisions": int(m.sum()), "share_d2": float(y.mean()),
            **{col: auc(dec[col][m], y) for col in ("score_first", "tfidf_first") if col in dec}}


def ceiling(values_a: np.ndarray, values_b: np.ndarray, labels: np.ndarray) -> dict:
    """Hindsight choice of the better of two whole games per task: an unreachable bound, not a policy."""
    best = np.maximum(values_a, values_b)
    return {"a": float(np.mean([values_a[labels == s].mean() for s in MAIN_STRATA])),
            "b": float(np.mean([values_b[labels == s].mean() for s in MAIN_STRATA])),
            "per_game_best": float(np.mean([best[labels == s].mean() for s in MAIN_STRATA])),
            "per_game_best_by_stratum": {s: float(best[labels == s].mean()) for s in MAIN_STRATA}}


def bilge_report(reference: str, records: NavRecords, dec: dict, agents_dir: Path, distances: np.ndarray,
                 targets: np.ndarray, n_boot: int = 2000) -> dict:
    def agent(name):
        with np.load(agents_dir / f"{name}.npz", allow_pickle=True) as z:
            games = {str(c): z["games"][:, i] for i, c in enumerate(z["game_columns"])}
            decs = {str(c): z["decisions"][:, i] for i, c in enumerate(z["decision_columns"])}
        return games, decs

    labels = stratum(distances)
    groups = target_groups(targets)
    g_bilge, d_bilge = agent("bilge_greedy")
    order = g_bilge["game"].astype(int)
    reached, clicks = np.zeros(len(distances), bool), np.zeros(len(distances))
    reached[order], clicks[order] = g_bilge["reached"] > 0, g_bilge["clicks"]
    values_ref = spl(records.reached, records.d, records.clicks)
    values_bilge = spl(reached, distances, clicks)
    return {"a": reference, "b": "bilge_greedy",
            "start": start_comparison(first_ranks(dec, len(distances)), first_ranks(d_bilge, len(distances)),
                                      labels, groups, n_boot),
            "spl_ceiling": ceiling(values_ref, values_bilge, labels),
            "success_union": float(np.mean([(records.reached | reached)[labels == s].mean() for s in MAIN_STRATA])),
            "stage_signal_never_peek": stage_signal(agent("never_peek")[1])}


def main(argv: list[str] | None = None) -> None:
    import training
    from nav_metrics import write_json
    from nav_sets import load_development_set, nav_root

    parser = argparse.ArgumentParser(description="Package 3 analyses of the ranker evaluation (selection set)")
    parser.add_argument("--version", default="rankers_v1")
    parser.add_argument("--diagnosis", default="diagnosis_v1")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--bilge", action="store_true", help="compare the N4 reference with the Bilge greedy agent")
    args = parser.parse_args(argv)
    root = nav_root() / args.version
    target = root / ("selection_bilge_comparison.json" if args.bilge else "selection_analysis.json")
    if target.exists():
        raise SystemExit(f"{target} already exists")
    pairs = load_development_set("selection")
    if args.bilge:
        reference = json.loads((root / "selection_eval.json").read_text(encoding="utf-8"))["reference"]["name"]
        report = bilge_report(reference, NavRecords.load(root / f"selection_games_{reference}.npz"),
                              load_decisions(root / f"selection_decisions_{reference}.npz")[0],
                              nav_root() / args.diagnosis / "agents", np.asarray(pairs.distances),
                              np.asarray(pairs.targets), args.n_boot)
        write_json(target, json.loads(json.dumps(report, default=float)))
        print(f"Saved: {target}")
        return
    graph = training.load_trained("trwiki")[0]
    in_degree = np.bincount(graph.indices, minlength=graph.n_nodes)
    records = {n: NavRecords.load(root / f"selection_games_{n}.npz") for n in NAMES}
    decisions = {n: load_decisions(root / f"selection_decisions_{n}.npz") for n in NAMES}
    ref = records[NAMES[0]]
    for r in records.values():
        assert np.array_equal(r.task, ref.task)
    labels = stratum(ref.d)
    d2_games = np.flatnonzero(labels == "2")
    report: dict = {"candidates": {n: candidate_table(records[n], in_degree) for n in NAMES}}
    print("candidate tables", flush=True)
    report["contrasts"] = contrast_table(records, args.n_boot)
    print("contrasts", flush=True)
    report["start_coverage"] = {n: start_coverage(*decisions[n], records[n]) for n in NAMES}
    report["d2_complementarity"] = {
        f"{a}|{b}": complementarity(decisions[a][1], decisions[b][1], d2_games)
        for a, b in (("B_regression", "C_regression"), ("B_lambdarank", "C_lambdarank"),
                     ("phase4_B_regression", "C_lambdarank"), ("B_regression", "B_lambdarank"))}
    report["d2_paired_start"] = {
        f"{b}-{a}": paired_start_difference(decisions[a][0], decisions[b][0], ref, "2", args.n_boot)
        for a, b in (("B_regression", "C_regression"), ("B_lambdarank", "C_lambdarank"),
                     ("phase4_B_regression", "C_lambdarank"), ("B_regression", "B_lambdarank"))}
    report["final_approach"] = {n: final_approach(decisions[n][0], records[n]) for n in NAMES}
    print("start and route analyses", flush=True)
    cf_dir = nav_root() / args.diagnosis / "counterfactual"
    report["b2_counterfactual"] = {p.stem: counterfactual_split(p, np.asarray(pairs.distances),
                                                                np.asarray(pairs.targets), args.n_boot)
                                   for p in sorted(cf_dir.glob("b2_*.json"))}
    write_json(target, json.loads(json.dumps(report, default=float)))
    print(f"Saved: {target}")


if __name__ == "__main__":
    main()
