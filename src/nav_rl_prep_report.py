"""Analyses of the final preparation (prompt 06; plan nav/rl_prep_v1/analysis_plan.md).

    python -m nav_rl_prep_report    # writes nav/rl_prep_v1/report.json

A1: the one-step label (only a1 optimal vs only a0 optimal) on the recorded a0 routes, and the first clicks of the
recorded random control. A2: the free features of the calibration a0 routes. A3: the first-click control against
the recorded policies. B1: gamma = 0.999 with policy steps = disagreements. B2: games without any disagreement.
Selection-set results are exploratory.
"""
import argparse
import json

import numpy as np

from nav_env import FEATURES
from nav_metrics import MAIN_STRATA, NavRecords, common_won, spl, stratum
from nav_rankers_report import bootstrap, stratum_equal, target_groups, within

DIRECTIONS = {"estimate": -1, "lr_gap12": -1, "lr_gap_a0_a1": -1, "bilge_a0": 0, "bilge_a1": 1, "bilge_gap": 1,
              "a1_lr_rank": -1, "a0_bilge_rank": 1, "first_click": 1, "clicks": 0, "n_links": 0, "n_candidates": 0}
SEEN = ("estimate", "a1_lr_rank", "first_click")  # directions fixed before, results seen before this plan


def auc(score: np.ndarray, positive: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Weighted P(score of a positive > score of a negative), ties one half; NaN with a single class."""
    w = np.ones(len(score)) if weight is None else np.asarray(weight, dtype=np.float64)
    pw, nw = np.where(positive, w, 0.0), np.where(positive, 0.0, w)
    if pw.sum() == 0 or nw.sum() == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    s = score[order]
    _, start = np.unique(s, return_index=True)
    pos_g, neg_g = np.add.reduceat(pw[order], start), np.add.reduceat(nw[order], start)
    neg_below = np.cumsum(neg_g) - neg_g
    return float((pos_g * (neg_below + 0.5 * neg_g)).sum() / (pw.sum() * nw.sum()))


def auc_interval(score, positive, targets, weight=None, n_boot: int = 2000, seed: int = 12):
    groups = target_groups(targets)
    w = None if weight is None else np.asarray(weight)
    return bootstrap(lambda rows: auc(score[rows], positive[rows], None if w is None else w[rows]), groups,
                     n_boot, seed)


def finite_correct(d_current: np.ndarray, d_candidate: np.ndarray) -> np.ndarray:
    return np.isfinite(d_current) & np.isfinite(d_candidate) & (d_candidate == d_current - 1)


def label_cells(agree, d_current, d_a0, d_a1, good) -> dict:
    """The one-step label and the counts of the excluded decisions (invisible to any policy)."""
    c0, c1 = finite_correct(d_current, d_a0), finite_correct(d_current, d_a1)
    dis = agree == 0
    return {"usable": dis & (c0 ^ c1), "positive": c1, "counts": {
        "decisions": int(len(agree)), "agreements": int((~dis).sum()), "disagreements": int(dis.sum()),
        "only_a1": int((dis & c1 & ~c0).sum()), "only_a0": int((dis & c0 & ~c1).sum()),
        "both": int((dis & c0 & c1).sum()), "neither": int((dis & ~c0 & ~c1).sum()),
        "no_optimal_in_pool": int((dis & (good == 0)).sum())}}


def one_step_table(cols: dict, targets_of_game: np.ndarray, n_boot: int) -> dict:
    """A1: -estimate and -a1_index AUC for all, first click (step == 0) and later decisions."""
    game = cols["game"].astype(int)
    cell = label_cells(cols["agree"], cols["d_current"], cols["d_a0"], cols["d_a1"], cols["good_in_pool"])
    out = {"counts": cell["counts"]}
    for name, m in (("all", cell["usable"]), ("first", cell["usable"] & (cols["step"] == 0)),
                    ("later", cell["usable"] & (cols["step"] > 0))):
        y = cell["positive"][m]
        row = {"decisions": int(m.sum()), "positive_a1": int(y.sum()), "negative_a0": int((~y).sum()),
               "games": int(np.unique(game[m]).size), "targets": int(np.unique(targets_of_game[game[m]]).size)}
        for field in ("estimate", "a1_index"):
            score = -cols[field][m]
            row[f"-{field}"] = auc_interval(score, y, targets_of_game[game[m]], n_boot=n_boot)
        out[name] = row
    return out


def random_first_click(seeds: list[tuple[NavRecords, dict]], labels: np.ndarray, targets: np.ndarray,
                       n_boot: int = 4000, seed: int = 11) -> dict:
    """Within each task, mean SPL of the seeds whose first click was a1 minus that of the seeds whose first click
    was a0 (later actions random in both). Tasks where both first clicks occur; targets resampled (all 800)."""
    firsts = []
    for rec, col in seeds:
        rows = np.flatnonzero(col["step"] == 0)
        rows = rows[np.argsort(col["game"][rows])]
        if not np.array_equal(col["game"][rows], np.arange(len(rec))):
            raise ValueError("every game needs a first decision row")
        firsts.append({k: v[rows] for k, v in col.items()})
    same = all(np.array_equal(firsts[0][k], f[k]) for f in firsts[1:]
               for k in ("d_current", "n_candidates", "agree", "a1_index", "estimate", "d_a0", "d_a1",
                         "good_in_pool"))
    if not same or not all(np.array_equal(seeds[0][0].task, r.task) for r, _ in seeds):
        raise ValueError("the first states of the seeds differ")
    a = np.array([f["action"] > 0 for f in firsts])
    values = np.array([spl(r.reached, r.d, r.clicks) for r, _ in seeds])
    mixed = a.any(0) & (~a).any(0)
    y = np.zeros(a.shape[1])
    y[mixed] = ((a * values).sum(0)[mixed] / a.sum(0)[mixed]
                - ((~a) * values).sum(0)[mixed] / (~a).sum(0)[mixed])
    uniq, group = np.unique(targets, return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, len(uniq), (n_boot, len(uniq)))
    a1_index = firsts[0]["a1_index"]
    d = seeds[0][0].d

    def summary(mask):
        counts = np.bincount(group[mask], minlength=len(uniq))
        totals = np.bincount(group[mask], weights=y[mask], minlength=len(uniq))
        samples = totals[draws].sum(1) / np.maximum(counts[draws].sum(1), 1)
        return samples, {"games": int(mask.sum()), "targets": int((counts > 0).sum()),
                         "mean": float(y[mask].mean()) if mask.any() else float("nan"),
                         "ci": [float(v) for v in np.quantile(samples, [0.025, 0.975])]}

    out = {"identical_first_states": True}
    samples = {}
    for name, m in (("all", mixed), ("a1_second", mixed & (a1_index == 1)),
                    ("a1_third_to_tenth", mixed & (a1_index >= 2)), ("d0_2", mixed & (d == 2)),
                    ("d0_3plus", mixed & (d >= 3))):
        samples[name], out[name] = summary(m)
    diff = samples["a1_second"] - samples["a1_third_to_tenth"]
    out["a1_second_minus_rest"] = {"mean": float(out["a1_second"]["mean"] - out["a1_third_to_tenth"]["mean"]),
                                   "ci": [float(v) for v in np.quantile(diff, [0.025, 0.975])]}
    out["note"] = "conditional on three fixed random streams; no multiplicity adjustment; d0 split diagnostic only"
    return out


def feature_tables(col: dict, targets_of_game: np.ndarray, n_boot: int) -> dict:
    """A2 on the calibration a0 routes: action label (only a1 vs only a0 optimal) and proximity (d = 2 vs >= 3),
    decision-weighted and with equal total weight per game; Spearman correlations at disagreements."""
    from scipy.stats import rankdata

    game = col["game"].astype(int)
    cell = label_cells(col["agree"], col["d_current"], col["d_a0"], col["d_a1"], col["good_in_pool"])
    first = col["clicks"] == 0
    action = {}
    for name, m in (("all", cell["usable"]), ("first", cell["usable"] & first),
                    ("later", cell["usable"] & ~first)):
        y = cell["positive"][m]
        _, inv = np.unique(game[m], return_inverse=True)
        per_game = 1.0 / np.bincount(inv)[inv] if m.any() else np.empty(0)
        rows = {"decisions": int(m.sum()), "positive_a1": int(y.sum()), "negative_a0": int((~y).sum()),
                "games": int(np.unique(game[m]).size), "targets": int(np.unique(targets_of_game[game[m]]).size),
                "features": {}}
        for f in FEATURES:
            direction = DIRECTIONS[f]
            score = col[f][m] * (direction if direction else 1)
            if np.unique(col[f][m]).size == 1:
                rows["features"][f] = {"direction": direction, "note": "constant in this subgroup: AUC undefined"}
                continue
            rows["features"][f] = {
                "direction": direction, "seen_before": f in SEEN,
                "decision_weighted": auc_interval(score, y, targets_of_game[game[m]], n_boot=n_boot),
                "game_weighted": auc_interval(score, y, targets_of_game[game[m]], per_game, n_boot=n_boot)}
        action[name] = rows
    d = col["d_current"]
    near = np.isfinite(d) & (d >= 2)
    _, inv = np.unique(game[near], return_inverse=True)
    per_game = 1.0 / np.bincount(inv)[inv]
    proximity = {"decisions": int(near.sum()), "share_d2": float((d[near] == 2).mean()), "features": {}}
    for f in FEATURES:
        score = col[f][near] * (-1 if f == "estimate" else 1)
        proximity["features"][f] = {"direction": -1 if f == "estimate" else "raw",
                                    "decision_weighted": auc(score, d[near] == 2),
                                    "game_weighted": auc(score, d[near] == 2, per_game)}
    dis = col["agree"] == 0
    ranks = np.array([rankdata(col[f][dis]) for f in FEATURES])
    corr = np.corrcoef(ranks)
    pairs = [(FEATURES[i], FEATURES[j], float(corr[i, j])) for i in range(len(FEATURES))
             for j in range(i + 1, len(FEATURES)) if abs(corr[i, j]) >= 0.7]
    return {"action": action, "proximity": proximity, "counts": cell["counts"],
            "spearman_abs_ge_0_7_at_disagreements": pairs}


def policy_summary(values: dict, labels: np.ndarray) -> dict:
    out = {}
    for name, v in values.items():
        row = {"spl": float(np.mean([v["spl"][labels == s].mean() for s in MAIN_STRATA])),
               "success": float(np.mean([v["success"][labels == s].mean() for s in MAIN_STRATA])),
               "optimal": float(np.mean([v["optimal"][labels == s].mean() for s in MAIN_STRATA])),
               "a1_first": float(v["a1_first"].sum()), "a1_later": float(v["a1_later"].sum()),
               "policy_steps": float(v["steps"].sum())}
        for s in MAIN_STRATA:
            m = labels == s
            row[s] = {"spl": float(v["spl"][m].mean()), "success": float(v["success"][m].mean()),
                      "optimal": float(v["optimal"][m].mean()), "a1_first": float(v["a1_first"][m].sum()),
                      "a1_later": float(v["a1_later"][m].sum())}
        row["switch_rate_at_disagreements"] = (row["a1_first"] + row["a1_later"]) / max(row["policy_steps"], 1)
        out[name] = row
    return out


def far_and_h(labels):
    def far(v):
        def stat(rows):
            return float(np.mean([v[rows][labels[rows] == s].mean() for s in ("4", "5+")]))
        return stat

    def h(v):
        def stat(rows):
            m = {s: v[rows][labels[rows] == s].mean() for s in MAIN_STRATA}
            return float((m["4"] + m["5+"]) / 2 - (m["2"] + m["3"]) / 2)
        return stat
    return far, h


def differences(values: dict, labels, groups, pairs, n_boot: int = 2000) -> dict:
    far, h = far_and_h(labels)
    out = {}
    for a, b in pairs:
        d_spl = values[b]["spl"] - values[a]["spl"]
        d_succ = 100 * (values[b]["success"] - values[a]["success"])
        row = {"spl": bootstrap(stratum_equal(d_spl, labels), groups, n_boot),
               "success_pp": bootstrap(stratum_equal(d_succ, labels), groups, n_boot),
               "far": bootstrap(far(d_spl), groups, n_boot), "H": bootstrap(h(d_spl), groups, n_boot)}
        for s in MAIN_STRATA:
            row[f"spl_{s}"] = bootstrap(within(d_spl, labels == s), groups, n_boot)
            row[f"success_pp_{s}"] = bootstrap(within(d_succ, labels == s), groups, n_boot)
        out[f"{b}-{a}"] = row
    return out


def main(argv: list[str] | None = None) -> None:
    import time

    from nav_metrics import write_json
    from nav_pre_rl import git_head
    from nav_rl_prep import CHOICE_COLUMNS, GAME_COLUMNS, VERSION, check_plan, code_hashes
    from nav_sets import load_development_set, load_pairs, nav_root

    parser = argparse.ArgumentParser(description="Analyses of the final RL preparation")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)
    out, src = nav_root() / VERSION, nav_root() / "pre_rl_v1"
    started = time.perf_counter()
    plan = check_plan(out)
    target = out / "report.json"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    pairs = load_development_set("selection")
    cal_pairs = load_pairs(src / "calibration" / "pairs.npz")
    labels = stratum(np.asarray(pairs.distances))
    groups = target_groups(np.asarray(pairs.targets))

    def old(split, name):
        rec = NavRecords.load(src / split / f"{name}_games.npz")
        with np.load(src / split / f"{name}_decisions.npz") as z:
            return rec, {str(c): z["decisions"][:, i] for i, c in enumerate(z["columns"])}

    def new(split, name):
        with np.load(out / split / f"{name}.npz") as z:
            return ({c: z["games"][:, i] for i, c in enumerate(GAME_COLUMNS)},
                    {c: z["choices"][:, i] for i, c in enumerate(CHOICE_COLUMNS)})

    report: dict = {}
    # A1 ------------------------------------------------------------------------------------------------------
    report["A1_one_step"] = {
        "calibration": one_step_table(old("calibration", "a0")[1], np.asarray(cal_pairs.targets), args.n_boot),
        "selection": one_step_table(old("selection", "a0")[1], np.asarray(pairs.targets), args.n_boot)}
    seeds = [old("selection", f"random_seed{s}") for s in range(3)]
    report["A1_random_first_click"] = random_first_click(seeds, labels, np.asarray(pairs.targets))
    print("A1 done", flush=True)
    # A2 ------------------------------------------------------------------------------------------------------
    _, cal_a0 = new("calibration", "a0")
    _, old_a0 = old("calibration", "a0")
    o_new = np.lexsort((cal_a0["clicks"], cal_a0["game"]))
    o_old = np.lexsort((old_a0["step"], old_a0["game"]))
    report["A2_consistency_with_recorded_rows"] = {
        k: bool(np.array_equal(cal_a0[a][o_new], old_a0[b][o_old])) for k, a, b in (
            ("estimate", "estimate", "estimate"), ("a1_index", "a1_lr_rank", "a1_index"),
            ("d_current", "d_current", "d_current"), ("d_a0", "d_a0", "d_a0"), ("d_a1", "d_a1", "d_a1"),
            ("agree", "agree", "agree"))} if len(o_new) == len(o_old) else {"rows": False}
    report["A2_features_calibration"] = feature_tables(cal_a0, np.asarray(cal_pairs.targets), args.n_boot)
    print("A2 done", flush=True)
    # A3 ------------------------------------------------------------------------------------------------------
    values = {}
    for name in ("a0", "a1", "threshold"):
        rec, col = old("selection", name)
        steps = np.bincount(col["game"].astype(int), weights=col["agree"] == 0, minlength=len(rec))
        sw = (col["action"] > 0)
        values[name] = {"spl": spl(rec.reached, rec.d, rec.clicks), "success": rec.reached.astype(float),
                        "optimal": (rec.reached & (rec.clicks == rec.d)).astype(float), "steps": steps,
                        "a1_first": np.bincount(col["game"].astype(int), weights=sw & (col["step"] == 0),
                                                minlength=len(rec)),
                        "a1_later": np.bincount(col["game"].astype(int), weights=sw & (col["step"] > 0),
                                                minlength=len(rec)),
                        "reached": rec.reached, "clicks": rec.clicks}
    rnd = []
    for rec, col in seeds:
        sw = col["action"] > 0
        g = col["game"].astype(int)
        rnd.append({"spl": spl(rec.reached, rec.d, rec.clicks), "success": rec.reached.astype(float),
                    "optimal": (rec.reached & (rec.clicks == rec.d)).astype(float),
                    "steps": np.bincount(g, weights=col["agree"] == 0, minlength=len(rec)),
                    "a1_first": np.bincount(g, weights=sw & (col["step"] == 0), minlength=len(rec)),
                    "a1_later": np.bincount(g, weights=sw & (col["step"] > 0), minlength=len(rec))})
    values["random_mean"] = {k: np.mean([r[k] for r in rnd], axis=0) for k in rnd[0]}
    fc_games, fc_choices = new("selection", "first_click")
    fc_reached, fc_clicks = fc_games["reached"].astype(bool), fc_games["clicks"]
    d = np.asarray(pairs.distances)
    values["first_click"] = {"spl": spl(fc_reached, d, fc_clicks), "success": fc_reached.astype(float),
                             "optimal": (fc_reached & (fc_clicks == d)).astype(float),
                             "steps": fc_games["policy_steps"].astype(float),
                             "a1_first": fc_games["a1_first"].astype(float),
                             "a1_later": fc_games["a1_later"].astype(float), "reached": fc_reached,
                             "clicks": fc_clicks}
    if not np.array_equal(np.asarray(pairs.targets), old("selection", "a0")[0].target):
        raise ValueError("selection task order differs")
    report["A3_policies"] = policy_summary(values, labels)
    report["A3_differences"] = differences(values, labels, groups, [
        ("first_click", "threshold"), ("a0", "first_click"), ("random_mean", "first_click"),
        ("a0", "threshold"), ("random_mean", "threshold"), ("a0", "a1"), ("a0", "random_mean")], args.n_boot)
    report["A3_common_won_clicks"] = {
        f"{b}-{a}": {s: common_won(values[b]["reached"][labels == s], values[b]["clicks"][labels == s],
                                   values[a]["reached"][labels == s], values[a]["clicks"][labels == s])
                     for s in MAIN_STRATA}
        for a, b in (("a0", "first_click"), ("first_click", "threshold"), ("a0", "threshold"))}
    # where do the threshold rule and the first-click control part ways?
    th_rec = old("selection", "threshold")[0]
    _, a0_col = old("selection", "a0")
    start_rows = a0_col["step"] == 0
    start_disagree = np.zeros(len(d), bool)
    start_disagree[a0_col["game"][start_rows].astype(int)] = a0_col["agree"][start_rows] == 0
    same_route = (th_rec.clicks == fc_clicks) & (th_rec.reached == fc_reached) & (values["threshold"]["a1_later"] == 0)
    diff = values["threshold"]["spl"] - values["first_click"]["spl"]
    report["A3_route_split"] = {
        "start_page_disagreement": int(start_disagree.sum()),
        "threshold_switched_after_the_first_click": int((values["threshold"]["a1_later"] > 0).sum()),
        "games_with_identical_outcome_and_no_later_switch": int(same_route.sum()),
        "spl_difference_from_games_with_later_switches": float(diff[values["threshold"]["a1_later"] > 0].sum()
                                                               / len(diff)),
        "first_click_switches": int(values["first_click"]["a1_first"].sum())}
    print("A3 done", flush=True)
    # B1, B2 -----------------------------------------------------------------------------------------------------
    import nav_reward as nr

    a0_rec = old("selection", "a0")[0]
    m = np.bincount(a0_col["game"].astype(int), weights=a0_col["agree"] == 0, minlength=len(a0_rec))
    r2 = nr.r2(a0_rec.reached, a0_rec.d, a0_rec.clicks)

    def eq(v):
        return float(np.mean([v[labels == s].mean() for s in MAIN_STRATA]))

    report["B1_gamma"] = {
        "r2_gamma1": eq(r2), "r2_gamma0999_policy_steps": eq(nr.terminal_return(r2, m, 0.999)),
        "r2_gamma0999_old_forward_choices": eq(nr.terminal_return(r2, a0_rec.decisions, 0.999)),
        "r2_equals_spl": bool(np.allclose(r2, spl(a0_rec.reached, a0_rec.d, a0_rec.clicks))),
        "games": int(len(m)), "games_without_policy_step": int((m == 0).sum())}
    zero = m == 0
    report["B2_decision_free_games"] = {
        "n4_selection": {"games": int(zero.sum()), "won": int(a0_rec.reached[zero].sum()),
                         "by_stratum": {s: int((zero & (labels == s)).sum()) for s in MAIN_STRATA}},
        "first_click_selection": int((fc_games["policy_steps"] == 0).sum()),
        "same_games_in_first_click": bool(np.array_equal(zero, fc_games["policy_steps"] == 0)),
        "calibration_a0": int((new("calibration", "a0")[0]["policy_steps"] == 0).sum()),
    }
    report["meta"] = {"analysis_plan_sha256": plan["sha256"], "code_sha256": code_hashes(), "git_head": git_head(),
                      "n_boot": args.n_boot, "bootstrap_seeds": {"auc": 12, "random_first_click": 11, "contrasts": 0},
                      "seconds": time.perf_counter() - started}
    write_json(target, json.loads(json.dumps(report, default=float)))
    print(f"Saved: {target}")


if __name__ == "__main__":
    main()
