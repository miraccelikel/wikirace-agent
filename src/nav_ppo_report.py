"""Analyses of the PPO pilot on the selection set (prompt 07; nav/ppo_pilot_v1/preregistration.md, section 5).

    python -m nav_ppo_report     # writes nav/ppo_pilot_v1/report.json (never overwritten)

Controls come from the recorded games (pre_rl_v1, rl_prep_v1); nothing is played here. Within a task the three
seeds' SPL and success are averaged first; intervals resample targets with their four strata together
(nav_metrics.target_bootstrap, 2,000 draws, seed 0) and are conditional on the three trained seeds. Exploratory.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from nav_metrics import MAIN_STRATA, common_won, spl, stratum, target_bootstrap
from nav_ppo import DECISION_COLUMNS, GAME_COLUMNS, SEEDS

REASONS = ("reached", "budget", "dead_end", "no_options")
EXPECTED = {"a0": 0.440578, "threshold": 0.459918, "first_click": 0.451300, "a1": 0.443123, "random": 0.4516}


def per_game(reached, clicks, d) -> dict[str, np.ndarray]:
    reached = np.asarray(reached, bool)
    clicks = np.asarray(clicks, np.float64)
    return {"spl": spl(reached, d, clicks), "success": reached.astype(float),
            "optimal": (reached & (clicks == d)).astype(float), "within1": (reached & (clicks <= d + 1)).astype(float)}


def stratum_mean(v: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean([v[labels == s].mean() for s in MAIN_STRATA]))


def describe(runs: list[dict], d: np.ndarray, targets: np.ndarray) -> dict:
    """runs: one dict per seed with reached, clicks, reason (codes); returns seed-averaged metrics."""
    labels = stratum(d)
    metrics = [per_game(r["reached"], r["clicks"], d) for r in runs]
    mean = {k: np.mean([m[k] for m in metrics], axis=0) for k in metrics[0]}
    out = {k: stratum_mean(v, labels) for k, v in mean.items()}
    out["by_stratum"] = {s: {k: float(v[labels == s].mean()) for k, v in mean.items()} for s in MAIN_STRATA}
    won_over = np.concatenate([(r["clicks"] - d)[np.asarray(r["reached"], bool)] for r in runs])
    out["median_overhead_won"] = float(np.median(won_over)) if len(won_over) else float("nan")
    out["won_games_pooled_over_seeds"] = int(len(won_over))
    out["reasons_per_seed_mean"] = {name: float(np.mean([(np.asarray(r["reason"]) == i).sum() for r in runs]))
                                    for i, name in enumerate(REASONS)}
    _, group = np.unique(targets, return_inverse=True)
    lost_all = [int((np.bincount(group, weights=~np.asarray(r["reached"], bool)) == 4).sum()) for r in runs]
    out["targets_lost_4_of_4_per_seed"] = lost_all
    out["seeds"] = len(runs)
    return out


def contrast(a: dict[str, np.ndarray], b: dict[str, np.ndarray], d, targets, n_boot: int) -> dict:
    """a - b with seed-averaged per-game values; SPL and success (percentage points)."""
    return {"spl": target_bootstrap(a["spl"] - b["spl"], d, targets, n_boot, 0),
            "success_pp": target_bootstrap(100 * (a["success"] - b["success"]), d, targets, n_boot, 0)}


def better_same_worse(a: np.ndarray, b: np.ndarray) -> dict[str, int]:
    return {"better": int((a > b).sum()), "same": int((a == b).sum()), "worse": int((a < b).sum())}


def quartile_rates(values: np.ndarray, actions: np.ndarray) -> list[dict]:
    """a1 rate in the quartiles of a feature among the given decisions (cut points from these decisions only)."""
    if len(values) == 0:
        return []
    cuts = np.quantile(values, [0.25, 0.5, 0.75])
    bins = np.searchsorted(cuts, values, side="right")
    return [{"quartile": q + 1, "decisions": int((bins == q).sum()),
             "a1_rate": float(actions[bins == q].mean()) if (bins == q).any() else float("nan"),
             "range": [float(values[bins == q].min()), float(values[bins == q].max())] if (bins == q).any() else []}
            for q in range(4)]


def training_summary(run: Path, window: int = 25) -> list[dict]:
    """Per window of rollouts: training games (sampled actions), their stratum-equal SPL (game-weighted within the
    window), success, a1 share of policy steps, decision-free games; and SB3's optimisation statistics at the end
    of the window (entropy, approximate KL, clip fraction, value loss, explained variance)."""
    import csv

    rows = [json.loads(line) for line in (run / "episodes.jsonl").read_text(encoding="utf-8").splitlines() if line]
    with (run / "sb3" / "progress.csv").open(encoding="utf-8") as f:
        sb3 = [r for r in csv.DictReader(f) if r.get("train/n_updates")]
    out = []
    for start in range(0, len(rows), window):
        part = rows[start:start + window]
        games = sum(r["games"] for r in part)
        steps = sum(r.get("game_policy_steps", 0) for r in part)
        weights = np.array([r["games"] for r in part if r.get("spl_stratum_equal") is not None], dtype=float)
        spls = np.array([r["spl_stratum_equal"] for r in part if r.get("spl_stratum_equal") is not None])
        last_update = (start + len(part)) * 5  # SB3 n_updates after the window's last optimisation
        stats = next((r for r in sb3 if int(float(r["train/n_updates"])) == last_update), None)
        out.append({
            "rollouts": [part[0]["rollout"], part[-1]["rollout"]], "policy_steps_end": part[-1]["policy_steps"],
            "games": games, "decision_free": sum(r["decision_free"] for r in part),
            "spl_sampled": float(np.average(spls, weights=weights)) if len(spls) else None,
            "success_sampled": float(sum(r.get("success", 0) * r["games"] for r in part) / max(games, 1)),
            "a1_share_of_policy_steps": float(sum(r.get("a1_first", 0) + r.get("a1_later", 0) for r in part)
                                              / max(steps, 1)),
            "sb3": None if stats is None else {k.split("/")[1]: float(stats[k]) for k in (
                "train/entropy_loss", "train/approx_kl", "train/clip_fraction", "train/value_loss",
                "train/explained_variance")}})
    return out


def main(argv: list[str] | None = None) -> None:
    from nav_metrics import NavRecords, task_id, write_json
    from nav_ppo import code_hashes, out_dir
    from nav_rl_prep import GAME_COLUMNS as PREP_COLUMNS
    from nav_sets import load_development_set, nav_root

    parser = argparse.ArgumentParser(description="PPO pilot: selection-set analyses")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)
    out = out_dir()
    target = out / "report.json"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    sel = load_development_set("selection")
    d, targets = np.asarray(sel.distances), np.asarray(sel.targets)
    labels = stratum(d)
    ids = np.array([task_id(int(s), int(t)) for s, t in zip(sel.starts, sel.targets, strict=True)])
    pre = nav_root() / "pre_rl_v1" / "selection"
    report: dict = {"identity": {}}

    def record(name):
        rec = NavRecords.load(pre / f"{name}_games.npz")
        if not (np.array_equal(rec.task, ids) and np.array_equal(rec.d, d)):
            raise ValueError(f"{name}: task order differs")
        return {"reached": rec.reached, "clicks": rec.clicks,
                "reason": np.array([REASONS.index(r) for r in rec.reason])}

    controls = {"a0": [record("a0")], "a1": [record("a1")], "threshold": [record("threshold")],
                "random": [record(f"random_seed{s}") for s in range(3)]}
    with np.load(nav_root() / "rl_prep_v1" / "selection" / "first_click.npz") as z:
        g = {c: z["games"][:, i] for i, c in enumerate(PREP_COLUMNS)}
        if not (np.array_equal(z["starts"], sel.starts) and np.array_equal(z["targets"], sel.targets)):
            raise ValueError("first_click: task order differs")
    controls["first_click"] = [{"reached": g["reached"].astype(bool), "clicks": g["clicks"], "reason": g["reason"]}]

    def load_ppo(seed, mode):
        with np.load(out / "selection" / f"seed{seed}_{mode}.npz") as z:
            if not (np.array_equal(z["starts"], sel.starts) and np.array_equal(z["targets"], sel.targets)):
                raise ValueError(f"seed {seed} {mode}: task order differs")
            games = {c: z["games"][:, i] for i, c in enumerate(GAME_COLUMNS)}
            decisions = {c: z["decisions"][:, i] for i, c in enumerate(DECISION_COLUMNS)}
        games["reached"] = games["reached"].astype(bool)
        return games, decisions

    ppo = {mode: [load_ppo(s, mode) for s in SEEDS] for mode in ("full", "first")}
    policies = {**controls, "ppo_full": [g for g, _ in ppo["full"]], "ppo_first": [g for g, _ in ppo["first"]]}
    values = {}
    for name, runs in policies.items():
        metrics = [per_game(r["reached"], r["clicks"], d) for r in runs]
        values[name] = {k: np.mean([m[k] for m in metrics], axis=0) for k in metrics[0]}
    for name, exp in EXPECTED.items():
        got = stratum_mean(values[name]["spl"], labels)
        report["identity"][name] = {"spl": got, "expected": exp, "ok": abs(got - exp) < 5e-5}
    if not all(v["ok"] for v in report["identity"].values()):
        raise ValueError(f"control identity failed: {report['identity']}")
    report["policies"] = {name: describe(runs, d, targets) for name, runs in policies.items()}
    for mode in ("full", "first"):
        report["policies"][f"ppo_{mode}"]["per_seed"] = {
            str(s): {"spl": stratum_mean(per_game(g["reached"], g["clicks"], d)["spl"], labels),
                     "success": stratum_mean(g["reached"].astype(float), labels),
                     "a1_first": int(g["a1_first"].sum()), "a1_later": int(g["a1_later"].sum()),
                     "policy_steps": int(g["policy_steps"].sum()), "model_calls": int(g["model_calls"].sum()),
                     "decision_free": int((g["policy_steps"] == 0).sum())}
            for s, (g, _) in zip(SEEDS, ppo[mode], strict=True)}
    report["contrasts"] = {f"ppo_full-{b}": contrast(values["ppo_full"], values[b], d, targets, args.n_boot)
                           for b in ("a0", "threshold", "first_click", "random", "a1", "ppo_first")}
    report["contrasts"]["ppo_first-a0"] = contrast(values["ppo_first"], values["a0"], d, targets, args.n_boot)
    report["contrasts"]["ppo_first-first_click"] = contrast(values["ppo_first"], values["first_click"], d, targets,
                                                            args.n_boot)
    # per-seed contrasts (point estimates) for seed consistency
    report["per_seed_contrasts"] = {}
    for s, (g, _) in zip(SEEDS, ppo["full"], strict=True):
        v = per_game(g["reached"], g["clicks"], d)
        report["per_seed_contrasts"][str(s)] = {
            f"spl-{b}": {k: float(x) for k, x in _effects(v["spl"] - values[b]["spl"], d).items()}
            for b in ("a0", "threshold", "first_click", "random")}
        report["per_seed_contrasts"][str(s)]["success_pp-a0"] = stratum_mean(100 * (v["success"]
                                                                                     - values["a0"]["success"]), labels)
    # common won games: clicks of PPO-Full minus N4, per seed and stratum
    n4 = controls["a0"][0]
    report["common_won_vs_n4"] = {str(s): {st: common_won(g["reached"][labels == st], g["clicks"][labels == st],
                                                          n4["reached"][labels == st], n4["clicks"][labels == st])
                                           for st in MAIN_STRATA}
                                  for s, (g, _) in zip(SEEDS, ppo["full"], strict=True)}
    # PPO-Full vs PPO-First, same seed
    report["full_vs_first"] = {}
    for s, (full, _), (first, _) in zip(SEEDS, ppo["full"], ppo["first"], strict=True):
        vf, vs = per_game(full["reached"], full["clicks"], d)["spl"], per_game(first["reached"], first["clicks"],
                                                                                 d)["spl"]
        no_later = full["a1_later"] == 0
        report["full_vs_first"][str(s)] = {
            "spl": better_same_worse(vf, vs),
            "only_full_won": int((full["reached"] & ~first["reached"]).sum()),
            "only_first_won": int((first["reached"] & ~full["reached"]).sum()),
            "start_decisions_identical": bool(np.array_equal(full["first_action"], first["first_action"])),
            "games_without_later_a1": int(no_later.sum()),
            "identical_outcomes_without_later_a1": bool(
                np.array_equal(full["clicks"][no_later], first["clicks"][no_later])
                and np.array_equal(full["reached"][no_later], first["reached"][no_later])),
            "by_stratum_spl_diff": {st: float((vf - vs)[labels == st].mean()) for st in MAIN_STRATA}}
    # behaviour: a1 rates, collapse, feature quartiles (cut points from PPO-Full's own decisions)
    report["behaviour"] = {}
    for s, (g, dec) in zip(SEEDS, ppo["full"], strict=True):
        first = dec["clicks"] == 0
        act = dec["action"] == 1
        games_with_steps = g["policy_steps"] > 0
        share = np.divide(g["a1_first"] + g["a1_later"], g["policy_steps"], out=np.zeros(len(d)),
                          where=games_with_steps)
        report["behaviour"][str(s)] = {
            "decisions": int(len(act)), "a1_rate": float(act.mean()),
            "a1_rate_first": float(act[first].mean()), "a1_rate_later": float(act[~first].mean()),
            "first_decisions": int(first.sum()),
            "games_all_a0": int((games_with_steps & (share == 0)).sum()),
            "games_all_a1": int((games_with_steps & (share == 1)).sum()),
            "a1_rate_by_stratum": {st: float(act[np.isin(dec["game"], np.flatnonzero(labels == st))].mean())
                                   for st in MAIN_STRATA},
            "lr_gap_a0_a1_quartiles": {"first": quartile_rates(dec["lr_gap_a0_a1"][first], act[first]),
                                       "later": quartile_rates(dec["lr_gap_a0_a1"][~first], act[~first])},
            "estimate_quartiles": {"first": quartile_rates(dec["estimate"][first], act[first]),
                                   "later": quartile_rates(dec["estimate"][~first], act[~first])}}
    # where PPO-Full and the threshold rule part ways (seed-averaged SPL)
    diff = values["ppo_full"]["spl"] - values["threshold"]["spl"]
    report["divergence_vs_threshold"] = {st: {"tasks": int((labels == st).sum()),
                                              "ppo_better": int((diff[labels == st] > 0).sum()),
                                              "equal": int((diff[labels == st] == 0).sum()),
                                              "ppo_worse": int((diff[labels == st] < 0).sum())}
                                         for st in MAIN_STRATA}
    report["training"] = {str(s): training_summary(out / "seeds" / f"seed{s}") for s in SEEDS}
    report["checkpoint_choice"] = json.loads((out / "checkpoint_choice.json").read_text(encoding="utf-8"))
    report["meta"] = {"n_boot": args.n_boot, "bootstrap_seed": 0, "code_sha256": code_hashes(),
                      "note": "selection set: exploratory development results; intervals conditional on 3 seeds"}
    write_json(target, json.loads(json.dumps(report, default=float)))
    print(f"Saved: {target}")


def _effects(diff: np.ndarray, d: np.ndarray) -> dict:
    from nav_metrics import stratum_effects

    return stratum_effects(diff, d)


if __name__ == "__main__":
    main()
