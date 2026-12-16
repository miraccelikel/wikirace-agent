"""Sample-size simulation for target-clustered, distance-stratified comparisons (draft protocol).

Input: per-game differences of two proxy agents (no RL yet), with each game's target and stratum, from a pilot in
which every target has m0 >= 2 games in every main stratum (2, 3, 4, 5+). Model:

    diff[t, s, j] = mu_s + u[t, s] + e[t, s, j]

u is the target's effect in stratum s (correlated across the strata of one target), e the game noise with
variance sigma2_s. The pilot gives cell means c[t, s] (= mu_s + u + noise with variance sigma2_s / m0) and the
pooled within-cell variance sigma2_s. A simulated study resamples whole targets (all strata together), shrinks
their centred cell means so that the between-target variance is var(c_s) - sigma2_s / m0, adds the hypothetical
effects, and adds new game noise N(0, sigma2_s / m) for m games per cell. The estimate of an effect with weights w
is the mean over targets of w . cell means, with a normal 95% interval from the spread over targets (the final
analysis uses target_bootstrap; both treat the target as the unit). Power = share of studies whose interval lies
entirely on the side of the hypothesised effect.

More games per target reduce only the e part: the u part shrinks only with more targets.

Known bias (protocol revision v2): shrinking each stratum's centred cell means also shrinks the covariances between
strata, which contain no game noise. The variance of the overall effect is thus underestimated (0.053 instead of
0.064 in the pilot) and the power overstated. joint_power below resamples whole pilot targets instead and is the
reference; simulate_power is kept so that the pilot's recorded power table can be reproduced.
"""
from dataclasses import dataclass

import numpy as np

from nav_metrics import EFFECT_WEIGHTS, MAIN_STRATA, stratum


@dataclass
class VarianceComponents:
    cells: np.ndarray  # pilot cell means, targets x main strata
    within: np.ndarray  # pooled within-cell variance per stratum
    m0: float  # mean games per cell in the pilot

    @property
    def between(self) -> np.ndarray:
        """Between-target variance per stratum (cell-mean variance minus its game-noise part, floored at 0)."""
        return np.maximum(self.cells.var(axis=0, ddof=1) - self.within / self.m0, 0.0)


def components(diff: np.ndarray, d: np.ndarray, targets: np.ndarray) -> VarianceComponents:
    """Cell means and within-cell variances; only targets with >= 2 games in every main stratum are used."""
    labels = stratum(d)
    keep = np.isin(labels, MAIN_STRATA)
    diff, labels, targets = diff[keep], labels[keep], targets[keep]
    rows, within_sum, within_df, sizes = [], np.zeros(4), np.zeros(4), []
    for t in np.unique(targets).tolist():
        cells = [diff[(targets == t) & (labels == s)] for s in MAIN_STRATA]
        if min(len(c) for c in cells) < 2:
            continue
        rows.append([c.mean() for c in cells])
        for i, c in enumerate(cells):
            within_sum[i] += ((c - c.mean()) ** 2).sum()
            within_df[i] += len(c) - 1
        sizes.extend(len(c) for c in cells)
    if len(rows) < 3:
        raise ValueError("The pilot needs at least 3 targets with >= 2 games in every main stratum")
    return VarianceComponents(np.array(rows), within_sum / within_df, float(np.mean(sizes)))


def simulate_power(vc: VarianceComponents, effects: np.ndarray, n_targets: int, games_per_cell: int,
                   n_sims: int = 2000, seed: int = 0) -> dict[str, float]:
    """Power for every effect of EFFECT_WEIGHTS under the hypothetical stratum effects (Δ2, Δ3, Δ4, Δ5+)."""
    rng = np.random.default_rng(seed)
    centred = vc.cells - vc.cells.mean(axis=0)
    raw = centred.var(axis=0, ddof=1)
    scale = np.sqrt(np.divide(vc.between, raw, out=np.zeros_like(raw), where=raw > 0))
    true_rows = centred * scale + np.asarray(effects, dtype=np.float64)
    noise_sd = np.sqrt(vc.within / games_per_cell)
    weights = {name: np.array(w) for name, w in EFFECT_WEIGHTS.items()}
    hits = {name: 0 for name in weights}
    for _ in range(n_sims):
        picked = true_rows[rng.integers(0, len(true_rows), n_targets)]
        observed = picked + rng.normal(0.0, 1.0, picked.shape) * noise_sd
        for name, w in weights.items():
            per_target = observed @ w
            estimate = per_target.mean()
            half = 1.96 * per_target.std(ddof=1) / np.sqrt(n_targets)
            truth = float(np.dot(w, effects))
            hits[name] += (estimate - half > 0) if truth > 0 else (estimate + half < 0) if truth < 0 else 0
    return {name: hits[name] / n_sims for name in weights}


def required_targets(vc: VarianceComponents, effects: np.ndarray, games_per_cell: int, effect: str = "overall",
                     power: float = 0.8, grid: tuple[int, ...] = (50, 100, 150, 200, 300, 400, 600, 800, 1200, 1600,
                                                                   2400, 3200), n_sims: int = 1000,
                     seed: int = 0) -> int | None:
    """The smallest target count of grid reaching the power for one effect (None if none does)."""
    for n in grid:
        if simulate_power(vc, effects, n, games_per_cell, n_sims, seed)[effect] >= power:
            return n
    return None


# --- Joint power of the primary SPL rule and the success-loss bound -------------------------------------------------
# The variance-component model above treats SPL alone. The decision rule also needs a bound on the success
# difference, which is binary per game and correlated with the SPL difference. The functions below therefore
# resample whole pilot targets with both differences (no normal noise model): a target contributes the 4 x K cell
# means of one way of picking m of its m0 pilot games per stratum, which keeps the within-target dependence across
# strata and the correlation between the metrics.
STAGE_WEIGHTS = {"overall": np.full(4, 0.25), "far": np.array([0.0, 0.0, 0.5, 0.5]),
                 "H": np.array([-0.5, -0.5, 0.5, 0.5])}


def target_cells(diffs: np.ndarray, d: np.ndarray, targets: np.ndarray, games_per_cell: int) -> np.ndarray:
    """Cell means (rows x 4 main strata x K metrics) for every way of picking games_per_cell games per stratum.

    diffs: per-game differences, games x K. Every target needs the same number m0 >= games_per_cell of games in each
    main stratum. With m0 = 2 and one game per cell a target gives 2^4 = 16 rows; with two games per cell, one row.
    """
    from itertools import combinations, product

    diffs = np.asarray(diffs, dtype=np.float64).reshape(len(d), -1)
    labels = stratum(d)
    rows = []
    for t in np.unique(targets).tolist():
        cells = [diffs[(targets == t) & (labels == s)] for s in MAIN_STRATA]
        sizes = {len(c) for c in cells}
        if len(sizes) != 1 or min(sizes) < games_per_cell:
            raise ValueError(f"Target {t}: needs the same number (>= {games_per_cell}) of games in every stratum")
        picks = list(combinations(range(sizes.pop()), games_per_cell))
        for choice in product(picks, repeat=4):
            rows.append([c[list(p)].mean(axis=0) for c, p in zip(cells, choice, strict=True)])
    return np.array(rows)


def _normal_bounds(values: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """values: sims x targets. Mean, lower and upper normal bounds over targets."""
    mean = values.mean(axis=1)
    half = z * values.std(axis=1, ddof=1) / np.sqrt(values.shape[1])
    return mean, mean - half, mean + half


def joint_power(cells: np.ndarray, effects: np.ndarray, n_targets: int, n_sims: int = 4000, seed: int = 0,
                variance_scale: float = 1.0, success_bound: float = -0.02, relevant: float = 0.03,
                method: str = "normal", n_boot: int = 1000, chunk: int = 200) -> dict[str, float]:
    """Probabilities of the decisions of one study with n_targets targets.

    cells: target_cells output with metrics (SPL difference, success difference). effects: true stratum effects,
    4 x 2 (added to the centred cells, whose spread is multiplied by sqrt(variance_scale)). Decisions, with
    two-sided 95% intervals over targets:

    - spl: lower bound of the overall SPL effect > 0;
    - success: lower bound of the overall success difference >= success_bound;
    - joint: both (the primary rule);
    - spl_above_relevant: lower bound of the overall SPL effect > relevant (the claim "at least +0.03");
    - direction_check: overall SPL estimate > 0 and overall success estimate >= success_bound (a confirmation
      check that is not a test);
    - far, H (normal method only): lower bound > 0 unadjusted; far_holm, H_holm: Holm over the two secondary
      tests, each counted only when the primary rule passed (fixed-sequence gatekeeping).
    """
    from statistics import NormalDist

    rng = np.random.default_rng(seed)
    centred = (cells - cells.mean(axis=0)) * np.sqrt(variance_scale) + np.asarray(effects, dtype=np.float64)
    z = NormalDist().inv_cdf(0.975)
    names = ["spl", "success", "joint", "spl_above_relevant", "direction_check"]
    if method == "normal":
        names += ["far", "H", "far_holm", "H_holm"]
    counts = dict.fromkeys(names, 0)
    done = 0
    while done < n_sims:
        size = min(chunk, n_sims - done)
        picked = centred[rng.integers(0, len(centred), (size, n_targets))]  # size x n x 4 x 2
        spl = picked[..., 0] @ STAGE_WEIGHTS["overall"]
        success = picked[..., 1] @ STAGE_WEIGHTS["overall"]
        if method == "normal":
            spl_mean, spl_low, _ = _normal_bounds(spl, z)
            suc_mean, suc_low, _ = _normal_bounds(success, z)
        elif method == "bootstrap":
            spl_mean, suc_mean = spl.mean(axis=1), success.mean(axis=1)
            spl_low, suc_low = np.empty(size), np.empty(size)
            for i in range(size):
                draw = rng.integers(0, n_targets, (n_boot, n_targets))
                spl_low[i] = np.quantile(spl[i][draw].mean(axis=1), 0.025)
                suc_low[i] = np.quantile(success[i][draw].mean(axis=1), 0.025)
        else:
            raise ValueError(f"Unknown method: {method}")
        primary = spl_low > 0
        success_ok = suc_low >= success_bound
        counts["spl"] += int(primary.sum())
        counts["success"] += int(success_ok.sum())
        counts["joint"] += int((primary & success_ok).sum())
        counts["spl_above_relevant"] += int((spl_low > relevant).sum())
        counts["direction_check"] += int(((spl_mean > 0) & (suc_mean >= success_bound)).sum())
        if method == "normal":
            gate = primary & success_ok
            p = {}
            for name in ("far", "H"):
                values = picked[..., 0] @ STAGE_WEIGHTS[name]
                mean, low, _ = _normal_bounds(values, z)
                se = (mean - low) / z
                p[name] = np.where(mean > 0, 2 * (1 - np.vectorize(NormalDist().cdf)(mean / se)), 1.0)
                counts[name] += int((low > 0).sum())
            small, large = np.minimum(p["far"], p["H"]), np.maximum(p["far"], p["H"])
            first = small < 0.025
            second = first & (large < 0.05)
            for name, other in (("far", "H"), ("H", "far")):
                is_small = p[name] <= p[other]
                passed = np.where(is_small, first, second)
                counts[f"{name}_holm"] += int((passed & gate).sum())
        done += size
    return {name: counts[name] / n_sims for name in names}


def pilot_differences(pilot_dir, agent: str = "lgbm_g2a", reference: str = "tfidf_g2a"):
    """Per-game (SPL, success) differences of two pilot agents on the same tasks, with d and targets."""
    from pathlib import Path

    from nav_metrics import NavRecords, spl

    a = NavRecords.load(Path(pilot_dir) / f"games_{agent}.npz")
    b = NavRecords.load(Path(pilot_dir) / f"games_{reference}.npz")
    if not (np.array_equal(a.task, b.task) and np.array_equal(a.d, b.d)):
        raise ValueError("The two agents did not play the same tasks")
    diffs = np.column_stack([spl(a.reached, a.d, a.clicks) - spl(b.reached, b.d, b.clicks),
                             a.reached.astype(np.float64) - b.reached.astype(np.float64)])
    return diffs, a.d, a.target


def joint_grid(cells: dict[int, np.ndarray], n_sims: int, n_boot_sims: int, seed: int, log=print) -> dict:
    """The sensitivity grid of the protocol's revision (section 9): sizes, success effects, variance scales,
    games per cell, interval method, effect shapes and the two-stage alternatives."""
    sizes, success_effects, scales = (800, 1200, 2000, 2600, 3000), (0.0, 0.01, 0.02), (0.5, 1.0, 2.0)
    uniform = np.full(4, 0.03)
    far_only = np.array([0.0, 0.0, 0.06, 0.06])

    def effects(spl_effect, success_effect):
        return np.column_stack([spl_effect, np.full(4, success_effect)])

    out = {"grid": [], "bootstrap": [], "null": [], "far_only": []}
    for m, c in cells.items():
        for scale in scales:
            for n in sizes:
                for ds in success_effects:
                    r = joint_power(c, effects(uniform, ds), n, n_sims, seed, scale)
                    out["grid"].append({"games_per_cell": m, "variance_scale": scale, "targets": n,
                                        "success_effect": ds, **r})
            log(f"m={m} scale={scale} done")
    for n in (800, 3000):
        for ds in (0.0, 0.01):
            r = joint_power(cells[1], effects(uniform, ds), n, n_boot_sims, seed, method="bootstrap")
            out["bootstrap"].append({"targets": n, "success_effect": ds, **r})
    log("bootstrap done")
    for n in (800, 3000):
        out["null"].append({"targets": n, "case": "no SPL effect, no success change",
                            **joint_power(cells[1], effects(np.zeros(4), 0.0), n, n_sims, seed)})
        out["null"].append({"targets": n, "case": "SPL +0.03, success -0.02 (on the bound)",
                            **joint_power(cells[1], effects(uniform, -0.02), n, n_sims, seed)})
        for ds in success_effects:
            out["far_only"].append({"targets": n, "success_effect": ds,
                                    **joint_power(cells[1], effects(far_only, ds), n, n_sims, seed)})
    return out


def main(argv: list[str] | None = None) -> None:
    import argparse
    import time
    from pathlib import Path

    from nav_metrics import manifest, write_json

    parser = argparse.ArgumentParser(description="Joint power of the SPL rule and the success bound (pilot proxy)")
    parser.add_argument("--pilot", default="../data/interim/trwiki/20261001/nav/pilot_v1")
    parser.add_argument("--out", default="../data/interim/trwiki/20261001/nav/power_v2")
    parser.add_argument("--sims", type=int, default=5000)
    parser.add_argument("--bootstrap-sims", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists")
    diffs, d, targets = pilot_differences(args.pilot)
    cells = {m: target_cells(diffs, d, targets, m) for m in (1, 2)}
    result = joint_grid(cells, args.sims, args.bootstrap_sims, args.seed)
    overall = cells[1][..., 0] @ STAGE_WEIGHTS["overall"]
    success = cells[1][..., 1] @ STAGE_WEIGHTS["overall"]
    result["proxy"] = {"agent": "lgbm_g2a", "reference": "tfidf_g2a", "targets": int(np.unique(targets).size),
                       "games": int(len(d)), "mean_spl_difference": float(diffs[:, 0].mean()),
                       "mean_success_difference": float(diffs[:, 1].mean()),
                       "target_level_sd_spl": float(overall.std()), "target_level_sd_success": float(success.std()),
                       "target_level_correlation": float(np.corrcoef(overall, success)[0, 1])}
    vc = components(diffs[:, 0], d, targets)
    result["component_model_check"] = {
        "variance_of_target_overall_spl_pool": float(overall.var()),
        "spl_power_800_component_model": simulate_power(vc, np.full(4, 0.03), 800, 1, args.sims, args.seed)["overall"],
    }
    out.mkdir(parents=True)
    write_json(out / "joint_power.json", result)
    pilot = Path(args.pilot)
    write_json(out / "manifest.json", manifest({"lgbm_g2a": pilot / "games_lgbm_g2a.npz",
                                                "tfidf_g2a": pilot / "games_tfidf_g2a.npz"}, vars(args), started))
    print(f"Saved: {out} ({time.perf_counter() - started:.0f} s)")


if __name__ == "__main__":
    main()
