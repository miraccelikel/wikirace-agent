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
