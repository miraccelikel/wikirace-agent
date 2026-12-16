"""Per-game navigation records and metrics (local navigation research, draft protocol).

Every game is stored, so that common-won tasks, SPL and target-level confidence intervals can be computed later
without replaying. Denominators are kept apart: all games, the agent's own won games, and the games two agents
both won.

- SPL = S * d / max(d, L): S success, d the true shortest distance, L the clicks (back moves included); a lost
  game counts 0 (Anderson et al. 2018, "success weighted by path length").
- optimal: won with L = d; near-optimal: won with L <= d + 1.
- excess clicks L - d and the ratio L / d: over the agent's own won games.
"""
import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

STRATA = ("1", "2", "3", "4", "5+")
MAIN_STRATA = ("2", "3", "4", "5+")


def stratum(d: np.ndarray) -> np.ndarray:
    """Distance strata: 1 (technical check), 2, 3, 4 and 5+."""
    d = np.asarray(d)
    return np.where(d >= 5, "5+", d.astype(str)).astype("<U2")


def task_id(start: int, target: int) -> str:
    """An anonymous task id: the first 16 hex digits of SHA-256 of "start>target" (node ids, no titles)."""
    return hashlib.sha256(f"{start}>{target}".encode()).hexdigest()[:16]


@dataclass
class NavRecords:
    """Columns, one row per game."""

    task: np.ndarray  # anonymous task id
    target: np.ndarray
    seed: np.ndarray
    d: np.ndarray  # true shortest distance
    clicks: np.ndarray  # L, back moves included
    reached: np.ndarray
    reason: np.ndarray
    backs: np.ndarray
    forced_backs: np.ndarray
    max_depth: np.ndarray
    decisions: np.ndarray
    deviations: np.ndarray
    seconds: np.ndarray

    @classmethod
    def from_results(cls, results, distances: np.ndarray, seed: int = 0) -> "NavRecords":
        """From nav_game.NavResult objects; distances are the pairs' true shortest distances."""
        if any(d <= 0 for d in np.asarray(distances).tolist()):
            raise ValueError("Every pair needs start != target (d > 0)")
        columns = {
            "task": np.array([task_id(r.start, r.target) for r in results]),
            "target": np.array([r.target for r in results], dtype=np.int64),
            "seed": np.full(len(results), seed, dtype=np.int64),
            "d": np.asarray(distances, dtype=np.int64),
            "clicks": np.array([r.clicks for r in results], dtype=np.int64),
            "reached": np.array([r.reached for r in results], dtype=bool),
            "reason": np.array([r.reason for r in results]),
        }
        for name in ("backs", "forced_backs", "max_depth", "decisions", "deviations"):
            columns[name] = np.array([getattr(r, name) for r in results], dtype=np.int64)
        columns["seconds"] = np.array([r.seconds for r in results], dtype=np.float64)
        return cls(**columns)

    def __len__(self) -> int:
        return len(self.task)

    def subset(self, mask: np.ndarray) -> "NavRecords":
        return NavRecords(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> "NavRecords":
        with np.load(path) as data:
            return cls(**{f.name: data[f.name] for f in fields(cls)})


def spl(reached: np.ndarray, d: np.ndarray, clicks: np.ndarray) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64)
    if np.any(d <= 0):
        raise ValueError("SPL needs d > 0")
    return np.where(reached, d / np.maximum(d, clicks), 0.0)


def _quantiles(x: np.ndarray, prefix: str) -> dict[str, float]:
    if x.size == 0:
        return {f"{prefix}_{name}": float("nan") for name in ("mean", "median", "p90", "p95")}
    return {f"{prefix}_mean": float(x.mean()), f"{prefix}_median": float(np.median(x)),
            f"{prefix}_p90": float(np.percentile(x, 90)), f"{prefix}_p95": float(np.percentile(x, 95))}


def summary(r: NavRecords) -> dict[str, float]:
    """Means over all games (success, optimal, near-optimal, SPL, back moves, loss reasons) and over the agent's own
    won games (excess clicks, L / d)."""
    n = len(r)
    won = r.reached
    out: dict[str, float] = {"games": n, "won": int(won.sum())}
    if n == 0:
        return out
    out.update({
        "success": float(won.mean()),
        "optimal": float((won & (r.clicks == r.d)).mean()),
        "near_optimal": float((won & (r.clicks <= r.d + 1)).mean()),
        "spl": float(spl(won, r.d, r.clicks).mean()),
        "backs": float(r.backs.mean()),
        "forced_backs": float(r.forced_backs.mean()),
        "seconds": float(r.seconds.sum()),
    })
    out.update(_quantiles((r.clicks - r.d)[won].astype(np.float64), "excess"))
    out.update(_quantiles((r.clicks / r.d)[won].astype(np.float64), "ratio"))
    for reason in ("no_options", "dead_end", "budget"):
        out[f"lost_{reason}"] = float((r.reason == reason).mean())
    return out


def by_stratum(r: NavRecords) -> dict[str, dict[str, float]]:
    labels = stratum(r.d)
    return {s: summary(r.subset(labels == s)) for s in STRATA if np.any(labels == s)}


def common_won(a_reached: np.ndarray, a_clicks: np.ndarray, b_reached: np.ndarray,
               b_clicks: np.ndarray) -> dict[str, float]:
    """Clicks of two agents on the same tasks, three quantities kept apart.

    - own_a, own_b: each agent's mean clicks over its own won games (different games in general);
    - conditional: mean of a - b over the games both won (nan if there is none);
    - contribution: the sum of a - b over the games both won divided by all games, which is the part of a total
      cost difference due to those games (0 if there is none)."""
    a_reached, b_reached = np.asarray(a_reached, bool), np.asarray(b_reached, bool)
    a_clicks, b_clicks = np.asarray(a_clicks, np.float64), np.asarray(b_clicks, np.float64)
    both = a_reached & b_reached
    diff = (a_clicks - b_clicks)[both]
    return {
        "own_a": float(a_clicks[a_reached].mean()) if a_reached.any() else float("nan"),
        "own_b": float(b_clicks[b_reached].mean()) if b_reached.any() else float("nan"),
        "both_won": int(both.sum()),
        "conditional": float(diff.mean()) if diff.size else float("nan"),
        "contribution": float(diff.sum() / len(both)) if len(both) else 0.0,
    }


# --- Target-level effects -------------------------------------------------------------------------------------
EFFECT_WEIGHTS = {  # over MAIN_STRATA (2, 3, 4, 5+)
    "overall": (0.25, 0.25, 0.25, 0.25),
    "far": (0.0, 0.0, 0.5, 0.5),
    "interaction": (-0.5, -0.5, 0.5, 0.5),  # H = (Δ4 + Δ5+)/2 - (Δ2 + Δ3)/2
}


def stratum_effects(diff: np.ndarray, d: np.ndarray) -> dict[str, float]:
    """Δ per main stratum (mean over its games) and the weighted effects of EFFECT_WEIGHTS."""
    labels = stratum(d)
    deltas = np.array([diff[labels == s].mean() if np.any(labels == s) else np.nan for s in MAIN_STRATA])
    out = {f"delta_{s}": float(x) for s, x in zip(MAIN_STRATA, deltas, strict=True)}
    out.update({name: float(np.dot(w, deltas)) for name, w in EFFECT_WEIGHTS.items()})
    return out


def target_bootstrap(diff: np.ndarray, d: np.ndarray, targets: np.ndarray, n_boot: int = 2000,
                     seed: int = 0) -> dict[str, tuple[float, float, float]]:
    """Paired bootstrap that resamples targets with all their games in every stratum together.

    diff is the per-game difference (seeds already averaged within the game). Returns, for every effect of
    stratum_effects, (estimate, 2.5% and 97.5% percentiles)."""
    point = stratum_effects(diff, d)
    unique, index = np.unique(targets, return_inverse=True)
    groups = [np.flatnonzero(index == i) for i in range(len(unique))]
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in point}
    for _ in range(n_boot):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for name, value in stratum_effects(diff[rows], d[rows]).items():
            draws[name].append(value)
    return {name: (point[name], float(np.nanpercentile(draws[name], 2.5)), float(np.nanpercentile(draws[name], 97.5)))
            for name in point}


# --- Run manifest -----------------------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(files: dict[str, Path], parameters: dict, started: float, command: list[str] | None = None) -> dict:
    """What a run used, recorded at run time: SHA-256 of the model and data files, parameters, software versions,
    the command and the duration."""
    import importlib.metadata as metadata

    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for package in ("lightgbm",):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "files": {name: {"path": str(path), "sha256": sha256(path)} for name, path in files.items()},
        "parameters": parameters,
        "versions": versions,
        "command": command if command is not None else sys.argv,
        "seconds": round(time.perf_counter() - started, 1),
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
