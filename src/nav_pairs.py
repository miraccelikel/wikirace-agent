"""Distance-stratified task pairs for the local navigation research (draft protocol).

Starts and targets come from separate pools. For each drawn target one BFS gives every start's distance; the
target is used in every requested stratum at once (2, 3, 4 and 5+, optionally 1 as a technical check), so the
strata of a target are sampled together. A target is accepted only if it has enough unused starts in every
requested stratum; the number of rejected targets is reported, since keeping only eligible targets may bias the
sample (towards targets with many starts at every distance).

Duplicates are excluded across the whole draw: a directed (start, target) pair is never drawn twice, neither
within a batch nor across later ones, nor if it is in an exclusion list. A pool that runs out raises an error
instead of returning fewer pairs. Earlier sets are compared through fingerprints (hashed ids), so a reserved set
can be checked for overlap without reading its games or results.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from graph import Graph
from nav_metrics import stratum
from pairs import Pairs


@dataclass
class StratifiedPairs:
    pairs: Pairs
    strata: np.ndarray  # stratum label of each pair ("1", "2", "3", "4", "5+")
    report: dict  # targets tried / accepted / rejected, 5+ distances


def stratified_draw(graph: Graph, start_pool: np.ndarray, target_pool: np.ndarray, n_targets: int,
                    per_stratum: dict[str, int], rng: np.random.Generator,
                    exclude_pairs: set[tuple[int, int]] | None = None,
                    exclude_targets: set[int] | None = None) -> StratifiedPairs:
    """n_targets targets, each with per_stratum[s] starts in every stratum s.

    Targets are tried in a random order of target_pool (minus exclude_targets); starts at the right distance are
    drawn from start_pool without replacement, skipping exclude_pairs and every pair drawn before."""
    start_ok = np.zeros(graph.n_nodes, dtype=bool)
    start_ok[np.asarray(start_pool)] = True
    seen = set(exclude_pairs or ())
    banned = set(exclude_targets or ())
    order = rng.permutation(np.asarray(target_pool))
    starts, targets, distances, labels = [], [], [], []
    tried = rejected = 0
    rejected_by: dict[str, int] = {s: 0 for s in per_stratum}
    for target in order.tolist():
        if len(set(targets)) == n_targets:
            break
        if target in banned:
            continue
        tried += 1
        dist = graph.distances_to(target)
        labels_all = stratum(np.maximum(dist, 1))  # unreachable (-1) and the target itself are masked below
        usable = start_ok & (dist > 0)
        chosen: list[tuple[int, int, str]] = []
        ok = True
        for s, n in per_stratum.items():
            pool = np.flatnonzero(usable & (labels_all == s))
            pool = np.array([u for u in pool.tolist() if (u, target) not in seen], dtype=np.int64)
            if pool.size < n:
                ok = False
                rejected_by[s] += 1
                break
            for u in rng.choice(pool, n, replace=False).tolist():
                chosen.append((u, int(dist[u]), s))
        if not ok:
            rejected += 1
            continue
        for u, du, s in chosen:
            seen.add((u, target))
            starts.append(u)
            targets.append(target)
            distances.append(du)
            labels.append(s)
    if len(set(targets)) < n_targets:
        raise ValueError(f"Not enough eligible targets: {len(set(targets))} of {n_targets} "
                         f"({tried} tried, {rejected} rejected)")
    d = np.array(distances, dtype=np.int32)
    far = d[np.array(labels) == "5+"]
    report = {"targets": n_targets, "tried": tried, "rejected": rejected, "rejected_by_stratum": rejected_by,
              "pairs": len(starts), "distances_5plus": {str(k): int(v) for k, v in
                                                        zip(*np.unique(far, return_counts=True), strict=True)}}
    return StratifiedPairs(Pairs(np.array(starts, dtype=np.int64), np.array(targets, dtype=np.int64), d),
                           np.array(labels), report)


# --- Overlap checks through fingerprints --------------------------------------------------------------------------
def _digest(text: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{text}".encode()).hexdigest()[:20]


def fingerprint(pairs: Pairs, salt: str = "wikirace") -> dict[str, list[str]]:
    """Hashed directed pairs and targets of a set (sorted, without counts or results)."""
    return {
        "pairs": sorted({_digest(f"{s}>{t}", salt) for s, t in zip(pairs.starts.tolist(), pairs.targets.tolist(),
                                                                   strict=True)}),
        "targets": sorted({_digest(str(t), salt) for t in pairs.targets.tolist()}),
    }


def save_fingerprint(path: Path, pairs: Pairs, salt: str = "wikirace") -> None:
    path.write_text(json.dumps(fingerprint(pairs, salt)), encoding="utf-8")


def overlap(a: dict[str, list[str]], b: dict[str, list[str]]) -> dict[str, int]:
    """Shared directed pairs and shared targets of two fingerprints."""
    return {key: len(set(a[key]) & set(b[key])) for key in ("pairs", "targets")}


def check_disjoint(new: Pairs, reserved: dict[str, dict[str, list[str]]], by: str = "targets",
                   salt: str = "wikirace") -> dict[str, dict[str, int]]:
    """Overlap counts of new against every reserved fingerprint; raises if any shares the key `by`."""
    counts = {name: overlap(fingerprint(new, salt), fp) for name, fp in reserved.items()}
    clashes = {name: c for name, c in counts.items() if c[by]}
    if clashes:
        raise ValueError(f"Overlap with reserved sets ({by}): {clashes}")
    return counts


def duplicate_count(pairs: Pairs) -> dict[str, int]:
    """Records, unique directed pairs and the extra records of a pair set."""
    unique = len(set(zip(pairs.starts.tolist(), pairs.targets.tolist(), strict=True)))
    return {"records": len(pairs), "unique_pairs": unique, "extra_records": len(pairs) - unique,
            "targets": int(np.unique(pairs.targets).size)}
