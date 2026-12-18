"""Compute selection diagnostics without replaying a game."""
import json

import numpy as np

from nav_metrics import task_id
from nav_route_audit import OUT, matched_actions, originals
from nav_sets import load_development_set, nav_root


def eligible(r):
    return (r["agree"] == 0) & (r["a0_ok"] != r["a1_ok"])


def conditional(r, mask):
    pick = mask & eligible(r)
    if not pick.any():
        return {"decisions": 0}
    key = (r["seed"][pick] * 3200 + r["game"][pick]).astype(int)
    counts = np.bincount(key)
    right = r["a1_ok"][pick] == r["action"][pick]
    result = {"decisions": int(pick.sum()), "games": int((counts > 0).sum())}
    for name, ok in [("n4", r["a0_ok"][pick]), ("bilge", r["a1_ok"][pick]), ("ppo", right)]:
        by_game = np.bincount(key, weights=ok, minlength=len(counts))
        result[name] = float(ok.mean())
        result[name + "_game"] = float((by_game[counts > 0] / counts[counts > 0]).mean())
    return result


def risk(r, mask):
    at_risk = mask & (r["on_path"] == 1)
    errs = r["first_error"][at_risk].astype(int)
    types = np.bincount(errs, minlength=4)[1:]
    return {"exposed": len(errs), "errors": int(types.sum()), "by_type": types.tolist(),
            "rate": float(types.sum() / len(errs)) if len(errs) else None}


def arrival(r, distances):
    """Condition on reaching distance two without a previous mistake; do not mix up start and remaining distance."""
    initial = np.minimum(distances[r["game"].astype(int)], 5)
    two = r["remaining"] == 2
    return {str(d): risk(r, two & (initial == d)) for d in (2, 3, 4, 5)}


def breakdown(r):
    first = r["clicks"] == 0
    dist = np.minimum(r["remaining"], 5)
    rows = {}
    for label, mask in [("all", first | ~first), ("first", first),
                        ("later", ~first), ("prefix", r["on_path"] == 1)]:
        rows[label] = {}
        for d in (0, 2, 3, 4, 5):
            sub = mask & (dist == d) if d else mask
            rows[label][str(d)] = {"conditional": conditional(r, sub), "risk": risk(r, sub)}
    return rows


def controls(r):
    """Evaluate counterfactual local progress only on the observed decision states."""
    result = []
    for seed in range(3):
        active = (r["seed"] == seed) & (r["agree"] == 0)
        first = r["clicks"][active] == 0
        actual = r["action"][active]
        random, permuted = matched_actions(actual, first, seed)
        unique = eligible(r)[active]
        truth = r["a1_ok"][active]
        for label, mask in [("first", first), ("all", np.ones_like(first)), ("prefix", r["on_path"][active] == 1)]:
            k = unique & mask
            result.append(dict(seed=seed, stage=label, n=int(k.sum()), a1=float(actual[mask].mean()),
                               matched=float((random[k] == truth[k]).mean()),
                               permuted=float((permuted[k] == truth[k]).mean()),
                               ppo=float((actual[k] == truth[k]).mean())))
    return result


def gap_cut(scores, actions):
    """Fit a one-split surrogate predicting Bilge when the ranking gap is small, without splitting ties."""
    order = np.argsort(scores, kind="stable")
    x, y = scores[order], actions[order]
    gain = np.cumsum(2 * y - 1)
    ends = np.flatnonzero(np.r_[np.diff(x) > 0, True])
    best = ends[np.argmax(gain[ends])]
    return float(x[best]) if gain[best] > 0 else -1.0


def imitation(r, targets):
    """Describe the decision, not shortest-path correctness. Hold out complete targets in five folds."""
    ids = np.unique(targets)
    folds = np.random.default_rng(1701).permutation(len(ids)) % 5
    fold = folds[np.searchsorted(ids, targets[r["game"].astype(int)])]
    rows = []
    for seed in range(3):
        active = (r["seed"] == seed) & (r["agree"] == 0)
        for initial in (True, False):
            mask = active & ((r["clicks"] == 0) == initial)
            x, y, f = r["gap"][mask], r["action"][mask], fold[mask]
            predictions = np.zeros_like(y)
            baseline = np.zeros_like(y)
            cuts = []
            for k in range(5):
                train = f != k
                cuts.append(gap_cut(x[train], y[train]))
                predictions[~train] = x[~train] <= cuts[-1]
                baseline[~train] = y[train].mean() >= 0.5
            rows.append(dict(seed=seed, first=initial, decisions=len(y), median_cut=float(np.median(cuts)),
                             fidelity=float((predictions == y).mean()), majority=float((baseline == y).mean())))
    return rows


def split_gain(delta, both_won):
    """Additive game partition. Use the full denominator for both terms."""
    common = float(np.mean(delta * both_won))
    exclusive = float(np.mean(delta * ~both_won))
    total = float(delta.mean())
    if not np.isclose(common + exclusive, total):
        raise ValueError("Inconsistent partition")
    return dict(overall=total, common=common, exclusive=exclusive, share=common / total if total else None)


def selection_gain(pairs, errors):
    file = nav_root() / "pre_rl_v1" / "selection" / "a0_games.npz"
    with np.load(file) as n4:
        ix = {t: i for i, t in enumerate(n4["task"])}
        order = [ix[task_id(s, t)] for s, t in zip(pairs.starts, pairs.targets, strict=True)]
        d = pairs.distances
        if len(set(order)) != len(d) or not np.array_equal(n4["d"][order], d):
            raise ValueError("Unpaired N4 results")
        n4_won = n4["reached"][order].astype(bool)
        ref = n4_won * d / np.maximum(d, n4["clicks"][order])
    delta, both = [], []
    for seed, (_, g, _) in enumerate(originals()):
        won = g[:, 1] == 1
        if not np.array_equal(won & (g[:, 3] == d), errors[seed] == 0):
            raise ValueError("Inconsistent optimality")
        delta.append(won * d / np.maximum(d, g[:, 3]) - ref)
        both.append(won & n4_won)
    return split_gain(np.asarray(delta), np.asarray(both))


def report():
    out = nav_root() / OUT
    data = np.load(out / "replay.npz")
    r = dict(zip(data["columns"], data["records"].T, strict=True))
    pairs = load_development_set("selection")
    d = pairs.distances
    key = (r["seed"] * len(d) + r["game"]).astype(int)
    if not np.all(np.bincount(key[r["clicks"] == 0], minlength=3 * len(d)) == 1):
        raise ValueError("Missing initial states")
    errors = np.bincount(key[r["first_error"] != 0], minlength=3 * len(d)).reshape(3, -1)
    if errors.max() > 1:
        raise ValueError("Repeated first errors")
    result = {"counts": breakdown(r), "arrival": arrival(r, d), "by_seed": [], "seconds": int(data["seconds"])}
    for seed in range(3):
        m = r["seed"] == seed
        result["by_seed"].append(breakdown({name: values[m] for name, values in r.items()}))
    if (out / "limits.npz").exists():
        limits = np.load(out / "limits.npz")
        limit = limits["limit"]
        if np.any((errors == 0) & (limit > 2)):
            raise ValueError("Observed optimal route exceeds its upper bound")
        result["unreachable_by_first_error"] = {}
        for lo, hi in [(0, 2), (2, 10), (10, 100)]:
            group = (limit > lo) & (limit <= hi)
            result["unreachable_by_first_error"][str(hi)] = risk(r, group[r["game"].astype(int)])["by_type"]
        result["limits"] = {str(k): [int(np.sum((limit <= k) & (np.minimum(d, 5) == j))) for j in range(2, 6)]
                            for k in limits["levels"]}
        result["limit_seconds"] = float(limits["seconds"])
    result["controls"] = controls(r)
    result["surrogate"] = imitation(r, pairs.targets)
    result["selection_gain"] = selection_gain(pairs, errors)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    report()
