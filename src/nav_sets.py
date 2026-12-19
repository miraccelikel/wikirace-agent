"""The navigation research's selection, confirmation and test sets (docs/2-navigasyon-v1/navigasyon-protokolu.md,
section 5).

Each set has 800 targets x 4 main strata (2, 3, 4, 5+) x 1 pair, drawn by nav_pairs.stratified_draw:

- selection: validation half A (generator [seed, 30]), without the pilot's targets;
- confirmation: validation half B ([seed, 31]);
- test: test targets ([seed, 32]).

No set shares a directed pair with any earlier pair file (Phase 5 sets, the pilot), and no set uses a pilot
target. The sets are drawn once and saved with their fingerprints and a manifest; drawing plays no game.
Training targets never enter (checked against the split).

Protocol v2 (approved 16 December 2026): selection and confirmation stay as drawn in sets_v1; the sets_v1 test set
is archived unused, and the final test is a new 3,000-target set (sets_v2) drawn with its own registered
generator stream, excluding every earlier directed pair including all of sets_v1. Development code loads sets only
through load_development_set, which refuses the protected sets.

    python -m nav_sets v1        # historical; refuses to run again
    python -m nav_sets test-v2   # protocol v2: the new 3,000-target test set (sets_v2), drawn once
    python -m nav_sets audit     # nav/active_sets.json: active sources, SHA-256, aggregate integrity
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from nav_metrics import MAIN_STRATA, manifest, stratum, write_json
from nav_pairs import StratifiedPairs, duplicate_count, fingerprint, overlap, save_fingerprint, stratified_draw
from nav_pilot import validation_halves
from pairs import Pairs

VERSION = "sets_v1"
N_TARGETS = 800
GENERATORS = {"selection": 30, "confirmation": 31, "test": 32}


def load_pairs(path: Path) -> Pairs:
    with np.load(path) as data:
        return Pairs(data["starts"], data["targets"], data["distances"])


def save_set(path: Path, drawn: StratifiedPairs) -> None:
    p = drawn.pairs
    np.savez(path, starts=p.starts, targets=p.targets, distances=p.distances, strata=drawn.strata)


def draw_sets(graph, splits: dict[str, np.ndarray], earlier: list[Pairs], pilot_targets: set[int], seed: int = 0,
              n_targets: int = N_TARGETS) -> dict[str, StratifiedPairs]:
    """The three sets; each excludes every earlier pair and the pairs of the sets drawn before it."""
    half_a, half_b = validation_halves(splits, seed)
    pools = {"selection": half_a, "confirmation": half_b, "test": splits["test"]}
    used = set()
    for p in earlier:
        used.update(zip(p.starts.tolist(), p.targets.tolist(), strict=True))
    out = {}
    for name, pool in pools.items():
        drawn = stratified_draw(graph, graph.largest_scc(), pool, n_targets, dict.fromkeys(MAIN_STRATA, 1),
                                np.random.default_rng([seed, GENERATORS[name]]), exclude_pairs=used,
                                exclude_targets=pilot_targets)
        used.update(zip(drawn.pairs.starts.tolist(), drawn.pairs.targets.tolist(), strict=True))
        out[name] = drawn
    train = set(splits["train"].tolist())
    for name, drawn in out.items():
        if train & set(drawn.pairs.targets.tolist()):
            raise ValueError(f"{name}: training targets in an evaluation set")
    return out


# --- Protocol v2: the new final test set (3,000 targets) and the active-set manifest ---------------------------
TEST_V2 = {"version": "sets_v2", "generator": 33, "targets": 3000, "min_eligible": 3300, "per_stratum": 1}
ACTIVE = {"selection": ("sets_v1", "selection.npz"), "confirmation": ("sets_v1", "confirmation.npz"),
          "test": ("sets_v2", "test.npz")}
ARCHIVED = {"sets_v1_test": ("sets_v1", "test.npz")}
PROTECTED = ("confirmation", "test")


def nav_root() -> Path:
    import datasets

    return datasets.model_dir("trwiki").parent / "nav"


def load_development_set(name: str = "selection", root: Path | None = None) -> Pairs:
    """The only loader for development code. The confirmation and test sets (and the archived test) are refused:
    they are opened only by the integrity audit and, later, by the protocol's one-off evaluations."""
    if name not in ACTIVE or name in PROTECTED:
        raise PermissionError(f"{name}: not a development set (protected or unknown)")
    version, file = ACTIVE[name]
    return load_pairs((root or nav_root()) / version / file)


def eligible_after_exclusion(graph, target_pool: np.ndarray, start_pool: np.ndarray,
                             exclude_pairs: set[tuple[int, int]], per_stratum: int = 1) -> np.ndarray:
    """Targets with >= per_stratum starts in every main stratum once the excluded directed pairs are removed."""
    start_ok = np.zeros(graph.n_nodes, dtype=bool)
    start_ok[np.asarray(start_pool)] = True
    by_target: dict[int, set[int]] = {}
    for u, t in exclude_pairs:
        by_target.setdefault(t, set()).add(u)
    keep = []
    for target in np.asarray(target_pool).tolist():
        dist = graph.distances_to(target)
        labels = stratum(np.maximum(dist, 1))
        usable = start_ok & (dist > 0)
        banned = by_target.get(target, set())
        ok = True
        for s in MAIN_STRATA:
            pool = np.flatnonzero(usable & (labels == s))
            if pool.size - len(banned.intersection(pool.tolist())) < per_stratum:
                ok = False
                break
        if ok:
            keep.append(target)
    return np.array(keep, dtype=np.int64)


def draw_test_v2(graph, test_targets: np.ndarray, exclude_pairs: set[tuple[int, int]], seed: int,
                 n_targets: int = TEST_V2["targets"], min_eligible: int = TEST_V2["min_eligible"],
                 eligible: np.ndarray | None = None) -> tuple[StratifiedPairs, dict]:
    """The new test set: n_targets test targets x 4 main strata x 1 pair, no excluded or repeated directed pair.

    Earlier test targets may be reused with new starts. Stops (ValueError) without drawing when fewer than
    min_eligible targets are eligible; no other seed is tried."""
    if eligible is None:
        eligible = eligible_after_exclusion(graph, test_targets, graph.largest_scc(), exclude_pairs)
    check = {"test_targets": int(len(test_targets)), "eligible": int(len(eligible)), "required": min_eligible}
    if len(eligible) < min_eligible:
        raise ValueError(f"Only {len(eligible)} eligible test targets (< {min_eligible}); nothing drawn")
    drawn = stratified_draw(graph, graph.largest_scc(), test_targets, n_targets,
                            dict.fromkeys(MAIN_STRATA, TEST_V2["per_stratum"]),
                            np.random.default_rng([seed, TEST_V2["generator"]]), exclude_pairs=exclude_pairs)
    return drawn, check


def integrity(pairs: Pairs, strata_labels: np.ndarray, splits: dict[str, np.ndarray], allowed_split: str) -> dict:
    """Aggregate checks only: unique directed pairs, one pair per target and main stratum, target split."""
    from nav_pairs import duplicate_count

    out = duplicate_count(pairs)
    _, per_target = np.unique(pairs.targets, return_counts=True)
    balanced = all(
        sorted(strata_labels[pairs.targets == t].tolist()) == sorted(MAIN_STRATA)
        for t in np.unique(pairs.targets).tolist())
    targets = set(pairs.targets.tolist())
    out.update({"pairs_per_target": sorted(set(per_target.tolist())), "one_pair_per_stratum": bool(balanced),
                "targets_in_split": bool(targets <= set(splits[allowed_split].tolist())),
                "targets_in_train": len(targets & set(splits["train"].tolist())),
                "strata_d_ok": bool(np.all(stratum(pairs.distances) == strata_labels))})
    return out


def _all_pairs(files: list[Path]) -> set[tuple[int, int]]:
    out = set()
    for f in files:
        p = load_pairs(f)
        out.update(zip(p.starts.tolist(), p.targets.tolist(), strict=True))
    return out


def _load_with_strata(path: Path) -> tuple[Pairs, np.ndarray]:
    with np.load(path) as data:
        return Pairs(data["starts"], data["targets"], data["distances"]), data["strata"]


def run_test_v2(seed: int = 0) -> None:
    import training
    from nav_metrics import sha256

    started = time.perf_counter()
    root = nav_root()
    out = root / TEST_V2["version"]
    if out.exists():
        raise SystemExit(f"{out} already exists: the new test set is drawn once")
    v1 = root / VERSION
    v1_hashes = {f.name: sha256(f) for f in sorted(v1.glob("*.npz"))}
    graph, _articles, _info, meta, splits = training.load_trained("trwiki")
    import datasets

    earlier_files = sorted((datasets.model_dir("trwiki") / "rl" / "pairs").glob("*.npz"))
    earlier_files += [root / "pilot_v1" / "pairs.npz"] + [v1 / f for f in sorted(v1_hashes)]
    # Registration before the draw: generator stream, data identity, exclusions
    out.mkdir(parents=True)
    write_json(out / "registration.json", {
        "version": TEST_V2["version"], "generator": [seed, TEST_V2["generator"]], "parameters": TEST_V2,
        "split_seed": meta["seed"], "excluded_pair_files": {f.name if f.parent.name != VERSION
                                                            else f"{VERSION}/{f.name}": sha256(f)
                                                            for f in earlier_files},
        "registered_before_draw": True})
    exclude = _all_pairs(earlier_files)
    t0 = time.perf_counter()
    eligible = eligible_after_exclusion(graph, splits["test"], graph.largest_scc(), exclude)
    print(f"Eligible test targets after exclusion: {len(eligible)} of {len(splits['test'])} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)
    try:
        drawn, check = draw_test_v2(graph, splits["test"], exclude, seed, eligible=eligible)
    except ValueError as error:
        write_json(out / "eligibility_failed.json", {"eligible": int(len(eligible)), "error": str(error)})
        raise SystemExit(str(error)) from error
    save_set(out / "test.npz", drawn)
    save_fingerprint(out / "test_fingerprint.json", drawn.pairs)
    if {f.name: sha256(f) for f in sorted(v1.glob("*.npz"))} != v1_hashes:
        raise SystemExit("sets_v1 changed during the draw")
    write_json(out / "report.json", {"eligibility": check, **drawn.report})
    write_json(out / "manifest.json", manifest({"test": out / "test.npz"}, {"seed": seed, **TEST_V2}, started))
    print(f"test: {duplicate_count(drawn.pairs)}; tried {drawn.report['tried']}, rejected {drawn.report['rejected']}")


def run_audit() -> None:
    """Writes nav/active_sets.json: source versions, SHA-256 and aggregate integrity of the active sets."""
    import datasets
    import training
    from nav_metrics import sha256

    started = time.perf_counter()
    root = nav_root()
    _graph, _articles, _info, _meta, splits = training.load_trained("trwiki")
    from nav_pilot import validation_halves

    half_a, half_b = validation_halves(splits, _meta["seed"])
    split_of = {"selection": "half_a", "confirmation": "half_b", "test": "test"}
    pools = {"half_a": half_a, "half_b": half_b, "test": splits["test"], "train": splits["train"]}
    earlier_files = sorted((datasets.model_dir("trwiki") / "rl" / "pairs").glob("*.npz")) + [
        root / "pilot_v1" / "pairs.npz"]
    earlier = {f.name: fingerprint(load_pairs(f)) for f in earlier_files}
    report: dict = {"active": {}, "archived": {}}
    loaded = {}
    for name, (version, file) in {**ACTIVE, **ARCHIVED}.items():
        path = root / version / file
        pairs, labels = _load_with_strata(path)
        loaded[name] = pairs
        entry = {"file": f"{version}/{file}", "sha256": sha256(path)}
        if name in ACTIVE:
            entry.update(integrity(pairs, labels, pools, split_of[name]))
            fp = fingerprint(pairs)
            entry["overlap_with_earlier"] = {k: overlap(fp, v) for k, v in earlier.items()}
        report["active" if name in ACTIVE else "archived"][name] = entry
    names = list(loaded)
    report["overlap_between"] = {f"{a}-{b}": overlap(fingerprint(loaded[a]), fingerprint(loaded[b]))
                                 for i, a in enumerate(names) for b in names[i + 1:]}
    write_json(root / "active_sets.json", {**report, "seconds": round(time.perf_counter() - started, 1)})
    print(json.dumps({k: {n: {kk: vv for kk, vv in e.items() if kk not in ("overlap_with_earlier",)}
                          for n, e in v.items()} if k != "overlap_between" else v for k, v in report.items()},
                     indent=1))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Navigation sets: v1 draw (historical), new test, audit")
    parser.add_argument("stage", choices=["v1", "test-v2", "audit"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.stage == "test-v2":
        run_test_v2(args.seed)
    elif args.stage == "audit":
        run_audit()
    else:
        main_v1(args.seed)


def main_v1(seed: int = 0) -> None:
    """The historical draw of sets_v1 (refuses to run again because the folder exists)."""
    import datasets
    import training

    args = argparse.Namespace(seed=seed)
    started = time.perf_counter()
    graph, _articles, _info, _meta, splits = training.load_trained("trwiki")
    model_dir = datasets.model_dir("trwiki")
    out = model_dir.parent / "nav" / VERSION
    if out.exists():
        raise SystemExit(f"{out} already exists: the sets are drawn once")
    pilot_dir = model_dir.parent / "nav" / "pilot_v1"
    earlier_files = sorted((model_dir / "rl" / "pairs").glob("*.npz")) + [pilot_dir / "pairs.npz"]
    earlier = [load_pairs(f) for f in earlier_files]
    pilot_targets = set(load_pairs(pilot_dir / "pairs.npz").targets.tolist())
    sets = draw_sets(graph, splits, earlier, pilot_targets, args.seed)

    out.mkdir(parents=True)
    report = {"earlier_files": [f.name for f in earlier_files]}
    for name, drawn in sets.items():
        save_set(out / f"{name}.npz", drawn)
        save_fingerprint(out / f"{name}_fingerprint.json", drawn.pairs)
        fp = fingerprint(drawn.pairs)
        report[name] = {**duplicate_count(drawn.pairs), **drawn.report,
                        "overlap_with_earlier": {f.name: overlap(fp, fingerprint(p))
                                                 for f, p in zip(earlier_files, earlier, strict=True)}}
        print(f"{name}: {duplicate_count(drawn.pairs)}; tried {drawn.report['tried']}, "
              f"rejected {drawn.report['rejected']}")
    names = list(sets)
    report["overlap_between_sets"] = {f"{a}-{b}": overlap(fingerprint(sets[a].pairs), fingerprint(sets[b].pairs))
                                      for i, a in enumerate(names) for b in names[i + 1:]}
    print(f"Overlap between sets: {report['overlap_between_sets']}")
    write_json(out / "report.json", report)
    files = {name: out / f"{name}.npz" for name in sets}
    write_json(out / "manifest.json", manifest(files, {**vars(args), "version": VERSION, "targets": N_TARGETS,
                                                       "generators": GENERATORS}, started))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
