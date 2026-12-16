"""The navigation research's selection, confirmation and test sets (docs/navigasyon-protokolu.md, section 5).

Each set has 800 targets x 4 main strata (2, 3, 4, 5+) x 1 pair, drawn by nav_pairs.stratified_draw:

- selection: validation half A (generator [seed, 30]), without the pilot's targets;
- confirmation: validation half B ([seed, 31]);
- test: test targets ([seed, 32]).

No set shares a directed pair with any earlier pair file (Phase 5 sets, the pilot), and no set uses a pilot
target. The sets are drawn once and saved with their fingerprints and a manifest; drawing plays no game.
Training targets never enter (checked against the split).

    python -m nav_sets
"""
import argparse
import time
from pathlib import Path

import numpy as np

from nav_metrics import MAIN_STRATA, manifest, write_json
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


def main(argv: list[str] | None = None) -> None:
    import datasets
    import training

    parser = argparse.ArgumentParser(description="Draw and lock the navigation selection, confirmation and test sets")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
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
