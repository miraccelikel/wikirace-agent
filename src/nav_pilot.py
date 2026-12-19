"""Limited pilot for the sample-size analysis of the navigation research (draft protocol,
docs/2-navigasyon-v1/navigasyon-protokolu.md).

Proxy agents (no RL, no training) play stratified pairs on validation half A targets, the targets the second and
third rounds already used for selection; the pairs themselves are new (earlier validation pairs are excluded). The
pilot is a development set: its pairs and targets are recorded so that later locked sets can exclude them.

    python -m nav_pilot --targets 120 --per-cell 2 --workers 4

Writes into the versioned folder nav/pilot_v1 of the trwiki interim data: the pairs, their fingerprint, every
agent's per-game records, the eligible-target counts per split, the summaries, the power table and a manifest
(SHA-256 of the model and data files at run time, parameters, versions, command, duration).
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nav_game import DistanceOracle, backtrack_rule, first_candidate, play
from nav_metrics import (
    MAIN_STRATA,
    NavRecords,
    by_stratum,
    manifest,
    spl,
    stratum,
    summary,
    target_bootstrap,
    write_json,
)
from nav_pairs import duplicate_count, save_fingerprint, stratified_draw
from nav_power import components, required_targets, simulate_power
from pairs import Pairs

VERSION = "pilot_v1"
# name -> (ranking, policy, mode, candidate limit)
AGENTS = {
    "lgbm_g1": ("lgbm", "greedy", "g1", 10),
    "lgbm_g2a": ("lgbm", "greedy", "g2a", 10),
    "lgbm_g2b": ("lgbm", "backtrack", "g2b", 10),
    "tfidf_g2a": ("tfidf", "greedy", "g2a", 10),
    "oracle10_g1": ("lgbm", "oracle", "g1", 10),  # true distances within the LightGBM top 10
    "oracle10_g2a": ("lgbm", "oracle", "g2a", 10),
}
# (comparison, reference) proxy pairs whose per-game SPL differences feed the power simulation
PROXIES = {"ranker": ("lgbm_g2a", "tfidf_g2a"), "back_rule": ("lgbm_g2b", "lgbm_g2a"),
           "back_moves": ("lgbm_g2a", "lgbm_g1")}
EFFECTS = (0.02, 0.03, 0.05)


class NoRanking:
    """Equal scores: the oracle reads true distances itself, the order of the links does not matter."""

    def title_scores(self, candidates, target, current=-1, step=0):
        return np.zeros(len(candidates))


def validation_halves(splits: dict[str, np.ndarray], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The validation targets split in halves A and B exactly as rl_evaluation.validation_halves (generator
    [seed, 8]); repeated here so that the pilot does not need the rl extra."""
    targets = np.random.default_rng([seed, 8]).permutation(splits["validation"])
    half = len(targets) // 2
    return np.sort(targets[:half]), np.sort(targets[half:])


def make_policy(kind: str, graph):
    if kind == "greedy":
        return first_candidate
    if kind == "backtrack":
        return backtrack_rule()
    if kind == "oracle":
        return DistanceOracle(graph)
    raise ValueError(f"Unknown policy: {kind}")


# --- Eligible targets -------------------------------------------------------------------------------------------
def eligible_targets(graph, targets: np.ndarray, start_pool: np.ndarray, per_cell: int) -> dict[str, int]:
    """How many targets have >= per_cell starts in every main stratum, and in each stratum separately."""
    start_ok = np.zeros(graph.n_nodes, dtype=bool)
    start_ok[np.asarray(start_pool)] = True
    counts = {"targets": len(targets), "all_main": 0, **{f"stratum_{s}": 0 for s in MAIN_STRATA}}
    for target in np.asarray(targets).tolist():
        dist = graph.distances_to(target)
        labels = stratum(np.maximum(dist, 1))
        usable = start_ok & (dist > 0)
        ok = [int(np.count_nonzero(usable & (labels == s))) >= per_cell for s in MAIN_STRATA]
        for s, flag in zip(MAIN_STRATA, ok, strict=True):
            counts[f"stratum_{s}"] += flag
        counts["all_main"] += all(ok)
    return counts


# --- Playing (worker processes load the trained models once) ---------------------------------------------------
_WORLD: dict = {}


def _init_worker() -> None:
    import datasets
    import training

    graph, articles, information, _meta, _splits = training.load_trained("trwiki")
    _WORLD.update(graph=graph, rankings={"lgbm": information, "tfidf": datasets.load_information(
        "trwiki", "tfidf", articles), "none": NoRanking()})


def _play_chunk(task: tuple) -> list:
    name, starts, targets, max_clicks = task
    ranking_name, kind, mode, k = AGENTS[name]
    graph = _WORLD["graph"]
    policy = make_policy(kind, graph)
    return [play(graph, _WORLD["rankings"][ranking_name], policy, s, t, mode, max_clicks, k)
            for s, t in zip(starts, targets, strict=True)]


def play_all(pairs: Pairs, names: list[str], workers: int, max_clicks: int = 100, chunk: int = 40,
             log=print) -> dict[str, list]:
    """Every agent on every pair, pairs grouped by target (one BFS per target for the oracles)."""
    order = np.argsort(pairs.targets, kind="stable")
    starts, targets = pairs.starts[order].tolist(), pairs.targets[order].tolist()
    out = {}
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        for name in names:
            began = time.perf_counter()
            tasks = [(name, starts[i:i + chunk], targets[i:i + chunk], max_clicks)
                     for i in range(0, len(starts), chunk)]
            played = [r for part in pool.map(_play_chunk, tasks) for r in part]
            results = [None] * len(played)
            for i, r in zip(order.tolist(), played, strict=True):
                results[i] = r
            out[name] = results
            log(f"  {name}: {len(results)} games, {time.perf_counter() - began:.0f} s")
    return out


# --- Power -------------------------------------------------------------------------------------------------------
def power_table(records: dict[str, NavRecords], log=print) -> dict:
    """Variance components of every proxy pair and the targets needed for 80% power (games per cell 1 and 2)."""
    table = {}
    for proxy, (a, b) in PROXIES.items():
        ra, rb = records[a], records[b]
        diff = spl(ra.reached, ra.d, ra.clicks) - spl(rb.reached, rb.d, rb.clicks)
        vc = components(diff, ra.d, ra.target)
        boot = target_bootstrap(diff, ra.d, ra.target, n_boot=1000)
        entry = {"pilot_effects": boot, "within_variance": vc.within.tolist(),
                 "between_variance": vc.between.tolist(), "pilot_targets": len(vc.cells), "required": {}}
        for size in EFFECTS:
            for name, effects in (("overall", np.full(4, size)), ("far", np.array([0, 0, size, size])),
                                  ("interaction", np.array([0, 0, size, size]))):
                for m in (1, 2):
                    key = f"{name}_{size:g}_m{m}"
                    entry["required"][key] = required_targets(vc, effects, m, name, n_sims=500)
            entry[f"power_at_pilot_size_{size:g}"] = simulate_power(vc, np.full(4, size), len(vc.cells), 1, 500)
        table[proxy] = entry
        log(f"  {proxy} ({a} - {b}): pilot overall {boot['overall'][0]:+.3f} "
            f"[{boot['overall'][1]:+.3f}, {boot['overall'][2]:+.3f}]; within {np.round(vc.within, 3).tolist()} "
            f"between {np.round(vc.between, 4).tolist()}")
    return table


def main(argv: list[str] | None = None) -> None:
    import datasets
    import training
    from data.trwiki_graph import SUBGRAPH_PATH
    from data.trwiki_texts import INTRO_TFIDF_PATH, TITLE_TFIDF_PATH

    parser = argparse.ArgumentParser(description="Navigation pilot for the sample-size analysis (proxy agents)")
    parser.add_argument("--targets", type=int, default=120)
    parser.add_argument("--per-cell", type=int, default=2, help="pairs per target and main stratum (>= 2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-clicks", type=int, default=100)
    parser.add_argument("--agents", default=",".join(AGENTS))
    parser.add_argument("--skip-eligibility", action="store_true")
    parser.add_argument("--version", default=VERSION, help="output folder under nav/ (a timing run uses its own)")
    args = parser.parse_args(argv)
    started = time.perf_counter()

    graph, _articles, _info, meta, splits = training.load_trained("trwiki")
    model_dir = datasets.model_dir("trwiki")
    out = model_dir.parent / "nav" / args.version
    out.mkdir(parents=True, exist_ok=True)
    start_pool = graph.largest_scc()
    half_a, half_b = validation_halves(splits, args.seed)

    if not args.skip_eligibility:
        print("Eligible targets (at least m starts in every main stratum):")
        eligibility = {}
        for name, targets in (("validation_A", half_a), ("validation_B", half_b), ("test", splits["test"])):
            eligibility[name] = {m: eligible_targets(graph, targets, start_pool, m) for m in (1, args.per_cell)}
            print(f"  {name}: {eligibility[name]}")
        write_json(out / "eligibility.json", eligibility)

    # Earlier validation pairs are excluded (pairs only; the targets of half A are reused on purpose)
    pairs_dir = model_dir / "rl" / "pairs"
    used = set()
    for file in ("validation_s0_2000_d3.npz", "round2_selection_s0_2000_d3.npz"):
        with np.load(pairs_dir / file) as p:
            used.update(zip(p["starts"].tolist(), p["targets"].tolist(), strict=True))
    per = dict.fromkeys(MAIN_STRATA, args.per_cell)
    drawn = stratified_draw(graph, start_pool, half_a, args.targets, per, np.random.default_rng([args.seed, 20]),
                            exclude_pairs=used)
    pairs = drawn.pairs
    np.savez(out / "pairs.npz", starts=pairs.starts, targets=pairs.targets, distances=pairs.distances,
             strata=drawn.strata)
    save_fingerprint(out / "pairs_fingerprint.json", pairs)
    print(f"Pilot pairs: {duplicate_count(pairs)}; {drawn.report}")

    names = args.agents.split(",")
    results = play_all(pairs, names, args.workers, args.max_clicks)
    records = {}
    for name, res in results.items():
        records[name] = NavRecords.from_results(res, pairs.distances, seed=args.seed)
        records[name].save(out / f"games_{name}.npz")
    summaries = {name: {"all": summary(r), "by_stratum": by_stratum(r)} for name, r in records.items()}
    write_json(out / "summaries.json", summaries)
    print(f"{'agent':14s} {'success':>7s} {'SPL':>6s} {'optimal':>8s} {'<= d+1':>6s} {'L/d med':>8s} {'backs':>6s}")
    for name, s in summaries.items():
        a = s["all"]
        print(f"{name:14s} {a['success']:7.3f} {a['spl']:6.3f} {a['optimal']:8.3f} {a['near_optimal']:6.3f} "
              f"{a['ratio_median']:8.2f} {a['backs']:6.2f}")

    power = power_table(records) if all(n in records for pair in PROXIES.values() for n in pair) else {}
    write_json(out / "power.json", power)
    files = {"subgraph": SUBGRAPH_PATH, "title_model": model_dir / "title.txt", "intro_model": model_dir / "intro.txt",
             "model_meta": model_dir / "meta.json", "title_tfidf": TITLE_TFIDF_PATH, "intro_tfidf": INTRO_TFIDF_PATH,
             "pilot_pairs": out / "pairs.npz"}
    write_json(out / "manifest.json", manifest(files, {**vars(args), "agents": AGENTS,
                                                        "proxies": PROXIES, "split_seed": meta["seed"]}, started))
    print(f"Saved: {out} ({time.perf_counter() - started:.0f} s)")


if __name__ == "__main__":
    main()
