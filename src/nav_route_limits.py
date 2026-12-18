"""Exact reachability of globally shortest routes through nested proposal sets on selection tasks."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nav_pre_rl import _WORLD, _init_worker
from nav_route_audit import OUT
from nav_sets import load_development_set, nav_root

LEVELS = (2, 3, 4, 10, 20, 50, 100)  # 100 is a sentinel for unrestricted links


def proposal_costs(size, bilge, tfidf):
    """Smallest set containing each link in N4 order. Duplicate proposals are never backfilled."""
    costs = np.full(size, 50, dtype=int)
    costs[:20] = 20
    costs[:10] = 10
    costs[tfidf] = 4
    costs[:2] = 3
    costs[0] = costs[bilge] = 2
    return costs


def route_limit(start, target, distances, proposals):
    """Minimize the largest edge cost over strictly descending paths, preserving the full visited prefix."""
    def visit(path, bound):
        node = path[-1]
        if distances[node] == 1:
            return 2  # Automatic target click
        links, costs = proposals(path, target)
        down = np.flatnonzero((distances[links] == distances[node] - 1) & (costs < bound))
        for index in down[np.argsort(costs[down], kind="stable")]:
            cost = int(costs[index])
            if cost >= bound:
                break
            bound = min(bound, max(cost, visit((*path, int(links[index])), bound)))
        return bound

    return visit((int(start),), LEVELS[-1])


def init_limits():
    import lightgbm as lgb

    from features import FeatureBuilder
    from nav_rankers import RankerInformation, ranker_dir

    _init_worker("rankers_v1")
    texts = {"tfidf": _WORLD["ranking"].builder.texts["tfidf"]}
    model = lgb.Booster(model_file=str(ranker_dir() / "A_lambdarank.txt"))
    _WORLD["tfidf"] = RankerInformation(FeatureBuilder(_WORLD["graph"], texts), model, "lambdarank")
    _WORLD["pairs"] = load_development_set("selection")


def proposals(path, target):
    current, step = path[-1], len(path) - 1
    links = _WORLD["graph"].neighbors(current)
    links = links[~np.isin(links, path)]
    if not links.size:
        return links, np.empty(0, dtype=int)
    scores = _WORLD["ranking"].title_scores(links, target, current, step)
    nodes = links[np.argsort(-scores, kind="stable")[:50]]
    b = np.argmax(_WORLD["bilge"].title_scores(nodes[:10], target, current, step))
    t = np.argmax(_WORLD["tfidf"].title_scores(nodes[:10], target, current, step))
    return nodes, proposal_costs(len(nodes), b, t)


def solve(group):
    pairs = _WORLD["pairs"]
    target = int(pairs.targets[group[0]])
    dist = _WORLD["graph"].distances_to(target)
    if not np.array_equal(dist[pairs.starts[group]], pairs.distances[group]):
        raise ValueError("Unexpected start distances")
    return [(i, route_limit(pairs.starts[i], target, dist, proposals)) for i in group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    pairs = load_development_set("selection")
    groups = [np.flatnonzero(pairs.targets == t).tolist() for t in np.unique(pairs.targets)]
    out = nav_root() / OUT
    out.mkdir(exist_ok=True)
    path = out / "limits.npz"
    if path.exists():
        raise FileExistsError(path)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_limits) as pool:
        rows = []
        for i, chunk in enumerate(pool.map(solve, groups), 1):
            rows.extend(chunk)
            if i % 100 == 0:
                print(f"Checked {i} targets in {time.monotonic() - start:.1f} seconds", flush=True)
    game, limit = np.asarray(sorted(rows)).T
    if not np.array_equal(game, np.arange(len(pairs.starts))):
        raise ValueError("Missing selection games")
    np.savez_compressed(path, limit=limit, levels=LEVELS, seconds=time.monotonic() - start)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
