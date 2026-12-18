"""Selection-only analysis of frozen PPO-Full decisions. No policy training or protected inputs."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from nav_env import K
from nav_pre_rl import _WORLD, _init_worker
from nav_sets import load_development_set, nav_root

FIELDS = ("seed", "game", "clicks", "remaining", "agree", "a0_ok", "a1_ok", "pool_ok",
          "action", "on_path", "first_error", "n4_best_rank", "gap", "estimate", "a1_rank")
SEEDS = range(3)
OUT = "route_audit_v1"


def originals():
    pairs = load_development_set("selection")
    if len(pairs.starts) != 3200 or len(np.unique(pairs.targets)) != 800:
        raise ValueError("Unexpected selection set")
    for seed in SEEDS:
        file = nav_root() / "ppo_pilot_v1" / "selection" / f"seed{seed}_full.npz"
        with np.load(file) as data:
            for name in ("starts", "targets", "distances"):
                if not np.array_equal(data[name], getattr(pairs, name)):
                    raise ValueError(f"Selection mismatch: {name}")
            g, dec = data["games"], data["decisions"]
            if not np.array_equal(g[:, 0], np.arange(len(g))) or not np.all(dec[:, 3] == 1):
                raise ValueError("Expected ordered PPO-Full records")
            yield pairs, g, dec


def shuffled(values, size, rng):
    """Shuffle whole observation rows via their deterministic actions. Refill only on exhaustion."""
    if not len(values):
        raise ValueError("Empty donor bank")
    return np.concatenate([rng.permutation(values) for _ in range((size + len(values) - 1) // len(values))])[:size]


def matched_actions(action, first, seed):
    """Fixed-state controls per seed. Agreements must already have been removed."""
    rng = np.random.default_rng([1701, seed])
    random = rng.random(len(action)) < action.mean()
    permuted = np.empty_like(action)
    for subset in (first, ~first):
        if np.any(subset):
            permuted[subset] = shuffled(action[subset], int(subset.sum()), rng)
    return random, permuted


def init():
    _init_worker("rankers_v1")
    _WORLD["runs"] = []
    for pairs, g, dec in originals():
        _WORLD["pairs"] = pairs
        by_game = [[] for _ in g]
        for row in dec:
            by_game[int(row[0])].append(row)
        _WORLD["runs"].append((g, by_game))


def choice_error(pool, good0, good1, action):
    """0 = progress, 1 = outside top ten, 2 = outside both proposals, 3 = policy error."""
    if (good0, good1)[action]:
        return 0
    if good0 or good1:
        return 3
    return 2 if pool else 1


def replay(group):
    graph, pairs = _WORLD["graph"], _WORLD["pairs"]
    target = int(pairs.targets[group[0]])
    dist = graph.distances_to(target)
    rows = []
    cache = {}
    for game in group:
        start = int(pairs.starts[game])
        if dist[start] != pairs.distances[game] or pairs.targets[game] != target:
            raise ValueError("Target or distance mismatch")
        for seed, (games, by_game) in enumerate(_WORLD["runs"]):
            decisions = iter(by_game[game])
            path = [start]
            first = True
            calls = 0
            while len(path) <= 100:
                cur, step = path[-1], len(path) - 1
                if dist[cur] == 1:
                    path.append(target)
                    break
                key = tuple(path)
                if key not in cache:
                    links = graph.neighbors(cur)
                    links = links[~np.isin(links, path)]
                    if not links.size:
                        raise ValueError("Unexpected dead end")
                    scores = _WORLD["ranking"].title_scores(links, target, cur, step)
                    order = np.argsort(-scores, kind="stable")
                    nodes = links[order]
                    candidates = nodes[:K]
                    a1 = int(np.argmax(_WORLD["bilge"].title_scores(candidates, target, cur, step)))
                    ok = dist[nodes] == dist[cur] - 1
                    rank = int(np.argmax(ok)) + 1 if np.any(ok) else 0
                    gap = float(scores[order[0]] - scores[order[a1]])
                    cache[key] = candidates, a1, ok[0], ok[a1], rank, gap
                nodes, a1, good0, good1, rank, gap = cache[key]
                action, estimate = 0, np.nan
                if a1:
                    rec = next(decisions)
                    calls += 1
                    if rec[1] != step or rec[6] != a1 or abs(rec[5] - gap) > 1e-9:
                        raise ValueError(f"Replay mismatch: {game}, {seed}, {step}")
                    action, estimate = int(rec[2]), rec[4]
                pool = 0 < rank <= K
                error = choice_error(pool, good0, good1, action) if first else 0
                rows.append((seed, game, step, dist[cur], not a1, good0, good1, pool, action, first,
                             error, rank, gap, estimate, a1))
                first = first and not error
                path.append(int(nodes[a1 if action else 0]))
            won = path[-1] == target
            if (next(decisions, None) is not None or calls != games[game, 5] or won != games[game, 1]
                    or len(path) - 1 != games[game, 3] or first != (won and len(path) - 1 == dist[start])):
                raise ValueError(f"Outcome mismatch: {game}, {seed}")
    return np.asarray(rows, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    pairs = load_development_set("selection")
    out = nav_root() / OUT
    out.mkdir(exist_ok=True)
    file = out / "replay.npz"
    if file.exists():
        raise FileExistsError(file)
    groups = [np.flatnonzero(pairs.targets == t).tolist() for t in np.unique(pairs.targets)]
    start = time.monotonic()

    def seconds():
        return round(time.monotonic() - start)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        chunks = []
        for i, chunk in enumerate(pool.map(replay, groups), 1):
            chunks.append(chunk)
            if i % 50 == 0:
                print(f"Replayed {i} targets in {seconds()} seconds", flush=True)
    np.savez_compressed(file, records=np.concatenate(chunks), columns=FIELDS, seconds=seconds())
    print(f"Saved {file}")


if __name__ == "__main__":
    main()
