"""Last-approach error analysis on the selection set (P2, session 11). Diagnostics only: no training, no GPU.

Stage "paths" rebuilds the node ids of the saved route_audit_v1 decisions of the three frozen PPO-Full seeds. Each
step re-ranks the current links with N4 and follows the recorded action and Bilge proposal index, so the rebuilt
route must reproduce every saved row (clicks, remaining distance, proposal correctness, best rank, action) and the
recorded game outcome. Lost games are rebuilt in full; won games only up to their first error, which is all the
analysis needs. At every distance-two state of a lost game with at least two clicks of budget left, all valid links
are stored. At every first error at distance two or three, the previous state's alternative optimal branches are
tested for a route that the two proposals (or the top ten) could complete.

Stage "report" joins those states with the session-10 text index (u -> v sources of the current page, t -> v links of
the target's intro) and writes the tables. In-degree and true distances are labels and diagnostics only.

    python -m nav_last_approach paths     # resumable, chunks of 100 targets
    python -m nav_last_approach report
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from nav_env import K
from nav_metrics import task_id
from nav_route_audit import FIELDS, originals
from nav_route_audit import OUT as AUDIT
from nav_sets import load_development_set, nav_root

BUDGET = 100
CHUNK_TARGETS = 100
COL = {name: i for i, name in enumerate(FIELDS)}
STATE_FIELDS = ("seed", "game", "clicks", "node", "next")
BRANCH_FIELDS = ("seed", "game", "clicks", "remaining", "error", "chosen_two", "chosen_ten",
                 "alt_proposal", "alt_proposal_two", "alt_ten", "alt_ten_two", "alt_any", "alt_any_two", "alt_any_ten")
WORLD: dict = {}


def out_dir() -> Path:
    return nav_root() / "v2_local" / "11"


# ---------------------------------------------------------------- pure helpers

def order_links(scores: np.ndarray, links: np.ndarray) -> np.ndarray:
    """Links in N4 order; ties keep the graph order (stable), as in the v1 replay."""
    return links[np.argsort(-scores, kind="stable")]


def completable(path: tuple, dist: np.ndarray, allowed, memo: dict) -> bool:
    """Is there a strictly descending route to the target where every click is an allowed candidate?

    allowed(path) -> candidate nodes of the last page of path (visited pages already removed). A page at distance one
    finishes the game automatically. The visited prefix is kept because it changes the candidates.
    """
    node = path[-1]
    if dist[node] <= 1:
        return True
    key = path
    if key in memo:
        return memo[key]
    result = False
    for v in allowed(path):
        if dist[v] == dist[node] - 1 and completable((*path, int(v)), dist, allowed, memo):
            result = True
            break
    memo[key] = result
    return result


def outcome_group(won: bool, clicks: int, shortest: int) -> str:
    """Short win (at most 10 extra clicks), long win (more than 10 extra) or loss; losses get no route length."""
    if not won:
        return "loss"
    return "short_win" if clicks - shortest <= 10 else "long_win"


def per_state(state: np.ndarray, correct: np.ndarray, value: np.ndarray) -> dict:
    """Pooled and state-weighted means of value for correct and wrong candidates.

    Rows are (state, unique candidate) pairs. Values may be NaN (missing); they are left out of means and counted.
    State-weighted means give each state one vote; the difference uses states that have both groups.
    """
    out = {}
    ok = ~np.isnan(value)
    for name, group in (("correct", correct), ("wrong", ~correct)):
        g = group & ok
        out[name] = {"pairs": int(group.sum()), "with_value": int(g.sum()),
                     "pooled": float(value[g].mean()) if g.any() else None}
    means = {}
    for name, group in (("correct", correct), ("wrong", ~correct)):
        g = group & ok
        s, idx = np.unique(state[g], return_inverse=True)
        means[name] = dict(zip(s.tolist(), (np.bincount(idx, weights=value[g]) / np.bincount(idx)).tolist(),
                               strict=True))
        out[name]["state_weighted"] = float(np.mean(list(means[name].values()))) if means[name] else None
        out[name]["states"] = len(means[name])
    both = sorted(set(means["correct"]) & set(means["wrong"]))
    diffs = [means["correct"][s] - means["wrong"][s] for s in both]
    out["difference_states"] = len(both)
    out["difference_state_weighted"] = float(np.mean(diffs)) if diffs else None
    return out


# ---------------------------------------------------------------- stage 1: paths

def init():
    from nav_pre_rl import _WORLD, _init_worker

    _init_worker("rankers_v1")
    WORLD.update(_WORLD)
    WORLD["runs"] = []
    for pairs, g, _dec in originals():
        WORLD["pairs"] = pairs
        WORLD["runs"].append(g)
    with np.load(nav_root() / AUDIT / "replay.npz") as f:
        rec = f["records"]
    key = rec[:, COL["seed"]].astype(np.int64) * 10_000 + rec[:, COL["game"]].astype(np.int64)
    order = np.argsort(key, kind="stable")
    rec, key = rec[order], key[order]
    bounds = np.searchsorted(key, np.arange(3 * 10_000 + 1, dtype=np.int64))
    WORLD["rows"] = rec, bounds


def saved_rows(seed: int, game: int) -> np.ndarray:
    rec, bounds = WORLD["rows"]
    k = seed * 10_000 + game
    return rec[bounds[k]:bounds[k + 1]]


def replay_target(group: list[int]):
    graph, pairs, ranking, bilge = WORLD["graph"], WORLD["pairs"], WORLD["ranking"], WORLD["bilge"]
    target = int(pairs.targets[group[0]])
    dist = graph.distances_to(target)
    cache: dict = {}

    def ranked(path: tuple):
        if path not in cache:
            cur = path[-1]
            links = graph.neighbors(cur)
            links = links[~np.isin(links, path)]
            if links.size:
                scores = ranking.title_scores(links, target, cur, len(path) - 1)
                nodes = order_links(scores, links)
                a1 = int(np.argmax(bilge.title_scores(nodes[:K], target, cur, len(path) - 1)))
            else:
                nodes, a1 = links, 0
            cache[path] = nodes, a1
        return cache[path]

    def two(path):
        nodes, a1 = ranked(path)
        return nodes[[0, a1]] if nodes.size else nodes

    def ten(path):
        return ranked(path)[0][:K]

    states, valid, branches, checks = [], [], [], []
    for game in group:
        start = int(pairs.starts[game])
        for seed, games in enumerate(WORLD["runs"]):
            rows = saved_rows(seed, game)
            won = bool(games[game, 1])
            path = (start,)
            for row in rows:
                step = len(path) - 1
                cur = path[-1]
                nodes, a1 = ranked(path)
                ok = dist[nodes] == dist[cur] - 1
                rank = int(np.argmax(ok)) + 1 if ok.any() else 0
                expect = (step, dist[cur], ok[0], ok[a1], 0 < rank <= K, rank, a1)
                got = tuple(row[COL[c]] for c in ("clicks", "remaining", "a0_ok", "a1_ok", "pool_ok",
                                                   "n4_best_rank", "a1_rank"))
                if not np.allclose(np.asarray(expect, dtype=float), np.asarray(got, dtype=float)):
                    raise ValueError(f"Rebuild mismatch: seed {seed}, game {game}, step {step}: {expect} vs {got}")
                nxt = int(nodes[a1 if row[COL["action"]] else 0])
                states.append((seed, game, step, cur, nxt))
                error = int(row[COL["first_error"]])
                if not won and dist[cur] == 2 and step <= BUDGET - 2:
                    valid.append((len(states) - 1, nodes, ok))
                if error and dist[cur] in (2, 3) and step >= 1:
                    branches.append(branch_test(seed, game, path, error, dist, ranked, two, ten))
                path = (*path, nxt)
                if won and error:
                    break  # won games are rebuilt only up to the first error
            clean = not rows[:, COL["first_error"]].any()
            # An error-free win ends on a page at distance one; the automatic target click is not a saved row
            if won and clean and (dist[path[-1]] != 1 or len(rows) + 1 != games[game, 3]):
                raise ValueError(f"Win mismatch: seed {seed}, game {game}")
            if not won and (len(rows) != BUDGET or games[game, 3] != BUDGET or target in path):
                raise ValueError(f"Loss mismatch: seed {seed}, game {game}")
            checks.append((seed, game, len(rows), int(won), task_id(start, target)))
    return target, states, valid, branches, checks


def branch_test(seed, game, path, error, dist, ranked, two, ten):
    """At a first error, could the previous click have chosen another optimal branch that stays completable?"""
    prev, chosen = path[:-1], path[-1]
    memo_two, memo_ten = {}, {}
    nodes, a1 = ranked(prev)
    proposals = {int(nodes[0]), int(nodes[a1])}
    top = set(nodes[:K].tolist())
    optimal = [int(v) for v in nodes if dist[v] == dist[prev[-1]] - 1 and v != chosen]

    def any_ok(cands, memo, allowed):
        return int(any(completable((*prev, v), dist, allowed, memo) for v in cands))

    alt_prop = [v for v in optimal if v in proposals]
    alt_ten = [v for v in optimal if v in top]
    return (seed, game, len(path) - 1, int(dist[chosen]), error,
            int(completable(path, dist, two, memo_two)), int(completable(path, dist, ten, memo_ten)),
            len(alt_prop), any_ok(alt_prop, memo_two, two), len(alt_ten), any_ok(alt_ten, memo_two, two),
            len(optimal), any_ok(optimal, memo_two, two), any_ok(optimal, memo_ten, ten))


def stage_paths() -> None:
    pairs = load_development_set("selection")
    targets = np.unique(pairs.targets)
    groups = [np.flatnonzero(pairs.targets == t).tolist() for t in targets]
    out = out_dir() / "paths"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir() / "manifest.json"
    code = {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("nav_route_audit.py"))}
    inputs = {"replay_sha256": sha256(nav_root() / AUDIT / "replay.npz"), "code_sha256": code}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else \
        {"inputs": inputs, "chunks": [], "seconds": []}
    if manifest["inputs"] != inputs:
        raise ValueError("Inputs or code changed since the completed chunks; refusing to mix versions")
    for entry in manifest["chunks"]:
        if sha256(out / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {entry['file']}")
    started = time.perf_counter()
    init()
    print(f"Loaded in {time.perf_counter() - started:.0f} s", flush=True)
    for c in range(len(manifest["chunks"]), (len(groups) + CHUNK_TARGETS - 1) // CHUNK_TARGETS):
        t0 = time.perf_counter()
        states, branches, checks, valid_state, valid_node, valid_ok, valid_rank, target_of = [], [], [], [], [], \
            [], [], []
        for group in groups[c * CHUNK_TARGETS:(c + 1) * CHUNK_TARGETS]:
            target, s, v, b, ch = replay_target(group)
            base = len(states)
            states += s
            branches += b
            checks += ch
            for index, nodes, ok in v:
                valid_state += [base + index] * len(nodes)
                valid_node += nodes.tolist()
                valid_ok += ok.tolist()
                valid_rank += list(range(1, len(nodes) + 1))
                target_of.append((base + index, target))
        name = f"paths_{c:02d}.npz"
        tmp = out / f"paths_{c:02d}.tmp.npz"
        np.savez_compressed(tmp, states=np.asarray(states, dtype=np.int64).reshape(-1, len(STATE_FIELDS)),
                            branches=np.asarray(branches, dtype=np.int64).reshape(-1, len(BRANCH_FIELDS)),
                            checks=np.asarray([c[:4] for c in checks], dtype=np.int64),
                            task_ids=np.asarray([c[4] for c in checks]),
                            valid=np.asarray([valid_state, valid_node, valid_ok, valid_rank], dtype=np.int64).T,
                            valid_target=np.asarray(target_of, dtype=np.int64).reshape(-1, 2))
        os.replace(tmp, out / name)
        manifest["chunks"].append({"file": name, "sha256": sha256(out / name), "targets": len(
            groups[c * CHUNK_TARGETS:(c + 1) * CHUNK_TARGETS])})
        manifest["seconds"].append(round(time.perf_counter() - t0, 1))
        write_json(manifest_path, manifest)
        print(f"Chunk {c}: {len(states)} states, {len(valid_state)} valid links, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
    print("All chunks done")


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- stage 2: report

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("paths", "report"))
    args = parser.parse_args(argv)
    if args.stage == "paths":
        stage_paths()
    else:
        from nav_last_approach_report import stage_report

        stage_report()


if __name__ == "__main__":
    main()
