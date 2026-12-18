"""R0 candidate pools H1-H6 on the recorded selection states (P3, session 12). Measurement only: no training, no GPU.

Every recorded state of the three frozen PPO-Full seeds (route_audit_v1, all visits) is rebuilt from the saved
actions and checked row by row. At each state the valid links (visited pages removed) are ranked by three R0 sources:

  N4     rankers_v1/C_lambdarank (the game ranker)
  Bilge  cosine of the candidate title and the target intro, over all valid links
  TF-IDF rankers_v1/A_lambdarank

and the pools of the preregistration (section 5) are formed. Ties keep the link order (stable sort).

  H1 / H2 / H3  N4 top 10 / 20 / 50
  H4            Bilge top 10
  H5            N4 and Bilge in turn, the highest candidate not yet taken, 10 unique
  H6            N4, Bilge and TF-IDF in turn, 10 unique

Full optimal-route reachability is computed per task on each pool's own branches: a strictly descending route where
every click is in the pool of the page reached, with the visited prefix and step kept (they change the ranking). A
page at distance one finishes automatically. Pools are not nested, so no minimum-level shortcut is used. A search that
exceeds its expansion budget is recorded as unresolved, never as unreachable. H2 and H3 reachability come from the
v1 route-limit records (same definition); H1 is recomputed and must match them.

    python -m nav_r0_pools run       # resumable, chunks of 50 targets
    python -m nav_r0_pools report
"""
import argparse
import ctypes
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nav_env import K
from nav_route_audit import FIELDS, originals
from nav_route_audit import OUT as AUDIT
from nav_sets import load_development_set, nav_root

POOLS = ("H1", "H2", "H3", "H4", "H5", "H6")
REACH_POOLS = ("H1", "H4", "H5", "H6")
COL = {name: i for i, name in enumerate(FIELDS)}
CHUNK_TARGETS = 50
EXPANSION_BUDGET = 20_000
WORKERS = 2  # about 0.75 GB each, measured before the run
ROW_FIELDS = ("seed", "game", "clicks", "remaining", "on_path", "links", "optimal", "state") + tuple(
    f"{p}_{m}" for p in POOLS for m in ("any", "covered", "rank"))
STATE_FIELDS = ("links", "t_n4", "t_bilge", "t_tfidf", "t_turns")
REACH_FIELDS = ("game", "target", "distance") + tuple(f"{p}_{m}" for p in REACH_POOLS for m in ("reach", "expanded"))
WORLD: dict = {}


def out_dir() -> Path:
    return nav_root() / "v2_local" / "12"


# ---------------------------------------------------------------- pure helpers

def stable_order(scores: np.ndarray, links: np.ndarray) -> np.ndarray:
    return links[np.argsort(-np.asarray(scores), kind="stable")]


def round_robin(orders: list[np.ndarray], k: int) -> np.ndarray:
    """Take, from each order in turn, its highest candidate not yet taken, until k unique or all are used."""
    taken, out, pointers = set(), [], [0] * len(orders)
    while len(out) < k:
        progressed = False
        for i, order in enumerate(orders):
            while pointers[i] < len(order) and int(order[pointers[i]]) in taken:
                pointers[i] += 1
            if pointers[i] < len(order):
                v = int(order[pointers[i]])
                taken.add(v)
                out.append(v)
                pointers[i] += 1
                progressed = True
                if len(out) == k:
                    break
        if not progressed:
            break
    return np.asarray(out, dtype=np.int64)


def make_pools(n4: np.ndarray, bilge: np.ndarray, tfidf: np.ndarray) -> dict:
    return {"H1": n4[:K], "H2": n4[:2 * K], "H3": n4[:5 * K], "H4": bilge[:K],
            "H5": round_robin([n4, bilge], K), "H6": round_robin([n4, bilge, tfidf], K)}


def pool_metrics(pool: np.ndarray, dist: np.ndarray, here: int, n_optimal: int) -> tuple:
    """(at least one optimal link, share of all optimal valid links covered, rank of the first optimal link or 0)."""
    ok = dist[pool] == here - 1
    if not n_optimal:
        return 0, np.nan, 0
    return int(ok.any()), ok.sum() / n_optimal, int(np.argmax(ok)) + 1 if ok.any() else 0


class BudgetExceeded(Exception):
    pass


def reachable(start: int, dist: np.ndarray, pool_of, budget: int = EXPANSION_BUDGET) -> tuple[int, int]:
    """(1 reachable, 0 not, -1 unresolved; pages expanded). pool_of(path) gives the pool of the last page of path."""
    memo: dict = {}
    expanded = [0]

    def visit(path: tuple) -> bool:
        node = path[-1]
        if dist[node] <= 1:
            return True
        if path in memo:
            return memo[path]
        expanded[0] += 1
        if expanded[0] > budget:
            raise BudgetExceeded
        result = any(visit((*path, int(v))) for v in pool_of(path) if dist[v] == dist[node] - 1)
        memo[path] = result
        return result

    try:
        return int(visit((int(start),))), expanded[0]
    except BudgetExceeded:
        return -1, expanded[0]


def working_set_mb() -> tuple[float, float]:
    """Current and peak working set of this process (Windows), in MB."""
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t)] + \
                   [(f"x{i}", ctypes.c_size_t) for i in range(6)]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    try:
        kernel32 = ctypes.windll.kernel32
    except AttributeError:
        return float("nan"), float("nan")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return float("nan"), float("nan")
    return c.WorkingSetSize / 2**20, c.PeakWorkingSetSize / 2**20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- run

def init() -> None:
    from nav_pre_rl import _WORLD
    from nav_route_limits import init_limits

    init_limits()  # N4 ranker, Bilge texts, TF-IDF A ranker, selection pairs
    WORLD.update(_WORLD)
    WORLD["runs"] = [g for _p, g, _d in originals()]
    with np.load(nav_root() / AUDIT / "replay.npz") as f:
        rec = f["records"]
    key = rec[:, COL["seed"]].astype(np.int64) * 10_000 + rec[:, COL["game"]].astype(np.int64)
    order = np.argsort(key, kind="stable")
    WORLD["rows"] = rec[order], np.searchsorted(key[order], np.arange(3 * 10_000 + 1, dtype=np.int64))


def evaluate_target(group: list[int]):
    graph, pairs = WORLD["graph"], WORLD["pairs"]
    n4, bilge, tfidf = WORLD["ranking"], WORLD["bilge"], WORLD["tfidf"]
    target = int(pairs.targets[group[0]])
    dist = graph.distances_to(target)
    sources: dict = {}
    state_ids: dict = {}
    state_rows: list = []

    def ranked(path: tuple, timed: bool = False):
        if path not in sources:
            cur, step = path[-1], len(path) - 1
            links = graph.neighbors(cur)
            links = links[~np.isin(links, path)]
            t0 = time.perf_counter()
            o_n4 = stable_order(n4.title_scores(links, target, cur, step), links) if links.size else links
            t1 = time.perf_counter()
            o_bilge = stable_order(bilge.title_scores(links, target, cur, step), links) if links.size else links
            t2 = time.perf_counter()
            o_tfidf = stable_order(tfidf.title_scores(links, target, cur, step), links) if links.size else links
            t3 = time.perf_counter()
            pools = make_pools(o_n4, o_bilge, o_tfidf)
            t4 = time.perf_counter()
            sources[path] = links, o_n4, pools, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)
        if timed and path not in state_ids:
            links, _o, _p, times = sources[path]
            state_ids[path] = len(state_rows)
            state_rows.append((len(links), *times))
        return sources[path]

    rows = []
    for game in group:
        start = int(pairs.starts[game])
        for seed in range(3):
            rec, bounds = WORLD["rows"]
            saved = rec[bounds[seed * 10_000 + game]:bounds[seed * 10_000 + game + 1]]
            path = (start,)
            for row in saved:
                cur, step = path[-1], len(path) - 1
                links, nodes, pools, _t = ranked(path, timed=True)
                ok = dist[nodes] == dist[cur] - 1
                rank = int(np.argmax(ok)) + 1 if ok.any() else 0
                a1 = int(np.argmax(bilge.title_scores(nodes[:K], target, cur, step)))
                expect = (step, dist[cur], ok[0], ok[a1], 0 < rank <= K, rank, a1)
                got = tuple(row[COL[c]] for c in ("clicks", "remaining", "a0_ok", "a1_ok", "pool_ok",
                                                   "n4_best_rank", "a1_rank"))
                if not np.allclose(np.asarray(expect, dtype=float), np.asarray(got, dtype=float)):
                    raise ValueError(f"Rebuild mismatch: seed {seed}, game {game}, step {step}")
                n_opt = int(ok.sum())
                metrics = [m for p in POOLS for m in pool_metrics(pools[p], dist, dist[cur], n_opt)]
                rows.append((seed, game, step, dist[cur], row[COL["on_path"]], len(links), n_opt,
                             state_ids[path], *metrics))
                path = (*path, int(nodes[a1 if row[COL["action"]] else 0]))
            games = WORLD["runs"][seed]
            # A win ends on a page at distance one (the automatic target click is not a saved row); a loss uses
            # the whole budget
            if (dist[path[-1]] != 1 or len(saved) + 1 != games[game, 3]) if games[game, 1] else \
                    (len(saved) != 100 or games[game, 3] != 100):
                raise ValueError(f"Outcome mismatch: seed {seed}, game {game}")
    reach = []
    for game in group:
        start = int(pairs.starts[game])
        out = [game, target, int(dist[start])]
        for p in REACH_POOLS:
            out += list(reachable(start, dist, lambda path, p=p: ranked(path)[2][p]))
        reach.append(out)
    return rows, state_rows, reach, working_set_mb()


def stage_run() -> None:
    pairs = load_development_set("selection")
    targets = np.unique(pairs.targets)
    groups = [np.flatnonzero(pairs.targets == t).tolist() for t in targets]
    out = out_dir()
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    from nav_rankers import ranker_dir

    inputs = {"replay_sha256": sha256(nav_root() / AUDIT / "replay.npz"),
              "n4_sha256": sha256(ranker_dir("rankers_v1") / "C_lambdarank.txt"),
              "tfidf_ranker_sha256": sha256(ranker_dir("rankers_v1") / "A_lambdarank.txt"),
              "code_sha256": {p.name: sha256(p) for p in (Path(__file__),)},
              "expansion_budget": EXPANSION_BUDGET}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else \
        {"inputs": inputs, "chunks": [], "memory_mb": None}
    if manifest["inputs"] != inputs:
        raise ValueError("Inputs or code changed since the completed chunks; refusing to mix versions")
    for entry in manifest["chunks"]:
        if sha256(out / "chunks" / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {entry['file']}")
    executor = ProcessPoolExecutor(max_workers=WORKERS, initializer=init)
    peak_worker = 0.0
    for c in range(len(manifest["chunks"]), (len(groups) + CHUNK_TARGETS - 1) // CHUNK_TARGETS):
        t0 = time.perf_counter()
        rows, states, reach = [], [], []
        for r, s, h, memory in executor.map(evaluate_target, groups[c * CHUNK_TARGETS:(c + 1) * CHUNK_TARGETS]):
            base = len(states)
            rows += [(*x[:7], x[7] + base, *x[8:]) for x in r]
            states += s
            reach += h
            peak_worker = max(peak_worker, memory[1])
        name = f"chunk_{c:02d}.npz"
        tmp = out / "chunks" / f"chunk_{c:02d}.tmp.npz"
        np.savez_compressed(tmp, rows=np.asarray(rows, dtype=np.float64), states=np.asarray(states),
                            reach=np.asarray(reach, dtype=np.int64))
        os.replace(tmp, out / "chunks" / name)
        manifest["chunks"].append({"file": name, "sha256": sha256(out / "chunks" / name),
                                   "targets": len(groups[c * CHUNK_TARGETS:(c + 1) * CHUNK_TARGETS]),
                                   "seconds": round(time.perf_counter() - t0, 1)})
        manifest["memory_mb"] = {"workers": WORKERS, "peak_worker_working_set": round(peak_worker)}
        write_json(manifest_path, manifest)
        print(f"Chunk {c}: {len(rows)} rows, {len(states)} states, {time.perf_counter() - t0:.0f} s, "
              f"worker peak {peak_worker:.0f} MB", flush=True)
    executor.shutdown()
    print("All chunks done")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("run", "report"))
    args = parser.parse_args(argv)
    if args.stage == "run":
        stage_run()
    else:
        from nav_r0_pools_report import stage_report

        stage_report()


if __name__ == "__main__":
    main()
