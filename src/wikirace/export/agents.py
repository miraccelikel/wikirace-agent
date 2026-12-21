"""Per-task agent files for the Watch and Compare screens, and d-free routes for the end-of-game card.

Runs: the ranker-following agent, the supervised selector and the three PPO seeds come from validated replays; the
extra-label selector, the three imitation-tree seeds and the DAgger selector come straight from their recorder chunks
(they have no Navigator policy). True distances (d of the page, of each candidate, and the number of unvisited links
that bring the target one click closer) appear only under watch/, never in routes/ or tasks/play.

Point and trace fields: see wikirace.trace (the shared conversion); watch files carry the distance labels.
"""
from pathlib import Path

import numpy as np

from wikirace.export.io import write_json_gz, write_meta
from wikirace.export.records import task_slices
from wikirace.export.tasks import SHARD_TASKS
from wikirace.trace import distance_labels, trace_json

CHUNK_RUNS = {"bp": ("20A", "B_prime"), "c0": ("20A", "C0"), "c1": ("20A", "C1"), "c2": ("20A", "C2"),
              "g": ("20C", "selection_G3")}
RUN_INFO = {  # id -> (family, seed); the app maps families to display names
    "n4": ("ranker", None), "b": ("supervised", None), "ppo0": ("ppo", 0), "ppo1": ("ppo", 1), "ppo2": ("ppo", 2),
    "bp": ("extra_label", None), "c0": ("tree", 0), "c1": ("tree", 1), "c2": ("tree", 2), "g": ("dagger", None)}


def from_replay(r: dict, graph, targets: np.ndarray, dist_of, p_all: np.ndarray | None = None) -> dict:
    """Replay arrays -> common columns, with labels computed from the graph."""
    n = len(r["games"])
    off = task_slices(r["point_task"], n)
    d_cur = np.zeros(len(r["ints"]), np.int64)
    d_top = np.full(r["top"].shape, -2, np.int64)
    nc = np.zeros(len(r["ints"]), np.int64)
    for t in range(n):
        lo, hi = off[t], off[t + 1]
        path = r["path_nodes"][r["path_offsets"][t]:r["path_offsets"][t + 1]]
        d_cur[lo:hi], d_top[lo:hi], nc[lo:hi] = distance_labels(graph, path, r["ints"][lo:hi], r["top"][lo:hi],
                                                                dist_of(int(targets[t])))
    return {"games": r["games"][:, 1:4], "path_offsets": r["path_offsets"], "path_nodes": r["path_nodes"],
            "point_task": r["point_task"], "ints": r["ints"], "top": r["top"], "n4": r["n4"], "bilge": r["bilge"],
            "est": r["est"], "raw": r["raw"], "p": p_all if p_all is not None else np.full(len(r["ints"]), np.nan),
            "d": d_cur, "dk": d_top, "nc": nc}


def from_chunks(c: dict) -> dict:
    keys = c["keys"]
    ints = np.stack([keys[:, 2], keys[:, 3], keys[:, 5], keys[:, 6], keys[:, 8], keys[:, 9]], axis=1)
    g = c["games"]
    return {"games": np.stack([g[:, 2], g[:, 3], g[:, 4]], axis=1), "path_offsets": c["path_offsets"],
            "path_nodes": c["path_nodes"], "point_task": c["point_task"], "ints": ints, "top": c["top_nodes"],
            "n4": c["top_n4"].astype(np.float64), "bilge": c["top_bilge"].astype(np.float64), "est": c["raw"][:, 0],
            "raw": c["raw"], "p": c["p_all"], "d": c["label_d_current"].astype(np.int64),
            "dk": c["label_d_top"].astype(np.int64), "nc": c["label_n_optimal"].astype(np.int64)}


def task_json(a: dict, t: int, off: np.ndarray) -> tuple[dict, list]:
    path = a["path_nodes"][a["path_offsets"][t]:a["path_offsets"][t + 1]].tolist()
    entry = trace_json(a, a["games"][t], path, off[t], off[t + 1])
    return entry, [entry["path"], entry["ok"], entry["why"], entry["clicks"]]


def export_runs(runs: dict[str, dict], n_tasks: int, out: Path, sources: dict) -> dict:
    """runs: id -> common columns. Writes watch/<run>/tNNN.json.gz and routes/rNNN.json.gz."""
    n_shards = (n_tasks + SHARD_TASKS - 1) // SHARD_TASKS
    routes = [[{} for _ in range(min(SHARD_TASKS, n_tasks - k * SHARD_TASKS))] for k in range(n_shards)]
    stats = {}
    for run, a in runs.items():
        off = task_slices(a["point_task"], n_tasks)
        raw = 0
        for k in range(n_shards):
            first = k * SHARD_TASKS
            entries = []
            for t in range(first, min(first + SHARD_TASKS, n_tasks)):
                entry, route = task_json(a, t, off)
                entries.append(entry)
                routes[k][t - first][run] = route
            raw += write_json_gz(out / "watch" / run / f"t{k:03d}.json.gz", {"run": run, "first": first,
                                                                             "tasks": entries})
        family, seed = RUN_INFO[run]
        stats[run] = {"family": family, "seed": seed, "points": int(len(a["ints"])),
                      "won": int(a["games"][:, 0].sum()), "raw_bytes": raw,
                      "gzip_bytes": sum(f.stat().st_size for f in (out / "watch" / run).glob("*.json.gz"))}
    for k in range(n_shards):
        write_json_gz(out / "routes" / f"r{k:03d}.json.gz", {"first": k * SHARD_TASKS, "tasks": routes[k]})
    write_json_gz(out / "watch" / "runs.json.gz", {"set": "selection", "runs": [
        {"id": run, "family": stats[run]["family"], "seed": stats[run]["seed"],
         "source": "replay" if run in sources.get("replayed", []) else "record"} for run in runs]})
    record = {"set": "selection", "shard_tasks": SHARD_TASKS, "runs": stats, "sources": sources}
    write_meta(out, "agents", record)
    return record
