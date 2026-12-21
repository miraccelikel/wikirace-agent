"""Replays of selection tasks with Navigator and a decision hook on top of it (the engine is not changed).

NavCore already calls on_choice with every DecisionPoint (agreements included, the remaining-distance estimate filled
in); the hook only records it, and the policy is wrapped to remember its action. Nothing here changes a decision.
One cached file per run: data/interim/trwiki/20261001/app_v1/replays/<run>.npz.
"""
import os
import time
from pathlib import Path

import numpy as np

from wikirace.trace import INT_FIELDS, record_game

RUNS = {"n4": ("n4", 0), "b": ("b", 0), "ppo0": ("ppo_v1", 0), "ppo1": ("ppo_v1", 1), "ppo2": ("ppo_v1", 2)}
GAME_FIELDS = ("task", "reached", "reason", "clicks", "forward_choices", "policy_steps", "points")
CHUNK = 40


def cache_dir() -> Path:
    from data.trwiki_graph import TRWIKI_INTERIM

    return TRWIKI_INTERIM / "app_v1" / "replays"


_NAV = None


def _init(agent: str, seed: int) -> None:
    global _NAV
    import torch

    torch.set_num_threads(1)
    from wikirace.inference import Navigator

    _NAV = Navigator.load(agent, seed=seed)


def _play_chunk(task):
    tasks, starts, targets = task
    return [(t, record_game(_NAV.engine, _NAV.policy, s, g)) for t, s, g in zip(tasks, starts, targets, strict=True)]


def stack(games: list[tuple[int, dict]]) -> dict[str, np.ndarray]:
    games = sorted(games, key=lambda x: x[0])
    rows = [[t, *g["game"]] for t, g in games]
    lengths = [len(g["path"]) for _, g in games]
    task_of_point = np.concatenate([np.full(len(g["ints"]), t, np.int32) for t, g in games])
    return {"games": np.asarray(rows, np.int64), "game_fields": np.array(GAME_FIELDS),
            "path_offsets": np.r_[0, np.cumsum(lengths)].astype(np.int64),
            "path_nodes": np.concatenate([g["path"] for _, g in games]),
            "point_task": task_of_point, "ints": np.concatenate([g["ints"] for _, g in games]),
            "int_fields": np.array(INT_FIELDS), "top": np.concatenate([g["top"] for _, g in games]),
            "n4": np.concatenate([g["n4"] for _, g in games]), "bilge": np.concatenate([g["bilge"] for _, g in games]),
            "est": np.concatenate([g["est"] for _, g in games]), "raw": np.concatenate([g["raw"] for _, g in games])}


def replay(run: str, workers: int) -> Path:
    import multiprocessing as mp

    import nav_sets

    agent, seed = RUNS[run]
    out = cache_dir() / f"{run}.npz"
    if out.exists():
        print(f"{out} exists; delete it to replay again")
        return out
    sel = nav_sets.load_development_set("selection")
    starts, targets = np.asarray(sel.starts), np.asarray(sel.targets)
    n = len(starts)
    jobs = [(list(range(i, min(i + CHUNK, n))), starts[i:i + CHUNK].tolist(), targets[i:i + CHUNK].tolist())
            for i in range(0, n, CHUNK)]
    started = time.perf_counter()
    games = []
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(agent, seed)) as pool:
        for i, part in enumerate(pool.imap_unordered(_play_chunk, jobs)):
            games.extend(part)
            if (i + 1) % 10 == 0:
                print(f"{run}: {len(games)}/{n} games, {time.perf_counter() - started:.0f} s", flush=True)
    if sorted(t for t, _ in games) != list(range(n)):
        raise RuntimeError("every task must be played exactly once")
    arrays = stack(games)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out)
    print(f"{run}: {n} games in {time.perf_counter() - started:.0f} s -> {out}", flush=True)
    return out
