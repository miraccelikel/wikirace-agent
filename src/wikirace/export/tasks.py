"""Selection-set tasks. The play list holds only the distance group (2, 3, 4, 5+), never the exact distance."""
from pathlib import Path

import numpy as np

from wikirace.export.io import write_json_gz, write_meta

SHARD_TASKS = 32  # tasks per agent shard (the selection set lists each target's four tasks together)


def group(d: int) -> str:
    if d < 2:
        raise ValueError(f"selection tasks start at distance 2, got {d}")
    return "5+" if d >= 5 else str(d)


def shard_of(task: int) -> int:
    return task // SHARD_TASKS


def export_tasks(starts: np.ndarray, targets: np.ndarray, d0: np.ndarray, out: Path, sources: dict) -> dict:
    if not (len(starts) == len(targets) == len(d0)):
        raise ValueError("task arrays differ in length")
    play = [[int(s), int(t), group(int(d))] for s, t, d in zip(starts, targets, d0, strict=True)]
    write_json_gz(out / "tasks" / "play.json.gz", {"set": "selection", "tasks": play})
    write_json_gz(out / "watch" / "tasks.json.gz", {"set": "selection", "d0": [int(d) for d in d0]})
    groups = {g: sum(1 for p in play if p[2] == g) for g in ("2", "3", "4", "5+")}
    record = {"set": "selection", "tasks": len(play), "groups": groups, "shard_tasks": SHARD_TASKS,
              "sources": sources}
    write_meta(out, "tasks", record)
    return record
