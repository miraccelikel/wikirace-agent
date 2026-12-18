"""Task-weighted sensitivity of the 18B AS6 measurement and the multiple-optimum check (session 19A).

Read-only re-summary: the recorded 18B chunks (hash-checked), settings and manifest, and the selection pairs for the
task -> target mapping. No game is played, nothing of 18B is rerun and no score is recomputed. Nothing from here
flows into the 19 selectors or their settings.

Per row at remaining distance d (all visits, rows kept in both arms, exclude == 0):
    diff_k = I(0 < intro_rank <= k) - I(0 < title_rank <= k)
The rows of the three seeds are pooled per task (game id); each task with at least one row gets its mean, and the
valid tasks are weighted equally. Bootstrap: 18B's 2,000 x 800 draw matrix (default_rng(0) over the sorted
targets); in every replicate the sum of task means is divided by the number of valid tasks, both with each target's
draw multiplicity.

    python -m nav_as6_task
"""
import json
import sys
import time

import numpy as np

import nav_as6 as a
from nav_r0_pools import sha256, write_json

OUT = "19"
KS = (2, 10)


def out_dir():
    return a.v2_dir() / OUT


def task_weighted(diff: np.ndarray, task: np.ndarray, task_target: np.ndarray, n_targets: int,
                  w: np.ndarray) -> dict:
    """Equal-weight mean over tasks of the per-task mean row difference, with a target bootstrap.

    task: task id per row; task_target: target index per task id; w: reps x n_targets draw multiplicities."""
    tasks, inverse = np.unique(task, return_inverse=True)
    means = np.bincount(inverse, weights=diff) / np.bincount(inverse)
    t_of = task_target[tasks]
    num = np.bincount(t_of, weights=means, minlength=n_targets)
    den = np.bincount(t_of, minlength=n_targets).astype(np.float64)
    out = a.ratio_diff(w, num, den)
    return {"targets": int((den > 0).sum()), "tasks": int(len(tasks)), "rows": int(len(diff)),
            "value_points": out["value"] * 100, "ci95_points": [c * 100 for c in out["ci95"]],
            "empty_reps": out["empty_reps"]}


def main() -> None:
    from nav_sets import load_development_set

    a._check_settings()  # 17 audit chain and the frozen 18B method, read-only
    started = time.perf_counter()
    path = out_dir() / "as6_task_weighted.json"
    if path.exists():
        raise FileExistsError(path)
    manifest, chunks = a._load_chunks(a.out_dir())  # chunk hashes checked against the 18B manifest
    rows = {n: chunks["rows"][:, i] for i, n in enumerate(a.ROW_FIELDS)}
    key = (rows["seed"] * 10_000 + rows["game"]) * 1_000 + rows["clicks"]
    if len(np.unique(key)) != len(key):
        raise ValueError("(seed, task, click) keys are not unique")
    pairs = load_development_set("selection")
    targets = np.unique(pairs.targets)
    task_target = np.searchsorted(targets, pairs.targets)
    w = a.draw_counts(len(targets))
    kept = rows["exclude"] == 0
    game = rows["game"].astype(np.int64)
    result = {}
    for d in a.LAYERS:
        layer = kept & (rows["remaining"] == d)
        for name, m in (("all_matched", layer), ("with_optimal", layer & (rows["optimal"] > 0))):
            cell = {}
            for k in KS:
                diff = (a.hit(rows["intro_rank"], k).astype(float) - a.hit(rows["title_rank"], k))[m]
                cell[f"top{k}"] = task_weighted(diff, game[m], task_target, len(targets), w)
                cell[f"top{k}"]["visit_weighted_points"] = float(diff.mean() * 100)
            result[f"d{d}_{name}"] = cell
    # multiple optimal links on the rows where both arms hit the top 10 (the same-row comparison of 18B)
    scopes = {"start": (rows["clicks"] == 0) & (rows["seed"] == 0), "optimal_prefix": rows["on_path"] == 1,
              "all_visits": np.ones(len(key), bool)}
    multi = {}
    for s, sm in scopes.items():
        for d in a.LAYERS:
            both = sm & kept & (rows["remaining"] == d) & a.hit(rows["title_rank"], 10) & a.hit(rows["intro_rank"], 10)
            multi[f"{s}_d{d}"] = {"both_top10": int(both.sum()), "more_than_one_optimal": int((both & (
                rows["optimal"] > 1)).sum())}
    record = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "read_only": True,
              "inputs": {"manifest_18B_sha256": sha256(a.out_dir() / "manifest.json"),
                         "settings_18B_sha256": sha256(a.out_dir() / "settings.json"),
                         "chunks": len(manifest["chunks"]), "code_sha256": sha256(__import__("pathlib").Path(
                             __file__).resolve())},
              "bootstrap": a.BOOTSTRAP | {"draws": "18B's matrix: default_rng(0).integers(0, 800, (2000, 800))"},
              "task_weighted": result, "multiple_optimal": multi, "seconds": round(time.perf_counter() - started, 1)}
    out_dir().mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    print(json.dumps({"task_weighted": {c: {k: (v["tasks"], v["rows"], round(v["value_points"], 2),
                                                [round(x, 2) for x in v["ci95_points"]], v["empty_reps"])
                                            for k, v in cell.items()} for c, cell in result.items()},
                      "multiple_optimal": multi}), flush=True)


if __name__ == "__main__":
    main()
    sys.exit(0)
