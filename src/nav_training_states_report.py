"""Counts and rates of the session 13 training-state records (nav_training_states); plays nothing.

Reports the sample, games per seed and part, decision-free games, agreements, the label classes of B, B' and C, the
H7 positive class among all valid candidates, the R1 t -> v coverage, the remaining-distance mix of the states, the
data size and the matching tests (verify.json). Writes nav/v2_local/13/training_states.json.
"""
import json
import time

import numpy as np

from nav_r0_pools import write_json
from nav_training_states import (
    GAME_FIELDS,
    KEY_FIELDS,
    PARTS,
    SEEDS,
    b_label,
    b_prime_label,
    load_records,
    out_dir,
)

REASONS = ("reached", "budget", "dead_end", "no_options")
REMAINING = ("2", "3", "4", "5+", "unreachable")


def remaining_bucket(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d)
    return np.where(d < 0, "unreachable", np.where(d >= 5, "5+", d.astype(str))).astype("<U11")


def share(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def label_counts(d_current, d0, d1) -> dict:
    """B and B' classes over disagreements (a0 = top-1, a1 = Bilge choice)."""
    b = b_label(d_current, d0, d1)
    bp = b_prime_label(d0, d1)
    dc = np.asarray(d_current)
    ok0, ok1 = (np.asarray(d0) == dc - 1) & (dc > 0), (np.asarray(d1) == dc - 1) & (dc > 0)
    n = len(b)
    out = {"disagreements": int(n),
           "b": {"label_1_only_a1_optimal": int((b == 1).sum()), "label_0_only_a0_optimal": int((b == 0).sum()),
                 "both_optimal": int((ok0 & ok1).sum()), "neither_optimal": int((~ok0 & ~ok1).sum())},
           "b_prime": {"label_1_a1_closer": int((bp == 1).sum()), "label_0_a0_closer": int((bp == 0).sum()),
                       "equal_distance": int((bp == -1).sum())}}
    labelled_b = out["b"]["label_1_only_a1_optimal"] + out["b"]["label_0_only_a0_optimal"]
    labelled_bp = out["b_prime"]["label_1_a1_closer"] + out["b_prime"]["label_0_a0_closer"]
    out["b"].update(labelled=labelled_b, labelled_share=share(labelled_b, n),
                    positive_share=share(out["b"]["label_1_only_a1_optimal"], labelled_b))
    out["b_prime"].update(labelled=labelled_bp, labelled_share=share(labelled_bp, n),
                          equal_share=share(out["b_prime"]["equal_distance"], n),
                          positive_share=share(out["b_prime"]["label_1_a1_closer"], labelled_bp),
                          extra_over_b=labelled_bp - labelled_b,
                          neither_optimal_but_unequal=int(((bp != -1) & ~ok0 & ~ok1).sum()))
    return out


def summarize(rec: dict, sample: dict) -> dict:
    keys = {f: rec["keys"][:, i] for i, f in enumerate(KEY_FIELDS)}
    games = {f: rec["games"][:, i] for i, f in enumerate(GAME_FIELDS)}
    task_part = sample["part"]
    g_part = task_part[games["game"]]
    s_part = task_part[keys["game"]]
    strata = sample["strata"]
    dc = rec["label_d_current"].astype(np.int64)
    rem = remaining_bucket(dc)
    dis = keys["agree"] == 0
    a1 = keys["a1"]
    d_top = rec["label_d_top"].astype(np.int64)
    d0 = d_top[:, 0]
    d1 = d_top[np.arange(len(a1)), a1]
    n_links = keys["n_links"].astype(np.int64)
    n_direct = rec["label_n_direct"].astype(np.int64)
    n_tv = np.diff(rec["r1_tv_offsets"])

    def scope(state_mask, game_mask) -> dict:
        g = {f: v[game_mask] for f, v in games.items()}
        m = state_mask
        md = m & dis
        out = {
            "games": int(game_mask.sum()), "reached": int(g["reached"].sum()),
            "reasons": {r: int((g["reason"] == i).sum()) for i, r in enumerate(REASONS)},
            "decision_free_games": int((g["policy_steps"] == 0).sum()),
            "clicks_mean": float(g["clicks"].mean()) if len(g["clicks"]) else float("nan"),
            "states": int(m.sum()), "agreements": int((m & ~dis).sum()), "disagreements": int(md.sum()),
            "agreement_share": share((m & ~dis).sum(), m.sum()),
            "states_per_game": {"median": float(np.median(g["forward_choices"])) if len(g["forward_choices"]) else 0,
                                "p95": float(np.percentile(g["forward_choices"], 95)) if len(g["forward_choices"])
                                else 0, "max": int(g["forward_choices"].max()) if len(g["forward_choices"]) else 0},
            "remaining": {r: int((m & (rem == r)).sum()) for r in REMAINING},
            "labels": label_counts(dc[md], d0[md], d1[md]),
            "teacher_a1_share": share((keys["action"][md] == 1).sum(), md.sum()),
            "h7": {"valid_candidates": int(n_links[m].sum()), "positives": int(n_direct[m].sum()),
                   "positive_share": share(n_direct[m].sum(), n_links[m].sum()),
                   "states_without_positive": int((m & (n_direct == 0)).sum()),
                   "by_remaining": {r: {"states": int((m & (rem == r)).sum()),
                                        "candidates": int(n_links[m & (rem == r)].sum()),
                                        "positives": int(n_direct[m & (rem == r)].sum()),
                                        "positive_share": share(n_direct[m & (rem == r)].sum(),
                                                                n_links[m & (rem == r)].sum()),
                                        "states_without_positive": int((m & (rem == r) & (n_direct == 0)).sum())}
                                    for r in REMAINING}},
            "r1_tv": {"links": int(n_tv[m].sum()), "share_of_candidates": share(n_tv[m].sum(), n_links[m].sum()),
                      "states_with_any": int((m & (n_tv > 0)).sum()),
                      "top10_links": int(rec["r1_tv_top"][m].sum())},
        }
        return out

    report = {"all": scope(np.ones(len(dis), bool), np.ones(len(games["game"]), bool))}
    for i, p in enumerate(PARTS):
        report[p] = scope(s_part == i, g_part == i)
    for s in SEEDS:
        report[f"seed{s}"] = scope(keys["seed"] == s, games["seed"] == s)
        for i, p in enumerate(PARTS):
            report[f"seed{s}_{p}"] = scope((keys["seed"] == s) & (s_part == i), (games["seed"] == s) & (g_part == i))
    report["tasks"] = {p: {st: int(((task_part == i) & (strata == st)).sum()) for st in np.unique(strata)}
                       for i, p in enumerate(PARTS)}
    return report


def stage_report() -> None:
    out = out_dir()
    started = time.perf_counter()
    verify = json.loads((out / "verify.json").read_text(encoding="utf-8"))
    if not verify["passed"]:
        raise SystemExit("verification has not passed")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    draw = json.loads((out / "draw.json").read_text(encoding="utf-8"))
    rec = load_records(out)
    with np.load(out / "sample.npz") as z:
        sample = {k: z[k] for k in z.files}
    report = {"draw": draw, "summary": summarize(rec, sample),
              "play": {"chunks": len(manifest["chunks"]),
                       "chunk_seconds_sum": round(sum(c["seconds"] for c in manifest["chunks"].values()), 1),
                       "peak_worker_mb": max(c["peak_worker_mb"] for c in manifest["chunks"].values()),
                       "runs": manifest["runs"], "identities": manifest["identities"],
                       "settings": manifest["settings"]},
              "verify": verify,
              "size": {"chunks_bytes": sum(p.stat().st_size for p in (out / "chunks").glob("*.npz")),
                       "labels_bytes": sum(p.stat().st_size for p in (out / "labels").glob("*.npz")),
                       "sample_bytes": (out / "sample.npz").stat().st_size,
                       "arrays_in_memory_bytes": int(sum(v.nbytes for v in rec.values())),
                       "states": int(len(rec["keys"])), "games": int(len(rec["games"]))},
              "seconds": None}
    report["seconds"] = round(time.perf_counter() - started, 1)
    write_json(out / "training_states.json", json.loads(json.dumps(report, default=float)))
    s = report["summary"]["all"]
    print(json.dumps({"games": s["games"], "states": s["states"], "disagreements": s["disagreements"],
                      "b": s["labels"]["b"], "h7_positive_share": s["h7"]["positive_share"]}, ensure_ascii=False))
