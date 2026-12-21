"""Existing selection records (read only) and the replay check against them.

Ranker-following agent: nav/pre_rl_v1/selection/a0_games.npz and a0_decisions.npz (every decision point; no node
path, so the route is checked through clicks, remaining distance, agreement, Bilge proposal rank, estimate, action).
PPO agent: nav/ppo_pilot_v1/selection/seed{s}_full.npz (games, policy steps) and nav/route_audit_v1/replay.npz
(every state of the three seeds). Supervised selector: 20A B chunks (full path and decision rows), compared node
by node. Floats are compared exactly: the engine is deterministic on this machine.
"""
import json
from pathlib import Path

import numpy as np

from wikirace.export.io import sha256_file
from wikirace.trace import REASONS


def load_npz(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def task_slices(point_task: np.ndarray, n: int) -> np.ndarray:
    """Offsets of each task's rows in an array sorted by task."""
    if np.any(np.diff(point_task) < 0):
        raise ValueError("rows are not sorted by task")
    return np.searchsorted(point_task, np.arange(n + 1))


def by_task(cols: dict[str, np.ndarray], key: str, n: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Record rows grouped by task with a stable sort (rows of one game keep their order) and their offsets."""
    order = np.argsort(cols[key].astype(np.int64), kind="stable")
    cols = {k: v[order] for k, v in cols.items()}
    return cols, task_slices(cols[key].astype(np.int64), n)


def load_chunks(files: list[Path], manifest: Path, n_tasks: int) -> dict:
    """Recorder chunks (20A / 20C) as one record sorted by task; hashes checked against the run's manifest."""
    recorded = json.loads(manifest.read_text(encoding="utf-8"))["chunks"]
    games, paths, parts = {}, {}, {}
    for f in files:
        if sha256_file(f) != recorded[f.stem]["sha256"]:
            raise SystemExit(f"{f.name}: hash differs from {manifest}")
        z = load_npz(f)
        off = z["path_offsets"]
        for i, row in enumerate(z["games"]):
            task = int(row[1])
            if task in games:
                raise SystemExit(f"{f.name}: task {task} repeated")
            games[task], paths[task] = row, z["path_nodes"][off[i]:off[i + 1]]
        agree = z["keys"][:, 7] == 1
        p = np.full(len(agree), np.nan)
        if (~agree).sum() != len(z["p"]):
            raise SystemExit(f"{f.name}: probabilities do not match the policy steps")
        p[~agree] = z["p"]
        z["p_all"] = p
        for k in ("keys", "top_nodes", "top_n4", "top_bilge", "raw", "label_d_current", "label_d_top",
                  "label_n_optimal", "p_all"):
            parts.setdefault(k, []).append(z[k])
    if sorted(games) != list(range(n_tasks)):
        raise SystemExit(f"{manifest.parent.name}: tasks missing or repeated")
    a = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(a["keys"][:, 1], kind="stable")
    a = {k: v[order] for k, v in a.items()}
    a["games"] = np.stack([games[t] for t in range(n_tasks)])
    lengths = [len(paths[t]) for t in range(n_tasks)]
    a["path_offsets"] = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    a["path_nodes"] = np.concatenate([paths[t] for t in range(n_tasks)])
    a["point_task"] = a["keys"][:, 1].astype(np.int64)
    return a


class Mismatches:
    def __init__(self, limit: int = 20):
        self.count, self.examples, self.limit, self.checked = 0, [], limit, 0

    def check(self, ok: bool, what: str) -> None:
        self.checked += 1
        if not ok:
            self.count += 1
            if len(self.examples) < self.limit:
                self.examples.append(what)

    def record(self) -> dict:
        return {"checks": self.checked, "mismatches": self.count, "examples": self.examples}


def _cols(z: dict, rows: str, cols: str) -> dict[str, np.ndarray]:
    return {str(c): z[rows][:, i] for i, c in enumerate(z[cols])}


def _game_stats(r: dict, lo: int, hi: int) -> dict:
    ints = r["ints"][lo:hi]
    policy = ints[:, 5] >= 0
    first = ints[policy & (ints[:, 0] == 0), 5]
    act1 = policy & (ints[:, 5] == 1)
    return {"a1_first": int((act1 & (ints[:, 0] == 0)).sum()), "a1_later": int((act1 & (ints[:, 0] > 0)).sum()),
            "first_action": int(first[0]) if len(first) else -1, "calls": int(policy.sum())}


def check_ranker(r: dict, sel: dict, dist_of, base: Path) -> dict:
    from nav_metrics import task_id

    mm = Mismatches()
    g = load_npz(base / "a0_games.npz")
    dec = load_npz(base / "a0_decisions.npz")
    c = _cols(dec, "decisions", "columns")
    n = len(sel["starts"])
    ids = [task_id(int(s), int(t)) for s, t in zip(sel["starts"], sel["targets"], strict=True)]
    mm.check(list(g["task"]) == ids and np.array_equal(g["d"], sel["d0"]), "task order differs")
    c, rec_off = by_task(c, "game", n)
    off = task_slices(r["point_task"], n)
    for t in range(n):
        game = r["games"][t]
        mm.check(int(g["clicks"][t]) == game[3] and bool(g["reached"][t]) == bool(game[1])
                 and str(g["reason"][t]) == REASONS[int(game[2])], f"task {t}: game result")
        lo, hi, a, b = off[t], off[t + 1], rec_off[t], rec_off[t + 1]
        mm.check(hi - lo == b - a, f"task {t}: {hi - lo} decisions vs {b - a}")
        if hi - lo != b - a:
            continue
        d = dist_of(int(sel["targets"][t]))
        ints, top = r["ints"][lo:hi], r["top"][lo:hi]
        agree = ints[:, 5] < 0
        a1 = ints[:, 4]
        same = (np.array_equal(c["step"][a:b], ints[:, 0]) and np.array_equal(c["d_current"][a:b], d[ints[:, 1]])
                and np.array_equal(c["n_candidates"][a:b], ints[:, 3])
                and np.array_equal(c["agree"][a:b].astype(bool), agree)
                and np.array_equal(c["a1_index"][a:b], a1) and np.array_equal(c["estimate"][a:b], r["est"][lo:hi])
                and np.array_equal(c["action"][a:b], np.where(agree, 0, ints[:, 5]))
                and np.array_equal(c["d_a0"][a:b], d[top[:, 0]])
                and np.array_equal(c["d_a1"][a:b], d[top[np.arange(len(a1)), a1]]))
        mm.check(same, f"task {t}: decision rows differ")
    return mm.record()


def check_ppo(r: dict, seed: int, sel: dict, dist_of, base: Path, audit: Path) -> dict:
    mm = Mismatches()
    z = load_npz(base / f"seed{seed}_full.npz")
    for name, key in (("starts", "starts"), ("targets", "targets"), ("distances", "d0")):
        mm.check(np.array_equal(z[name], sel[key]), f"{name} differ from the selection set")
    games = _cols(z, "games", "game_columns")
    dec = _cols(z, "decisions", "decision_columns")
    au = load_npz(audit)
    ac = _cols(au, "records", "columns")
    mine = ac["seed"] == seed
    ac = {k: v[mine] for k, v in ac.items()}
    n = len(sel["starts"])
    off = task_slices(r["point_task"], n)
    dec, dec_off = by_task(dec, "game", n)
    ac, au_off = by_task(ac, "game", n)
    for t in range(n):
        game, lo, hi = r["games"][t], off[t], off[t + 1]
        st = _game_stats(r, lo, hi)
        mm.check(int(games["game"][t]) == t and int(games["reached"][t]) == game[1]
                 and int(games["reason"][t]) == game[2] and int(games["clicks"][t]) == game[3]
                 and int(games["forward_choices"][t]) == game[4] and int(games["policy_steps"][t]) == game[5]
                 and int(games["model_calls"][t]) == st["calls"] and int(games["a1_first"][t]) == st["a1_first"]
                 and int(games["a1_later"][t]) == st["a1_later"]
                 and int(games["first_action"][t]) == st["first_action"], f"seed {seed} task {t}: game result")
        ints, raw, est = r["ints"][lo:hi], r["raw"][lo:hi], r["est"][lo:hi]
        policy = ints[:, 5] >= 0
        a, b = dec_off[t], dec_off[t + 1]
        ok = b - a == policy.sum()
        if ok:
            ok = (np.array_equal(dec["clicks"][a:b], ints[policy, 0]) and np.array_equal(dec["action"][a:b],
                                                                                        ints[policy, 5])
                  and np.array_equal(dec["estimate"][a:b], est[policy])
                  and np.array_equal(dec["lr_gap_a0_a1"][a:b], raw[policy, 2])
                  and np.array_equal(dec["a1_lr_rank"][a:b], raw[policy, 6]))
        mm.check(ok, f"seed {seed} task {t}: policy steps differ")
        a, b = au_off[t], au_off[t + 1]
        ok = b - a == hi - lo
        if ok:
            d = dist_of(int(sel["targets"][t]))
            ok = (np.array_equal(ac["clicks"][a:b], ints[:, 0]) and np.array_equal(ac["remaining"][a:b], d[ints[:, 1]])
                  and np.array_equal(ac["agree"][a:b].astype(bool), ~policy)
                  and np.array_equal(ac["estimate"][a:b][policy], est[policy])
                  and bool(np.isnan(ac["estimate"][a:b][~policy]).all())  # the audit kept no estimate at agreements
                  and np.array_equal(ac["a1_rank"][a:b], ints[:, 4])
                  and np.array_equal(ac["action"][a:b][policy], ints[policy, 5]))
        mm.check(ok, f"seed {seed} task {t}: route states differ")
    return mm.record()


def check_chunk_agent(r: dict, rec: dict, sel: dict) -> dict:
    """Replay against a recorder record (20A): path, keys, candidates, scores and features node by node."""
    mm = Mismatches()
    n = len(sel["starts"])
    off = task_slices(r["point_task"], n)
    rec_off = task_slices(rec["point_task"], n)
    for t in range(n):
        game, g = r["games"][t], rec["games"][t]
        lo, hi, a, b = off[t], off[t + 1], rec_off[t], rec_off[t + 1]
        st = _game_stats(r, lo, hi)
        mm.check(int(g[1]) == t and int(g[2]) == game[1] and int(g[3]) == game[2] and int(g[4]) == game[3]
                 and int(g[5]) == game[4] and int(g[6]) == game[5] and int(g[7]) == st["calls"]
                 and int(g[8]) == st["a1_first"] and int(g[9]) == st["a1_later"] and int(g[10]) == st["first_action"],
                 f"task {t}: game result")
        mine = r["path_nodes"][r["path_offsets"][t]:r["path_offsets"][t + 1]]
        theirs = rec["path_nodes"][rec["path_offsets"][t]:rec["path_offsets"][t + 1]]
        mm.check(np.array_equal(mine, theirs), f"task {t}: route differs")
        if hi - lo != b - a:
            mm.check(False, f"task {t}: {hi - lo} decisions vs {b - a}")
            continue
        ints, keys = r["ints"][lo:hi], rec["keys"][a:b]
        ok = (np.array_equal(keys[:, 2], ints[:, 0]) and np.array_equal(keys[:, 3], ints[:, 1])
              and np.array_equal(keys[:, 4], np.full(hi - lo, sel["targets"][t]))
              and np.array_equal(keys[:, 5], ints[:, 2]) and np.array_equal(keys[:, 6], ints[:, 3])
              and np.array_equal(keys[:, 7].astype(bool), ints[:, 5] < 0) and np.array_equal(keys[:, 8], ints[:, 4])
              and np.array_equal(keys[:, 9], ints[:, 5]) and np.array_equal(rec["top_nodes"][a:b], r["top"][lo:hi])
              and np.array_equal(rec["top_n4"][a:b], r["n4"][lo:hi].astype(np.float32), equal_nan=True)
              and np.array_equal(rec["top_bilge"][a:b], r["bilge"][lo:hi].astype(np.float32), equal_nan=True)
              and np.array_equal(rec["raw"][a:b], r["raw"][lo:hi]))
        mm.check(ok, f"task {t}: decision rows differ")
    return mm.record()
