"""Final preparation before any navigation RL (prompt 06): fixed policies played with the step-wise core (nav_env).

    python -m nav_rl_prep calibration   # 800 calibration pairs: a0 (features), a1, threshold, first_click;
                                        # matched game by game against pre_rl_v1/calibration, paths on 40 pairs
    python -m nav_rl_prep selection     # only the first_click control, 3,200 selection games, after the match
    python -m nav_rl_prep adapter       # Gymnasium adapter with fixed actions (a0, threshold) on the 800
                                        # calibration pairs, against the core's games (needs gymnasium)
    python -m nav_rl_prep audit --out F # re-check the saved rl_prep_v1 runs (task identity, R2 return, column
                                        # layout) without playing; writes the JSON file F (never overwritten)

No policy is learned. The threshold tau is read from pre_rl_v1/threshold.json. Diagnostics (true distances) are
computed outside the core by a hook, never passed to a policy. Outputs go to nav/rl_prep_v1 and are never
overwritten.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from nav_env import FEATURES, NavCore, decision_features, fixed_policy

VERSION = "rl_prep_v1"
SOURCE = "pre_rl_v1"
PATH_CHECK = 40  # calibration pairs (lowest indices) whose full paths are compared with the old engine
# "clicks" appears once (inside FEATURES). Files written before 2026-12-17 (rl_prep_v1) carry it twice, also as the
# second column; read_choices accepts both layouts after checking that the two copies are identical.
CHOICE_COLUMNS = ("game", "agree", "action", *FEATURES, "d_current", "d_a0", "d_a1", "good_in_pool")
ACTION_COLUMN = CHOICE_COLUMNS.index("action")
GAME_COLUMNS = ("game", "reached", "reason", "clicks", "forward_choices", "policy_steps", "a1_first", "a1_later",
                "path_checked", "path_equal")
REASON_CODES = {"reached": 0, "budget": 1, "dead_end": 2, "no_options": 3}
CODE_FILES = ("nav_rl_prep.py", "nav_rl_prep_report.py", "nav_env.py", "nav_gym.py", "nav_reward.py",
              "nav_game.py", "nav_pre_rl.py")


class Diagnostics:
    """Hook of the core: one row per page with candidates (agreements included), with the free features and the
    true distances computed here (outside the policy)."""

    def __init__(self, graph):
        self.graph = graph
        self.rows: list[list[float]] = []
        self.game = -1
        self._target, self._dist = -1, np.empty(0)

    def __call__(self, point) -> None:
        if point.target != self._target:
            dist = self.graph.distances_to(point.target).astype(np.float64)
            dist[dist < 0] = np.inf
            self._target, self._dist = point.target, dist
        d = self._dist[point.candidates]
        d_cur = self._dist[point.current]
        good = int(np.count_nonzero(np.isfinite(d) & (d == d_cur - 1))) if np.isfinite(d_cur) else 0
        self.rows.append([self.game, float(point.agree), 0.0, *decision_features(point), d_cur, d[0], d[point.a1],
                          good])


def _play_chunk(task):
    from nav_game import play
    from nav_pre_rl import _WORLD, SwitchPolicy

    kind, tau, games, starts, targets, check_paths = task
    graph = _WORLD["graph"]
    diag = Diagnostics(graph)
    core = NavCore(graph, _WORLD["ranking"], _WORLD["bilge"], _WORLD["phase4"], on_choice=diag)
    policy = fixed_policy(kind, tau)
    old_mode = {"a0": "a0", "a1": "a1", "threshold": "threshold"}.get(kind)
    out = []
    for g, s, t in zip(games, starts, targets, strict=True):
        diag.game = g
        a1_first = a1_later = 0
        point = core.reset(s, t)
        while point is not None:
            action = policy(point)
            diag.rows[-1][ACTION_COLUMN] = float(action)
            if action == 1:
                a1_first += point.clicks == 0
                a1_later += point.clicks > 0
            point = core.step(action)
        checked = equal = 0
        if check_paths and g < PATH_CHECK and old_mode is not None:
            old = play(graph, _WORLD["ranking"], SwitchPolicy(_WORLD["bilge"], _WORLD["phase4"], old_mode,
                                                              tau=tau), s, t, "g1", core.budget, core.k)
            checked, equal = 1, int(old.path == core.path and old.clicks == core.clicks)
        out.append([g, int(core.reached), REASON_CODES[core.reason], core.clicks, core.forward_choices,
                    core.policy_steps, a1_first, a1_later, checked, equal])
    return out, diag.rows


def run(pool, pairs, kind: str, tau: float | None, out: Path, check_paths: bool) -> tuple[np.ndarray, np.ndarray]:
    file = out / f"{kind}.npz"
    if file.exists():
        raise SystemExit(f"{file} already exists")
    t0 = time.perf_counter()
    order = np.argsort(pairs.targets, kind="stable")
    games = order.tolist()
    tasks = [(kind, tau, games[i:i + 40], pairs.starts[order][i:i + 40].tolist(),
              pairs.targets[order][i:i + 40].tolist(), check_paths) for i in range(0, len(games), 40)]
    parts = list(pool.map(_play_chunk, tasks))
    game_rows = np.array(sorted((r for p in parts for r in p[0]), key=lambda r: r[0]), dtype=np.int64)
    choice_rows = np.array([r for p in parts for r in p[1]], dtype=np.float64)
    np.savez_compressed(file, games=game_rows, game_columns=np.array(GAME_COLUMNS), choices=choice_rows,
                        choice_columns=np.array(CHOICE_COLUMNS), d=np.asarray(pairs.distances),
                        targets=np.asarray(pairs.targets), starts=np.asarray(pairs.starts))
    print(f"  {kind}: success {game_rows[:, 1].mean():.4f}, policy steps {int(game_rows[:, 5].sum())} "
          f"({time.perf_counter() - t0:.0f} s)", flush=True)
    return game_rows, choice_rows


def read_choices(z) -> dict[str, np.ndarray]:
    """Choice rows of a saved run as columns. Old layout (rl_prep_v1): 'clicks' twice; both copies must agree."""
    names = [str(c) for c in z["choice_columns"]]
    rows = z["choices"]
    out: dict[str, np.ndarray] = {}
    for i, c in enumerate(names):
        if c in out:
            if not np.array_equal(out[c], rows[:, i]):
                raise ValueError(f"duplicate column {c!r} differs between its copies")
            continue
        out[c] = rows[:, i]
    return out


def reward_check(reached, d0, clicks, reward=None) -> bool:
    """The gamma = 1 R2 return of every game, computed by nav_reward.r2 (or reward), equals the game's SPL from
    nav_metrics.spl: same length, finite, numerically equal."""
    import nav_reward
    from nav_metrics import spl

    reward = nav_reward.r2 if reward is None else reward
    r = np.asarray(reward(np.asarray(reached, bool), np.asarray(d0), np.asarray(clicks)), dtype=np.float64)
    v = np.asarray(spl(np.asarray(reached, bool), np.asarray(d0), np.asarray(clicks)), dtype=np.float64)
    return bool(r.shape == v.shape == (len(np.asarray(d0)),) and np.isfinite(r).all() and np.isfinite(v).all()
                and np.allclose(r, v, rtol=0, atol=1e-12))


def task_check(starts, targets, distances, old) -> dict[str, bool]:
    """Task identity from the real start and target nodes (not from the game number): anonymous ids, targets, d0,
    uniqueness and order against an old record (NavRecords)."""
    from nav_metrics import task_id

    ids = np.array([task_id(int(s), int(t)) for s, t in zip(starts, targets, strict=True)])
    return {"task_ids": bool(len(ids) == len(old.task) and np.array_equal(ids, old.task)),
            "targets": bool(np.array_equal(np.asarray(targets), old.target)),
            "d0": bool(np.array_equal(np.asarray(distances), old.d)),
            "unique": bool(len(set(ids.tolist())) == len(ids))}


def match_old(kind: str, game_rows: np.ndarray, old_dir: Path, old_name: str, pairs) -> dict:
    """Game by game against the pre_rl_v1 records: task identity (start and target), success, reason, clicks,
    forward choices (old 'decisions'), policy steps (old rows with agree == 0), SPL and the gamma = 1 R2 return."""
    from nav_metrics import NavRecords, spl

    distances = np.asarray(pairs.distances)
    old = NavRecords.load(old_dir / f"{old_name}_games.npz")
    with np.load(old_dir / f"{old_name}_decisions.npz") as z:
        cols = {str(c): z["decisions"][:, i] for i, c in enumerate(z["columns"])}
    steps_old = np.bincount(cols["game"].astype(int), weights=(cols["agree"] == 0), minlength=len(old))
    g = {c: game_rows[:, i] for i, c in enumerate(GAME_COLUMNS)}
    reasons = np.array(list(REASON_CODES))[g["reason"]]
    new_spl = spl(g["reached"].astype(bool), distances, g["clicks"])
    checks = {
        "games": bool(np.array_equal(g["game"], np.arange(len(old)))),
        **task_check(pairs.starts, pairs.targets, distances, old),
        "reached": bool(np.array_equal(g["reached"].astype(bool), old.reached)),
        "reason": bool(np.array_equal(reasons, old.reason)),
        "clicks": bool(np.array_equal(g["clicks"], old.clicks)),
        "forward_choices_vs_old_decisions": bool(np.array_equal(g["forward_choices"], old.decisions)),
        "policy_steps_vs_old_disagreements": bool(np.array_equal(g["policy_steps"], steps_old)),
        "switches_vs_old_deviations": bool(np.array_equal(g["a1_first"] + g["a1_later"], old.deviations)),
        "spl": bool(np.allclose(new_spl, spl(old.reached, old.d, old.clicks))),
        "r2_gamma1_equals_spl": reward_check(g["reached"], distances, g["clicks"]),
    }
    checked = g["path_checked"] == 1
    checks["paths_checked"] = int(checked.sum())
    checks["paths_equal"] = int((g["path_equal"][checked] == 1).sum())
    checks["ok"] = all(v for k, v in checks.items() if isinstance(v, bool)) and \
        checks["paths_equal"] == checks["paths_checked"]
    print(f"  match {kind} vs {old_name}: {checks}", flush=True)
    return checks


def code_hashes() -> dict[str, str]:
    from nav_metrics import sha256

    here = Path(__file__).resolve().parent
    return {f: sha256(here / f) for f in CODE_FILES if (here / f).exists()}


def check_plan(out: Path) -> dict:
    from nav_metrics import sha256

    plan = json.loads((out / "analysis_plan.json").read_text(encoding="utf-8"))
    if sha256(out / plan["file"]) != plan["sha256"]:
        raise SystemExit("the analysis plan changed after it was recorded")
    return plan


def stage_calibration(args, out: Path, source: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from nav_metrics import manifest, write_json
    from nav_pre_rl import _init_worker
    from nav_sets import load_pairs

    started = time.perf_counter()
    plan = check_plan(out)
    frozen = json.loads((source / "threshold.json").read_text(encoding="utf-8"))
    tau = frozen["tau"]
    cal_table = frozen["calibration_table"]
    if cal_table["threshold_0"]["tau"] != tau:
        raise SystemExit("threshold_0 of the calibration is not the frozen tau")
    pairs = load_pairs(source / "calibration" / "pairs.npz")
    cal = out / "calibration"
    cal.mkdir(exist_ok=True)
    matches = {}
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.rankers,)) as pool:
        for kind, old_name in (("a0", "a0"), ("a1", "a1"), ("threshold", "threshold_0"), ("first_click", None)):
            game_rows, _ = run(pool, pairs, kind, tau, cal, check_paths=True)
            if old_name is not None:
                matches[kind] = match_old(kind, game_rows, source / "calibration", old_name, pairs)
    write_json(cal / "match.json", {"tau": tau, "matches": matches,
                                    "all_ok": all(m["ok"] for m in matches.values())})
    files = {"calibration_pairs": source / "calibration" / "pairs.npz", "threshold": source / "threshold.json",
             "analysis_plan": out / plan["file"]}
    write_json(cal / "manifest.json", manifest(files, {**vars(args), "code_sha256": code_hashes(),
                                                       "path_check_pairs": PATH_CHECK}, started))
    if not all(m["ok"] for m in matches.values()):
        raise SystemExit("the new core does not match the recorded calibration games")
    print(f"Saved: {cal}")


def _adapter_chunk(task):
    """Fixed actions through nav_gym.BinaryNavEnv (no learning); the threshold action reads the pending decision's
    estimate from the core (test harness only)."""
    from nav_gym import BinaryNavEnv, TasksExhausted
    from nav_pre_rl import _WORLD

    kind, tau, games, starts, targets, d0 = task
    core = NavCore(_WORLD["graph"], _WORLD["ranking"], _WORLD["bilge"], _WORLD["phase4"])
    env = BinaryNavEnv(core, list(zip(starts, targets, d0, strict=True)))
    rows, nonterminal_rewards, flags_ok = {}, 0.0, True
    expected = dict(zip(zip(starts, targets, strict=True), games, strict=True))
    while True:
        try:
            obs, _ = env.reset()
        except TasksExhausted:
            break
        done = False
        while not done:
            action = 0 if kind == "a0" else int(core.pending.estimate <= tau)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated
            flags_ok &= not truncated
            if not terminated:
                nonterminal_rewards += abs(reward)
    for r in env.decisionless + env.finished:
        rows[expected[(r["start"], r["target"])]] = [int(r["reached"]), r["clicks"], r["policy_steps"], r["r2"],
                                                     int(r in env.decisionless)]
    return rows, nonterminal_rewards, flags_ok


def stage_adapter(args, out: Path, source: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from nav_metrics import spl, write_json
    from nav_pre_rl import _init_worker
    from nav_sets import load_pairs

    started = time.perf_counter()
    check_plan(out)
    target = out / "calibration" / "adapter_check.json"
    if target.exists():
        raise SystemExit(f"{target} already exists")
    tau = json.loads((source / "threshold.json").read_text(encoding="utf-8"))["tau"]
    pairs = load_pairs(source / "calibration" / "pairs.npz")
    n = len(pairs.starts)
    result = {}
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.rankers,)) as pool:
        for kind in ("a0", "threshold"):
            chunks = [(kind, tau, list(range(i, min(i + 40, n))), pairs.starts[i:i + 40].tolist(),
                       pairs.targets[i:i + 40].tolist(), pairs.distances[i:i + 40].tolist()) for i in range(0, n, 40)]
            rows, nonterminal, flags = {}, 0.0, True
            for r, nt, f in pool.map(_adapter_chunk, chunks):
                rows.update(r)
                nonterminal += nt
                flags &= f
            arr = np.array([rows[g] for g in range(n)], dtype=np.float64)
            with np.load(out / "calibration" / f"{kind}.npz") as z:
                core_games = {c: z["games"][:, i] for i, c in enumerate(GAME_COLUMNS)}
            d = np.asarray(pairs.distances)
            result[kind] = {
                "games": n, "decision_free_games": int(arr[:, 4].sum()),
                "reached_equal": bool(np.array_equal(arr[:, 0], core_games["reached"])),
                "clicks_equal": bool(np.array_equal(arr[:, 1], core_games["clicks"])),
                "policy_steps_equal": bool(np.array_equal(arr[:, 2], core_games["policy_steps"])),
                "terminal_reward_equals_spl": bool(np.allclose(arr[:, 3], spl(arr[:, 0].astype(bool), d, arr[:, 1]))),
                "sum_abs_nonterminal_rewards": nonterminal, "never_truncated": flags}
            print(f"  adapter {kind}: {result[kind]}", flush=True)
    result["seconds"] = time.perf_counter() - started
    result["code_sha256"] = code_hashes()
    write_json(target, result)
    print(f"Saved: {target}")


def audit_saved(out: Path, source: Path) -> dict:
    """Re-checks every saved run of rl_prep_v1 without playing a game (prompt 07, three fixes)."""
    from nav_metrics import NavRecords, sha256
    from nav_rankers import ranker_dir
    from nav_sets import load_development_set, load_pairs

    plan = check_plan(out)
    frozen = json.loads((source / "threshold.json").read_text(encoding="utf-8"))
    cal_pairs = load_pairs(source / "calibration" / "pairs.npz")
    sel_pairs = load_development_set("selection")
    result: dict = {"identities": {
        "analysis_plan_sha256": plan["sha256"], "threshold_sha256": sha256(source / "threshold.json"),
        "tau": frozen["tau"], "random_control_p": frozen["random_control_p"],
        "calibration_pairs_sha256": sha256(source / "calibration" / "pairs.npz"),
        "reference_model_sha256": sha256(ranker_dir("rankers_v1") / "C_lambdarank.txt")}}

    def load(split, name):
        with np.load(out / split / f"{name}.npz") as z:
            games = z["games"]
            stored = (z["starts"], z["targets"], z["d"])
            choices = read_choices(z)  # raises if the two 'clicks' copies differ
        return games, stored, choices

    runs = {}
    for kind, old_name in (("a0", "a0"), ("a1", "a1"), ("threshold", "threshold_0")):
        games, stored, choices = load("calibration", kind)
        checks = match_old(kind, games, source / "calibration", old_name, cal_pairs)
        checks["stored_pairs_equal"] = all(np.array_equal(a, b) for a, b in zip(
            stored, (cal_pairs.starts, cal_pairs.targets, cal_pairs.distances), strict=True))
        checks["choice_rows"] = int(len(choices["game"]))
        runs[f"calibration/{kind}"] = checks
    for split, pairs, old in (("calibration", cal_pairs, NavRecords.load(source / "calibration" / "a0_games.npz")),
                              ("selection", sel_pairs, NavRecords.load(source / "selection" / "a0_games.npz"))):
        games, stored, choices = load(split, "first_click")
        g = {c: games[:, i] for i, c in enumerate(GAME_COLUMNS)}
        checks = {"games": int(len(games)), "game_numbers": bool(np.array_equal(g["game"], np.arange(len(games)))),
                  **task_check(pairs.starts, pairs.targets, pairs.distances, old),
                  "stored_pairs_equal": all(np.array_equal(a, b) for a, b in zip(
                      stored, (pairs.starts, pairs.targets, pairs.distances), strict=True)),
                  "r2_gamma1_equals_spl": reward_check(g["reached"], np.asarray(pairs.distances), g["clicks"]),
                  "choice_rows": int(len(choices["game"])),
                  "no_switch_after_first_click": bool((choices["action"][choices["clicks"] > 0] == 0).all())}
        checks["ok"] = all(v for v in checks.values() if isinstance(v, bool))
        runs[f"{split}/first_click"] = checks
    result["runs"] = runs
    result["all_ok"] = all(r["ok"] for r in runs.values())
    result["games_checked"] = int(sum(len(load(*k.split("/"))[0]) for k in runs))
    return result


def stage_selection(args, out: Path, source: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from nav_metrics import manifest, write_json
    from nav_pre_rl import _init_worker
    from nav_sets import load_development_set, nav_root

    started = time.perf_counter()
    plan = check_plan(out)
    match = json.loads((out / "calibration" / "match.json").read_text(encoding="utf-8"))
    if not match["all_ok"]:
        raise SystemExit("calibration match failed: no selection run")
    tau = json.loads((source / "threshold.json").read_text(encoding="utf-8"))["tau"]
    sel = out / "selection"
    sel.mkdir(exist_ok=True)
    pairs = load_development_set("selection")
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.rankers,)) as pool:
        run(pool, pairs, "first_click", tau, sel, check_paths=False)
    files = {"selection_set": nav_root() / "sets_v1" / "selection.npz", "threshold": source / "threshold.json",
             "calibration_match": out / "calibration" / "match.json", "analysis_plan": out / plan["file"]}
    write_json(sel / "manifest.json", manifest(files, {**vars(args), "code_sha256": code_hashes()}, started))
    print(f"Saved: {sel}")


def main(argv: list[str] | None = None) -> None:
    from nav_sets import nav_root

    parser = argparse.ArgumentParser(description="Fixed policies with the step-wise G1 core (no learning)")
    parser.add_argument("stage", choices=("calibration", "selection", "adapter", "audit"))
    parser.add_argument("--out", type=Path, help="audit: output JSON file")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rankers", default="rankers_v1")
    args = parser.parse_args(argv)
    out, source = nav_root() / VERSION, nav_root() / SOURCE
    if args.stage == "calibration":
        stage_calibration(args, out, source)
    elif args.stage == "adapter":
        stage_adapter(args, out, source)
    elif args.stage == "audit":
        from nav_metrics import write_json

        if args.out is None or args.out.exists():
            raise SystemExit("audit needs a new --out file")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result = audit_saved(out, source)
        result["code_sha256"] = code_hashes()
        write_json(args.out, result)
        print(f"all ok: {result['all_ok']} ({result['games_checked']} games); saved: {args.out}")
    else:
        stage_selection(args, out, source)


if __name__ == "__main__":
    main()
