"""Three studies before any RL experiment on the N4 reference (prompt 05; report
docs/2-navigasyon-v1/navigasyon-rl-oncesi.md).

The game is G1 of nav_game (no back move, 100 clicks, no peeking, the visible target clicked automatically) with the
frozen N4 reference C_lambdarank as the ranking: its top min(10, valid links) unvisited links are the candidates.
Two fixed actions at every decision:

- a0: the first candidate (the N4 reference itself);
- a1: the candidate with the highest Bilge similarity (candidate title against the target's intro, the
  "bilge" information of the earlier agents) within the same ten; ties keep the C_lambdarank order.

Policies: always a0, always a1, a single frozen threshold rule (a1 if a0 != a1 and the Phase 4 title regression
model's predicted remaining distance of the a0 candidate is <= tau, else a0) and a random control (a1 with a fixed
probability at disagreements). When a0 and a1 coincide the page gets one click and the decision is an agreement.
No policy sees BFS distances, the target's in-links or the intros of unvisited candidates; the true distances are
computed outside the policy, only for the diagnostic records.

    python -m nav_pre_rl register    # hashes the dated preregistration written before any new game
    python -m nav_pre_rl calibrate   # training targets only; plays a0, a1 and the percentile thresholds, freezes tau
    python -m nav_pre_rl selection   # the frozen rule, a0, a1 and the random control (3 seeds) on the selection set
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

VERSION = "pre_rl_v1"
REFERENCE = "C_lambdarank"
PREREGISTRATION = "preregistration_2026-12-16.md"
CALIBRATION = {"targets": 200, "generator": 60, "per_stratum": 1}
PERCENTILES = (10, 25, 50, 75, 90)
MAX_SUCCESS_LOSS = 0.02
RANDOM_SEEDS = (0, 1, 2)
RANDOM_STREAM = 71
K, BUDGET = 10, 100
DECISION_COLUMNS = ("game", "step", "d_current", "n_candidates", "agree", "a1_index", "estimate", "action",
                    "d_a0", "d_a1", "d_chosen", "good_in_pool")
CODE_FILES = ("nav_pre_rl.py", "nav_pre_rl_report.py", "nav_reward.py", "nav_game.py", "nav_rankers.py")


# --- Policies ----------------------------------------------------------------------------------------------------
class SwitchPolicy:
    """Chooses between a0 (first candidate) and a1 (best Bilge similarity among the candidates).

    mode: "a0", "a1", "threshold" (needs tau) or "random" (needs p and seed). The estimate is the Phase 4 title
    model's predicted remaining distance of the a0 candidate (its score is minus that distance, so the sign is
    flipped once here); it uses the same step count (clicks so far) as the rankers."""

    def __init__(self, bilge, phase4, mode: str, tau: float | None = None, p: float | None = None,
                 seed: int | None = None):
        if mode not in ("a0", "a1", "threshold", "random"):
            raise ValueError(f"unknown mode: {mode}")
        if mode == "threshold" and tau is None or mode == "random" and (p is None or seed is None):
            raise ValueError(f"{mode} needs its parameter")
        self.bilge, self.phase4, self.mode, self.tau, self.p, self.seed = bilge, phase4, mode, tau, p, seed
        self.rng = None
        self.last: tuple[int, float, bool, int] | None = None

    def start_game(self, game: int) -> None:
        if self.mode == "random":
            self.rng = np.random.default_rng([RANDOM_STREAM, self.seed, game])

    def __call__(self, state) -> int:
        candidates = state.candidates
        similarity = np.asarray(self.bilge.title_scores(candidates, state.target, state.current, state.clicks))
        a1 = int(np.argmax(similarity))  # first maximum: ties keep the reference order
        estimate = float(-self.phase4.title_scores(candidates[:1], state.target, state.current, state.clicks)[0])
        agree = a1 == 0
        if agree or self.mode == "a0":
            action = 0
        elif self.mode == "a1":
            action = a1
        elif self.mode == "threshold":
            action = a1 if estimate <= self.tau else 0
        else:
            action = a1 if self.rng.random() < self.p else 0
        self.last = (a1, estimate, agree, action)
        return action


class Recorder:
    """Passes the policy's action through unchanged and writes one diagnostic row per decision from the true BFS
    distances (computed here, outside the policy)."""

    def __init__(self, policy: SwitchPolicy, graph):
        self.policy, self.graph = policy, graph
        self.game = -1
        self.rows: list[list[float]] = []
        self._target, self._dist = -1, np.empty(0)

    def start_game(self, game: int) -> None:
        self.game = game
        self.policy.start_game(game)

    def __call__(self, state) -> int:
        action = self.policy(state)
        a1, estimate, agree, chosen = self.policy.last
        if chosen != action:
            raise RuntimeError("recorded action differs from the returned action")
        if state.target != self._target:
            dist = self.graph.distances_to(state.target).astype(np.float64)
            dist[dist < 0] = np.inf
            self._target, self._dist = state.target, dist
        d = self._dist[state.candidates]
        d_cur = self._dist[state.current]
        self.rows.append([self.game, state.clicks, d_cur, len(state.candidates), agree, a1, estimate, action,
                          d[0], d[a1], d[action], int(np.count_nonzero(d == d_cur - 1))])
        return action


# --- Workers -----------------------------------------------------------------------------------------------------
_WORLD: dict = {}


def _init_worker(version: str) -> None:
    import lightgbm as lgb

    import training
    from features import FeatureBuilder
    from nav_rankers import REPRESENTATIONS, RankerInformation, load_texts, ranker_dir

    graph, articles, phase4, _meta, _splits = training.load_trained("trwiki")
    texts = load_texts(REPRESENTATIONS["C"], articles)
    model = lgb.Booster(model_file=str(ranker_dir(version) / f"{REFERENCE}.txt"))
    ranking = RankerInformation(FeatureBuilder(graph, texts), model, "lambdarank")
    _WORLD.update(graph=graph, ranking=ranking, bilge=texts["bilge"], phase4=phase4)


def _play_chunk(task):
    from nav_game import play

    spec, games, starts, targets = task
    policy = SwitchPolicy(_WORLD["bilge"], _WORLD["phase4"], **spec)
    recorder = Recorder(policy, _WORLD["graph"])
    results = []
    for g, s, t in zip(games, starts, targets, strict=True):
        recorder.start_game(g)
        results.append(play(_WORLD["graph"], _WORLD["ranking"], recorder, s, t, "g1", BUDGET, K))
    return results, recorder.rows


def play_policy(pool, pairs, spec: dict, out: Path, name: str):
    """Plays every pair (tasks sorted by target so that workers reuse their BFS) and saves the games and the
    decision rows; an existing run is loaded and reused instead."""
    from nav_metrics import NavRecords

    games_file, decisions_file = out / f"{name}_games.npz", out / f"{name}_decisions.npz"
    if games_file.exists() and decisions_file.exists():
        print(f"  {name}: reusing the saved run", flush=True)
        with np.load(decisions_file) as z:
            return NavRecords.load(games_file), z["decisions"], True
    t0 = time.perf_counter()
    order = np.argsort(pairs.targets, kind="stable")
    games = order.tolist()
    starts, targets = pairs.starts[order].tolist(), pairs.targets[order].tolist()
    tasks = [(spec, games[i:i + 40], starts[i:i + 40], targets[i:i + 40]) for i in range(0, len(games), 40)]
    parts = list(pool.map(_play_chunk, tasks))
    played = [r for part in parts for r in part[0]]
    results = [None] * len(played)
    for i, r in zip(games, played, strict=True):
        results[i] = r
    records = NavRecords.from_results(results, pairs.distances)
    decisions = np.array([row for part in parts for row in part[1]], dtype=np.float64)
    records.save(games_file)
    np.savez_compressed(decisions_file, decisions=decisions, columns=np.array(DECISION_COLUMNS))
    print(f"  {name}: success {records.reached.mean():.3f}, decisions {len(decisions)}, "
          f"switches {int(records.deviations.sum())} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return records, decisions, False


def columns(decisions: np.ndarray) -> dict[str, np.ndarray]:
    return {c: decisions[:, i] for i, c in enumerate(DECISION_COLUMNS)}


# --- Threshold choice (training targets only) -----------------------------------------------------------------
def candidate_thresholds(decisions: np.ndarray) -> list[float]:
    """Percentiles of the estimate at the disagreement decisions of the always-a0 calibration routes; equal values
    are merged. An empty list (no disagreement) is a finding, not an error."""
    col = columns(decisions)
    values = col["estimate"][col["agree"] == 0]
    if values.size == 0:
        return []
    return sorted(set(float(v) for v in np.percentile(values, PERCENTILES)))


def choose_threshold(rows: list[dict], a0: dict, max_loss: float = MAX_SUCCESS_LOSS) -> dict | None:
    """rows: {"tau", "spl", "success", "switches"} of the finite thresholds; a0: the same for always a0. Eligible:
    success loss against a0 of at most max_loss; best stratum-equal SPL; exact ties: fewer switches, then the
    smaller tau. None means no eligible threshold (the safe fallback is always a0, reported separately)."""
    eligible = [r for r in rows if r["success"] >= a0["success"] - max_loss - 1e-12]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (-r["spl"], r["switches"], r["tau"]))


def summary_row(records, decisions) -> dict:
    from nav_metrics import MAIN_STRATA, spl, stratum

    labels = stratum(records.d)
    values = spl(records.reached, records.d, records.clicks)
    col = columns(decisions)
    disagreements = int((col["agree"] == 0).sum())
    switches = int(records.deviations.sum())
    return {"spl": float(np.mean([values[labels == s].mean() for s in MAIN_STRATA])),
            "success": float(np.mean([records.reached[labels == s].mean() for s in MAIN_STRATA])),
            "switches": switches, "disagreements": disagreements, "decisions": int(len(decisions)),
            "switch_rate_at_disagreements": switches / disagreements if disagreements else float("nan")}


# --- Stages --------------------------------------------------------------------------------------------------------
def code_hashes() -> dict[str, str]:
    from nav_metrics import sha256

    here = Path(__file__).resolve().parent
    return {f: sha256(here / f) for f in CODE_FILES if (here / f).exists()}


def git_head() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def stage_register(out: Path) -> None:
    from datetime import datetime

    from nav_metrics import sha256, write_json

    target = out / "preregistration.json"
    if target.exists():
        raise SystemExit(f"{target} already exists: the preregistration is recorded once")
    text = out / PREREGISTRATION
    if not text.exists():
        raise SystemExit(f"write {text} first")
    if (out / "calibration").exists() or (out / "selection").exists():
        raise SystemExit("games already exist: the preregistration must come first")
    write_json(target, {"file": text.name, "sha256": sha256(text), "recorded": datetime.now().isoformat(),
                        "git_head": git_head(), "code_sha256": code_hashes()})
    print(f"Preregistration recorded: {sha256(text)}")


def check_preregistration(out: Path) -> dict:
    from nav_metrics import sha256

    record = json.loads((out / "preregistration.json").read_text(encoding="utf-8"))
    if sha256(out / record["file"]) != record["sha256"]:
        raise SystemExit("the preregistration file changed after it was recorded")
    return record


def stage_calibrate(args, out: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor

    import datasets
    import training
    from nav_metrics import MAIN_STRATA, manifest, sha256, write_json
    from nav_pairs import stratified_draw
    from nav_sets import load_development_set, load_pairs, nav_root

    started = time.perf_counter()
    prereg = check_preregistration(out)
    if (out / "threshold.json").exists():
        raise SystemExit("the threshold is already frozen")
    cal = out / "calibration"
    cal.mkdir(exist_ok=True)
    graph, _articles, _info, meta, splits = training.load_trained("trwiki")
    pairs_file = cal / "pairs.npz"
    if pairs_file.exists():
        pairs = load_pairs(pairs_file)
    else:
        drawn = stratified_draw(graph, graph.largest_scc(), splits["train"], CALIBRATION["targets"],
                                dict.fromkeys(MAIN_STRATA, CALIBRATION["per_stratum"]),
                                np.random.default_rng([meta["seed"], CALIBRATION["generator"]]))
        pairs = drawn.pairs
        np.savez(pairs_file, starts=pairs.starts, targets=pairs.targets, distances=pairs.distances,
                 strata=drawn.strata)
        write_json(cal / "draw_report.json", drawn.report)
    selection = load_development_set("selection")
    targets = set(pairs.targets.tolist())
    # only the Phase 5 RL training pool; the Phase 5 evaluation and test pair files are not opened
    rl_pairs = sorted((nav_root().parent / "models" / "rl" / "pairs").glob("train_pool_*.npz"))

    def pair_set(p):
        return set(zip(p.starts.tolist(), p.targets.tolist(), strict=True))

    cal_pairs = pair_set(pairs)
    separation = {
        "targets_in_train_split": bool(targets <= set(splits["train"].tolist())),
        "targets_in_selection": len(targets & set(selection.targets.tolist())),
        "targets_in_validation_or_test": len(targets & (set(splits["validation"].tolist())
                                                        | set(splits["test"].tolist()))),
        "pairs_shared_with_phase5_rl_training_pool": {f.name: len(cal_pairs & pair_set(load_pairs(f)))
                                                   for f in rl_pairs},
    }
    if not separation["targets_in_train_split"] or separation["targets_in_selection"] \
            or separation["targets_in_validation_or_test"]:
        raise SystemExit(f"calibration targets leave the training split: {separation}")
    print(f"Calibration: {len(pairs)} pairs on {len(targets)} training targets", flush=True)
    table = {}
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.version,)) as pool:
        a0_records, a0_decisions, _ = play_policy(pool, pairs, {"mode": "a0"}, cal, "a0")
        table["a0"] = summary_row(a0_records, a0_decisions)
        thresholds = candidate_thresholds(a0_decisions)
        print(f"  thresholds from the disagreement percentiles {PERCENTILES}: {thresholds}", flush=True)
        a1_records, a1_decisions, _ = play_policy(pool, pairs, {"mode": "a1"}, cal, "a1")
        table["a1"] = summary_row(a1_records, a1_decisions)
        rows = []
        for i, tau in enumerate(thresholds):
            rec, dec, _ = play_policy(pool, pairs, {"mode": "threshold", "tau": tau}, cal, f"threshold_{i}")
            row = {"tau": tau, **summary_row(rec, dec)}
            rows.append(row)
            table[f"threshold_{i}"] = row
    chosen = choose_threshold(rows, table["a0"])
    frozen = {
        "preregistration_sha256": prereg["sha256"],
        "observation": "Phase 4 title regression model (models/title.txt): predicted remaining distance of the a0 "
                       "candidate = -title_scores(candidate, target, current page, clicks so far)",
        "rule": "a1 if a0 != a1 and estimate <= tau, else a0",
        "percentiles": list(PERCENTILES), "thresholds": thresholds, "calibration_table": table,
        "max_success_loss": MAX_SUCCESS_LOSS, "separation": separation,
        "chosen": chosen,
        "tau": None if chosen is None else chosen["tau"],
        "fallback_always_a0": chosen is None,
        "random_control_p": None if chosen is None else chosen["switch_rate_at_disagreements"],
        "reason": ("highest stratum-equal SPL among thresholds losing at most 2 percentage points of success "
                   "against always a0 on the calibration pairs; ties: fewer switches, then smaller tau")
        if chosen is not None else "no threshold kept the success loss within 2 percentage points",
    }
    write_json(out / "threshold.json", frozen)
    files = {"calibration_pairs": pairs_file, "reference_model": Path(_ranker_file(args.version)),
             "phase4_title_model": datasets.model_dir("trwiki") / "title.txt",
             "preregistration": out / prereg["file"]}
    write_json(cal / "manifest.json", manifest(files, {**vars(args), "calibration": CALIBRATION,
                                                       "split_seed": meta["seed"], "code_sha256": code_hashes(),
                                                       "git_head": git_head()}, started))
    print(f"Frozen: tau = {frozen['tau']}, threshold.json sha256 {sha256(out / 'threshold.json')}")


def _ranker_file(version: str) -> str:
    from nav_rankers import ranker_dir

    return str(ranker_dir(version) / f"{REFERENCE}.txt")


def check_reference_reproduced(records, decisions, version: str) -> dict:
    """Always a0 must replay the evaluated N4 reference exactly (success, clicks, decisions and the decision-time
    distances of every step)."""
    from nav_metrics import NavRecords
    from nav_rankers import ranker_dir

    root = ranker_dir(version)
    ref = NavRecords.load(root / f"selection_games_{REFERENCE}.npz")
    with np.load(root / f"selection_decisions_{REFERENCE}.npz") as z:
        ref_dec = {str(c): z["decisions"][:, i] for i, c in enumerate(z["decision_columns"])}
    col = columns(decisions)
    order_new = np.lexsort((col["step"], col["game"]))
    order_ref = np.lexsort((ref_dec["step"], ref_dec["game"]))
    checks = {
        "tasks": bool(np.array_equal(ref.task, records.task)),
        "reached": bool(np.array_equal(ref.reached, records.reached)),
        "clicks": bool(np.array_equal(ref.clicks, records.clicks)),
        "decisions": bool(np.array_equal(ref.decisions, records.decisions)),
        "decision_rows": len(order_new) == len(order_ref) and bool(
            np.array_equal(col["d_current"][order_new], ref_dec["d_current"][order_ref])
            and np.array_equal(col["d_a0"][order_new], ref_dec["d_first"][order_ref])),
    }
    if not all(checks.values()):
        raise SystemExit(f"always a0 does not reproduce the N4 reference: {checks}")
    return checks


def stage_selection(args, out: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from nav_metrics import manifest, sha256, write_json
    from nav_sets import load_development_set, nav_root

    started = time.perf_counter()
    prereg = check_preregistration(out)
    frozen = json.loads((out / "threshold.json").read_text(encoding="utf-8"))
    if frozen["preregistration_sha256"] != prereg["sha256"]:
        raise SystemExit("threshold.json belongs to another preregistration")
    sel = out / "selection"
    sel.mkdir(exist_ok=True)
    pairs = load_development_set("selection")
    runs = [("a0", {"mode": "a0"}), ("a1", {"mode": "a1"})]
    if not frozen["fallback_always_a0"]:
        runs.append(("threshold", {"mode": "threshold", "tau": frozen["tau"]}))
        runs += [(f"random_seed{s}", {"mode": "random", "p": frozen["random_control_p"], "seed": s})
                 for s in RANDOM_SEEDS]
    reproduced = None
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.version,)) as pool:
        for name, spec in runs:
            records, decisions, _ = play_policy(pool, pairs, spec, sel, name)
            if name == "a0":
                reproduced = check_reference_reproduced(records, decisions, args.version)
                print(f"  always a0 reproduces the N4 reference: {reproduced}", flush=True)
    files = {"selection_set": nav_root() / "sets_v1" / "selection.npz",
             "reference_model": Path(_ranker_file(args.version)),
             "reference_evaluation": nav_root() / args.version / "selection_eval.json",
             "threshold": out / "threshold.json", "preregistration": out / prereg["file"]}
    write_json(sel / "manifest.json", manifest(files, {**vars(args), "runs": dict(runs),
                                                       "reference_reproduced": reproduced,
                                                       "code_sha256": code_hashes(), "git_head": git_head()},
                                               started))
    print(f"Saved: {sel} (threshold.json sha256 {sha256(out / 'threshold.json')})")


def main(argv: list[str] | None = None) -> None:
    from nav_sets import nav_root

    parser = argparse.ArgumentParser(description="Studies before an RL experiment on the N4 reference")
    parser.add_argument("stage", choices=("register", "calibrate", "selection"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--version", default="rankers_v1", help="ranker version holding the N4 reference")
    args = parser.parse_args(argv)
    out = nav_root() / VERSION
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "register":
        stage_register(out)
    elif args.stage == "calibrate":
        stage_calibrate(args, out)
    else:
        stage_selection(args, out)


if __name__ == "__main__":
    main()
