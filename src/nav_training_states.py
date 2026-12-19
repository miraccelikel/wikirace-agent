"""Shared training-state records for P3 (H7, H8) and P4 (B, B', C), session 13.

See docs/3-ikinci-nesil/navigasyon-v2-onkayit.md, sections 3, 4 and 6.

Sample (preregistration option B, approved 18 December 2026):
- 800 targets of the Phase 4 training split that are in none of the PPO training pool, the targets of N4's
  (Phase 4) training pairs and the calibration set;
- 4 strata (d0 = 2, 3, 4, 5+), one start each, drawn with nav_pairs.stratified_draw and default_rng([20261218, 1]);
- the sorted targets are shuffled with default_rng([20261218, 2]) and split 70 / 10 / 20 % into train (560),
  stop (80) and inner validation (160);
- every task, step and PPO seed of a target stays in the target's part.

Games: the three frozen PPO-Full v1 policies chosen in the pilot (nav_ppo_confirm.PPO_MODELS) play every task once,
with deterministic CPU inference, through the engine of nav_ppo._eval_chunk. There is no update, no new seed, no
checkpoint search and no selection game.

Records (one chunk = 50 targets x 4 strata x one seed):
- R0 observation of every decision point, agreements included:
  - keys (seed, game, clicks, current, target, valid links);
  - N4's top 10 with scores and the Bilge similarities;
  - the two proposals (a0 = N4 first, a1 = Bilge first in the top 10) and the 12 raw free features of nav_env;
  - teacher: the PPO action, at disagreements only.
- Labels, kept apart (label_*): true distances of the current page and of the top 10, and the counts of optimal
  (d - 1) and direct (d(v, t) = 1) links among all valid links.
- R1, kept apart (r1_*): the valid links that appear in the target's own intro (t -> v, prose only, session 10).
- The valid candidates of H7 / H8 (about 335 per state) are not materialised. They are neighbors(current) minus the
  game's path prefix, with their labels in the target's distance vector (labels/distances.npz): shared keys.

    python -m nav_training_states draw     # option B sample and the 70/10/20 split; written once
    python -m nav_training_states play     # 3 seeds x 16 chunks; resumes from finished chunks
    python -m nav_training_states verify   # matching tests on the finished records
    python -m nav_training_states report   # counts and rates (nav_training_states_report)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from nav_r0_pools import sha256, working_set_mb, write_json

OUT = ("v2_local", "13")
SAMPLE = {"targets": 800, "per_stratum": 1, "seed": 20261218, "draw_stream": 1, "split_stream": 2}
PARTS = ("train", "stop", "inner")
PART_SIZES = (560, 80, 160)
N4_TRAIN_TARGETS = 3633  # unique targets of N4's Phase 4 training pairs (preregistration, section 4)
SEEDS = (0, 1, 2)
CHUNK_TARGETS = 50
WORKERS = 2
K = 10
GAME_FIELDS = ("seed", "game", "reached", "reason", "clicks", "forward_choices", "policy_steps", "model_calls",
               "a1_first", "a1_later", "first_action")
KEY_FIELDS = ("seed", "game", "clicks", "current", "target", "n_links", "n_cand", "agree", "a1", "action")
PAD_NODE, PAD_DIST = -1, -2  # top-10 padding; a true distance of -1 means unreachable


# ---------------------------------------------------------------- pure helpers

def option_b_targets(train: np.ndarray, *excluded: np.ndarray) -> np.ndarray:
    """Training-split targets in none of the excluded target sets (sorted, unique)."""
    out = np.unique(np.asarray(train))
    for e in excluded:
        out = np.setdiff1d(out, np.asarray(e))
    return out


def split_parts(targets: np.ndarray, rng: np.random.Generator, sizes=PART_SIZES) -> dict[str, np.ndarray]:
    """Shuffle the sorted unique targets once and cut them into the parts in PARTS order."""
    unique = np.unique(np.asarray(targets))
    if len(unique) != sum(sizes):
        raise ValueError(f"{len(unique)} targets, parts need {sum(sizes)}")
    order = rng.permutation(unique)
    bounds = np.r_[0, np.cumsum(sizes)]
    return {p: np.sort(order[a:b]) for p, a, b in zip(PARTS, bounds[:-1], bounds[1:], strict=True)}


def part_of(targets: np.ndarray, parts: dict[str, np.ndarray]) -> np.ndarray:
    """Part index (position in PARTS) of each target; -1 if in no part."""
    out = np.full(len(targets), -1, dtype=np.int8)
    for i, p in enumerate(PARTS):
        out[np.isin(targets, parts[p])] = i
    return out


def valid_links(graph, path_prefix) -> np.ndarray:
    """Links of the last page of path_prefix that are not on it (graph order): the candidate set of a state."""
    links = graph.neighbors(int(path_prefix[-1]))
    return links[~np.isin(links, np.asarray(path_prefix))]


def finite(d: np.ndarray) -> np.ndarray:
    """Distances with unreachable (-1) as +inf."""
    d = np.asarray(d, dtype=np.float64)
    return np.where(d < 0, np.inf, d)


def b_label(d_current, d0, d1) -> np.ndarray:
    """B: 1 if only a1 reduces the distance by one, 0 if only a0 does, -1 otherwise (both or neither)."""
    dc = np.asarray(d_current)
    ok0 = (np.asarray(d0) == dc - 1) & (dc > 0)
    ok1 = (np.asarray(d1) == dc - 1) & (dc > 0)
    return np.where(ok1 & ~ok0, 1, np.where(ok0 & ~ok1, 0, -1)).astype(np.int8)


def b_prime_label(d0, d1) -> np.ndarray:
    """B': 1 if a1 is strictly closer to the target, 0 if a0 is, -1 if equal (unreachable counts as farthest)."""
    f0, f1 = finite(d0), finite(d1)
    return np.where(f1 < f0, 1, np.where(f0 < f1, 0, -1)).astype(np.int8)


def chunk_slices(n_tasks: int, tasks_per_chunk: int) -> list[slice]:
    return [slice(a, min(a + tasks_per_chunk, n_tasks)) for a in range(0, n_tasks, tasks_per_chunk)]


def out_dir() -> Path:
    from nav_sets import nav_root

    return nav_root().joinpath(*OUT)


def save_npz(path: Path, arrays: dict) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


# ---------------------------------------------------------------- recording

class Recorder:
    """NavCore.on_choice hook: one row per decision point (agreements included), labels and R1 kept apart."""

    def __init__(self, graph, intro_indptr: np.ndarray, intro_indices: np.ndarray, k: int = K):
        self.graph, self.indptr, self.indices, self.k = graph, intro_indptr, intro_indices, k
        self.core = None
        self.seed = self.game = self.target = -1
        self.dist: np.ndarray | None = None
        self.dist_target = -1
        self.keys, self.top, self.n4, self.bilge, self.raw = [], [], [], [], []
        self.d_current, self.d_top, self.n_optimal, self.n_direct = [], [], [], []
        self.tv_nodes, self.tv_counts, self.tv_top = [], [], []
        self.paths: list[np.ndarray] = []

    def start_game(self, seed: int, game: int, target: int) -> None:
        self.seed, self.game, self.target = seed, game, target
        if self.dist_target != target:
            self.dist = self.graph.distances_to(target)
            self.dist_target = target

    def __call__(self, point) -> None:
        from nav_env import decision_features

        links = self.graph.neighbors(point.current)
        valid = links[~self.core.visited[links]]
        if len(valid) != point.n_links:
            raise RuntimeError("valid links do not match the decision point")
        d = self.dist
        dc = int(d[point.current])
        dv = d[valid]
        n = len(point.candidates)
        top = np.full(self.k, PAD_NODE, dtype=np.int32)
        top[:n] = point.candidates
        d_top = np.full(self.k, PAD_DIST, dtype=np.int8)
        d_top[:n] = d[point.candidates]
        n4 = np.full(self.k, np.nan, dtype=np.float32)
        n4[:n] = point.lr_scores
        bilge = np.full(self.k, np.nan, dtype=np.float32)
        bilge[:n] = point.bilge
        intro = self.indices[self.indptr[point.target]:self.indptr[point.target + 1]]
        tv = np.intersect1d(valid, intro)
        self.keys.append([self.seed, self.game, point.clicks, point.current, point.target, point.n_links, n,
                          int(point.agree), point.a1, -1])
        self.top.append(top)
        self.n4.append(n4)
        self.bilge.append(bilge)
        self.raw.append(decision_features(point))
        self.d_current.append(dc)
        self.d_top.append(d_top)
        self.n_optimal.append(int(np.sum(dv == dc - 1)) if dc > 0 else 0)
        self.n_direct.append(int(np.sum(dv == 1)))
        self.tv_nodes.append(tv.astype(np.int32))
        self.tv_counts.append(len(tv))
        self.tv_top.append(np.isin(top, tv) & (top >= 0))

    def set_action(self, point, action: int) -> None:
        row = self.keys[-1]
        if row[1] != self.game or row[2] != point.clicks or row[3] != point.current or row[7]:
            raise RuntimeError("the pending point is not the last recorded disagreement")
        row[9] = action

    def end_game(self, path) -> None:
        self.paths.append(np.asarray(path, dtype=np.int32))

    def arrays(self, games: list[list[int]]) -> dict[str, np.ndarray]:
        n = len(self.keys)
        lengths = [len(p) for p in self.paths]
        return {
            "games": np.asarray(games, dtype=np.int64).reshape(-1, len(GAME_FIELDS)),
            "path_offsets": np.r_[0, np.cumsum(lengths)].astype(np.int64),
            "path_nodes": np.concatenate(self.paths) if self.paths else np.empty(0, np.int32),
            "keys": np.asarray(self.keys, dtype=np.int32).reshape(n, len(KEY_FIELDS)),
            "top_nodes": np.asarray(self.top, dtype=np.int32).reshape(n, self.k),
            "top_n4": np.asarray(self.n4, dtype=np.float32).reshape(n, self.k),
            "top_bilge": np.asarray(self.bilge, dtype=np.float32).reshape(n, self.k),
            "raw": np.asarray(self.raw, dtype=np.float64).reshape(n, -1),
            "label_d_current": np.asarray(self.d_current, dtype=np.int8),
            "label_d_top": np.asarray(self.d_top, dtype=np.int8).reshape(n, self.k),
            "label_n_optimal": np.asarray(self.n_optimal, dtype=np.int16),
            "label_n_direct": np.asarray(self.n_direct, dtype=np.int16),
            "r1_tv_offsets": np.r_[0, np.cumsum(self.tv_counts)].astype(np.int64),
            "r1_tv_nodes": np.concatenate(self.tv_nodes) if self.tv_nodes else np.empty(0, np.int32),
            "r1_tv_top": np.asarray(self.tv_top, dtype=bool).reshape(n, self.k),
        }


def play_games(world: dict, decide, seed: int, games, starts, targets) -> dict[str, np.ndarray]:
    """Plays the tasks with decide(raw features) -> action at every disagreement; game rows as nav_ppo._eval_chunk."""
    from nav_env import NavCore, decision_features
    from nav_ppo import REASON_CODES

    rec = Recorder(world["graph"], world["intro_indptr"], world["intro_indices"])
    core = NavCore(world["graph"], world["ranking"], world["bilge"], world["phase4"], on_choice=rec)
    rec.core = core
    rows = []
    for g, s, t in zip(games, starts, targets, strict=True):
        rec.start_game(seed, int(g), int(t))
        calls = a1_first = a1_later = 0
        first = -1
        point = core.reset(int(s), int(t))
        while point is not None:
            action = int(decide(decision_features(point)))
            rec.set_action(point, action)
            calls += 1
            if point.clicks == 0:
                first = action
            if action == 1:
                a1_first += point.clicks == 0
                a1_later += point.clicks > 0
            point = core.step(action)
        rec.end_game(core.path)
        rows.append([seed, int(g), int(core.reached), REASON_CODES[core.reason], core.clicks, core.forward_choices,
                     core.policy_steps, calls, a1_first, a1_later, first])
    return rec.arrays(rows)


# ---------------------------------------------------------------- workers

_STATE: dict = {}


def _init_worker() -> None:
    import nav_ppo
    from nav_pre_rl import _WORLD

    nav_ppo._eval_init("rankers_v1", 1)  # N4, Bilge, Phase 4 estimate; torch with one thread
    with np.load(out_dir().parent / "10" / "intro_links.npz") as z:
        _WORLD["intro_indptr"], _WORLD["intro_indices"] = z["indptr"], z["indices"]
    _STATE["world"] = _WORLD


def _model(path: str):
    import nav_ppo

    if path not in nav_ppo._MODELS:
        from stable_baselines3 import PPO

        nav_ppo._MODELS[path] = PPO.load(path, device="cpu")
    return nav_ppo._MODELS[path]


def _play_chunk(task):
    from nav_env import observation

    seed, chunk, path, games, starts, targets = task
    t0 = time.perf_counter()
    model = _model(path)

    def decide(raw):
        action, _ = model.predict(observation(raw), deterministic=True)
        return int(action)

    arrays = play_games(_STATE["world"], decide, seed, games, starts, targets)
    return seed, chunk, arrays, time.perf_counter() - t0, working_set_mb()[1]


# ---------------------------------------------------------------- stages

def _identities() -> dict:
    from nav_ppo_confirm import N4_MODEL, PPO_MODELS
    from nav_sets import nav_root

    root = nav_root()
    pilot = root / "ppo_pilot_v1"
    choice = json.loads((pilot / "checkpoint_choice.json").read_text(encoding="utf-8"))
    models = {}
    for seed, (rel, expected) in PPO_MODELS.items():
        path = pilot / "seeds" / rel
        actual = sha256(path)
        info = choice["seeds"][str(seed)]
        if actual != expected or info["model_sha256"] != expected or \
                Path(info["model_path"]).resolve() != path.resolve():
            raise SystemExit(f"seed {seed}: the frozen model does not match the pilot's choice")
        models[str(seed)] = {"path": str(path), "sha256": actual}
    n4 = root / N4_MODEL[0] / N4_MODEL[1]
    if sha256(n4) != N4_MODEL[2]:
        raise SystemExit("N4 does not match its frozen identity")
    here = Path(__file__).resolve().parent
    return {"ppo_models": models, "n4": {"path": str(n4), "sha256": N4_MODEL[2]},
            "intro_links_sha256": sha256(out_dir().parent / "10" / "intro_links.npz"),
            "code_sha256": {f: sha256(here / f) for f in ("nav_training_states.py", "nav_env.py", "nav_ppo.py",
                                                         "nav_pre_rl.py", "nav_pairs.py")}}


def stage_draw() -> None:
    import training
    from nav_metrics import MAIN_STRATA
    from nav_pairs import stratified_draw
    from nav_ppo import load_npz_pairs, stop_targets
    from nav_rankers import ranker_dir
    from nav_sets import load_development_set, load_pairs, nav_root

    out = out_dir()
    if (out / "sample.npz").exists():
        raise SystemExit(f"{out / 'sample.npz'} already exists: the sample is frozen")
    started = time.perf_counter()
    graph, _articles, _info, meta, splits = training.load_trained("trwiki")
    root = nav_root()
    files = {"ppo_train_pool": root / "ppo_pilot_v1" / "train_pool.npz",
             "ppo_checkpoint_set": root / "ppo_pilot_v1" / "checkpoint_set.npz",
             "calibration": root / "pre_rl_v1" / "calibration" / "pairs.npz",
             "pilot": ranker_dir("pilot_v1") / "pairs.npz"}
    ppo_pool = load_npz_pairs(files["ppo_train_pool"])["targets"]
    checkpoint = load_npz_pairs(files["ppo_checkpoint_set"])["targets"]
    calibration = load_pairs(files["calibration"]).targets
    pilot = load_pairs(files["pilot"])
    selection = load_development_set("selection")
    # N4's training pairs: the first ("train") draw of training.split_pairs with the Phase 4 seed, regenerated in
    # memory exactly as nav_rankers.stage_train; only the training draw is generated
    n4_train = training.split_pairs(graph, splits, {"train": training.SIZES["train"]}, meta["seed"])["train"].targets
    n4_targets = np.unique(n4_train)
    if len(n4_targets) != N4_TRAIN_TARGETS:
        raise SystemExit(f"N4 training targets: {len(n4_targets)}, expected {N4_TRAIN_TARGETS}")
    stops = stop_targets(graph, splits, meta, selection, pilot)
    train = np.asarray(splits["train"])
    eligible = option_b_targets(train, ppo_pool, n4_targets, calibration)
    print(f"option B eligible targets: {len(eligible)}", flush=True)
    rng = np.random.default_rng([SAMPLE["seed"], SAMPLE["draw_stream"]])
    drawn = stratified_draw(graph, graph.largest_scc(), eligible, SAMPLE["targets"],
                            dict.fromkeys(MAIN_STRATA, SAMPLE["per_stratum"]), rng)
    p = drawn.pairs
    targets = np.unique(p.targets)
    parts = split_parts(targets, np.random.default_rng([SAMPLE["seed"], SAMPLE["split_stream"]]))
    task_part = part_of(p.targets, parts)
    others = {"ppo_train_pool": ppo_pool, "n4_train_pairs": n4_targets, "calibration": calibration,
              "ppo_checkpoint_set": checkpoint, "rankers_stop_pairs": stops, "pilot": pilot.targets,
              "selection": selection.targets}
    disjoint = {name: int(len(np.intersect1d(targets, t))) for name, t in others.items()}
    checks = {"targets_in_training_split": bool(np.isin(targets, train).all()),
              "targets_disjoint": all(v == 0 for v in disjoint.values()),
              "tasks": int(len(p.targets)), "unique_targets": int(len(targets)),
              "unique_pairs": int(len(set(zip(p.starts.tolist(), p.targets.tolist(), strict=True)))),
              "every_task_in_one_part": bool((task_part >= 0).all()),
              "parts_disjoint": int(sum(len(np.intersect1d(parts[a], parts[b]))
                                        for i, a in enumerate(PARTS) for b in PARTS[i + 1:]))}
    if not (checks["targets_in_training_split"] and checks["targets_disjoint"] and checks["every_task_in_one_part"]
            and checks["parts_disjoint"] == 0 and checks["unique_targets"] == SAMPLE["targets"]
            and checks["unique_pairs"] == len(p.targets)):
        raise SystemExit(f"sample checks failed: {checks} {disjoint}")
    # true distances of every target: labels only, stored apart from the observations
    (out / "labels").mkdir(parents=True, exist_ok=True)
    dist = np.stack([graph.distances_to(int(t)) for t in targets])
    if dist.max() > 127:
        raise SystemExit("distances do not fit int8")
    save_npz(out / "labels" / "distances.npz", {"targets": targets.astype(np.int32), "distances": dist.astype(np.int8)})
    save_npz(out / "sample.npz", {"starts": p.starts, "targets": p.targets, "distances": p.distances,
                                  "strata": drawn.strata, "part": task_part,
                                  **{f"part_{name}": t for name, t in parts.items()}})
    record = {"stage": "draw", "sample": SAMPLE, "parts": dict(zip(PARTS, PART_SIZES, strict=True)),
              "training_split_targets": int(len(train)),
              "excluded_targets": {"ppo_train_pool": int(len(np.unique(ppo_pool))),
                                   "n4_train_pairs": int(len(n4_targets)),
                                   "ppo_pool_and_n4": int(len(np.intersect1d(ppo_pool, n4_targets))),
                                   "calibration": int(len(np.unique(calibration))),
                                   "calibration_in_ppo_pool_or_n4": int(len(np.intersect1d(
                                       calibration, np.union1d(ppo_pool, n4_targets))))},
              "eligible_targets": int(len(eligible)), "draw": drawn.report, "checks": checks,
              "overlap_with_development_targets": disjoint,
              "files_sha256": {k: sha256(v) for k, v in files.items()},
              "outputs_sha256": {"sample": sha256(out / "sample.npz"),
                                 "distances": sha256(out / "labels" / "distances.npz")},
              "seconds": round(time.perf_counter() - started, 1)}
    write_json(out / "draw.json", record)
    print(json.dumps({k: record[k] for k in ("eligible_targets", "checks")}, ensure_ascii=False), flush=True)


def _manifest_path() -> Path:
    return out_dir() / "manifest.json"


def stage_play(workers: int = WORKERS) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    out = out_dir()
    with np.load(out / "sample.npz") as z:
        starts, targets = z["starts"], z["targets"]
    ids = _identities()
    ids["sample_sha256"] = sha256(out / "sample.npz")
    settings = {"k": K, "budget": 100, "chunk_targets": CHUNK_TARGETS, "torch_threads": 1, "deterministic": True,
                "device": "cpu", "workers": workers}
    path = _manifest_path()
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["identities"] != ids or {k: v for k, v in manifest["settings"].items() if k != "workers"} != \
                {k: v for k, v in settings.items() if k != "workers"}:
            raise SystemExit("identities or settings changed since the first run: start a new output directory")
    else:
        manifest = {"identities": ids, "settings": settings, "chunks": {}, "runs": []}
    (out / "chunks").mkdir(exist_ok=True)
    slices = chunk_slices(len(starts), CHUNK_TARGETS * 4)
    for sl in slices:
        if len(np.unique(targets[sl])) != CHUNK_TARGETS:
            raise SystemExit("a chunk must hold whole targets")
    jobs = []
    for seed in SEEDS:
        for c, sl in enumerate(slices):
            name = f"seed{seed}_chunk{c:02d}"
            file = out / "chunks" / f"{name}.npz"
            done = manifest["chunks"].get(name)
            if done and file.exists() and sha256(file) == done["sha256"]:
                continue
            games = np.arange(sl.start, sl.stop)
            jobs.append((seed, c, ids["ppo_models"][str(seed)]["path"], games.tolist(), starts[sl].tolist(),
                         targets[sl].tolist()))
    print(f"{len(jobs)} chunks to play ({len(SEEDS) * len(slices) - len(jobs)} already done)", flush=True)
    started = time.perf_counter()
    run = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "workers": workers, "chunks": []}
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        futures = [pool.submit(_play_chunk, j) for j in jobs]
        for f in as_completed(futures):
            seed, c, arrays, seconds, peak = f.result()
            name = f"seed{seed}_chunk{c:02d}"
            file = out / "chunks" / f"{name}.npz"
            save_npz(file, arrays)
            manifest["chunks"][name] = {"sha256": sha256(file), "seconds": round(seconds, 1),
                                        "games": int(len(arrays["games"])), "states": int(len(arrays["keys"])),
                                        "peak_worker_mb": round(peak, 1)}
            run["chunks"].append(name)
            write_json(path, manifest)
            print(f"  {name}: {len(arrays['keys'])} states, {seconds:.0f} s "
                  f"({time.perf_counter() - started:.0f} s elapsed)", flush=True)
    run["seconds"] = round(time.perf_counter() - started, 1)
    manifest["runs"].append(run)
    manifest["complete"] = len(manifest["chunks"]) == len(SEEDS) * len(slices)
    write_json(path, manifest)
    print(f"play: {run['seconds']} s, complete = {manifest['complete']}", flush=True)


def load_records(out: Path | None = None) -> dict[str, np.ndarray]:
    """All chunks concatenated in (seed, chunk) order; path and R1 offsets are rebased."""
    out = out or out_dir()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    names = sorted(manifest["chunks"])
    parts: dict[str, list] = {}
    path_base = tv_base = 0
    for name in names:
        file = out / "chunks" / f"{name}.npz"
        with np.load(file) as z:
            a = {k: z[k] for k in z.files}
        a["path_offsets"] = a["path_offsets"][:-1] + path_base
        a["r1_tv_offsets"] = a["r1_tv_offsets"][:-1] + tv_base
        path_base += len(a["path_nodes"])
        tv_base += len(a["r1_tv_nodes"])
        for k, v in a.items():
            parts.setdefault(k, []).append(v)
    rec = {k: np.concatenate(v) for k, v in parts.items()}
    rec["path_offsets"] = np.r_[rec["path_offsets"], path_base]
    rec["r1_tv_offsets"] = np.r_[rec["r1_tv_offsets"], tv_base]
    return rec


def stage_verify(n4_sample: int = 2000) -> None:
    import nav_ppo
    from nav_pre_rl import _WORLD

    out = out_dir()
    started = time.perf_counter()
    manifest = json.loads(_manifest_path().read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise SystemExit("play is not complete")
    for name, info in manifest["chunks"].items():
        if sha256(out / "chunks" / f"{name}.npz") != info["sha256"]:
            raise SystemExit(f"{name}: SHA-256 differs from the manifest")
    _init_worker()
    graph = _WORLD["graph"]
    rec = load_records(out)
    with np.load(out / "sample.npz") as z:
        sample = {k: z[k] for k in z.files}
    with np.load(out / "labels" / "distances.npz") as z:
        dist_targets, dist = z["targets"], z["distances"]
    row_of = {int(t): i for i, t in enumerate(dist_targets)}
    keys = {f: rec["keys"][:, i] for i, f in enumerate(KEY_FIELDS)}
    games = {f: rec["games"][:, i] for i, f in enumerate(GAME_FIELDS)}
    checks: dict = {}

    # 1. games: every (seed, task) once; outcome and path agree; states per game
    n_tasks = len(sample["starts"])
    checks["games_once"] = bool(np.array_equal(np.sort(games["seed"] * n_tasks + games["game"]),
                                               np.arange(len(SEEDS) * n_tasks)))
    gkey = games["seed"] * n_tasks + games["game"]
    skey = keys["seed"].astype(np.int64) * n_tasks + keys["game"]
    states_per_game = np.bincount(skey, minlength=len(SEEDS) * n_tasks)[gkey]
    disagree_per_game = np.bincount(skey[keys["agree"] == 0], minlength=len(SEEDS) * n_tasks)[gkey]
    checks["states_equal_forward_choices"] = bool(np.array_equal(states_per_game, games["forward_choices"]))
    checks["disagreements_equal_policy_steps"] = bool(np.array_equal(disagree_per_game, games["policy_steps"]))
    bad_paths = 0
    for i in range(len(games["game"])):
        path = rec["path_nodes"][rec["path_offsets"][i]:rec["path_offsets"][i + 1]]
        g = int(games["game"][i])
        ok = path[0] == sample["starts"][g] and len(path) - 1 == games["clicks"][i]
        ok &= (path[-1] == sample["targets"][g]) == bool(games["reached"][i])
        bad_paths += not ok
    checks["paths_consistent_with_games"] = bad_paths == 0
    # 2. every state: shared keys rebuild the candidate set; labels and R1 match the shared tables
    order = np.lexsort((keys["game"], keys["seed"]))
    game_row = {(int(s), int(g)): i for i, (s, g) in enumerate(zip(games["seed"], games["game"], strict=True))}
    mism = {"current_on_path": 0, "n_links": 0, "top_subset": 0, "label_d_current": 0, "label_d_top": 0,
            "label_counts": 0, "r1_tv": 0, "first_state_distance": 0, "teacher_action": 0, "part": 0}
    for i in order.tolist():
        s, g, c, cur, t = (int(keys[f][i]) for f in ("seed", "game", "clicks", "current", "target"))
        gi = game_row[(s, g)]
        path = rec["path_nodes"][rec["path_offsets"][gi]:rec["path_offsets"][gi + 1]]
        if c >= len(path) or path[c] != cur or t != sample["targets"][g]:
            mism["current_on_path"] += 1
            continue
        valid = valid_links(graph, path[:c + 1])
        n = int(keys["n_cand"][i])
        top = rec["top_nodes"][i, :n]
        mism["n_links"] += len(valid) != keys["n_links"][i]
        mism["top_subset"] += not np.isin(top, valid).all() or n != min(K, len(valid))
        d = dist[row_of[t]]
        dc = int(d[cur])
        mism["label_d_current"] += dc != rec["label_d_current"][i]
        mism["label_d_top"] += not np.array_equal(d[top], rec["label_d_top"][i, :n])
        dv = d[valid]
        mism["label_counts"] += (int(np.sum(dv == dc - 1)) != rec["label_n_optimal"][i]) or \
            (int(np.sum(dv == 1)) != rec["label_n_direct"][i])
        intro = _WORLD["intro_indices"][_WORLD["intro_indptr"][t]:_WORLD["intro_indptr"][t + 1]]
        tv = rec["r1_tv_nodes"][rec["r1_tv_offsets"][i]:rec["r1_tv_offsets"][i + 1]]
        mism["r1_tv"] += not np.array_equal(np.intersect1d(valid, intro), tv)
        if c == 0:
            mism["first_state_distance"] += dc != sample["distances"][g]
        agree = int(keys["agree"][i])
        mism["teacher_action"] += (keys["action"][i] == -1) != bool(agree)
        mism["part"] += sample["part"][g] < 0
    checks["state_mismatches"] = mism
    # 3. N4 top 10 and Bilge recomputed from the shared keys on a fixed sample of states
    rng = np.random.default_rng([SAMPLE["seed"], 3])
    picks = np.sort(rng.choice(len(keys["seed"]), min(n4_sample, len(keys["seed"])), replace=False))
    n4_bad = bilge_bad = 0
    for i in picks.tolist():
        s, g, c, cur, t = (int(keys[f][i]) for f in ("seed", "game", "clicks", "current", "target"))
        gi = game_row[(s, g)]
        path = rec["path_nodes"][rec["path_offsets"][gi]:rec["path_offsets"][gi + 1]]
        valid = valid_links(graph, path[:c + 1])
        scores = np.asarray(_WORLD["ranking"].title_scores(valid, t, cur, c), dtype=np.float64)
        top = valid[np.argsort(-scores, kind="stable")[:K]]
        n4_bad += not np.array_equal(top, rec["top_nodes"][i, :len(top)])
        b = np.asarray(_WORLD["bilge"].title_scores(top, t, cur, c), dtype=np.float32)
        bilge_bad += not np.array_equal(b, rec["top_bilge"][i, :len(top)]) or int(np.argmax(b)) != keys["a1"][i]
    checks["n4_recomputed"] = {"states": int(len(picks)), "top10_mismatches": n4_bad, "bilge_mismatches": bilge_bad}
    # 4. the locked evaluation path (nav_ppo._eval_chunk) on the first chunk of every seed
    eval_checks = {}
    for seed in SEEDS:
        path = manifest["identities"]["ppo_models"][str(seed)]["path"]
        _model(path)
        sl = chunk_slices(n_tasks, CHUNK_TARGETS * 4)[0]
        games_idx = list(range(sl.start, sl.stop))
        rows, decisions = nav_ppo._eval_chunk((path, "full", games_idx, sample["starts"][sl].tolist(),
                                               sample["targets"][sl].tolist()))
        mine = rec["games"][(games["seed"] == seed) & (games["game"] < sl.stop)]
        mine = mine[np.argsort(mine[:, 1])]
        theirs = np.asarray(rows, dtype=np.int64)
        theirs = theirs[np.argsort(theirs[:, 0])]
        sel = (keys["seed"] == seed) & (keys["game"] < sl.stop) & (keys["agree"] == 0)
        my_dec = np.stack([keys["game"][sel], keys["clicks"][sel], keys["action"][sel]], axis=1)
        their_dec = np.asarray(decisions)[:, :3].astype(np.int64)
        eval_checks[str(seed)] = {"games": int(len(theirs)),
                                  "game_rows_equal": bool(np.array_equal(mine[:, 1:], theirs)),
                                  "decisions_equal": bool(np.array_equal(
                                      my_dec[np.lexsort((my_dec[:, 1], my_dec[:, 0]))],
                                      their_dec[np.lexsort((their_dec[:, 1], their_dec[:, 0]))]))}
    checks["eval_chunk_match"] = eval_checks
    # 5. determinism: chunk 0 of seed 0 played again in this process, every array compared
    seed, sl = SEEDS[0], chunk_slices(n_tasks, CHUNK_TARGETS * 4)[0]
    model = _model(manifest["identities"]["ppo_models"][str(seed)]["path"])
    from nav_env import observation

    again = play_games(_STATE["world"], lambda raw: int(model.predict(observation(raw), deterministic=True)[0]),
                       seed, range(sl.start, sl.stop), sample["starts"][sl], sample["targets"][sl])
    with np.load(out / "chunks" / "seed0_chunk00.npz") as z:
        checks["replay_seed0_chunk00_identical"] = {k: bool(np.array_equal(z[k], again[k], equal_nan=True))
                                                    if z[k].dtype.kind == "f" else bool(np.array_equal(z[k], again[k]))
                                                    for k in z.files}
    passed = (checks["games_once"] and checks["states_equal_forward_choices"]
              and checks["disagreements_equal_policy_steps"] and checks["paths_consistent_with_games"]
              and all(v == 0 for v in mism.values()) and n4_bad == 0 and bilge_bad == 0
              and all(v["game_rows_equal"] and v["decisions_equal"] for v in eval_checks.values())
              and all(checks["replay_seed0_chunk00_identical"].values()))
    record = {"passed": bool(passed), "checks": checks, "seconds": round(time.perf_counter() - started, 1),
              "code_sha256": sha256(Path(__file__).resolve())}
    record = json.loads(json.dumps(record, default=int))  # numpy counters
    write_json(out / "verify.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit("verification failed")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("draw", "play", "verify", "report"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args(argv)
    out_dir().mkdir(parents=True, exist_ok=True)
    if args.stage == "draw":
        stage_draw()
    elif args.stage == "play":
        stage_play(args.workers)
    elif args.stage == "verify":
        stage_verify()
    else:
        from nav_training_states_report import stage_report

        stage_report()


if __name__ == "__main__":
    main(sys.argv[1:])
