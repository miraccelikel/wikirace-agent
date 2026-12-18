"""B, B' and C selectors on the session 13 training states (P4.1, session 19B). R0 only; no selection data, no R2,
no GPU, no games.

The two proposals are those of PPO-Full v1 inside H1: a0 = N4's first, a1 = the Bilge first inside N4's top 10 (ties:
ranking order); an agreement advances automatically. The selectors decide only at disagreements, from the 12 free
observation fields of nav_env.FEATURES (raw, unscaled; every scale is a positive division or log1p, both monotone,
so tree splits are unaffected). No id, seed, teacher action, BFS distance, label or R1/R2 field enters them.

- B   LightGBM binary, label 1 if only a1 reduces the remaining distance by one, 0 if only a0 does; other
      disagreements unlabeled (13's b_label).
- B'  the same model and settings, label 1 if a1 is strictly closer, 0 if a0 is; equal distances unlabeled;
      unreachable counts as farthest, never as a small number (13's b_prime_label).
- C_s one depth-3 decision tree per frozen PPO seed s, imitating that seed's own actions at its disagreements.

Weights per model and part: the model's labeled rows of a task (the three seeds together for B / B'; one seed for
C_s) share the task's total weight SCALE = train rows / train tasks of that model (mean training weight 1); the
same SCALE on the stop part. Decision: a1 only if p > 0.5, else a0 (a tie gives a0).
Parts are 13's target split (560 / 80 / 160): train fits, stop only for early stopping of B and B', inner only for
the inner validation; nothing is tuned on inner.

    python -m nav_selectors verify     # 13 identities, counts, the 12 fields, proposals and ties
    python -m nav_selectors register   # settings.json, before any model is trained
    python -m nav_selectors train      # B, B', C0-C2; saved, reloaded, decisions compared
    python -m nav_selectors evaluate   # inner validation
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from nav_env import FEATURES
from nav_r0_pools import sha256, write_json
from nav_training_states import b_label, b_prime_label

OUT = ("v2_local", "19")
PARTS = ("train", "stop", "inner")
SEEDS = (0, 1, 2)
MODELS = ("B", "B_prime", "C0", "C1", "C2")
EXPECTED = {"states": 277201, "b_labeled": 55235, "b_prime_extra": 31809, "b_prime_labeled": 87044,
            "parts_targets": (560, 80, 160)}
PPO_SHA = {0: "3bcf3f77", 1: "9d5f88dd", 2: "ba03b7c1"}
N4_SHA = "f02cecbb109fdc7168a9720a8faf23c0fdd72d76dc9aefa032925a6a6e1cb094"
PARAMS = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05, "num_leaves": 63,
          "min_data_in_leaf": 100, "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 1.0, "deterministic": True, "force_row_wise": True, "verbose": -1, "seed": 0,
          "num_threads": 8}
ROUNDS, EARLY_STOP = 3000, 50
TREE = {"max_depth": 3, "random_state": 0, "criterion": "gini", "splitter": "best", "min_samples_leaf": 1,
        "class_weight": None}
THRESHOLD = 0.5
BOOTSTRAP = {"reps": 2000, "seed": 0}
TOL = 1e-5


def nav_dir() -> Path:
    from nav_sets import nav_root

    return nav_root()


def out_dir() -> Path:
    return nav_dir().joinpath(*OUT)


def dir13() -> Path:
    return nav_dir() / "v2_local" / "13"


# ---------------------------------------------------------------- pure helpers

def proposals(top_nodes: np.ndarray, top_bilge: np.ndarray, n_cand: np.ndarray) -> np.ndarray:
    """a1 index: the first maximum of the Bilge similarity among the n_cand ranked candidates (ties: ranking order)."""
    b = np.where(np.arange(top_bilge.shape[1]) < n_cand[:, None], top_bilge, -np.inf)
    return np.argmax(b, axis=1)


def target_parts(targets: np.ndarray, part: np.ndarray) -> dict:
    """target -> set of parts its rows fall in (a valid split has exactly one part per target)."""
    out: dict = {}
    for t, p in zip(np.asarray(targets).tolist(), np.asarray(part).tolist(), strict=True):
        out.setdefault(t, set()).add(p)
    return out


def labels(d_current, d_top, a1) -> dict:
    """B and B' labels of every state from the true distances of a0 (rank 0) and a1 (label only, never a feature)."""
    rows = np.arange(len(a1))
    d0, d1 = d_top[:, 0], d_top[rows, a1]
    return {"B": b_label(d_current, d0, d1), "B_prime": b_prime_label(d0, d1)}


def task_weights(task: np.ndarray, scale: float) -> np.ndarray:
    """Every task's rows share the total weight scale equally."""
    _u, inv, counts = np.unique(task, return_inverse=True, return_counts=True)
    return scale / counts[inv]


def decide(p: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """a1 (1) only if p > threshold; a tie or less gives a0 (0)."""
    return (np.asarray(p) > threshold).astype(np.int8)


def accuracy(pred, y, w=None) -> float:
    w = np.ones(len(y)) if w is None else w
    return float(((pred == y) * w).sum() / w.sum()) if len(y) else float("nan")


def confusion(pred, y, w=None) -> list:
    """[[true 0 -> pred 0, true 0 -> pred 1], [true 1 -> pred 0, true 1 -> pred 1]]."""
    w = np.ones(len(y)) if w is None else w
    return [[float(w[(y == t) & (pred == p)].sum()) for p in (0, 1)] for t in (0, 1)]


def tree_to_dict(tree) -> dict:
    """Portable copy of a fitted sklearn tree (no pickle)."""
    t = tree.tree_
    return {"children_left": t.children_left.tolist(), "children_right": t.children_right.tolist(),
            "feature": t.feature.tolist(), "threshold": t.threshold.tolist(),
            "value": t.value[:, 0, :].tolist(), "classes": tree.classes_.tolist()}


def tree_proba(d: dict, x: np.ndarray) -> np.ndarray:
    """P(class 1) from a tree_to_dict copy (x <= threshold goes left, as in sklearn); no missing values allowed."""
    if np.isnan(x).any():
        raise ValueError("missing values are not supported by the portable tree")
    left, right = np.asarray(d["children_left"]), np.asarray(d["children_right"])
    feat, thr = np.asarray(d["feature"]), np.asarray(d["threshold"])
    value = np.asarray(d["value"], dtype=np.float64)
    node = np.zeros(len(x), dtype=np.int64)
    while True:
        inner = left[node] != -1
        if not inner.any():
            break
        i = np.flatnonzero(inner)
        go_left = x[i, feat[node[i]]] <= thr[node[i]]
        node[i] = np.where(go_left, left[node[i]], right[node[i]])
    v = value[node]
    v = v / v.sum(axis=1, keepdims=True)
    return v[:, list(d["classes"]).index(1)] if 1 in d["classes"] else np.zeros(len(x))


# ---------------------------------------------------------------- data

def load13(check: bool = True) -> dict:
    """13's records with chunk hashes checked against its manifest, plus per-state task / part / target arrays."""
    from nav_training_states import load_records

    manifest = json.loads((dir13() / "manifest.json").read_text(encoding="utf-8"))
    if check:
        bad = [n for n, e in manifest["chunks"].items() if sha256(dir13() / "chunks" / f"{n}.npz") != e["sha256"]]
        if bad:
            raise SystemExit(f"13 chunk hashes differ: {bad[:5]}")
    rec = load_records(dir13())
    with np.load(dir13() / "sample.npz") as z:
        sample = {k: z[k] for k in z.files}
    from nav_training_states import KEY_FIELDS

    keys = {n: rec["keys"][:, i].astype(np.int64) for i, n in enumerate(KEY_FIELDS)}
    task = keys["game"]
    return {"rec": rec, "keys": keys, "task": task, "part": sample["part"][task].astype(np.int64),
            "target": sample["targets"][task], "sample": sample, "manifest": manifest}


def features(rec: dict) -> np.ndarray:
    """The 12 observation fields in nav_env.FEATURES order (raw); nothing else."""
    x = np.asarray(rec["raw"], dtype=np.float64)
    if x.shape[1] != len(FEATURES):
        raise ValueError("unexpected observation width")
    return x


def datasets(d: dict) -> dict:
    """Per model: mask of labeled disagreement rows, labels and task keys (C: one seed only)."""
    keys = d["keys"]
    dis = keys["agree"] == 0
    lab = labels(d["rec"]["label_d_current"].astype(np.int64), d["rec"]["label_d_top"].astype(np.int64),
                 keys["a1"])
    out = {}
    for m in ("B", "B_prime"):
        mask = dis & (lab[m] >= 0)
        out[m] = {"mask": mask, "y": lab[m].astype(np.int8), "task": d["task"]}
    for s in SEEDS:
        mask = dis & (keys["seed"] == s)
        out[f"C{s}"] = {"mask": mask, "y": keys["action"].astype(np.int8), "task": d["task"]}
    out["_labels"] = lab
    return out


def part_weights(ds: dict, part: np.ndarray) -> tuple[np.ndarray, float, dict]:
    """Weights of one model in every part with the train scale; task sums checked."""
    m, task = ds["mask"], ds["task"]
    train = m & (part == 0)
    scale = train.sum() / len(np.unique(task[train]))
    w = np.zeros(len(m))
    checks = {}
    for p in range(3):
        sel = m & (part == p)
        if sel.any():
            w[sel] = task_weights(task[sel], scale)
            sums = np.bincount(np.unique(task[sel], return_inverse=True)[1], weights=w[sel])
            checks[PARTS[p]] = {"rows": int(sel.sum()), "tasks": int(len(sums)),
                                "max_abs_dev_from_scale": float(np.abs(sums - scale).max()),
                                "total": float(w[sel].sum())}
    return w, float(scale), checks


# ---------------------------------------------------------------- stages

def stage_verify() -> None:
    started = time.perf_counter()
    d = load13()
    rec, keys, part = d["rec"], d["keys"], d["part"]
    n = len(part)
    errors, out = [], {"states": int(n)}
    if n != EXPECTED["states"]:
        errors.append(f"states {n} != {EXPECTED['states']}")
    # identities against the preregistration
    ids = d["manifest"]["identities"]
    ppo = {int(s): v for s, v in ids["ppo_models"].items()} if isinstance(ids["ppo_models"], dict) else {}
    out["ppo_models"] = ids["ppo_models"]
    for s, prefix in PPO_SHA.items():
        sha = (ppo.get(s) or {}).get("sha256", "") if ppo else ""
        if not str(sha).startswith(prefix):
            errors.append(f"PPO seed {s} identity {str(sha)[:8]} != {prefix}")
    n4 = ids["n4"]["sha256"] if isinstance(ids["n4"], dict) else ids["n4"]
    if n4 != N4_SHA:
        errors.append("N4 identity differs")
    # split: whole targets in one part, sizes, no re-draw
    s = d["sample"]
    tp = target_parts(s["targets"], s["part"])
    split_ok = all(len(v) == 1 for v in tp.values())
    sizes = tuple(int(len(s[f"part_{p}"])) for p in PARTS)
    out["split"] = {"targets_one_part": split_ok, "targets_per_part": sizes,
                    "states_per_part": [int((part == p).sum()) for p in range(3)],
                    "state_part_matches_target": bool(np.array_equal(
                        part, np.array([next(iter(tp[t])) for t in d["target"].tolist()])))}
    if not split_ok or sizes != EXPECTED["parts_targets"] or not out["split"]["state_part_matches_target"]:
        errors.append("split check failed")
    # proposals and the 12 fields
    x = features(rec)
    f = {name: x[:, i] for i, name in enumerate(FEATURES)}
    n_cand = keys["n_cand"]
    a1 = keys["a1"]
    top_n4, top_b = rec["top_n4"].astype(np.float64), rec["top_bilge"].astype(np.float64)
    rows = np.arange(n)
    a1_re = proposals(rec["top_nodes"], rec["top_bilge"], n_cand)
    valid = np.arange(10) < n_cand[:, None]
    n4_sorted = np.all(np.where(valid[:, 1:], np.diff(np.where(valid, top_n4, 0), axis=1) <= 0, True), axis=1)
    b_order = [np.argsort(-rec["top_bilge"][i, :n_cand[i]], kind="stable") for i in range(n)]
    a0_rank = np.array([int(np.flatnonzero(o == 0)[0]) for o in b_order])
    gap12 = np.where(n_cand > 1, top_n4[:, 0] - top_n4[rows, np.minimum(1, n_cand - 1)], 0.0)
    field = {
        "estimate_finite_at_disagreements": bool(np.isfinite(f["estimate"][keys["agree"] == 0]).all()),
        "lr_gap12": float(np.abs(f["lr_gap12"] - gap12).max()),
        "lr_gap_a0_a1": float(np.abs(f["lr_gap_a0_a1"] - (top_n4[:, 0] - top_n4[rows, a1])).max()),
        "bilge_a0": float(np.abs(f["bilge_a0"] - top_b[:, 0]).max()),
        "bilge_a1": float(np.abs(f["bilge_a1"] - top_b[rows, a1]).max()),
        "bilge_gap": float(np.abs(f["bilge_gap"] - (f["bilge_a1"] - f["bilge_a0"])).max()),
        "a1_lr_rank_equals_a1": bool(np.array_equal(f["a1_lr_rank"], a1)),
        "a0_bilge_rank_mismatch": int((f["a0_bilge_rank"] != a0_rank).sum()),
        "first_click": bool(np.array_equal(f["first_click"], (keys["clicks"] == 0).astype(float))),
        "clicks": bool(np.array_equal(f["clicks"], keys["clicks"])),
        "n_links": bool(np.array_equal(f["n_links"], keys["n_links"])),
        "n_candidates": bool(np.array_equal(f["n_candidates"], n_cand)),
    }
    out["fields"] = {"order": list(FEATURES), "checks": field}
    for k in ("lr_gap12", "lr_gap_a0_a1", "bilge_a0", "bilge_a1", "bilge_gap"):
        if field[k] > TOL:
            errors.append(f"field {k} differs by {field[k]}")
    for k in ("estimate_finite_at_disagreements", "a1_lr_rank_equals_a1", "first_click", "clicks", "n_links",
              "n_candidates"):
        if not field[k]:
            errors.append(f"field check {k} failed")
    if field["a0_bilge_rank_mismatch"]:
        errors.append("a0_bilge_rank differs from the stable Bilge order")
    bilge_max_ties = np.array([int((rec["top_bilge"][i, :n_cand[i]] == rec["top_bilge"][i, :n_cand[i]].max()).sum())
                               for i in range(n)])
    out["proposals"] = {"a1_is_first_bilge_max": int((a1_re == a1).sum()), "n4_order_non_increasing": int(
        n4_sorted.sum()), "agree_iff_a1_is_0": bool(np.array_equal(keys["agree"] == 1, a1 == 0)),
        "ties": {"bilge_max_tied_states": int((bilge_max_ties > 1).sum()),
                 "bilge_max_tied_disagreements": int(((bilge_max_ties > 1) & (keys["agree"] == 0)).sum()),
                 "n4_first_two_tied": int(((n_cand > 1) & (top_n4[:, 0] == top_n4[rows, np.minimum(1, n_cand - 1)]))
                                          .sum())}}
    if out["proposals"]["a1_is_first_bilge_max"] != n or out["proposals"]["n4_order_non_increasing"] != n or \
            not out["proposals"]["agree_iff_a1_is_0"]:
        errors.append("proposal rule check failed")
    # labels and coverage
    ds = datasets(d)
    lab = ds["_labels"]
    dis = keys["agree"] == 0
    d_top = rec["label_d_top"].astype(np.int64)
    unreach = {"a0": int(((d_top[:, 0] == -1) & dis).sum()), "a1": int(((d_top[rows, a1] == -1) & dis).sum())}
    counts = {}
    for name, p in (("all", np.ones(n, bool)), *((PARTS[i], part == i) for i in range(3))):
        sel = dis & p
        b, bp = lab["B"][sel], lab["B_prime"][sel]
        counts[name] = {"disagreements": int(sel.sum()), "B_1": int((b == 1).sum()), "B_0": int((b == 0).sum()),
                        "B_unlabeled": int((b < 0).sum()), "B_prime_1": int((bp == 1).sum()),
                        "B_prime_0": int((bp == 0).sum()), "B_prime_equal": int((bp < 0).sum()),
                        "B_prime_extra": int(((bp >= 0) & (b < 0)).sum()),
                        "B_labeled_not_B_prime": int(((b >= 0) & (bp < 0)).sum())}
        dc = rec["label_d_current"].astype(np.int64)[sel]
        d0, d1 = d_top[sel, 0], d_top[rows[sel], a1[sel]]
        both_opt = (d0 == dc - 1) & (d1 == dc - 1)
        neither = (d0 != dc - 1) & (d1 != dc - 1)
        counts[name] |= {"both_optimal": int(both_opt.sum()), "neither_optimal": int(neither.sum()),
                         "neither_optimal_equal_distance": int((neither & (bp < 0)).sum()),
                         "teacher_a1": {str(s_): float(keys["action"][sel & (keys["seed"] == s_)].mean())
                                        for s_ in SEEDS}}
    out["labels"] = counts
    out["unreachable_at_disagreements"] = unreach
    a = counts["all"]
    if (a["B_1"] + a["B_0"], a["B_prime_extra"], a["B_prime_1"] + a["B_prime_0"], a["B_labeled_not_B_prime"]) != \
            (EXPECTED["b_labeled"], EXPECTED["b_prime_extra"], EXPECTED["b_prime_labeled"], 0):
        errors.append(f"label counts differ: {a}")
    out["coverage"] = {}
    for m in MODELS:
        msk = ds[m]["mask"]
        out["coverage"][m] = {PARTS[i]: {"rows": int((msk & (part == i)).sum()),
                                         "tasks_with_rows": int(len(np.unique(d["task"][msk & (part == i)]))),
                                         "tasks_without_rows": int(len(np.unique(d["task"][part == i])) - len(
                                             np.unique(d["task"][msk & (part == i)])))} for i in range(3)}
    out["errors"] = errors
    out["seconds"] = round(time.perf_counter() - started, 1)
    out["inputs"] = {"manifest_13": sha256(dir13() / "manifest.json"), "sample_13": sha256(dir13() / "sample.npz"),
                     "chunks_checked": len(d["manifest"]["chunks"])}
    out_dir().mkdir(parents=True, exist_ok=True)
    if errors:
        print("19 VERIFY FAILED:\n  " + "\n  ".join(errors), file=sys.stderr, flush=True)
        raise SystemExit(2)
    out = json.loads(json.dumps(out, default=float))
    path = out_dir() / "verify.json"
    if path.exists():  # never overwrite: a later re-run must reproduce the registered record (time aside)
        old = json.loads(path.read_text(encoding="utf-8"))
        same = {k: v for k, v in old.items() if k != "seconds"} == {k: v for k, v in out.items() if k != "seconds"}
        print(f"verify.json exists; re-run identical apart from time: {same}", flush=True)
        if not same:
            raise SystemExit(2)
    else:
        write_json(path, out)
    print(json.dumps({"ok": True, "labels_all": a, "coverage_train": {m: out["coverage"][m]["train"]
                                                                      for m in MODELS},
                      "ties": out["proposals"]["ties"], "unreachable": unreach}, default=float), flush=True)


def plan() -> dict:
    import lightgbm
    import sklearn

    return {
        "data": "13's training states (v2_local/13), hash-checked; train / stop / inner = 13's target split "
                "(560 / 80 / 160), not redrawn; whole targets in one part",
        "proposals": "a0 = N4 first, a1 = first Bilge maximum inside N4's top 10 (ranking order on ties); "
                     "agreement advances automatically; selectors act only at disagreements",
        "features": list(FEATURES),
        "features_note": "raw (unscaled) nav_env fields; no id, seed, teacher action, BFS distance, label, R1 or R2",
        "labels": {"B": "1 only a1 optimal (d - 1), 0 only a0 optimal; both / neither unlabeled",
                   "B_prime": "1 a1 strictly closer, 0 a0 strictly closer; equal unlabeled; unreachable = +inf",
                   "C_s": "PPO seed s's own action at its disagreements (1 = a1)"},
        "weights": "per model and part: a task's labeled rows (B / B': three seeds together; C_s: seed s) share the "
                   "total weight SCALE = train rows / train tasks of the model; same SCALE on stop",
        "lightgbm": {"params": PARAMS, "rounds": ROUNDS, "early_stopping": {"rounds": EARLY_STOP,
                                                                            "on": "stop part, weighted logloss"},
                     "version": lightgbm.__version__, "same_for": ["B", "B_prime"]},
        "tree": TREE | {"library": f"scikit-learn {sklearn.__version__} DecisionTreeClassifier "
                                   "(installed in the project venv, not a declared project dependency)",
                        "stopping": "none besides max_depth; trained on train only; stop part not used",
                        "storage": "portable JSON copy (tree_to_dict), reloaded with tree_proba"},
        "decision": f"a1 only if p > {THRESHOLD}; ties and below give a0 (B, B', C)",
        "inner_validation": {"B_rows": "B and B' models, all-a0 and all-a1 on the inner B rows",
                             "B_prime_extra_rows": "B' and B models and the constants on the rows only B' labels",
                             "C": "agreement with the own teacher; majority-class baseline (weighted train "
                                  "majority); seed-own inner disagreements",
                             "rates": "raw and task-weighted (each task total 1), confusion matrices, accuracy "
                                      "per true class, by remaining distance 2 / 3 / 4+",
                             "bootstrap": BOOTSTRAP | {"unit": "inner target",
                                                       "what": "model minus best constant, task-weighted"},
                             "not_used_for": "no setting, threshold or model choice depends on inner results"},
        "not_done": "no selection game, no selection data, no R2; fixed-state accuracy is not game performance"}


def stage_register() -> None:
    if not (out_dir() / "verify.json").exists():
        raise SystemExit("verify not done")
    path = out_dir() / "settings.json"
    record = {"plan": plan(), "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
              "code_sha256": sha256(Path(__file__).resolve()), "verify_sha256": sha256(out_dir() / "verify.json")}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["plan"] != json.loads(json.dumps(record["plan"])):
            raise SystemExit("settings.json differs: the settings are frozen")
        print("settings already registered and unchanged", flush=True)
        return
    write_json(path, record)
    print(f"registered {path} ({sha256(path)[:16]})", flush=True)


def _check_settings() -> None:
    path = out_dir() / "settings.json"
    if not path.exists() or json.loads(path.read_text(encoding="utf-8"))["plan"] != json.loads(json.dumps(plan())):
        raise SystemExit("19 settings not registered or changed")


def stage_train() -> None:
    import lightgbm as lgb
    from sklearn.tree import DecisionTreeClassifier, export_text

    _check_settings()
    started = time.perf_counter()
    (out_dir() / "models").mkdir(parents=True, exist_ok=True)
    if (out_dir() / "training.json").exists():
        raise FileExistsError(out_dir() / "training.json")
    d = load13()
    x = features(d["rec"])
    part = d["part"]
    ds = datasets(d)
    record = {"models": {}}
    # reload probe: all inner rows and a fixed sample of train rows (decisions compared in memory vs. on disk)
    rng = np.random.default_rng(0)
    probe = np.sort(np.r_[np.flatnonzero(part == 2), rng.choice(np.flatnonzero(part == 0), 20000, replace=False)])
    in_memory = {}
    for m in MODELS:
        t0 = time.perf_counter()
        y, msk = ds[m]["y"], ds[m]["mask"]
        w, scale, checks = part_weights(ds[m], part)
        tr, st = msk & (part == 0), msk & (part == 1)
        info = {"scale": scale, "weights": checks, "train_positive_share": float(y[tr].mean()),
                "train_weighted_positive_share": float((w[tr] * y[tr]).sum() / w[tr].sum())}
        if m in ("B", "B_prime"):
            train = lgb.Dataset(x[tr], label=y[tr].astype(np.float32), weight=w[tr], feature_name=list(FEATURES),
                                free_raw_data=False, params={"verbose": -1})
            stop = lgb.Dataset(x[st], label=y[st].astype(np.float32), weight=w[st], reference=train,
                               free_raw_data=False)
            evals: dict = {}
            booster = lgb.train(PARAMS, train, num_boost_round=ROUNDS, valid_sets=[stop], valid_names=["stop"],
                                callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False),
                                           lgb.record_evaluation(evals)])
            file = out_dir() / "models" / f"{m}.txt"
            booster.save_model(str(file), num_iteration=booster.best_iteration)
            info |= {"best_iteration": int(booster.best_iteration),
                     "stop_logloss": float(evals["stop"]["binary_logloss"][booster.best_iteration - 1]),
                     "feature_importance_gain": dict(zip(FEATURES, booster.feature_importance(
                         "gain", iteration=booster.best_iteration).tolist(), strict=True))}
            in_memory[m] = booster.predict(x[probe], num_iteration=booster.best_iteration)
        else:
            tree = DecisionTreeClassifier(**{k: v for k, v in TREE.items()})
            tree.fit(x[tr], y[tr], sample_weight=w[tr])
            file = out_dir() / "models" / f"{m}.json"
            file.write_text(json.dumps(tree_to_dict(tree)), encoding="utf-8")
            info |= {"rules": export_text(tree, feature_names=list(FEATURES), show_weights=True, decimals=4),
                     "leaves": int(tree.get_n_leaves()), "depth": int(tree.get_depth())}
            in_memory[m] = tree.predict_proba(x[probe])[:, list(tree.classes_).index(1)]
        info |= {"file": file.name, "sha256": sha256(file), "seconds": round(time.perf_counter() - t0, 1)}
        record["models"][m] = info
        print(f"{m}: {info.get('best_iteration', info.get('leaves'))}, scale {scale:.2f}, "
              f"{time.perf_counter() - t0:.1f} s", flush=True)
    # reload check: every saved model, loaded from disk, gives the in-memory model's decisions on the probe rows
    reload = {}
    for m in MODELS:
        p_disk = predict(m, x[probe])
        reload[m] = {"rows": int(len(probe)), "same_decisions": bool(np.array_equal(decide(p_disk),
                                                                                    decide(in_memory[m]))),
                     "max_abs_proba_diff": float(np.abs(p_disk - in_memory[m]).max()),
                     "a1_share": float(decide(p_disk).mean())}
    record["reload"] = reload
    if not all(v["same_decisions"] for v in reload.values()):
        raise SystemExit(f"reload check failed: {reload}")
    record |= {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha256": sha256(Path(__file__).resolve()),
               "settings_sha256": sha256(out_dir() / "settings.json"), "seconds": round(time.perf_counter() - started,
                                                                                         1)}
    write_json(out_dir() / "training.json", json.loads(json.dumps(record, default=float)))
    print(json.dumps({"reload": reload}), flush=True)


def predict(model: str, x: np.ndarray) -> np.ndarray:
    """P(a1) of a saved model (loaded from disk every call)."""
    if model in ("B", "B_prime"):
        import lightgbm as lgb

        return lgb.Booster(model_file=str(out_dir() / "models" / f"{model}.txt")).predict(x, num_threads=1)
    d = json.loads((out_dir() / "models" / f"{model}.json").read_text(encoding="utf-8"))
    return tree_proba(d, x)


def _block(pred, y, tw, consts: dict) -> dict:
    out = {"rows": int(len(y)), "tasks_weight_total": float(tw.sum()),
           "accuracy": {"raw": accuracy(pred, y), "task_weighted": accuracy(pred, y, tw)},
           "confusion": {"raw": confusion(pred, y), "task_weighted": confusion(pred, y, tw)},
           "per_true_class": {str(c): {"raw": accuracy(pred[y == c], y[y == c]),
                                       "task_weighted": accuracy(pred[y == c], y[y == c], tw[y == c])}
                              for c in (0, 1)},
           "class_share_a1": {"raw": float(y.mean()), "task_weighted": float((tw * y).sum() / tw.sum())},
           "predicted_a1": {"raw": float(pred.mean()), "task_weighted": float((tw * pred).sum() / tw.sum())}}
    for name, c in consts.items():
        out[f"const_{name}"] = {"raw": accuracy(np.full(len(y), c), y),
                                "task_weighted": accuracy(np.full(len(y), c), y, tw)}
    return out


def boot_diff(pred, const, y, tw, target_idx, n_targets, w) -> dict:
    """Task-weighted accuracy of the model minus a constant, resampling inner targets (shared draws)."""
    hit = ((pred == y).astype(float) - (const == y)) * tw
    num = np.bincount(target_idx, weights=hit, minlength=n_targets)
    den = np.bincount(target_idx, weights=tw, minlength=n_targets)
    reps = (w @ num) / (w @ den)
    return {"value": float(num.sum() / den.sum()), "ci95": np.percentile(reps, [2.5, 97.5]).tolist()}


def stage_evaluate() -> None:
    _check_settings()
    started = time.perf_counter()
    path = out_dir() / "inner_validation.json"
    if path.exists():
        raise FileExistsError(path)
    training = json.loads((out_dir() / "training.json").read_text(encoding="utf-8"))
    for m in MODELS:
        f = out_dir() / "models" / training["models"][m]["file"]
        if sha256(f) != training["models"][m]["sha256"]:
            raise SystemExit(f"model file changed: {f}")
    d = load13()
    x = features(d["rec"])
    part, task = d["part"], d["task"]
    ds = datasets(d)
    inner = part == 2
    targets = np.unique(d["target"][inner])
    t_idx = np.searchsorted(targets, d["target"])
    draws = np.random.default_rng(BOOTSTRAP["seed"]).integers(0, len(targets), (BOOTSTRAP["reps"], len(targets)))
    wmat = np.stack([np.bincount(r, minlength=len(targets)) for r in draws]).astype(np.float64)
    layer = np.minimum(d["rec"]["label_d_current"].astype(np.int64), 4)
    res = {}

    def tw_of(mask):
        return task_weights(task[mask], 1.0)

    p = {m: decide(predict(m, x)) for m in MODELS}
    # B rows (inner): B, B', constants
    for rows_name, mask in (("B_rows", ds["B"]["mask"] & inner),
                            ("B_prime_rows", ds["B_prime"]["mask"] & inner),
                            ("B_prime_extra_rows", ds["B_prime"]["mask"] & ~ds["B"]["mask"] & inner)):
        y = ds["B_prime" if rows_name != "B_rows" else "B"]["y"][mask]
        tw = tw_of(mask)
        block = {}
        for m in ("B", "B_prime"):
            block[m] = _block(p[m][mask], y, tw, {"a0": 0, "a1": 1})
            best = max((0, 1), key=lambda c: accuracy(np.full(len(y), c), y, tw))
            block[m]["minus_best_constant"] = boot_diff(p[m][mask], np.full(len(y), best), y, tw,
                                                        t_idx[mask], len(targets), wmat) | {"constant": best}
            block[m]["by_remaining"] = {str(L) if L < 4 else "4+": {
                "rows": int((layer[mask] == L).sum()),
                "accuracy_raw": accuracy(p[m][mask][layer[mask] == L], y[layer[mask] == L]),
                "const_a0_raw": accuracy(np.zeros(int((layer[mask] == L).sum())), y[layer[mask] == L])}
                for L in (2, 3, 4)}
        res[rows_name] = block
    # C: own teacher at the own seed's inner disagreements
    for s in SEEDS:
        m = f"C{s}"
        mask = ds[m]["mask"] & inner
        y = ds[m]["y"][mask]
        tw = tw_of(mask)
        tr = ds[m]["mask"] & (part == 0)
        wt, _sc, _ch = part_weights(ds[m], part)
        majority = int((wt[tr] * ds[m]["y"][tr]).sum() / wt[tr].sum() > 0.5)
        block = _block(p[m][mask], y, tw, {"majority": majority, "a0": 0, "a1": 1})
        block["majority_class"] = majority
        block["minus_majority"] = boot_diff(p[m][mask], np.full(len(y), majority), y, tw, t_idx[mask],
                                            len(targets), wmat)
        block["other_seeds_teacher_agreement_raw"] = {
            str(o): accuracy(p[m][ds[f"C{o}"]["mask"] & inner], ds[f"C{o}"]["y"][ds[f"C{o}"]["mask"] & inner])
            for o in SEEDS if o != s}
        res[m] = block
    unlabeled = {m: int(len(np.unique(task[inner])) - len(np.unique(task[ds[m]["mask"] & inner]))) for m in MODELS}
    record = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "inner_targets": int(len(targets)),
              "inner_tasks": int(len(np.unique(task[inner]))), "tasks_without_rows": unlabeled, "results": res,
              "training_sha256": sha256(out_dir() / "training.json"),
              "code_sha256": sha256(Path(__file__).resolve()), "seconds": round(time.perf_counter() - started, 1)}
    write_json(path, json.loads(json.dumps(record, default=float)))
    short = {k: {m: (round(v[m]["accuracy"]["task_weighted"], 4), round(v[m]["const_a0"]["task_weighted"], 4),
                     round(v[m]["const_a1"]["task_weighted"], 4)) for m in ("B", "B_prime")}
             for k, v in res.items() if k.endswith("rows")}
    short |= {m: (round(res[m]["accuracy"]["task_weighted"], 4), round(res[m]["const_majority"]["task_weighted"], 4))
              for m in ("C0", "C1", "C2")}
    print(json.dumps(short), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("verify", "register", "train", "evaluate"))
    args = parser.parse_args(argv)
    {"verify": stage_verify, "register": stage_register, "train": stage_train, "evaluate": stage_evaluate}[
        args.stage]()


if __name__ == "__main__":
    main(sys.argv[1:])
