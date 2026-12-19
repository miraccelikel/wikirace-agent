"""H7 and embedding-free H8 on the session 13 training states (P3.1, session 14). R1; no GPU, no N4+, no selection.

Every setting below is fixed by `register` before any model is trained or any inner-validation result is seen
(docs/3-ikinci-nesil/navigasyon-v2-onkayit.md, section 6; the user's addendum of 18 December 2026, items 15-20):

- Label y = 1[d(v, t) = 1] for every valid candidate of every recorded state. States with d >= 3 have no positive
  and stay in training. No class weight.
- Weights: task i (start-target pair; its states from the three PPO seeds together) with S_i recorded states;
  state j with K_ij valid candidates: w_ijk = SCALE / (S_i x K_ij). Every task sums to SCALE. SCALE is one constant,
  train rows / train tasks, so that the mean training weight is 1. This keeps LightGBM's leaf constraints
  (min_sum_hessian_in_leaf, min_data_in_leaf) in the regime of unweighted rows. The same SCALE applies to the stop
  part.
- Features, listed explicitly; no label, true distance, teacher action, task id or in-link enters them:
  - H7 without t -> v: N4's 10 title-level features (nav_rankers.title_columns of representation C);
  - H7: + t_to_v_intro, the candidate appears as a prose link in the target's own intro (session 10; t -> v only);
  - H8: H7 + the context of the edge (current page u -> candidate v) in u's own text, merged as fixed in
    CONTEXT_RULES below. Links without context or coming only from templates stay candidates (indicators, NaN).
- LightGBM binary: the Phase 4 / N4 base parameters, seed 0, deterministic, 8 threads, at most 3,000 rounds,
  early stopping (50) on the stop targets' weighted log loss. Same settings for every H7 / H8 version.
- Inner validation (160 targets): candidates ranked by score; ties keep the link order (stable). Correct candidate
  y_opt = 1[d(v, t) = d(s, t) - 1]. MRR of the first correct candidate (0 if there is none), Recall@2 and
  Recall@10 (at least one correct). States without a valid optimal candidate count as 0 and are counted apart.
  Layers d = 2, 3 and >= 4; within a layer every task weighs the same and its states equally. Paired differences
  with a target bootstrap (2,000 reps, seed 0). The reference is N4 scoring all valid candidates.

    python -m nav_h7_h8 register    # writes settings.json (refuses to change it later)
    python -m nav_h7_h8 edges       # per-edge context table from the session 10 index
    python -m nav_h7_h8 features    # feature, label and weight files per part (disk-backed), N4 check
    python -m nav_h7_h8 probe       # memory and time of LightGBM on a small slice, extrapolated
    python -m nav_h7_h8 train       # h7_no_tv, h7, h8 on train, early stopping on stop
    python -m nav_h7_h8 evaluate    # inner validation, paired differences, scoring cost
    python -m nav_h7_h8 bilge       # Bilge sample proposal: text counts and GPU time estimate (no GPU)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from nav_r0_pools import sha256, working_set_mb, write_json

OUT = ("v2_local", "14")
N4_FEATURES = ("tfidf_title_sim", "multilingual_title_sim", "berturk_title_sim", "bilge_title_sim",
               "tfidf_page_sim", "multilingual_page_sim", "berturk_page_sim", "bilge_page_sim", "log_degree", "step")
TV_FEATURE = "t_to_v_intro"
CONTEXT_FEATURES = ("occ_count", "occ_prose", "first_pos", "first_kind", "first_section_type",
                    "context_available", "text_missing", "template_arg_count")
ALL_FEATURES = (*N4_FEATURES, TV_FEATURE, *CONTEXT_FEATURES)
MODELS = {"h7_no_tv": N4_FEATURES, "h7": (*N4_FEATURES, TV_FEATURE), "h8": ALL_FEATURES}
CATEGORICAL = ("first_kind", "first_section_type")
APPENDIX_SECTIONS = ("kaynakça", "kaynaklar", "dış bağlantılar", "ayrıca bakınız", "notlar", "dipnotlar",
                     "konuyla ilgili yayınlar")
CONTEXT_RULES = {
    "occurrences": "[[...]] occurrences of v in u's own wikitext with kind prose, template, table, ref or caption "
                   "(session 10 LINK_KINDS); template_arg values are not link syntax and are counted apart",
    "occ_count": "number of such occurrences (repeats)",
    "occ_prose": "number of prose occurrences",
    "first_pos": "relative position (0-1) of the first prose occurrence in document order; NaN without prose",
    "first_kind": "kind code (0 prose, 1 template, 2 table, 3 ref, 4 caption) of the first occurrence in document "
                  "order; NaN without occurrence; categorical",
    "first_section_type": "section of the first occurrence: 0 intro (the page's lead), 1 appendix (title in "
                          "APPENDIX_SECTIONS after strip + lower), 2 other; NaN without occurrence; categorical",
    "context_available": "1 if some prose occurrence has a stored sentence, else 0",
    "text_missing": "1 if the graph edge has no occurrence in u's own link syntax (template expansion or "
                    "unresolved), else 0; such candidates are never dropped",
    "template_arg_count": "number of template parameter values naming v in u's text",
}
PARAMS = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05, "num_leaves": 63,
          "min_data_in_leaf": 100, "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 1.0, "deterministic": True, "force_row_wise": True, "verbose": -1, "seed": 0,
          "num_threads": 8}
ROUNDS, EARLY_STOP = 3000, 50
LAYERS = ("2", "3", "4+")
KS = (2, 10)
BOOTSTRAP = {"reps": 2000, "seed": 0}
WORKERS = 2
PARTS = ("train", "stop", "inner")


def settings() -> dict:
    return {"features": list(ALL_FEATURES), "models": {k: list(v) for k, v in MODELS.items()},
            "categorical": list(CATEGORICAL), "context_rules": CONTEXT_RULES,
            "appendix_sections": list(APPENDIX_SECTIONS), "params": PARAMS, "rounds": ROUNDS,
            "early_stopping": {"rounds": EARLY_STOP, "on": "stop part, weighted binary_logloss"},
            "label": "y = 1[d(v, t) = 1] over all valid candidates; no class weight; d >= 3 states kept",
            "weights": "w = SCALE / (S_i x K_ij); task = start-target pair, the three seeds' states together; "
                       "SCALE = train rows / train tasks (one constant, also used on stop)",
            "evaluation": {"correct": "y_opt = 1[d(v, t) = d(s, t) - 1]", "ranking": "score desc, stable link order",
                           "metrics": ["mrr", "recall_at_2", "recall_at_10"], "no_optimal": "counted as 0",
                           "layers": list(LAYERS), "aggregation": "tasks equal within a layer, states equal "
                           "within a task; d2+d3 summary = mean of the two layers",
                           "reference": "N4 (rankers_v1/C_lambdarank) on all valid candidates",
                           "bootstrap": BOOTSTRAP | {"unit": "inner target"}},
            "parts": {"train": "fit", "stop": "early stopping only", "inner": "inner validation only"}}


# ---------------------------------------------------------------- pure helpers

def section_type(is_intro: np.ndarray, titles: list[str]) -> np.ndarray:
    appendix = np.array([t.strip().lower() in APPENDIX_SECTIONS for t in titles], dtype=bool)
    return np.where(is_intro, 0, np.where(appendix, 1, 2)).astype(np.int8)


def context_table(n_nodes: int, edge_keys: np.ndarray, src, dst, kind, sec_type, sentence, pos, order) -> np.ndarray:
    """Per graph edge (sorted keys u * n + v) the CONTEXT_FEATURES, merged by CONTEXT_RULES."""
    src, dst = np.asarray(src, np.int64), np.asarray(dst, np.int64)
    kind, order = np.asarray(kind), np.asarray(order)
    keys = src * n_nodes + dst
    out = np.zeros((len(edge_keys), len(CONTEXT_FEATURES)), dtype=np.float32)
    out[:, [CONTEXT_FEATURES.index(c) for c in ("first_pos", "first_kind", "first_section_type")]] = np.nan
    col = {c: i for i, c in enumerate(CONTEXT_FEATURES)}

    def edge_rows(mask):
        k = keys[mask]
        p = np.searchsorted(edge_keys, k)
        p = np.minimum(p, len(edge_keys) - 1)
        hit = edge_keys[p] == k
        return np.flatnonzero(mask)[hit], p[hit]

    link = kind <= 4
    rows, e = edge_rows(link)
    np.add.at(out[:, col["occ_count"]], e, 1)
    first = np.lexsort((order[rows], e))  # by edge, then document order
    e_sorted = e[first]
    lead = np.r_[True, e_sorted[1:] != e_sorted[:-1]]
    r0 = rows[first][lead]
    out[e_sorted[lead], col["first_kind"]] = kind[r0]
    out[e_sorted[lead], col["first_section_type"]] = np.asarray(sec_type)[r0]
    prose = kind == 0
    rows, e = edge_rows(prose)
    np.add.at(out[:, col["occ_prose"]], e, 1)
    first = np.lexsort((order[rows], e))
    e_sorted = e[first]
    lead = np.r_[True, e_sorted[1:] != e_sorted[:-1]]
    out[e_sorted[lead], col["first_pos"]] = np.asarray(pos)[rows[first][lead]]
    has_sentence = np.zeros(len(edge_keys), dtype=bool)
    has_sentence[e[np.asarray(sentence)[rows] >= 0]] = True
    out[:, col["context_available"]] = has_sentence
    out[:, col["text_missing"]] = out[:, col["occ_count"]] == 0
    rows, e = edge_rows(kind == 5)
    np.add.at(out[:, col["template_arg_count"]], e, 1)
    return out


def candidate_rows(graph, path_prefix) -> tuple[np.ndarray, np.ndarray]:
    """(valid links in graph order, their global edge indices) of the last page of path_prefix."""
    u = int(path_prefix[-1])
    links = graph.neighbors(u)
    keep = ~np.isin(links, np.asarray(path_prefix))
    return links[keep], graph.indptr[u] + np.flatnonzero(keep)


def t_to_v(intro_indptr, intro_indices, target: int, candidates: np.ndarray) -> np.ndarray:
    """1 where the candidate is a prose link of the TARGET's own intro (t -> v); never v -> t."""
    return np.isin(candidates, intro_indices[intro_indptr[target]:intro_indptr[target + 1]]).astype(np.float32)


def base_weights(state_task: np.ndarray, task_states: np.ndarray, n_cand: np.ndarray) -> np.ndarray:
    """Per-candidate 1 / (S_i x K_ij), rows of each state consecutive."""
    per_state = 1.0 / (task_states[state_task].astype(np.float64) * n_cand)
    return np.repeat(per_state, n_cand)


def rank_metrics(scores: np.ndarray, correct: np.ndarray, offsets: np.ndarray, ks=KS) -> np.ndarray:
    """Per state: [reciprocal rank of the first correct candidate (0 if none), recall@k...]; stable ties."""
    out = np.zeros((len(offsets) - 1, 1 + len(ks)))
    for j in range(len(offsets) - 1):
        a, b = offsets[j], offsets[j + 1]
        c = correct[a:b]
        if not c.any():
            continue
        order = np.argsort(-scores[a:b], kind="stable")
        first = int(np.flatnonzero(c[order])[0]) + 1
        out[j, 0] = 1.0 / first
        for i, k in enumerate(ks):
            out[j, 1 + i] = first <= k
    return out


def layer_of(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d)
    return np.where(d >= 4, "4+", d.astype(str)).astype("<U2")


def task_mean(values: np.ndarray, task: np.ndarray, target: np.ndarray, mask: np.ndarray):
    """Per task mean of the masked states -> (task ids, their target, task means)."""
    t, inv = np.unique(task[mask], return_inverse=True)
    sums = np.zeros((len(t),) + values.shape[1:])
    np.add.at(sums, inv, values[mask])
    counts = np.bincount(inv, minlength=len(t))
    tgt = np.zeros(len(t), dtype=np.int64)
    tgt[inv] = target[mask]
    return t, tgt, sums / counts.reshape((-1,) + (1,) * (values.ndim - 1))


def bootstrap_targets(task_values: np.ndarray, task_target: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """Resample targets (with all their tasks); returns reps x columns of task means."""
    targets, inv = np.unique(task_target, return_inverse=True)
    sums = np.zeros((len(targets), task_values.shape[1]))
    np.add.at(sums, inv, task_values)
    counts = np.bincount(inv, minlength=len(targets)).astype(np.float64)
    rng = np.random.default_rng(seed)
    out = np.empty((reps, task_values.shape[1]))
    for r in range(reps):
        w = np.bincount(rng.integers(0, len(targets), len(targets)), minlength=len(targets))
        out[r] = (w @ sums) / (w @ counts)
    return out


def out_dir() -> Path:
    from nav_sets import nav_root

    return nav_root().joinpath(*OUT)


def states_dir() -> Path:
    return out_dir().parent / "13"


# ---------------------------------------------------------------- stages

def stage_register() -> None:
    out = out_dir()
    path = out / "settings.json"
    record = {"settings": settings(), "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
              "code_sha256": sha256(Path(__file__).resolve())}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["settings"] != record["settings"]:
            raise SystemExit("settings.json differs from the code: settings are frozen")
        print("settings already registered and unchanged", flush=True)
        return
    write_json(path, record)
    print(f"registered {path} ({sha256(path)[:16]})", flush=True)


def _check_settings() -> None:
    old = json.loads((out_dir() / "settings.json").read_text(encoding="utf-8"))
    if old["settings"] != settings():
        raise SystemExit("settings changed after registration")


def stage_edges() -> None:
    import glob

    import datasets
    from nav_text_index import unblob

    _check_settings()
    started = time.perf_counter()
    graph, _articles = datasets.load_graph("trwiki")
    n = graph.n_nodes
    edge_keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.indptr)) * n + graph.indices
    cols = {k: [] for k in ("src", "dst", "kind", "sec_type", "sentence", "pos", "order")}
    for f in sorted(glob.glob(str(out_dir().parent / "10" / "articles" / "article_*.npz"))):
        with np.load(f) as z:
            pages, stats = z["pages"], z["page_stats"]
            intro = dict(zip(pages.tolist(), stats[:, 6].tolist(), strict=True))
            titles = unblob(z["sec_title_data"], z["sec_title_offsets"])
            sec_page, sec_index = z["sec_page"], z["sec_index"]
            is_intro = np.array([intro[p] == i for p, i in zip(sec_page.tolist(), sec_index.tolist(), strict=True)])
            stype = section_type(is_intro, titles)
            lookup = dict(zip(zip(sec_page.tolist(), sec_index.tolist(), strict=True), stype.tolist(), strict=True))
            cols["src"].append(z["link_src"])
            cols["dst"].append(z["link_dst"])
            cols["kind"].append(z["link_kind"])
            cols["sec_type"].append(np.array([lookup[(s, i)] for s, i in zip(z["link_src"].tolist(),
                                                                              z["link_section"].tolist(),
                                                                              strict=True)], dtype=np.int8))
            cols["sentence"].append(z["link_sentence"])
            cols["pos"].append(z["link_pos"])
            cols["order"].append(z["link_order"])
    c = {k: np.concatenate(v) for k, v in cols.items()}
    table = context_table(n, edge_keys, c["src"], c["dst"], c["kind"], c["sec_type"], c["sentence"], c["pos"],
                          c["order"])
    np.save(out_dir() / "edge_context.npy", table)
    col = {k: i for i, k in enumerate(CONTEXT_FEATURES)}
    report = {"edges": int(len(edge_keys)), "text_rows": int(len(c["src"])),
              "text_missing_share": float(table[:, col["text_missing"]].mean()),
              "context_available_share": float(table[:, col["context_available"]].mean()),
              "with_prose_share": float((table[:, col["occ_prose"]] > 0).mean()),
              "repeated_share": float((table[:, col["occ_count"]] > 1).mean()),
              "first_section_type": {str(k): int((table[:, col["first_section_type"]] == k).sum()) for k in (0, 1, 2)},
              "first_kind": {str(k): int((table[:, col["first_kind"]] == k).sum()) for k in range(5)},
              "template_arg_only": int(((table[:, col["text_missing"]] == 1)
                                        & (table[:, col["template_arg_count"]] > 0)).sum()),
              "sha256": sha256(out_dir() / "edge_context.npy"), "seconds": round(time.perf_counter() - started, 1)}
    write_json(out_dir() / "edges.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


# --- features ---

_W: dict = {}


def _init_features() -> None:
    from nav_pre_rl import _WORLD, _init_worker

    _init_worker("rankers_v1")
    with np.load(out_dir().parent / "10" / "intro_links.npz") as z:
        _W["intro"] = (z["indptr"], z["indices"])
    with np.load(states_dir() / "labels" / "distances.npz") as z:
        _W["dist"] = dict(zip(z["targets"].tolist(), z["distances"], strict=True))
    _W["edges"] = np.load(out_dir() / "edge_context.npy", mmap_mode="r")
    with np.load(states_dir() / "sample.npz") as z:
        _W["part"] = z["part"]
    _W.update(graph=_WORLD["graph"], builder=_WORLD["ranking"].builder, n4=_WORLD["ranking"].model)


def _features_chunk(task):
    from nav_training_states import KEY_FIELDS

    name, base, task_states = task
    t0 = time.perf_counter()
    graph, builder, n4 = _W["graph"], _W["builder"], _W["n4"]
    with np.load(states_dir() / "chunks" / f"{name}.npz") as z:
        rec = {k: z[k] for k in z.files}
    keys = {f: rec["keys"][:, i] for i, f in enumerate(KEY_FIELDS)}
    game_row = {int(g): i for i, g in enumerate(rec["games"][:, 1])}
    by_part = {p: {k: [] for k in ("X", "state", "task", "dc", "n", "y_direct", "y_opt", "d_cand", "w", "n4", "node")}
               for p in PARTS}
    checks = {"n_links": 0, "n4_top10": 0, "n4_scores": 0}
    for j in range(len(keys["game"])):
        g, c, u, t = (int(keys[f][j]) for f in ("game", "clicks", "current", "target"))
        gi = game_row[g]
        path = rec["path_nodes"][rec["path_offsets"][gi]:rec["path_offsets"][gi + 1]]
        valid, edges = candidate_rows(graph, path[:c + 1])
        checks["n_links"] += len(valid) != keys["n_links"][j]
        x_n4 = builder.build(u, valid, t, c, "title")
        score = n4.predict(x_n4, num_threads=1)
        top = np.argsort(-score, kind="stable")[:10]
        n = int(keys["n_cand"][j])
        checks["n4_top10"] += not np.array_equal(valid[top], rec["top_nodes"][j, :n])
        checks["n4_scores"] += not np.array_equal(score[top].astype(np.float32), rec["top_n4"][j, :n])
        tv = t_to_v(*_W["intro"], t, valid)
        x = np.column_stack([x_n4, tv, np.asarray(_W["edges"][edges])]).astype(np.float32)
        d = _W["dist"][t]
        dc = int(d[u])
        dv = d[valid]
        b = by_part[PARTS[int(_W["part"][g])]]
        b["X"].append(x)
        b["state"].append(base + j)
        b["task"].append(g)
        b["dc"].append(dc)
        b["n"].append(len(valid))
        b["y_direct"].append((dv == 1).astype(np.int8))
        b["y_opt"].append(((dv == dc - 1) & (dc > 0)).astype(np.int8))
        b["d_cand"].append(dv.astype(np.int8))
        b["w"].append(np.full(len(valid), 1.0 / (task_states[g] * len(valid)), dtype=np.float64))
        b["n4"].append(score.astype(np.float32))
        b["node"].append(valid.astype(np.int32))
    out = {}
    for p, b in by_part.items():
        if not b["n"]:
            continue
        folder = out_dir() / "features" / p
        np.save(folder / f"{name}.npy", np.concatenate(b["X"]))
        meta = {"state": np.asarray(b["state"], np.int32), "task": np.asarray(b["task"], np.int16),
                "d_current": np.asarray(b["dc"], np.int8), "offsets": np.r_[0, np.cumsum(b["n"])].astype(np.int64),
                **{k: np.concatenate(b[k]) for k in ("y_direct", "y_opt", "d_cand", "w", "n4", "node")}}
        np.savez(folder / f"{name}_meta.npz", **meta)
        out[p] = {"states": len(b["n"]), "rows": int(sum(b["n"])),
                  "sha256": sha256(folder / f"{name}.npy"), "meta_sha256": sha256(folder / f"{name}_meta.npz")}
    checks = {k: int(v) for k, v in checks.items()}  # plain ints for JSON
    return name, out, checks, time.perf_counter() - t0, working_set_mb()[1]


def task_state_counts() -> np.ndarray:
    from nav_training_states import KEY_FIELDS

    m = json.loads((states_dir() / "manifest.json").read_text(encoding="utf-8"))
    counts = np.zeros(3200, dtype=np.int64)
    for name in sorted(m["chunks"]):
        with np.load(states_dir() / "chunks" / f"{name}.npz") as z:
            counts += np.bincount(z["keys"][:, KEY_FIELDS.index("game")], minlength=3200)
    return counts


def stage_features(workers: int = WORKERS) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    _check_settings()
    out = out_dir()
    for p in PARTS:
        (out / "features" / p).mkdir(parents=True, exist_ok=True)
    m13 = json.loads((states_dir() / "manifest.json").read_text(encoding="utf-8"))
    names = sorted(m13["chunks"])
    bases = np.r_[0, np.cumsum([m13["chunks"][n]["states"] for n in names])]
    task_states = task_state_counts()
    path = out / "features.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "inputs": {"states_manifest_sha256": sha256(states_dir() / "manifest.json"),
                   "edge_context_sha256": sha256(out / "edge_context.npy"),
                   "settings_sha256": sha256(out / "settings.json"), "code_sha256": sha256(Path(__file__).resolve())},
        "chunks": {}}
    jobs = [(n, int(bases[i]), task_states) for i, n in enumerate(names) if n not in manifest["chunks"]]
    print(f"{len(jobs)} feature chunks to build", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_init_features) as pool:
        for f in as_completed([pool.submit(_features_chunk, j) for j in jobs]):
            name, parts, checks, seconds, peak = f.result()
            manifest["chunks"][name] = {"parts": parts, "checks": checks, "seconds": round(seconds, 1),
                                        "peak_worker_mb": round(peak, 1)}
            write_json(path, manifest)
            print(f"  {name}: {checks} {seconds:.0f} s ({time.perf_counter() - started:.0f} s)", flush=True)
    manifest["task_states"] = {"min": int(task_states.min()), "median": float(np.median(task_states)),
                               "max": int(task_states.max()), "sum": int(task_states.sum())}
    manifest["complete"] = len(manifest["chunks"]) == len(names)
    manifest["checks_total"] = {k: int(sum(c["checks"][k] for c in manifest["chunks"].values()))
                                for k in ("n_links", "n4_top10", "n4_scores")}
    write_json(path, manifest)
    print(json.dumps(manifest["checks_total"]), flush=True)


# --- training data ---

def part_files(part: str) -> list[str]:
    m = json.loads((out_dir() / "features.json").read_text(encoding="utf-8"))
    return [n for n in sorted(m["chunks"]) if part in m["chunks"][n]["parts"]]


def load_meta(part: str, names=None, fields=None) -> dict:
    """Meta arrays of a part in file order; fields limits what is loaded (offsets are always loaded)."""
    folder = out_dir() / "features" / part
    names = names or part_files(part)
    parts: dict = {}
    row_base = 0
    for n in names:
        with np.load(folder / f"{n}_meta.npz") as z:
            a = {k: z[k] for k in z.files if fields is None or k in fields or k in ("offsets", "y_direct")}
        a["offsets"] = a["offsets"][:-1] + row_base
        row_base += len(a["y_direct"])
        for k, v in a.items():
            parts.setdefault(k, []).append(v)
    meta = {k: np.concatenate(v) for k, v in parts.items()}
    meta["offsets"] = np.r_[meta["offsets"], row_base]
    return meta


def _sequences(part: str, columns: list[int], names=None):
    import lightgbm as lgb

    class Columns(lgb.Sequence):
        batch_size = 1 << 16

        def __init__(self, file):
            self.x = np.load(file, mmap_mode="r")
            self.columns = columns

        def __getitem__(self, idx):
            return np.asarray(self.x[idx])[..., self.columns].astype(np.float64)  # exact; LightGBM needs double

        def __len__(self):
            return len(self.x)

    folder = out_dir() / "features" / part
    return [Columns(folder / f"{n}.npy") for n in (names or part_files(part))]


def scale_factor() -> tuple[float, dict]:
    meta = load_meta("train", fields=("task",))
    rows = len(meta["y_direct"])
    tasks = len(np.unique(meta["task"]))
    return rows / tasks, {"train_rows": rows, "train_tasks": tasks}


def task_sums(weights: np.ndarray, meta: dict) -> np.ndarray:
    """Total weight of each task (rows -> states -> tasks)."""
    n = np.diff(meta["offsets"])
    per_state = np.add.reduceat(weights, meta["offsets"][:-1]) if len(n) else np.zeros(0)
    t, inv = np.unique(meta["task"], return_inverse=True)
    return np.bincount(inv, weights=per_state, minlength=len(t))


def _dataset(part: str, model: str, scale: float, reference=None, names=None):
    import lightgbm as lgb

    columns = [ALL_FEATURES.index(f) for f in MODELS[model]]
    meta = load_meta(part, names, fields=("task", "state", "w"))
    w = (meta["w"] * scale).astype(np.float32)
    cat = [i for i, f in enumerate(MODELS[model]) if f in CATEGORICAL]
    ds = lgb.Dataset(_sequences(part, columns, names), label=meta["y_direct"].astype(np.float32), weight=w,
                     feature_name=list(MODELS[model]), categorical_feature=cat or "auto", reference=reference,
                     free_raw_data=True, params={"verbose": -1, "num_threads": PARAMS["num_threads"]})
    return ds, meta


def stage_probe(chunks: int = 2, rounds: int = 20) -> None:
    import lightgbm as lgb

    _check_settings()
    scale, info = scale_factor()
    names = part_files("train")[:chunks]
    started = time.perf_counter()
    before = working_set_mb()[0]
    train, meta = _dataset("train", "h8", scale, names=names)
    train.construct()
    built = time.perf_counter() - started
    after_build = working_set_mb()[0]
    t0 = time.perf_counter()
    booster = lgb.train(PARAMS, train, num_boost_round=rounds)
    per_round = (time.perf_counter() - t0) / rounds
    peak = working_set_mb()[1]
    rows = len(meta["y_direct"])
    full = info["train_rows"]
    ratio = full / rows
    record = {"probe_rows": rows, "train_rows": full, "chunks": names, "rounds": rounds,
              "dataset_seconds": round(built, 1), "seconds_per_round": round(per_round, 3),
              "working_set_mb": {"before": round(before), "after_dataset": round(after_build), "peak": round(peak)},
              "extrapolated": {"dataset_minutes": round(built * ratio / 60, 1),
                               "seconds_per_round": round(per_round * ratio, 2),
                               "minutes_for_1000_rounds": round(per_round * ratio * 1000 / 60, 1),
                               "dataset_mb": round((after_build - before) * ratio),
                               "peak_mb_linear": round(before + (peak - before) * ratio)},
              "feature_disk_gb": round(sum(p.stat().st_size for p in (out_dir() / "features").rglob("*.np*"))
                                       / 2**30, 2),
              "trees": booster.num_trees()}
    write_json(out_dir() / "probe.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def _progress(started: float, every: int = 50):
    """Callback: a log line every `every` rounds (time, stop loss, working set)."""
    def callback(env):
        if (env.iteration + 1) % every == 0:
            loss = env.evaluation_result_list[0][2] if env.evaluation_result_list else float("nan")
            print(f"    round {env.iteration + 1}: stop logloss {loss:.6f}, {time.perf_counter() - started:.0f} s, "
                  f"working set {working_set_mb()[0]:.0f} MB", flush=True)
    return callback


def stage_train(models=tuple(MODELS)) -> None:
    import lightgbm as lgb

    _check_settings()
    out = out_dir()
    (out / "models").mkdir(exist_ok=True)
    scale, info = scale_factor()
    record_path = out / "training.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {
        "scale": scale, "scale_rule": "train rows / train tasks", **info, "models": {}}
    for model in models:
        if model in record["models"]:
            print(f"{model}: already trained", flush=True)
            continue
        started = time.perf_counter()
        train, meta = _dataset("train", model, scale)
        sums = task_sums(meta["w"] * scale, meta)
        if not np.allclose(sums, scale, rtol=1e-9):
            raise SystemExit("task weights are not equal")
        stop, smeta = _dataset("stop", model, scale, reference=train)
        positives = {"train_rows": int(len(meta["y_direct"])), "train_positives": int(meta["y_direct"].sum()),
                     "train_states": int(len(meta["state"])),
                     "train_states_without_positive": int((np.add.reduceat(meta["y_direct"].astype(np.int64),
                                                                           meta["offsets"][:-1]) == 0).sum()),
                     "train_weighted_positive_share": float((meta["w"] * meta["y_direct"]).sum() / meta["w"].sum()),
                     "stop_rows": int(len(smeta["y_direct"])), "stop_positives": int(smeta["y_direct"].sum())}
        del meta, smeta
        evals: dict = {}
        booster = lgb.train(PARAMS, train, num_boost_round=ROUNDS, valid_sets=[stop], valid_names=["stop"],
                            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.record_evaluation(evals),
                                       _progress(started)])
        file = out / "models" / f"{model}.txt"
        booster.save_model(str(file), num_iteration=booster.best_iteration)
        record["models"][model] = {
            "features": list(MODELS[model]), "best_iteration": int(booster.best_iteration),
            "rounds_run": len(evals["stop"]["binary_logloss"]),
            "stop_logloss_best": float(min(evals["stop"]["binary_logloss"])), **positives,
            "weight_check": {"tasks": int(len(sums)), "max_abs_dev": float(np.abs(sums - scale).max())},
            "seconds": round(time.perf_counter() - started, 1), "peak_mb": round(working_set_mb()[1]),
            "sha256": sha256(file),
            "importance_gain": dict(zip(MODELS[model], booster.feature_importance("gain").round(1).tolist(),
                                        strict=True))}
        write_json(record_path, record)
        print(f"{model}: {record['models'][model]['best_iteration']} trees, "
              f"{record['models'][model]['seconds']} s", flush=True)
        del booster, train, stop


def stage_evaluate() -> None:
    import lightgbm as lgb

    _check_settings()
    out = out_dir()
    started = time.perf_counter()
    meta = load_meta("inner")
    names = part_files("inner")
    folder = out / "features" / "inner"
    boosters = {m: lgb.Booster(model_file=str(out / "models" / f"{m}.txt")) for m in MODELS}
    scores = {"n4": meta["n4"].astype(np.float64)}
    cost = {}
    for m, b in boosters.items():
        cols = [ALL_FEATURES.index(f) for f in MODELS[m]]
        parts = []
        t0 = time.perf_counter()
        for n in names:
            x = np.load(folder / f"{n}.npy", mmap_mode="r")
            parts.append(b.predict(np.asarray(x)[:, cols], num_threads=1))
        scores[m] = np.concatenate(parts)
        cost[m] = {"predict_seconds_1_thread": round(time.perf_counter() - t0, 1),
                   "ms_per_state": round((time.perf_counter() - t0) * 1000 / len(meta["state"]), 3)}
    correct = meta["y_opt"].astype(bool)
    offsets = meta["offsets"]
    has_opt = np.add.reduceat(correct.astype(np.int64), offsets[:-1]) > 0
    with np.load(states_dir() / "sample.npz") as z:
        task_target = z["targets"]
    task = meta["task"].astype(np.int64)
    target = task_target[task]
    layer = layer_of(meta["d_current"])
    per_model = {m: rank_metrics(s, correct, offsets) for m, s in scores.items()}
    order = ("n4", *MODELS)
    metric_names = ("mrr", *(f"recall_at_{k}" for k in KS))
    result: dict = {"states": int(len(task)), "tasks": int(len(np.unique(task))),
                    "targets": int(len(np.unique(target))), "layers": {}, "cost": cost}
    pairs = [("h7", "n4"), ("h7_no_tv", "n4"), ("h8", "n4"), ("h7", "h7_no_tv"), ("h8", "h7")]
    stacked = np.stack([per_model[m] for m in order], axis=1)  # states x models x metrics
    layer_task: dict = {}
    for name in (*LAYERS, "all"):
        mask = np.ones(len(task), bool) if name == "all" else layer == name
        t_ids, t_tgt, means = task_mean(stacked.reshape(len(task), -1), task, target, mask)
        layer_task[name] = (t_ids, t_tgt, means)
        point = means.mean(axis=0).reshape(len(order), len(metric_names))
        boot = bootstrap_targets(means, t_tgt, **BOOTSTRAP).reshape(-1, len(order), len(metric_names))
        entry = {"states": int(mask.sum()), "states_without_optimal": int((mask & ~has_opt).sum()),
                 "tasks": int(len(t_ids)),
                 "state_mean": {m: dict(zip(metric_names, stacked[mask, i].mean(axis=0).tolist(), strict=True))
                                for i, m in enumerate(order)},
                 "task_weighted": {m: dict(zip(metric_names, point[i].tolist(), strict=True))
                                   for i, m in enumerate(order)},
                 "paired": {}}
        for a, b in pairs:
            ia, ib = order.index(a), order.index(b)
            diff = point[ia] - point[ib]
            lo, hi = np.percentile(boot[:, ia] - boot[:, ib], [2.5, 97.5], axis=0)
            entry["paired"][f"{a}-{b}"] = {k: {"diff": float(diff[i]), "ci95": [float(lo[i]), float(hi[i])]}
                                           for i, k in enumerate(metric_names)}
        result["layers"][name] = entry
    # d2 + d3 equal-weighted summary (the N4+ threshold of session 17 uses this; no decision is taken here)
    t2, g2, m2 = layer_task["2"]
    t3, g3, m3 = layer_task["3"]
    p2, p3 = m2.mean(axis=0), m3.mean(axis=0)
    b2 = bootstrap_targets(m2, g2, **BOOTSTRAP)
    b3 = bootstrap_targets(m3, g3, **BOOTSTRAP)
    summary = (p2 + p3) / 2
    boot23 = ((b2 + b3) / 2).reshape(-1, len(order), len(metric_names))
    s = summary.reshape(len(order), len(metric_names))
    def paired23(a, b):
        ia, ib = order.index(a), order.index(b)
        out = {}
        for i, k in enumerate(metric_names):
            lo, hi = np.percentile(boot23[:, ia, i] - boot23[:, ib, i], [2.5, 97.5])
            out[k] = {"diff": float(s[ia, i] - s[ib, i]), "ci95": [float(lo), float(hi)]}
        return out

    result["d2_d3_equal"] = {"value": {m: dict(zip(metric_names, s[i].tolist(), strict=True))
                                       for i, m in enumerate(order)},
                             "paired": {f"{a}-{b}": paired23(a, b) for a, b in pairs}}
    result["seconds"] = round(time.perf_counter() - started, 1)
    write_json(out / "inner_validation.json", json.loads(json.dumps(result, default=float)))
    print(json.dumps(result["d2_d3_equal"], ensure_ascii=False)[:1500], flush=True)


def stage_bilge() -> None:
    """Counts of the texts a Bilge sample would embed (link sentences, section titles of visited pages)."""
    import glob

    from nav_text_index import unblob
    from nav_training_states import KEY_FIELDS

    out = out_dir()
    m13 = json.loads((states_dir() / "manifest.json").read_text(encoding="utf-8"))
    with np.load(states_dir() / "sample.npz") as z:
        part = z["part"]
        targets = z["targets"]
    pages_by_part: dict = {p: set() for p in PARTS}
    target_pages: dict = {}
    for name in sorted(m13["chunks"]):
        with np.load(states_dir() / "chunks" / f"{name}.npz") as z:
            k = z["keys"]
        for g, u in zip(k[:, KEY_FIELDS.index("game")].tolist(), k[:, KEY_FIELDS.index("current")].tolist(),
                        strict=True):
            pages_by_part[PARTS[int(part[g])]].add(u)
            target_pages.setdefault(int(targets[g]), set()).add(u)
    sent_of: dict = {}
    titles_of: dict = {}
    for f in sorted(glob.glob(str(out.parent / "10" / "articles" / "article_*.npz"))):
        with np.load(f) as z:
            texts = unblob(z["sent_text_data"], z["sent_text_offsets"])
            for p, t in zip(z["sent_page"].tolist(), texts, strict=True):
                sent_of.setdefault(p, []).append(t)
            for p, t in zip(z["sec_page"].tolist(), unblob(z["sec_title_data"], z["sec_title_offsets"]), strict=True):
                if t:
                    titles_of.setdefault(p, []).append(t)

    def count(pages) -> dict:
        s = {t for p in pages for t in sent_of.get(p, [])}
        h = {t for p in pages for t in titles_of.get(p, [])}
        chars = sum(len(t) for t in s)
        n = len(s) + len(h)
        return {"pages": len(pages), "sentences": len(s), "section_titles": len(h), "texts": n,
                "mean_sentence_chars": round(chars / max(len(s), 1), 1), "vectors_gib_bilge_fp16": round(
                    n * 2048 * 2 / 2**30, 2), "gpu_minutes_at_307_per_s": round(n / 307 / 60, 1),
                "gpu_minutes_at_49_per_s": round(n / 49 / 60, 1)}

    rng = np.random.default_rng([20261218, 4])
    train_targets = np.unique(targets[part == 0])
    sample = rng.choice(train_targets, 112, replace=False)
    proposal_pages = set().union(*(target_pages[int(t)] for t in sample.tolist()))
    record = {"all_parts": count(set().union(*pages_by_part.values())),
              **{p: count(pages_by_part[p]) for p in PARTS},
              "proposal": {"rule": "112 train targets (20%) drawn with default_rng([20261218, 4]) + every stop and "
                                   "inner target; embedding the link sentences and section titles of their visited "
                                   "pages", "train_sample_targets": sorted(sample.tolist()),
                           **count(proposal_pages | pages_by_part["stop"] | pages_by_part["inner"])},
              "note": "times use the Phase 3 Bilge rates (307 short texts/s, 49 intro-length texts/s) on the RTX "
                      "3060; they are estimates, not measurements"}
    write_json(out / "bilge_proposal.json", record)
    print(json.dumps({k: v for k, v in record.items() if k != "proposal"} | {
        "proposal": {k: v for k, v in record["proposal"].items() if k != "train_sample_targets"}},
        ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("register", "edges", "features", "probe", "train", "evaluate", "bilge"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    args = parser.parse_args(argv)
    out_dir().mkdir(parents=True, exist_ok=True)
    stages = {"register": stage_register, "edges": stage_edges, "probe": stage_probe, "evaluate": stage_evaluate,
              "bilge": stage_bilge}
    if args.stage == "features":
        stage_features(args.workers)
    elif args.stage == "train":
        stage_train(tuple(args.models))
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main(sys.argv[1:])
