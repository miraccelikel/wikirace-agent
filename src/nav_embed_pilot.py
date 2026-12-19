"""Local MiniLM and Bilge pilot with a paired embedding-free H8 control (P3.1, session 15). R1; local only.

Question: does adding the semantic similarity of the current page's link sentence and section title to the target's
intro, on top of the embedding-free H8 trained on the same data, raise the rank of the correct candidate two clicks
before the target? Every setting is fixed by `register` before any pilot model is trained or any inner-validation
result is seen (docs/3-ikinci-nesil/navigasyon-v2-onkayit.md sections 6-7 and 10; the session 15 prompt):

- Sample: the 112 train targets of session 14's bilge_proposal (default_rng([20261218, 4]) over the 560 sorted
  train targets), all their tasks, all recorded states of the three PPO seeds and all valid candidates in the
  session 14 row order; the whole stop (80 targets) and inner (160 targets) parts of session 13.
- Arms (same rows, labels, weights, parameters; only the columns differ):
  h8_112 = the 19 embedding-free H8 features; h8_112_minilm / h8_112_bilge = the same 19 + two similarities.
- Similarities of the edge (current page u -> candidate v): cosine of the target intro vector with (1) the sentences
  of u's text that carry a prose [[v]] occurrence and (2) the titles of the sections of u that hold a [[v]]
  occurrence (prose, template, table, ref, caption). Per column the maximum over the occurrences. No text -> NaN
  (an intro occurrence has no section title); the candidate always stays. Same rule for both models.
- Weights: w = SCALE / (S_i x K_ij) with SCALE = pilot train rows / pilot train tasks; the same SCALE on stop.
- LightGBM: session 14's registered parameters, categorical columns, seed, 3,000 rounds, early stopping (50) on the
  stop part's weighted binary log loss. Inner validation is never used for training or selection.
- Evaluation and decision as in session 14 (y_opt, stable ranking, layers, task-weighted primary aggregation), with
  one target bootstrap draw set (2,000 reps, seed 0) shared by every arm and layer; the threshold of section 7 at
  d = 2, per model, on unrounded values.

    python -m nav_embed_pilot check        # inputs, sample, counts, disjointness, summary hashes
    python -m nav_embed_pilot register     # settings.json (refuses to change later)
    python -m nav_embed_pilot texts        # unique sentences / section titles of the visited pages, edge map
    python -m nav_embed_pilot embed --model minilm --timing 2000   # rate and VRAM on a small random sample
    python -m nav_embed_pilot embed --model minilm                 # all texts, chunked float16 cache
    python -m nav_embed_pilot features --model minilm              # two similarity columns per part
    python -m nav_embed_pilot train --arms h8_112 h8_112_minilm
    python -m nav_embed_pilot evaluate
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # no network: local weights only
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402

import nav_h7_h8 as h14  # noqa: E402
from nav_r0_pools import sha256, working_set_mb, write_json  # noqa: E402

OUT = ("v2_local", "15")
SAMPLE = {"seed": [20261218, 4], "size": 112}
EXPECTED = {"train": {"targets": 112, "tasks": 448, "states": 37744, "rows": 12919048},
            "stop": {"targets": 80, "tasks": 320, "states": 34021, "rows": 11497403},
            "inner": {"targets": 160, "tasks": 640, "states": 48937, "rows": 15979486}}
SCALE = EXPECTED["train"]["rows"] / EXPECTED["train"]["tasks"]  # 28,837.1607...
BASE_FEATURES = h14.ALL_FEATURES
EMB_FEATURES = ("sentence_sim", "section_title_sim")
ARMS = {"h8_112": None, "h8_112_minilm": "minilm", "h8_112_bilge": "bilge"}
POOLS = ("sentences", "titles")
EMBEDDERS = {
    "minilm": {"source": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "prompt_name": None,
               "trust_remote_code": False, "max_seq_length": 128, "batch_size": 128, "gpu_dtype": None,
               "dim": 384, "intro_file": "intro_multilingual.npy"},
    "bilge": {"source": "data/raw/models/Bilge-embedding-1B", "prompt_name": "sts", "trust_remote_code": True,
              "max_seq_length": 512, "batch_size": 16, "gpu_dtype": "bfloat16", "dim": 2048,
              "intro_file": "intro_bilge.npy"},
}
EMBED_RULES = {
    "settings": "identical to the Phase 3 target intro vectors (data.embeddings.MODELS 'multilingual' and 'bilge'): "
                "same model, prompt on every text (Bilge 'sts', MiniLM none), token limit, mean pooling, "
                "normalize_embeddings=True and a second L2 normalisation in float32",
    "intro_reuse": "the stored target intro vectors are reused only if re-encoding 64 seeded intros with these "
                   "settings gives cosine >= 0.99 with every stored vector",
    "storage": "each unique text once per model (cache key: blake2b-64 of the UTF-8 text and the model id); chunks "
               "of 16,384 texts, float16; similarities in float32",
    "device": "the local GPU (RTX 3060 6 GB); truncation counted with the model's tokenizer (prompt included)",
}
TEXT_RULES = {
    "pages": "current pages of the recorded states in the three pilot parts (session 13 keys)",
    "occurrences": "[[v]] occurrences of the session 10 index on page u whose (u, v) is a graph edge; kinds prose, "
                   "template, table, ref, caption (template_arg values are not links)",
    "sentence_sim": "max cosine(target intro, sentence) over prose occurrences with a stored sentence; NaN if none",
    "section_title_sim": "max cosine(target intro, section title) over occurrences in a section with a non-empty "
                         "title; the intro has no title; NaN if none",
    "never": "candidate intro or full text, in-links of the target, true distance, labels, teacher action, ids",
}
THRESHOLD = {"layer": "2", "delta_mrr_min": 0.02, "mrr_ci_low_gt": 0.0, "recall10_ci_low_min": -0.01}
TIE_RULE = ("both arms pass: MiniLM unless the paired Bilge - MiniLM d = 2 MRR interval excludes 0 in Bilge's favour "
            "(preregistration: 'if both pass and the difference stays within the uncertainty, MiniLM')")
GPU_LIMIT_MINUTES = 60.0
TIMING_BAND = 1.25  # upper projection = measured-rate projection x 1.25
CHUNK = 16384
PARTS = h14.PARTS


def settings() -> dict:
    s14 = json.loads((h14.out_dir() / "settings.json").read_text(encoding="utf-8"))["settings"]
    return {"sample": SAMPLE | {"from": "14/bilge_proposal.json proposal.train_sample_targets"},
            "expected": EXPECTED, "scale": SCALE, "scale_rule": "pilot train rows / pilot train tasks",
            "weights": "w = SCALE / (S_i x K_ij); S_i states of task i over the three seeds, K_ij valid candidates; "
                       "the same SCALE on stop; mean training weight 1",
            "features": {arm: list(BASE_FEATURES) + (list(EMB_FEATURES) if m else []) for arm, m in ARMS.items()},
            "categorical": list(h14.CATEGORICAL), "context_rules_14": s14["context_rules"],
            "text_rules": TEXT_RULES, "embedders": EMBEDDERS, "embed_rules": EMBED_RULES,
            "params": s14["params"], "rounds": s14["rounds"], "early_stopping": s14["early_stopping"],
            "label": s14["label"], "evaluation": s14["evaluation"] | {
                "bootstrap": h14.BOOTSTRAP | {"unit": "inner target with all its tasks",
                                              "draws": "one draw set over the 160 inner targets, shared by every "
                                                       "arm and layer; task means recomputed in each rep"},
                "paired": ["h8_112_minilm - h8_112", "h8_112_bilge - h8_112", "h8_112_bilge - h8_112_minilm"],
                "historical": "h8 trained on 560 targets (14) is shown as a separate reference row only"},
            "threshold": THRESHOLD, "tie_rule": TIE_RULE,
            "gpu": {"limit_minutes": GPU_LIMIT_MINUTES, "timing_band": TIMING_BAND,
                    "rule": "before every Bilge GPU job: used + upper projection <= limit, else stop and ask"}}


# ---------------------------------------------------------------- pure helpers

def draw_sample(train_targets: np.ndarray, seed=SAMPLE["seed"], size=SAMPLE["size"]) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(np.unique(train_targets), size, replace=False))


def disjoint(*sets) -> bool:
    seen: set = set()
    for s in sets:
        s = set(np.asarray(s).tolist())
        if seen & s:
            return False
        seen |= s
    return True


def text_key(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


def edge_max(edges: np.ndarray, occ_edges: np.ndarray, occ_ptr: np.ndarray, occ_ids: np.ndarray,
             sims_of) -> np.ndarray:
    """Per edge the max of sims_of(text ids) over its occurrences; NaN for an edge without text (kept)."""
    out = np.full(len(edges), np.nan, dtype=np.float32)
    if not len(occ_edges):
        return out
    pos = np.minimum(np.searchsorted(occ_edges, edges), len(occ_edges) - 1)
    hit = np.flatnonzero(occ_edges[pos] == edges)
    if not len(hit):
        return out
    starts, ends = occ_ptr[pos[hit]], occ_ptr[pos[hit] + 1]
    lengths = ends - starts
    keep = lengths > 0
    hit, starts, lengths = hit[keep], starts[keep], lengths[keep]
    if not len(hit):
        return out
    idx = np.repeat(starts - np.r_[0, np.cumsum(lengths)[:-1]], lengths) + np.arange(lengths.sum())
    sims = np.asarray(sims_of(occ_ids[idx]), dtype=np.float32)
    out[hit] = np.maximum.reduceat(sims, np.r_[0, np.cumsum(lengths)[:-1]])
    return out


def draw_weights(n_targets: int, reps: int, seed: int) -> np.ndarray:
    """reps x n_targets multiplicities of one target bootstrap draw set."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_targets, n_targets), minlength=n_targets) for _ in range(reps)])


def shared_bootstrap(task_values: np.ndarray, task_target: np.ndarray, all_targets: np.ndarray,
                     weights: np.ndarray) -> np.ndarray:
    """Task means re-averaged under fixed target multiplicities (targets without tasks in the layer add 0)."""
    idx = np.searchsorted(all_targets, task_target)
    sums = np.zeros((len(all_targets), task_values.shape[1]))
    np.add.at(sums, idx, task_values)
    counts = np.bincount(idx, minlength=len(all_targets)).astype(np.float64)
    return (weights @ sums) / (weights @ counts)[:, None]


def threshold_check(diff_mrr: float, ci_mrr: list, ci_r10: list, t=THRESHOLD) -> dict:
    checks = {"delta_mrr": diff_mrr >= t["delta_mrr_min"], "mrr_ci_low": ci_mrr[0] > t["mrr_ci_low_gt"],
              "recall10_ci_low": ci_r10[0] >= t["recall10_ci_low_min"]}
    return {**checks, "passes": all(checks.values())}


def recommend(passes: dict, bilge_minus_minilm_ci=None) -> str:
    """passes: model -> True / False / None (not measured)."""
    ok = [m for m, p in passes.items() if p]
    missing = [m for m, p in passes.items() if p is None]
    if len(ok) == 2:
        if bilge_minus_minilm_ci is not None and bilge_minus_minilm_ci[0] > 0:
            return "bilge"
        return "minilm"
    if len(ok) == 1:
        return ok[0]
    if missing:
        return "incomplete"
    return "none: skip 16, continue with embedding-free H8 (suggestion only)"


def array_hash(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- paths and records

def out_dir() -> Path:
    return h14.out_dir().parent / OUT[1]


def sample_targets() -> np.ndarray:
    prop = json.loads((h14.out_dir() / "bilge_proposal.json").read_text(encoding="utf-8"))
    return np.asarray(sorted(prop["proposal"]["train_sample_targets"]), dtype=np.int64)


def _sample_npz() -> dict:
    with np.load(h14.states_dir() / "sample.npz") as z:
        return {k: z[k] for k in z.files}


def state_index() -> tuple[list[str], np.ndarray]:
    """13 chunk names and their global state bases (the `state` ids of 14's meta)."""
    m13 = json.loads((h14.states_dir() / "manifest.json").read_text(encoding="utf-8"))
    names = sorted(m13["chunks"])
    return names, np.r_[0, np.cumsum([m13["chunks"][n]["states"] for n in names])]


def state_keys() -> dict:
    """Global state id -> seed, current page, clicks (from the session 13 chunks)."""
    from nav_training_states import KEY_FIELDS

    names, _ = state_index()
    cols = {f: [] for f in ("seed", "current", "clicks", "game")}
    for n in names:
        with np.load(h14.states_dir() / "chunks" / f"{n}.npz") as z:
            k = z["keys"]
        for f in cols:
            cols[f].append(k[:, KEY_FIELDS.index(f)])
    return {f: np.concatenate(v) for f, v in cols.items()}


def part_rows(part: str, name: str, keep_tasks: np.ndarray | None):
    """(meta of one 14 chunk restricted to the pilot, row indices into the 14 chunk or None for all rows)."""
    with np.load(h14.out_dir() / "features" / part / f"{name}_meta.npz") as z:
        meta = {k: z[k] for k in z.files}
    if keep_tasks is None:
        return meta, None
    keep_state = np.isin(meta["task"], keep_tasks)
    off = meta["offsets"]
    n = np.diff(off)
    rows = np.concatenate([np.arange(off[j], off[j + 1]) for j in np.flatnonzero(keep_state)]) \
        if keep_state.any() else np.zeros(0, np.int64)
    sub = {k: meta[k][keep_state] for k in ("state", "task", "d_current")}
    sub["offsets"] = np.r_[0, np.cumsum(n[keep_state])].astype(np.int64)
    for k in ("y_direct", "y_opt", "d_cand", "w", "n4", "node"):
        sub[k] = meta[k][rows]
    return sub, rows.astype(np.int64)


def pilot_tasks() -> np.ndarray:
    s = _sample_npz()
    return np.flatnonzero(np.isin(s["targets"], sample_targets())).astype(np.int64)


def pilot_files(part: str) -> list[str]:
    return h14.part_files(part)


def load_pilot_meta(part: str) -> dict:
    keep = pilot_tasks() if part == "train" else None
    parts: dict = {}
    base = 0
    for n in pilot_files(part):
        meta, _ = part_rows(part, n, keep)
        if not len(meta["state"]):
            continue
        meta["offsets"] = meta["offsets"][:-1] + base
        base += len(meta["y_direct"])
        for k, v in meta.items():
            parts.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["offsets"] = np.r_[out["offsets"], base]
    return out


def _check_settings() -> None:
    old = json.loads((out_dir() / "settings.json").read_text(encoding="utf-8"))
    if old["settings"] != json.loads(json.dumps(settings())):
        raise SystemExit("settings changed after registration")


# ---------------------------------------------------------------- stages

def stage_check() -> None:
    import datasets

    started = time.perf_counter()
    h14._check_settings()
    s = _sample_npz()
    prop = sample_targets()
    train_targets = s["part_train"]
    redraw = draw_sample(train_targets)
    stop_t, inner_t = np.sort(s["part_stop"]), np.sort(s["part_inner"])
    record: dict = {
        "inputs": {"13/sample.npz": sha256(h14.states_dir() / "sample.npz"),
                   "13/manifest.json": sha256(h14.states_dir() / "manifest.json"),
                   **{f"14/{f}": sha256(h14.out_dir() / f) for f in
                      ("settings.json", "features.json", "training.json", "bilge_proposal.json",
                       "edge_context.npy", "inner_validation.json")}},
        "train_targets_unique": int(len(np.unique(train_targets))),
        "sample_equals_redraw": bool(np.array_equal(prop, redraw)), "sample_unique": int(len(np.unique(prop))),
        "sample_in_train": bool(np.isin(prop, train_targets).all()),
        "disjoint_sample_stop_inner": disjoint(prop, stop_t, inner_t),
        "disjoint_train_stop_inner": disjoint(train_targets, stop_t, inner_t)}
    keys = state_keys()
    graph, _ = datasets.load_graph("trwiki")
    names13, bases = state_index()
    paths = {}
    for n in names13:
        with np.load(h14.states_dir() / "chunks" / f"{n}.npz") as z:
            paths[n] = (z["path_offsets"], z["path_nodes"], {int(g): i for i, g in enumerate(z["games"][:, 1])})
    counts, hashes, mismatches = {}, {}, {}
    for part in PARTS:
        meta = load_pilot_meta(part)
        targets = s["targets"][meta["task"].astype(np.int64)]
        st = meta["state"].astype(np.int64)
        counts[part] = {"targets": int(len(np.unique(targets))), "tasks": int(len(np.unique(meta["task"]))),
                        "states": int(len(st)), "rows": int(len(meta["y_direct"]))}
        # candidate keys: every state's rows are its valid links in graph order (recomputed from the 13 path)
        bad = 0
        chunk_of = np.searchsorted(bases, st, side="right") - 1
        for j in range(len(st)):
            n = names13[chunk_of[j]]
            off, nodes, row = paths[n]
            gi = row[int(keys["game"][st[j]])]
            path = nodes[off[gi]:off[gi + 1]][:int(keys["clicks"][st[j]]) + 1]
            valid, _ = h14.candidate_rows(graph, path)
            a, b = meta["offsets"][j], meta["offsets"][j + 1]
            bad += not np.array_equal(valid, meta["node"][a:b])
        mismatches[part] = int(bad)
        hashes[part] = {"targets": array_hash(np.unique(targets)), "tasks": array_hash(np.unique(meta["task"])),
                        "seeds": array_hash(keys["seed"][st]), "states": array_hash(st),
                        "candidate_order": array_hash(meta["offsets"], meta["node"]),
                        "labels": array_hash(meta["y_direct"], meta["y_opt"], meta["d_current"]),
                        "weights": array_hash(meta["w"] * SCALE)}
        if part == "train":
            w = meta["w"] * SCALE
            sums = h14.task_sums(w, meta)
            record["train_weights"] = {"tasks": int(len(sums)),
                                       "max_abs_dev_from_scale": float(np.abs(sums - SCALE).max()),
                                       "mean_row_weight": float(w.mean())}
    record.update(counts=counts, expected=EXPECTED, counts_match=counts == EXPECTED, candidate_mismatches=mismatches,
                  summary_hashes=hashes, scale=SCALE, seconds=round(time.perf_counter() - started, 1))
    ok = (record["sample_equals_redraw"] and record["counts_match"] and record["disjoint_sample_stop_inner"]
          and not any(mismatches.values()) and abs(record["train_weights"]["mean_row_weight"] - 1) < 1e-9)
    record["ok"] = bool(ok)
    out_dir().mkdir(parents=True, exist_ok=True)
    write_json(out_dir() / "check.json", record)
    print(json.dumps({k: record[k] for k in ("ok", "counts", "candidate_mismatches", "train_weights",
                                              "sample_equals_redraw", "disjoint_sample_stop_inner")}), flush=True)
    if not ok:
        raise SystemExit("input check failed")


def stage_register() -> None:
    path = out_dir() / "settings.json"
    check = json.loads((out_dir() / "check.json").read_text(encoding="utf-8"))
    if not check["ok"]:
        raise SystemExit("run check first")
    record = {"settings": json.loads(json.dumps(settings())), "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
              "code_sha256": sha256(Path(__file__).resolve()), "check_sha256": sha256(out_dir() / "check.json")}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["settings"] != record["settings"]:
            raise SystemExit("settings.json differs from the code: settings are frozen")
        print("settings already registered and unchanged", flush=True)
        return
    write_json(path, record)
    print(f"registered {path} ({sha256(path)[:16]})", flush=True)


def stage_texts() -> None:
    """Unique texts of the visited pages and, per graph edge, the ids of its sentence and section-title texts."""
    import glob

    import datasets
    from nav_text_index import unblob

    _check_settings()
    started = time.perf_counter()
    keys = state_keys()
    pages_by_part = {}
    for part in PARTS:
        meta = load_pilot_meta(part)
        pages_by_part[part] = np.unique(keys["current"][meta["state"].astype(np.int64)])
    pages = np.unique(np.concatenate(list(pages_by_part.values())))
    graph, _ = datasets.load_graph("trwiki")
    n = graph.n_nodes
    edge_keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(graph.indptr)) * n + graph.indices
    pools = {p: {} for p in POOLS}  # text -> id
    occ = {p: ([], []) for p in POOLS}  # (edge index, text id)
    raw = {"occurrences": 0, "prose_with_sentence": 0, "titled": 0, "not_edge": 0}
    for f in sorted(glob.glob(str(h14.out_dir().parent / "10" / "articles" / "article_*.npz"))):
        with np.load(f) as z:
            src = z["link_src"]
            sel = np.isin(src, pages) & (z["link_kind"] <= 4)
            if not sel.any():
                continue
            sents = unblob(z["sent_text_data"], z["sent_text_offsets"])
            titles = unblob(z["sec_title_data"], z["sec_title_offsets"])
            title_of = dict(zip(zip(z["sec_page"].tolist(), z["sec_index"].tolist(), strict=True), titles,
                                strict=True))
            s, d = src[sel].astype(np.int64), z["link_dst"][sel].astype(np.int64)
            kind, sec, sent = z["link_kind"][sel], z["link_section"][sel], z["link_sentence"][sel]
            k = s * n + d
            pos = np.minimum(np.searchsorted(edge_keys, k), len(edge_keys) - 1)
            is_edge = edge_keys[pos] == k
            raw["occurrences"] += int(is_edge.sum())
            raw["not_edge"] += int((~is_edge).sum())
            for i in np.flatnonzero(is_edge).tolist():
                e = int(pos[i])
                if kind[i] == 0 and sent[i] >= 0:
                    t = sents[int(sent[i])]
                    occ["sentences"][0].append(e)
                    occ["sentences"][1].append(pools["sentences"].setdefault(t, len(pools["sentences"])))
                    raw["prose_with_sentence"] += 1
                t = title_of[(int(s[i]), int(sec[i]))]
                if t.strip():
                    occ["titles"][0].append(e)
                    occ["titles"][1].append(pools["titles"].setdefault(t, len(pools["titles"])))
                    raw["titled"] += 1
    folder = out_dir() / "texts"
    folder.mkdir(exist_ok=True)
    stats = {"pages": {p: int(len(v)) for p, v in pages_by_part.items()} | {"union": int(len(pages))}, **raw}
    for p in POOLS:
        texts = list(pools[p])
        data = "".join(texts).encode("utf-8")
        offsets = np.r_[0, np.cumsum([len(t.encode("utf-8")) for t in texts])].astype(np.int64)
        e, ids = np.asarray(occ[p][0], np.int64), np.asarray(occ[p][1], np.int64)
        pairs = np.unique(np.stack([e, ids], 1), axis=0) if len(e) else np.zeros((0, 2), np.int64)  # dedupe repeats
        edges, starts = np.unique(pairs[:, 0], return_index=True)
        np.savez(folder / f"{p}.npz", data=np.frombuffer(data, np.uint8), offsets=offsets,
                 keys=np.asarray([text_key(t) for t in texts], np.int64), occ_edges=edges,
                 occ_ptr=np.r_[starts, len(pairs)].astype(np.int64), occ_ids=pairs[:, 1].astype(np.int32))
        lengths = np.diff(offsets)
        stats[p] = {"unique_texts": len(texts), "occurrence_pairs": int(len(e)),
                    "unique_edge_text_pairs": int(len(pairs)),
                    "edges_with_text": int(len(edges)), "repeated_pairs_dropped": int(len(e) - len(pairs)),
                    "mean_bytes": float(lengths.mean()) if len(texts) else 0.0,
                    "sha256": sha256(folder / f"{p}.npz")}
    stats["seconds"] = round(time.perf_counter() - started, 1)
    write_json(out_dir() / "texts.json", stats)
    print(json.dumps(stats, ensure_ascii=False), flush=True)


def load_pool(pool: str) -> dict:
    with np.load(out_dir() / "texts" / f"{pool}.npz") as z:
        return {k: z[k] for k in z.files}


def pool_texts(pool: str) -> list[str]:
    from nav_text_index import unblob

    z = load_pool(pool)
    return unblob(z["data"], z["offsets"])


# --- embedding ---

def _encoder(model: str):
    import torch
    from sentence_transformers import SentenceTransformer

    cfg = EMBEDDERS[model]
    source = str(Path(__file__).resolve().parents[1] / cfg["source"]) if model == "bilge" else cfg["source"]
    kwargs = {"dtype": getattr(torch, cfg["gpu_dtype"])} if cfg["gpu_dtype"] else {}
    enc = SentenceTransformer(source, device="cuda", trust_remote_code=cfg["trust_remote_code"],
                              model_kwargs=kwargs, local_files_only=True)
    enc.max_seq_length = cfg["max_seq_length"]
    return enc


def _encode(enc, model: str, texts: list[str]) -> np.ndarray:
    cfg = EMBEDDERS[model]
    v = enc.encode(texts, batch_size=cfg["batch_size"], prompt_name=cfg["prompt_name"], normalize_embeddings=True,
                   convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _model_identity(model: str) -> dict:
    cfg = EMBEDDERS[model]
    if model == "bilge":
        folder = Path(__file__).resolve().parents[1] / cfg["source"]
    else:
        snaps = sorted((Path.home() / ".cache" / "huggingface" / "hub" /
                        "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2" / "snapshots").iterdir())
        folder = snaps[-1]
    return {"folder": str(folder), "snapshot": folder.name,
            "model_safetensors_sha256": sha256(folder / "model.safetensors"),
            "tokenizer_sha256": sha256(folder / "tokenizer.json")}


def _ledger() -> dict:
    p = out_dir() / "gpu_ledger.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"jobs": []}


def _log_gpu(model: str, job: str, seconds: float, texts: int) -> None:
    led = _ledger()
    led["jobs"].append({"model": model, "job": job, "seconds": round(seconds, 1), "texts": texts,
                        "at": time.strftime("%H:%M:%S")})
    led["bilge_minutes_used"] = round(sum(j["seconds"] for j in led["jobs"] if j["model"] == "bilge") / 60, 2)
    led["minilm_minutes_used"] = round(sum(j["seconds"] for j in led["jobs"] if j["model"] == "minilm") / 60, 2)
    write_json(out_dir() / "gpu_ledger.json", led)


def _truncation(enc, model: str, texts: list[str]) -> dict:
    cfg = EMBEDDERS[model]
    prompt = enc.prompts.get(cfg["prompt_name"], "") if cfg["prompt_name"] else ""
    lengths = []
    for i in range(0, len(texts), 8192):
        batch = [prompt + t for t in texts[i:i + 8192]]
        lengths.extend(len(x) for x in enc.tokenizer(batch, add_special_tokens=True)["input_ids"])
    lengths = np.asarray(lengths)
    return {"texts": int(len(lengths)), "truncated": int((lengths > cfg["max_seq_length"]).sum()),
            "median_tokens": float(np.median(lengths)) if len(lengths) else 0.0,
            "p95_tokens": float(np.percentile(lengths, 95)) if len(lengths) else 0.0}


def _budget_guard(model: str, texts_left: int, rate: float | None) -> dict:
    led = _ledger()
    used = led.get("bilge_minutes_used", 0.0)
    if model != "bilge":
        return {"used_minutes": used}
    if rate is None:
        raise SystemExit("no measured Bilge rate: run the timing job first")
    projected = texts_left / rate / 60
    upper = projected * TIMING_BAND
    record = {"used_minutes": used, "projected_minutes": round(projected, 1), "upper_minutes": round(upper, 1),
              "limit_minutes": GPU_LIMIT_MINUTES, "ok": used + upper <= GPU_LIMIT_MINUTES}
    if not record["ok"]:
        print(json.dumps(record), flush=True)
        raise SystemExit("Bilge GPU budget: used + upper projection exceeds the limit; separate approval needed")
    return record


def stage_embed(model: str, timing: int | None = None) -> None:
    import torch

    _check_settings()
    folder = out_dir() / "emb" / model
    folder.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir() / f"embed_{model}.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {"chunks": {}}
    texts = {p: pool_texts(p) for p in POOLS}
    if timing is None:
        if model == "bilge":
            left = sum(len(texts[p]) - sum(c["n"] for k, c in rec["chunks"].items() if k.startswith(p))
                       for p in POOLS)
            rec["budget_check"] = _budget_guard(model, left, rec.get("timing", {}).get("texts_per_s"))
            write_json(rec_path, rec)
    elif model == "bilge":
        led = _ledger()
        if led.get("bilge_minutes_used", 0.0) + 5 > GPU_LIMIT_MINUTES:
            raise SystemExit("no Bilge budget left for timing")
    ram0 = working_set_mb()[0]
    t0 = time.perf_counter()
    enc = _encoder(model)
    load_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    rec["model"] = _model_identity(model) | {"settings": EMBEDDERS[model], "load_seconds": round(load_s, 1)}
    if "intro_check" not in rec:
        _, intros = __import__("data.trwiki_texts", fromlist=["load_texts"]).load_texts()
        stored = np.load(h14.out_dir().parents[2] / EMBEDDERS[model]["intro_file"], mmap_mode="r")
        pick = np.sort(np.random.default_rng(0).choice(len(intros), 64, replace=False))
        t1 = time.perf_counter()
        v = _encode(enc, model, [intros[i] for i in pick.tolist()])
        cos = (v * np.asarray(stored[pick])).sum(1)
        _log_gpu(model, "intro_check", time.perf_counter() - t1, 64)
        rec["intro_check"] = {"n": 64, "min_cos": float(cos.min()), "mean_cos": float(cos.mean()),
                              "reuse": bool(cos.min() >= 0.99), "stored_sha256": sha256(
                                  h14.out_dir().parents[2] / EMBEDDERS[model]["intro_file"])}
        write_json(rec_path, rec)
    if timing:
        rng = np.random.default_rng(1)
        total = sum(len(texts[p]) for p in POOLS)
        sample = []
        for p in POOLS:
            k = max(1, round(timing * len(texts[p]) / total))
            sample += [texts[p][i] for i in rng.choice(len(texts[p]), k, replace=False).tolist()]
        _encode(enc, model, sample[:64])  # warm-up, not timed
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        _encode(enc, model, sample)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t1
        _log_gpu(model, f"timing_{len(sample)}", sec, len(sample))
        rec["timing"] = {"texts": len(sample), "seconds": round(sec, 2), "texts_per_s": round(len(sample) / sec, 1),
                         "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                         "total_texts": total, "projected_minutes_all": round(total / (len(sample) / sec) / 60, 1),
                         "upper_minutes_all": round(total / (len(sample) / sec) / 60 * TIMING_BAND, 1),
                         "truncation_in_sample": _truncation(enc, model, sample)}
        write_json(rec_path, rec)
        print(json.dumps(rec["timing"] | {"intro_check": rec["intro_check"]}), flush=True)
        return
    started = time.perf_counter()
    for p in POOLS:
        keys = load_pool(p)["keys"]
        for i in range(0, len(texts[p]), CHUNK):
            name = f"{p}_{i // CHUNK:03d}"
            chunk_key = array_hash(keys[i:i + CHUNK])
            if name in rec["chunks"] and rec["chunks"][name]["text_hash"] == chunk_key \
                    and (folder / f"{name}.npy").exists():
                continue
            t1 = time.perf_counter()
            v = _encode(enc, model, texts[p][i:i + CHUNK]).astype(np.float16)
            sec = time.perf_counter() - t1
            np.save(folder / f"{name}.npy", v)
            _log_gpu(model, name, sec, len(v))
            rec["chunks"][name] = {"n": len(v), "seconds": round(sec, 1), "text_hash": chunk_key,
                                   "sha256": sha256(folder / f"{name}.npy")}
            write_json(rec_path, rec)
            print(f"  {model} {name}: {len(v)} texts {sec:.0f} s ({time.perf_counter() - started:.0f} s)", flush=True)
    rec["truncation"] = {p: _truncation(enc, model, texts[p]) for p in POOLS}
    rec["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    rec["peak_ram_mb"] = round(working_set_mb()[1])
    rec["ram_before_mb"] = round(ram0)
    rec["disk_mb"] = round(sum(f.stat().st_size for f in folder.glob("*.npy")) / 2**20, 1)
    rec["complete"] = all(f"{p}_{i // CHUNK:03d}" in rec["chunks"] for p in POOLS
                          for i in range(0, len(texts[p]), CHUNK))
    rec["seconds_total"] = round(sum(c["seconds"] for c in rec["chunks"].values()), 1)
    write_json(rec_path, rec)
    print(json.dumps({k: rec[k] for k in ("truncation", "peak_vram_mb", "disk_mb", "complete", "seconds_total")}),
          flush=True)


def load_vectors(model: str, pool: str) -> np.ndarray:
    rec = json.loads((out_dir() / f"embed_{model}.json").read_text(encoding="utf-8"))
    if not rec.get("complete"):
        raise SystemExit(f"{model} embeddings incomplete")
    names = sorted(k for k in rec["chunks"] if k.startswith(pool))
    return np.concatenate([np.load(out_dir() / "emb" / model / f"{n}.npy") for n in names])


# --- similarity features ---

def stage_features(model: str) -> None:
    import datasets

    _check_settings()
    rec = json.loads((out_dir() / f"embed_{model}.json").read_text(encoding="utf-8"))
    if not rec["intro_check"]["reuse"]:
        raise SystemExit("stored intro vectors are not compatible; not reused")
    started = time.perf_counter()
    graph, _ = datasets.load_graph("trwiki")
    keys = state_keys()
    s = _sample_npz()
    vec = {p: load_vectors(model, p) for p in POOLS}
    occ = {p: {k: v for k, v in load_pool(p).items() if k.startswith("occ_")} for p in POOLS}
    intro = np.load(h14.out_dir().parents[2] / EMBEDDERS[model]["intro_file"], mmap_mode="r")
    keep = pilot_tasks()
    summary: dict = {}
    for part in PARTS:
        folder = out_dir() / "features" / part
        folder.mkdir(parents=True, exist_ok=True)
        cover = np.zeros(4, np.int64)  # rows, with sentence, with title, with both
        for name in pilot_files(part):
            meta, rows = part_rows(part, name, keep if part == "train" else None)
            if not len(meta["state"]):
                continue
            if rows is not None and not (folder / f"{name}_rows.npy").exists():
                np.save(folder / f"{name}_rows.npy", rows)
            out = np.empty((len(meta["node"]), 2), np.float32)
            for j, st in enumerate(meta["state"].astype(np.int64).tolist()):
                u = int(keys["current"][st])
                t = int(s["targets"][int(meta["task"][j])])
                a, b = meta["offsets"][j], meta["offsets"][j + 1]
                nodes = meta["node"][a:b]
                edges = graph.indptr[u] + np.searchsorted(graph.neighbors(u), nodes)
                iv = np.asarray(intro[t], dtype=np.float32)
                for c, p in enumerate(POOLS):
                    out[a:b, c] = edge_max(edges, occ[p]["occ_edges"], occ[p]["occ_ptr"], occ[p]["occ_ids"],
                                           lambda ids, p=p, iv=iv: vec[p][ids].astype(np.float32) @ iv)
            np.save(folder / f"{name}_{model}.npy", out)
            has = ~np.isnan(out)
            cover += [len(out), has[:, 0].sum(), has[:, 1].sum(), (has[:, 0] & has[:, 1]).sum()]
        summary[part] = {"rows": int(cover[0]), "with_sentence": int(cover[1]), "with_title": int(cover[2]),
                         "with_both": int(cover[3]), "sentence_share": float(cover[1] / cover[0]),
                         "title_share": float(cover[2] / cover[0])}
        print(f"  {model} {part}: {summary[part]} ({time.perf_counter() - started:.0f} s)", flush=True)
    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["peak_ram_mb"] = round(working_set_mb()[1])
    write_json(out_dir() / f"features_{model}.json", summary)


# --- training ---

def _sequences(part: str, arm: str):
    import lightgbm as lgb

    model = ARMS[arm]
    keep = pilot_tasks() if part == "train" else None

    class Rows(lgb.Sequence):
        batch_size = 1 << 16

        def __init__(self, name):
            self.x = np.load(h14.out_dir() / "features" / part / f"{name}.npy", mmap_mode="r")
            f = out_dir() / "features" / part / f"{name}_rows.npy"
            self.rows = np.load(f) if keep is not None else None
            self.e = np.load(out_dir() / "features" / part / f"{name}_{model}.npy", mmap_mode="r") if model else None

        def __getitem__(self, idx):
            r = self.rows[idx] if self.rows is not None else idx
            x = np.asarray(self.x[r], dtype=np.float64)
            if self.e is not None:
                x = np.concatenate([x, np.asarray(self.e[idx], dtype=np.float64).reshape(x.shape[:-1] + (2,))], -1)
            return x

        def __len__(self):
            return len(self.rows) if self.rows is not None else len(self.x)

    out = []
    for n in pilot_files(part):
        meta, _ = part_rows(part, n, keep)
        if len(meta["state"]):
            if keep is not None and not (out_dir() / "features" / part / f"{n}_rows.npy").exists():
                raise SystemExit(f"row index of {n} missing: run features first")
            out.append(Rows(n))
    return out


def _dataset(part: str, arm: str, reference=None):
    import lightgbm as lgb

    meta = load_pilot_meta(part)
    w = (meta["w"] * SCALE).astype(np.float32)
    feats = list(BASE_FEATURES) + (list(EMB_FEATURES) if ARMS[arm] else [])
    cat = [i for i, f in enumerate(feats) if f in h14.CATEGORICAL]
    s14 = json.loads((h14.out_dir() / "settings.json").read_text(encoding="utf-8"))["settings"]
    ds = lgb.Dataset(_sequences(part, arm), label=meta["y_direct"].astype(np.float32), weight=w,
                     feature_name=feats, categorical_feature=cat, reference=reference, free_raw_data=True,
                     params={"verbose": -1, "num_threads": s14["params"]["num_threads"]})
    return ds, meta


def stage_train(arms) -> None:
    import lightgbm as lgb

    _check_settings()
    s14 = json.loads((h14.out_dir() / "settings.json").read_text(encoding="utf-8"))["settings"]
    params = s14["params"]
    (out_dir() / "models").mkdir(exist_ok=True)
    path = out_dir() / "training.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"scale": SCALE, "arms": {}}
    for arm in arms:
        if arm in record["arms"]:
            print(f"{arm}: already trained", flush=True)
            continue
        started = time.perf_counter()
        train, meta = _dataset("train", arm)
        w = meta["w"] * SCALE
        sums = h14.task_sums(w, meta)
        if not np.allclose(sums, SCALE, rtol=1e-9) or abs(w.mean() - 1) > 1e-9:
            raise SystemExit("weights: task sums or mean row weight off")
        stop, smeta = _dataset("stop", arm, reference=train)
        info = {"train_rows": int(len(meta["y_direct"])), "train_positives": int(meta["y_direct"].sum()),
                "train_states": int(len(meta["state"])), "train_tasks": int(len(sums)),
                "weight_check": {"max_abs_dev": float(np.abs(sums - SCALE).max()), "mean_row_weight": float(w.mean())},
                "labels_sha": array_hash(meta["y_direct"]), "weights_sha": array_hash(w.astype(np.float32)),
                "stop_rows": int(len(smeta["y_direct"]))}
        del meta, smeta
        evals: dict = {}
        booster = lgb.train(params, train, num_boost_round=s14["rounds"], valid_sets=[stop], valid_names=["stop"],
                            callbacks=[lgb.early_stopping(s14["early_stopping"]["rounds"], verbose=False),
                                       lgb.record_evaluation(evals), h14._progress(started)])
        file = out_dir() / "models" / f"{arm}.txt"
        booster.save_model(str(file), num_iteration=booster.best_iteration)
        feats = list(BASE_FEATURES) + (list(EMB_FEATURES) if ARMS[arm] else [])
        record["arms"][arm] = {"features": feats, "best_iteration": int(booster.best_iteration),
                               "rounds_run": len(evals["stop"]["binary_logloss"]),
                               "stop_logloss_best": float(min(evals["stop"]["binary_logloss"])), **info,
                               "seconds": round(time.perf_counter() - started, 1),
                               "peak_mb": round(working_set_mb()[1]), "sha256": sha256(file),
                               "importance_gain": dict(zip(feats, booster.feature_importance("gain").round(1).tolist(),
                                                           strict=True))}
        write_json(path, record)
        print(f"{arm}: {booster.best_iteration} trees, {record['arms'][arm]['seconds']} s", flush=True)
        del booster, train, stop


# --- evaluation ---

def stage_evaluate() -> None:
    import lightgbm as lgb

    _check_settings()
    started = time.perf_counter()
    meta = load_pilot_meta("inner")
    s = _sample_npz()
    names = pilot_files("inner")
    record = json.loads((out_dir() / "training.json").read_text(encoding="utf-8"))
    arms = [a for a in ARMS if a in record["arms"]]
    scores = {"n4": meta["n4"].astype(np.float64)}
    cost = {}
    hist = lgb.Booster(model_file=str(h14.out_dir() / "models" / "h8.txt"))
    for arm in ["h8_560", *arms]:
        b = hist if arm == "h8_560" else lgb.Booster(model_file=str(out_dir() / "models" / f"{arm}.txt"))
        model = ARMS.get(arm)
        parts = []
        t0 = time.perf_counter()
        for n in names:
            x = np.load(h14.out_dir() / "features" / "inner" / f"{n}.npy", mmap_mode="r")
            x = np.asarray(x)
            if model:
                x = np.concatenate([x, np.load(out_dir() / "features" / "inner" / f"{n}_{model}.npy")], 1)
            parts.append(b.predict(x, num_threads=1))
        scores[arm] = np.concatenate(parts)
        cost[arm] = {"ms_per_state_1_thread": round((time.perf_counter() - t0) * 1000 / len(meta["state"]), 3)}
    order = list(scores)
    correct = meta["y_opt"].astype(bool)
    offsets = meta["offsets"]
    has_opt = np.add.reduceat(correct.astype(np.int64), offsets[:-1]) > 0
    task = meta["task"].astype(np.int64)
    target = s["targets"][task]
    all_targets = np.unique(target)
    layer = h14.layer_of(meta["d_current"])
    metric_names = ("mrr", *(f"recall_at_{k}" for k in h14.KS))
    stacked = np.stack([h14.rank_metrics(scores[m], correct, offsets) for m in order], axis=1)
    weights = draw_weights(len(all_targets), h14.BOOTSTRAP["reps"], h14.BOOTSTRAP["seed"])
    pairs = [("h8_112_minilm", "h8_112"), ("h8_112_bilge", "h8_112"), ("h8_112_bilge", "h8_112_minilm"),
             ("h8_112", "h8_560"), ("h8_112", "n4"), ("h8_112_minilm", "n4"), ("h8_112_bilge", "n4")]
    pairs = [p for p in pairs if p[0] in order and p[1] in order]
    result: dict = {"states": int(len(task)), "tasks": int(len(np.unique(task))), "targets": int(len(all_targets)),
                    "arms": order, "cost": cost, "layers": {}}
    for name in (*h14.LAYERS, "all"):
        mask = np.ones(len(task), bool) if name == "all" else layer == name
        t_ids, t_tgt, means = h14.task_mean(stacked.reshape(len(task), -1), task, target, mask)
        point = means.mean(axis=0).reshape(len(order), len(metric_names))
        boot = shared_bootstrap(means, t_tgt, all_targets, weights).reshape(-1, len(order), len(metric_names))
        if np.isnan(boot).any():
            raise SystemExit(f"layer {name}: a bootstrap rep drew no task of the layer")
        entry = {"states": int(mask.sum()), "states_without_optimal": int((mask & ~has_opt).sum()),
                 "tasks": int(len(t_ids)), "targets": int(len(np.unique(t_tgt))),
                 "task_weighted": {m: dict(zip(metric_names, point[i].tolist(), strict=True))
                                   for i, m in enumerate(order)},
                 "state_mean": {m: dict(zip(metric_names, stacked[mask, i].mean(axis=0).tolist(), strict=True))
                                for i, m in enumerate(order)}, "paired": {}}
        for a, b in pairs:
            ia, ib = order.index(a), order.index(b)
            lo, hi = np.percentile(boot[:, ia] - boot[:, ib], [2.5, 97.5], axis=0)
            entry["paired"][f"{a}-{b}"] = {k: {"diff": float(point[ia, i] - point[ib, i]),
                                               "ci95": [float(lo[i]), float(hi[i])]}
                                           for i, k in enumerate(metric_names)}
        result["layers"][name] = entry
    d2 = result["layers"][THRESHOLD["layer"]]["paired"]
    decision = {}
    for model, arm in (("minilm", "h8_112_minilm"), ("bilge", "h8_112_bilge")):
        key = f"{arm}-h8_112"
        decision[model] = threshold_check(d2[key]["mrr"]["diff"], d2[key]["mrr"]["ci95"],
                                          d2[key]["recall_at_10"]["ci95"]) | {"values": d2[key]} \
            if key in d2 else {"passes": None, "note": "not measured"}
    bm = d2.get("h8_112_bilge-h8_112_minilm", {}).get("mrr", {}).get("ci95")
    result["decision"] = {"per_model": decision, "bilge_minus_minilm_mrr_ci": bm,
                          "recommendation": recommend({m: decision[m]["passes"] for m in decision}, bm)}
    result["seconds"] = round(time.perf_counter() - started, 1)
    write_json(out_dir() / "inner_validation.json", json.loads(json.dumps(result, default=float)))
    print(json.dumps(result["decision"], ensure_ascii=False, default=float)[:3000], flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("check", "register", "texts", "embed", "features", "train", "evaluate"))
    parser.add_argument("--model", choices=tuple(EMBEDDERS))
    parser.add_argument("--timing", type=int)
    parser.add_argument("--arms", nargs="*", default=list(ARMS))
    args = parser.parse_args(argv)
    out_dir().mkdir(parents=True, exist_ok=True)
    if args.stage == "embed":
        stage_embed(args.model, args.timing)
    elif args.stage == "features":
        stage_features(args.model)
    elif args.stage == "train":
        stage_train(tuple(args.arms))
    else:
        {"check": stage_check, "register": stage_register, "texts": stage_texts, "evaluate": stage_evaluate}[
            args.stage]()


if __name__ == "__main__":
    main(sys.argv[1:])
