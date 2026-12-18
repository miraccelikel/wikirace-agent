"""AS6: candidate intro against candidate title scoring on the recorded selection states (P3.2, session 18B).

CPU only; no training, no new games, no PPO inference, no new embeddings. R2 (candidate intros) is used only here, as
a diagnosis; nothing flows back into R0/R1 features, caches, pools, P4 or model choice.

- history   the 18A code hash before (must match 18A's manifest) and after the 18A check fix, kept apart.
- verify    read-only checks before any R2 data: the 18A audit chain (nav_r1_pools.check_audit), the 18A model
            and pool identities, and the dated 18A review addendum figures from the recorded 12 / 18A ranks only.
- register  the method, fixed before R2 is opened (settings.json).
- run       every recorded state of the three PPO-Full seeds is rebuilt from the saved actions (as in 12 / 18A).
            At remaining distance 2 and 3 all valid links (visited prefix removed) are scored twice with the same
            local Bilge target intro vector (information.EmbeddingInformation):
                title arm  cos(candidate title, target intro)
                intro arm  cos(candidate intro, target intro); a candidate without an intro keeps its title score
            and the first optimal link's rank is taken from the whole valid list (stable sort, link order on ties).
- report    rows matched by (seed, game, clicks) to 12 and 18A; transitions, rates and one shared target bootstrap.

    python -m nav_as6 history --phase before|after
    python -m nav_as6 verify
    python -m nav_as6 register
    python -m nav_as6 run
    python -m nav_as6 report
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import nav_h7_h8 as h14
from nav_r0_pools import sha256, stable_order, working_set_mb, write_json

OUT = "18B"
K = 10
KS = (1, 2, 10)
LAYERS = (2, 3)
SCOPES = ("start", "optimal_prefix", "all_visits")
CHUNK_TARGETS = 50
WORKERS = 2
BOOTSTRAP = {"reps": 2000, "seed": 0, "unit": "selection target with its 4 tasks, 3 seeds and all their states"}
NORM_TOL = 1e-3
EXPECTED = {"start": {2: 800, 3: 800}, "optimal_prefix": {2: 6039, 3: 6340}, "all_visits": {2: 41078, 3: 137748},
            "without_optimal": {2: 0, 3: 12277}}
EXPECTED_ADDENDUM = {"2": (41078, 6623, 8930), "3": (125471, 24589, 16088), "4+": (91993, 34874, 21296)}
EXCLUDE = {0: "kept", 1: "target intro invalid", 2: "candidate title invalid"}
ROW_FIELDS = ("seed", "game", "clicks", "remaining", "on_path", "links", "optimal", "exclude", "n4_rank",
              "title_rank", "intro_rank", "intro_missing", "optimal_intro_missing",
              "title_tie1", "title_tie2", "title_tie10", "intro_tie1", "intro_tie2", "intro_tie10",
              "t_title", "t_intro")
WORLD: dict = {}


def v2_dir() -> Path:
    return h14.out_dir().parent


def out_dir() -> Path:
    return v2_dir() / OUT


# ---------------------------------------------------------------- pure helpers

def ranking(scores: np.ndarray, links: np.ndarray, dist: np.ndarray, here: int) -> tuple[int, tuple]:
    """(1-based rank of the first optimal link in the whole list or 0, ties at the k boundaries for k = 1, 2, 10).

    Stable descending order: equal scores keep the graph link order. A tie at k means the k-th and (k+1)-th scores
    are equal, so the top k depends on the link order."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    ok = dist[links[order]] == here - 1
    first = int(np.argmax(ok)) + 1 if ok.any() else 0
    s = np.asarray(scores)[order]
    ties = tuple(int(len(s) > k and s[k - 1] == s[k]) for k in KS)
    return first, ties


def intro_arm(title: np.ndarray, intro: np.ndarray, missing: np.ndarray) -> np.ndarray:
    """Intro scores; a candidate without a usable intro keeps its title score."""
    return np.where(missing, title, intro)


def hit(rank: np.ndarray, k: int) -> np.ndarray:
    return (rank >= 1) & (rank <= k)


def transitions(before: np.ndarray, after: np.ndarray) -> dict:
    """0 -> 1 gained, 1 -> 0 lost, 1 -> 1 kept, 0 -> 0 missed (state counts)."""
    b, a = before.astype(bool), after.astype(bool)
    return {"n01": int((~b & a).sum()), "n10": int((b & ~a).sum()), "n11": int((b & a).sum()),
            "n00": int((~b & ~a).sum())}


def rates(t: dict) -> dict:
    n = t["n01"] + t["n10"] + t["n11"] + t["n00"]
    fix, keep = t["n01"] + t["n00"], t["n10"] + t["n11"]
    return {"N": n, "improvement": t["n01"] / fix if fix else "tanımsız",
            "loss": t["n10"] / keep if keep else "tanımsız",
            "net": (t["n01"] - t["n10"]) / n if n else "tanımsız"}


def draw_counts(n_targets: int, reps: int = BOOTSTRAP["reps"], seed: int = BOOTSTRAP["seed"]) -> np.ndarray:
    """reps x n_targets: how often each sorted target is drawn; one matrix shared by every comparison."""
    draws = np.random.default_rng(seed).integers(0, n_targets, size=(reps, n_targets))
    return np.stack([np.bincount(d, minlength=n_targets) for d in draws]).astype(np.float64)


def per_target(t_idx: np.ndarray, values: np.ndarray, n_targets: int) -> np.ndarray:
    return np.bincount(t_idx, weights=np.asarray(values, dtype=np.float64), minlength=n_targets)


def ratio_diff(w: np.ndarray, num_a, den_a, num_b=None, den_b=None) -> dict:
    """Point value and percentile 95% interval of num_a/den_a (- num_b/den_b), recomputed in every replicate from
    the per-target sums; replicates with an empty denominator are counted and left out."""
    def ratio(num, den):
        top, bottom = w @ num, w @ den
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1), np.nan), bottom > 0

    ra, oka = ratio(num_a, den_a)
    point = num_a.sum() / den_a.sum() if den_a.sum() else np.nan
    if num_b is not None:
        rb, okb = ratio(num_b, den_b)
        ra, oka = ra - rb, oka & okb
        point = point - (num_b.sum() / den_b.sum() if den_b.sum() else np.nan)
    vals = ra[oka]
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals.size else None
    return {"value": float(point) if np.isfinite(point) else "tanımsız", "ci95": ci, "empty_reps": int((~oka).sum())}


def vector_flags(texts: list[str], vectors: np.ndarray, block: int = 4096) -> np.ndarray:
    """Usable rows: non-empty text (the explicit missing marker) and a finite unit-length vector."""
    ok = np.array([bool(t.strip()) for t in texts])
    for i in range(0, len(vectors), block):
        v = np.asarray(vectors[i:i + block], dtype=np.float64)
        ok[i:i + block] &= np.isfinite(v).all(axis=1) & (np.abs(np.linalg.norm(v, axis=1) - 1) < NORM_TOL)
    return ok


# ---------------------------------------------------------------- history, verify, register

def stage_history(phase: str) -> None:
    import nav_r1_pools as r1

    path = out_dir() / "code_history.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current = sha256(Path(r1.__file__).resolve())
    manifest = json.loads((r1.out_dir() / "manifest.json").read_text(encoding="utf-8"))
    archived = manifest["inputs"]["code_sha256"]["nav_r1_pools.py"]
    if phase == "before":
        if "before" in record:
            raise SystemExit("history 'before' already recorded; not overwritten")
        if current != archived:
            raise SystemExit(f"nav_r1_pools.py ({current[:12]}) is not the code that produced 18A ({archived[:12]})")
        record["before"] = {"nav_r1_pools.py": current, "matches_18A_manifest": True,
                            "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    else:
        if "before" not in record or "after" in record:
            raise SystemExit("history needs exactly one 'before' and no 'after'")
        if current == record["before"]["nav_r1_pools.py"]:
            raise SystemExit("nav_r1_pools.py unchanged")
        record["after"] = {"nav_r1_pools.py": current, "change": "check_audit added to _check_plan (18B, section 1)",
                           "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "note": "18A outputs were produced by the 'before' code; 18A stages are not rerun"}
    out_dir().mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    print(json.dumps(record), flush=True)


def protected_files() -> dict:
    """Hashes of the earlier measurement records that must stay unchanged (12, 17, 18A)."""
    names = {"12": ("manifest.json", "pools.json"), "17": ("verify.json", "decision.json", "models.json"),
             "18A": ("audit_17.json", "settings.json", "manifest.json", "pools.json")}
    out = {f"{d}/{n}": sha256(v2_dir() / d / n) for d, files in names.items() for n in files}
    for d in ("12", "18A"):
        for c in json.loads((v2_dir() / d / "manifest.json").read_text(encoding="utf-8"))["chunks"]:
            out[f"{d}/chunks/{c['file']}"] = sha256(v2_dir() / d / "chunks" / c["file"])
    return out


def _check_18A() -> None:
    import nav_r1_pools as r1

    r1._check_plan()  # 18A plan and the audit chain of 17, before any selection record or R2 data


def _load_chunks(folder: Path) -> tuple[dict, dict]:
    from nav_r1_pools import _load_chunks as load

    return load(folder)


def _rows(folder: Path, fields) -> dict:
    _m, c = _load_chunks(folder)
    rows = {n: c["rows"][:, i] for i, n in enumerate(fields)}
    key = (rows["seed"] * 10_000 + rows["game"]) * 1_000 + rows["clicks"]
    order = np.argsort(key, kind="stable")
    if len(np.unique(key)) != len(key):
        raise ValueError(f"Duplicate row keys in {folder}")
    return {"key": key[order], **{k: v[order] for k, v in rows.items()}}


def addendum(r12: dict, r18: dict, p18: dict) -> dict:
    """18A review addendum from the recorded ranks of 12 (H1, H6) and 18A (H8) only; no candidate intro is used."""
    if not np.array_equal(r12["key"], r18["key"]):
        raise ValueError("12 and 18A row keys differ")
    has = r12["optimal"] > 0
    layer = np.where(r12["remaining"] >= 4, 4, r12["remaining"])
    scopes = {"start": (r12["clicks"] == 0) & (r12["seed"] == 0), "optimal_prefix": r12["on_path"] == 1,
              "all_visits": np.ones(len(has), bool)}
    h1, h6, h8 = r12["H1_rank"], r12["H6_rank"], r18["H8_rank"]
    table = {}
    for s, m in scopes.items():
        table[s] = {}
        for name, lm in (("2", layer == 2), ("3", layer == 3), ("4+", layer == 4), ("all", np.ones(len(has), bool))):
            sel = m & lm & has
            both = sel & (h1 > 0) & (h8 > 0)
            table[s][name] = {"N": int(sel.sum()), "H1_top1": int((sel & (h1 == 1)).sum()),
                              "H8_top1": int((sel & (h8 == 1)).sum()), "H6_top1": int((sel & (h6 == 1)).sum()),
                              "H1_top10": int((sel & (h1 > 0)).sum()), "H8_top10": int((sel & (h8 > 0)).sum()),
                              "both_top10": int(both.sum()), "both_top10_H1_top1": int((both & (h1 == 1)).sum()),
                              "both_top10_H8_top1": int((both & (h8 == 1)).sum())}
    h6_same = bool(np.array_equal(h6 == 1, h1 == 1))
    av = table["all_visits"]
    expected_ok = {k: (av[k]["N"], av[k]["H1_top1"], av[k]["H8_top1"]) == v for k, v in EXPECTED_ADDENDUM.items()}
    strata = {f"{a}-{b}": {d: p18["paired_by_start_distance"][f"{a}-{b}"][d]["difference_tasks"]
                           for d in ("2", "3", "4", "5")} for a, b in (("H8", "H1"), ("H8", "H6"))}
    return {"rank1_by_remaining": table, "h6_top1_equals_h1_top1": h6_same, "expected_counts_match": expected_ok,
            "paired_by_start_distance": strata, "h8_minus_h6": p18["paired"]["H8-H6"]}


def stage_verify() -> None:
    import nav_r1_pools as r1

    _check_18A()
    started = time.perf_counter()
    errors = []
    m18 = json.loads((r1.out_dir() / "manifest.json").read_text(encoding="utf-8"))
    s18 = json.loads((r1.out_dir() / "settings.json").read_text(encoding="utf-8"))
    p18 = json.loads((r1.out_dir() / "pools.json").read_text(encoding="utf-8"))
    p12 = json.loads((v2_dir() / "12" / "pools.json").read_text(encoding="utf-8"))
    models17 = json.loads((v2_dir() / "17" / "models.json").read_text(encoding="utf-8"))["models"]
    checks = {
        "r1_reference_H8": p18["selection_rule"]["r1_first"] == "H8",
        "r0_reference_H6": p12["selection_rule"]["best_r0"] == "H6",
        "h8_reach_2353": p18["reachability"]["H8"]["reachable"] == 2353,
        "h6_reach_2296": p18["reachability"]["H6"]["reachable"] == 2296,
        "h8_minus_h6_57": p18["paired"]["H8-H6"]["difference_tasks"] == 57,
        "models_in_18A_settings_equal_17": s18["plan"]["models"] == {m: models17[m] for m in ("n4", "h7", "h8")},
        "h8_sha_18A_run": m18["inputs"]["h8_sha256"] == models17["h8"]["sha256"],
        "h7_sha_18A_run": m18["inputs"]["h7_sha256"] == models17["h7"]["sha256"],
        "n4_sha_18A_run": m18["inputs"]["n4_sha256"] == models17["n4"]["sha256"],
        "h8_file_now": sha256(h14.out_dir() / "models" / "h8.txt") == models17["h8"]["sha256"],
        "settings_sha_in_18A_manifest": m18["inputs"]["settings_sha256"] == sha256(r1.out_dir() / "settings.json"),
        "n4_plus_untrained": (n4p := json.loads((v2_dir() / "17" / "decision.json").read_text(encoding="utf-8"))
                              ["n4_plus"])["trained"] is False and n4p["model_path"] == "",
    }
    errors += [f"18A input check failed: {k}" for k, v in checks.items() if not v]
    from nav_r0_pools import ROW_FIELDS as ROWS12

    r12 = _rows(v2_dir() / "12", ROWS12)
    r18 = _rows(r1.out_dir(), r1.ROW_FIELDS)
    add = addendum(r12, r18, p18)
    if not add["h6_top1_equals_h1_top1"]:
        errors.append("H6 first rank differs from H1 first rank")
    if not all(add["expected_counts_match"].values()):
        errors.append(f"addendum counts differ from the prompt's control values: {add['expected_counts_match']}")
    if errors:
        print("18B VERIFY FAILED:\n  " + "\n  ".join(errors), file=sys.stderr, flush=True)
        raise SystemExit(2)
    record = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": checks, "addendum": add,
              "protected_files": protected_files(), "seconds": round(time.perf_counter() - started, 1)}
    out_dir().mkdir(parents=True, exist_ok=True)
    write_json(out_dir() / "verify_18A.json", record)
    print(json.dumps({"ok": True, "checks": all(checks.values()), "addendum": add["expected_counts_match"]}),
          flush=True)


def plan() -> dict:
    from data.embeddings import embedding_path
    from data.trwiki_texts import TEXTS_PATH

    return {
        "question": "same recorded state, same valid candidates: how often does scoring the candidate intro instead "
                    "of the candidate title bring an optimal link into / out of the top 2 and top 10",
        "representation": {"model": "Bilge-embedding-1B (local, sts prompt, 512 tokens), as in data.embeddings",
                           "title_vectors": str(embedding_path("bilge", "title").name),
                           "intro_vectors": str(embedding_path("bilge", "intro").name),
                           "texts": TEXTS_PATH.name, "normalisation": "rows unit length; cosine = dot product "
                                                                      "(information.EmbeddingInformation)",
                           "if_missing": "stop (ENGELLENDİ); no other model"},
        "scores": {"title_arm": "EmbeddingInformation.title_scores = titles[v] . intros[t]",
                   "intro_arm": "EmbeddingInformation.intro_scores = intros[v] . intros[t]",
                   "target": "the same target intro vector in both arms", "dtype": "float32 as stored"},
        "missing": {"candidate_intro": "empty intro text in texts.tsv or a non-finite / non-unit vector: the "
                                       "candidate keeps its title score in the intro arm; flagged and counted",
                    "target_intro_or_candidate_title": "the state leaves both arms; reason counted",
                    "sensitivity": "states with no candidate missing an intro"},
        "ties": "stable argsort(-score): equal scores keep the graph link order; ties at k = 1, 2, 10 counted",
        "candidates": "all valid links of the current page minus the visited prefix up to that click (no future "
                      "route); a visible target is clicked automatically (no row)",
        "label": "d(v, t) = d(u, t) - 1 (BFS, label only); every optimal link counts",
        "layers": "remaining distance 2 and 3 only (not the start distance)",
        "scopes": {"start": "clicks 0, seed 0 (one per task)", "optimal_prefix": "on_path rows of the three seeds",
                   "all_visits": "every recorded row"},
        "expected_counts": EXPECTED,
        "denominators": {"all": "every matched state (no optimal link: both arms 0)",
                         "with_optimal": "states with at least one optimal valid link (comparable to 18A)",
                         "short_lists": "<= 10 valid links, shown apart"},
        "preregistered": ["top-2 and top-10 hit of the first optimal link, title -> intro transitions n01 / n10 / "
                          "n11 / n00, improvement n01/(n01+n00), loss n10/(n10+n11), net (n01-n10)/N"],
        "exploratory": ["top-1 and full-list MRR", "conditional top-1 = top-1 / top-10 per method and on the same "
                        "rows", "H8 (18A recorded pool rank, truncated at 10) at k = 1, 2, 10 and MRR@10 on the "
                        "same rows; intro vs H8 includes a representation and a ranker difference",
                        "18A addendum (first rank by remaining distance), already seen in 18A's records",
                        "these were asked after 18A's results; they do not change pools or information regimes"],
        "cross_checks": ["12's rows: remaining, on_path, links, optimal", "N4 rank vs 12's H1 rank (top 10)",
                         "title arm top 10 vs 12's H4 rank", "naive rank recomputation on one state per target"],
        "bootstrap": BOOTSTRAP | {"draws": "one matrix over the 800 sorted targets; numerator and denominator "
                                           "recomputed per replicate; empty denominators counted"},
        "not_used": "no game, SPL, optimal-route, browsing-cost or training conclusion; R2 never leaves this report",
        "workers": WORKERS, "chunk_targets": CHUNK_TARGETS}


def stage_register() -> None:
    _check_18A()
    if not (out_dir() / "verify_18A.json").exists():
        raise SystemExit("verify not done")
    path = out_dir() / "settings.json"
    record = {"plan": plan(), "registered": time.strftime("%Y-%m-%d %H:%M:%S"),
              "code_sha256": {p.name: sha256(p) for p in (Path(__file__).resolve(),
                                                           Path(__file__).resolve().parent / "information.py")},
              "verify_sha256": sha256(out_dir() / "verify_18A.json")}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["plan"] != json.loads(json.dumps(record["plan"])):
            raise SystemExit("settings.json differs: the method is frozen")
        print("method already registered and unchanged", flush=True)
        return
    write_json(path, record)
    print(f"registered {path} ({sha256(path)[:16]})", flush=True)


def _check_settings() -> None:
    _check_18A()
    path = out_dir() / "settings.json"
    if not path.exists() or json.loads(path.read_text(encoding="utf-8"))["plan"] != json.loads(json.dumps(plan())):
        raise SystemExit("18B method not registered or changed")


# ---------------------------------------------------------------- run (selection data and R2)

def vector_inputs() -> dict:
    """Identity of the local Bilge vectors and texts; usable-row flags saved for the workers."""
    from data.embeddings import embedding_path
    from data.trwiki_texts import TEXTS_PATH, load_texts

    path = out_dir() / "vector_flags.npz"
    titles, intros = load_texts()
    tv = np.load(embedding_path("bilge", "title"), mmap_mode="r")
    iv = np.load(embedding_path("bilge", "intro"), mmap_mode="r")
    info = {"title_shape": list(tv.shape), "intro_shape": list(iv.shape), "dtype": [str(tv.dtype), str(iv.dtype)],
            "texts_rows": len(titles)}
    if not (tv.shape == iv.shape and tv.shape[0] == len(titles) == len(intros)):
        raise SystemExit(f"Bilge vectors and texts do not align: {info}")
    if not path.exists():
        np.savez_compressed(path, title_ok=vector_flags(titles, tv), intro_ok=vector_flags(intros, iv))
    with np.load(path) as f:
        title_ok, intro_ok = f["title_ok"], f["intro_ok"]
    info |= {"title_unusable": int((~title_ok).sum()), "intro_unusable": int((~intro_ok).sum()),
             "intro_text_empty": int(sum(not t.strip() for t in intros)),
             "title_sha256": sha256(embedding_path("bilge", "title")),
             "intro_sha256": sha256(embedding_path("bilge", "intro")), "texts_sha256": sha256(TEXTS_PATH),
             "flags_sha256": sha256(path)}
    return info


def init() -> None:
    from nav_pre_rl import _WORLD
    from nav_r0_pools import COL
    from nav_route_audit import OUT as AUDIT
    from nav_route_audit import originals
    from nav_route_limits import init_limits

    init_limits()  # N4 ranker, Bilge vectors (EmbeddingInformation), selection pairs (load_development_set)
    WORLD.update(_WORLD)
    WORLD["runs"] = [g for _p, g, _d in originals()]
    with np.load(v2_dir().parent / AUDIT / "replay.npz") as f:
        rec = f["records"]
    key = rec[:, COL["seed"]].astype(np.int64) * 10_000 + rec[:, COL["game"]].astype(np.int64)
    order = np.argsort(key, kind="stable")
    WORLD["rows"] = rec[order], np.searchsorted(key[order], np.arange(3 * 10_000 + 1, dtype=np.int64))
    WORLD["col"] = COL
    with np.load(out_dir() / "vector_flags.npz") as f:
        WORLD["title_ok"], WORLD["intro_ok"] = f["title_ok"], f["intro_ok"]


def naive_first_rank(scores, links, dist, here) -> int:
    """Independent check: plain Python sort by (-score, link position)."""
    order = sorted(range(len(links)), key=lambda i: (-float(scores[i]), i))
    for r, i in enumerate(order, 1):
        if dist[links[i]] == here - 1:
            return r
    return 0


def evaluate_target(group: list[int]):
    graph, pairs, n4, bilge = WORLD["graph"], WORLD["pairs"], WORLD["ranking"], WORLD["bilge"]
    col, title_ok, intro_ok = WORLD["col"], WORLD["title_ok"], WORLD["intro_ok"]
    target = int(pairs.targets[group[0]])
    dist = graph.distances_to(target)
    cache: dict = {}
    naive = [0, 0]

    def state(path: tuple):
        if path not in cache:
            cur, step = path[-1], len(path) - 1
            links = graph.neighbors(cur)
            links = links[~np.isin(links, path)]
            nodes = stable_order(n4.title_scores(links, target, cur, step), links) if links.size else links
            extra = None
            if dist[cur] in LAYERS:
                ok = dist[nodes] == dist[cur] - 1
                n4_rank = int(np.argmax(ok)) + 1 if ok.any() else 0
                missing = ~intro_ok[links]
                opt = dist[links] == dist[cur] - 1
                exclude = 1 if not intro_ok[target] else 2 if not title_ok[links].all() else 0
                t0 = time.perf_counter()
                s_title = np.asarray(bilge.title_scores(links, target, cur, step))
                t1 = time.perf_counter()
                s_intro = intro_arm(s_title, np.asarray(bilge.intro_scores(links, target, cur, step)), missing)
                t2 = time.perf_counter()
                rt, tt = ranking(s_title, links, dist, dist[cur])
                ri, ti = ranking(s_intro, links, dist, dist[cur])
                if naive[0] == 0:  # one independent recomputation per target
                    naive[0] = 1
                    if (naive_first_rank(s_title, links, dist, dist[cur]), naive_first_rank(
                            s_intro, links, dist, dist[cur])) != (rt, ri):
                        raise ValueError(f"Naive rank check failed: target {target}, path {path}")
                    naive[1] += 1
                extra = (exclude, n4_rank, rt, ri, int(missing.sum()), int((missing & opt).sum()), *tt, *ti,
                         t1 - t0, t2 - t1)
            cache[path] = links, nodes, extra
        return cache[path]

    rows = []
    for game in group:
        start = int(pairs.starts[game])
        for seed in range(3):
            rec, bounds = WORLD["rows"]
            saved = rec[bounds[seed * 10_000 + game]:bounds[seed * 10_000 + game + 1]]
            path = (start,)
            for row in saved:
                cur, step = path[-1], len(path) - 1
                links, nodes, extra = state(path)
                ok = dist[nodes] == dist[cur] - 1
                rank = int(np.argmax(ok)) + 1 if ok.any() else 0
                a1 = int(np.argmax(bilge.title_scores(nodes[:K], target, cur, step)))
                expect = (step, dist[cur], ok[0], ok[a1], 0 < rank <= K, rank, a1)
                got = tuple(row[col[c]] for c in ("clicks", "remaining", "a0_ok", "a1_ok", "pool_ok",
                                                  "n4_best_rank", "a1_rank"))
                if not np.allclose(np.asarray(expect, dtype=float), np.asarray(got, dtype=float)):
                    raise ValueError(f"Rebuild mismatch: seed {seed}, game {game}, step {step}")
                if extra is not None:
                    rows.append((seed, game, step, dist[cur], row[col["on_path"]], len(links), int(ok.sum()), *extra))
                path = (*path, int(nodes[a1 if row[col["action"]] else 0]))
            games = WORLD["runs"][seed]
            if (dist[path[-1]] != 1 or len(saved) + 1 != games[game, 3]) if games[game, 1] else \
                    (len(saved) != 100 or games[game, 3] != 100):
                raise ValueError(f"Outcome mismatch: seed {seed}, game {game}")
    return rows, naive[1], working_set_mb()


def inputs() -> dict:
    import nav_r1_pools as r1
    from nav_rankers import ranker_dir
    from nav_route_audit import OUT as AUDIT

    return {"replay_sha256": sha256(v2_dir().parent / AUDIT / "replay.npz"),
            "n4_sha256": sha256(ranker_dir("rankers_v1") / "C_lambdarank.txt"),
            "settings_sha256": sha256(out_dir() / "settings.json"),
            "vectors": vector_inputs(),
            "code_sha256": {p.name: sha256(p) for p in (Path(__file__).resolve(), Path(r1.__file__).resolve())}}


def stage_run(workers: int = WORKERS) -> None:
    from nav_sets import load_development_set

    _check_settings()
    pairs = load_development_set("selection")
    targets = np.unique(pairs.targets)
    groups = [np.flatnonzero(pairs.targets == t).tolist() for t in targets]
    out = out_dir()
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    ins = inputs()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else \
        {"inputs": ins, "chunks": [], "memory_mb": None}
    if manifest["inputs"] != json.loads(json.dumps(ins)):
        raise ValueError("Inputs or code changed since the completed chunks; refusing to mix versions")
    for entry in manifest["chunks"]:
        if sha256(out / "chunks" / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {entry['file']}")
    executor = ProcessPoolExecutor(max_workers=workers, initializer=init)
    peak, started = 0.0, time.perf_counter()
    for c in range(len(manifest["chunks"]), (len(groups) + CHUNK_TARGETS - 1) // CHUNK_TARGETS):
        t0 = time.perf_counter()
        rows, checked = [], 0
        for r, n, memory in executor.map(evaluate_target, groups[c * CHUNK_TARGETS:(c + 1) * CHUNK_TARGETS]):
            rows += r
            checked += n
            peak = max(peak, memory[1])
        name = f"chunk_{c:02d}.npz"
        tmp = out / "chunks" / f"chunk_{c:02d}.tmp.npz"
        np.savez_compressed(tmp, rows=np.asarray(rows, dtype=np.float64))
        os.replace(tmp, out / "chunks" / name)
        manifest["chunks"].append({"file": name, "sha256": sha256(out / "chunks" / name),
                                   "targets": len(groups[c * CHUNK_TARGETS:(c + 1) * CHUNK_TARGETS]),
                                   "naive_checks": checked, "seconds": round(time.perf_counter() - t0, 1)})
        manifest["memory_mb"] = {"workers": workers, "peak_worker_working_set": round(peak)}
        write_json(manifest_path, manifest)
        print(f"Chunk {c}: {len(rows)} rows, {time.perf_counter() - t0:.0f} s ({time.perf_counter() - started:.0f} s)"
              f", worker peak {peak:.0f} MB", flush=True)
    executor.shutdown()
    print("All chunks done", flush=True)


# ---------------------------------------------------------------- report

def summarise(rows: dict, m: np.ndarray, t_idx: np.ndarray, w, n_t: int, boot: bool) -> dict:
    title, intro, h8, h1 = rows["title_rank"], rows["intro_rank"], rows["H8_rank"], rows["H1_rank"]
    out = {"N": int(m.sum())}
    pt = lambda x: per_target(t_idx[m], x[m], n_t)  # noqa: E731
    one = np.ones(len(title))
    for k in KS:
        a, b, c = hit(title, k), hit(intro, k), hit(h8, k)
        tr = transitions(a[m], b[m])
        entry = {"title": int(a[m].sum()), "intro": int(b[m].sum()), "H8": int(c[m].sum()),
                 "H1": int(hit(h1, k)[m].sum()), "title_to_intro": tr | rates(tr),
                 "H8_to_intro": (t8 := transitions(c[m], b[m])) | rates(t8)}
        if boot:
            entry["ci_intro_minus_title"] = ratio_diff(w, pt(b), pt(one), pt(a), pt(one))
            entry["ci_intro_minus_H8"] = ratio_diff(w, pt(b), pt(one), pt(c), pt(one))
            if k in (2, 10):
                entry["ci_improvement"] = ratio_diff(w, pt(~a & b), pt(~a))
                entry["ci_loss"] = ratio_diff(w, pt(a & ~b), pt(a))
        out[f"top{k}"] = entry
    rr = lambda r, cap=None: np.where((r > 0) & ((r <= cap) if cap else True), 1.0 / np.maximum(r, 1), 0.0)  # noqa
    out["mrr"] = {"title": float(rr(title)[m].mean()) if m.any() else "tanımsız",
                  "intro": float(rr(intro)[m].mean()) if m.any() else "tanımsız"}
    out["mrr10"] = {p: float(rr(r, K)[m].mean()) if m.any() else "tanımsız"
                    for p, r in (("title", title), ("intro", intro), ("H8", h8), ("H1", h1))}
    if boot:
        out["mrr"]["ci_intro_minus_title"] = ratio_diff(w, pt(rr(intro)), pt(one), pt(rr(title)), pt(one))
        out["mrr10"]["ci_intro_minus_H8"] = ratio_diff(w, pt(rr(intro, K)), pt(one), pt(rr(h8, K)), pt(one))
    cond = {}
    for p, r in (("title", title), ("intro", intro), ("H8", h8), ("H1", h1)):
        t10 = int(hit(r, K)[m].sum())
        cond[p] = {"top1": int(hit(r, 1)[m].sum()), "top10": t10,
                   "rate": int(hit(r, 1)[m].sum()) / t10 if t10 else "tanımsız"}
    if boot:
        cond["ci_intro_minus_title"] = ratio_diff(w, pt(hit(intro, 1)), pt(hit(intro, K)), pt(hit(title, 1)),
                                                  pt(hit(title, K)))
    out["conditional_top1"] = cond
    same = {}
    for a_name, b_name, a, b in (("title", "intro", title, intro), ("H8", "intro", h8, intro),
                                 ("H1", "H8", h1, h8)):
        both = m & hit(a, K) & hit(b, K)
        same[f"{a_name}_vs_{b_name}"] = {"N": int(both.sum()), a_name: int((both & (a == 1)).sum()),
                                         b_name: int((both & (b == 1)).sum())}
        if boot:
            bm = both[m]
            same[f"{a_name}_vs_{b_name}"]["ci_second_minus_first"] = ratio_diff(
                w, per_target(t_idx[m], (b[m] == 1) & bm, n_t), per_target(t_idx[m], bm, n_t),
                per_target(t_idx[m], (a[m] == 1) & bm, n_t), per_target(t_idx[m], bm, n_t))
    out["same_rows_top1"] = same
    return out


def stage_report() -> None:
    import nav_r1_pools as r1
    from nav_r0_pools import ROW_FIELDS as ROWS12
    from nav_sets import load_development_set

    _check_settings()
    started = time.perf_counter()
    path = out_dir() / "as6.json"
    if path.exists():
        raise FileExistsError(path)
    before = json.loads((out_dir() / "verify_18A.json").read_text(encoding="utf-8"))["protected_files"]
    m18b, c18b = _load_chunks(out_dir())
    rows = {n: c18b["rows"][:, i] for i, n in enumerate(ROW_FIELDS)}
    key = (rows["seed"] * 10_000 + rows["game"]) * 1_000 + rows["clicks"]
    order = np.argsort(key, kind="stable")
    rows = {k: v[order] for k, v in rows.items()}
    key = key[order]
    r12 = _rows(v2_dir() / "12", ROWS12)
    r18 = _rows(r1.out_dir(), r1.ROW_FIELDS)
    pick = np.isin(r12["remaining"], LAYERS)
    if not np.array_equal(r12["key"][pick], key) or len(np.unique(key)) != len(key):
        raise ValueError("18B rows are not exactly 12's d = 2 / 3 rows")
    match = {f: bool(np.array_equal(r12[f][pick], rows[f])) for f in ("remaining", "on_path", "links", "optimal")}
    h1_10 = np.where(rows["n4_rank"] <= K, rows["n4_rank"], 0)
    t_10 = np.where(rows["title_rank"] <= K, rows["title_rank"], 0)
    match["N4_rank_vs_12_H1"] = bool(np.array_equal(h1_10, r12["H1_rank"][pick]))
    match["title_top10_vs_12_H4"] = bool(np.array_equal(t_10, r12["H4_rank"][pick]))
    if not all(match.values()):
        raise ValueError(f"Cross-checks failed: {match}")
    rows["H1_rank"], rows["H8_rank"] = r12["H1_rank"][pick], r18["H8_rank"][pick]
    pairs = load_development_set("selection")
    targets = np.unique(pairs.targets)
    t_idx = np.searchsorted(targets, pairs.targets[rows["game"].astype(int)])
    w = draw_counts(len(targets))
    scopes = {"start": (rows["clicks"] == 0) & (rows["seed"] == 0), "optimal_prefix": rows["on_path"] == 1,
              "all_visits": np.ones(len(key), bool)}
    kept = rows["exclude"] == 0
    has = rows["optimal"] > 0
    counts, tables = {}, {}
    for s, sm in scopes.items():
        counts[s], tables[s] = {}, {}
        for d in LAYERS:
            lm = sm & (rows["remaining"] == d)
            counts[s][d] = {"states": int(lm.sum()), "without_optimal": int((lm & ~has).sum()),
                            "excluded": {EXCLUDE[c]: int((lm & (rows["exclude"] == c)).sum()) for c in (1, 2)},
                            "short_lists": int((lm & kept & has & (rows["links"] <= K)).sum()),
                            "states_with_missing_intro": int((lm & kept & (rows["intro_missing"] > 0)).sum()),
                            "candidates_missing_intro": int(rows["intro_missing"][lm & kept].sum()),
                            "optimal_candidates_missing_intro": int(rows["optimal_intro_missing"][lm & kept].sum()),
                            "ties": {f"{a}_tie{k}": int(rows[f"{a}_tie{k}"][lm & kept].sum())
                                     for a in ("title", "intro") for k in KS}}
            base = lm & kept
            tables[s][d] = {
                "all": summarise(rows, base, t_idx, w, len(targets), True),
                "with_optimal": summarise(rows, base & has, t_idx, w, len(targets), True),
                "short_lists": summarise(rows, base & has & (rows["links"] <= K), t_idx, w, len(targets), False),
                "long_lists": summarise(rows, base & has & (rows["links"] > K), t_idx, w, len(targets), False),
                "complete_intros": summarise(rows, base & has & (rows["intro_missing"] == 0), t_idx, w,
                                             len(targets), s == "all_visits")}
    consistency = {s: {d: counts[s][d]["states"] for d in LAYERS} for s in SCOPES}
    consistency["without_optimal"] = {d: counts["all_visits"][d]["without_optimal"] for d in LAYERS}
    if json.loads(json.dumps(consistency)) != json.loads(json.dumps(EXPECTED)):
        raise ValueError(f"Counts differ from the expected values: {consistency}")
    after = protected_files()
    timing = {a: {"mean_ms": float(rows[f"t_{a}"].mean() * 1000), "p50_ms": float(np.median(rows[f"t_{a}"]) * 1000),
                  "p95_ms": float(np.percentile(rows[f"t_{a}"], 95) * 1000)} for a in ("title", "intro")}
    report = {"rows": int(len(key)), "cross_checks": match, "consistency": consistency, "counts": counts,
              "tables": tables, "timing_per_row_ms": timing, "memory_mb": m18b["memory_mb"],
              "run_seconds": sum(e["seconds"] for e in m18b["chunks"]),
              "naive_rank_checks": sum(e["naive_checks"] for e in m18b["chunks"]),
              "protected_unchanged": before == after, "inputs": m18b["inputs"],
              "seconds": round(time.perf_counter() - started, 1)}
    if before != after:
        raise ValueError("Earlier measurement records changed")
    write_json(path, json.loads(json.dumps(report, default=float)))
    print(json.dumps({"consistency": consistency, "cross_checks": match}, default=str), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("history", "verify", "register", "run", "report"))
    parser.add_argument("--phase", choices=("before", "after"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args(argv)
    if args.stage == "history":
        stage_history(args.phase)
    elif args.stage == "run":
        stage_run(args.workers)
    else:
        {"verify": stage_verify, "register": stage_register, "report": stage_report}[args.stage]()


if __name__ == "__main__":
    main(sys.argv[1:])
