"""Tables of the last-approach analysis (P2, session 11) from the saved replay rows, the rebuilt states and the
session-10 text index. Exploratory: no model, threshold or pool definition is changed by these results."""
import json
import time
from collections import defaultdict

import numpy as np

from nav_last_approach import BRANCH_FIELDS, BUDGET, COL, STATE_FIELDS, out_dir, per_state, sha256, write_json
from nav_metrics import task_id
from nav_route_audit import OUT as AUDIT
from nav_route_audit import originals
from nav_route_report import arrival, risk
from nav_sets import load_development_set, nav_root
from nav_text_index import EDGE_CLASSES, KIND, LINK_KINDS, classify_edges, merge_masks, template_closure, unblob
from nav_text_index import out_dir as index_dir

END_SECTIONS = ("kaynakça", "kaynaklar", "dış bağlantılar", "notlar", "dipnotlar", "ayrıca bakınız", "ilgili maddeler")
ERRORS = ("outside_top10", "outside_proposals", "policy")


def section_type(index: int, title: str, intro: int) -> str:
    if index == intro or index == 0:
        return "intro"
    t = title.strip().lower()
    return "end" if any(t.startswith(s) for s in END_SECTIONS) else "body"


def replay_rows():
    with np.load(nav_root() / AUDIT / "replay.npz") as f:
        rec = f["records"]
    return {name: rec[:, i] for name, i in COL.items()}


def outcome_tables(r: dict, runs: list, distances: np.ndarray) -> dict:
    seed, game = r["seed"].astype(int), r["game"].astype(int)
    won = np.array([g[:, 1].astype(bool) for g in runs])
    length = np.array([g[:, 3] for g in runs])
    extra = length - distances[None, :]
    group = np.where(~won, "loss", np.where(extra <= 10, "short_win", "long_win"))
    out = {"games": {g: int((group == g).sum()) for g in ("short_win", "long_win", "loss")},
           "games_by_seed": {g: (group == g).sum(axis=1).tolist() for g in ("short_win", "long_win", "loss")}}
    row_group = group[seed, game]
    first = r["first_error"].astype(int)
    rem = np.minimum(r["remaining"], 5).astype(int)
    for g in ("short_win", "long_win", "loss"):
        pick = (row_group == g) & (first > 0)
        table = {}
        for d in (2, 3, 4, 5):
            types = np.bincount(first[pick & (rem == d)], minlength=4)[1:]
            table[str(d)] = dict(zip(ERRORS, types.tolist(), strict=True))
        no_error = int(((group == g).sum()) - pick.sum())
        out[g] = {"first_error_by_remaining": table, "no_first_error": no_error}
    # Losses: closest distance with budget left and whether a correct link was ever offered
    lost = row_group == "loss"
    budget = r["clicks"] <= BUDGET - 2
    key = seed * 10_000 + game
    sub = lost & budget
    keys, inv = np.unique(key[sub], return_inverse=True)
    closest = np.full(len(keys), 99)
    np.minimum.at(closest, inv, r["remaining"][sub].astype(int))
    offered = {}
    for name, flag in (("top10", r["pool_ok"] == 1), ("proposals", (r["a0_ok"] == 1) | (r["a1_ok"] == 1)),
                       ("n4_first", r["a0_ok"] == 1)):
        for d in (2, 3):
            m = sub & (r["remaining"] == d)
            k2, inv2 = np.unique(key[m], return_inverse=True)
            ever = np.zeros(len(k2))
            np.maximum.at(ever, inv2, flag[m].astype(float))
            offered[f"{name}_at_d{d}"] = {"games_reaching": len(k2), "offered_at_least_once": int(ever.sum())}
    out["loss_closest_distance"] = {str(d): int((closest == d).sum()) for d in sorted(set(closest.tolist()))}
    out["loss_correct_offered"] = offered
    return out


def first_error_tables(r: dict, distances: np.ndarray) -> dict:
    rem = np.minimum(r["remaining"], 5)
    by_distance = {str(d): risk(r, rem == d) for d in (2, 3, 4, 5)}
    for row in by_distance.values():
        row["by_type"] = dict(zip(ERRORS, row["by_type"], strict=True))
    start = np.minimum(distances[r["game"].astype(int)], 5)
    at_two = {}
    for label, mask in (("start_two", start == 2), ("arrived_later", start > 2)):
        row = risk(r, (r["remaining"] == 2) & mask)
        row["by_type"] = dict(zip(ERRORS, row["by_type"], strict=True))
        at_two[label] = row
    return {"by_remaining": by_distance, "at_two": at_two,
            "arrival_by_start": {k: v for k, v in arrival(r, distances).items()}}


def branch_tables(branches: np.ndarray) -> dict:
    b = {name: branches[:, i] for i, name in enumerate(BRANCH_FIELDS)}
    out = {}
    for d in (2, 3):
        for e, name in enumerate(ERRORS, 1):
            m = (b["remaining"] == d) & (b["error"] == e)
            out[f"d{d}_{name}"] = {
                "first_errors": int(m.sum()),
                "chosen_branch_completable_by_proposals": int(b["chosen_two"][m].sum()),
                "chosen_branch_completable_by_top10": int(b["chosen_ten"][m].sum()),
                "other_optimal_proposal_existed": int((b["alt_proposal"][m] > 0).sum()),
                "other_optimal_proposal_completable": int(b["alt_proposal_two"][m].sum()),
                "other_optimal_top10_completable_by_proposals": int(b["alt_ten_two"][m].sum()),
                "any_other_optimal_completable_by_proposals": int(b["alt_any_two"][m].sum()),
                "any_other_optimal_completable_by_top10": int(b["alt_any_ten"][m].sum()),
                "no_other_optimal_link": int((b["alt_any"][m] == 0).sum()),
            }
    return out


def load_index(n: int, pages: set[int]):
    """Edge sources of the needed pages: [[link]] kind masks, template-source pairs, first prose occurrence."""
    root = index_dir()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    keys, kinds, prose_rows, trans = [], [], [], defaultdict(list)
    intro_of, sec_title = {}, {}
    for entry in manifest["article_chunks"]:
        path = root / "articles" / entry["file"]
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"Index chunk hash mismatch: {path}")
        with np.load(path) as f:
            pg = f["pages"]
            if not np.isin(pg, list(pages)).any():
                continue
            src = f["link_src"].astype(np.int64)
            m = np.isin(src, list(pages))
            dst, kind = f["link_dst"][m].astype(np.int64), f["link_kind"][m]
            keys.append(src[m] * n + dst)
            kinds.append(kind)
            p = kind == KIND["prose"]
            prose_rows.append(np.column_stack([(src[m] * n + dst)[p], f["link_section"][m][p], f["link_order"][m][p],
                                               (f["link_pos"][m][p] * 1e6).astype(np.int64)]))
            for page, stats in zip(pg.tolist(), f["page_stats"].tolist(), strict=True):
                intro_of[page] = stats[6]
            titles = unblob(f["sec_title_data"], f["sec_title_offsets"])
            for page, index, title in zip(f["sec_page"].tolist(), f["sec_index"].tolist(), titles, strict=True):
                if page in pages:
                    sec_title[(page, index)] = title
            for page, name in zip(f["trans_page"].tolist(), unblob(f["trans_name_data"], f["trans_name_offsets"]),
                                  strict=True):
                if page in pages:
                    trans[page].append(name)
    text_keys, text_masks = merge_masks(np.concatenate(keys), np.concatenate(kinds))
    link_bits = sum(1 << KIND[k] for k in LINK_KINDS)
    all_keys, all_kinds = np.concatenate(keys), np.concatenate(kinds)
    is_link = ((np.int64(1) << all_kinds.astype(np.int64)) & link_bits) > 0
    uk, counts = np.unique(all_keys[is_link], return_counts=True)
    occurrences = dict(zip(uk.tolist(), counts.tolist(), strict=True))
    prose = np.concatenate(prose_rows)
    first_prose = {}
    for key, section, _order, pos in prose[np.lexsort((prose[:, 2], prose[:, 0]))].tolist():
        if key not in first_prose:
            first_prose[key] = (section, pos / 1e6)
    pk, pc = np.unique(prose[:, 0], return_counts=True)
    prose_count = dict(zip(pk.tolist(), pc.tolist(), strict=True))
    t_titles, t_redirects, t_links, t_calls = [], [], defaultdict(set), defaultdict(list)
    for entry in manifest["template_chunks"]:
        with np.load(root / "templates" / entry["file"]) as f:
            base = len(t_titles)
            t_titles += unblob(f["title_data"], f["title_offsets"])
            t_redirects += unblob(f["redirect_data"], f["redirect_offsets"])
            for k, v in zip(f["link_tpl"].tolist(), f["link_dst"].tolist(), strict=True):
                t_links[base + k].add(v)
            for k, name in zip(f["call_tpl"].tolist(), unblob(f["call_name_data"], f["call_name_offsets"]),
                               strict=True):
                t_calls[base + k].append(name)
    closure = template_closure(t_titles, t_redirects, t_links, t_calls)
    tkeys = [u * n + v for u, names in trans.items() for v in set().union(*(closure.get(x, set()) for x in names))]
    template_keys = np.unique(np.asarray(tkeys, dtype=np.int64))
    with np.load(root / "intro_links.npz") as f:
        intro = (f["indptr"], f["indices"])
    return {"text": (text_keys, text_masks), "template_keys": template_keys, "occurrences": occurrences,
            "first_prose": first_prose, "prose_count": prose_count, "intro_of": intro_of, "sec_title": sec_title,
            "intro_links": intro}


def context_tables(states: np.ndarray, valid: np.ndarray, valid_target: np.ndarray, graph, distances) -> dict:
    n = len(graph.indptr) - 1
    st = {name: states[:, i] for i, name in enumerate(STATE_FIELDS)}
    state_index, cand, correct, rank = valid.T
    correct = correct.astype(bool)
    target_of = dict(zip(valid_target[:, 0].tolist(), valid_target[:, 1].tolist(), strict=True))
    cur = st["node"][state_index]
    target = np.array([target_of[i] for i in state_index.tolist()], dtype=np.int64)
    index = load_index(n, set(np.unique(cur).tolist()))
    keys = cur * n + cand
    text_keys, text_masks = index["text"]
    cls, multi = classify_edges(keys, text_keys, text_masks, index["template_keys"])
    ip, ii = index["intro_links"]
    intro_keys = np.repeat(np.arange(n, dtype=np.int64), np.diff(ip)) * n + ii
    intro_tv = (np.isin(target * n + cand, intro_keys) & (cand != target)).astype(float)
    # Page-link features are looked up once per unique (page, link) pair
    ukeys, back = np.unique(keys, return_inverse=True)
    first = [index["first_prose"].get(k) for k in ukeys.tolist()]
    upos = np.array([f[1] if f else np.nan for f in first])
    utypes = np.array(["none" if f is None else
                       section_type(f[0], index["sec_title"].get((k // n, f[0]), ""), index["intro_of"][k // n])
                       for k, f in zip(ukeys.tolist(), first, strict=True)])
    uocc = np.array([index["occurrences"].get(k, 0) for k in ukeys.tolist()], dtype=float)
    uprose = np.array([index["prose_count"].get(k, 0) for k in ukeys.tolist()], dtype=float)
    pos, types, occ, prose_occ = upos[back], utypes[back], uocc[back], uprose[back]
    indeg = np.bincount(graph.indices, minlength=n).astype(float)
    game = st["game"][state_index]
    start_two = distances[game] == 2
    features = {
        "intro_t_to_v": intro_tv,
        "multiple_sources": (multi > 1).astype(float),
        "first_relative_position": pos,
        "link_occurrences": occ,
        "prose_occurrences": prose_occ,
        "n4_rank": rank.astype(float),
        "log_in_degree_diagnostic": np.log1p(indeg[cand]),
    }
    for i, c in enumerate(EDGE_CLASSES):
        features[f"class_{c}"] = (cls == i).astype(float)
    for t in ("intro", "body", "end"):
        features[f"section_{t}"] = np.where(types == "none", np.nan, (types == t).astype(float))
    out = {}
    for label, mask in (("all", np.ones(len(cand), bool)), ("start_two", start_two), ("arrived_later", ~start_two)):
        s, c = state_index[mask], correct[mask]
        states_in = np.unique(s)
        has_correct = np.unique(s[c])
        has_wrong = np.unique(s[~c])
        group = {"states": len(states_in), "pairs_correct": int(c.sum()), "pairs_wrong": int((~c).sum()),
                 "unique_page_link_pairs": int(len(np.unique(keys[mask]))),
                 "unique_candidates": int(len(np.unique(cand[mask]))),
                 "unique_pages": int(len(np.unique(cur[mask]))),
                 "games": int(len(np.unique(st["seed"][states_in] * 10_000 + st["game"][states_in]))),
                 "states_without_correct": int(len(states_in) - len(has_correct)),
                 "states_without_wrong": int(len(states_in) - len(has_wrong)),
                 "features": {name: per_state(s, c, v[mask]) for name, v in features.items()}}
        out[label] = group
    return out


def expected_rows(r: dict, won: np.ndarray) -> int:
    """Rows a correct rebuild produces: all rows of lost games, rows of won games up to their first error."""
    seed, game = r["seed"].astype(int), r["game"].astype(int)
    lost = ~won[seed, game]
    key = seed * 10_000 + game
    order = np.lexsort((r["clicks"], key))
    k, err = key[order], r["first_error"][order] > 0
    starts = np.r_[True, k[1:] != k[:-1]]
    # errors seen before this row within the same game
    cum = np.cumsum(err) - err
    base = np.maximum.accumulate(np.where(starts, cum, 0))
    before = cum - base
    keep = lost[order] | (before == 0)
    return int(keep.sum())


def stage_report() -> None:
    from data.trwiki_graph import SUBGRAPH_PATH, Subgraph

    started = time.perf_counter()
    out = out_dir()
    path = out / "last_approach.json"
    if path.exists():
        raise FileExistsError(path)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    parts = []
    for entry in manifest["chunks"]:
        file = out / "paths" / entry["file"]
        if sha256(file) != entry["sha256"]:
            raise ValueError(f"Chunk hash mismatch: {file}")
        with np.load(file) as f:
            parts.append({k: f[k] for k in f.files})
    if sum(e["targets"] for e in manifest["chunks"]) != 800:
        raise ValueError("Rebuild incomplete")
    offsets = np.cumsum([0] + [len(p["states"]) for p in parts])
    states = np.concatenate([p["states"] for p in parts])
    valid = np.concatenate([p["valid"] + np.array([o, 0, 0, 0]) for p, o in zip(parts, offsets, strict=False)])
    valid_target = np.concatenate([p["valid_target"] + np.array([o, 0]) for p, o in zip(parts, offsets,
                                                                                         strict=False)])
    branches = np.concatenate([p["branches"] for p in parts])
    checks = np.concatenate([p["checks"] for p in parts])
    task_ids = np.concatenate([p["task_ids"] for p in parts])
    runs = [g for _p, g, _d in originals()]
    pairs = load_development_set("selection")
    distances = pairs.distances.astype(int)
    r = replay_rows()
    # Every saved row of a lost game and every row of a won game up to its first error must have been rebuilt
    won = np.array([g[:, 1].astype(bool) for g in runs])
    expected = expected_rows(r, won)
    if expected != len(states):
        raise ValueError(f"Rebuilt {len(states)} states, expected {expected}")
    tasks = {task_id(int(a), int(b)) for a, b in zip(pairs.starts, pairs.targets, strict=True)}
    if set(task_ids.tolist()) != tasks or len(checks) != 3 * len(pairs.starts):
        raise ValueError("Task ids or game count differ from the selection set")
    sub = Subgraph.load(SUBGRAPH_PATH)
    report = {
        "rebuild": {"games_checked": int(len(checks)), "unique_tasks": int(len(np.unique(task_ids))),
                    "states": int(len(states)), "valid_links_at_d2_losses": int(len(valid)),
                    "chunks": len(parts), "seconds": manifest["seconds"]},
        "outcomes": outcome_tables(r, runs, distances),
        "first_errors": first_error_tables(r, distances),
        "branch_effect": branch_tables(branches),
        "context_d2_losses": context_tables(states, valid, valid_target, sub.graph, distances),
        "seconds": round(time.perf_counter() - started, 1),
    }
    write_json(path, report)
    print(f"Saved {path}")
