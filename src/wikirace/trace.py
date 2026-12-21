"""Decision traces: one game with every decision point, in the form the app shows.

This is the single place that turns a game into its decision detail (the ten candidates, ranker scores, Bilge
similarities, both proposals, the 12 features and the choice). The app export calls it for every recorded run, and a
live game service can call play_trace with an engine and a policy from Navigator.load. NavCore already calls
on_choice with every DecisionPoint (agreements included, the estimate filled in); the hook only records it and the
policy is wrapped to remember its action, so no decision changes.

Trace JSON: {"path": [...], "ok": bool, "why": reason, "clicks": n, "pts": [point, ...]} with point
{"c": clicks, "u": page, "n": unvisited links, "k": candidates, "r": ranker scores, "b": Bilge similarities,
"a1": index of Bilge's proposal, "a": action (-1 agreement, 0 ranker, 1 Bilge), "e": estimate, "f": 12 features,
"p": recorded probability of Bilge's proposal or null} and, only with labels, the true distances
{"d": d of the page, "dk": d of the candidates, "nc": unvisited links one click closer to the target}.
"""
import numpy as np

K = 10
REASON_CODES = {"reached": 0, "budget": 1, "dead_end": 2, "no_options": 3}  # as nav_ppo.REASON_CODES
REASONS = {v: k for k, v in REASON_CODES.items()}
INT_FIELDS = ("clicks", "current", "n_links", "n_cand", "a1", "action")  # action -1 at an agreement


def record_game(engine, policy, start: int, target: int) -> dict:
    """One game with every decision point recorded as arrays (full float precision)."""
    from nav_env import decision_features, play_core

    points, actions = [], {}

    def act(point):
        a = int(policy(point))
        actions[id(point)] = a
        return a

    core = engine.new_game()
    core.on_choice = points.append
    play_core(core, act, start, target)
    n = len(points)
    ints = np.zeros((n, len(INT_FIELDS)), np.int32)
    top = np.full((n, K), -1, np.int32)
    n4 = np.full((n, K), np.nan)
    bilge = np.full((n, K), np.nan)
    est = np.zeros(n)
    raw = np.zeros((n, 12))
    for i, p in enumerate(points):
        m = len(p.candidates)
        action = -1 if p.agree else actions[id(p)]
        ints[i] = (p.clicks, p.current, p.n_links, m, p.a1, action)
        top[i, :m], n4[i, :m], bilge[i, :m] = p.candidates, p.lr_scores, p.bilge
        est[i] = p.estimate
        raw[i] = decision_features(p)
    if int((ints[:, 5] >= 0).sum()) != core.policy_steps:
        raise RuntimeError("recorded decisions differ from the policy steps")
    game = [int(core.reached), REASON_CODES[core.reason], core.clicks, core.forward_choices, core.policy_steps, n]
    return {"game": game, "path": np.asarray(core.path, np.int32), "ints": ints, "top": top, "n4": n4,
            "bilge": bilge, "est": est, "raw": raw}


def closer_counts(graph, path: np.ndarray, pages: np.ndarray, clicks: np.ndarray, n_links: np.ndarray,
                  d: np.ndarray) -> np.ndarray:
    """Unvisited links at each decision page that are one click closer to the target."""
    out = np.zeros(len(pages), np.int64)
    visited = np.zeros(graph.n_nodes, bool)
    done = 0
    for i, (u, c) in enumerate(zip(pages.tolist(), clicks.tolist(), strict=True)):
        if path[c] != u:
            raise ValueError("decision page is not on the route")
        visited[path[done:c + 1]] = True
        done = c + 1
        links = graph.neighbors(u)
        valid = links[~visited[links]]
        if len(valid) != n_links[i]:
            raise ValueError("unvisited links differ from the decision point")
        out[i] = int(np.sum(d[valid] == d[u] - 1)) if d[u] > 0 else 0
    return out


def distance_labels(graph, path: np.ndarray, ints: np.ndarray, top: np.ndarray,
                    d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(d of each decision page, d of its candidates with -2 padding, closer unvisited links)."""
    d_page = d[ints[:, 1]].astype(np.int64)
    d_top = np.where(top >= 0, d[np.maximum(top, 0)], -2).astype(np.int64)
    return d_page, d_top, closer_counts(graph, path, ints[:, 1], ints[:, 0], ints[:, 2], d)


def r4(x) -> float | None:
    x = float(x)
    return None if np.isnan(x) else round(x, 4)


def point_json(a: dict, i: int) -> dict:
    """Decision point i of column arrays a (ints, top, n4, bilge, est, raw, p and optionally d, dk, nc)."""
    m = int(a["ints"][i, 3])
    point = {"c": int(a["ints"][i, 0]), "u": int(a["ints"][i, 1]), "n": int(a["ints"][i, 2]),
             "k": a["top"][i, :m].tolist(), "r": [r4(x) for x in a["n4"][i, :m]],
             "b": [r4(x) for x in a["bilge"][i, :m]], "a1": int(a["ints"][i, 4]), "a": int(a["ints"][i, 5]),
             "e": r4(a["est"][i]), "f": [r4(x) for x in a["raw"][i]], "p": r4(a["p"][i])}
    if "d" in a:
        point |= {"d": int(a["d"][i]), "dk": a["dk"][i, :m].tolist(), "nc": int(a["nc"][i])}
    return point


def trace_json(a: dict, game: tuple[int, int, int], path, lo: int, hi: int) -> dict:
    """A game's trace from column arrays: game = (reached, reason code, clicks); points lo..hi."""
    reached, reason, clicks = (int(x) for x in game)
    return {"path": [int(v) for v in path], "ok": bool(reached), "why": REASONS[reason], "clicks": clicks,
            "pts": [point_json(a, i) for i in range(lo, hi)]}


def play_trace(engine, policy, start: int, target: int, *, labels: bool = False, d: np.ndarray | None = None) -> dict:
    """Plays one game and returns its trace JSON; labels add true distances (d: distances to target, else BFS)."""
    g = record_game(engine, policy, start, target)
    a = {k: g[k] for k in ("ints", "top", "n4", "bilge", "est", "raw")} | {"p": np.full(len(g["ints"]), np.nan)}
    if labels:
        d = engine.graph.distances_to(target) if d is None else d
        a["d"], a["dk"], a["nc"] = distance_labels(engine.graph, g["path"], g["ints"], g["top"], d)
    return trace_json(a, g["game"][:3], g["path"].tolist(), 0, len(g["ints"]))
