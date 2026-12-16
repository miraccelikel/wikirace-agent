"""Navigation-only game with optional back moves (local navigation research, draft protocol).

The rules follow game.py (top-k unvisited links by a free ranking score, the target's link is clicked
automatically, a click limit), without peeking, in three variants:

- G1: the current game: no back move; a page with no unvisited link ends the game (dead end).
- G2a: a page with no unvisited link sends the agent back to the previous page (forced back move).
- G2b: G2a, and the agent may also go back while forward candidates remain.

Bookkeeping shared by G2a and G2b:

- every forward or back move costs one click; the stack depth and the total clicks are tracked separately;
- a back move pops one page off the stack; the visited set is kept, so the page left is never offered again;
- back moves may follow each other; there is no back move at the start page (depth 1);
- after a back move the unvisited links of the page are ranked again and the top k fill the candidate list;
- if the target's link is on the page it is clicked first (before any back move);
- reaching the target with the last allowed click is a success;
- a lost game has one reason: "no_options" (no unvisited link at the start page, also when the search has
  returned to the start), "dead_end" (G1 only: no unvisited link on a later page) or "budget" (click limit).

The ranking is any object with title_scores(links, target, current, step) (information.Information or
distance.ModelInformation; step = clicks so far, as in game.py). Policies see a NavState and return a candidate
index or BACK. No BFS distance is part of the state; the oracles get it from the graph themselves.
"""
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from graph import Graph

MODES = ("g1", "g2a", "g2b")
BACK = -1
N_CANDIDATES = 10
REASONS = ("reached", "no_options", "dead_end", "budget")


@dataclass
class NavState:
    current: int
    target: int
    candidates: np.ndarray  # top-k unvisited links, best score first
    scores: np.ndarray  # their ranking scores (free information)
    clicks: int  # clicks so far, back moves included
    depth: int  # stack depth: 1 at the start page
    can_back: bool  # an optional back move is allowed (G2b, depth > 1)
    parent_links: np.ndarray  # links scored at the previous page on the stack, still unvisited
    parent_scores: np.ndarray  # their scores as observed there


Policy = Callable[[NavState], int]


@dataclass
class NavResult:
    start: int
    target: int
    path: list[int]  # every page entered, in order, returns after back moves included
    clicks: int  # forward and back moves
    backs: int  # back moves, forced ones included
    forced_backs: int
    max_depth: int
    reached: bool
    reason: str
    decisions: int  # forward choices made by the policy (automatic target clicks excluded)
    deviations: int  # decisions that did not take the first candidate
    seconds: float


def play(graph: Graph, ranking, policy: Policy, start: int, target: int, mode: str = "g1", max_clicks: int = 100,
         k: int | None = N_CANDIDATES) -> NavResult:
    """One game; k=None offers every unvisited link (no candidate limit)."""
    if mode not in MODES:
        raise ValueError(f"Unknown navigation mode: {mode}")
    if start == target:
        raise ValueError("start and target must differ")
    began = time.perf_counter()
    stack = [start]
    path = [start]
    visited = np.zeros(graph.n_nodes, dtype=bool)
    visited[start] = True
    observed: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # page -> (links, scores) at its last visit
    clicks = backs = forced = decisions = deviations = 0
    max_depth = 1

    def result(reached: bool, reason: str) -> NavResult:
        return NavResult(start, target, path, clicks, backs, forced, max_depth, reached, reason, decisions,
                         deviations, time.perf_counter() - began)

    def back(is_forced: bool) -> None:
        nonlocal clicks, backs, forced
        stack.pop()
        clicks += 1
        backs += 1
        forced += is_forced
        path.append(stack[-1])

    while True:
        current = stack[-1]
        if current == target:
            return result(True, "reached")
        if clicks >= max_clicks:
            return result(False, "budget")
        links = graph.neighbors(current)
        links = links[~visited[links]]
        if np.any(links == target):  # the target's title is free information: click it
            clicks += 1
            stack.append(target)
            path.append(target)
            max_depth = max(max_depth, len(stack))
            continue
        if links.size == 0:
            if len(stack) == 1:
                return result(False, "no_options")
            if mode == "g1":
                return result(False, "dead_end")
            back(is_forced=True)
            continue

        scores = np.asarray(ranking.title_scores(links, target, current, clicks), dtype=np.float64)
        observed[current] = (links, scores)
        order = np.argsort(-scores, kind="stable")
        if k is not None:
            order = order[:k]
        if len(stack) > 1:
            parent_links, parent_scores = observed[stack[-2]]
            keep = ~visited[parent_links]
            parent_links, parent_scores = parent_links[keep], parent_scores[keep]
        else:
            parent_links, parent_scores = np.empty(0, dtype=links.dtype), np.empty(0)
        state = NavState(current, target, links[order], scores[order], clicks, len(stack),
                         mode == "g2b" and len(stack) > 1, parent_links, parent_scores)
        action = int(policy(state))
        if action == BACK:
            if not state.can_back:
                raise ValueError("Back move not allowed here")
            back(is_forced=False)
            continue
        if not 0 <= action < len(state.candidates):
            raise ValueError(f"Invalid candidate index: {action}")
        decisions += 1
        deviations += action != 0
        chosen = int(state.candidates[action])
        clicks += 1
        visited[chosen] = True
        stack.append(chosen)
        path.append(chosen)
        max_depth = max(max_depth, len(stack))


# --- Policies ----------------------------------------------------------------------------------------------------
def first_candidate(state: NavState) -> int:
    """Greedy: the best-ranked candidate."""
    return 0


class DistanceOracle:
    """Clicks the candidate with the smallest true BFS distance to the target (first one on ties).

    With k=None it sees every link and follows a shortest path (global BFS bound); with k=10 it measures how
    much the candidate filter alone costs. Being greedy within the top k, it is not the optimum under that
    filter: later candidate lists are not looked ahead."""

    def __init__(self, graph: Graph):
        self.graph = graph
        self._target = -1
        self._distance = np.empty(0)

    def __call__(self, state: NavState) -> int:
        if state.target != self._target:
            distance = self.graph.distances_to(state.target).astype(np.float64)
            distance[distance < 0] = np.inf
            self._target, self._distance = state.target, distance
        return int(np.argmin(self._distance[state.candidates]))


def backtrack_rule(estimate: Callable[[float], float] = lambda score: -score, margin: float = 0.0,
                   log: list | None = None) -> Policy:
    """A fixed G2b rule: go back when that is expected to be cheaper than going forward.

    forward = 1 + estimate(best candidate's score); back = 2 + estimate(best still-unvisited link observed at the
    previous page): one click back plus one click forward from there. Back if back + margin < forward. Only
    scores already observed are used. The default estimate suits distance-model scores (score = -predicted
    distance); margin is to be tuned later on the selection set (0 here).

    log: if given, one tuple (back possible with an untried parent link, forward, back, went back) is appended
    per decision; forward and back are NaN when going back is not possible."""

    def act(state: NavState) -> int:
        if not state.can_back or state.parent_scores.size == 0:
            if log is not None:
                log.append((False, float("nan"), float("nan"), False))
            return 0
        forward = 1.0 + estimate(float(state.scores[0]))
        back = 2.0 + estimate(float(state.parent_scores.max()))
        went_back = back + margin < forward
        if log is not None:
            log.append((True, forward, back, bool(went_back)))
        return BACK if went_back else 0

    return act
