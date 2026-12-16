"""Step-wise G1 game core for the binary a0/a1 decision (no gymnasium needed; nav_gym wraps it).

The rules are those of nav_game.play in mode "g1" with the frozen N4 ranking: at every page the unvisited links
are ranked (stable order, best first) and the top min(k, links) are the candidates; the target's link is clicked
automatically before any filtering; a page without unvisited links ends the game ("no_options" on the start page,
"dead_end" later); reaching the target is checked before the click limit, so reaching it with the last allowed
click is a success. Every real click is counted once.

Two actions at a page: a0 = the first candidate, a1 = the candidate with the highest Bilge similarity (candidate
title against the target's intro) among the same candidates, ties keeping the ranking order. When a0 and a1 are
the same candidate the page is an agreement: it is clicked inside the core and is not a policy step. A policy step
exists only at a disagreement. reset() and step() advance through agreements and automatic target clicks until the
next disagreement or the end of the game; they return the next DecisionPoint or None when the game is over (also
when it ends before any decision).

Observation: decision_features() gives the raw free features of a decision point in FEATURES order; observation()
scales them with fixed constants (nothing is learned from data). No BFS distance, start distance d0, target
in-links, task identity or intro of an unvisited candidate is part of either. The true target is used only to
compute the free scores. Diagnostics (true distances) are computed outside the core.
"""
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

K, BUDGET = 10, 100
FEATURES = ("estimate", "lr_gap12", "lr_gap_a0_a1", "bilge_a0", "bilge_a1", "bilge_gap", "a1_lr_rank",
            "a0_bilge_rank", "first_click", "clicks", "n_links", "n_candidates")


@dataclass
class DecisionPoint:
    """A page with candidates (free information only)."""
    current: int
    target: int
    clicks: int
    n_links: int
    candidates: np.ndarray  # top-k unvisited links, ranking order
    lr_scores: np.ndarray  # their ranking scores (N4)
    bilge: np.ndarray  # their Bilge similarities to the target's intro
    a1: int  # index of a1 among the candidates (0: agreement)
    estimate: float = float("nan")  # Phase 4 predicted remaining distance of a0 (filled when needed)

    @property
    def agree(self) -> bool:
        return self.a1 == 0


def bilge_choice(bilge: np.ndarray) -> int:
    """Index of the highest similarity; the first maximum, so ties keep the ranking order."""
    return int(np.argmax(bilge))


def decision_features(point: DecisionPoint, budget: int = BUDGET) -> np.ndarray:
    """Raw features in FEATURES order. lr_gap12 is 0 with a single candidate; lr_gap_a0_a1 and bilge_gap are 0 at an
    agreement; a0_bilge_rank is a0's zero-based position in the stable descending Bilge order (ties: ranking order).
    budget is not used for the features themselves (remaining budget = budget - clicks carries no new information)."""
    s, b, a1 = point.lr_scores, point.bilge, point.a1
    gap12 = float(s[0] - s[1]) if len(s) > 1 else 0.0
    bilge_order = np.argsort(-b, kind="stable")
    a0_rank = int(np.flatnonzero(bilge_order == 0)[0])
    return np.array([point.estimate, gap12, float(s[0] - s[a1]), float(b[0]), float(b[a1]), float(b[a1] - b[0]),
                     float(a1), float(a0_rank), float(point.clicks == 0), float(point.clicks),
                     float(point.n_links), float(len(point.candidates))], dtype=np.float64)


SCALE = {  # fixed constants (not fitted): value / scale
    "estimate": 5.0, "lr_gap12": 1.0, "lr_gap_a0_a1": 1.0, "bilge_a0": 1.0, "bilge_a1": 1.0, "bilge_gap": 1.0,
    "a1_lr_rank": 9.0, "a0_bilge_rank": 9.0, "first_click": 1.0, "clicks": float(BUDGET), "n_links": None,
    "n_candidates": float(K)}


def observation(raw: np.ndarray) -> np.ndarray:
    """Scaled float32 observation: each raw feature divided by its fixed scale; n_links as log(1 + n) / log(1001)."""
    out = np.empty(len(FEATURES), dtype=np.float32)
    for i, name in enumerate(FEATURES):
        out[i] = np.log1p(raw[i]) / np.log(1001.0) if name == "n_links" else raw[i] / SCALE[name]
    return out


@dataclass
class NavCore:
    graph: object
    ranking: object  # title_scores(links, target, current, step): the N4 ranking
    bilge: object  # title_scores(candidates, target, ...): Bilge similarities
    phase4: object  # title_scores(...) = -predicted remaining distance (Phase 4 title model)
    k: int = K
    budget: int = BUDGET
    on_choice: Callable | None = None  # diagnostics hook: called with every DecisionPoint (agreements included)
    # state of the current game
    start: int = -1
    target: int = -1
    current: int = -1
    clicks: int = 0
    path: list = field(default_factory=list)
    visited: np.ndarray | None = None
    done: bool = True
    reached: bool = False
    reason: str = ""
    forward_choices: int = 0  # every non-automatic click (agreements and policy steps)
    policy_steps: int = 0
    pending: DecisionPoint | None = None

    def reset(self, start: int, target: int) -> DecisionPoint | None:
        if start == target:
            raise ValueError("start and target must differ")
        self.start, self.target, self.current, self.clicks = start, target, start, 0
        self.path = [start]
        self.visited = np.zeros(self.graph.n_nodes, dtype=bool)
        self.visited[start] = True
        self.done, self.reached, self.reason = False, False, ""
        self.forward_choices = self.policy_steps = 0
        self.pending = None
        return self._advance()

    def step(self, action: int) -> DecisionPoint | None:
        if self.done or self.pending is None:
            raise RuntimeError("no decision is pending (the game is over or has not started)")
        if action not in (0, 1):
            raise ValueError(f"invalid action: {action}")
        point, self.pending = self.pending, None
        self.policy_steps += 1
        self._click(int(point.candidates[point.a1 if action == 1 else 0]))
        return self._advance()

    def _click(self, node: int) -> None:
        self.forward_choices += 1
        self.clicks += 1
        self.visited[node] = True
        self.current = node
        self.path.append(node)

    def _end(self, reached: bool, reason: str) -> None:
        self.done, self.reached, self.reason = True, reached, reason

    def estimate(self, point: DecisionPoint) -> float:
        return float(-self.phase4.title_scores(point.candidates[:1], point.target, point.current, point.clicks)[0])

    def _advance(self) -> DecisionPoint | None:
        while True:
            if self.current == self.target:
                self._end(True, "reached")
                return None
            if self.clicks >= self.budget:
                self._end(False, "budget")
                return None
            links = self.graph.neighbors(self.current)
            links = links[~self.visited[links]]
            if np.any(links == self.target):  # free information: the target's link is clicked automatically
                self.clicks += 1
                self.current = self.target
                self.path.append(self.target)
                continue
            if links.size == 0:
                self._end(False, "no_options" if self.current == self.start else "dead_end")
                return None
            scores = np.asarray(self.ranking.title_scores(links, self.target, self.current, self.clicks),
                                dtype=np.float64)
            order = np.argsort(-scores, kind="stable")[: self.k]
            candidates = links[order]
            bilge = np.asarray(self.bilge.title_scores(candidates, self.target, self.current, self.clicks),
                               dtype=np.float64)
            point = DecisionPoint(self.current, self.target, self.clicks, int(links.size), candidates,
                                  scores[order], bilge, bilge_choice(bilge))
            if not point.agree or self.on_choice is not None:
                point.estimate = self.estimate(point)
            if self.on_choice is not None:
                self.on_choice(point)
            if point.agree:
                self._click(int(candidates[0]))
                continue
            self.pending = point
            return point


# --- Fixed policies over decision points (no learning) ------------------------------------------------------------
def fixed_policy(kind: str, tau: float | None = None) -> Callable[[DecisionPoint], int]:
    """a0, a1, threshold (a1 if estimate <= tau) or first_click (a1 only if clicks == 0 and estimate <= tau)."""
    if kind == "a0":
        return lambda p: 0
    if kind == "a1":
        return lambda p: 1
    if tau is None:
        raise ValueError(f"{kind} needs tau")
    if kind == "threshold":
        return lambda p: int(p.estimate <= tau)
    if kind == "first_click":
        return lambda p: int(p.clicks == 0 and p.estimate <= tau)
    raise ValueError(f"unknown policy: {kind}")


def play_core(core: NavCore, policy, start: int, target: int) -> NavCore:
    point = core.reset(start, target)
    while point is not None:
        point = core.step(policy(point))
    return core
