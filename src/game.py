"""Rules of the information-cost Wikirace game (proposal, "Game definition").

- The agent knows the target and the intro of the current page. It sees only the
  title-based information of the page's links, for free.
- At each step the candidate selector makes the n_candidates (10) unvisited links
  with the highest title scores the candidates.
- The agent may peek at a candidate (cost c: the candidate's intro-based information
  is revealed) or click one (cost 1: it moves to the candidate page). Peeking at the
  same candidate twice on the same page gives no extra information and is not counted.
- There is no back action; loops are prevented by removing visited pages from the
  candidate list. The game fails when no unvisited link is left or the click limit
  is reached.
- If the target's link is on the page it is clicked: the target's title is free information.
- Total cost = clicks + c × peeks. c affects only the cost, not the course of the
  game; fixed-rule agents play independently of c.
"""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from graph import Graph
from information import Information

N_CANDIDATES = 10


@dataclass
class GameState:
    current: int
    target: int
    candidates: np.ndarray  # candidates sorted by title score
    title_scores: np.ndarray  # free information
    clicks: int  # clicks so far
    rng: np.random.Generator


class Agent(Protocol):
    name: str
    sees_all_links: bool  # BFS bound only: sees all links with no candidate limit

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        """Returns the index of the candidate to click; peeks with peek(i) first if needed."""
        ...


@dataclass
class GameResult:
    start: int
    target: int
    path: list[int]  # clicked pages, including the start
    peeks: int
    reached: bool

    @property
    def clicks(self) -> int:
        return len(self.path) - 1

    def cost(self, c: float) -> float:
        return self.clicks + c * self.peeks


class _Peek:
    """Peeks on one page: reveals candidate i's intro score and counts the revealed ones."""

    def __init__(self, information: Information, candidates: np.ndarray, target: int, current: int, step: int):
        self.information = information
        self.candidates = candidates
        self.target = target
        self.current = current
        self.step = step
        self.revealed: dict[int, float] = {}

    def __call__(self, i: int) -> float:
        if i not in self.revealed:
            self.revealed[i] = float(
                self.information.intro_scores(self.candidates[i : i + 1], self.target, self.current, self.step)[0]
            )
        return self.revealed[i]


def play(
    graph: Graph,
    information: Information,
    agent: Agent,
    start: int,
    target: int,
    max_clicks: int,
    rng: np.random.Generator,
    n_candidates: int = N_CANDIDATES,
) -> GameResult:
    path = [start]
    visited = np.zeros(graph.n_nodes, dtype=bool)
    visited[start] = True
    peeks = 0

    while path[-1] != target:
        if len(path) - 1 >= max_clicks:
            return GameResult(start, target, path, peeks, reached=False)
        links = graph.neighbors(path[-1])
        links = links[~visited[links]]
        if links.size == 0:  # dead end: there is no back action
            return GameResult(start, target, path, peeks, reached=False)

        if np.any(links == target):
            chosen = target
        else:
            title_scores = information.title_scores(links, target, path[-1], len(path) - 1)
            order = np.argsort(-title_scores, kind="stable")
            if not agent.sees_all_links:
                order = order[:n_candidates]
            candidates, title_scores = links[order], title_scores[order]
            peek = _Peek(information, candidates, target, path[-1], len(path) - 1)
            state = GameState(path[-1], target, candidates, title_scores, len(path) - 1, rng)
            chosen = int(candidates[agent.act(state, peek)])
            peeks += len(peek.revealed)

        path.append(chosen)
        visited[chosen] = True

    return GameResult(start, target, path, peeks, reached=True)
