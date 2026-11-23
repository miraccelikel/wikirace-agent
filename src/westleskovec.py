"""Literal implementation of West and Leskovec (2012), Algorithm 1, and their agents.

Used only for comparison with the published results (Phase 2 gate, RQ4). This protocol
has no peek cost and no candidate limit: the agent scores all neighbours of a page.
The information-cost game is in game.py.

- Algorithm 1 uses a stack: when a page is visited for the first time all its
  neighbours, including already visited ones, are pushed in increasing order of value.
  Every page popped from the stack is appended to the visit sequence and counted as a
  step, even if it was visited before.
- A back click out of a dead end is not counted separately; the next candidate
  (usually the next best neighbour of a parent page) is popped directly from the stack.
- At every step the agent may give up with probability give_up_prob (ρ in the paper).
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from graph import Graph
from pairs import Pairs
from tfidf import TfidfMatrix

# (candidates, target, random generator) -> value V(u'|u, t) of each candidate
Scorer = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]


@dataclass
class SearchResult:
    start: int
    target: int
    path: list[int]  # visit sequence of Algorithm 1
    reached: bool
    gave_up: bool = False
    peeks: int = 0  # no peeking in this protocol

    @property
    def clicks(self) -> int:
        return len(self.path) - 1


def random_scorer(candidates: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
    return rng.random(len(candidates))


def similarity_scorer(full_text: TfidfMatrix) -> Scorer:
    """Similarity-based navigation (SBN): TF-IDF cosine of the full texts of the candidate and the target."""
    return lambda candidates, target, rng: full_text.similarities_to(full_text, target)[candidates]


def bfs_scorer(graph: Graph) -> Scorer:
    cache: dict[int, np.ndarray] = {}

    def score(candidates: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
        if target not in cache:
            cache.clear()
            cache[target] = graph.distances_to(target)
        distances = cache[target][candidates].astype(np.float64)
        distances[distances < 0] = np.inf
        return -distances

    return score


def play_algorithm1(
    graph: Graph, score: Scorer, start: int, target: int, rng: np.random.Generator, give_up_prob: float = 0.0
) -> SearchResult:
    stack = [start]
    visited = np.zeros(graph.n_nodes, dtype=bool)
    sequence: list[int] = []
    while stack:
        if sequence and give_up_prob and rng.random() < give_up_prob:
            return SearchResult(start, target, sequence, reached=False, gave_up=True)
        node = stack.pop()
        sequence.append(node)
        if node == target:
            return SearchResult(start, target, sequence, reached=True)
        if visited[node]:
            continue
        visited[node] = True
        neighbors = graph.neighbors(node)
        if neighbors.size == 0:
            continue
        values = score(neighbors, target, rng)
        for neighbor in neighbors[np.argsort(values, kind="stable")].tolist():
            stack.append(neighbor)
            if neighbor == target:
                break  # so that the target is chosen at the next step
    return SearchResult(start, target, sequence, reached=False)


def run(graph: Graph, score: Scorer, pairs: Pairs, seed: int, give_up_prob: float = 0.0) -> list[SearchResult]:
    """Algorithm 1 on all pairs; each game has its own random generator (see evaluate.run_agent)."""
    results: list[SearchResult | None] = [None] * len(pairs)
    for i in np.argsort(pairs.targets, kind="stable").tolist():
        rng = np.random.default_rng([seed, i])
        results[i] = play_algorithm1(graph, score, int(pairs.starts[i]), int(pairs.targets[i]), rng, give_up_prob)
    return results
