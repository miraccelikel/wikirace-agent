"""Fixed-rule baseline agents for the information-cost game.

- random: clicks a random candidate and never peeks (lower bound).
- title-greedy (never peeks): clicks the candidate with the highest title score.
- intro-greedy (always peeks): peeks at all 10 candidates and clicks the one with the highest intro score.
- threshold (threshold rule): peeks at the top candidates when the gap between them is small (Phase 4).
- bfs: knows the whole graph and follows a shortest path with no candidate limit; it is a
  lower bound on clicks, not an opponent bound by the game rules.
- oracle (analysis only): clicks like intro-greedy but pays for at most one peek per page; a lower
  bound for strategies that make intro-greedy's clicks (see OracleAgent).

Scores are TF-IDF or embedding similarities in Phases 2 and 3 and the distance
models' predictions in Phase 4 (distance.ModelInformation).
"""
from collections.abc import Callable

import numpy as np

from game import Agent, GameState
from graph import Graph
from information import Information


class RandomAgent:
    name = "random"
    sees_all_links = False

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        return int(state.rng.integers(len(state.candidates)))


class TitleGreedyAgent:
    name = "title-greedy"
    sees_all_links = False

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        return 0  # candidates come sorted by title score


class IntroGreedyAgent:
    name = "intro-greedy"
    sees_all_links = False

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        intro_scores = [peek(i) for i in range(len(state.candidates))]
        return int(np.argmax(intro_scores))  # ties go to the earlier title rank


class ThresholdAgent:
    """Threshold rule: peeks at the candidates whose title score is within τ of the best one.

    The proposal's "peek when the score gap between the top two candidates is small" rule:
    if the gap between the top two candidates is below τ, every candidate within τ of the
    best one is peeked at; the intro score is used for the peeked candidates and the title
    score for the rest. With the distance models both scores share a unit (predicted
    remaining clicks). τ = 0 is the never-peek agent and τ = ∞ the always-peek agent; τ is
    tuned on the validation set for each c.
    """

    sees_all_links = False

    def __init__(self, tau: float, name: str = "threshold"):
        self.tau = tau
        self.name = name

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        scores = state.title_scores.astype(np.float64)
        close = np.flatnonzero(scores[0] - scores < self.tau)  # candidates are sorted by title score
        if len(close) < 2:
            return 0
        values = scores.copy()
        for i in close.tolist():
            values[i] = peek(i)
        return int(np.argmax(values))


class BfsAgent:
    name = "bfs"
    sees_all_links = True

    def __init__(self, graph: Graph):
        self.graph = graph
        self._cache: tuple[int, np.ndarray] | None = None

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        if self._cache is None or self._cache[0] != state.target:
            self._cache = (state.target, self.graph.distances_to(state.target))
        distances = self._cache[1][state.candidates].astype(np.float64)
        distances[distances < 0] = np.inf  # candidate cannot reach the target
        return int(np.argmin(distances))


class OracleAgent:
    """Analysis only, not a playable agent: clicks what the always-peek agent would click, paying for
    at most one peek per page.

    It reads the intro scores of all candidates for free to find the always-peek agent's choice. If that
    choice is the title ranking's first candidate it clicks without peeking; otherwise it peeks only at
    the chosen candidate. Its cost is therefore a lower bound for every strategy that makes the same
    clicks as the always-peek agent. It does not bound an agent that learns different clicks.
    """

    name = "oracle"
    sees_all_links = False

    def __init__(self, information: Information):
        self.information = information

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        # Same per-candidate scores the always-peek agent gets through peek(i), read without paying
        score = self.information.intro_scores
        intro_scores = [
            float(score(state.candidates[i : i + 1], state.target, state.current, state.clicks)[0])
            for i in range(len(state.candidates))
        ]
        best = int(np.argmax(intro_scores))  # ties go to the earlier title rank, as in IntroGreedyAgent
        if best != 0:
            peek(best)
        return best


AGENT_NAMES = ["random", "title-greedy", "intro-greedy", "threshold", "bfs", "oracle"]


def make_agent(name: str, graph: Graph, tau: float | None = None, information: Information | None = None) -> Agent:
    agents = {
        "random": RandomAgent,
        "title-greedy": TitleGreedyAgent,
        "intro-greedy": IntroGreedyAgent,
        "threshold": lambda: ThresholdAgent(tau if tau is not None else 0.0),
        "bfs": lambda: BfsAgent(graph),
        "oracle": lambda: OracleAgent(information),
    }
    if name not in agents:
        raise ValueError(f"Bilinmeyen ajan: {name} (seçenekler: {', '.join(AGENT_NAMES)})")
    if name == "oracle" and information is None:
        raise ValueError("Kâhin ajan, giriş puanlarını okuyabilmek için bilgi kaynağına ihtiyaç duyar")
    return agents[name]()
