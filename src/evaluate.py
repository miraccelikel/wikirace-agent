"""Evaluation: plays the agents on the same pairs and measures them.

- Success rate: games that reach the target, out of the games not abandoned.
- Clicks and peeks; total cost = clicks + c × peeks.
- Overhead: clicks / shortest path length (ℓ/ℓ*). BFS is a lower bound on clicks;
  the optimum of the total cost is unknown.
- Long path ratio: share of paths longer than twice the shortest path (West and Leskovec).

Clicks, peeks, cost and overhead are averaged over successful games; abandoned games
(only in the West and Leskovec protocol) are left out.
"""
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from game import N_CANDIDATES, Agent, GameResult, play
from graph import Graph
from information import Information
from pairs import Pairs, shortest_distances


class Result(Protocol):
    clicks: int
    peeks: int
    reached: bool


@dataclass
class Summary:
    name: str
    games: int
    reached: int
    gave_up: int
    mean_clicks: float
    mean_peeks: float
    mean_overhead: float
    median_overhead: float
    long_rate: float
    mean_costs: dict[float, float] = field(default_factory=dict)  # c -> mean total cost
    # c -> mean cost over all games; a lost game counts as many clicks as the click limit.
    # Fair measure for agents with different success rates (the threshold rule is tuned on it too).
    penalized_costs: dict[float, float] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        played = self.games - self.gave_up
        return self.reached / played if played else float("nan")


def summarize(
    name: str,
    clicks: np.ndarray,
    peeks: np.ndarray,
    distances: np.ndarray,
    reached: np.ndarray,
    gave_up: np.ndarray,
    costs: Sequence[float] = (),
    failure_clicks: float | None = None,
) -> Summary:
    def mean(values: np.ndarray) -> float:
        return float(values.mean()) if values.size else float("nan")

    penalized = {}
    if failure_clicks is not None:
        played = ~gave_up
        penalized_clicks = np.where(reached, clicks, failure_clicks)[played]
        penalized = {c: mean(penalized_clicks + c * peeks[played]) for c in costs}

    clicks, peeks, distances = clicks[reached], peeks[reached], distances[reached]
    overhead = clicks / distances
    return Summary(
        name=name,
        games=len(reached),
        reached=int(reached.sum()),
        gave_up=int(gave_up.sum()),
        mean_clicks=mean(clicks),
        mean_peeks=mean(peeks),
        mean_overhead=mean(overhead),
        median_overhead=float(np.median(overhead)) if overhead.size else float("nan"),
        long_rate=mean(overhead > 2),
        mean_costs={c: mean(clicks + c * peeks) for c in costs},
        penalized_costs=penalized,
    )


def run_agent(
    graph: Graph,
    information: Information,
    agent: Agent,
    pairs: Pairs,
    max_clicks: int,
    seed: int,
    n_candidates: int = N_CANDIDATES,
) -> list[GameResult]:
    """Plays the agent on all pairs under the information-cost rules.

    Each game has its own random generator (seed, game index), so the results do not depend
    on the order in which games are played and repeat exactly with the same seed.
    Games are played sorted by target so that target-dependent computations stay cached.
    """
    results: list[GameResult | None] = [None] * len(pairs)
    for i in np.argsort(pairs.targets, kind="stable").tolist():
        rng = np.random.default_rng([seed, i])
        results[i] = play(
            graph, information, agent, int(pairs.starts[i]), int(pairs.targets[i]), max_clicks, rng, n_candidates
        )
    return results


def summarize_games(
    name: str,
    results: Sequence[Result],
    distances: np.ndarray,
    costs: Sequence[float] = (),
    failure_clicks: float | None = None,
) -> Summary:
    return summarize(
        name,
        np.array([r.clicks for r in results], dtype=np.float64),
        np.array([r.peeks for r in results], dtype=np.float64),
        np.asarray(distances, dtype=np.float64),
        np.array([r.reached for r in results], dtype=bool),
        np.array([getattr(r, "gave_up", False) for r in results], dtype=bool),
        costs,
        failure_clicks,
    )


@dataclass
class Paired:
    """Paired comparison of two agents on the same pairs (games both of them won)."""

    only_a: int  # number of games only a won
    only_b: int
    both: int
    clicks_a: float  # mean clicks on the common games
    clicks_b: float
    click_diff_ci: float  # half-width of the 95% confidence interval of the click difference (a - b)
    peeks_a: float
    peeks_b: float

    @property
    def break_even_cost(self) -> float:
        """The c at which the two agents' mean total costs on the common games are equal.

        a + c·pa = b + c·pb  =>  c* = (a - b) / (pb - pa). For c < c* the agent that peeks more is cheaper.
        """
        extra_peeks = self.peeks_b - self.peeks_a
        return (self.clicks_a - self.clicks_b) / extra_peeks if extra_peeks else float("nan")


def paired(results_a: Sequence[Result], results_b: Sequence[Result]) -> Paired:
    reached_a = np.array([r.reached for r in results_a])
    reached_b = np.array([r.reached for r in results_b])
    both = reached_a & reached_b
    clicks_a = np.array([r.clicks for r in results_a], dtype=np.float64)[both]
    clicks_b = np.array([r.clicks for r in results_b], dtype=np.float64)[both]
    peeks_a = np.array([r.peeks for r in results_a], dtype=np.float64)[both]
    peeks_b = np.array([r.peeks for r in results_b], dtype=np.float64)[both]
    diff = clicks_a - clicks_b

    def mean(values: np.ndarray) -> float:
        return float(values.mean()) if values.size else float("nan")

    return Paired(
        only_a=int(np.sum(reached_a & ~reached_b)),
        only_b=int(np.sum(~reached_a & reached_b)),
        both=int(both.sum()),
        clicks_a=mean(clicks_a),
        clicks_b=mean(clicks_b),
        click_diff_ci=float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan"),
        peeks_a=mean(peeks_a),
        peeks_b=mean(peeks_b),
    )


def paired_penalized_cost(
    results_a: Sequence[Result], results_b: Sequence[Result], c: float, failure_clicks: float
) -> tuple[float, float]:
    """Mean penalized cost difference a - b on the same pairs, and the half-width of its 95% confidence interval.

    Every game counts: a lost game counts failure_clicks clicks, and its peeks are paid as well. The interval is
    the normal approximation over the per-game differences, which are independent because every pair is a
    separate game.
    """

    def penalized(results: Sequence[Result]) -> np.ndarray:
        return np.array([(r.clicks if r.reached else failure_clicks) + c * r.peeks for r in results], dtype=np.float64)

    diff = penalized(results_a) - penalized(results_b)
    half_width = float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan")
    return float(diff.mean()), half_width


def breakdown_by_distance(
    name: str, results: Sequence[Result], distances: np.ndarray, costs: Sequence[float] = ()
) -> dict[int, Summary]:
    """Separate summaries per shortest path length (difficulty level)."""
    distances = np.asarray(distances)
    return {
        int(d): summarize_games(
            name, [r for r, keep in zip(results, distances == d, strict=True) if keep], distances[distances == d], costs
        )
        for d in np.unique(distances)
    }


@dataclass
class HumanMissions:
    """Missions played by humans and the median human click count of each.

    Humans see the whole page, so only clicks are compared with them.
    """

    pairs: Pairs
    clicks: np.ndarray
    plays: np.ndarray

    def summary(self) -> Summary:
        n = len(self.clicks)
        return summarize(
            "insanlar", self.clicks, np.zeros(n), self.pairs.distances.astype(np.float64),
            np.ones(n, dtype=bool), np.zeros(n, dtype=bool),
        )


def human_missions(
    graph: Graph, node_ids: dict[str, int], paths: list[list[str]], min_plays: int = 4
) -> HumanMissions:
    """Missions completed at least min_plays times (West and Leskovec: at least 4).

    The length of a human path is its click count, back clicks ('<') included.
    A mission's human performance is the median length of its completed games.
    """
    clicks_by_mission: dict[tuple[int, int], list[int]] = defaultdict(list)
    for path in paths:
        start, target = path[0], path[-1]
        if start != target and start in node_ids and target in node_ids:
            clicks_by_mission[node_ids[start], node_ids[target]].append(len(path) - 1)

    missions = sorted((m, clicks) for m, clicks in clicks_by_mission.items() if len(clicks) >= min_plays)
    starts = np.array([s for (s, _), _ in missions], dtype=np.int64)
    targets = np.array([t for (_, t), _ in missions], dtype=np.int64)
    distances = shortest_distances(graph, starts, targets)
    keep = distances > 0  # missions with no path in the graph cannot be compared
    return HumanMissions(
        Pairs(starts[keep], targets[keep], distances[keep]),
        np.array([np.median(clicks) for _, clicks in missions], dtype=np.float64)[keep],
        np.array([len(clicks) for _, clicks in missions], dtype=np.int64)[keep],
    )
