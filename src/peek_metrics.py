"""Phase 5 evaluation metrics: navigation and information use measured separately.

Every agent is played in peek_env.PeekEnv (the rules of game.py), so RL policies, the threshold rule, the
classifier-gated agent and the oracle are measured by the same loop. Besides the penalized cost, each game
records:

- whether the target was reached, the clicks and the peeks;
- decisions: clicks the agent chose (forced clicks on the target's link are not decisions);
- peek pages: decisions taken on a page where the agent peeked;
- changed: decisions that did not click the title ranking's first candidate (the never-peek agent's choice on
  that page), and among them helped / hurt: the clicked candidate is strictly closer / farther from the target
  than the first candidate (BFS distance, unreachable = ∞; used only here, after the game, never in the
  observation);
- wasted peeks: peeks on pages where the agent clicked the first candidate anyway.

paired_breakdown splits a penalized cost difference between two agents on the same pairs into the peek cost,
clicks in games both agents won, and the games where at least one lost (the parts add up to the total).
"""
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np

from game import GameState

if TYPE_CHECKING:  # type hints only: peek_env needs gymnasium (the rl extra)
    from peek_env import PeekEnv

Policy = Callable[[np.ndarray, np.ndarray], int]


@dataclass
class GameMetrics:
    """Per-game arrays, in pair order."""

    reached: np.ndarray
    clicks: np.ndarray
    peeks: np.ndarray
    decisions: np.ndarray
    peek_pages: np.ndarray
    changed: np.ndarray
    helped: np.ndarray
    hurt: np.ndarray
    wasted_peeks: np.ndarray
    max_clicks: int = 100

    @classmethod
    def concatenate(cls, parts: list["GameMetrics"]) -> "GameMetrics":
        arrays = {f.name: np.concatenate([getattr(p, f.name) for p in parts])
                  for f in fields(cls) if f.name != "max_clicks"}
        return cls(**arrays, max_clicks=parts[0].max_clicks)

    def penalized_clicks(self) -> np.ndarray:
        """Clicks, with a lost game counting max_clicks."""
        return np.where(self.reached, self.clicks, self.max_clicks).astype(np.float64)

    def penalized(self, c: float) -> np.ndarray:
        return self.penalized_clicks() + c * self.peeks


def play_measured(env: "PeekEnv", policy: Policy, starts: np.ndarray, targets: np.ndarray) -> GameMetrics:
    """Plays every pair with policy(observation, mask) -> action and records the metrics above."""
    rows = []
    for start, target in zip(np.asarray(starts).tolist(), np.asarray(targets).tolist(), strict=True):
        obs, info = env.reset(options={"start": start, "target": target})
        done = info["done"]
        distance = env.graph.distances_to(target).astype(np.float64) if not done else None
        if distance is not None:
            distance[distance < 0] = np.inf
        decisions = peek_pages = changed = helped = hurt = wasted = 0
        while not done:
            action = policy(obs, env.action_masks())
            if action < env.k:
                decisions += 1
                page_peeks = env.page_peeks
                peek_pages += page_peeks > 0
                if action == 0:
                    wasted += page_peeks
                else:
                    changed += 1
                    chosen, first = distance[env.candidates[action]], distance[env.candidates[0]]
                    helped += chosen < first
                    hurt += chosen > first
            obs, _, done, _, _ = env.step(action)
        rows.append((env.reached, env.clicks, env.peeks, decisions, peek_pages, changed, helped, hurt, wasted))
    columns = np.array(rows, dtype=np.int64).reshape(-1, 9).T
    return GameMetrics(columns[0].astype(bool), *columns[1:], max_clicks=env.max_clicks)


def agent_policy(env: "PeekEnv", agent) -> Policy:
    """A game.py agent (agent.act(state, peek) -> candidate index) as a step-by-step PeekEnv policy.

    On each new page the agent is asked once, with a peek function that reads the intro score the environment
    would reveal and records the order of the peeks; its peeks are then sent as peek actions and its choice as
    the click. Scores an agent reads by itself (the oracle) are not peeks and cost nothing, as in game.py.
    """
    queue: list[int] = []

    def act(obs: np.ndarray, mask: np.ndarray) -> int:
        if not queue:
            candidates = env.candidates
            state = GameState(env.current, env.target, candidates, env.title, env.clicks,
                              np.random.default_rng(0))
            order: list[int] = []
            revealed: dict[int, float] = {}

            def peek(i: int) -> float:
                if i not in revealed:
                    revealed[i] = float(env.info.intro_scores(candidates[i : i + 1], env.target, env.current,
                                                              env.clicks)[0])
                    order.append(i)
                return revealed[i]

            choice = agent.act(state, peek)
            queue.extend([env.k + i for i in order] + [int(choice)])
        return queue.pop(0)

    return act


def summary(m: GameMetrics, c: float) -> dict[str, float]:
    """Means over games: cost, success, clicks in won games, peeks, and the decision metrics as shares."""
    decisions = max(int(m.decisions.sum()), 1)
    changed = max(int(m.changed.sum()), 1)
    peeks = max(int(m.peeks.sum()), 1)
    return {
        "cost": float(m.penalized(c).mean()),
        "success": float(m.reached.mean()),
        "clicks_won": float(m.clicks[m.reached].mean()) if m.reached.any() else float("nan"),
        "peeks": float(m.peeks.mean()),
        "peek_page_share": float(m.peek_pages.sum() / decisions),
        "changed_share": float(m.changed.sum() / decisions),
        "helped_share": float(m.helped.sum() / changed),
        "hurt_share": float(m.hurt.sum() / changed),
        "wasted_peek_share": float(m.wasted_peeks.sum() / peeks),
    }


def paired_breakdown(a: GameMetrics, b: GameMetrics, c: float) -> dict[str, float]:
    """Mean penalized cost difference a - b on the same pairs, its 95% half-width and its three parts."""
    diff = a.penalized(c) - b.penalized(c)
    both = a.reached & b.reached
    clicks = a.penalized_clicks() - b.penalized_clicks()
    return {
        "difference": float(diff.mean()),
        "half_width": float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff))),
        "peek_cost": float(c * (a.peeks - b.peeks).mean()),
        "clicks_both_won": float(np.where(both, clicks, 0.0).mean()),
        "outcome": float(np.where(both, 0.0, clicks).mean()),
    }
