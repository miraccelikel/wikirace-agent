"""Gymnasium adapter (Discrete(2)) over the step-wise G1 core (nav_env). Needs the rl extra (gymnasium).

- Action 0 = a0 (first N4 candidate), 1 = a1 (best Bilge similarity among the same candidates).
- Observation: nav_env.observation(nav_env.decision_features(point)), float32, len(nav_env.FEATURES) values.
- Reward: 0 at every step except the last; at the end of the game R2 = S * d0 / max(d0, L) (L = all clicks, the
  automatic ones included). gamma = 1 is assumed by the future training draft; nothing is discounted here.
- The end of the game (target, click limit, dead end) is a true terminal state: terminated=True, truncated=False.
  A learner must not bootstrap a value after it.
- Games that end before any disagreement have no policy step. reset() plays them inside, records them in
  `decisionless` (with their result) and moves on to the next task; it never returns a terminal transition and
  never invents an action. A finite task list that runs out raises TasksExhausted, also when no task ever needs a
  decision (no endless reset loop).
- d0 enters only the terminal reward. It is not in the observation, the action mask or the info dict.
- Long runs: drain() returns and clears the lists of finished and decision-free games; the counters n_finished and
  n_decisionless keep counting.
"""
from collections.abc import Callable, Iterable

import gymnasium as gym
import numpy as np

from nav_env import FEATURES, NavCore, decision_features, observation
from nav_reward import r2


class TasksExhausted(RuntimeError):
    """A finite task list has no task left."""


class BinaryNavEnv(gym.Env):
    metadata: dict = {}

    def __init__(self, core: NavCore, tasks: Iterable[tuple[int, int, int]] | Callable, max_skips: int = 10_000):
        """tasks: an iterable of (start, target, d0) (finite, used once in order) or a callable
        rng -> (start, target, d0) (endless sampler); max_skips bounds consecutive decision-free games for a
        sampler."""
        self.core = core
        self.sampler = tasks if callable(tasks) else None
        self.tasks = None if callable(tasks) else iter(list(tasks))
        self.max_skips = max_skips
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(len(FEATURES),), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.decisionless: list[dict] = []  # games that ended before any policy step
        self.finished: list[dict] = []  # games with at least one policy step
        self.n_finished = self.n_decisionless = 0
        self._d0 = None
        self._a1 = [0, 0]  # a1 actions of the current game: at the first click, later
        self._last_obs = np.zeros(len(FEATURES), dtype=np.float32)

    def drain(self) -> tuple[list[dict], list[dict]]:
        """(finished, decision-free) games recorded since the last call; the lists are emptied."""
        out = (self.finished, self.decisionless)
        self.finished, self.decisionless = [], []
        return out

    def _next_task(self) -> tuple[int, int, int]:
        if self.sampler is not None:
            return self.sampler(self.np_random)
        try:
            return next(self.tasks)
        except StopIteration:
            raise TasksExhausted("no task left") from None

    def _result(self, start: int, target: int) -> dict:
        c = self.core
        return {"start": start, "target": target, "reached": c.reached, "reason": c.reason, "clicks": c.clicks,
                "policy_steps": c.policy_steps, "forward_choices": c.forward_choices, "a1_first": self._a1[0],
                "a1_later": self._a1[1]}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        skips = 0
        while True:
            start, target, d0 = self._next_task()
            point = self.core.reset(int(start), int(target))
            self._a1 = [0, 0]
            if point is not None:
                self._d0 = int(d0)
                self._last_obs = observation(decision_features(point))
                return self._last_obs.copy(), {}
            self.decisionless.append({**self._result(int(start), int(target)), "d0": int(d0),
                                      "r2": float(r2(self.core.reached, d0, self.core.clicks))})
            self.n_decisionless += 1
            skips += 1
            if self.sampler is not None and skips >= self.max_skips:
                raise RuntimeError(f"{skips} consecutive tasks needed no decision")

    def step(self, action):
        if self._d0 is None:
            raise RuntimeError("call reset() first")
        if int(action) == 1:
            self._a1[0 if self.core.pending.clicks == 0 else 1] += 1
        point = self.core.step(int(action))
        if point is not None:
            self._last_obs = observation(decision_features(point))
            return self._last_obs.copy(), 0.0, False, False, {}
        reward = float(r2(self.core.reached, self._d0, self.core.clicks))
        result = self._result(self.core.start, self.core.target)
        self.finished.append({**result, "d0": self._d0, "r2": reward})
        self.n_finished += 1
        self._d0 = None
        info = {k: result[k] for k in ("reached", "reason", "clicks", "policy_steps")}
        return self._last_obs.copy(), reward, True, False, info
