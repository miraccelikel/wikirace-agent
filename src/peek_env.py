"""The information-cost Wikirace game as a Gymnasium environment, for the RL agent (learning step 4, Phase 5).

The rules are exactly those of game.py: at each page the n_candidates (10) unvisited links with the
highest title scores are the candidates, the target's link is clicked as soon as it is on the page, there is
no back action, and the game fails at a dead end or at the click limit.

Actions (20): 0..9 click candidate i (reward -1), 10..19 peek at candidate i (reward -c). The action mask
allows clicks on existing candidates and peeks at existing candidates not yet peeked at on this page.

A failed game gets -(max_clicks - clicks so far), so the return of every game is exactly minus its penalized
cost: maximising the return minimises the measure the agents are compared with. Reaching the target is thus
worth avoiding a penalty of up to max_clicks clicks (the proposal's "large reward at the target").

Observation (only what the agent may see; never page or target identities, never BFS distances), for each
candidate slot in title order: title score, log degree, whether the slot holds a candidate, whether it was
peeked at, and its intro score if it was (0 otherwise); then the current page's intro score towards the
target, the click count and the number of peeks on this page, both scaled to roughly [0, 1].

Optional potential-based shaping (Ng, Harada and Russell 1999): with a potential Φ(page, target), every
click also gets Φ(new page) - Φ(old page), with Φ = 0 once the game is over. This changes the rewards but
not which policy is best, and the shaping terms of a whole game add up to -Φ(start).
"""
from collections.abc import Callable

import gymnasium as gym
import numpy as np

from game import N_CANDIDATES
from graph import Graph
from information import Information

FEATURES_PER_CANDIDATE = 5
EXTRA_FEATURES = 3

# (start, target) pairs for training episodes, drawn by the environment's random generator
PairSampler = Callable[[np.random.Generator], tuple[int, int]]
Potential = Callable[[int, int], float]


class PeekEnv(gym.Env):
    def __init__(self, graph: Graph, information: Information, c: float, sample_pair: PairSampler,
                 max_clicks: int = 100, n_candidates: int = N_CANDIDATES, potential: Potential | None = None,
                 seed: int = 0, privileged: bool = False, peek_mode: str = "single"):
        """privileged: a diagnostic only (docs/1-bilgi-maliyetli/asama5-kapi.md, section 9, positive control). The
        observation gets
        one more page feature, 1 where peeking at every candidate would lead to a click strictly closer to the
        target than the title ranking's first candidate (the learnability test's "helps" label, from BFS
        distances), else 0. An agent with it is not playable and is never compared at the gate.

        peek_mode "page": instead of one peek action per candidate there is a single action k, "peek at every
        candidate on this page" (cost c per candidate), allowed once per page and only with at least two
        candidates. A page then takes at most two decisions (peek or not, then the click), so a game is a few
        dozen steps instead of over a hundred, and the decision whose value is to be learned is a single action.
        The game's rules and its penalized cost are those of game.py; only the agent's choices are coarser."""
        if peek_mode not in ("single", "page"):
            raise ValueError(f"Bilinmeyen göz atma kipi: {peek_mode}")
        self.page_mode = peek_mode == "page"
        self.graph = graph
        self.info = information
        self.c = c
        self.sample_pair = sample_pair
        self.max_clicks = max_clicks
        self.k = n_candidates
        self.potential = potential
        self.privileged = privileged
        self.n_extra = EXTRA_FEATURES + int(privileged)
        self.rng = np.random.default_rng(seed)
        self.log_degree = np.log1p(np.diff(graph.indptr)).astype(np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (FEATURES_PER_CANDIDATE * self.k + self.n_extra,),
                                                dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.k + 1 if self.page_mode else 2 * self.k)
        self.done = True

    # --- Game -----------------------------------------------------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        """Starts a game: options={"start": s, "target": t} plays a given pair, otherwise a sampled one.

        A given pair can be over before the first decision (the target's link is on the start page): then
        info["done"] is True and info["reward"] holds the reward already earned, because Gymnasium's reset
        cannot end an episode. Sampled pairs are drawn again until the agent has a decision to make, since
        such games teach nothing and a learner cannot act in them.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and "start" in options:
            return self._start(int(options["start"]), int(options["target"]))
        while True:
            obs, info = self._start(*self.sample_pair(self.rng))
            if not info["done"]:
                return obs, info

    def _start(self, start: int, target: int):
        self.start, self.target = start, target
        self.current = self.start
        self.visited = np.zeros(self.graph.n_nodes, dtype=bool)
        self.visited[self.start] = True
        if self.privileged:
            distances = self.graph.distances_to(self.target).astype(np.float64)
            self.distance = np.where(distances < 0, np.inf, distances)
        self.clicks = 0
        self.peeks = 0
        self.reached = False
        self.done, reward = self._next_page()
        return self._observation(), {"done": self.done, "reward": reward}

    def _next_page(self) -> tuple[bool, float]:
        """Moves on until the agent has a decision to make or the game is over; returns (over, reward on the way)."""
        if self.current == self.target:
            self.reached = True
            return True, 0.0
        if self.clicks >= self.max_clicks:
            return True, 0.0  # every click up to the limit has already been paid
        links = self.graph.neighbors(self.current)
        links = links[~self.visited[links]]
        if links.size == 0:  # dead end
            return True, -float(self.max_clicks - self.clicks)
        if np.any(links == self.target):  # the target's title is free information: click it
            self.clicks += 1
            self.reached = True
            return True, -1.0
        title = self.info.title_scores(links, self.target, self.current, self.clicks)
        order = np.argsort(-title, kind="stable")[: self.k]
        self.candidates = links[order]
        self.title = title[order].astype(np.float32)
        self.revealed = np.full(len(self.candidates), np.nan, dtype=np.float32)
        self.page_peeks = 0
        if self.privileged:
            self.helps = float(self.peek_helps())
        return False, 0.0

    def peek_helps(self) -> bool:
        """Whether the always-peek click (best intro score, first one on ties) is strictly closer to the target
        than the first candidate in title order. Needs privileged (BFS distances)."""
        intro = self.info.intro_scores(self.candidates, self.target, self.current, self.clicks)
        choice = int(np.argmax(intro))
        return bool(self.distance[self.candidates[choice]] < self.distance[self.candidates[0]])

    def _phi(self, page: int) -> float:
        return float(self.potential(page, self.target)) if self.potential else 0.0

    def step(self, action: int):
        if self.done or not self.action_masks()[action]:
            raise ValueError(f"Geçersiz eylem: {action}")
        if action >= self.k and self.page_mode:  # peek at every candidate
            n = len(self.candidates)
            self.revealed[:] = self.info.intro_scores(self.candidates, self.target, self.current, self.clicks)
            self.peeks += n
            self.page_peeks += n
            return self._observation(), -self.c * n, False, False, {}
        if action >= self.k:  # peek
            i = action - self.k
            self.revealed[i] = self.info.intro_scores(self.candidates[i : i + 1], self.target, self.current,
                                                      self.clicks)[0]
            self.peeks += 1
            self.page_peeks += 1
            return self._observation(), -self.c, False, False, {}
        before = self._phi(self.current)
        self.current = int(self.candidates[action])
        self.clicks += 1
        self.visited[self.current] = True
        self.done, extra = self._next_page()
        shaping = (0.0 if self.done else self._phi(self.current)) - before
        return self._observation(), -1.0 + extra + shaping, self.done, False, {}

    def action_masks(self) -> np.ndarray:
        mask = np.zeros(self.action_space.n, dtype=bool)
        if self.done:
            return mask
        n = len(self.candidates)
        mask[:n] = True
        if self.page_mode:
            mask[self.k] = self.page_peeks == 0 and n >= 2
        else:
            mask[self.k : self.k + n] = np.isnan(self.revealed)
        return mask

    # --- Observation ----------------------------------------------------------------------------------------
    def _observation(self) -> np.ndarray:
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        if self.done:
            return obs
        n, k = len(self.candidates), self.k
        peeked = ~np.isnan(self.revealed)
        obs[0:n] = self.title
        obs[k : k + n] = self.log_degree[self.candidates]
        obs[2 * k : 2 * k + n] = 1.0
        obs[3 * k : 3 * k + n] = peeked
        obs[4 * k : 4 * k + n] = np.where(peeked, self.revealed, 0.0)
        page = np.array([self.current])
        obs[5 * k] = self.info.intro_scores(page, self.target, self.current, self.clicks)[0]
        obs[5 * k + 1] = self.clicks / self.max_clicks
        obs[5 * k + 2] = self.page_peeks / k
        if self.privileged:
            obs[5 * k + 3] = self.helps
        return obs

    def penalized_cost(self) -> float:
        """Penalized cost of the finished game: a lost game counts max_clicks clicks."""
        return (self.clicks if self.reached else self.max_clicks) + self.c * self.peeks


def feature_scaling(env: PeekEnv, games: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of the continuous features, measured over games of random allowed actions.

    Returns (loc, scale) for the FEATURES_PER_CANDIDATE + EXTRA_FEATURES features: title score, log degree and
    intro score of a candidate (intro only where peeked at) and the page's intro score; the flags and the
    fractions already lie in [0, 1] and keep loc 0, scale 1. One loc and scale per feature serves every
    slot, so scaled scores stay comparable across candidates. Sampled games use the environment's generator.
    """
    k = env.k
    rng = np.random.default_rng(seed)
    title, degree, intro, page = [], [], [], []
    for _ in range(games):
        obs, info = env.reset()
        done = info["done"]
        while not done:
            exists, peeked = obs[2 * k : 3 * k] > 0, obs[3 * k : 4 * k] > 0
            title.append(obs[0:k][exists])
            degree.append(obs[k : 2 * k][exists])
            intro.append(obs[4 * k : 5 * k][peeked])
            page.append(obs[5 * k : 5 * k + 1])
            obs, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
    loc = np.zeros(FEATURES_PER_CANDIDATE + env.n_extra, dtype=np.float32)
    scale = np.ones_like(loc)
    for index, values in ((0, title), (1, degree), (4, intro), (FEATURES_PER_CANDIDATE, page)):
        values = np.concatenate(values)
        loc[index], scale[index] = values.mean(), max(float(values.std()), 1e-6)
    return loc, scale


def play_policy(env: PeekEnv, policy: Callable[[np.ndarray, np.ndarray], int], start: int, target: int) -> float:
    """Plays one game with policy(observation, mask) -> action and returns the episode's total reward."""
    obs, info = env.reset(options={"start": start, "target": target})
    total, done = info["reward"], info["done"]
    while not done:
        obs, reward, done, _, _ = env.step(policy(obs, env.action_masks()))
        total += reward
    return total
