"""RL learning step 2, part 1: a small information-cost Wikirace environment for tabular RL.

The rules are those of game.py with 3 candidates: at each page the 3 unvisited links with the highest
title scores are the candidates, the target's link is clicked as soon as it is on the page, there is no
back action, and the game fails at a dead end or at the click limit.

Tabular Q-learning needs a small, discrete state. The state is built only from what the agent sees, never
from page or target identities: with identities in the state the agent could memorise the right click for
every pair and would never need to peek. The state is

- how far apart the two best title scores are (3 bins), and
- for each candidate, either "not peeked" or the bin (low, middle, high) of its revealed intro score,

that is 3 × 4³ = 192 states. Bin edges are the tertiles of the title gaps and intro scores over the graph.

Actions 0..2 click candidate i (reward -1), actions 3..5 peek at candidate i (reward -c). A failed game
gets -(max_clicks - clicks so far), so the return of every game is exactly minus its penalized cost:
maximising the return is minimising the measure the project compares agents with.
"""
import gymnasium as gym
import numpy as np

from graph import Graph

N_CANDIDATES = 3
GAP_BINS = 3
INTRO_BINS = 3
N_STATES = GAP_BINS * (INTRO_BINS + 1) ** N_CANDIDATES
N_ACTIONS = 2 * N_CANDIDATES


def tiny_subgraph(graph: Graph, size: int = 50) -> np.ndarray:
    """Nodes of a small strongly connected subgraph: the best-linked articles, grown until their largest
    strongly connected component has at least `size` nodes (sorted node ids of the full graph)."""
    in_degree = np.bincount(graph.indices, minlength=graph.n_nodes)
    order = np.argsort(-in_degree, kind="stable")
    for n_top in range(size, graph.n_nodes + 1):
        nodes = np.sort(order[:n_top])
        component = induced(graph, nodes).largest_scc()
        if len(component) >= size:
            return nodes[component]
    raise ValueError(f"Grafta {size} düğümlü güçlü bağlı bir alt graf yok")


def induced(graph: Graph, nodes: np.ndarray) -> Graph:
    """Subgraph on the given nodes; node i of the result is nodes[i]."""
    index = np.full(graph.n_nodes, -1)
    index[nodes] = np.arange(len(nodes))
    sources, targets = [], []
    for i, u in enumerate(nodes.tolist()):
        neighbors = index[graph.neighbors(u)]
        neighbors = neighbors[neighbors >= 0]
        sources += [i] * len(neighbors)
        targets += neighbors.tolist()
    return Graph.from_edges(len(nodes), sources, targets)


class MatrixInformation:
    """Information source with precomputed scores: title[v, t] and intro[v, t] for candidate v and target t."""

    def __init__(self, title: np.ndarray, intro: np.ndarray):
        self.title = title
        self.intro = intro

    def title_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.title[candidates, target]

    def intro_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.intro[candidates, target]


class TinyPeekEnv(gym.Env):
    """Information-cost Wikirace on a small graph with 3 candidates and a discrete state (see module docstring)."""

    def __init__(self, graph: Graph, information: MatrixInformation, c: float, max_clicks: int = 20, seed: int = 0):
        self.graph = graph
        self.info = information
        self.c = c
        self.max_clicks = max_clicks
        self.observation_space = gym.spaces.Discrete(N_STATES)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.pair_rng = np.random.default_rng(seed)
        self.gap_edges, self.intro_edges = self._bin_edges()

    def _bin_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Tertiles of the title gap and of the intro scores over every first page of every pair."""
        gaps, intros = [], []
        for target in range(self.graph.n_nodes):
            for page in range(self.graph.n_nodes):
                links = self.graph.neighbors(page)
                if page == target or links.size < 2 or np.any(links == target):
                    continue
                scores = np.sort(self.info.title[links, target])[::-1]
                gaps.append(scores[0] - scores[1])
                intros += self.info.intro[links, target].tolist()
        quantiles = [1 / 3, 2 / 3]
        return np.quantile(gaps, quantiles), np.quantile(intros, quantiles)

    # --- Game -----------------------------------------------------------------------------------------------
    def reset(self, seed: int | None = None, options: dict | None = None):
        """Starts a game; options={"start": s, "target": t} plays a given pair, otherwise a random one."""
        if options and "start" in options:
            self.start, self.target = int(options["start"]), int(options["target"])
        else:
            self.start, self.target = (int(x) for x in self.pair_rng.choice(self.graph.n_nodes, 2, replace=False))
        self.current = self.start
        self.visited = np.zeros(self.graph.n_nodes, dtype=bool)
        self.visited[self.start] = True
        self.clicks = 0
        self.peeks = 0
        self.reached = False
        self.done, reward = self._next_page()
        # A game can be over before the first decision (the target's link is on the start page): Gymnasium's
        # reset cannot end an episode, so this is reported in info together with the reward already earned
        return self.state(), {"done": self.done, "reward": reward}

    def _next_page(self) -> tuple[bool, float]:
        """Moves on from the current page until the agent has a decision to make or the game is over.

        Returns (game over, reward collected on the way): the automatic click on the target's link, or the
        failure penalty. At the click limit the penalty is 0, because every click up to it has been paid.
        """
        reward = 0.0
        if self.current == self.target:
            self.reached = True
            return True, reward
        if self.clicks >= self.max_clicks:
            return True, reward
        links = self.graph.neighbors(self.current)
        links = links[~self.visited[links]]
        if links.size == 0:  # dead end: the remaining clicks up to the limit are the penalty
            return True, reward - (self.max_clicks - self.clicks)
        if np.any(links == self.target):  # the target's title is free information: click it
            self.clicks += 1
            self.reached = True
            return True, reward - 1.0
        order = np.argsort(-self.info.title[links, self.target], kind="stable")[:N_CANDIDATES]
        self.candidates = links[order]
        self.revealed = np.full(len(self.candidates), np.nan)
        return False, reward

    def step(self, action: int):
        if not self.action_masks()[action]:
            raise ValueError(f"Geçersiz eylem: {action}")
        if action >= N_CANDIDATES:  # peek
            i = action - N_CANDIDATES
            self.revealed[i] = self.info.intro[self.candidates[i], self.target]
            self.peeks += 1
            return self.state(), -self.c, False, False, {}
        chosen = int(self.candidates[action])
        self.clicks += 1
        self.current = chosen
        self.visited[chosen] = True
        self.done, extra = self._next_page()
        return self.state(), -1.0 + extra, self.done, False, {}

    def action_masks(self) -> np.ndarray:
        """Valid actions: clicks on existing candidates and peeks at candidates not yet peeked at."""
        mask = np.zeros(N_ACTIONS, dtype=bool)
        n = len(self.candidates)
        mask[:n] = True
        mask[N_CANDIDATES:N_CANDIDATES + n] = np.isnan(self.revealed)
        return mask

    # --- State ----------------------------------------------------------------------------------------------
    def state(self) -> int:
        """Discrete state index from the title gap bin and the revealed intro bins (0 = not peeked)."""
        if self.done:
            return 0  # terminal: never used for learning
        scores = self.info.title[self.candidates, self.target]
        gap = scores[0] - scores[1] if len(scores) > 1 else np.inf
        index = int(np.searchsorted(self.gap_edges, gap))
        for i in range(N_CANDIDATES):
            value = self.revealed[i] if i < len(self.revealed) else np.nan
            peeked = 0 if np.isnan(value) else 1 + int(np.searchsorted(self.intro_edges, value))
            index = index * (INTRO_BINS + 1) + peeked
        return index
