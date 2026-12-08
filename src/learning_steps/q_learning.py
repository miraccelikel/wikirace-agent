"""RL learning step 2, part 2: tabular Q-learning from scratch on the small information-cost environment.

Q[s, a] estimates the return (minus the penalized cost still to come) of taking action a in state s and
acting well afterwards. After every step it moves towards the observed reward plus the best Q value of
the next state (Sutton and Barto, chapter 6.5):

    Q[s, a] += alpha * (r + gamma * max over valid a' of Q[s', a'] - Q[s, a])

Exploration is epsilon-greedy over the valid actions, with epsilon falling linearly during training.
The step's goal is to see the peek behaviour change with c: the same environment is learned separately
for every c, and the learned policy is compared with never peeking and always peeking on the same pairs.

With 30,000 episodes per c the rarely visited peek actions keep Q values near their zero start, which looks
better than the negative values of well-tried clicks, so the greedy policy keeps peeking at large c; 150,000
episodes remove most of this.

Usage: python -m learning_steps.q_learning [--episodes 150000] [--seeds 0,1,2]
"""
import argparse
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from learning_steps.tiny_env import N_ACTIONS, N_CANDIDATES, N_STATES, MatrixInformation, TinyPeekEnv

Policy = Callable[[TinyPeekEnv], int]


class QLearning:
    def __init__(self, alpha: float = 0.1, gamma: float = 1.0, seed: int = 0):
        self.q = np.zeros((N_STATES, N_ACTIONS))
        self.alpha = alpha
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

    def greedy(self, state: int, mask: np.ndarray) -> int:
        """Best valid action; ties go to the lowest action index (clicking the first candidate first)."""
        values = np.where(mask, self.q[state], -np.inf)
        return int(np.argmax(values))

    def act(self, state: int, mask: np.ndarray, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(mask)))
        return self.greedy(state, mask)

    def update(self, state: int, action: int, reward: float, next_state: int, next_mask: np.ndarray, done: bool):
        best_next = 0.0 if done else float(np.max(self.q[next_state][next_mask]))
        self.q[state, action] += self.alpha * (reward + self.gamma * best_next - self.q[state, action])

    def train(self, env: TinyPeekEnv, episodes: int, epsilon_start: float = 1.0, epsilon_end: float = 0.05):
        """Plays episodes on random pairs; epsilon falls linearly over the first 80% of the episodes."""
        decay = max(1, int(0.8 * episodes))
        for episode in range(episodes):
            epsilon = max(epsilon_end, epsilon_start - (epsilon_start - epsilon_end) * episode / decay)
            state, info = env.reset()
            done = info["done"]
            while not done:
                mask = env.action_masks()
                action = self.act(state, mask, epsilon)
                next_state, reward, done, _, _ = env.step(action)
                self.update(state, action, reward, next_state, env.action_masks() if not done else mask, done)
                state = next_state
        return self

    def policy(self) -> Policy:
        return lambda env: self.greedy(env.state(), env.action_masks())


def never_peek(env: TinyPeekEnv) -> int:
    """Clicks the candidate with the best title score (title-greedy)."""
    return 0


def always_peek(env: TinyPeekEnv) -> int:
    """Peeks at every candidate, then clicks the best intro score (intro-greedy; ties: earlier title rank)."""
    mask = env.action_masks()
    unpeeked = np.flatnonzero(mask[N_CANDIDATES:])
    if unpeeked.size:
        return N_CANDIDATES + int(unpeeked[0])
    return int(np.argmax(env.revealed))


@dataclass
class Result:
    penalized_cost: float
    success: float
    peeks: float  # per game, lost games included
    peek_share: float  # peeks per decision page


def evaluate(env: TinyPeekEnv, policy: Policy) -> Result:
    """Plays every ordered pair of different nodes once with the policy (no exploration)."""
    costs, reached, peeks, pages = [], [], [], 0
    n = env.graph.n_nodes
    for start in range(n):
        for target in range(n):
            if start == target:
                continue
            _, info = env.reset(options={"start": start, "target": target})
            done = info["done"]
            while not done:
                action = policy(env)
                pages += action < N_CANDIDATES  # one click per decision page
                _, _, done, _, _ = env.step(action)
            clicks = env.clicks if env.reached else env.max_clicks
            costs.append(clicks + env.c * env.peeks)
            reached.append(env.reached)
            peeks.append(env.peeks)
    return Result(float(np.mean(costs)), float(np.mean(reached)), float(np.mean(peeks)),
                  float(np.sum(peeks) / max(pages, 1)))


def wikispeedia_tiny(size: int = 50):
    """The tiny graph from Wikispeedia's best-linked articles and its TF-IDF title and intro score matrices."""
    from data import wikispeedia
    from information import TfidfInformation
    from learning_steps.tiny_env import induced, tiny_subgraph

    graph, articles = wikispeedia.build_graph()
    nodes = tiny_subgraph(graph, size)
    full = TfidfInformation(*wikispeedia.load_title_intro_tfidf(articles))
    title = np.stack([full.title_scores(nodes, int(t)) for t in nodes], axis=1)
    intro = np.stack([full.intro_scores(nodes, int(t)) for t in nodes], axis=1)
    return induced(graph, nodes), MatrixInformation(title, intro), [articles[i] for i in nodes]


COSTS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RL öğrenme basamağı 2: küçük grafta tablo tabanlı Q-learning")
    parser.add_argument("--episodes", type=int, default=150_000, help="her c ve tohum için eğitim bölümü sayısı")
    parser.add_argument("--seeds", default="0,1,2", help="virgülle ayrılmış tohumlar")
    parser.add_argument("--size", type=int, default=50, help="küçük grafın en az düğüm sayısı")
    parser.add_argument("--max-clicks", type=int, default=20)
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]

    graph, info, names = wikispeedia_tiny(args.size)
    print(f"Küçük graf: {graph.n_nodes} madde, {graph.n_edges} link; {graph.n_nodes * (graph.n_nodes - 1)} çift; "
          f"{N_CANDIDATES} aday; tıklama sınırı {args.max_clicks}; {args.episodes} bölüm × tohum {args.seeds}")
    print(f"\n{'c':>6}  {'hiç bakmayan':>13}  {'hep bakan':>10}  {'Q-learning':>18}  {'başarı Q':>9}  "
          f"{'göz atma/oyun Q':>16}  {'göz atılan sayfa':>17}")
    for c in COSTS:
        env = TinyPeekEnv(graph, info, c, args.max_clicks)
        never, always = evaluate(env, never_peek), evaluate(env, always_peek)
        learned = []
        for seed in seeds:
            env = TinyPeekEnv(graph, info, c, args.max_clicks, seed)
            agent = QLearning(seed=seed).train(env, args.episodes)
            learned.append(evaluate(env, agent.policy()))
        costs = np.array([r.penalized_cost for r in learned])
        print(f"{c:>6g}  {never.penalized_cost:>13.2f}  {always.penalized_cost:>10.2f}  "
              f"{costs.mean():>10.2f} ± {costs.std():<5.2f}  {np.mean([r.success for r in learned]):>9.1%}  "
              f"{np.mean([r.peeks for r in learned]):>16.2f}  {np.mean([r.peek_share for r in learned]):>17.2f}",
              flush=True)  # one row per c as soon as it is done, so a long sweep shows its progress
    print("\nDeğerler cezalı maliyettir (düşük olan iyi); Q-learning tohumların ortalaması ± standart sapması.")


if __name__ == "__main__":
    main()
