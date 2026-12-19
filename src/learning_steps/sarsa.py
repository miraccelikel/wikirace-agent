"""RL learning step 3: West and Leskovec's (2012) linear SARSA agent, reproduced from scratch on Wikispeedia.

The agent searches with the paper's Algorithm 1 (westleskovec.py): pop a page from the stack, visit it,
push its neighbours in increasing order of value. The value of moving to candidate u' from page u towards
target t is linear in features, with a separate weight vector for every path position i:

    V_i(u' | u, t) = w_i · f(u' | u, t)

Features (the paper's list, plus a constant bias): degree of u' and of u; TF-IDF cosine of the full texts
of (u', t), (u, t) and (u, u'); the same three with link cosine (cosine of IDF-weighted out-link vectors);
and the taxonomic distance of u' and t in the category tree. Degrees and cosines are taken in logarithmic
form as in the paper; all features are then standardised to mean 0 and variance 1.

Learning is the paper's temporal-difference update (equation 2), done in every iteration of the search
loop once the neighbours have been pushed, with u_{i+1} the page on top of the stack:

    w_i <- w_i + alpha * (r(u_i) + V_{i+1}(u_{i+1} | u_i, t) - V_i(u_i | u_{i-1}, t)) * f(u_i | u_{i-1}, t)

The reward is -1 for every page that is not the target and +1 for the target (the paper only says negative
and positive). The paper leaves the learning rate, the number of training tasks, the number of path positions
with their own weights and the initial weights open; the choices here are POSITIONS, ALPHA, the --tasks
option and small random initial weights. Path positions count clicks: the start page is position 0 and has
no value of its own, the page reached by the first click is position 1. Neighbours of u_i are ranked with
V_{i+1}, the value they would have at the next position, so that the ranking and the update use the same values.

Usage: python -m learning_steps.sarsa [--tasks 20000] [--seed 0] [--random-pairs 100000]
"""
import argparse
import time
from collections.abc import Callable

import numpy as np

from graph import Graph

POSITIONS = 6  # path positions with their own weights; later positions share the last vector
ALPHA = 0.01  # chosen from 0.001, 0.003, 0.01 and 0.03 (docs/1-bilgi-maliyetli/ogrenme-basamaklari.md)
GOAL_REWARD = 1.0
STEP_REWARD = -1.0
LOG_EPS = 0.01  # cosines can be 0; log(LOG_EPS + x) keeps them finite
FEATURE_NAMES = ["bias", "deg(u')", "deg(u)", "tfidf(u',t)", "tfidf(u,t)", "tfidf(u,u')",
                 "linkcos(u',t)", "linkcos(u,t)", "linkcos(u,u')", "taxdist(u',t)"]

# (candidates, current page, target) -> feature matrix (number of candidates x number of features)
FeatureFn = Callable[[np.ndarray, int, int], np.ndarray]


class LinearSarsa:
    """One linear value function per path position, learned with the TD update of equation (2)."""

    def __init__(self, n_features: int, positions: int = POSITIONS, alpha: float = ALPHA, seed: int = 0):
        self.weights = np.random.default_rng(seed).normal(0.0, 0.01, (positions, n_features))
        self.alpha = alpha

    def slot(self, position: int) -> int:
        """Weight vector of path position `position` (1-based); positions past the last share it."""
        return min(position, len(self.weights)) - 1

    def values(self, features: np.ndarray, position: int) -> np.ndarray:
        return features @ self.weights[self.slot(position)]

    def update(self, features: np.ndarray, position: int, reward: float, next_value: float) -> None:
        w = self.weights[self.slot(position)]
        w += self.alpha * (reward + next_value - float(features @ w)) * features


def play(graph: Graph, features: FeatureFn, agent: LinearSarsa, start: int, target: int,
         rng: np.random.Generator, give_up_prob: float = 0.0, learn: bool = False,
         max_steps: int | None = None, *, skip_revisits: bool = False) -> tuple[list[int], bool, bool]:
    """Algorithm 1 with the learned values; with learn=True the weights are updated after every step.

    Returns (visit sequence, target reached, given up). The search loop is the one of
    westleskovec.play_algorithm1 by default. With skip_revisits, stale stack entries are
    discarded before bootstrapping, counting a step or drawing a dropout event.
    """
    stack = [start]
    visited = np.zeros(graph.n_nodes, dtype=bool)
    sequence: list[int] = []
    current_features = None  # f(u_i | u_{i-1}, t) of the page just visited; none for the start page
    while stack:
        if sequence and give_up_prob and rng.random() < give_up_prob:
            return sequence, False, True
        if max_steps is not None and len(sequence) >= max_steps:
            return sequence, False, True
        node = stack.pop()
        if learn and sequence:
            current_features = features(np.array([node]), sequence[-1], target)[0]
        sequence.append(node)
        step = len(sequence) - 1  # path position of this page: the start is 0, the first click 1
        if node == target:
            if learn and current_features is not None:
                agent.update(current_features, step, GOAL_REWARD, 0.0)
            return sequence, True, False
        if not visited[node]:
            visited[node] = True
            neighbors = graph.neighbors(node)
            if skip_revisits:
                neighbors = neighbors[~visited[neighbors]]
            if neighbors.size:
                values = agent.values(features(neighbors, node, target), step + 1)
                for neighbor in neighbors[np.argsort(values, kind="stable")].tolist():
                    stack.append(neighbor)
                    if neighbor == target:
                        break  # so that the target is chosen at the next step
        if skip_revisits:
            # A pending page can be reached through a newer, higher-priority branch.
            while stack and visited[stack[-1]]:
                stack.pop()
        if learn and current_features is not None:
            next_value = 0.0
            if stack:
                next_features = features(np.array([stack[-1]]), node, target)[0]
                next_value = float(agent.values(next_features, step + 1))
            agent.update(current_features, step, STEP_REWARD, next_value)
    return sequence, False, False


# --- Wikispeedia features ---------------------------------------------------------------------------------------
class WikispeediaFeatures:
    """The paper's features on Wikispeedia, computed from precomputed similarity matrices."""

    def __init__(self, graph: Graph, text_similarity: np.ndarray, link_similarity: np.ndarray,
                 categories: list[list[tuple[str, ...]]]):
        self.graph = graph
        self.log_degree = np.log1p(np.diff(graph.indptr)).astype(np.float32)
        self.text = np.log(LOG_EPS + text_similarity)
        self.link = np.log(LOG_EPS + link_similarity)
        self.article_categories, self.to_category = taxonomy(categories)
        self._taxonomy_target = -1
        self._taxonomy: np.ndarray | None = None
        self.mean = np.zeros(len(FEATURE_NAMES))
        self.std = np.ones(len(FEATURE_NAMES))

    def taxonomic_distances(self, target: int) -> np.ndarray:
        """Edges between every article and the target in the category tree (cached for the last target)."""
        if self._taxonomy_target != target:
            target_categories = self.article_categories[target]
            if target_categories:
                distances = 2.0 + self.to_category[:, target_categories].min(axis=1)
            else:
                distances = np.full(self.graph.n_nodes, NO_CATEGORY)
            distances[target] = 0.0
            self._taxonomy_target, self._taxonomy = target, distances
        return self._taxonomy

    def raw(self, candidates: np.ndarray, current: int, target: int) -> np.ndarray:
        k = len(candidates)
        return np.column_stack([
            np.ones(k),
            self.log_degree[candidates],
            np.full(k, self.log_degree[current]),
            self.text[candidates, target],
            np.full(k, self.text[current, target]),
            self.text[current, candidates],
            self.link[candidates, target],
            np.full(k, self.link[current, target]),
            self.link[current, candidates],
            self.taxonomic_distances(target)[candidates],
        ])

    def fit_scaling(self, nodes: np.ndarray, rng: np.random.Generator, samples: int = 2000) -> None:
        """Mean and standard deviation of every feature over random (page, neighbours, target) samples."""
        rows = []
        for _ in range(samples):
            current, target = (int(x) for x in rng.choice(nodes, 2, replace=False))
            neighbors = self.graph.neighbors(current)
            if neighbors.size:
                rows.append(self.raw(neighbors, current, target))
        stacked = np.vstack(rows)
        self.mean = stacked.mean(axis=0)
        self.std = stacked.std(axis=0)
        self.mean[0], self.std[0] = 0.0, 1.0  # keep the bias at 1
        self.std[self.std == 0] = 1.0

    def __call__(self, candidates: np.ndarray, current: int, target: int) -> np.ndarray:
        return (self.raw(candidates, current, target) - self.mean) / self.std


NO_CATEGORY = 20.0  # distance used for an article without a category


def taxonomy(categories: list[list[tuple[str, ...]]]) -> tuple[list[list[int]], np.ndarray]:
    """Category indices of every article, and the tree distance from every article to every category.

    Articles are leaves under their categories, so the distance between two articles is 2 plus the distance
    between their categories; an article with several categories takes the closest pair. Two category paths
    such as subject.Science.Biology and subject.Science.Physics are len(a) + len(b) - 2 * (common prefix)
    edges apart.
    """
    names = sorted({path for paths in categories for path in paths})
    index = {path: i for i, path in enumerate(names)}
    between = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            common = 0
            while common < min(len(a), len(b)) and a[common] == b[common]:
                common += 1
            between[i, j] = len(a) + len(b) - 2 * common
    article_categories = [[index[path] for path in paths] for paths in categories]
    to_category = np.full((len(categories), len(names)), NO_CATEGORY - 2.0)
    for article, cats in enumerate(article_categories):
        if cats:
            to_category[article] = between[cats].min(axis=0)
    return article_categories, to_category


def link_cosine(graph: Graph) -> np.ndarray:
    """Cosine of IDF-weighted out-link vectors (Milne and Witten 2008) for every pair of pages."""
    n = graph.n_nodes
    in_degree = np.bincount(graph.indices, minlength=n)
    idf = np.log(n / np.maximum(in_degree, 1)).astype(np.float32)
    vectors = np.zeros((n, n), dtype=np.float32)
    for u in range(n):
        links = graph.neighbors(u)
        vectors[u, links] = idf[links]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.where(norms > 0, norms, 1.0)
    return vectors @ vectors.T


def text_cosine(full_text) -> np.ndarray:
    """Full-text TF-IDF cosine for every pair of pages (dense, float32)."""
    n = full_text.n_rows
    matrix = np.empty((n, n), dtype=np.float32)
    for row in range(n):
        matrix[:, row] = full_text.similarities_to(full_text, row)
    return matrix


def load_categories(articles: list[str]) -> list[list[tuple[str, ...]]]:
    """Category paths of every article from categories.tsv ('subject.Science.Biology' -> its components)."""
    from data import wikispeedia

    index = {a: i for i, a in enumerate(articles)}
    categories: list[list[tuple[str, ...]]] = [[] for _ in articles]
    for article, category in wikispeedia.read_tsv(wikispeedia.GRAPH_DIR / "categories.tsv"):
        if article in index:
            categories[index[article]].append(tuple(category.split(".")))
    return categories


def wikispeedia_features(seed: int = 0) -> tuple[Graph, list[str], WikispeediaFeatures]:
    """Graph, article names and standardised features; the two similarity matrices are cached on disk."""
    from data import wikispeedia
    from paths import INTERIM_DIR

    graph, articles = wikispeedia.build_graph()
    cache = INTERIM_DIR / "wikispeedia_similarities.npz"
    if cache.exists():
        with np.load(cache) as f:
            text, link = f["text"], f["link"]
    else:
        text = text_cosine(wikispeedia.load_full_text_tfidf(articles))
        link = link_cosine(graph)
        np.savez(cache, text=text, link=link)
    features = WikispeediaFeatures(graph, text, link, load_categories(articles))
    features.fit_scaling(graph.largest_scc(), np.random.default_rng(seed))
    return graph, articles, features


def main(argv: list[str] | None = None) -> None:
    from data import wikispeedia
    from evaluate import human_missions, summarize
    from pairs import random_pairs

    parser = argparse.ArgumentParser(description="RL öğrenme basamağı 3: West ve Leskovec'in doğrusal SARSA ajanı")
    parser.add_argument("--tasks", type=int, default=20_000, help="eğitim görevi (rastgele çift) sayısı")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=ALPHA, help="öğrenme hızı (makalede belirtilmemiş)")
    parser.add_argument("--max-steps", type=int, default=300, help="eğitimde bir görevin en fazla adımı")
    parser.add_argument("--random-pairs", type=int, default=100_000, help="rastgele test setinin çift sayısı")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    graph, articles, features = wikispeedia_features(args.seed)
    print(f"Özellikler hazır: {time.perf_counter() - started:.0f} sn", flush=True)

    agent = LinearSarsa(len(FEATURE_NAMES), alpha=args.alpha, seed=args.seed)
    core = graph.largest_scc()
    rng = np.random.default_rng([args.seed, 1])
    started = time.perf_counter()
    for task in range(args.tasks):
        start, target = (int(x) for x in rng.choice(core, 2, replace=False))
        play(graph, features, agent, start, target, rng, learn=True, max_steps=args.max_steps)
        if (task + 1) % 5000 == 0:
            print(f"  {task + 1} görev: {time.perf_counter() - started:.0f} sn", flush=True)

    def evaluate(name, pairs, give_up_prob):
        # Same per-game random generators as westleskovec.run, played sorted by target (cached features)
        n = len(pairs)
        clicks, reached, gave_up = np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
        for i in np.argsort(pairs.targets, kind="stable").tolist():
            game_rng = np.random.default_rng([args.seed, i])
            sequence, reached[i], gave_up[i] = play(graph, features, agent, int(pairs.starts[i]),
                                                    int(pairs.targets[i]), game_rng, give_up_prob)
            clicks[i] = len(sequence) - 1
        return summarize(name, clicks, np.zeros(n), pairs.distances.astype(float), reached, gave_up)

    node_ids = {a: i for i, a in enumerate(articles)}
    humans = human_missions(graph, node_ids, wikispeedia.load_human_paths())
    human = evaluate("SARSA", humans.pairs, 0.0)
    pairs = random_pairs(graph, args.random_pairs, np.random.default_rng(args.seed))
    random_set = evaluate("SARSA", pairs, 0.005)
    print(f"\nİnsan test seti ({len(humans.pairs)} görev): ek yük {human.mean_overhead:.2f}, "
          f"uzun yol %{100 * human.long_rate:.1f}")
    print(f"Rastgele test seti ({len(pairs)} çift, ρ = 0,005): ek yük {random_set.mean_overhead:.2f}, "
          f"uzun yol %{100 * random_set.long_rate:.1f}, bırakılan %{100 * random_set.gave_up / random_set.games:.1f}")
    print("\nÖğrenilen ağırlıklar (yol konumu 1–6):")
    for name, column in zip(FEATURE_NAMES, agent.weights.T, strict=True):
        print(f"  {name:<14}" + "".join(f"{w:>8.3f}" for w in column))


if __name__ == "__main__":
    main()
