"""Paired Algorithm 1 benchmark on unseen Wikispeedia targets."""
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np

from data import wikispeedia
from evaluate import human_missions
from learning_steps import sarsa
from pairs import Pairs, random_pairs
from splits import split_targets


class DistanceScorer:
    """Use negative predicted distance as the stack priority."""

    def __init__(self, model):
        self.model = model

    def values(self, features, position):
        return -self.model.predict(features, num_threads=1)


def examples(graph, features, pairs, ranking=False):
    rows, labels, groups = [], [], []
    for target in np.unique(pairs.targets):
        distances = graph.distances_to(int(target))
        for start in pairs.starts[pairs.targets == target]:
            candidates = graph.neighbors(start)
            if ranking and (len(candidates) < 2 or target in candidates):
                continue  # Algorithm 1 has no choice to make here.
            rows.append(features(candidates, start, target))
            y = distances[candidates]
            if ranking:
                groups.append(len(candidates))
                labels.append(np.where(y < 0, 0, 1 + distances[start] - y).clip(min=0))
            else:
                labels.append(np.where(y < 0, distances.max() + 1, y))
    return lgb.Dataset(np.vstack(rows), label=np.concatenate(labels), group=groups if ranking else None)


def evaluate(graph, features, scorer, pairs, dropout, traces=None, *, skip_revisits=False):
    clicks = np.zeros(len(pairs))
    reached = np.zeros(len(pairs), bool)
    for i in np.argsort(pairs.targets, kind="stable").tolist():
        sequence, reached[i], _ = sarsa.play(
            graph, features, scorer, int(pairs.starts[i]), int(pairs.targets[i]),
            np.random.default_rng([0, i]), give_up_prob=dropout, skip_revisits=skip_revisits)
        clicks[i] = len(sequence) - 1
        if traces is not None:
            traces[i] = sequence
    return clicks / pairs.distances, reached


def report(name, pairs, baseline, modern, labels=("SARSA", "LightGBM")):
    common = baseline[1] & modern[1]
    for label, (ratio, reached) in zip(labels, (baseline, modern), strict=True):
        excess = (ratio[reached] - 1) * pairs.distances[reached]
        worst = max(1, int(np.ceil(len(excess) / 100)))
        share = np.sort(excess)[-worst:].sum() / max(1, excess.sum())
        print(f"{name} {label}: n={len(pairs)}, reached={reached.sum()}, overhead={ratio[reached].mean():.4f}, "
              f"long={(ratio[reached] > 2).mean():.2%}, top 1% excess share={share:.2%}", flush=True)
    delta = modern[0][common] - baseline[0][common]
    targets = pairs.targets[common]
    _, group = np.unique(targets, return_inverse=True)
    counts = np.bincount(group)
    sums = np.bincount(group, weights=delta)
    draws = np.random.default_rng(0).integers(len(counts), size=(2000, len(counts)))
    interval = np.percentile(sums[draws].sum(1) / counts[draws].sum(1), [2.5, 97.5])
    print(f"{name} {labels[1]} vs {labels[0]}: common={len(delta)}, delta={delta.mean():.4f}, CI={interval}",
          flush=True)


def train_sarsa(graph, features, train, seed, *, skip_revisits=False):
    agent = sarsa.LinearSarsa(len(sarsa.FEATURE_NAMES), seed=seed)
    rng = np.random.default_rng(seed)
    for start, target, _ in train:
        sarsa.play(graph, features, agent, start, target, rng, learn=True, max_steps=300,
                   skip_revisits=skip_revisits)
    print(f"Seed {seed}: SARSA training complete, skip_revisits={skip_revisits}", flush=True)
    return agent


def setup(seed):
    graph, articles, features = sarsa.wikispeedia_features()
    splits = split_targets(graph.largest_scc(), seed=0)
    features.fit_scaling(splits["train"], np.random.default_rng(0))
    train = random_pairs(graph, 20000, np.random.default_rng([seed, 1]), target_nodes=splits["train"])
    valid = random_pairs(graph, 2000, np.random.default_rng(2), target_nodes=splits["validation"])
    agent = train_sarsa(graph, features, train, seed)
    humans = human_missions(graph, {a: i for i, a in enumerate(articles)}, wikispeedia.load_human_paths()).pairs
    keep = np.isin(humans.targets, splits["test"])
    human = Pairs(humans.starts[keep], humans.targets[keep], humans.distances[keep])
    random = random_pairs(graph, 5000, np.random.default_rng(0), target_nodes=splits["test"])
    return graph, articles, features, train, valid, agent, (("human", human, 0.0), ("random", random, 0.005))


def benchmark(seed):
    graph, _, features, train, valid, agent, tasks = setup(seed)
    model = lgb.train({"objective": "regression_l1", "num_threads": 3, "verbosity": -1, "seed": seed},
                      examples(graph, features, train), num_boost_round=300,
                      valid_sets=[examples(graph, features, valid)], callbacks=[lgb.early_stopping(20, verbose=False)])
    print(f"Seed {seed}: fitted {model.best_iteration} trees", flush=True)
    for name, pairs, dropout in tasks:
        baseline = evaluate(graph, features, agent, pairs, dropout)
        modern = evaluate(graph, features, DistanceScorer(model), pairs, dropout)
        report(f"Seed {seed} {name}", pairs, baseline, modern)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(benchmark, range(3)))
