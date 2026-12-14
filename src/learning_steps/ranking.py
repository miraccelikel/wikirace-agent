"""Compare LambdaRank feature sets and inspect long SARSA searches under Algorithm 1."""
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np

from data.wikispeedia_embeddings import ENCODERS, vector_path
from learning_steps.navigation import evaluate, examples, report, setup


class RankScorer:
    def __init__(self, model):
        self.model = model

    def values(self, features, position):
        return self.model.predict(features, num_threads=1)


class SemanticFeatures:
    def __init__(self, base, vectors):
        self.base = base
        self.similarity = vectors @ vectors.T

    def __call__(self, candidates, current, target):
        sim = self.similarity
        return np.column_stack((self.base(candidates, current, target), sim[candidates, target],
                                sim[current, candidates], np.full(len(candidates), sim[current, target])))


def inspect_routes(seed, graph, articles, features, agent, pairs, traces):
    excess = np.array([len(route) - 1 for route in traces]) - pairs.distances
    repeats = np.array([len(route) - len(set(route)) for route in traces])
    worst = int(np.argmax(np.bincount(pairs.targets, weights=excess)))
    mask = pairs.targets == worst
    incoming = graph.reversed.out_degree()
    other = np.mean(1 + excess[~mask] / pairs.distances[~mask]) if not mask.all() else np.nan
    print(f"Seed {seed}: largest excess target={articles[worst]}, missions={mask.sum()}, "
          f"incoming={incoming[worst]}, median incoming={np.median(incoming[np.unique(pairs.targets)])}, "
          f"excess={excess[mask].sum()}, repeats={repeats[mask].sum()}, other overhead={other:.4f}", flush=True)
    print(f"Seed {seed}: human excess={excess.sum()}, repeats={repeats.sum()}, "
          f"unique-only overhead={np.mean(1 + (excess - repeats) / pairs.distances):.4f}", flush=True)
    for i in np.argsort(-excess)[:3]:
        route = traces[i]
        start, target = route[0], route[-1]
        distances = graph.distances_to(target)
        neighbors = graph.neighbors(start)
        scores = agent.values(features(neighbors, start, target), 1)
        ordered = neighbors[np.argsort(scores, kind="stable")[::-1]]
        good = ordered[(distances[ordered] >= 0) & (distances[ordered] < distances[start])]
        first_rank = np.flatnonzero(ordered == good[0])[0] + 1
        first_progress = next(j for j, node in enumerate(route) if 0 <= distances[node] < distances[start])
        print(f"Seed {seed}: {articles[start]} -> {articles[target]}, clicks={len(route)-1}, "
              f"optimal={distances[start]}, repeats={repeats[i]}, first={articles[route[1]]}, "
              f"first distance={distances[route[1]]}, best progress rank={first_rank}/{len(ordered)}, "
              f"first progress at={first_progress}", flush=True)


def train_ranker(graph, features, train, valid, seed):
    params = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [1], "num_threads": 3,
              "seed": seed, "verbosity": -1, "lambdarank_truncation_level": 4}
    return lgb.train(params, examples(graph, features, train, ranking=True), num_boost_round=300,
                     valid_sets=[examples(graph, features, valid, ranking=True)],
                     callbacks=[lgb.early_stopping(20, verbose=False)])


def benchmark(seed):
    graph, articles, base, train, valid, agent, tasks = setup(seed)
    results = {}
    for name, pairs, dropout in tasks:
        traces = [None] * len(pairs) if name == "human" else None
        results[name] = {"SARSA": evaluate(graph, base, agent, pairs, dropout, traces)}
        if traces is not None:
            inspect_routes(seed, graph, articles, base, agent, pairs, traces)

    for encoder in ("classic", *ENCODERS):
        features = base
        if encoder != "classic":
            features = SemanticFeatures(base, np.load(vector_path(encoder, articles)))
        model = train_ranker(graph, features, train, valid, seed)
        print(f"Seed {seed} {encoder}: trees={model.best_iteration}, validation={model.best_score}", flush=True)
        for name, pairs, dropout in tasks:
            result = evaluate(graph, features, RankScorer(model), pairs, dropout)
            results[name][encoder] = result
            reference = "SARSA" if encoder == "classic" else "classic"
            report(f"Seed {seed} {name}", pairs, results[name][reference], result, (reference, encoder))
            if encoder != "classic":
                report(f"Seed {seed} {name}", pairs, results[name]["SARSA"], result, ("SARSA", encoder))


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(benchmark, range(3)))
