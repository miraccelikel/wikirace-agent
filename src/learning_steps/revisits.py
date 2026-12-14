"""Measure the effect of suppressing repeat visits in Wikispeedia stack search."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from data.wikispeedia_embeddings import vector_path
from learning_steps.navigation import evaluate, report, setup, train_sarsa
from learning_steps.ranking import RankScorer, SemanticFeatures, train_ranker


def benchmark(seed):
    graph, articles, base, train, valid, original, tasks = setup(seed)
    retrained = train_sarsa(graph, base, train, seed, skip_revisits=True)
    semantic = SemanticFeatures(base, np.load(vector_path("minilm", articles)))
    ranker = RankScorer(train_ranker(graph, semantic, train, valid, seed))
    variants = [
        ("SARSA", base, original, False),
        ("fixed", base, original, True),
        ("retrained", base, retrained, True),
        ("MiniLM", semantic, ranker, False),
        ("unique", semantic, ranker, True),
    ]
    for name, pairs, dropout in tasks:
        results = {}
        for label, features, scorer, skip in variants:
            traces = [None] * len(pairs)
            results[label] = evaluate(graph, features, scorer, pairs, dropout, traces, skip_revisits=skip)
            repeats = sum(len(route) - len(set(route)) for route in traces)
            if skip and repeats:
                raise AssertionError("A page was visited twice")
            print(f"Seed {seed} {name} {label}: repeats={repeats}, max clicks={max(map(len, traces)) - 1}",
                  flush=True)
            if name == "human":
                pacman = {articles[path[0]]: len(path) - 1 for path in traces if articles[path[-1]] == "Pac-Man"}
                print(f"Seed {seed} {label} Pac-Man: {pacman}", flush=True)
        for left, right in (("SARSA", "fixed"), ("SARSA", "retrained"), ("fixed", "retrained"),
                            ("MiniLM", "unique"), ("SARSA", "unique"), ("retrained", "unique")):
            report(f"Seed {seed} {name}", pairs, results[left], results[right], (left, right))


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(benchmark, range(3)))
