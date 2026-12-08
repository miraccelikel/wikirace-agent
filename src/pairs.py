"""Test pair (start, target) generator.

By default pairs are drawn from the graph's largest strongly connected component, so
every game has a solution (West and Leskovec 2012). A pair's difficulty level is the
shortest path length from the start to the target.
"""
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from graph import Graph


@dataclass
class Pairs:
    starts: np.ndarray
    targets: np.ndarray
    distances: np.ndarray  # shortest path length (difficulty level)

    def __len__(self) -> int:
        return len(self.starts)

    def __iter__(self) -> Iterator[tuple[int, int, int]]:
        return zip(self.starts.tolist(), self.targets.tolist(), self.distances.tolist(), strict=True)


def shortest_distances(graph: Graph, starts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Shortest path length of each pair; pairs with the same target share one BFS."""
    distances = np.empty(len(starts), dtype=np.int32)
    order = np.argsort(targets, kind="stable")
    unique_targets, first = np.unique(targets[order], return_index=True)
    for target, group in zip(unique_targets.tolist(), np.split(order, first[1:]), strict=True):
        distances[group] = graph.distances_to(target)[starts[group]]
    return distances


def random_pairs(
    graph: Graph,
    n_pairs: int,
    rng: np.random.Generator,
    nodes: np.ndarray | None = None,
    target_nodes: np.ndarray | None = None,
    max_distance: int | None = None,
) -> Pairs:
    """Uniformly random pairs from a set of nodes (the start differs from the target).

    If target_nodes is given, targets are drawn only from it (e.g. test targets). If max_distance is given,
    only pairs whose shortest path has at most max_distance clicks are kept: batches of random pairs are drawn
    until n_pairs such pairs are found, so the result is uniform over those pairs (Phase 5's short-path games).
    """
    if max_distance is not None:
        found: list[Pairs] = []
        while sum(len(p) for p in found) < n_pairs:
            batch = random_pairs(graph, n_pairs, rng, nodes, target_nodes)
            keep = batch.distances <= max_distance
            found.append(Pairs(batch.starts[keep], batch.targets[keep], batch.distances[keep]))
        return Pairs(*(np.concatenate([getattr(p, field) for p in found])[:n_pairs]
                       for field in ("starts", "targets", "distances")))
    nodes = graph.largest_scc() if nodes is None else np.asarray(nodes)
    starts = rng.choice(nodes, n_pairs)
    targets = rng.choice(nodes if target_nodes is None else target_nodes, n_pairs)
    same = starts == targets
    while same.any():
        # With a restricted target pool redraw the start, otherwise the target (as in earlier versions)
        if target_nodes is None:
            targets[same] = rng.choice(nodes, int(same.sum()))
        else:
            starts[same] = rng.choice(nodes, int(same.sum()))
        same = starts == targets
    return Pairs(starts, targets, shortest_distances(graph, starts, targets))


def stratified_pairs(
    graph: Graph,
    per_level: int,
    rng: np.random.Generator,
    levels: range = range(1, 7),
    nodes: np.ndarray | None = None,
    max_targets: int = 100_000,
) -> Pairs:
    """An equal number of pairs from each difficulty level.

    For each randomly drawn target, one of the nodes at each distance from it is
    taken as the start. Rare levels (very long paths) may stay incomplete after
    max_targets targets have been tried.
    """
    nodes = graph.largest_scc() if nodes is None else np.asarray(nodes)
    in_nodes = np.zeros(graph.n_nodes, dtype=bool)
    in_nodes[nodes] = True
    collected: dict[int, list[tuple[int, int]]] = {level: [] for level in levels}

    for _ in range(max_targets):
        missing = [level for level, found in collected.items() if len(found) < per_level]
        if not missing:
            break
        target = int(rng.choice(nodes))
        distances = graph.distances_to(target)
        for level in missing:
            candidates = np.flatnonzero((distances == level) & in_nodes)
            if candidates.size:
                collected[level].append((int(rng.choice(candidates)), target))

    found = [(start, target, level) for level, pairs in collected.items() for start, target in pairs]
    starts, targets, distances = (np.array(column, dtype=np.int64) for column in zip(*found, strict=True))
    return Pairs(starts, targets, distances.astype(np.int32))
