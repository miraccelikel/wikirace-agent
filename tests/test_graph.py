import networkx as nx
import numpy as np
import pytest

from conftest import random_graph
from wikirace.graph import Graph


def to_networkx(graph: Graph) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(range(graph.n_nodes))
    for u in range(graph.n_nodes):
        g.add_edges_from((u, int(v)) for v in graph.neighbors(u))
    return g


def test_from_edges_drops_duplicates_and_self_loops():
    graph = Graph.from_edges(3, [0, 0, 0, 1, 2], [2, 1, 2, 1, 0])
    assert graph.n_edges == 3
    assert graph.neighbors(0).tolist() == [1, 2]  # sıralı
    assert graph.neighbors(1).tolist() == []
    assert graph.has_edge(2, 0) and not graph.has_edge(0, 0)


def test_from_edges_rejects_unknown_nodes():
    with pytest.raises(ValueError):
        Graph.from_edges(2, [0], [2])


def test_reversed_flips_every_edge():
    graph = random_graph(30, 120, seed=1)
    reverse = graph.reversed
    assert reverse.n_edges == graph.n_edges
    for u in range(graph.n_nodes):
        for v in graph.neighbors(u):
            assert reverse.has_edge(int(v), u)
    assert reverse.reversed is graph


@pytest.mark.parametrize("seed", range(5))
def test_bfs_matches_networkx(seed):
    graph = random_graph(60, 150, seed)
    nx_graph = to_networkx(graph)
    for source in range(0, graph.n_nodes, 7):
        expected = nx.single_source_shortest_path_length(nx_graph, source)
        distances = graph.bfs(source)
        assert {v: int(d) for v, d in enumerate(distances) if d >= 0} == expected


@pytest.mark.parametrize("seed", range(5))
def test_distances_to_target_match_networkx(seed):
    graph = random_graph(60, 150, seed)
    nx_graph = to_networkx(graph)
    for target in range(0, graph.n_nodes, 11):
        expected = nx.single_target_shortest_path_length(nx_graph, target)
        distances = graph.distances_to(target)
        assert {v: int(d) for v, d in enumerate(distances) if d >= 0} == dict(expected)


def test_shortest_path_is_valid_and_shortest():
    graph = random_graph(80, 300, seed=3)
    for source, target in [(0, 5), (10, 70), (33, 2)]:
        path = graph.shortest_path(source, target)
        distance = graph.distances_to(target)[source]
        if distance < 0:
            assert path is None
            continue
        assert path[0] == source and path[-1] == target and len(path) - 1 == distance
        assert all(graph.has_edge(u, v) for u, v in zip(path, path[1:], strict=False))


@pytest.mark.parametrize("seed", range(5))
def test_strongly_connected_components_match_networkx(seed):
    graph = random_graph(80, 140, seed)
    labels = graph.strongly_connected_components()
    ours = {frozenset(np.flatnonzero(labels == label).tolist()) for label in np.unique(labels)}
    expected = {frozenset(c) for c in nx.strongly_connected_components(to_networkx(graph))}
    assert ours == expected
    assert set(graph.largest_scc().tolist()) == max(expected, key=len)
