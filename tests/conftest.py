import numpy as np
import pytest

from wikirace.graph import Graph


def random_graph(n_nodes: int, n_edges: int, seed: int) -> Graph:
    rng = np.random.default_rng(seed)
    return Graph.from_edges(n_nodes, rng.integers(0, n_nodes, n_edges), rng.integers(0, n_nodes, n_edges))


@pytest.fixture
def maze() -> Graph:
    """Çıkmazı ve döngüsü olan küçük graf.

        0 -> 1 -> 3 (çıkmaz)
        0 -> 2 -> 4 -> 5 -> 0
    """
    edges = [(0, 1), (0, 2), (1, 3), (2, 4), (4, 5), (5, 0)]
    return Graph.from_edges(6, [s for s, _ in edges], [t for _, t in edges])
