import numpy as np
import pytest

from data.wikispeedia import GRAPH_DIR, build_graph, read_distance_matrix

UNREACHABLE = -1

# The dataset is not downloaded in CI; without it the tests in this file are skipped
pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not GRAPH_DIR.exists(), reason="Wikispeedia verisi indirilmemiş"),
]


@pytest.fixture(scope="module")
def graph():
    graph, _ = build_graph()
    return graph


@pytest.fixture(scope="module")
def distance_matrix(graph):
    """Matrix file -> (n, n) array; '_' (no path) becomes -1."""
    rows = [np.frombuffer(line.encode("ascii"), dtype=np.uint8)
            for line in read_distance_matrix()]
    # subtraction overflows in uint8, so convert to int16 first
    m = np.stack(rows).astype(np.int16) - ord("0")
    m[m == ord("_") - ord("0")] = UNREACHABLE
    assert m.shape == (graph.n_nodes, graph.n_nodes)
    return m


def test_edge_count(graph):
    # 110 of SNAP's 119,882 links must have been dropped as self-links
    assert graph.n_edges == 119_882 - 110


def test_distances_to_matches_matrix_sample(graph, distance_matrix):
    # Distance to the target = a COLUMN of the matrix (rows are sources)
    rng = np.random.default_rng(0)
    for target in rng.choice(graph.n_nodes, size=50, replace=False):
        np.testing.assert_array_equal(
            graph.distances_to(int(target)), distance_matrix[:, target],
            err_msg=f"hedef {target}",
        )


@pytest.mark.slow
def test_bfs_matches_matrix_all_sources(graph, distance_matrix):
    # All 4,604 sources: full verification of BFS
    for source in range(graph.n_nodes):
        np.testing.assert_array_equal(
            graph.bfs(source), distance_matrix[source],
            err_msg=f"kaynak {source}",
        )


def test_shortest_path_is_valid(graph, distance_matrix):
    rng = np.random.default_rng(1)
    core = graph.largest_scc()
    for _ in range(100):
        s, t = (int(x) for x in rng.choice(core, size=2, replace=False))
        path = graph.shortest_path(s, t)
        assert path[0] == s and path[-1] == t
        assert len(path) - 1 == distance_matrix[s, t]
        assert all(graph.has_edge(a, b) for a, b in zip(path, path[1:], strict=False))


def test_largest_scc_size(graph):
    # West and Leskovec (2012): the strongly connected core has 4,051 articles
    assert len(graph.largest_scc()) == 4_051
