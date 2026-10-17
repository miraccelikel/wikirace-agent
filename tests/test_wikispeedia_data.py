"""İndirilmiş Wikispeedia verisiyle doğrulamalar; veri yoksa (ör. CI'de) atlanır."""
import numpy as np
import pytest

from wikirace.data import wikispeedia

pytestmark = [
    pytest.mark.data,
    pytest.mark.skipif(not wikispeedia.GRAPH_DIR.exists(), reason="Wikispeedia verisi indirilmemiş"),
]


@pytest.fixture(scope="module")
def graph():
    return wikispeedia.build_graph()[0]


def test_graph_size(graph):
    # 119.882 linkten 110'u kendine link ve grafa alınmaz
    assert graph.n_nodes == 4604
    assert graph.n_edges == 119_882 - 110


def test_largest_scc_matches_west_and_leskovec(graph):
    assert len(graph.largest_scc()) == 4051


def test_bfs_matches_published_distance_matrix(graph):
    for source, row in enumerate(wikispeedia.read_distance_matrix()):
        if source % 23:  # hızlı kalsın diye satırların bir kısmı
            continue
        expected = np.array([-1 if c == "_" else int(c) for c in row])
        np.testing.assert_array_equal(graph.bfs(source), expected)


def test_human_paths():
    paths = wikispeedia.load_human_paths()
    assert len(paths) == 51_318
    assert sum("<" in path for path in paths) > 0
