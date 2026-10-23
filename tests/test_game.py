import numpy as np
import pytest

from agents import BfsAgent, IntroGreedyAgent, RandomAgent, TitleGreedyAgent
from game import GameState, play
from graph import Graph
from westleskovec import play_algorithm1


class FixedInformation:
    """Başlık ve giriş puanları elle verilen bilgi kaynağı: puan[düğüm]."""

    def __init__(self, title: list[float], intro: list[float]):
        self.title = np.array(title)
        self.intro = np.array(intro)

    def title_scores(self, candidates, target, current=-1, step=0):
        return self.title[candidates]

    def intro_scores(self, candidates, target, current=-1, step=0):
        return self.intro[candidates]


class PeekAllPickLast:
    """Bütün adaylara iki kez göz atıp sonuncuya tıklar (göz atma sayımını sınamak için)."""

    name = "peek-all"
    sees_all_links = False

    def act(self, state: GameState, peek) -> int:
        for _ in range(2):
            for i in range(len(state.candidates)):
                peek(i)
        return len(state.candidates) - 1


def rng():
    return np.random.default_rng(0)


@pytest.fixture
def fork():
    """0'dan iki yol: 0 -> 1 -> 3 (çıkmaz) ve 0 -> 2 -> 4 -> 5 (hedef)."""
    edges = [(0, 1), (0, 2), (1, 3), (2, 4), (4, 5)]
    return Graph.from_edges(6, [s for s, _ in edges], [t for _, t in edges])


# Başlık 1'i, giriş 2'yi önerir
MISLEADING_TITLES = FixedInformation(title=[0, 0.9, 0.1, 0, 0, 0], intro=[0, 0.1, 0.8, 0, 0, 0])


def test_title_greedy_never_peeks_and_dies_in_dead_end(fork):
    result = play(fork, MISLEADING_TITLES, TitleGreedyAgent(), 0, 5, max_clicks=10, rng=rng())
    # Geri dönüş eylemi yok: 3 çıkmazında oyun biter
    assert not result.reached and result.path == [0, 1, 3] and result.peeks == 0


def test_intro_greedy_peeks_every_candidate(fork):
    result = play(fork, MISLEADING_TITLES, IntroGreedyAgent(), 0, 5, max_clicks=10, rng=rng())
    assert result.reached and result.path == [0, 2, 4, 5]
    # 0'da iki adaya göz attı; 2 ve 4'te tek link var ama yine de bakar; 4'te hedef görünür, bakılmaz
    assert result.peeks == 2 + 1
    assert result.cost(0.5) == pytest.approx(3 + 0.5 * 3)


def test_target_link_is_clicked_without_peeking():
    graph = Graph.from_edges(3, [0, 0], [1, 2])
    info = FixedInformation(title=[0, 1, 0], intro=[0, 1, 0])
    result = play(graph, info, IntroGreedyAgent(), 0, 2, max_clicks=10, rng=rng())
    assert result.path == [0, 2] and result.peeks == 0


def test_candidates_are_limited_to_best_titles():
    # 0'ın 1..5'e linki var; yalnızca başlık puanı en yüksek 2 aday görülür
    graph = Graph.from_edges(7, [0, 0, 0, 0, 0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 6, 6, 6, 6])
    info = FixedInformation(title=[0, 0.1, 0.5, 0.4, 0.2, 0.3, 0], intro=[0] * 7)
    result = play(graph, info, PeekAllPickLast(), 0, 6, max_clicks=10, rng=rng(), n_candidates=2)
    assert result.path == [0, 3, 6]  # adaylar [2, 3]; sonuncusu 3
    assert result.peeks == 2  # ikinci kez bakmak sayılmaz


def test_visited_pages_are_not_candidates():
    # 0 <-> 1 döngüsü; başlık puanı 1'den 0'a dönmeyi önerse de 0 ziyaret edildi
    graph = Graph.from_edges(4, [0, 1, 1, 2], [1, 0, 2, 3])
    info = FixedInformation(title=[1, 0.5, 0.1, 0], intro=[0] * 4)
    result = play(graph, info, TitleGreedyAgent(), 0, 3, max_clicks=10, rng=rng())
    assert result.reached and result.path == [0, 1, 2, 3]


def test_click_limit():
    n = 10
    graph = Graph.from_edges(n, list(range(n - 1)), list(range(1, n)))  # 0 -> 1 -> ... -> 9
    info = FixedInformation(title=[0] * n, intro=[0] * n)
    result = play(graph, info, TitleGreedyAgent(), 0, n - 1, max_clicks=4, rng=rng())
    assert not result.reached and result.clicks == 4


def test_random_agent_stays_within_candidates():
    # Hedef 5 sayfada görünmüyor; tek tıklamalık oyunda seçilen sayfa en iyi 2 adaydan biri olmalı
    graph = Graph.from_edges(6, [0, 0, 0, 0], [1, 2, 3, 4])
    info = FixedInformation(title=[0, 0.4, 0.3, 0.2, 0.1, 0], intro=[0] * 6)
    for seed in range(20):
        result = play(graph, info, RandomAgent(), 0, 5, max_clicks=1, rng=np.random.default_rng(seed),
                      n_candidates=2)
        assert result.path[1] in (1, 2)


def test_bfs_agent_ignores_candidate_limit(fork):
    info = FixedInformation(title=[0, 1, 0.1, 0, 0, 0], intro=[0] * 6)
    result = play(fork, info, BfsAgent(fork), 0, 5, max_clicks=10, rng=rng(), n_candidates=1)
    assert result.path == [0, 2, 4, 5] and result.peeks == 0


def lowest_id(candidates, target, rng):
    return -candidates.astype(float)


def test_algorithm1_does_not_count_the_back_click(maze):
    # Makaledeki yığın tabanlı sayım: 3 çıkmazından sonra yığından doğrudan 2 çıkar
    result = play_algorithm1(maze, lowest_id, 0, 5, rng=rng())
    assert result.reached and result.path == [0, 1, 3, 2, 4, 5]


def test_algorithm1_counts_popping_a_visited_node():
    # 1'in tek komşusu daha önce ziyaret edilmiş 0; yığından çıkarken yine bir adım sayılır
    graph = Graph.from_edges(4, [0, 0, 1, 3], [1, 3, 0, 2])
    result = play_algorithm1(graph, lowest_id, 0, 2, rng=rng())
    assert result.path == [0, 1, 0, 3, 2]


def test_algorithm1_give_up():
    graph = Graph.from_edges(3, [0, 1], [1, 2])
    result = play_algorithm1(graph, lowest_id, 0, 2, rng=rng(), give_up_prob=1.0)
    assert result.gave_up and not result.reached
