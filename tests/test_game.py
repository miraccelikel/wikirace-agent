import numpy as np

from wikirace.game import GameState, play
from wikirace.graph import Graph
from wikirace.westleskovec import play_algorithm1


class LowestIdAgent:
    """Her zaman numarası en küçük adayı seçen, kuralları sınamak için ajan."""

    name = "lowest-id"

    def __init__(self, avoids_loops: bool = True):
        self.avoids_loops = avoids_loops

    def scores(self, state: GameState) -> np.ndarray:
        return -state.candidates.astype(float)


def rng():
    return np.random.default_rng(0)


def test_backtracking_counts_as_steps(maze):
    # 0 -> 1 -> 3 çıkmaz; 1'e geri, 1'in başka adayı yok; 0'a geri; sonra 2 -> 4 -> 5
    result = play(maze, LowestIdAgent(), 0, 5, max_steps=100, rng=rng())
    assert result.reached
    assert result.path == [0, 1, 3, 1, 0, 2, 4, 5]
    assert result.length == 7


def test_target_among_links_is_taken():
    # Ajan 1'i tercih eder ama hedef 2 doğrudan link
    graph = Graph.from_edges(3, [0, 0], [1, 2])
    result = play(graph, LowestIdAgent(), 0, 2, max_steps=10, rng=rng())
    assert result.path == [0, 2]


def test_memoryless_agent_loops_until_step_limit():
    # 0 <-> 1 döngüsü; hedefe 0 -> 3 -> 2 üzerinden gidilir
    graph = Graph.from_edges(4, [0, 1, 0, 3], [1, 0, 3, 2])
    result = play(graph, LowestIdAgent(avoids_loops=False), 0, 2, max_steps=10, rng=rng())
    assert not result.reached and result.length == 10
    assert result.path[:5] == [0, 1, 0, 1, 0]


def test_loop_avoiding_agent_escapes_the_same_loop():
    graph = Graph.from_edges(4, [0, 1, 0, 3], [1, 0, 3, 2])
    result = play(graph, LowestIdAgent(), 0, 2, max_steps=10, rng=rng())
    assert result.reached and result.path == [0, 1, 0, 3, 2]


def test_memoryless_agent_goes_back_from_dead_end(maze):
    result = play(maze, LowestIdAgent(avoids_loops=False), 1, 5, max_steps=6, rng=rng())
    assert result.path[:3] == [1, 3, 1]


def test_stuck_at_start_fails():
    graph = Graph.from_edges(2, [1], [0])
    result = play(graph, LowestIdAgent(), 0, 1, max_steps=10, rng=rng())
    assert not result.reached and result.length == 0


def test_give_up():
    graph = Graph.from_edges(2, [0], [1])
    result = play(graph, LowestIdAgent(), 0, 1, max_steps=10, rng=rng(), give_up_prob=1.0)
    assert result.gave_up and not result.reached


def test_algorithm1_does_not_count_the_back_click(maze):
    # Aynı oyun, makaledeki yığın tabanlı sayımla: 3 çıkmazından sonra yığından doğrudan 2 çıkar
    result = play_algorithm1(maze, LowestIdAgent(), 0, 5, rng=rng())
    assert result.reached and result.path == [0, 1, 3, 2, 4, 5]


def test_algorithm1_counts_popping_a_visited_node():
    # 1'in tek komşusu daha önce ziyaret edilmiş 0; yığından çıkarken yine bir adım sayılır
    graph = Graph.from_edges(4, [0, 0, 1, 3], [1, 3, 0, 2])
    result = play_algorithm1(graph, LowestIdAgent(), 0, 2, rng=rng())
    assert result.path == [0, 1, 0, 3, 2]
