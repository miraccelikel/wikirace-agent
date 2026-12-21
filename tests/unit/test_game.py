import numpy as np
import pytest

from agents import BfsAgent, IntroGreedyAgent, RandomAgent, TitleGreedyAgent
from game import GameState, play
from graph import Graph
from westleskovec import play_algorithm1


class FixedInformation:
    """Information source with hand-set title and intro scores: score[node]."""

    def __init__(self, title: list[float], intro: list[float]):
        self.title = np.array(title)
        self.intro = np.array(intro)

    def title_scores(self, candidates, target, current=-1, step=0):
        return self.title[candidates]

    def intro_scores(self, candidates, target, current=-1, step=0):
        return self.intro[candidates]


class PeekAllPickLast:
    """Peeks at every candidate twice and clicks the last one (to test peek counting)."""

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
    """Two paths from 0: 0 -> 1 -> 3 (dead end) and 0 -> 2 -> 4 -> 5 (target)."""
    edges = [(0, 1), (0, 2), (1, 3), (2, 4), (4, 5)]
    return Graph.from_edges(6, [s for s, _ in edges], [t for _, t in edges])


# The title suggests 1, the intro suggests 2
MISLEADING_TITLES = FixedInformation(title=[0, 0.9, 0.1, 0, 0, 0], intro=[0, 0.1, 0.8, 0, 0, 0])


def test_title_greedy_never_peeks_and_dies_in_dead_end(fork):
    result = play(fork, MISLEADING_TITLES, TitleGreedyAgent(), 0, 5, max_clicks=10, rng=rng())
    # No back action: the game ends at dead end 3
    assert not result.reached and result.path == [0, 1, 3] and result.peeks == 0


def test_intro_greedy_peeks_every_candidate(fork):
    result = play(fork, MISLEADING_TITLES, IntroGreedyAgent(), 0, 5, max_clicks=10, rng=rng())
    assert result.reached and result.path == [0, 2, 4, 5]
    # Two peeks at 0; 2 and 4 have a single link but it still peeks; at 4 the target is visible, no peek
    assert result.peeks == 2 + 1
    assert result.cost(0.5) == pytest.approx(3 + 0.5 * 3)


def test_target_link_is_clicked_without_peeking():
    graph = Graph.from_edges(3, [0, 0], [1, 2])
    info = FixedInformation(title=[0, 1, 0], intro=[0, 1, 0])
    result = play(graph, info, IntroGreedyAgent(), 0, 2, max_clicks=10, rng=rng())
    assert result.path == [0, 2] and result.peeks == 0


def test_candidates_are_limited_to_best_titles():
    # 0 links to 1..5; only the 2 candidates with the highest title scores are seen
    graph = Graph.from_edges(7, [0, 0, 0, 0, 0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 6, 6, 6, 6])
    info = FixedInformation(title=[0, 0.1, 0.5, 0.4, 0.2, 0.3, 0], intro=[0] * 7)
    result = play(graph, info, PeekAllPickLast(), 0, 6, max_clicks=10, rng=rng(), n_candidates=2)
    assert result.path == [0, 3, 6]  # candidates [2, 3]; the last one is 3
    assert result.peeks == 2  # a second peek is not counted


def test_visited_pages_are_not_candidates():
    # 0 <-> 1 cycle; the title score at 1 suggests going back to 0, but 0 was visited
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
    # Target 5 is not on the page; in a one-click game the chosen page must be one of the top 2 candidates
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
    # Stack-based counting from the paper: after dead end 3, 2 is popped directly from the stack
    result = play_algorithm1(maze, lowest_id, 0, 5, rng=rng())
    assert result.reached and result.path == [0, 1, 3, 2, 4, 5]


def test_algorithm1_counts_popping_a_visited_node():
    # The only neighbour of 1 is the already visited 0; popping it still counts as a step
    graph = Graph.from_edges(4, [0, 0, 1, 3], [1, 3, 0, 2])
    result = play_algorithm1(graph, lowest_id, 0, 2, rng=rng())
    assert result.path == [0, 1, 0, 3, 2]


def test_algorithm1_give_up():
    graph = Graph.from_edges(3, [0, 1], [1, 2])
    result = play_algorithm1(graph, lowest_id, 0, 2, rng=rng(), give_up_prob=1.0)
    assert result.gave_up and not result.reached


def test_oracle_clicks_like_intro_greedy_and_pays_only_when_it_disagrees(fork):
    from agents import OracleAgent

    intro = play(fork, MISLEADING_TITLES, IntroGreedyAgent(), 0, 5, max_clicks=10, rng=rng())
    oracle = play(fork, MISLEADING_TITLES, OracleAgent(MISLEADING_TITLES), 0, 5, max_clicks=10, rng=rng())
    assert oracle.path == intro.path == [0, 2, 4, 5]
    # Only at 0 does the intro choice (2) differ from the title ranking's first candidate (1)
    assert oracle.peeks == 1 and intro.peeks == 3


def test_oracle_never_peeks_when_titles_and_intros_agree(fork):
    from agents import OracleAgent

    agreeing = FixedInformation(title=[0, 0.1, 0.9, 0, 0, 0], intro=[0, 0.1, 0.8, 0, 0, 0])
    result = play(fork, agreeing, OracleAgent(agreeing), 0, 5, max_clicks=10, rng=rng())
    assert result.reached and result.path == [0, 2, 4, 5] and result.peeks == 0


def test_oracle_needs_an_information_source(fork):
    from agents import make_agent

    with pytest.raises(ValueError):
        make_agent("oracle", fork)
