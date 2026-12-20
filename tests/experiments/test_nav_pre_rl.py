"""The fixed a0/a1 policies, the threshold rule and the threshold choice before an RL experiment (nav_pre_rl)."""
import numpy as np
import pytest

from conftest import random_graph
from nav_game import first_candidate, play
from nav_pre_rl import DECISION_COLUMNS, Recorder, SwitchPolicy, candidate_thresholds, choose_threshold, columns


class Table:
    """title_scores from a fixed per-node table (the same for every target)."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def title_scores(self, candidates, target, current=-1, step=0):
        return self.values[np.asarray(candidates)]


class State:
    def __init__(self, candidates, current=0, target=99, clicks=0):
        self.candidates, self.current, self.target, self.clicks = np.asarray(candidates), current, target, clicks


def test_actions_ties_and_the_threshold_on_the_estimate():
    bilge = Table([0, 0.2, 0.9, 0.9, 0.1])  # nodes 2 and 3 tie: the earlier candidate wins
    phase4 = Table([0, -1.5, -3.0, -1.0, -2.0])  # score = -predicted remaining distance
    state = State([1, 3, 2, 4])
    assert SwitchPolicy(bilge, phase4, "a0")(state) == 0
    a1 = SwitchPolicy(bilge, phase4, "a1")
    assert a1(state) == 1 and a1.last == (1, 1.5, False, 1)  # estimate of the a0 candidate (node 1) = 1.5
    assert SwitchPolicy(bilge, phase4, "threshold", tau=1.5)(state) == 1  # equal to tau: a1
    assert SwitchPolicy(bilge, phase4, "threshold", tau=1.49)(state) == 0
    agree = SwitchPolicy(bilge, phase4, "a1")
    assert agree(State([2, 1])) == 0 and agree.last[2]  # a1 is the first candidate: an agreement, one click
    with pytest.raises(ValueError):
        SwitchPolicy(bilge, phase4, "threshold")


def test_random_control_is_reproducible_per_game_and_only_switches_at_disagreements():
    bilge, phase4 = Table([0, 0.1, 0.9]), Table([0, -1.0, -1.0])
    runs = []
    for _ in range(2):
        policy = SwitchPolicy(bilge, phase4, "random", p=0.5, seed=1)
        policy.start_game(7)
        runs.append([policy(State([1, 2])) for _ in range(50)])
    assert runs[0] == runs[1] and 0 < sum(runs[0]) < 50
    policy = SwitchPolicy(bilge, phase4, "random", p=1.0, seed=0)
    policy.start_game(0)
    assert policy(State([2, 1])) == 0  # agreement: no switch whatever p


def test_a0_policy_plays_the_greedy_game_and_records_true_distances():
    graph = random_graph(120, 900, seed=5)
    rng = np.random.default_rng(0)
    ranking = Table(rng.random(graph.n_nodes))
    bilge, phase4 = Table(rng.random(graph.n_nodes)), Table(-3 * rng.random(graph.n_nodes))
    core = graph.largest_scc()
    for mode in ("a0", "a1"):
        recorder = Recorder(SwitchPolicy(bilge, phase4, mode), graph)
        for g in range(15):
            s, t = (int(x) for x in np.random.default_rng(g).choice(core, 2, replace=False))
            recorder.start_game(g)
            r = play(graph, ranking, recorder, s, t, "g1", 60, 10)
            if mode == "a0":
                plain = play(graph, ranking, first_candidate, s, t, "g1", 60, 10)
                assert (r.path, r.clicks, r.reached, r.deviations) == (plain.path, plain.clicks, plain.reached, 0)
        col = columns(np.array(recorder.rows))
        assert set(col) == set(DECISION_COLUMNS)
        assert np.array_equal(col["d_chosen"], np.where(col["action"] == 0, col["d_a0"], col["d_a1"]))
        assert ((col["agree"] == 1) == (col["a1_index"] == 0)).all()
        assert (col["good_in_pool"] <= col["n_candidates"]).all()


def test_threshold_candidates_and_the_choice_rule():
    rows = np.zeros((6, len(DECISION_COLUMNS)))
    col = {c: i for i, c in enumerate(DECISION_COLUMNS)}
    rows[:, col["agree"]] = [1, 0, 0, 0, 0, 1]
    rows[:, col["estimate"]] = [9, 1, 1, 1, 1, 9]
    assert candidate_thresholds(rows) == [1.0]  # equal percentiles merge; agreements are ignored
    rows[:, col["agree"]] = 1
    assert candidate_thresholds(rows) == []
    a0 = {"spl": 0.40, "success": 0.80}
    rows_ = [{"tau": 1.0, "spl": 0.43, "success": 0.77, "switches": 10},  # loses 3 points: not eligible
             {"tau": 2.0, "spl": 0.42, "success": 0.785, "switches": 30},
             {"tau": 1.5, "spl": 0.42, "success": 0.79, "switches": 20}]
    assert choose_threshold(rows_, a0)["tau"] == 1.5  # equal SPL: fewer switches
    rows_[2]["switches"] = 30
    assert choose_threshold(rows_, a0)["tau"] == 1.5  # equal switches too: smaller tau
    assert choose_threshold(rows_[:1], a0) is None
