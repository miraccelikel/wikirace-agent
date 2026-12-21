import numpy as np

from nav_route_audit import choice_error, matched_actions, shuffled
from nav_route_limits import proposal_costs, route_limit
from nav_route_report import conditional, eligible, gap_cut, risk, split_gain


def test_errors_separate_pool_from_proposals_and_policy():
    assert choice_error(False, False, False, 0) == 1
    assert choice_error(True, False, False, 0) == 2
    assert choice_error(True, True, False, 1) == 3
    assert choice_error(True, False, True, 1) == 0
    assert choice_error(True, True, True, 0) == 0


def test_nested_sets_use_no_duplicate_backfill():
    cost = proposal_costs(50, 4, 8)
    assert list(cost[:10]) == [2, 3, 10, 10, 2, 10, 10, 10, 4, 10]
    assert list(cost[[10, 19, 20, 49]]) == [20, 20, 50, 50]
    assert list(proposal_costs(4, 0, 0)) == [2, 3, 10, 10]
    assert list(proposal_costs(1, 0, 0)) == [2]


def test_alternative_shortest_prefix_can_enable_a_cheaper_suffix():
    def proposals(path, target):
        assert target == 5
        if path == (0,):
            return np.array([1, 2]), np.array([2, 3])
        if path[-1] in (1, 2):
            return np.array([3]), np.array([2])
        return np.array([4]), np.array([10 if 1 in path else 2])

    assert route_limit(0, 5, np.array([4, 3, 3, 2, 1, 0]), proposals) == 3


def test_route_limit_ignores_nonprogress_and_handles_direct_clicks():
    def proposals(path, target):
        return np.array([1]), np.array([2])

    distances = np.array([2, 2, 1, 0])
    assert route_limit(0, 3, distances, proposals) == 100
    assert route_limit(2, 3, distances, proposals) == 2


def test_shuffling_preserves_action_margins_in_each_full_bank():
    x = np.array([0, 1, 1, 0, 1])
    out = shuffled(x, 12, np.random.default_rng(1))
    assert out.shape == (12,)
    assert out[:5].sum() == out[5:10].sum() == 3


def test_control_only_shuffles_within_stage():
    first = np.array([True, False] * 7)
    actions = np.arange(14) % 3 == 1
    _, permuted = matched_actions(actions, first, 0)
    for mask in (first, ~first):
        assert np.array_equal(np.sort(actions[mask]), np.sort(permuted[mask]))


def test_gap_rule_cannot_predict_different_actions_for_identical_gaps():
    assert gap_cut(np.array([0.1, 0.1, 0.1, 0.6]), np.array([1, 0, 0, 0])) < 0
    assert gap_cut(np.array([0.5, 0.1, 0.1, 0.6]), np.array([0, 1, 1, 0])) == 0.1


def test_split_uses_all_games_including_joint_failures():
    gain = split_gain(np.array([0.25, 0.5, -0.25, 0]), np.array([True, False, False, False]))
    assert gain == dict(overall=0.125, common=0.0625, exclusive=0.0625, share=0.5)


def test_conditional_accuracy_counts_only_unique_choices_on_the_same_states():
    r = dict(agree=np.array([1, 0, 0, 0, 0, 0]), a0_ok=np.array([1, 1, 0, 1, 0, 0]),
             a1_ok=np.array([1, 1, 0, 0, 1, 1]), action=np.array([0, 1, 1, 0, 1, 0]),
             game=np.array([0, 1, 2, 2, 2, 3]), seed=np.zeros(6))
    assert np.flatnonzero(eligible(r)).tolist() == [3, 4, 5]
    row = conditional(r, np.ones(6, dtype=bool))
    assert row["decisions"] == 3
    assert row["n4"] == 1 / 3
    assert row["bilge"] == row["ppo"] == 2 / 3
    assert row["ppo_game"] == 0.5
    assert conditional(r, np.zeros(6, dtype=bool)) == {"decisions": 0}


def test_risk_includes_agreements_but_never_post_error_states():
    r = dict(on_path=np.array([1, 1, 0, 0, 1]), first_error=np.array([1, 0, 0, 0, 2]))
    row = risk(r, np.ones(5, dtype=bool))
    assert row["by_type"] == [1, 1, 0]
    assert row["exposed"] == 3
    assert row["rate"] == 2 / 3


def test_route_limit_matches_exhaustive_small_graphs():
    rng = np.random.default_rng(501)
    distances = np.array([4, 3, 3, 2, 2, 1, 1, 0])
    for _ in range(30):
        table = {}

        def options(path, target, table=table):
            if path not in table:
                candidates = np.flatnonzero(distances == distances[path[-1]] - 1)
                costs = rng.choice([2, 3, 4, 10, 20, 50, 100], len(candidates))
                table[path] = candidates, costs
            return table[path]

        def exhaustive(path, options=options, distances=distances):
            if distances[path[-1]] == 1:
                return 2
            links, costs = options(path, 7)
            return min(max(cost, exhaustive((*path, link))) for link, cost in zip(links, costs, strict=True))

        assert route_limit(0, 7, distances, options) == exhaustive((0,))
