"""Navigation research infrastructure: game variants (nav_game), per-game metrics (nav_metrics), stratified pairs
(nav_pairs), the sample-size simulation (nav_power) and the separate decision counts of peek_metrics.

None of these needs the rl or embeddings extras."""
import numpy as np
import pytest

from conftest import random_graph
from graph import Graph
from nav_game import BACK, DistanceOracle, backtrack_rule, first_candidate, play
from nav_metrics import NavRecords, common_won, spl, stratum, stratum_effects, summary, target_bootstrap, task_id
from nav_pairs import check_disjoint, duplicate_count, fingerprint, overlap, stratified_draw
from nav_power import components, simulate_power
from pairs import Pairs
from peek_metrics import GameMetrics, classify_decision, decision_summary, paired_breakdown


class NodeScores:
    """A ranking with a fixed score per node (higher is better)."""

    def __init__(self, scores: dict[int, float]):
        self.scores = scores

    def title_scores(self, candidates, target, current=-1, step=0):
        return np.array([self.scores.get(int(v), 0.0) for v in candidates])


def graph_of(n: int, edges: list[tuple[int, int]]) -> Graph:
    return Graph.from_edges(n, [s for s, _ in edges], [t for _, t in edges])


@pytest.fixture
def trap():
    """0 -> 1 -> 3 (dead end), 0 -> 2 -> 4 -> 5 (target); the ranking prefers the trap (1 before 2)."""
    graph = graph_of(6, [(0, 1), (0, 2), (1, 3), (2, 4), (4, 5)])
    return graph, NodeScores({1: 2.0, 2: 1.0, 3: 1.0, 4: 1.0})


# --- nav_game -------------------------------------------------------------------------------------------------
def test_g1_ends_in_the_dead_end(trap):
    graph, ranking = trap
    r = play(graph, ranking, first_candidate, 0, 5, "g1")
    assert (r.reached, r.reason, r.clicks, r.path, r.backs) == (False, "dead_end", 2, [0, 1, 3], 0)


def test_g2a_backs_out_of_dead_ends_and_counts_every_move(trap):
    graph, ranking = trap
    r = play(graph, ranking, first_candidate, 0, 5, "g2a")
    # Two forced back moves (3 -> 1, then 1 -> 0 since 3 is visited), then forward; 5 is clicked automatically
    assert r.path == [0, 1, 3, 1, 0, 2, 4, 5]
    assert (r.reached, r.reason, r.clicks, r.backs, r.forced_backs) == (True, "reached", 7, 2, 2)
    assert (r.decisions, r.deviations, r.max_depth) == (4, 0, 4)
    assert spl(np.array([r.reached]), np.array([3]), np.array([r.clicks]))[0] == pytest.approx(3 / 7)


def test_g2b_rule_goes_back_on_observed_scores_only():
    # At 1 the only candidate (3) looks far; the parent's untried link 2 looked close when 0 was scored
    graph = graph_of(6, [(0, 1), (0, 2), (1, 3), (3, 5), (2, 4), (4, 5)])
    ranking = NodeScores({1: -1.0, 2: -1.5, 3: -10.0, 4: -1.0})
    seen = []

    def rule(state):
        seen.append((state.current, state.can_back, state.parent_links.tolist()))
        return backtrack_rule()(state)

    r = play(graph, ranking, rule, 0, 5, "g2b")
    assert r.path == [0, 1, 0, 2, 4, 5]
    assert (r.backs, r.forced_backs, r.clicks, r.reached) == (1, 0, 5, True)
    assert seen[0] == (0, False, [])  # no back move at the start
    assert seen[1] == (1, True, [2])  # the parent's links still unvisited (1 is visited)
    # A larger margin keeps going forward: 1 -> 3 -> 5
    r = play(graph, ranking, backtrack_rule(margin=100.0), 0, 5, "g2b")
    assert r.path == [0, 1, 3, 5] and r.backs == 0


def test_back_moves_follow_each_other_and_never_reoffer_visited_pages():
    # 0 -> 1 -> 2 -> 3 (dead end); 0 -> 4 -> 5 (target)
    graph = graph_of(6, [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5)])
    offered = []

    def policy(state):
        offered.append(state.candidates.tolist())
        return 0

    r = play(graph, NodeScores({1: 1.0, 4: 0.0}), policy, 0, 5, "g2a")
    assert r.path == [0, 1, 2, 3, 2, 1, 0, 4, 5]
    assert r.backs == r.forced_backs == 3
    assert offered[-1] == [4]  # back at the start, only the unvisited link is offered


def test_the_target_is_clicked_before_any_back_move():
    graph = graph_of(4, [(0, 1), (1, 2), (1, 3)])
    r = play(graph, NodeScores({}), lambda state: BACK if state.can_back else 0, 0, 3, "g2b")
    assert r.path == [0, 1, 3] and r.reached and r.backs == 0 and r.decisions == 1


def test_budget_and_the_last_allowed_click():
    graph = graph_of(4, [(0, 1), (1, 2), (2, 3)])
    assert play(graph, NodeScores({}), first_candidate, 0, 3, "g1", max_clicks=3).reached
    r = play(graph, NodeScores({}), first_candidate, 0, 3, "g1", max_clicks=2)
    assert (r.reached, r.reason, r.clicks) == (False, "budget", 2)


def test_no_options_at_the_start():
    graph = graph_of(3, [(1, 2)])
    assert play(graph, NodeScores({}), first_candidate, 0, 2, "g1").reason == "no_options"
    # In G2 the search can also run out back at the start
    graph = graph_of(4, [(0, 1), (1, 2), (3, 0)])
    r = play(graph, NodeScores({}), first_candidate, 0, 3, "g2a")
    assert (r.reason, r.path, r.clicks) == ("no_options", [0, 1, 2, 1, 0], 4)


def test_invalid_back_moves_and_pairs_are_refused(trap):
    graph, ranking = trap
    with pytest.raises(ValueError):
        play(graph, ranking, lambda state: BACK, 0, 5, "g2a")
    with pytest.raises(ValueError):
        play(graph, ranking, lambda state: BACK, 0, 5, "g2b")  # depth 1 at the start
    with pytest.raises(ValueError):
        play(graph, ranking, first_candidate, 0, 0, "g1")
    with pytest.raises(ValueError):
        play(graph, ranking, first_candidate, 0, 5, "g3")


def test_oracles_bound_the_navigation():
    graph = random_graph(120, 600, seed=3)
    scc = graph.largest_scc()
    rng = np.random.default_rng(0)
    oracle = DistanceOracle(graph)
    for _ in range(30):
        start, target = (int(x) for x in rng.choice(scc, 2, replace=False))
        d = int(graph.distances_to(target)[start])
        full = play(graph, NodeScores({}), oracle, start, target, "g1", k=None)
        assert full.reached and full.clicks == d  # global BFS: a shortest path
        top = play(graph, NodeScores({}), oracle, start, target, "g2a", k=2)
        assert not top.reached or top.clicks >= d


# --- nav_metrics ----------------------------------------------------------------------------------------------
def test_spl_and_summary_denominators():
    reached = np.array([True, True, True, False])
    d = np.array([2, 2, 3, 4])
    clicks = np.array([2, 3, 9, 100])
    np.testing.assert_allclose(spl(reached, d, clicks), [1.0, 2 / 3, 1 / 3, 0.0])
    r = NavRecords(np.array(["a", "b", "c", "d"]), np.array([1, 1, 2, 2]), np.zeros(4, int), d, clicks, reached,
                   np.array(["reached"] * 3 + ["budget"]), np.zeros(4, int), np.zeros(4, int), np.ones(4, int),
                   np.ones(4, int), np.zeros(4, int), np.zeros(4))
    s = summary(r)
    assert s["success"] == 0.75 and s["optimal"] == 0.25 and s["near_optimal"] == 0.5  # over all games
    assert s["excess_mean"] == pytest.approx((0 + 1 + 6) / 3)  # over own won games
    assert s["ratio_median"] == pytest.approx(1.5)
    assert s["lost_budget"] == 0.25
    with pytest.raises(ValueError):
        spl(reached, np.array([0, 2, 3, 4]), clicks)


def test_common_won_clicks_keep_own_and_shared_games_apart():
    # Agent a wins games 0, 1, 2; agent b wins 1, 2, 3 (four games in all)
    a = common_won([True, True, True, False], [3, 5, 9, 0], [False, True, True, True], [0, 4, 6, 2])
    assert a["own_a"] == pytest.approx(17 / 3) and a["own_b"] == pytest.approx(4.0)
    assert a["both_won"] == 2
    assert a["conditional"] == pytest.approx(((5 - 4) + (9 - 6)) / 2)  # mean over games both won
    assert a["contribution"] == pytest.approx(((5 - 4) + (9 - 6)) / 4)  # divided by all games
    # The own-game means differ by 5/3, which is neither of the two
    assert a["own_a"] - a["own_b"] not in (a["conditional"], a["contribution"])
    # No game won by both: the conditional mean is undefined, the contribution 0
    none = common_won([True, False], [3, 0], [False, True], [0, 4])
    assert np.isnan(none["conditional"]) and none["contribution"] == 0.0 and none["both_won"] == 0
    # peek_metrics.paired_breakdown's clicks_both_won is the contribution
    zeros = np.zeros(4, dtype=np.int64)
    ma = GameMetrics(np.array([True, True, True, False]), np.array([3, 5, 9, 0]), zeros, *[zeros] * 6)
    mb = GameMetrics(np.array([False, True, True, True]), np.array([0, 4, 6, 2]), zeros, *[zeros] * 6)
    assert paired_breakdown(ma, mb, 0.0)["clicks_both_won"] == pytest.approx(a["contribution"])


def test_records_round_trip_and_anonymous_ids(tmp_path, trap):
    graph, ranking = trap
    results = [play(graph, ranking, first_candidate, 0, 5, mode) for mode in ("g1", "g2a")]
    r = NavRecords.from_results(results, np.array([3, 3]), seed=7)
    path = tmp_path / "games.npz"
    r.save(path)
    back = NavRecords.load(path)
    np.testing.assert_array_equal(back.clicks, [2, 7])
    assert back.reason.tolist() == ["dead_end", "reached"] and back.seed.tolist() == [7, 7]
    assert back.task[0] == task_id(0, 5) and len(back.task[0]) == 16
    with pytest.raises(ValueError):
        NavRecords.from_results(results, np.array([0, 3]))


def test_strata_effects_and_the_target_bootstrap():
    assert stratum(np.array([1, 2, 3, 4, 5, 9])).tolist() == ["1", "2", "3", "4", "5+", "5+"]
    d = np.array([2, 3, 4, 5, 2, 3, 4, 6, 1])
    diff = np.array([0.0, 0.0, 0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 9.0])  # the d = 1 game is not in the main strata
    e = stratum_effects(diff, d)
    assert e["overall"] == pytest.approx(0.1) and e["far"] == pytest.approx(0.2)
    assert e["interaction"] == pytest.approx(0.2)
    targets = np.array([1, 1, 1, 1, 2, 2, 2, 2, 3])
    boot = target_bootstrap(diff, d, targets, n_boot=200)
    assert boot["overall"][0] == pytest.approx(0.1)
    assert boot["overall"][1] == pytest.approx(0.1) and boot["overall"][2] == pytest.approx(0.1)  # same per target


# --- peek_metrics: the two comparisons of a click ------------------------------------------------------------
def test_a_click_can_be_farther_than_the_first_candidate_and_level_with_the_page():
    # Current page 3 clicks from the target, first candidate 2, clicked candidate 3
    for peeked in (False, True):
        c = classify_decision(3.0, 2.0, 3.0, chosen_index=4, peeked=peeked)
        assert (c["changed"], c["helped"], c["hurt"]) == (1, 0, 1)  # farther than the first candidate
        assert (c["closer"], c["farther"]) == (0, 0)  # level with the current page
        assert (c["changed_peeked"], c["hurt_peeked"]) == ((1, 1) if peeked else (0, 0))
    first = classify_decision(3.0, 2.0, 2.0, chosen_index=0, peeked=True)
    assert (first["changed"], first["hurt"], first["closer"]) == (0, 0, 1)
    tie = classify_decision(3.0, 2.0, 2.0, chosen_index=1, peeked=False)
    assert (tie["changed"], tie["helped"], tie["hurt"], tie["closer"]) == (1, 0, 0, 1)
    lost = classify_decision(3.0, 2.0, np.inf, chosen_index=2, peeked=False)
    assert (lost["hurt"], lost["farther"]) == (1, 1)


def test_decision_summary_splits_peek_pages_from_other_pages():
    one = np.array([1])
    m = GameMetrics(np.array([True]), np.array([5]), np.array([3]), decisions=np.array([5]),
                    peek_pages=np.array([2]), changed=np.array([3]), helped=one, hurt=np.array([2]),
                    wasted_peeks=np.array([0]), changed_peeked=np.array([2]), helped_peeked=one,
                    hurt_peeked=one, closer=np.array([4]), farther=one)
    s = decision_summary(m)
    assert (s["changed_unpeeked"], s["helped_unpeeked"], s["hurt_unpeeked"]) == (1, 0, 1)
    assert s["changed_share_peek_pages"] == 1.0 and s["changed_share_other_pages"] == pytest.approx(1 / 3)
    assert s["closer_share"] == pytest.approx(0.8)
    zeros = np.zeros(1, dtype=np.int64)
    with pytest.raises(ValueError):
        decision_summary(GameMetrics(np.array([True]), *[zeros] * 8))


def test_peek_env_records_the_separate_counts():
    pytest.importorskip("gymnasium")  # the rl extra is not installed in CI
    from agents import ThresholdAgent
    from information import TfidfInformation
    from pairs import random_pairs
    from peek_env import PeekEnv
    from peek_metrics import agent_policy, play_measured
    from tfidf import TfidfModel

    graph = random_graph(200, 1600, seed=7)
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    info = TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)
    pairs = random_pairs(graph, 30, np.random.default_rng(0))
    env = PeekEnv(graph, info, 0.02, lambda rng: (int(pairs.starts[0]), int(pairs.targets[0])), max_clicks=100)
    for tau, peeks in ((0.0, False), (np.inf, True)):
        m = play_measured(env, agent_policy(env, ThresholdAgent(tau)), pairs.starts, pairs.targets)
        assert np.all(m.changed_peeked <= m.changed) and np.all(m.closer + m.farther <= m.decisions)
        assert np.all(m.helped_peeked + m.hurt_peeked <= m.changed_peeked)
        assert (m.changed_peeked.sum() > 0) == peeks
        s = decision_summary(m)
        assert s["changed"] == s["changed_peeked"] + s["changed_unpeeked"]


# --- nav_pairs ------------------------------------------------------------------------------------------------
@pytest.fixture
def ladder():
    """A ring with chords, so that every node has starts at distances 1 to 5+."""
    n = 60
    edges = [(i, (i + 1) % n) for i in range(n)] + [(i, (i + 7) % n) for i in range(0, n, 3)]
    return graph_of(n, edges)


def test_no_pair_repeats_within_a_draw(ladder):
    per = {"2": 2, "3": 2, "4": 2, "5+": 3}
    s = stratified_draw(ladder, np.arange(60), np.arange(60), 20, per, np.random.default_rng(0))
    counts = duplicate_count(s.pairs)
    assert counts["extra_records"] == 0 and counts["records"] == 20 * 9 and counts["targets"] == 20
    # Every target appears in every stratum (strata of a target are sampled together)
    for t in np.unique(s.pairs.targets).tolist():
        labels = s.strata[s.pairs.targets == t].tolist()
        assert sorted(labels) == sorted(sum(([k] * v for k, v in per.items()), []))
    assert np.all(stratum(s.pairs.distances) == s.strata)


def test_no_pair_repeats_across_later_draws(ladder):
    per = {"2": 1, "3": 1}
    first = stratified_draw(ladder, np.arange(60), np.arange(60), 30, per, np.random.default_rng(1))
    used = set(zip(first.pairs.starts.tolist(), first.pairs.targets.tolist(), strict=True))
    second = stratified_draw(ladder, np.arange(60), np.arange(60), 30, per, np.random.default_rng(1),
                             exclude_pairs=used)
    again = set(zip(second.pairs.starts.tolist(), second.pairs.targets.tolist(), strict=True))
    assert not used & again
    # Excluded targets are never drawn
    third = stratified_draw(ladder, np.arange(60), np.arange(60), 10, per, np.random.default_rng(2),
                            exclude_targets=set(range(30)))
    assert third.pairs.targets.min() >= 30


def test_the_draw_stops_with_an_error_when_the_pool_runs_out(ladder):
    with pytest.raises(ValueError, match="Not enough eligible targets"):
        stratified_draw(ladder, np.arange(60), np.arange(10), 11, {"2": 1}, np.random.default_rng(0))
    with pytest.raises(ValueError):
        stratified_draw(ladder, np.arange(5), np.arange(60), 5, {"2": 3}, np.random.default_rng(0))


def test_fingerprints_check_overlap_without_the_contents():
    a = Pairs(np.array([1, 2, 3]), np.array([10, 10, 11]), np.array([2, 2, 3]))
    b = Pairs(np.array([1, 5]), np.array([10, 12]), np.array([2, 2]))
    fa, fb = fingerprint(a), fingerprint(b)
    assert overlap(fa, fb) == {"pairs": 1, "targets": 1}
    assert "10" not in fa["targets"] and len(fa["pairs"]) == 3
    with pytest.raises(ValueError):
        check_disjoint(b, {"reserved": fa})
    c = Pairs(np.array([1]), np.array([13]), np.array([2]))
    assert check_disjoint(c, {"reserved": fa}) == {"reserved": {"pairs": 0, "targets": 0}}


# --- nav_power ------------------------------------------------------------------------------------------------
def synthetic_pilot(n_targets: int, target_sd: float, game_sd: float, m0: int, seed: int):
    rng = np.random.default_rng(seed)
    diff, d, targets = [], [], []
    for t in range(n_targets):
        u = rng.normal(0, target_sd)
        for dist in (2, 3, 4, 5):
            for _ in range(m0):
                diff.append(u + rng.normal(0, game_sd))
                d.append(dist)
                targets.append(t)
    return np.array(diff), np.array(d), np.array(targets)


def test_variance_components_and_power():
    vc = components(*synthetic_pilot(400, 0.1, 0.3, 2, seed=0))
    assert vc.within == pytest.approx(np.full(4, 0.09), rel=0.15)
    assert vc.between == pytest.approx(np.full(4, 0.01), abs=0.006)
    null = simulate_power(vc, np.zeros(4), 200, 1, n_sims=400)
    assert null["overall"] == 0.0  # a zero effect is never "detected" in a direction
    big = simulate_power(vc, np.full(4, 0.1), 200, 1, n_sims=400)
    small = simulate_power(vc, np.full(4, 0.02), 200, 1, n_sims=400)
    assert big["overall"] > 0.95 and small["overall"] < big["overall"]
    assert simulate_power(vc, np.full(4, 0.02), 800, 1, n_sims=400)["overall"] > small["overall"]


def test_more_games_per_target_do_not_replace_targets():
    # All variance between targets: extra games per cell leave the power unchanged
    vc = components(*synthetic_pilot(300, 0.2, 0.0, 2, seed=1))
    one = simulate_power(vc, np.full(4, 0.03), 100, 1, n_sims=400, seed=5)["overall"]
    many = simulate_power(vc, np.full(4, 0.03), 100, 8, n_sims=400, seed=5)["overall"]
    assert many == pytest.approx(one, abs=0.03)
    with pytest.raises(ValueError):
        components(np.zeros(4), np.array([2, 3, 4, 5]), np.zeros(4))


# --- nav_pilot (helpers only; the pilot itself needs the trained models) ---------------------------------------
def test_pilot_helpers(ladder):
    from nav_pilot import AGENTS, PROXIES, NoRanking, eligible_targets, make_policy

    counts = eligible_targets(ladder, np.arange(10), np.arange(60), 1)
    assert counts["targets"] == 10 and counts["all_main"] <= min(counts[f"stratum_{s}"] for s in ("2", "3", "4", "5+"))
    assert eligible_targets(ladder, np.arange(10), np.arange(60), 1000)["all_main"] == 0
    assert all(a in AGENTS and b in AGENTS for a, b in PROXIES.values())
    assert make_policy("greedy", ladder) is first_candidate
    assert isinstance(make_policy("oracle", ladder), DistanceOracle)
    with pytest.raises(ValueError):
        make_policy("rl", ladder)
    r = play(ladder, NoRanking(), make_policy("oracle", ladder), 0, 30, "g1", k=None)
    assert r.reached and r.clicks == int(ladder.distances_to(30)[0])


def test_pilot_halves_match_the_rl_evaluation_halves():
    pytest.importorskip("gymnasium")  # rl_evaluation needs the rl extra
    from nav_pilot import validation_halves
    from rl_evaluation import validation_halves as rl_halves

    splits = {"validation": np.arange(100, 140)}
    for mine, theirs in zip(validation_halves(splits, 0), rl_halves(splits, 0), strict=True):
        np.testing.assert_array_equal(mine, theirs)


def test_g1_greedy_plays_the_games_of_game_py():
    from agents import TitleGreedyAgent
    from game import play as play_game
    from information import TfidfInformation
    from pairs import random_pairs
    from tfidf import TfidfModel

    graph = random_graph(200, 900, seed=11)
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, intro_vectors = TfidfModel.fit_transform(intros)
    info = TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), intro_vectors)
    for start, target, _d in random_pairs(graph, 40, np.random.default_rng(2)):
        old = play_game(graph, info, TitleGreedyAgent(), start, target, 30, np.random.default_rng(0))
        new = play(graph, info, first_candidate, start, target, "g1", max_clicks=30)
        assert (new.path, new.reached, new.clicks) == (old.path, old.reached, old.clicks)


def test_the_three_sets_are_disjoint_and_avoid_earlier_pairs_and_pilot_targets(ladder):
    from nav_sets import draw_sets

    splits = {"train": np.arange(0, 20), "validation": np.arange(20, 44), "test": np.arange(44, 60)}
    earlier = [Pairs(np.array([0, 1]), np.array([50, 51]), np.array([3, 3]))]
    sets = draw_sets(ladder, splits, earlier, pilot_targets={20, 21}, n_targets=5)
    seen = {(0, 50), (1, 51)}
    for drawn in sets.values():
        pairs = set(zip(drawn.pairs.starts.tolist(), drawn.pairs.targets.tolist(), strict=True))
        assert not pairs & seen and len(pairs) == 20
        seen |= pairs
        targets = set(drawn.pairs.targets.tolist())
        assert not targets & {20, 21} and not targets & set(range(20))
    assert set(sets["test"].pairs.targets.tolist()) <= set(range(44, 60))
    assert not set(sets["selection"].pairs.targets.tolist()) & set(sets["confirmation"].pairs.targets.tolist())


# --- nav_rankers (N1, N2) --------------------------------------------------------------------------------------
def toy_examples(n_states: int, seed: int):
    """States with 6 candidates; feature 0 is a noisy signal of the distance."""
    from nav_rankers import TitleExamples

    rng = np.random.default_rng(seed)
    current = rng.integers(2, 5, n_states).astype(np.float32)
    distance = (current[:, None] + rng.integers(-1, 2, (n_states, 6))).astype(np.float32).ravel()
    signal = -distance + rng.normal(0, 0.3, distance.size)
    names = ["tfidf_title_sim", "tfidf_page_sim", "log_degree", "step"]
    features = np.column_stack([signal, rng.normal(size=distance.size), rng.normal(size=distance.size),
                                np.zeros(distance.size)]).astype(np.float32)
    return TitleExamples(features, names, distance, np.repeat(np.arange(n_states), 6).astype(np.int32), current)


def test_ranker_labels_metrics_and_both_objectives_learn_the_signal():
    from nav_rankers import REPRESENTATIONS, offline_metrics, scores_from, title_columns, train_model

    assert title_columns(("tfidf", "bilge")) == ["tfidf_title_sim", "bilge_title_sim", "tfidf_page_sim",
                                                 "bilge_page_sim", "log_degree", "step"]
    assert REPRESENTATIONS["D"] == ("tfidf", "bilge") and "bilge" in REPRESENTATIONS["C"]
    train, valid = toy_examples(400, 0), toy_examples(200, 1)
    rel = train.relevance()
    current = train.current_distance[train.state]
    assert np.all(rel[train.distance == current - 1] == 2) and np.all(rel[train.distance > current] == 0)
    for objective in ("regression", "lambdarank"):
        model = train_model(train, valid, ("tfidf",), objective, seed=0)
        scores = scores_from(model, valid.columns(("tfidf",)), objective)
        m = offline_metrics(valid, scores)
        assert m["recall_at_1_given_good"] > 0.8  # the noisy signal is learned, higher score = closer
        assert m["recall_at_50"] == m["states_with_good_link"]
        assert m["recall_at_1"] <= m["recall_at_5"] <= m["recall_at_10"]


def test_target_cells_and_joint_power():
    from nav_power import joint_power, target_cells

    rng = np.random.default_rng(0)
    n_targets = 60
    targets = np.repeat(np.arange(n_targets), 8)
    d = np.tile(np.repeat([2, 3, 4, 5], 2), n_targets)
    spl_diff = rng.normal(0, 0.3, len(d)) + np.repeat(rng.normal(0, 0.2, n_targets), 8)
    success_diff = rng.choice([-1.0, 0.0, 1.0], len(d), p=[0.1, 0.8, 0.1])
    diffs = np.column_stack([spl_diff, success_diff])
    one, two = target_cells(diffs, d, targets, 1), target_cells(diffs, d, targets, 2)
    assert one.shape == (n_targets * 16, 4, 2) and two.shape == (n_targets, 4, 2)
    assert np.allclose(one.reshape(n_targets, 16, 4, 2).mean(axis=1), two)  # every pick equally often
    with pytest.raises(ValueError):
        target_cells(diffs[:-1], d[:-1], targets[:-1], 1)
    none = joint_power(one, np.zeros((4, 2)), 200, n_sims=400, seed=0)
    assert none["spl"] < 0.06 and none["joint"] <= none["spl"]  # no SPL effect: rarely significant
    big = joint_power(one, np.column_stack([np.full(4, 0.2), np.full(4, 0.05)]), 200, n_sims=400, seed=0)
    assert big["spl"] > 0.95 and big["success"] > 0.9 and big["joint"] <= min(big["spl"], big["success"])
    assert big["far_holm"] <= big["far"] and big["H_holm"] <= big["H"]
    boot = joint_power(one, np.column_stack([np.full(4, 0.2), np.zeros(4)]), 200, n_sims=40, seed=0,
                       method="bootstrap", n_boot=200)
    assert boot["spl"] > 0.9


def test_new_test_set_excludes_pairs_checks_eligibility_and_protects_sets(ladder, tmp_path):
    from nav_sets import draw_test_v2, eligible_after_exclusion, load_development_set

    test_targets = np.arange(44, 60)
    full = eligible_after_exclusion(ladder, test_targets, ladder.largest_scc(), set())
    # Exclude every start of one stratum for one eligible target: it must drop out of the eligible set
    victim = int(full[0])
    dist = ladder.distances_to(victim)
    banned = {(int(u), victim) for u in np.flatnonzero(dist == 2).tolist()}
    reduced = eligible_after_exclusion(ladder, test_targets, ladder.largest_scc(), banned)
    assert victim not in reduced.tolist() and len(reduced) == len(full) - 1
    old = {(int(u), 50) for u in np.flatnonzero(ladder.distances_to(50) == 3)[:3].tolist()}
    assert old
    drawn, check = draw_test_v2(ladder, test_targets, old | banned, seed=0, n_targets=4, min_eligible=4)
    pairs = set(zip(drawn.pairs.starts.tolist(), drawn.pairs.targets.tolist(), strict=True))
    assert len(pairs) == 16 and not pairs & (old | banned)
    assert set(drawn.pairs.targets.tolist()) <= set(test_targets.tolist())
    assert check["eligible"] == len(eligible_after_exclusion(ladder, test_targets, ladder.largest_scc(), old | banned))
    with pytest.raises(ValueError, match="nothing drawn"):
        draw_test_v2(ladder, test_targets, banned, seed=0, n_targets=4, min_eligible=len(reduced) + 1)
    # Protected sets cannot be loaded by development code
    for name in ("confirmation", "test", "sets_v1_test", "unknown"):
        with pytest.raises(PermissionError):
            load_development_set(name, root=tmp_path)
    (tmp_path / "sets_v1").mkdir()
    np.savez(tmp_path / "sets_v1" / "selection.npz", starts=np.array([1]), targets=np.array([2]),
             distances=np.array([2]), strata=np.array(["2"]))
    assert load_development_set("selection", root=tmp_path).targets.tolist() == [2]


def test_n4_reference_rule_includes_the_existing_model_and_breaks_ties_in_order():
    from nav_metrics import NavRecords
    from nav_rankers import PHASE4, candidate_order, select_reference, stratum_equal_spl

    order = candidate_order()
    assert len(order) == 9 and order[-1] == PHASE4 and order[0] == "A_regression"
    base = dict.fromkeys(order, 0.40)
    assert select_reference({**base, PHASE4: 0.41}) == PHASE4  # the existing model can win
    assert select_reference({**base, "C_lambdarank": 0.400001}) == "C_lambdarank"  # no tolerance band
    # Exact ties: fewer features first (A, 4 columns, before D and B), then regression, then the fixed order
    assert select_reference({"C_regression": 0.5, "A_lambdarank": 0.5, "D_regression": 0.5}) == "A_lambdarank"
    assert select_reference({"B_lambdarank": 0.5, "B_regression": 0.5}) == "B_regression"
    assert select_reference({PHASE4: 0.5, "B_regression": 0.5}) == "B_regression"  # same features and objective
    with pytest.raises(ValueError):
        select_reference({"E_regression": 0.5})
    # Stratum-equal SPL: each main stratum weighs 1/4 whatever its number of games
    d = np.array([2, 2, 2, 3, 4, 5])
    rec = NavRecords(task=np.array([f"t{i}" for i in range(6)]), target=np.arange(6), seed=np.zeros(6, int), d=d,
                     clicks=d.copy(), reached=np.array([True, True, True, False, True, True]),
                     reason=np.array(["reached"] * 6), backs=np.zeros(6, int), forced_backs=np.zeros(6, int),
                     max_depth=d.copy(), decisions=d.copy(), deviations=np.zeros(6, int), seconds=np.zeros(6))
    assert stratum_equal_spl(rec) == pytest.approx(0.75)


def test_evaluation_records_do_not_change_decisions_and_describe_the_full_ranking():
    from information import TfidfInformation
    from nav_rankers import DECISION_COLUMNS, START_COLUMNS, DecisionRecorder, ScoreRecorder
    from tfidf import TfidfModel

    graph = random_graph(150, 1200, seed=3)
    intros = [" ".join([f"w{u}"] + [f"w{v}" for v in graph.neighbors(u)]) for u in range(graph.n_nodes)]
    model, vectors = TfidfModel.fit_transform(intros)
    info = TfidfInformation(model.transform([f"w{u}" for u in range(graph.n_nodes)]), vectors)
    core = graph.largest_scc()
    pairs = [tuple(int(x) for x in np.random.default_rng(i).choice(core, 2, replace=False)) for i in range(25)]
    recorder = ScoreRecorder(info)
    policy = DecisionRecorder(first_candidate, recorder, graph, 10)
    for g, (s, t) in enumerate(pairs):
        policy.game = g
        recorded = play(graph, recorder, policy, s, t, "g1", 60, 10)
        plain = play(graph, info, first_candidate, s, t, "g1", 60, 10)
        assert (recorded.path, recorded.reached, recorded.clicks) == (plain.path, plain.reached, plain.clicks)
    rows = np.array(policy.rows)
    col = {c: rows[:, i] for i, c in enumerate(DECISION_COLUMNS)}
    starts = np.array(policy.start_rows)
    st = {c: starts[:, i] for i, c in enumerate(START_COLUMNS)}
    has = col["good_all"] > 0
    assert ((col["best_good_rank"] >= 0) == has).all()
    assert ((col["good_topk"] > 0) == (has & (col["best_good_rank"] < 10))).all()
    assert (col["best_good_ties"][has] >= 1).all()
    # every one-step-closer link of a start page is listed, and the best of them is the decision's best rank
    first_rows = col["step"] == 0
    for g in np.unique(col["game"][first_rows]).astype(int):
        mine = st["rank"][st["game"] == g]
        row = first_rows & (col["game"] == g)
        assert len(mine) == int(col["good_all"][row][0])
        if len(mine):
            assert mine.min() == col["best_good_rank"][row][0]
    with pytest.raises(RuntimeError):  # a record from another page is refused
        policy.recorder.last = (-5, 0, np.array([1]), np.array([0.0]))
        policy(type("S", (), {"target": 0, "current": 1, "clicks": 0, "candidates": np.array([2])})())


def test_reference_selection_refuses_incomplete_or_mismatched_games():
    from nav_rankers import check_records

    d = np.array([2, 3, 4, 5, 2, 3, 4, 5])
    pairs = Pairs(np.arange(8), np.arange(10, 18), d)

    def rec(order=None):
        idx = np.arange(8) if order is None else order
        return NavRecords(task=np.array([task_id(int(pairs.starts[i]), int(pairs.targets[i])) for i in idx]),
                          target=pairs.targets[idx], seed=np.zeros(len(idx), int), d=d[idx], clicks=d[idx].copy(),
                          reached=np.ones(len(idx), bool), reason=np.array(["reached"] * len(idx)),
                          backs=np.zeros(len(idx), int), forced_backs=np.zeros(len(idx), int), max_depth=d[idx],
                          decisions=d[idx], deviations=np.zeros(len(idx), int), seconds=np.zeros(len(idx)))

    check_records({"a": rec(), "b": rec()}, pairs, ["a", "b"])
    with pytest.raises(ValueError, match="missing"):
        check_records({"a": rec()}, pairs, ["a", "b"])
    with pytest.raises(ValueError, match="do not match"):
        check_records({"a": rec(), "b": rec(np.array([1, 0, 2, 3, 4, 5, 6, 7]))}, pairs, ["a", "b"])
    with pytest.raises(ValueError, match="do not match"):
        check_records({"a": rec(np.arange(7))}, pairs, ["a"])
    duplicated = Pairs(np.r_[pairs.starts[:7], pairs.starts[0]], np.r_[pairs.targets[:7], pairs.targets[0]], d)
    with pytest.raises(ValueError, match="duplicate"):
        check_records({"a": rec()}, duplicated, ["a"])
