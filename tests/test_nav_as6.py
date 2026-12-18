"""Session 18B (AS6): synthetic inputs only; no selection data, record, vector or model is read."""
import numpy as np
import pytest

import nav_as6 as a


def test_candidates_drop_the_visited_prefix_only():
    pytest.importorskip("lightgbm")
    import nav_h7_h8 as h14
    from graph import Graph

    g = Graph(np.array([0, 4, 4, 4, 4, 4]), np.array([1, 2, 3, 4]))
    assert h14.candidate_rows(g, (2, 0))[0].tolist() == [1, 3, 4]  # 2 was visited; 1, 3, 4 kept in link order


def test_same_candidate_order_and_ties_keep_link_order():
    links = np.array([7, 3, 9, 5])
    dist = np.array([9, 9, 9, 1, 9, 1, 9, 1, 9, 1])  # 3, 5, 7, 9 all optimal at here = 2
    first, ties = a.ranking(np.array([0.5, 0.5, 0.2, 0.5]), links, dist, 2)
    assert first == 1 and ties == (1, 1, 0)  # equal top scores: link order 7, 3, 5
    dist2 = np.full(10, 9)
    dist2[5] = 1
    assert a.ranking(np.array([0.5, 0.5, 0.2, 0.5]), links, dist2, 2)[0] == 3


def test_first_optimal_rank_over_the_whole_list_outside_top_10():
    links = np.arange(20)
    dist = np.full(20, 5)
    dist[19] = 2
    scores = -np.arange(20, dtype=float)
    assert a.ranking(scores, links, dist, 3)[0] == 20
    assert not a.hit(np.array([20]), 10)[0]


def test_multiple_optimal_links_and_no_optimal_state():
    links = np.array([0, 1, 2])
    dist = np.array([1, 2, 1])
    assert a.ranking(np.array([0.1, 0.9, 0.5]), links, dist, 2)[0] == 2  # second-ranked link 2 is the first optimal
    assert a.ranking(np.array([0.1, 0.9, 0.5]), links, np.array([3, 3, 3]), 2)[0] == 0


def test_missing_intro_keeps_the_title_score():
    out = a.intro_arm(np.array([0.1, 0.2, 0.3]), np.array([0.9, 0.8, 0.7]), np.array([False, True, False]))
    assert out.tolist() == [0.9, 0.2, 0.7]


def test_vector_flags_use_the_text_marker_and_finite_unit_rows():
    v = np.eye(4, dtype=np.float32)
    v[2] = np.nan
    v[3] *= 2
    assert a.vector_flags(["a", "", "c", "d"], v).tolist() == [True, False, False, False]


def test_scores_and_ranks_on_a_fixed_example_independently():
    from information import EmbeddingInformation

    titles = np.array([[1, 0], [0, 1], [0.6, 0.8], [1, 0]], dtype=np.float32)
    intros = np.array([[0, 1], [1, 0], [0.8, 0.6], [0.6, 0.8]], dtype=np.float32)
    info = EmbeddingInformation(titles, intros)
    links, target = np.array([0, 1, 2]), 3
    title, intro = info.title_scores(links, target), info.intro_scores(links, target)
    assert np.allclose(title, [0.6, 0.8, 1.0]) and np.allclose(intro, [0.8, 0.6, 0.96])
    dist = np.array([1, 2, 2, 0])  # only page 0 is optimal from here = 2
    assert a.ranking(title, links, dist, 2)[0] == 3 == a.naive_first_rank(title, links, dist, 2)
    assert a.ranking(intro, links, dist, 2)[0] == 2 == a.naive_first_rank(intro, links, dist, 2)


def test_four_transitions_sum_and_rates():
    before = np.array([0, 0, 1, 1, 0, 1])
    after = np.array([1, 0, 0, 1, 1, 1])
    t = a.transitions(before, after)
    assert t == {"n01": 2, "n10": 1, "n11": 2, "n00": 1} and sum(t.values()) == 6
    r = a.rates(t)
    assert r["improvement"] == 2 / 3 and r["loss"] == 1 / 3 and r["net"] == 1 / 6
    assert a.rates({"n01": 0, "n10": 0, "n11": 3, "n00": 0})["improvement"] == "tanımsız"


def test_conditional_denominators_and_shared_target_bootstrap():
    w = a.draw_counts(4, reps=300)
    assert np.array_equal(w, a.draw_counts(4, reps=300)) and (w.sum(axis=1) == 4).all()
    num = np.array([1.0, 0, 2, 1])
    den = np.array([2.0, 0, 2, 1])  # target 1 has an empty denominator
    out = a.ratio_diff(w, num, den)
    assert out["value"] == 4 / 5 and out["ci95"][0] <= out["value"] <= out["ci95"][1]
    only_empty = a.ratio_diff(w, np.array([0.0, 1, 0, 0]), np.array([0.0, 1, 0, 0]))
    assert only_empty["empty_reps"] == int((w[:, 1] == 0).sum())  # replicates without target 1 have no denominator
    diff = a.ratio_diff(w, num, den, num, den)
    assert diff["value"] == 0 and diff["ci95"] == [0.0, 0.0]


def test_summarise_counts_on_a_small_table():
    rows = {"title_rank": np.array([1, 3, 0, 12]), "intro_rank": np.array([2, 1, 0, 5]),
            "H8_rank": np.array([1, 0, 0, 4]), "H1_rank": np.array([0, 2, 0, 0])}
    m = np.array([True, True, True, True])
    t_idx = np.array([0, 0, 1, 1])
    out = a.summarise(rows, m, t_idx, a.draw_counts(2, reps=50), 2, True)
    t10 = out["top10"]["title_to_intro"]
    assert (t10["n01"], t10["n10"], t10["n11"], t10["n00"]) == (1, 0, 2, 1)
    assert out["top1"]["title_to_intro"]["n10"] == 1 and out["top1"]["title_to_intro"]["n01"] == 1
    assert out["conditional_top1"]["title"] == {"top1": 1, "top10": 2, "rate": 0.5}
    assert out["same_rows_top1"]["title_vs_intro"]["N"] == 2  # rows 0 and 1 hit top 10 in both
    assert out["mrr10"]["H8"] == pytest.approx((1 + 0.25) / 4)
