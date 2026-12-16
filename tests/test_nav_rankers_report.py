"""Package 3 analyses of the ranker evaluation (nav_rankers_report) on synthetic records."""
import json

import numpy as np
import pytest

import nav_rankers_report as rr
from nav_metrics import NavRecords, task_id


def records(reached, clicks, d, targets):
    n = len(d)
    return NavRecords(task=np.array([task_id(i, int(t)) for i, t in enumerate(targets)]), target=np.asarray(targets),
                      seed=np.zeros(n, int), d=np.asarray(d), clicks=np.asarray(clicks),
                      reached=np.asarray(reached, bool),
                      reason=np.where(np.asarray(reached, bool), "reached", "budget"), backs=np.zeros(n, int),
                      forced_backs=np.zeros(n, int), max_depth=np.asarray(d), decisions=np.asarray(d),
                      deviations=np.zeros(n, int), seconds=np.full(n, 0.1))


D = np.tile([2, 3, 4, 5], 6)
TARGETS = np.repeat(np.arange(6), 4)


def test_candidate_table_counts_targets_and_in_degree_groups():
    reached = np.ones(24, bool)
    reached[:4] = False  # target 0 loses all four games
    reached[5] = False
    rec = records(reached, D + 1, D, TARGETS)
    in_degree = np.array([1, 1, 3, 40, 40, 40])
    out = rr.candidate_table(rec, in_degree)
    assert out["targets_all_lost"] == 1 and out["targets_by_lost_games"]["4"] == 1
    assert out["targets_by_lost_games"]["1"] == 1 and out["budget_losses"] == 5
    assert out["loss_by_target_in_degree"]["1-1"] == {"games": 8, "targets": 2, "lost": 5, "rate": 5 / 8}
    assert out["by_stratum"]["2"]["near_optimal_among_won"] == 1.0


def test_contrasts_resample_targets_and_are_zero_for_identical_models():
    rec = records(np.ones(24, bool), D, D, TARGETS)
    out = rr.contrast_table({n: rec for n in rr.NAMES}, n_boot=50)
    for row in out.values():
        assert row["spl"] == (0.0, 0.0, 0.0) and row["success"] == (0.0, 0.0, 0.0)
    better = records(np.ones(24, bool), D, D, TARGETS)
    worse = records(np.r_[np.zeros(4, bool), np.ones(20, bool)], D, D, TARGETS)
    recs = {n: better for n in rr.NAMES} | {"B_regression": worse}
    row = rr.contrast_table(recs, n_boot=200)["C-B regression (Bilge)"]
    assert row["success"][0] == pytest.approx(1 / 6)  # one of six targets, each stratum equally
    assert 0.0 <= row["success"][1] <= row["success"][0] <= row["success"][2] <= 1.0


def test_complementarity_and_final_approach_partition_the_lost_games():
    starts_a = {"game": np.array([0, 0, 1]), "link": np.array([10, 11, 12]), "rank": np.array([0, 15, 3]),
                "ties": np.ones(3, int)}
    starts_b = {"game": np.array([0, 2]), "link": np.array([11, 13]), "rank": np.array([4, 9]),
                "ties": np.ones(2, int)}
    out = rr.complementarity(starts_a, starts_b, np.array([0, 1, 2, 3]))
    assert (out["both"], out["only_a"], out["only_b"], out["neither"]) == (1, 1, 1, 1)
    assert out["distinct_good_in_union_mean"] == pytest.approx((2 + 1 + 1 + 0) / 4)
    # game 0 won; game 1 never at d = 2; game 2 at d = 2 never offered; game 3 offered but not chosen
    rec = records([True, False, False, False], [2, 100, 100, 100], [2, 3, 3, 3], [0, 1, 2, 3])
    dec = {"game": np.array([0, 1, 2, 3, 3]), "step": np.array([0, 0, 4, 2, 99]),
           "d_current": np.array([2, 3, 2, 2, 2]), "good_topk": np.array([1, 0, 0, 1, 1]),
           "d_first": np.array([1, 3, 3, 2, 1])}
    out = rr.final_approach(dec, rec)
    assert out["lost_games"] == {"total": 3, "never_at_2": 1, "at_2_never_offered": 1, "offered_not_chosen": 1}
    assert out["start"]["states"] == 1 and out["later"]["states"] == 2  # step 99 leaves one click: excluded


def test_counterfactual_split_by_distance_and_first_decision(tmp_path):
    rows = [{"game": 0, "sampled": True, "step": 0, "d_current": 2, "rl": [1, 2, 0, 0], "first": [1, 4, 0, 0]},
            {"game": 1, "sampled": True, "step": 3, "d_current": 3, "rl": [1, 6, 0, 0], "first": [1, 6, 0, 0]},
            {"game": 2, "sampled": False}]
    path = tmp_path / "b2.json"
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    out = rr.counterfactual_split(path, np.array([2, 3, 2]), np.array([7, 8, 9]), n_boot=20)
    assert out["samples"] == 2 and out["d2"]["n"] == 1
    assert out["d2"]["spl_diff"][0] == pytest.approx(1.0 - 0.5)
    assert out["d3plus"]["spl_diff"][0] == 0.0 and out["d2_after_first"]["n"] == 0


def test_auc_start_comparison_and_ceiling():
    assert rr.auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([False, False, True, True])) == pytest.approx(0.75)
    assert rr.auc(np.array([1.0, 1.0]), np.array([True, False])) == pytest.approx(0.5)
    dec = {"game": np.array([0, 0, 1, 2]), "step": np.array([0, 1, 0, 0]), "best_good_rank": np.array([3, 0, -1, 0])}
    assert rr.first_ranks(dec, 4).tolist() == [3, -1, 0, -1]
    labels = np.array(["2", "2", "3", "4", "5+", "2"])
    a, b = np.array([0, 12, 0, 0, 0, -1.0]), np.array([0, 0, 0, 0, 0, 0.0])
    out = rr.start_comparison(a, b, labels, rr.target_groups(np.arange(6)), n_boot=20)
    assert (out["2"]["both"], out["2"]["only_b"], out["2"]["first_good_when_both_cover"]["b"]) == (1, 2, 1)
    assert out["2"]["top1_b_minus_a"][0] == pytest.approx(2 / 3)
    c = rr.ceiling(np.array([1.0, 0.0, 0.5, 0.5]), np.array([0.0, 1.0, 0.5, 1.0]), np.array(["2", "3", "4", "5+"]))
    assert c["per_game_best"] == pytest.approx((1 + 1 + 0.5 + 1) / 4) and c["a"] == pytest.approx(0.5)
