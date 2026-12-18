"""Session 15: embedding pilot helpers. Synthetic inputs only; no training state, text or model is read."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")

import nav_embed_pilot as p  # noqa: E402
import nav_h7_h8 as h14  # noqa: E402


def test_sample_draw_is_the_registered_rng_draw_and_parts_are_disjoint():
    train = np.arange(1000, 1560)
    got = p.draw_sample(train[::-1])  # order of the input does not matter: unique() sorts
    want = np.sort(np.random.default_rng([20261218, 4]).choice(train, 112, replace=False))
    assert np.array_equal(got, want) and len(np.unique(got)) == 112
    assert p.disjoint(got, [1, 2], [3])
    assert not p.disjoint(got, [int(got[0])], [3])


def test_arms_share_the_19_features_in_order_and_add_only_two_similarities():
    banned = ("label", "dist", "action", "teacher", "task", "game", "seed", "v_to_t", "in_link", "y_",
              "candidate_intro")
    assert p.BASE_FEATURES == h14.ALL_FEATURES and len(p.BASE_FEATURES) == 19
    assert p.EMB_FEATURES == ("sentence_sim", "section_title_sim")
    assert not any(b in f for f in (*p.BASE_FEATURES, *p.EMB_FEATURES) for b in banned)
    assert p.ARMS == {"h8_112": None, "h8_112_minilm": "minilm", "h8_112_bilge": "bilge"}


def test_scale_is_pilot_rows_over_pilot_tasks():
    assert p.SCALE == pytest.approx(12919048 / 448) and round(p.SCALE, 4) == 28837.1607


def test_edge_max_takes_the_max_per_edge_and_keeps_edges_without_text_as_nan():
    occ_edges = np.array([3, 7, 9])  # edges with an entry; edge 9 has an empty list
    occ_ptr = np.array([0, 2, 3, 3])
    occ_ids = np.array([0, 1, 2], dtype=np.int32)
    sims = np.array([0.1, 0.5, -0.2], dtype=np.float32)
    got = p.edge_max(np.array([7, 3, 5, 9]), occ_edges, occ_ptr, occ_ids, lambda ids: sims[ids])
    assert got[0] == pytest.approx(-0.2) and got[1] == pytest.approx(0.5)
    assert np.isnan(got[2]) and np.isnan(got[3])  # no text: missing, never 0, and the row stays
    assert len(got) == 4


def test_edge_max_follows_the_edge_direction():
    # occurrences are keyed by the global index of u -> v; the reverse edge index must not pick them up
    n = 4
    indptr = np.array([0, 1, 2, 2, 2])
    indices = np.array([1, 0])  # 0 -> 1 is edge 0, 1 -> 0 is edge 1
    edge_01 = indptr[0] + np.searchsorted(indices[indptr[0]:indptr[1]], 1)
    edge_10 = indptr[1] + np.searchsorted(indices[indptr[1]:indptr[2]], 0)
    assert (edge_01, edge_10) == (0, 1) and n == 4
    got = p.edge_max(np.array([edge_10]), np.array([edge_01]), np.array([0, 1]), np.array([0], np.int32),
                     lambda ids: np.ones(len(ids), np.float32))
    assert np.isnan(got[0])


def test_training_label_and_evaluation_label_differ():
    # a d = 3 state: no candidate links to the target (training label all 0), one candidate is optimal (d = 2)
    d_cand = np.array([3, 2, 4])
    y_direct = (d_cand == 1).astype(np.int8)
    y_opt = (d_cand == 3 - 1).astype(np.int8)
    offsets = np.array([0, 3])
    scores = np.array([0.3, 0.2, 0.1])
    assert h14.rank_metrics(scores, y_direct.astype(bool), offsets)[0, 0] == 0
    assert h14.rank_metrics(scores, y_opt.astype(bool), offsets)[0, 0] == pytest.approx(0.5)


def test_shared_bootstrap_uses_one_draw_set_for_every_column_and_layer():
    all_targets = np.array([10, 20, 30])
    weights = p.draw_weights(3, 50, 0)
    assert weights.shape == (50, 3) and (weights.sum(1) == 3).all()
    assert np.array_equal(weights, p.draw_weights(3, 50, 0))
    tv = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    tt = np.array([10, 10, 30])  # target 20 has no task in this layer
    got = p.shared_bootstrap(tv, tt, all_targets, weights)
    r = 7
    w = weights[r]
    want = (w[0] * (tv[0] + tv[1]) + w[2] * tv[2]) / (w[0] * 2 + w[2])
    assert np.allclose(got[r], want)
    # a paired difference of two columns is computed inside each rep (same draws)
    diff = got[:, 1] - got[:, 0]
    empty = weights[:, [0, 2]].sum(1) == 0  # a rep drawing only target 20: 0 / 0, evaluate refuses it
    assert np.isnan(diff[empty]).all() and np.allclose(diff[~empty], 1.0)


def test_threshold_bounds_are_inclusive_or_strict_as_registered():
    assert p.threshold_check(0.02, [0.001, 0.05], [-0.01, 0.02])["passes"]
    assert not p.threshold_check(0.0199999, [0.001, 0.05], [0.0, 0.02])["delta_mrr"]
    assert not p.threshold_check(0.03, [0.0, 0.05], [0.0, 0.02])["mrr_ci_low"]
    assert not p.threshold_check(0.03, [0.01, 0.05], [-0.0100001, 0.02])["recall10_ci_low"]


def test_recommendation_rules():
    assert p.recommend({"minilm": True, "bilge": False}) == "minilm"
    assert p.recommend({"minilm": False, "bilge": True}) == "bilge"
    assert p.recommend({"minilm": True, "bilge": True}, [-0.01, 0.02]) == "minilm"
    assert p.recommend({"minilm": True, "bilge": True}, [0.001, 0.02]) == "bilge"
    assert p.recommend({"minilm": False, "bilge": None}) == "incomplete"
    assert p.recommend({"minilm": False, "bilge": False}).startswith("none")


def test_part_rows_keeps_whole_states_of_the_kept_tasks_in_order(tmp_path, monkeypatch):
    folder = tmp_path / "14" / "features" / "train"
    folder.mkdir(parents=True)
    offsets = np.array([0, 2, 5, 6])
    np.savez(folder / "c_meta.npz", state=np.array([0, 1, 2], np.int32), task=np.array([4, 9, 4], np.int16),
             d_current=np.array([2, 3, 2], np.int8), offsets=offsets, y_direct=np.array([1, 0, 0, 0, 0, 1], np.int8),
             y_opt=np.array([1, 0, 0, 1, 0, 1], np.int8), d_cand=np.zeros(6, np.int8), w=np.arange(6, dtype=float),
             n4=np.zeros(6, np.float32), node=np.arange(6, dtype=np.int32))
    monkeypatch.setattr(h14, "out_dir", lambda: tmp_path / "14")
    sub, rows = p.part_rows("train", "c", np.array([4]))
    assert rows.tolist() == [0, 1, 5]
    assert sub["offsets"].tolist() == [0, 2, 3] and sub["state"].tolist() == [0, 2]
    assert sub["w"].tolist() == [0.0, 1.0, 5.0] and sub["y_direct"].tolist() == [1, 0, 1]
    full, none = p.part_rows("train", "c", None)
    assert none is None and len(full["node"]) == 6
