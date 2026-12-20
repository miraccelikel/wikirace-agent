"""Session 14: H7 / H8 helpers. Synthetic inputs only; no training state or model is read."""
import json

import numpy as np
import pytest

pytest.importorskip("lightgbm")

import nav_h7_h8 as h  # noqa: E402
from graph import Graph  # noqa: E402
from nav_rankers import REPRESENTATIONS, title_columns  # noqa: E402
from nav_training_states import valid_links  # noqa: E402


def test_n4_features_are_n4s_own_columns():
    assert list(h.N4_FEATURES) == title_columns(REPRESENTATIONS["C"])


def test_feature_list_has_no_label_teacher_task_or_reverse_field():
    banned = ("label", "d_", "dist", "action", "teacher", "task", "game", "seed", "v_to_t", "in_link", "y_")
    for f in h.ALL_FEATURES:
        assert not any(b in f for b in banned), f
    assert h.MODELS["h7"] == (*h.MODELS["h7_no_tv"], h.TV_FEATURE)
    assert h.MODELS["h8"][:len(h.MODELS["h7"])] == h.MODELS["h7"]  # same t -> v input in H7 and H8
    assert json.loads(json.dumps(h.settings())) == h.settings()


def test_t_to_v_reads_only_the_targets_intro():
    # target 0's intro links to 2; page 3's intro links to the target (v -> t): must not count
    indptr = np.array([0, 1, 1, 1, 2])
    indices = np.array([2, 0])
    assert h.t_to_v(indptr, indices, 0, np.array([2, 3])).tolist() == [1.0, 0.0]


def test_every_task_sums_to_the_same_weight():
    rng = np.random.default_rng(0)
    state_task = rng.integers(0, 7, 60)
    task_states = np.bincount(state_task, minlength=7)
    n_cand = rng.integers(1, 30, 60)
    order = np.argsort(state_task, kind="stable")  # files hold states in any order; sums must not depend on it
    st, nc = state_task[order], n_cand[order]
    w = h.base_weights(st, task_states, nc)
    meta = {"offsets": np.r_[0, np.cumsum(nc)], "task": st}
    sums = h.task_sums(w * 3.5, meta)
    assert np.allclose(sums, 3.5)
    assert np.allclose(np.add.reduceat(w, meta["offsets"][:-1]) * task_states[st], 1.0)  # states equal in a task


def test_context_merging_rules():
    n = 4
    graph = Graph.from_edges(n, [0, 0, 1, 2], [1, 2, 0, 3])
    keys = np.repeat(np.arange(n), np.diff(graph.indptr)) * n + graph.indices
    # (0 -> 1): template occurrence first (order 2, intro), then prose (order 5, appendix, pos .3, sentence 0)
    # (0 -> 2): only a template parameter value; (1 -> 0): nothing; (3 -> 1): not a graph edge
    src = [0, 0, 0, 0, 3]
    dst = [1, 1, 2, 1, 1]
    kind = [0, 1, 5, 0, 0]
    sec = [1, 0, 2, 2, 2]
    sentence = [0, -1, -1, -1, 0]
    pos = [0.3, np.nan, np.nan, 0.6, 0.1]
    order = [5, 2, 7, 9, 0]
    t = h.context_table(n, keys, src, dst, kind, sec, sentence, pos, order)
    c = {f: i for i, f in enumerate(h.CONTEXT_FEATURES)}
    e01, e02, e10 = 0, 1, 2
    assert t[e01, c["occ_count"]] == 3 and t[e01, c["occ_prose"]] == 2
    assert t[e01, c["first_kind"]] == 1 and t[e01, c["first_section_type"]] == 0  # first in document order
    assert t[e01, c["first_pos"]] == pytest.approx(0.3) and t[e01, c["context_available"]] == 1
    assert t[e01, c["text_missing"]] == 0
    assert t[e02, c["text_missing"]] == 1 and t[e02, c["template_arg_count"]] == 1
    assert np.isnan(t[e02, c["first_kind"]]) and np.isnan(t[e02, c["first_pos"]])
    assert t[e10, c["text_missing"]] == 1 and t[e10, c["occ_count"]] == 0
    assert t[:, c["occ_count"]].sum() == 3  # the non-edge (3 -> 1) is ignored


def test_section_types():
    out = h.section_type(np.array([True, False, False, False]), ["", "Kaynakça ", "Dış bağlantılar", "Tarihçe"])
    assert out.tolist() == [0, 1, 1, 2]


def test_rank_metrics_use_stable_ties_and_zero_without_correct():
    scores = np.array([1.0, 1.0, 0.5, 2.0, 1.0, 0.0])
    correct = np.array([0, 1, 0, 0, 0, 0], dtype=bool)
    offsets = np.array([0, 3, 6])
    out = h.rank_metrics(scores, correct, offsets)
    assert out[0].tolist() == [0.5, 1.0, 1.0]  # tie between 0 and 1 keeps the link order: rank 2
    assert out[1].tolist() == [0.0, 0.0, 0.0]


def test_candidate_rows_match_the_state_records():
    graph = Graph.from_edges(6, [0, 0, 0, 0, 1, 2], [1, 2, 3, 5, 0, 4])
    valid, edges = h.candidate_rows(graph, [1, 0])
    assert valid.tolist() == valid_links(graph, [1, 0]).tolist() == [2, 3, 5]
    assert graph.indices[edges].tolist() == [2, 3, 5]


def test_task_means_and_target_bootstrap():
    values = np.array([[1.0], [3.0], [5.0], [7.0]])
    task = np.array([0, 0, 1, 2])
    target = np.array([9, 9, 9, 8])
    t, tgt, m = h.task_mean(values, task, target, np.ones(4, bool))
    assert t.tolist() == [0, 1, 2] and tgt.tolist() == [9, 9, 8] and m[:, 0].tolist() == [2.0, 5.0, 7.0]
    boot = h.bootstrap_targets(m, tgt, reps=200, seed=0)
    assert boot.min() >= 2.0 and boot.max() <= 7.0
    one = h.bootstrap_targets(m[:2], tgt[:2], reps=10, seed=0)
    assert np.allclose(one, 3.5)  # a single target: every resample is the same


def test_layers():
    assert h.layer_of(np.array([2, 3, 4, 7])).tolist() == ["2", "3", "4+", "4+"]
