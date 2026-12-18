"""Session 13: training-state helpers and recording. Synthetic inputs only; no sample or game record is read."""
import json

import numpy as np
import pytest

pytest.importorskip("lightgbm")  # nav_training_states imports the PPO environment modules

import nav_training_states as nts  # noqa: E402
from graph import Graph  # noqa: E402
from nav_training_states_report import label_counts, remaining_bucket  # noqa: E402


def test_option_b_removes_every_excluded_set():
    train = np.array([9, 3, 5, 1, 7, 3])
    out = nts.option_b_targets(train, np.array([5]), np.array([1, 100]), np.array([]))
    assert out.tolist() == [3, 7, 9]


def test_split_parts_is_a_seeded_partition_with_the_preregistered_sizes():
    targets = np.arange(1000, 1800)
    a = nts.split_parts(targets[::-1], np.random.default_rng([20261218, 2]))
    b = nts.split_parts(targets, np.random.default_rng([20261218, 2]))
    assert [len(a[p]) for p in nts.PARTS] == [560, 80, 160]
    assert all(np.array_equal(a[p], b[p]) for p in nts.PARTS)  # input order does not matter
    assert np.array_equal(np.sort(np.concatenate([a[p] for p in nts.PARTS])), targets)
    c = nts.split_parts(targets, np.random.default_rng([20261218, 3]))
    assert not np.array_equal(a["train"], c["train"])
    with pytest.raises(ValueError):
        nts.split_parts(targets[:-1], np.random.default_rng(0))


def test_part_of_keeps_every_task_of_a_target_in_one_part():
    parts = {"train": np.array([1, 2]), "stop": np.array([3]), "inner": np.array([4])}
    assert nts.part_of(np.array([1, 1, 3, 4, 2, 9]), parts).tolist() == [0, 0, 1, 2, 0, -1]


def test_labels_of_b_and_b_prime():
    dc = np.array([3, 3, 3, 3, 3, 2])
    d0 = np.array([2, 3, 2, 4, -1, 1])
    d1 = np.array([3, 2, 2, 5, 4, -1])
    assert nts.b_label(dc, d0, d1).tolist() == [0, 1, -1, -1, -1, 0]
    assert nts.b_prime_label(d0, d1).tolist() == [0, 1, -1, 0, 1, 0]  # unreachable (-1) is the farthest


def test_label_counts_split_disagreements_into_classes():
    out = label_counts(np.array([3, 3, 3, 3]), np.array([2, 3, 2, 4]), np.array([3, 2, 2, 5]))
    assert out["b"]["label_0_only_a0_optimal"] == 1 and out["b"]["label_1_only_a1_optimal"] == 1
    assert out["b"]["both_optimal"] == 1 and out["b"]["neither_optimal"] == 1
    assert out["b_prime"]["equal_distance"] == 1 and out["b_prime"]["extra_over_b"] == 1
    assert out["b_prime"]["neither_optimal_but_unequal"] == 1


def test_remaining_buckets():
    assert remaining_bucket(np.array([2, 3, 4, 5, 7, -1])).tolist() == ["2", "3", "4", "5+", "5+", "unreachable"]


def test_chunk_slices_cover_every_task_once():
    s = nts.chunk_slices(450, 200)
    assert [(x.start, x.stop) for x in s] == [(0, 200), (200, 400), (400, 450)]


class Scores:
    """title_scores stub: a fixed score per node."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def title_scores(self, candidates, target, current=-1, step=0):
        return self.values[np.asarray(candidates)]


def world():
    # 0 -> 1..5; 1 -> 6; 2 -> 6, 7; 3 -> 0; 4 -> 7; 5 -> 4; 6 -> 9; 7 -> 8, 3; 8 -> 9; 9 = target
    src = [0, 0, 0, 0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 7, 8]
    dst = [1, 2, 3, 4, 5, 6, 6, 7, 0, 7, 4, 9, 8, 3, 9]
    graph = Graph.from_edges(10, src, dst)
    ranking = Scores([0, 5, 4, 3, 2, 1, 1, 2, 0, 0])
    bilge = Scores([0, 0.1, 0.2, 0.9, 0.3, 0.4, 0.5, 0.2, 0.8, 0])
    phase4 = Scores(np.zeros(10))
    intro = {9: [2, 4, 8]}  # target 9's intro links (t -> v)
    indptr = np.zeros(11, dtype=np.int64)
    indptr[10:] = 3
    indices = np.array(intro[9], dtype=np.int32)
    return {"graph": graph, "ranking": ranking, "bilge": bilge, "phase4": phase4, "intro_indptr": indptr,
            "intro_indices": indices}


def test_recorder_keeps_shared_keys_labels_and_r1_apart():
    w = world()
    calls = []

    def decide(raw):
        calls.append(raw)
        return len(calls) % 2  # alternate a1 / a0 at disagreements

    a = nts.play_games(w, decide, 1, [0, 1], [0, 5], [9, 9])
    g = {f: a["games"][:, i] for i, f in enumerate(nts.GAME_FIELDS)}
    k = {f: a["keys"][:, i] for i, f in enumerate(nts.KEY_FIELDS)}
    graph = w["graph"]
    dist = graph.distances_to(9)
    assert len(calls) == int(g["policy_steps"].sum()) == int((k["agree"] == 0).sum()) == 2
    assert g["reached"].tolist() == [0, 1] and len(a["r1_tv_nodes"]) > 0
    assert np.array_equal(np.bincount(k["game"], minlength=2), g["forward_choices"])
    assert np.all((k["action"] == -1) == (k["agree"] == 1))
    for i in range(len(k["game"])):
        gi = int(k["game"][i])
        path = a["path_nodes"][a["path_offsets"][gi]:a["path_offsets"][gi + 1]]
        c = int(k["clicks"][i])
        assert path[c] == k["current"][i]
        valid = nts.valid_links(graph, path[:c + 1])
        assert len(valid) == k["n_links"][i]
        n = int(k["n_cand"][i])
        assert np.array_equal(a["label_d_top"][i, :n], dist[a["top_nodes"][i, :n]])
        assert np.all(a["top_nodes"][i, n:] == nts.PAD_NODE) and np.all(a["label_d_top"][i, n:] == nts.PAD_DIST)
        assert a["label_d_current"][i] == dist[k["current"][i]]
        assert a["label_n_direct"][i] == int(np.sum(dist[valid] == 1))
        assert a["label_n_optimal"][i] == int(np.sum(dist[valid] == dist[k["current"][i]] - 1))
        tv = a["r1_tv_nodes"][a["r1_tv_offsets"][i]:a["r1_tv_offsets"][i + 1]]
        assert tv.tolist() == sorted(set(valid.tolist()) & {2, 4, 8})
        assert k["a1"][i] == int(np.argmax(a["top_bilge"][i, :n]))
    assert np.all(g["reached"] == (a["path_nodes"][a["path_offsets"][1:] - 1] == 9))
    # the raw R0 features carry no distance label: changing the true distances changes no observation
    assert a["raw"].shape == (len(k["game"]), 12)


def test_load_records_rebases_offsets(tmp_path, monkeypatch):
    w = world()
    a = nts.play_games(w, lambda raw: 0, 0, [0], [0], [9])
    b = nts.play_games(w, lambda raw: 1, 1, [1], [5], [9])
    (tmp_path / "chunks").mkdir()
    nts.save_npz(tmp_path / "chunks" / "seed0_chunk00.npz", a)
    nts.save_npz(tmp_path / "chunks" / "seed1_chunk00.npz", b)
    (tmp_path / "manifest.json").write_text(json.dumps({"chunks": {"seed0_chunk00": {}, "seed1_chunk00": {}}}))
    rec = nts.load_records(tmp_path)
    assert len(rec["keys"]) == len(a["keys"]) + len(b["keys"])
    assert rec["path_offsets"][-1] == len(rec["path_nodes"]) == len(a["path_nodes"]) + len(b["path_nodes"])
    second = rec["path_nodes"][rec["path_offsets"][1]:rec["path_offsets"][2]]
    assert np.array_equal(second, b["path_nodes"])
    assert rec["r1_tv_offsets"][-1] == len(rec["r1_tv_nodes"])
