"""Synthetic tests of the 20C DAgger helpers (no project data)."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")

import nav_action_space as nas  # noqa: E402
import nav_dagger as nd  # noqa: E402
import nav_four_agents as fa  # noqa: E402
import nav_selectors as ns  # noqa: E402
from nav_env import FEATURES  # noqa: E402


def test_label_mask_partial_expert_and_unreachable():
    # rows: only a1 optimal, only a0, both, neither, agreement, unreachable a1 with d - 1 = -1 impossible
    d_current = np.array([3, 3, 3, 3, 3, 2])
    d_top = np.array([[3, 2, 4], [2, 3, 4], [2, 2, 4], [3, 3, 4], [2, 2, 4], [-1, 1, 3]])
    a1 = np.array([1, 1, 1, 1, 0, 1])
    agree = np.array([0, 0, 0, 0, 1, 0], bool)
    mask, lab, counts = nd.b_rows(d_current, d_top, a1, agree)
    assert mask.tolist() == [True, True, False, False, False, True]
    assert lab[mask].tolist() == [1, 0, 1]
    assert counts == {"only_a1": 2, "only_a0": 1, "both": 1, "neither": 1, "agreements": 1}


def test_merged_weights_task_totals_equal():
    task = np.array([5, 5, 5, 7, 9, 9])
    w, scale = nd.merged_weights(task)
    assert scale == 2.0
    assert np.allclose(np.bincount(np.unique(task, return_inverse=True)[1], weights=w), 2.0)
    w2, _ = nd.merged_weights(task, scale=10.0)
    assert np.isclose(w2[task == 7].sum(), 10.0)


def test_target_chunks_cover_tasks_once_in_fixed_order():
    tasks_target = np.repeat([30, 10, 20, 40, 50], 4)
    chunks = nd.target_chunks(np.sort(np.unique(tasks_target)), tasks_target, size=2)
    assert [np.unique(tasks_target[c]).tolist() for c in chunks] == [[10, 20], [30, 40], [50]]
    assert sorted(np.concatenate(chunks).tolist()) == list(range(20))


def test_pick_version_earlier_round_on_tie():
    assert nd.pick_version({1: 0.5, 2: 0.6, 3: 0.6}) == 2
    assert nd.pick_version({1: 0.7, 2: 0.6, 3: 0.7}) == 1


def test_g_decide_threshold_and_non_finite():
    class Fixed:
        def __init__(self, p):
            self.p = p

        def predict(self, x, num_threads=1):
            assert x.shape == (1, len(FEATURES))  # only the 12 R0 fields reach the model
            return np.array([self.p])

    assert nd.g_decide(Fixed(0.5))(np.zeros(len(FEATURES))) == (0, 0.5)  # tie -> a0
    assert nd.g_decide(Fixed(0.51))(np.zeros(len(FEATURES)))[0] == 1
    with pytest.raises(ValueError):
        nd.g_decide(Fixed(0.9))(np.r_[np.inf, np.zeros(len(FEATURES) - 1)])


def _world(n, edges, n4, bilge):
    from graph import Graph

    class S:
        def __init__(self, s):
            self.s = s

        def title_scores(self, links, target, current, step):
            return np.array([self.s.get(int(v), 0.0) for v in links], dtype=np.float64)

    e = np.array(edges)
    return {"graph": Graph.from_edges(n, e[:, 0], e[:, 1]), "ranking": S(n4), "bilge": S(bilge),
            "phase4": S({}), "intro_indptr": np.zeros(n + 1, np.int64), "intro_indices": np.zeros(0, np.int32)}


def test_beta_zero_and_no_distance_leak(monkeypatch):
    """The executed action is always the policy's; corrupting the label distances changes labels, never the route."""
    world = _world(6, [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5)], {1: 2.0, 2: 1.0, 3: 2.0, 4: 1.0},
                   {1: 0.1, 2: 0.9, 3: 0.1, 4: 0.9})
    seen = []

    def decide(raw):
        seen.append(np.asarray(raw).copy())
        return 0, 0.1  # always a0, even where a1 is the optimal proposal

    a = fa.play_tasks(world, decide, 0, [0], [0], [5])
    import nav_training_states as nts

    orig = nts.Recorder.start_game

    def corrupted(self, seed, game, target):
        orig(self, seed, game, target)
        self.dist = np.zeros_like(self.dist)  # labels become nonsense

    monkeypatch.setattr(nts.Recorder, "start_game", corrupted)
    b = fa.play_tasks(world, decide, 0, [0], [0], [5])
    assert np.array_equal(a["path_nodes"], b["path_nodes"]) and np.array_equal(a["keys"][:, 9], b["keys"][:, 9])
    assert np.array_equal(a["raw"], b["raw"]) and not np.array_equal(a["label_d_current"], b["label_d_current"])
    assert all(s.shape == (len(FEATURES),) for s in seen)
    assert a["keys"][0, 9] == 0  # executed = policy action (beta = 0)


def test_check_chunk_keys_and_threshold():
    g = np.zeros((2, 11), np.int64)
    g[:, 0], g[:, 1], g[:, 6] = 2, [4, 5], [1, 0]
    keys = np.zeros((2, 10), np.int32)
    keys[:, 7] = [0, 1]
    keys[:, 9] = [1, -1]
    nd.check_chunk({"games": g, "keys": keys, "p": np.array([0.7])}, 2, np.array([4, 5]))
    with pytest.raises(ValueError):
        nd.check_chunk({"games": g, "keys": keys, "p": np.array([0.4])}, 2, np.array([4, 5]))
    with pytest.raises(ValueError):
        nd.check_chunk({"games": g, "keys": keys, "p": np.array([0.7])}, 1, np.array([4, 5]))


def test_run_chunks_resume_adopt_and_changed(tmp_path, monkeypatch):
    import concurrent.futures as cf
    import json

    played = []

    class FakePool:
        def __init__(self, max_workers, initializer=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, tasks):
            return [fn(t) for t in tasks]

    def fake_play(task):
        name, r, path, sha, games, starts, targets = task
        played.append(name)
        g = np.zeros((len(games), 11), np.int64)
        g[:, 0], g[:, 1] = r, games
        keys = np.zeros((len(games), 10), np.int32)
        keys[:, 7], keys[:, 9] = 1, -1
        return name, {"games": g, "keys": keys, "p": np.zeros(0)}, 0.1, 1.0, 0.0

    model = tmp_path / "m.txt"
    model.write_text("model", encoding="utf-8")
    chunks = [np.arange(0, 8), np.arange(8, 16)]
    monkeypatch.setattr(nd, "out_dir", lambda: tmp_path)
    monkeypatch.setattr(nd, "_check_plan", lambda: None)
    monkeypatch.setattr(nd, "model_path", lambda r: model)
    monkeypatch.setattr(nd, "sample13", lambda: {"starts": np.arange(16), "targets": np.repeat(np.arange(4), 4)})
    monkeypatch.setattr(nd, "task_sets", lambda: {"inner": {"chunks": chunks}})
    monkeypatch.setattr(nd, "_play", fake_play)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(nd, "ProcessPoolExecutor", FakePool)
    nd.run_chunks("inner", 1, [0, 1], 1)
    assert played == ["inner1_G1_chunk00", "inner1_G1_chunk01"]
    played.clear()
    nd.run_chunks("inner", 1, [0, 1], 1)
    assert played == []
    m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    del m["chunks"]["inner1_G1_chunk01"]
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    nd.run_chunks("inner", 1, [0, 1], 1)
    m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert played == [] and m["chunks"]["inner1_G1_chunk01"]["adopted"]
    model.write_text("other model", encoding="utf-8")  # a different model may not be merged silently
    with pytest.raises(SystemExit):
        nd.run_chunks("inner", 1, [0, 1], 1)


def test_differences_add_up_in_point_and_reps():
    rng = np.random.default_rng(1)
    n_t = 20
    t_idx = np.repeat(np.arange(n_t), 4)
    strata = np.tile(np.array(["2", "3", "4", "5+"]), n_t)
    w = fa.draws(n_t, reps=50)
    g, b = rng.random(80), rng.random(80)
    d = [rng.random(80) for _ in range(3)]
    dg, gb, db = (nas._diff(x, y, strata, t_idx, n_t, w) for x, y in ((d, [g]), ([g], [b]), (d, [b])))
    assert abs(dg["point"] + gb["point"] - db["point"]) < 1e-12
    assert np.abs(dg["_reps"] + gb["_reps"] - db["_reps"]).max() < 1e-12
    assert np.array_equal(fa.draws(n_t, reps=50), w)  # shared draws are reproducible


def test_appendix_net_identity_direct_two_to_ten():
    corr = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], bool)
    m = nas.membership([4, 4, 4, 4], [1, 1, 1, 1], [2, 2, 2, 2], k=4)
    p = np.array([[0.1, 0.2, 0.9, 0.0], [0.3, 0.1, 0.0, 0.9], [0.0, 0.9, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0]])
    rows = np.arange(4)
    h2, h10 = corr[rows, nas.choose(p, m[2])], corr[rows, nas.choose(p, m[10])]
    t = nas.net_table(h2, h10, (corr & m[2]).any(1), (corr & m[10]).any(1))
    assert t["new_coverage"].sum() == 1 and t["new_coverage_chosen"].sum() == 1
    assert t["broken"].sum() == 1 and t["net"].sum() == int(h10.sum()) - int(h2.sum())


def test_rows_never_cross_parts():
    assert ns.PARTS == ("train", "stop", "inner")
