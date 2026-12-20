"""Session 19B selectors: labels, weights, split, observation order, seeds, threshold, save / reload."""
import json

import numpy as np
import pytest

import nav_selectors as ns
from nav_env import FEATURES
from nav_training_states import KEY_FIELDS, PAD_DIST


def _records(rows):
    """Synthetic 13-style records: rows = (seed, task, agree, a1, action, d_current, d_a0, d_a1)."""
    n = len(rows)
    keys = np.zeros((n, len(KEY_FIELDS)), dtype=np.int32)
    d_top = np.full((n, 10), PAD_DIST, dtype=np.int8)
    d_current = np.zeros(n, dtype=np.int8)
    for i, (seed, task, agree, a1, action, dc, d0, d1) in enumerate(rows):
        keys[i, KEY_FIELDS.index("seed")] = seed
        keys[i, KEY_FIELDS.index("game")] = task
        keys[i, KEY_FIELDS.index("agree")] = agree
        keys[i, KEY_FIELDS.index("a1")] = a1
        keys[i, KEY_FIELDS.index("action")] = action
        keys[i, KEY_FIELDS.index("n_cand")] = 10
        d_top[i, :] = 9
        d_top[i, 0], d_top[i, a1] = d0, d1
        d_current[i] = dc
    rec = {"label_d_current": d_current, "label_d_top": d_top, "keys": keys,
           "raw": np.arange(n * len(FEATURES), dtype=np.float64).reshape(n, len(FEATURES))}
    k = {f: keys[:, i].astype(np.int64) for i, f in enumerate(KEY_FIELDS)}
    return {"rec": rec, "keys": k, "task": k["game"]}


def test_label_masks_equal_distance_and_unreachable():
    d = _records([
        (0, 0, 0, 3, 1, 3, 2, 3),   # only a0 optimal -> B 0, B' 0
        (0, 0, 0, 3, 1, 3, 3, 2),   # only a1 optimal -> B 1, B' 1
        (0, 0, 0, 3, 0, 3, 2, 2),   # both optimal -> unlabeled in both (equal distance)
        (0, 0, 0, 3, 0, 4, 4, 5),   # neither optimal, a0 closer -> B unlabeled, B' 0 (B' extra)
        (0, 0, 0, 3, 1, 4, 5, 5),   # neither, equal -> unlabeled in both
        (0, 0, 0, 3, 1, 4, -1, 5),  # a0 unreachable: farthest, never nearest -> B' 1
        (0, 0, 0, 3, 0, 4, 5, -1),  # a1 unreachable -> B' 0
        (0, 0, 0, 3, 0, 4, -1, -1),  # both unreachable -> equal, unlabeled
        (0, 0, 1, 0, -1, 3, 2, 2),  # agreement: no selector row
    ])
    ds = ns.datasets(d)
    assert ds["B"]["y"][ds["B"]["mask"]].tolist() == [0, 1]
    assert ds["B_prime"]["y"][ds["B_prime"]["mask"]].tolist() == [0, 1, 0, 1, 0]
    assert np.flatnonzero(ds["B_prime"]["mask"]).tolist() == [0, 1, 3, 5, 6]
    assert not ds["B"]["mask"][8] and not ds["B_prime"]["mask"][8] and not ds["C0"]["mask"][8]
    # B labeled rows are a subset of B' labeled rows
    assert not np.any(ds["B"]["mask"] & ~ds["B_prime"]["mask"])


def test_seed_separation_and_teacher_labels():
    d = _records([(0, 0, 0, 2, 1, 3, 3, 3), (1, 0, 0, 2, 0, 3, 3, 3), (2, 0, 0, 2, 1, 3, 3, 3),
                  (1, 1, 0, 4, 1, 3, 3, 3), (0, 1, 1, 0, -1, 3, 3, 3)])
    ds = ns.datasets(d)
    assert np.flatnonzero(ds["C0"]["mask"]).tolist() == [0]
    assert np.flatnonzero(ds["C1"]["mask"]).tolist() == [1, 3]
    assert np.flatnonzero(ds["C2"]["mask"]).tolist() == [2]
    assert ds["C1"]["y"][ds["C1"]["mask"]].tolist() == [0, 1]
    for s in ns.SEEDS:  # no mask mixes seeds, and none contains an agreement (action -1)
        m = ds[f"C{s}"]["mask"]
        assert set(d["keys"]["seed"][m].tolist()) <= {s}
        assert (ds[f"C{s}"]["y"][m] >= 0).all()


def test_task_weights_equal_total_per_task_and_scale():
    task = np.array([5, 5, 5, 7, 9, 9])
    w = ns.task_weights(task, 2.0)
    assert np.allclose(np.bincount(task, weights=w)[[5, 7, 9]], 2.0)
    assert np.allclose(w, [2 / 3] * 3 + [2.0] + [1.0] * 2)
    # part_weights: train scale = train rows / train tasks; same scale on the other parts; unlabeled rows weigh 0
    ds = {"mask": np.array([1, 1, 1, 1, 0, 1, 1, 1], bool), "task": np.array([0, 0, 0, 1, 1, 2, 3, 3])}
    part = np.array([0, 0, 0, 0, 0, 2, 2, 2])
    w, scale, checks = ns.part_weights(ds, part)
    assert scale == pytest.approx(4 / 2)
    assert w[4] == 0
    assert np.allclose(np.bincount(ds["task"], weights=w), [2.0, 2.0, 2.0, 2.0])
    assert checks["inner"]["tasks"] == 2 and checks["train"]["max_abs_dev_from_scale"] < 1e-12


def test_target_disjointness():
    targets = np.array([10, 10, 11, 12, 12])
    assert all(len(v) == 1 for v in ns.target_parts(targets, np.array([0, 0, 1, 2, 2])).values())
    bad = ns.target_parts(targets, np.array([0, 1, 1, 2, 2]))
    assert bad[10] == {0, 1}


def test_observation_order_is_v1_twelve_fields():
    assert list(FEATURES) == ["estimate", "lr_gap12", "lr_gap_a0_a1", "bilge_a0", "bilge_a1", "bilge_gap",
                              "a1_lr_rank", "a0_bilge_rank", "first_click", "clicks", "n_links", "n_candidates"]
    rec = {"raw": np.ones((3, 12))}
    assert ns.features(rec).shape == (3, 12)
    with pytest.raises(ValueError):
        ns.features({"raw": np.ones((3, 13))})


def test_proposals_first_bilge_max_in_ranking_order():
    bilge = np.array([[0.1, 0.5, 0.5, 0.2], [0.9, 0.1, 0.9, 0.0], [0.1, 0.2, 0.3, 0.9]], dtype=np.float32)
    n_cand = np.array([4, 4, 3])
    assert ns.proposals(None, bilge, n_cand).tolist() == [1, 0, 2]  # ties -> earlier rank; beyond n_cand ignored


def test_decision_threshold_tie_gives_a0():
    assert ns.decide(np.array([0.2, 0.5, 0.5000001, 0.9])).tolist() == [0, 0, 1, 1]


def test_portable_tree_matches_sklearn(tmp_path):
    tree_mod = pytest.importorskip("sklearn.tree")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 12))
    y = (x[:, 2] + 0.3 * x[:, 9] > 0).astype(int)
    tree = tree_mod.DecisionTreeClassifier(max_depth=3, random_state=0).fit(x, y, sample_weight=rng.random(500))
    f = tmp_path / "C.json"
    f.write_text(json.dumps(ns.tree_to_dict(tree)), encoding="utf-8")
    d = json.loads(f.read_text(encoding="utf-8"))
    xt = rng.normal(size=(300, 12))
    assert np.allclose(ns.tree_proba(d, xt), tree.predict_proba(xt)[:, 1])
    assert np.array_equal(ns.decide(ns.tree_proba(d, xt)), tree.predict(xt))


def test_lightgbm_save_reload_same_decisions(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2000, 12))
    y = (x[:, 0] - x[:, 4] + rng.normal(scale=0.5, size=2000) > 0).astype(np.float32)
    params = dict(ns.PARAMS, num_threads=1, min_data_in_leaf=20)
    booster = lgb.train(params, lgb.Dataset(x, label=y, weight=ns.task_weights(np.arange(2000) // 7, 7.0)), 20)
    f = tmp_path / "B.txt"
    booster.save_model(str(f))
    again = lgb.Booster(model_file=str(f))
    assert np.array_equal(ns.decide(booster.predict(x)), ns.decide(again.predict(x, num_threads=1)))


def test_saved_models_reload_identically_if_present():
    """The five session 19 models (local data only): disk decisions equal on repeated loads."""
    pytest.importorskip("lightgbm")
    try:
        models = ns.out_dir() / "models"
    except Exception:  # no local data root
        pytest.skip("no local data")
    if not all((models / f).exists() for f in ("B.txt", "B_prime.txt", "C0.json", "C1.json", "C2.json")):
        pytest.skip("session 19 models not present")
    x = np.random.default_rng(2).normal(size=(1000, 12)) * [1, .3, .5, .2, .2, .2, 3, 3, 1, 30, 300, 3]
    x[:, 10] = np.abs(x[:, 10])
    for m in ns.MODELS:
        assert np.array_equal(ns.decide(ns.predict(m, x)), ns.decide(ns.predict(m, x)))
