"""Session 20A: metrics, seed averaging, target mapping, zero denominators, first loss, common wins, resume keys."""
import numpy as np
import pytest

import nav_four_agents as fa


def test_game_metrics_losses_are_zero_and_heavy():
    m = fa.game_metrics([True, True, True, False, True], [2, 3, 2, 4, 2], [2, 4, 3, 100, 13])
    assert m["spl"].tolist() == pytest.approx([1.0, 0.75, 2 / 3, 0.0, 2 / 13])
    assert m["optimal0"].tolist() == [1, 0, 0, 0, 0]
    assert m["optimal1"].tolist() == [1, 1, 1, 0, 0]
    assert m["heavy"].tolist() == [0, 0, 0, 1, 1]  # a loss, and a win with 11 extra clicks
    assert np.isnan(m["extra"][3]) and m["extra"][4] == 11
    with pytest.raises(ValueError):
        fa.game_metrics([True], [0], [1])


def test_strata_equal_weight_and_seed_mean_within_task():
    # two targets x four strata; three versions averaged within the task first
    d0 = np.array([2, 3, 4, 5, 2, 3, 4, 6])
    strata = fa.stratum_labels(d0)
    t_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    versions = [np.array([1, 0, 0, 0, 1, 1, 0, 0.]), np.array([1, 1, 0, 0, 1, 1, 0, 0.]),
                np.array([0, 1, 0, 0, 1, 1, 0, 1.])]
    task = np.mean(versions, axis=0)
    point, reps, per = fa.strata_mean(task, strata, t_idx, 2, fa.draws(2, reps=50))
    assert per["2"] == pytest.approx((2 / 3 + 1) / 2) and per["5+"] == pytest.approx((0 + 1 / 3) / 2)
    assert point == pytest.approx(np.mean([per[s] for s in fa.STRATA]))
    # a draw with only target 1 gives target 1's value
    w = np.array([[0.0, 2.0]])
    _p, r, _ = fa.strata_mean(task, strata, t_idx, 2, w)
    assert r[0] == pytest.approx(np.mean(task[4:]))


def test_draws_match_sequential_generator():
    w = fa.draws(7, reps=5, seed=0)
    rng = np.random.default_rng(0)
    seq = np.stack([np.bincount(rng.integers(0, 7, 7), minlength=7) for _ in range(5)])
    assert np.array_equal(w, seq) and np.all(w.sum(axis=1) == 7)


def test_task_weighted_ratio_target_mapping_and_empty_draws():
    correct = np.array([1, 0, 1, 1, 0.])
    task = np.array([10, 10, 11, 12, 12])
    t_idx = np.array([0, 0, 0, 2, 2])  # target 1 has no rows
    w = np.array([[1.0, 0, 1], [0, 3, 0], [2, 0, 0]])
    point, reps, empty, n_tasks = fa.task_weighted_ratio(correct, task, t_idx, 3, w)
    assert n_tasks == 3 and point == pytest.approx((0.5 + 1 + 0.5) / 3)
    assert reps[0] == pytest.approx(point) and np.isnan(reps[1]) and empty == 1
    assert reps[2] == pytest.approx(0.75)
    p0, r0, e0, n0 = fa.task_weighted_ratio(np.array([]), np.array([]), np.array([], int), 3, w)
    assert np.isnan(p0) and np.isnan(r0).all() and e0 == 3 and n0 == 0


def test_win_split_common_wins():
    s = fa.win_split([1, 1, 0, 0, 1], [1, 0, 1, 0, 1], [3, 5, 100, 100, 4], [2, 100, 6, 100, 6])
    assert (s["both_won"], s["only_a"], s["only_b"], s["both_lost"]) == (2, 1, 1, 1)
    assert s["common_click_diff_mean"] == pytest.approx(-0.5)


def _states(rows):
    cols = ("version", "game", "clicks", "d", "agree", "a0_ok", "a1_ok", "pool_ok", "action", "valid_ok")
    return {c: np.array([r[i] for r in rows]) for i, c in enumerate(cols)}


def test_first_loss_classes_prefix_and_auto_decisions():
    d0 = np.array([3, 3, 3, 3, 3])
    st = _states([
        # game 0: optimal step, then wrong choice with one optimal proposal (policy error at d = 2)
        (0, 0, 0, 3, 0, 1, 0, 1, 0, 1), (0, 0, 1, 2, 0, 1, 0, 1, 1, 1),
        # game 1: agreement on a non-optimal proposal, optimum inside the top 10 (automatic, not a policy error)
        (0, 1, 0, 3, 1, 0, 0, 1, 0, 1),
        # game 2: disagreement, neither proposal optimal, optimum in the top 10
        (0, 2, 0, 3, 0, 0, 0, 1, 1, 1),
        # game 3: no optimal candidate in the top 10; a later error off the prefix is ignored
        (0, 3, 0, 3, 0, 0, 0, 0, 0, 1), (0, 3, 1, 3, 0, 1, 0, 1, 1, 1),
        # game 4: never deviates (the automatic final click is not a state)
        (0, 4, 0, 3, 0, 1, 0, 1, 0, 1), (0, 4, 1, 2, 1, 1, 1, 1, 0, 1),
    ])
    f = fa.first_loss(st, d0)
    assert f["losses"] == {0: (1, 2, "wrong_choice"), 1: (0, 3, "outside_proposals_agreement"),
                           2: (0, 3, "outside_proposals_disagreement"), 3: (0, 3, "outside_h1")}
    assert f["at_risk"] == {3: 5, 2: 2}
    st2 = _states([(1, 0, 0, 3, 0, 0, 0, 0, 0, 0)])
    assert fa.first_loss(st2, d0)["losses"] == {1_000_000: (0, 3, "no_valid_optimum")}


def test_chunk_plan_whole_targets_and_check_chunk_keys():
    targets = np.repeat(np.arange(120), 4)
    plan = fa.chunk_plan(targets)
    assert [len(c) for c in plan] == [200, 200, 80]
    assert np.array_equal(np.concatenate(plan), np.arange(480))
    tasks = np.array([0, 1])
    games = np.zeros((2, len(fa.GAME_FIELDS)), dtype=np.int64)
    games[:, 1] = tasks
    games[:, 0] = 1
    games[:, 6] = [1, 0]
    keys = np.zeros((2, 10), dtype=np.int32)
    keys[0, 7], keys[0, 9] = 0, 1  # one disagreement, a1
    keys[1, 7], keys[1, 9] = 1, -1
    ok = {"games": games, "keys": keys, "p": np.array([0.7])}
    fa.check_chunk(ok, "C1", tasks)
    with pytest.raises(ValueError):
        fa.check_chunk(ok, "C2", tasks)  # wrong version key
    with pytest.raises(ValueError):
        fa.check_chunk(ok | {"p": np.array([0.5])}, "C1", tasks)  # p = 0.5 must give a0
    with pytest.raises(ValueError):
        fa.check_chunk(ok, "C1", np.array([0, 2]))  # wrong task keys


def test_selector_decide_threshold_and_non_finite():
    models = {"C0": {"children_left": [-1], "children_right": [-1], "feature": [-2], "threshold": [-2.0],
                     "value": [[1.0, 1.0]], "classes": [0, 1]}}  # p = 0.5 everywhere
    decide = fa.selector_decide(models, "C0")
    assert decide(np.zeros(12)) == (0, 0.5)
    with pytest.raises(ValueError):
        decide(np.r_[np.nan, np.zeros(11)])


class _Scores:
    def __init__(self, scores):
        self.s = scores

    def title_scores(self, links, target, current, step):
        return np.array([self.s.get(int(v), 0.0) for v in links], dtype=np.float64)


def _world(n, edges, n4, bilge):
    from graph import Graph

    e = np.array(edges)
    return {"graph": Graph.from_edges(n, e[:, 0], e[:, 1]), "ranking": _Scores(n4), "bilge": _Scores(bilge),
            "phase4": _Scores({}), "intro_indptr": np.zeros(n + 1, np.int64), "intro_indices": np.zeros(0, np.int32)}


def test_play_tasks_decision_single_candidate_and_automatic_target():
    # 0 -> 1, 2 ; 1 -> 3 ; 2 -> 3 ; 3 -> 4 (target)
    world = _world(5, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)], {1: 2.0, 2: 1.0}, {1: 0.1, 2: 0.9})
    seen = []

    def decide(raw):
        seen.append(raw)
        return 1, 0.9

    arr = fa.play_tasks(world, decide, 0, [0], [0], [4])
    games, keys = arr["games"], arr["keys"]
    assert games[0, 2] == 1 and games[0, 4] == 3  # 0 -> 2 (a1), 2 -> 3 (single candidate), 3 -> 4 automatic
    assert keys[:, 7].tolist() == [0, 1] and keys[0, 9] == 1 and keys[1, 9] == -1
    assert len(seen) == 1 and arr["p"].tolist() == [0.9] and len(arr["latency"]) == 1
    assert arr["label_d_current"].tolist() == [3, 2]
    assert not any(k.startswith("r1_") for k in arr)


def test_play_tasks_bilge_tie_is_an_agreement():
    world = _world(5, [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)], {1: 2.0, 2: 1.0}, {1: 0.5, 2: 0.5})
    arr = fa.play_tasks(world, lambda raw: pytest.fail("no decision expected"), 0, [0], [0], [4])
    assert arr["keys"][0, 7] == 1 and arr["games"][0, 6] == 0  # a1 = a0 on the tie: no policy step
    assert arr["path_nodes"].tolist() == [0, 1, 3, 4]


@pytest.mark.parametrize("target, reached", [(100, 1), (101, 0)])
def test_play_tasks_click_limit(target, reached):
    """A chain: the target reached with the 100th click wins; one more node loses on the budget."""
    n = 110
    world = _world(n, [(i, i + 1) for i in range(n - 1)], {}, {})
    arr = fa.play_tasks(world, lambda raw: pytest.fail("no decision expected"), 0, [0], [0], [target])
    assert arr["games"][0, 2] == reached and arr["games"][0, 4] == 100


def test_play_resume_keeps_done_chunks_adopts_orphans_and_stops_on_changed_files(tmp_path, monkeypatch):
    """stage_play with a fake executor: a re-run plays nothing, an unlisted chunk file is checked and adopted, a
    listed chunk whose file changed stops the run."""
    import concurrent.futures as cf

    played = []

    class FakePool:
        def __init__(self, workers, initializer=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, task):
            f = cf.Future()
            f.set_result(fn(task))
            return f

    def fake_chunk(task):
        agent, c, games, starts, targets = task
        played.append((agent, c))
        n = len(games)
        g = np.zeros((n, len(fa.GAME_FIELDS)), dtype=np.int64)
        g[:, 0], g[:, 1] = fa.VERSION[agent], games
        keys = np.zeros((n, 10), dtype=np.int32)
        keys[:, 7], keys[:, 9] = 1, -1
        return agent, c, {"games": g, "keys": keys, "p": np.zeros(0)}, 0.1, 1.0, 0.0

    targets = np.repeat(np.arange(60), 4)
    monkeypatch.setattr(fa, "out_dir", lambda: tmp_path)
    monkeypatch.setattr(fa, "_check_plan", lambda: None)
    monkeypatch.setattr(fa, "selection", lambda: {"starts": np.arange(240), "targets": targets,
                                                  "d0": np.full(240, 2)})
    monkeypatch.setattr(fa, "_play_chunk", fake_chunk)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", FakePool)
    fa.stage_play(1)
    assert len(played) == len(fa.AGENTS) * 2
    played.clear()
    fa.stage_play(1)  # resume: everything is done
    assert played == []
    import json

    m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert m["complete"] and len(m["runs"]) == 2
    del m["chunks"]["B_chunk01"]  # an interrupted run: the file was written, the manifest was not
    (tmp_path / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    fa.stage_play(1)
    m = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert played == [] and m["chunks"]["B_chunk01"]["adopted"] is True
    np.savez_compressed(tmp_path / "chunks" / "C2_chunk00.npz", games=np.zeros((1, 11)))  # a changed file
    with pytest.raises(SystemExit):
        fa.stage_play(1)
