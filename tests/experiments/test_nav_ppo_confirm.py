"""Safety and decision logic of the one-off confirmation (nav_ppo_confirm) on synthetic data; no set is opened and
nothing is played."""
import hashlib

import numpy as np
import pytest

import nav_ppo_confirm as conf
from nav_metrics import task_id

STRATA = np.array(["2", "3", "4", "5+"])


def balanced(n_targets: int = 50):
    """n_targets targets x strata 2/3/4/5 (d0 = 2..5), one task each."""
    targets = np.repeat(np.arange(1000, 1000 + n_targets), 4)
    d = np.tile(np.array([2, 3, 4, 5]), n_targets)
    starts = np.arange(len(targets))
    return starts, targets, d, np.tile(STRATA, n_targets)


def run(reached, clicks, reason=None, steps=None):
    reached = np.asarray(reached, bool)
    return {"reached": reached, "clicks": np.asarray(clicks), "reason": np.where(reached, 0, 1) if reason is None
            else np.asarray(reason), "policy_steps": np.zeros(len(reached), int) if steps is None else steps}


def test_verify_file_refuses_wrong_path_and_hash(tmp_path):
    good = tmp_path / "confirmation.npz"
    good.write_bytes(b"frozen")
    other = tmp_path / "other.npz"
    other.write_bytes(b"frozen")
    sha = hashlib.sha256(b"frozen").hexdigest()
    assert conf.verify_file(good, good, sha) == b"frozen"
    with pytest.raises(PermissionError, match="refused path"):
        conf.verify_file(other, good, sha)
    with pytest.raises(PermissionError, match="SHA-256"):
        conf.verify_file(good, good, "0" * 64)


def test_rerun_and_concurrency_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(conf, "out_dir", lambda: tmp_path)

    class Args:
        workers, resume = 1, False

    (tmp_path / "run.lock").write_text("{}")
    with pytest.raises(SystemExit, match="already started"):
        conf.stage_precheck(Args)
    (tmp_path / "registration.json").write_text("{}")
    (tmp_path / "active.lock").write_text("pid 1")
    with pytest.raises(FileExistsError):
        conf.stage_run(Args)
    (tmp_path / "results.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match="already been played"):
        conf.stage_run(Args)
    assert (tmp_path / "active.lock").exists()  # another run's lock is never removed
    conf._save_part(tmp_path, "n4", 0, [[0, 1, 0, 2, 2, 0, 0, 0, 0, -1]])
    with pytest.raises(RuntimeError, match="already exists"):
        conf._save_part(tmp_path, "n4", 0, [[0, 1, 0, 2, 2, 0, 0, 0, 0, -1]])


def test_resume_only_fills_never_dispatched_chunks():
    chunks = [("n4", 0), ("n4", 50), ("ppo_full_seed0", 0)]
    journal = [{"event": "start", "policy": "n4", "chunk": 0}, {"event": "done", "policy": "n4", "chunk": 0}]
    assert conf.pending_chunks(journal, chunks) == [("n4", 50), ("ppo_full_seed0", 0)]
    journal.append({"event": "start", "policy": "n4", "chunk": 50})
    with pytest.raises(RuntimeError, match="without a saved result"):
        conf.pending_chunks(journal, chunks)


def test_set_integrity_checks():
    starts, targets, d, strata = balanced(5)
    out = conf.check_set(starts, targets, d, strata, n_targets=5)
    assert out["one_task_per_stratum"] and out["d_in_5plus"] == {"5": 5}
    with pytest.raises(ValueError, match="duplicate"):
        conf.check_set(np.r_[starts[:-1], starts[0]], np.r_[targets[:-1], targets[0]], d, strata, n_targets=5)
    with pytest.raises(ValueError, match="strata disagree"):
        conf.check_set(starts, targets, d, np.roll(strata, 1), n_targets=5)
    d_bad, strata_bad = d.copy(), strata.copy()
    d_bad[1], strata_bad[1] = 2, "2"  # target 0 gets two d = 2 tasks and no d = 3 task
    with pytest.raises(ValueError, match="one task per stratum"):
        conf.check_set(starts, targets, d_bad, strata_bad, n_targets=5)
    with pytest.raises(ValueError, match="expected"):
        conf.check_set(starts[:-1], targets[:-1], d[:-1], strata[:-1], n_targets=5)


def test_alignment_by_task_id_not_row_order():
    ids = np.array([task_id(s, 9) for s in range(6)])
    order = np.array([3, 0, 5, 1, 4, 2])
    assert np.array_equal(ids[order][conf.align(ids, ids[order])], ids)
    with pytest.raises(ValueError, match="missing"):
        conf.align(ids, ids[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        conf.align(ids, np.concatenate([ids[:-1], ids[:1]]))


def test_seed_average_within_tasks_and_equal_strata():
    _, _, d, _ = balanced(50)
    n = len(d)
    n4 = run(np.ones(n), d)  # optimal everywhere: SPL 1
    lose_far = np.where(d == 5, 0, 1)
    ppo = [run(np.ones(n), d), run(np.ones(n), d), run(lose_far, np.where(lose_far, d, 100))]
    out = conf.decide(n4, ppo, d)
    # only stratum 5+ loses 1/3 of SPL and success: overall -1/12
    assert out["delta_spl"] == pytest.approx(-1 / 12) and out["delta_success"] == pytest.approx(-1 / 12)
    assert out["verdict"] == "not_passed" and out["tasks_per_stratum"] == {"2": 50, "3": 50, "4": 50, "5+": 50}


def test_zero_decision_games_and_success_on_the_100th_click():
    _, _, d, _ = balanced(50)
    n = len(d)
    clicks = np.where(d == 2, 100, d)  # stratum 2 won on the 100th click
    games = run(np.ones(n), clicks, steps=np.zeros(n, int))  # forced clicks only, no policy decision
    m = conf.per_game(games["reached"], games["clicks"], d)
    assert m["success"].all() and m["spl"][d == 2] == pytest.approx(0.02)
    assert not m["optimal"][d == 2].any() and m["within1"][d > 2].all()
    out = conf.decide(run(np.ones(n), d), [games] * 3, d)
    assert out["delta_success"] == 0 and out["delta_spl"] == pytest.approx(-0.98 / 4)


def test_decision_boundaries():
    _, _, d, _ = balanced(50)  # 200 tasks: success bound = -0.02 * 3 * 200 = -12 wins
    n = len(d)
    same = conf.decide(run(np.ones(n), d), [run(np.ones(n), d)] * 3, d)
    assert same["delta_spl"] == 0 and not same["spl_condition"]["passed"] and same["verdict"] == "not_passed"

    def with_losses(k):
        reached = np.ones(n)
        reached[:k] = 0
        return run(reached, np.where(reached, d, 100))

    n4 = run(np.ones(n), np.where(d > 2, d + 1, d))  # N4 one click longer at d >= 3, so PPO gains SPL there
    exact = conf.decide(n4, [with_losses(4), with_losses(4), with_losses(4)], d)
    assert exact["success_condition"]["integer_check"]["value"] == -12
    assert exact["success_condition"]["passed"] and exact["delta_success"] == pytest.approx(-0.02)
    below = conf.decide(n4, [with_losses(4), with_losses(4), with_losses(5)], d)
    assert below["success_condition"]["integer_check"]["value"] == -13 and not below["success_condition"]["passed"]
    assert exact["delta_spl_exact"] != below["delta_spl_exact"]


def test_describe_kept_apart():
    _, _, d, _ = balanced(50)
    n = len(d)
    a = run(np.r_[np.ones(n - 4), np.zeros(4)], np.r_[d[:-4] + 1, np.full(4, 100)])
    out = conf.describe([a], d)
    assert out["median_extra_clicks_won"] == 1 and out["reasons_mean_per_run"]["budget"] == 4
    assert out["won_games"] == n - 4
