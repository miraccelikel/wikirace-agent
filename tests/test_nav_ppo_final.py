"""Decision logic and safety of the one-off final test (nav_ppo_final) on synthetic data; no set is opened and
nothing is played."""
import numpy as np
import pytest

import nav_ppo_final as fin
from nav_metrics import stratum, target_bootstrap


def balanced(n_targets: int):
    targets = np.repeat(np.array([f"t{i:04d}" for i in range(n_targets)]), 4)
    d = np.tile(np.array([2, 3, 4, 5]), n_targets)
    return targets, d


def run(reached, clicks):
    return {"reached": np.asarray(reached, bool), "clicks": np.asarray(clicks)}


def test_target_matrix_and_layout_errors():
    targets, d = balanced(3)
    m = fin.target_matrix(np.arange(12.0), stratum(d), targets)
    assert m.shape == (3, 4) and m[1].tolist() == [4, 5, 6, 7]
    with pytest.raises(ValueError, match="one game per stratum"):
        fin.target_matrix(np.arange(11.0), stratum(d[:-1]), targets[:-1])


def test_cluster_draws_match_target_bootstrap():
    targets, d = balanced(40)
    rng = np.random.default_rng(5)
    diff = rng.normal(0.05, 0.3, len(d))
    m = fin.target_matrix(diff, stratum(d), targets)
    draws = fin.cluster_draws({k: m for k in fin.WEIGHTS}, fin.WEIGHTS, 300, seed=7)
    ref = target_bootstrap(diff, d, targets, 300, seed=7)
    for name in fin.WEIGHTS:
        assert np.percentile(draws[name], 2.5) == pytest.approx(ref[name][1], abs=1e-12)
        assert np.percentile(draws[name], 97.5) == pytest.approx(ref[name][2], abs=1e-12)


def test_one_sided_p_and_holm_step_down():
    assert fin.one_sided_p(np.array([1.0, 2.0, -1.0, 0.0])) == pytest.approx(3 / 5)
    # limits for alpha 0.025 and three hypotheses: 0.025/3, 0.025/2, 0.025
    out = fin.holm({"a": 0.02, "b": 0.012, "c": 0.008}, 0.025)
    assert all(v["rejected"] for v in out.values())
    assert [out[k]["limit"] for k in "cba"] == pytest.approx([0.025 / 3, 0.0125, 0.025])
    out = fin.holm({"a": 0.2, "b": 0.0001, "c": 0.001}, 0.025)  # the largest p is kept
    assert out["b"]["rejected"] and out["c"]["rejected"] and not out["a"]["rejected"]
    out = fin.holm({"a": 0.001, "b": 0.013, "c": 0.014}, 0.025)  # b fails at 0.0125: c is kept although <= 0.025
    assert out["a"]["rejected"] and not out["b"]["rejected"] and not out["c"]["rejected"]
    out = fin.holm({"a": 0.0084, "b": 0.0085, "c": 0.0086}, 0.025)  # smallest above 0.025/3: nothing rejected
    assert not any(v["rejected"] for v in out.values())


def test_primary_decision_passes_and_fails():
    targets, d = balanced(200)
    n = len(d)
    n4 = run(np.ones(n), d + 1)  # always won with one extra click
    better = run(np.ones(n), d)  # always optimal
    out = fin.primary_decision(n4, [better] * 3, d, targets, n_boot=200)
    assert out["verdict"] == "passed" and out["spl"]["lower"] > 0 and out["success"]["lower"] == 0
    assert out["at_least_003"]  # the SPL gain is exact (no variance across targets) and above 0.03
    same = fin.primary_decision(n4, [n4] * 3, d, targets, n_boot=200)
    assert same["verdict"] == "not_passed" and same["spl"]["lower"] == pytest.approx(0, abs=1e-15)  # 0 fails
    reached = np.ones(n)
    reached[::20] = 0  # 5% losses everywhere: success lower bound below -0.02
    lossy = run(reached, np.where(reached, d, 100))
    out = fin.primary_decision(n4, [lossy] * 3, d, targets, n_boot=200)
    assert not out["success"]["passed"] and out["verdict"] == "not_passed"


def test_secondary_family_uses_the_right_contrasts():
    targets, d = balanced(200)
    n = len(d)
    rng = np.random.default_rng(0)
    n4 = run(np.ones(n), d + 2)
    thr = run(np.ones(n), d + 1)
    ppo = run(np.ones(n), np.where(d >= 4, d, d + 2) + (rng.random(n) < 0.1))  # gains only on far tasks
    out = fin.secondary_family(n4, [ppo] * 3, thr, d, targets, n_boot=500, seed=1)
    assert out["far"]["estimate"] > 0 and out["interaction"]["estimate"] > 0 and out["far"]["rejected"]
    assert set(out) == {"far", "interaction", "vs_threshold"} and all(0 < v["p"] <= 1 for v in out.values())


def test_run_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(fin, "out_dir", lambda: tmp_path)

    class Args:
        workers, resume = 1, False

    (tmp_path / "parts").mkdir()
    with pytest.raises(SystemExit, match="already started"):
        fin.stage_precheck(Args)
    (tmp_path / "registration.json").write_text("{}")
    (tmp_path / "active.lock").write_text("pid 1")
    with pytest.raises(FileExistsError):
        fin.stage_run(Args)
    (tmp_path / "results.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match="already been played"):
        fin.stage_run(Args)
    (tmp_path / "decision.json").write_text("{}")
    with pytest.raises(SystemExit, match="already exists"):
        fin.stage_report(Args)
