"""Synthetic tests of the P5 power helpers (no project data)."""
import numpy as np
import pytest

pytest.importorskip("lightgbm")

import nav_v2_decision as vd  # noqa: E402


def test_mde_and_power_agree():
    se = 0.004
    e = vd.mde(se)
    assert np.isclose(vd.power_of(e, se), 0.8, atol=0.002)
    assert np.isclose(vd.mde(se, 0.9) / se, 1.959963984540054 + 1.2815515655446004)
    assert vd.power_of(0.0, se) == pytest.approx(0.05, abs=1e-6)


def test_interaction_se_limits():
    assert vd.se_interaction(1.0, 1.0, 0.0) == pytest.approx(np.sqrt(2))
    assert vd.se_interaction(1.0, 1.0, 1.0) == pytest.approx(0.0, abs=1e-12)
    assert vd.se_interaction(2.0, 1.0, 0.5) == pytest.approx(np.sqrt(3))


def test_scaling_and_targets_needed_consistent():
    se800 = 0.005
    assert vd.scale_se(se800, 800, 3200) == pytest.approx(0.0025)
    n = vd.targets_needed(se800, 800, 0.01)
    assert vd.mde(vd.scale_se(se800, 800, n)) <= 0.01 < vd.mde(vd.scale_se(se800, 800, n - 1))


def test_seed_se_and_margin_power():
    assert vd.seed_se([0.0, 0.01, 0.02], 1) == pytest.approx(0.01)
    assert vd.seed_se([0.0, 0.01, 0.02], 4) == pytest.approx(0.005)
    # true difference exactly at the margin: the lower bound clears it 2.5% of the time
    assert vd.margin_power(0.02, 0.005, -0.02) == pytest.approx(0.025, abs=1e-6)
    assert vd.margin_power(0.02, 0.005) > 0.97


def test_bootstrap_se_of_difference_of_differences_matches_reps():
    import nav_four_agents as fa

    rng = np.random.default_rng(3)
    n_t = 50
    t_idx = np.repeat(np.arange(n_t), 4)
    strata = np.tile(np.array(["2", "3", "4", "5+"]), n_t)
    w = fa.draws(n_t, reps=300)
    a, b, c, d = (rng.random(200) for _ in range(4))
    _, r1, _ = fa.strata_mean(a - b, strata, t_idx, n_t, w)
    _, r2, _ = fa.strata_mean(c - d, strata, t_idx, n_t, w)
    _, r12, _ = fa.strata_mean((a - b) - (c - d), strata, t_idx, n_t, w)
    rho = np.corrcoef(r1, r2)[0, 1]
    assert np.allclose(r12, r1 - r2)  # linear in the per-task values with shared draws
    assert r12.std(ddof=1) == pytest.approx(vd.se_interaction(r1.std(ddof=1), r2.std(ddof=1), rho), rel=1e-9)
