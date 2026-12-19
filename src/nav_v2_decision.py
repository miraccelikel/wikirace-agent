"""P5 power scenarios for the second-generation protocol (session 21). CPU only, no new games.

Surrogate variances come from the recorded selection games (20A: A, B, B', C0-C2, D0-D2; 20C: G). Every contrast is
the per-game metric averaged within the task (agent versions together), the four d0 strata equal, and 800 targets
resampled with their four tasks (2,000 shared draws, seed 0), as in 20A. Nothing here estimates an untrained PPO or
N4+ result: the scenarios only say which effect sizes a paired design of a given size could detect.

    python -m nav_v2_decision power     # -> v2_local/21/power.json
"""
import argparse
import json
import sys
import time
from math import ceil
from pathlib import Path

import numpy as np

import nav_dagger as nd
import nav_four_agents as fa
from nav_r0_pools import sha256, write_json

OUT = ("v2_local", "21")
Z_ALPHA = 1.959963984540054  # two-sided 5%
Z_POWER = {0.8: 0.8416212335729143, 0.9: 1.2815515655446004}
RHOS = (0.0, 0.25, 0.5, 0.75)
EFFECTS = (0.005, 0.01, 0.02, 0.03)
TARGETS = (800, 1600, 3000)
METRICS = ("success", "spl", "optimal0", "optimal1")


def out_dir() -> Path:
    return fa.nav_dir().joinpath(*OUT)


# ---------------------------------------------------------------- pure helpers

def mde(se: float, power: float = 0.8) -> float:
    """Smallest true difference a two-sided 5% z-test detects with the given power."""
    return (Z_ALPHA + Z_POWER[power]) * se


def power_of(effect: float, se: float) -> float:
    """Two-sided 5% z-test power for a true difference `effect` (normal approximation)."""
    from math import erf, sqrt

    phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))  # noqa: E731
    return phi(abs(effect) / se - Z_ALPHA) + phi(-abs(effect) / se - Z_ALPHA)


def margin_power(margin: float, se: float, true_diff: float = 0.0) -> float:
    """P(lower end of the two-sided 95% interval > -margin) for a true difference (normal approximation)."""
    from math import erf, sqrt

    return 0.5 * (1 + erf(((true_diff + margin) / se - Z_ALPHA) / sqrt(2)))


def se_interaction(se_a: float, se_b: float, rho: float) -> float:
    """SE of G_a - G_b measured on the same targets with correlation rho between the two estimates."""
    return float(np.sqrt(se_a ** 2 + se_b ** 2 - 2 * rho * se_a * se_b))


def scale_se(se: float, n_from: int, n_to: int) -> float:
    """Target-bootstrap SE scales with 1 / sqrt(targets) for the same design."""
    return se * np.sqrt(n_from / n_to)


def targets_needed(se_ref: float, n_ref: int, effect: float, power: float = 0.8) -> int:
    """Targets (with four tasks each) for MDE = effect, from a reference SE at n_ref targets."""
    return int(ceil(n_ref * ((Z_ALPHA + Z_POWER[power]) * se_ref / effect) ** 2))


def seed_se(per_seed_points, k: int) -> float:
    """Between-training-seed SD of a contrast over k fresh seeds, from per-seed point estimates (descriptive)."""
    return float(np.std(np.asarray(per_seed_points, float), ddof=1) / np.sqrt(k))


# ---------------------------------------------------------------- records

def _metrics(sel, reached, clicks) -> dict:
    return fa.game_metrics(reached, sel["d0"], clicks)


def load_all() -> dict:
    sel = fa.selection()
    agents = {"A": [fa.load_a(sel)], "B": [fa.load_agent("B", sel)], "B_prime": [fa.load_agent("B_prime", sel)],
              "C": [fa.load_agent(f"C{s}", sel) for s in (0, 1, 2)]}
    d = fa.load_d(sel)
    agents["D"] = [{"reached": d["reached"][s], "clicks": d["clicks"][s]} for s in (0, 1, 2)]
    choice = json.loads((nd.out_dir() / "selection_choice.json").read_text(encoding="utf-8"))
    r = int(choice["chosen"])
    g = nd.load_chunks("selection", r, r, len(nd.task_sets()["selection"]["chunks"]))
    order = np.argsort(g["games"][:, 1], kind="stable")
    agents["G"] = [{"reached": g["games"][order, 2].astype(bool), "clicks": g["games"][order, 4].astype(np.int64)}]
    return {"sel": sel, "metrics": {a: [_metrics(sel, v["reached"], v["clicks"]) for v in vs]
                                    for a, vs in agents.items()}}


def stage_power() -> None:
    started = time.perf_counter()
    out_dir().mkdir(parents=True, exist_ok=True)
    if (out_dir() / "power.json").exists():
        raise FileExistsError(out_dir() / "power.json")
    data = load_all()
    sel, m = data["sel"], data["metrics"]
    targets = np.unique(sel["targets"])
    t_idx = np.searchsorted(targets, sel["targets"])
    strata = fa.stratum_labels(sel["d0"])
    n_t = len(targets)
    w = fa.draws(n_t)

    def per_task(agent, k, versions=None):
        vs = m[agent] if versions is None else [m[agent][i] for i in versions]
        return np.mean([v[k] for v in vs], axis=0)

    def contrast(values):
        point, reps, _ = fa.strata_mean(values, strata, t_idx, n_t, w)
        return point, reps

    pairs = {"D-B": ("D", None, "B", None), "G-B": ("G", None, "B", None), "D-G": ("D", None, "G", None),
             "D-C": ("D", None, "C", None), "C-B_prime": ("C", None, "B_prime", None), "D-A": ("D", None, "A", None),
             **{f"D{s}-B": ("D", [s], "B", None) for s in (0, 1, 2)}}
    rec: dict = {"targets": n_t, "tasks": int(len(sel["d0"])), "bootstrap": {"reps": int(w.shape[0]), "seed": 0},
                 "contrasts": {}, "placebo_interaction": {}, "scenarios": {}}
    reps_of = {}
    for name, (a, va, b, vb) in pairs.items():
        rec["contrasts"][name] = {}
        for k in METRICS:
            point, reps = contrast(per_task(a, k, va) - per_task(b, k, vb))
            reps_of[(name, k)] = reps
            rec["contrasts"][name][k] = {"point": point, "se": float(reps.std(ddof=1)), "ci95": fa.ci(reps)}
    # an I-like difference of differences with no ranker change: (D - B) - (C - B'), both rows on the same tasks
    for k in METRICS:
        point, reps = contrast((per_task("D", k) - per_task("B", k)) - (per_task("C", k) - per_task("B_prime", k)))
        r1, r2 = reps_of[("D-B", k)], reps_of[("C-B_prime", k)]
        rec["placebo_interaction"][k] = {"point": point, "se": float(reps.std(ddof=1)), "ci95": fa.ci(reps),
                                         "rho_reps": float(np.corrcoef(r1, r2)[0, 1])}
    # scenarios for I = G(N4+) - G(N4), G(R) = SPL(PPO, R) - SPL(B, R), both G with the D - B SE
    for k in ("spl", "success"):
        se_g = rec["contrasts"]["D-B"][k]["se"]
        seeds = [rec["contrasts"][f"D{s}-B"][k]["point"] for s in (0, 1, 2)]
        sd_seed = float(np.std(seeds, ddof=1))
        rows = []
        for rho in RHOS:
            for n in TARGETS:
                se_task = scale_se(se_interaction(se_g, se_g, rho), n_t, n)
                for k_seeds in (3, 5):
                    se_tot = float(np.sqrt(se_task ** 2 + 2 * (sd_seed ** 2) / k_seeds))
                    rows.append({"rho": rho, "targets": n, "seeds_per_arm": k_seeds, "se_tasks_only": se_task,
                                 "mde80_tasks_only": mde(se_task), "se_with_seeds": se_tot,
                                 "mde80_with_seeds": mde(se_tot), "mde90_with_seeds": mde(se_tot, 0.9),
                                 "power_with_seeds": {str(e): power_of(e, se_tot) for e in EFFECTS}})
        need = {str(rho): {str(e): targets_needed(se_interaction(se_g, se_g, rho), n_t, e) for e in EFFECTS}
                for rho in RHOS}
        rec["scenarios"][k] = {"se_G_800": se_g, "seed_points_D_s_minus_B": seeds, "seed_sd": sd_seed,
                               "rows": rows, "targets_needed_tasks_only_80": need}
    # absolute protection: new - v1 success lower bound >= -0.02, SPL lower bound > 0 (surrogate SE: D - B)
    se_s, se_spl = rec["contrasts"]["D-B"]["success"]["se"], rec["contrasts"]["D-B"]["spl"]["se"]
    rec["absolute_vs_v1"] = {
        str(n): {"se_success": scale_se(se_s, n_t, n), "se_spl": scale_se(se_spl, n_t, n),
                 "success_margin_power_if_equal": margin_power(0.02, scale_se(se_s, n_t, n)),
                 "spl_mde80": mde(scale_se(se_spl, n_t, n))}
        for n in TARGETS}
    rec["inputs"] = {"20A_manifest": sha256(fa.out_dir() / "manifest.json"),
                     "20C_manifest": sha256(nd.out_dir() / "manifest.json"),
                     "20C_choice": sha256(nd.out_dir() / "selection_choice.json"),
                     "d_records": {f"seed{s}": sha256(fa.nav_dir() / "ppo_pilot_v1" / "selection" /
                                                      f"seed{s}_full.npz") for s in (0, 1, 2)}}
    rec["seconds"] = round(time.perf_counter() - started, 1)
    rec["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec["code_sha256"] = sha256(Path(__file__).resolve())
    write_json(out_dir() / "power.json", json.loads(json.dumps(rec, default=float)))
    print(f"Saved {out_dir() / 'power.json'}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("power",))
    parser.parse_args(argv)
    stage_power()


if __name__ == "__main__":
    sys.exit(main())
