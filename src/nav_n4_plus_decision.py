"""Freezing H7 and H8 and the N4+ setup decision (P3.1, session 17). CPU only; no training, no selection data.

Session 16 (full embedding) was skipped by the user's decision after the session 15 pilot. The decision source is
session 14's inner validation (160 targets) and preregistration section 7:

    Delta(M) = 0.5 x [(R@10(M, 2) - R@10(N4, 2)) + (R@10(M, 3) - R@10(N4, 3))]   (task-weighted recall_at_10)

N4+ may be set up only if one model M in {H7, H8} has Delta(M) >= 0.020 AND the lower end of its 95% interval > 0,
both on the same model, on unrounded values. The interval is the recorded combined one (d2_d3_equal.paired), never
one built from the layer intervals. MRR, Recall@2, a d = 2 gain alone or the 18A +64 task rule do not enter.

    python -m nav_n4_plus_decision verify   # identities of 14, 15 and N4; the 15 threshold re-read (no rerun)
    python -m nav_n4_plus_decision decide   # the rule, an independent recomputation of the interval, records
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import nav_h7_h8 as h14
from nav_r0_pools import sha256, write_json

OUT = "17"
THRESHOLD = {"delta_min": 0.020, "ci_low_gt": 0.0, "layers": ("2", "3"), "metric": "recall_at_10",
             "aggregation": "task_weighted"}
FROZEN = {"n4": ("rankers_v1", "C_lambdarank.txt"), "h7": ("v2_local", "14", "models", "h7.txt"),
          "h8": ("v2_local", "14", "models", "h8.txt")}


# ---------------------------------------------------------------- pure helpers

def combined_delta(r2_m: float, r2_n4: float, r3_m: float, r3_n4: float) -> float:
    """Equal-weighted mean of the d = 2 and d = 3 differences to N4."""
    return 0.5 * ((r2_m - r2_n4) + (r3_m - r3_n4))


def setup_rule(delta: float, ci_low: float, t=THRESHOLD) -> dict:
    """Both conditions on one model, unrounded."""
    checks = {"delta": bool(delta >= t["delta_min"]), "ci_low": bool(ci_low > t["ci_low_gt"])}
    return {**checks, "passes": checks["delta"] and checks["ci_low"]}


def decide(per_model: dict) -> str:
    """per_model: model -> setup_rule result. Conditions of different models are never combined."""
    return "KOŞUL SAĞLANDI" if any(r["passes"] for r in per_model.values()) else "KOŞUL SAĞLANMADI"


def hit_at_k(scores: np.ndarray, correct: np.ndarray, offsets: np.ndarray, k: int = 10) -> np.ndarray:
    """Per state 1 if a correct candidate is in the first k by score (stable link order on ties), else 0."""
    out = np.zeros(len(offsets) - 1)
    for j in range(len(offsets) - 1):
        a, b = offsets[j], offsets[j + 1]
        top = np.argsort(-scores[a:b], kind="stable")[:k]
        out[j] = correct[a:b][top].any()
    return out


def model_file_info(text: str) -> dict:
    """Feature names and categorical columns from a LightGBM model file."""
    names = re.search(r"^feature_names=(.*)$", text, re.M).group(1).split()
    cat = re.search(r"^\[categorical_feature: (.*)\]$", text, re.M)
    return {"feature_names": names,
            "categorical": [names[int(i)] for i in cat.group(1).split(",") if i.strip()] if cat else []}


# ---------------------------------------------------------------- stages

def nav_dir() -> Path:
    return h14.out_dir().parents[1]


def out_dir() -> Path:
    return h14.out_dir().parent / OUT


def stage_verify() -> dict:
    from nav_ppo_confirm import N4_MODEL

    started = time.perf_counter()
    d14, d15 = h14.out_dir(), h14.out_dir().parent / "15"
    h14._check_settings()
    s14 = json.loads((d14 / "settings.json").read_text(encoding="utf-8"))
    t14 = json.loads((d14 / "training.json").read_text(encoding="utf-8"))
    f14 = json.loads((d14 / "features.json").read_text(encoding="utf-8"))
    e14 = json.loads((d14 / "edges.json").read_text(encoding="utf-8"))
    rec: dict = {"inputs": {f"14/{f}": sha256(d14 / f) for f in
                            ("settings.json", "training.json", "features.json", "edges.json", "edge_context.npy",
                             "inner_validation.json")}}
    rec["inputs"].update({f"15/{f}": sha256(d15 / f) for f in
                          ("settings.json", "check.json", "training.json", "inner_validation.json")})
    models = {}
    for m in ("h7_no_tv", "h7", "h8"):
        file = d14 / "models" / f"{m}.txt"
        info = model_file_info(file.read_text(encoding="utf-8"))
        models[m] = {"sha256": sha256(file), "sha_matches_training": sha256(file) == t14["models"][m]["sha256"],
                     "features_match_settings": info["feature_names"] == s14["settings"]["models"][m],
                     "categorical": info["categorical"],
                     "categorical_match_settings": info["categorical"] == [
                         c for c in s14["settings"]["categorical"] if c in s14["settings"]["models"][m]]}
    n4_file = nav_dir().joinpath(*FROZEN["n4"])
    n4_info = model_file_info(n4_file.read_text(encoding="utf-8"))
    models["n4"] = {"sha256": sha256(n4_file), "sha_matches_record": sha256(n4_file) == N4_MODEL[2],
                    "features_match_n4": n4_info["feature_names"] == list(h14.N4_FEATURES)}
    rec["models"] = models
    rec["features_14"] = {"complete": f14["complete"], "checks_total": f14["checks_total"],
                          "edge_context_sha_matches": e14["sha256"] == sha256(d14 / "edge_context.npy"),
                          "settings_sha_matches": f14["inputs"]["settings_sha256"] == sha256(d14 / "settings.json")}
    # session 15: the pilot's paired threshold, re-read from the records (no rerun)
    v15 = json.loads((d15 / "inner_validation.json").read_text(encoding="utf-8"))
    st15 = json.loads((d15 / "settings.json").read_text(encoding="utf-8"))["settings"]
    tr15 = json.loads((d15 / "training.json").read_text(encoding="utf-8"))
    ck15 = json.loads((d15 / "check.json").read_text(encoding="utf-8"))
    d2 = v15["layers"]["2"]["paired"]
    pilot = {}
    for model, arm in (("minilm", "h8_112_minilm"), ("bilge", "h8_112_bilge")):
        p = d2[f"{arm}-h8_112"]
        checks = {"delta_mrr_ok": p["mrr"]["diff"] >= st15["threshold"]["delta_mrr_min"],
                  "mrr_ci_low_ok": p["mrr"]["ci95"][0] > st15["threshold"]["mrr_ci_low_gt"],
                  "recall10_ci_low_ok": p["recall_at_10"]["ci95"][0] >= st15["threshold"]["recall10_ci_low_min"]}
        pilot[model] = {"base": "h8_112", "delta_mrr": p["mrr"]["diff"], "mrr_ci95": p["mrr"]["ci95"],
                        "delta_recall10": p["recall_at_10"]["diff"], "recall10_ci95": p["recall_at_10"]["ci95"],
                        **checks, "passes": all(checks.values()),
                        "recorded_passes": v15["decision"]["per_model"][model]["passes"]}
    rec["pilot_15"] = {"per_model": pilot, "recommendation": v15["decision"]["recommendation"],
                       "check_ok": ck15["ok"], "same_labels_and_weights": len(
                           {(a["labels_sha"], a["weights_sha"]) for a in tr15["arms"].values()}) == 1,
                       "layer_targets": {k: v["targets"] for k, v in v15["layers"].items()}}
    ok = (all(v.get("sha_matches_training", True) and v.get("features_match_settings", True)
              and v.get("categorical_match_settings", True) for v in models.values())
          and models["n4"]["sha_matches_record"] and models["n4"]["features_match_n4"]
          and f14["complete"] and not any(f14["checks_total"].values())
          and rec["features_14"]["edge_context_sha_matches"] and rec["features_14"]["settings_sha_matches"]
          and ck15["ok"] and not any(p["passes"] for p in pilot.values())
          and all(p["passes"] == p["recorded_passes"] for p in pilot.values()))
    rec["ok"] = bool(ok)
    rec["seconds"] = round(time.perf_counter() - started, 1)
    out_dir().mkdir(parents=True, exist_ok=True)
    write_json(out_dir() / "verify.json", rec)
    print(json.dumps({"ok": rec["ok"], "models": models, "pilot_15": pilot}, default=str)[:3000], flush=True)
    if not ok:
        raise SystemExit("input verification failed: no decision")
    return rec


def _independent_interval() -> dict:
    """Recompute the d2 + d3 recall@10 interval from the frozen models with code separate from session 14."""
    import lightgbm as lgb

    meta = h14.load_meta("inner")
    with np.load(h14.states_dir() / "sample.npz") as z:
        task_target = z["targets"]
    task = meta["task"].astype(np.int64)
    target = task_target[task]
    correct = meta["y_opt"].astype(bool)
    offsets = meta["offsets"]
    scores = {"n4": meta["n4"].astype(np.float64)}
    for m in ("h7", "h8"):
        b = lgb.Booster(model_file=str(h14.out_dir() / "models" / f"{m}.txt"))
        cols = [h14.ALL_FEATURES.index(f) for f in h14.MODELS[m]]
        scores[m] = np.concatenate([b.predict(np.asarray(np.load(h14.out_dir() / "features" / "inner" / f"{n}.npy",
                                                                   mmap_mode="r"))[:, cols], num_threads=1)
                                    for n in h14.part_files("inner")])
    hits = {m: hit_at_k(s, correct, offsets) for m, s in scores.items()}
    layer = np.where(meta["d_current"] >= 4, 4, meta["d_current"])
    targets_all = np.unique(target)
    rng = np.random.default_rng(h14.BOOTSTRAP["seed"])
    mult = np.stack([np.bincount(rng.integers(0, len(targets_all), len(targets_all)), minlength=len(targets_all))
                     for _ in range(h14.BOOTSTRAP["reps"])])
    res: dict = {"layer_targets": {}, "point": {}, "boot": {}}
    for d in (2, 3):
        sel = layer == d
        tasks, inv = np.unique(task[sel], return_inverse=True)
        t_of_task = np.zeros(len(tasks), np.int64)
        t_of_task[inv] = target[sel]
        res["layer_targets"][str(d)] = int(len(np.unique(t_of_task)))
        idx = np.searchsorted(targets_all, t_of_task)
        cnt_task = np.bincount(idx, minlength=len(targets_all)).astype(float)
        for m in scores:
            task_mean = np.bincount(inv, weights=hits[m][sel]) / np.bincount(inv)
            res["point"][(m, d)] = float(task_mean.mean())
            per_target = np.bincount(idx, weights=task_mean, minlength=len(targets_all))
            res["boot"][(m, d)] = (mult @ per_target) / (mult @ cnt_task)
    out = {"layer_targets": res["layer_targets"], "same_sorted_targets_in_both_layers":
           res["layer_targets"]["2"] == res["layer_targets"]["3"] == len(targets_all), "models": {}}
    for m in ("h7", "h8"):
        delta = combined_delta(res["point"][(m, 2)], res["point"][("n4", 2)], res["point"][(m, 3)],
                               res["point"][("n4", 3)])
        boot = 0.5 * ((res["boot"][(m, 2)] - res["boot"][("n4", 2)]) + (res["boot"][(m, 3)] - res["boot"][("n4", 3)]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out["models"][m] = {"delta": delta, "ci95": [float(lo), float(hi)],
                            "layers": {str(d): {"model": res["point"][(m, d)], "n4": res["point"][("n4", d)]}
                                       for d in (2, 3)}}
    return out


def stage_decide() -> None:
    started = time.perf_counter()
    ver = stage_verify()
    v14 = json.loads((h14.out_dir() / "inner_validation.json").read_text(encoding="utf-8"))
    L, pairs = v14["layers"], v14["d2_d3_equal"]["paired"]
    agg, metric = THRESHOLD["aggregation"], THRESHOLD["metric"]
    per_model, recorded = {}, {}
    for m in ("h7", "h8"):
        r = {d: (L[d][agg][m][metric], L[d][agg]["n4"][metric]) for d in THRESHOLD["layers"]}
        delta = combined_delta(r["2"][0], r["2"][1], r["3"][0], r["3"][1])
        file_diff = pairs[f"{m}-n4"][metric]["diff"]
        ci = pairs[f"{m}-n4"][metric]["ci95"]
        state = {d: (L[d]["state_mean"][m][metric], L[d]["state_mean"]["n4"][metric]) for d in THRESHOLD["layers"]}
        recorded[m] = {"layers": {d: {"model": r[d][0], "n4": r[d][1], "diff": r[d][0] - r[d][1]} for d in r},
                       "delta_from_layers": delta, "delta_in_file": file_diff,
                       "delta_agrees": abs(delta - file_diff) < 1e-12, "ci95_recorded": ci,
                       "state_mean_delta_sensitivity": combined_delta(state["2"][0], state["2"][1],
                                                                      state["3"][0], state["3"][1])}
        if not recorded[m]["delta_agrees"]:
            raise SystemExit(f"{m}: layer values and the recorded combined difference disagree")
        per_model[m] = setup_rule(delta, ci[0])
    status = decide(per_model)
    indep = _independent_interval()
    for m in ("h7", "h8"):
        recorded[m]["independent"] = indep["models"][m]
        recorded[m]["independent_matches"] = bool(
            abs(indep["models"][m]["delta"] - recorded[m]["delta_from_layers"]) < 1e-12
            and np.allclose(indep["models"][m]["ci95"], recorded[m]["ci95_recorded"], rtol=0, atol=1e-12))
    layers_14 = {d: {"tasks": L[d]["tasks"], "states": L[d]["states"],
                     "states_without_optimal": L[d]["states_without_optimal"]} for d in ("2", "3", "all")}
    decision = {
        "session": 17, "date": "2026-12-18", "status_n4_plus": status, "threshold": THRESHOLD,
        "rule": "N4+ may be set up only if one model has Delta >= 0.020 and its recorded combined 95% lower end > 0; "
                "conditions of different models are not combined; unrounded values",
        "session_16": {"status": "skipped by the user's decision (after the session 15 pilot)",
                       "reason": "neither MiniLM nor Bilge passed the preregistered embedding benefit threshold at "
                                 "d = 2 against the paired H8-112 control; the user chose to skip the full embedding",
                       "no_completion_record": True},
        "pilot_15": ver["pilot_15"],
        "source": {"file": "14/inner_validation.json", "sha256": ver["inputs"]["14/inner_validation.json"],
                   "fields": ["layers.{2,3}.task_weighted.recall_at_10", "d2_d3_equal.paired.{h7,h8}-n4"],
                   "denominators": layers_14, "targets": v14["targets"], "tasks": v14["tasks"],
                   "states": v14["states"]},
        "bootstrap_audit": {
            "code": "14 stage_evaluate: bootstrap_targets(m2, g2) and bootstrap_targets(m3, g3), each "
                    "np.unique(layer targets) + default_rng(0).integers(0, n, n) per rep; the draws are common to "
                    "both layers iff both layers hold the same sorted targets",
            "layer_targets": indep["layer_targets"],
            "same_sorted_targets_in_both_layers": indep["same_sorted_targets_in_both_layers"]},
        "per_model": {m: recorded[m] | per_model[m] for m in per_model},
        "n4_plus": {"model_path": "", "trained": False,
                    "note": "N4+ was not set up; no training data, LambdaRank run or alternative search"},
        "seconds": round(time.perf_counter() - started, 1)}
    write_json(out_dir() / "decision.json", json.loads(json.dumps(decision, default=float)))
    s14 = json.loads((h14.out_dir() / "settings.json").read_text(encoding="utf-8"))["settings"]
    frozen = {
        "regime": {"n4": "R0", "h7": "R1", "h8": "R1"},
        "models": {
            "n4": {"role": "R0 reference ranker", "path": "nav/" + "/".join(FROZEN["n4"]),
                   "sha256": ver["models"]["n4"]["sha256"], "features": list(h14.N4_FEATURES), "categorical": [],
                   "output": "LambdaRank ranking score"},
            **{m: {"role": "R1 " + m.upper(), "path": "nav/" + "/".join(FROZEN[m]),
                   "sha256": ver["models"][m]["sha256"],
                   "features": s14["models"][m], "feature_types": {
                       f: ("categorical" if f in s14["categorical"] else "float32") for f in s14["models"][m]},
                   "categorical": ver["models"][m]["categorical"],
                   "output": "probability that the candidate links directly to the target (not a remaining-click "
                             "estimate)"} for m in ("h7", "h8")},
            "n4_plus": {"path": "", "sha256": "", "status": status}},
        "excluded": {"h7_no_tv": "feature-contribution control of 14 only",
                     "h8_112, h8_112_minilm, h8_112_bilge": "session 15 pilot arms only",
                     "h6": "R0 pool of session 12, a separate role"},
        "scoring": {"candidates": "all valid links of the current page (no revisit), every step",
                    "ranking": "score descending, ties keep the graph link order (stable)", "top_k": 10,
                    "no_expert_switch": "no remaining-distance gate or two-clicks-left switch"},
        "inputs_and_rules_14": {"t_to_v": "candidate is a prose link of the target's own intro (t -> v only)",
                                "context_rules": s14["context_rules"], "missing": "NaN; candidates never dropped",
                                "never_in_features": ["candidate page text", "v -> t", "BFS distance", "labels",
                                                      "teacher action", "task id"]},
        "source_ids": ver["inputs"]}
    write_json(out_dir() / "models.json", frozen)
    print(json.dumps({"status": status, "per_model": decision["per_model"],
                      "bootstrap_audit": decision["bootstrap_audit"]}, default=float, ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("verify", "decide"))
    args = parser.parse_args(argv)
    out_dir().mkdir(parents=True, exist_ok=True)
    {"verify": stage_verify, "decide": stage_decide}[args.stage]()


if __name__ == "__main__":
    main(sys.argv[1:])
