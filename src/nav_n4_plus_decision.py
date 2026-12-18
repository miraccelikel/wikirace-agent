"""Freezing H7 and H8 and the N4+ setup decision (P3.1, session 17). CPU only; no training, no selection data.

Session 16 (full embedding) was skipped by the user's decision after the session 15 pilot. The decision source is
session 14's inner validation (160 targets) and preregistration section 7:

    Delta(M) = 0.5 x [(R@10(M, 2) - R@10(N4, 2)) + (R@10(M, 3) - R@10(N4, 3))]   (task-weighted recall_at_10)

N4+ may be set up only if one model M in {H7, H8} has Delta(M) >= 0.020 AND the lower end of its 95% interval > 0,
both on the same model, on unrounded values. The interval is the recorded combined one (d2_d3_equal.paired), never
one built from the layer intervals. MRR, Recall@2, a d = 2 gain alone or the 18A +64 task rule do not enter.

Verification is kept apart from writing (session 18A fix): the check_* functions return (summary, errors) and write
nothing. Any error (missing field, non-finite value, wrong target set, failed independent match, inconsistent record,
missing pilot arm or layer) gives status DOGRULANAMADI: the command prints the broken checks, exits with code 2 and
publishes no decision or model list; existing files are left untouched. audit_existing() runs the same checks
read-only on the published records (used at the start of session 18A, without rescoring).

    python -m nav_n4_plus_decision verify   # identities of 14, 15 and N4; the 15 threshold re-read (no rerun)
    python -m nav_n4_plus_decision decide   # the rule, an independent recomputation of the interval, records
"""
import argparse
import json
import math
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
TOL = 1e-12  # absolute; relative tolerance 0
PILOT_ARMS = ("h8_112", "h8_112_minilm", "h8_112_bilge")
PILOT_LAYERS = ("2", "3", "4+", "all")
INNER_TARGETS = 160
UNVERIFIED = "DOĞRULANAMADI"


class VerificationFailed(SystemExit):
    """Raised (exit code 2) when a check breaks; nothing is published."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__(2)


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


def is_finite_number(x) -> bool:
    return isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool) and math.isfinite(x)


def is_sha(x) -> bool:
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{64}", x) is not None


def _get(record: dict, path: tuple, errors: list[str], where: str):
    cur = record
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            errors.append(f"{where}: missing field {'.'.join(path)}")
            return None
        cur = cur[key]
    return cur


def check_decision(v14: dict, independent: dict, layer_targets: dict, inner_targets) -> tuple[dict, list[str]]:
    """Session 14's combined differences, the independent recomputation and the layer target sets.

    independent: model -> {"delta", "ci95"}; layer_targets: "2" / "3" -> target ids of the layer's tasks;
    inner_targets: the 13 inner target ids. Returns (per-model summary, errors); writes nothing.
    """
    errors: list[str] = []
    inner = np.asarray(inner_targets)
    inner_sorted = np.unique(inner)
    if len(inner_sorted) != INNER_TARGETS or len(inner_sorted) != len(inner):
        errors.append(f"13 inner targets: {len(inner_sorted)} unique of {len(inner)}, expected {INNER_TARGETS}")
    for d in THRESHOLD["layers"]:
        ids = layer_targets.get(d)
        if ids is None:
            errors.append(f"layer {d}: target ids missing")
        elif not np.array_equal(np.unique(np.asarray(ids)), inner_sorted):
            errors.append(f"layer {d}: sorted target ids differ from the 13 inner targets")
    agg, metric = THRESHOLD["aggregation"], THRESHOLD["metric"]
    per_model: dict = {}
    for m in ("h7", "h8"):
        n = len(errors)
        vals = {d: (_get(v14, ("layers", d, agg, m, metric), errors, "14 inner_validation"),
                    _get(v14, ("layers", d, agg, "n4", metric), errors, "14 inner_validation"))
                for d in THRESHOLD["layers"]}
        state = {d: (_get(v14, ("layers", d, "state_mean", m, metric), errors, "14 inner_validation"),
                     _get(v14, ("layers", d, "state_mean", "n4", metric), errors, "14 inner_validation"))
                 for d in THRESHOLD["layers"]}
        file_diff = _get(v14, ("d2_d3_equal", "paired", f"{m}-n4", metric, "diff"), errors, "14 inner_validation")
        ci = _get(v14, ("d2_d3_equal", "paired", f"{m}-n4", metric, "ci95"), errors, "14 inner_validation")
        ind = independent.get(m) if isinstance(independent, dict) else None
        if ind is None or "delta" not in ind or "ci95" not in ind:
            errors.append(f"{m}: independent recomputation missing")
        if len(errors) > n:
            continue
        numbers = [*[x for v in vals.values() for x in v], *[x for v in state.values() for x in v], file_diff,
                   *(ci if isinstance(ci, list) else [None, None]), ind["delta"],
                   *(ind["ci95"] if isinstance(ind["ci95"], list) else [None, None])]
        if not (isinstance(ci, list) and len(ci) == 2 and isinstance(ind["ci95"], list) and len(ind["ci95"]) == 2):
            errors.append(f"{m}: interval is not a pair")
            continue
        if not all(is_finite_number(x) for x in numbers):
            errors.append(f"{m}: non-finite or non-numeric value")
            continue
        delta = combined_delta(vals["2"][0], vals["2"][1], vals["3"][0], vals["3"][1])
        if abs(delta - file_diff) > TOL:
            errors.append(f"{m}: delta from the layers {delta!r} != recorded combined difference {file_diff!r}")
        if not ci[0] <= file_diff <= ci[1]:
            errors.append(f"{m}: recorded interval does not contain the recorded difference")
        if abs(ind["delta"] - file_diff) > TOL:
            errors.append(f"{m}: independent delta {ind['delta']!r} != recorded {file_diff!r}")
        for i, end in enumerate(("lower", "upper")):
            if abs(ind["ci95"][i] - ci[i]) > TOL:
                errors.append(f"{m}: independent {end} end {ind['ci95'][i]!r} != recorded {ci[i]!r}")
        per_model[m] = {"layers": {d: {"model": vals[d][0], "n4": vals[d][1], "diff": vals[d][0] - vals[d][1]}
                                   for d in vals},
                        "delta_from_layers": delta, "delta_in_file": file_diff, "delta_agrees": abs(delta - file_diff)
                        <= TOL, "ci95_recorded": ci,
                        "state_mean_delta_sensitivity": combined_delta(state["2"][0], state["2"][1], state["3"][0],
                                                                       state["3"][1]),
                        "independent": ind, "independent_matches": abs(ind["delta"] - file_diff) <= TOL and all(
                            abs(ind["ci95"][i] - ci[i]) <= TOL for i in range(2)),
                        **setup_rule(delta, ci[0])}
    return per_model, errors


def check_pilot(v15: dict, tr15: dict, ck15: dict, st15: dict) -> tuple[dict, list[str]]:
    """Session 15's paired threshold re-read from its records, with the sample and matching checks."""
    errors: list[str] = []
    if not isinstance(ck15, dict) or ck15.get("ok") is not True:
        errors.append("15 check.json: ok is not true")
    arms = tr15.get("arms") if isinstance(tr15, dict) else None
    if not isinstance(arms, dict):
        errors.append("15 training.json: arms missing")
        arms = {}
    labels, weights = set(), set()
    for a in PILOT_ARMS:
        if a not in arms:
            errors.append(f"15 training.json: arm {a} missing")
            continue
        lab, wt = arms[a].get("labels_sha"), arms[a].get("weights_sha")
        if not is_sha(lab):
            errors.append(f"15 arm {a}: label hash missing or invalid")
        if not is_sha(wt):
            errors.append(f"15 arm {a}: weight hash missing or invalid")
        labels.add(lab)
        weights.add(wt)
    if len(labels) > 1:
        errors.append("15 arms: label hashes differ")
    if len(weights) > 1:
        errors.append("15 arms: weight hashes differ")
    layers = v15.get("layers", {}) if isinstance(v15, dict) else {}
    layer_targets = {}
    for name in PILOT_LAYERS:
        t = layers.get(name, {}).get("targets") if isinstance(layers.get(name), dict) else None
        layer_targets[name] = t
        if t != INNER_TARGETS:
            errors.append(f"15 inner_validation layer {name}: targets {t}, expected {INNER_TARGETS}")
    th = st15.get("threshold") if isinstance(st15, dict) else None
    pilot: dict = {}
    for model, arm in (("minilm", "h8_112_minilm"), ("bilge", "h8_112_bilge")):
        n = len(errors)
        p = _get(v15, ("layers", "2", "paired", f"{arm}-h8_112"), errors, "15 inner_validation")
        rec = _get(v15, ("decision", "per_model", model, "passes"), errors, "15 inner_validation")
        if th is None:
            errors.append("15 settings: threshold missing")
        if len(errors) > n:
            continue
        try:
            dm, cm, cr = p["mrr"]["diff"], p["mrr"]["ci95"], p["recall_at_10"]["ci95"]
            dr = p["recall_at_10"]["diff"]
        except (KeyError, TypeError):
            errors.append(f"15 {model}: paired fields missing")
            continue
        if not all(is_finite_number(x) for x in (dm, dr, *cm, *cr)):
            errors.append(f"15 {model}: non-finite value")
            continue
        checks = {"delta_mrr_ok": dm >= th["delta_mrr_min"], "mrr_ci_low_ok": cm[0] > th["mrr_ci_low_gt"],
                  "recall10_ci_low_ok": cr[0] >= th["recall10_ci_low_min"]}
        pilot[model] = {"base": "h8_112", "delta_mrr": dm, "mrr_ci95": cm, "delta_recall10": dr, "recall10_ci95": cr,
                        **checks, "passes": all(checks.values()), "recorded_passes": rec}
        if pilot[model]["passes"] != rec:
            errors.append(f"15 {model}: recomputed threshold result differs from the record")
        if pilot[model]["passes"]:
            errors.append(f"15 {model}: passes the threshold; session 16 was skipped on the record that both fail")
    summary = {"per_model": pilot, "recommendation": v15.get("decision", {}).get("recommendation")
               if isinstance(v15, dict) else None, "check_ok": ck15.get("ok") if isinstance(ck15, dict) else None,
               "same_labels_and_weights": len(labels) == 1 and len(weights) == 1 and len(arms) > 0,
               "arms": sorted(arms), "layer_targets": layer_targets}
    return summary, errors


def check_models(d14: Path, n4_file: Path, s14: dict, t14: dict, f14: dict, e14: dict,
                 n4_sha: str) -> tuple[dict, list]:
    errors: list[str] = []
    models: dict = {}
    for m in ("h7_no_tv", "h7", "h8"):
        file = d14 / "models" / f"{m}.txt"
        if not file.exists():
            errors.append(f"14 model {m} missing")
            continue
        info = model_file_info(file.read_text(encoding="utf-8"))
        want_cat = [c for c in s14["settings"]["categorical"] if c in s14["settings"]["models"][m]]
        models[m] = {"sha256": sha256(file),
                     "sha_matches_training": sha256(file) == t14.get("models", {}).get(m, {}).get("sha256"),
                     "features_match_settings": info["feature_names"] == s14["settings"]["models"][m],
                     "categorical": info["categorical"], "categorical_match_settings": info["categorical"] == want_cat}
        for k in ("sha_matches_training", "features_match_settings", "categorical_match_settings"):
            if not models[m][k]:
                errors.append(f"14 model {m}: {k} failed")
    info = model_file_info(n4_file.read_text(encoding="utf-8"))
    models["n4"] = {"sha256": sha256(n4_file), "sha_matches_record": sha256(n4_file) == n4_sha,
                    "features_match_n4": info["feature_names"] == list(h14.N4_FEATURES)}
    for k in ("sha_matches_record", "features_match_n4"):
        if not models["n4"][k]:
            errors.append(f"N4: {k} failed")
    feats = {"complete": f14.get("complete"), "checks_total": f14.get("checks_total"),
             "edge_context_sha_matches": e14.get("sha256") == sha256(d14 / "edge_context.npy"),
             "settings_sha_matches": f14.get("inputs", {}).get("settings_sha256") == sha256(d14 / "settings.json")}
    if feats["complete"] is not True or not isinstance(feats["checks_total"], dict) or any(
            feats["checks_total"].values()):
        errors.append("14 features.json: incomplete or checks not 0")
    for k in ("edge_context_sha_matches", "settings_sha_matches"):
        if not feats[k]:
            errors.append(f"14 features/edges: {k} failed")
    return {"models": models, "features_14": feats}, errors


def fail(errors: list[str]) -> None:
    print(f"VERIFICATION FAILED - status {UNVERIFIED}; nothing published:", flush=True)
    for e in errors:
        print(f"  - {e}", flush=True)
    raise VerificationFailed(errors)


def publish(out: Path, records: dict, errors: list[str]) -> None:
    """Write the records only when there is no error; otherwise stop before touching any file."""
    if errors:
        fail(errors)
    out.mkdir(parents=True, exist_ok=True)
    for name, record in records.items():
        write_json(out / name, json.loads(json.dumps(record, default=float)))


# ---------------------------------------------------------------- record loading

def nav_dir() -> Path:
    return h14.out_dir().parents[1]


def out_dir() -> Path:
    return h14.out_dir().parent / OUT


def _load(path: Path, errors: list[str]):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        errors.append(f"cannot read {path.name}: {e}")
        return {}


def inner_target_ids() -> np.ndarray:
    with np.load(h14.states_dir() / "sample.npz") as z:
        return z["part_inner"]


def layer_target_ids() -> dict:
    """Target ids of the d = 2 and d = 3 inner tasks (14's inner meta and 13's sample.npz)."""
    meta = h14.load_meta("inner", fields=("task", "d_current"))
    with np.load(h14.states_dir() / "sample.npz") as z:
        task_target = z["targets"]
    target = task_target[meta["task"].astype(np.int64)]
    return {d: np.unique(target[meta["d_current"] == int(d)]) for d in THRESHOLD["layers"]}


def gather_inputs() -> tuple[dict, list[str]]:
    """Identities of 14, 15 and N4 and the pilot check (no writing)."""
    from nav_ppo_confirm import N4_MODEL

    errors: list[str] = []
    d14, d15 = h14.out_dir(), h14.out_dir().parent / "15"
    try:
        h14._check_settings()
    except SystemExit as e:
        errors.append(f"14 settings: {e}")
    s14, t14, f14, e14 = (_load(d14 / f, errors) for f in
                          ("settings.json", "training.json", "features.json", "edges.json"))
    rec: dict = {"inputs": {f"14/{f}": sha256(d14 / f) for f in
                            ("settings.json", "training.json", "features.json", "edges.json", "edge_context.npy",
                             "inner_validation.json")}}
    rec["inputs"].update({f"15/{f}": sha256(d15 / f) for f in
                          ("settings.json", "check.json", "training.json", "inner_validation.json")})
    if errors:
        return rec, errors
    ident, err = check_models(d14, nav_dir().joinpath(*FROZEN["n4"]), s14, t14, f14, e14, N4_MODEL[2])
    rec.update(ident)
    errors += err
    v15, tr15, ck15 = (_load(d15 / f, errors) for f in ("inner_validation.json", "training.json", "check.json"))
    st15 = _load(d15 / "settings.json", errors).get("settings", {})
    rec["pilot_15"], err = check_pilot(v15, tr15, ck15, st15)
    errors += err
    return rec, errors


# ---------------------------------------------------------------- stages

def stage_verify() -> dict:
    started = time.perf_counter()
    rec, errors = gather_inputs()
    rec["ok"] = not errors
    rec["seconds"] = round(time.perf_counter() - started, 1)
    publish(out_dir(), {"verify.json": rec}, errors)
    print(json.dumps({"ok": rec["ok"], "models": rec["models"], "pilot_15": rec["pilot_15"]}, default=str)[:3000],
          flush=True)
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


def build_records(ver: dict, v14: dict, per_model: dict, layer_ids: dict, indep_audit: dict) -> dict:
    """The decision and model-list records (pure; written only by publish)."""
    status = decide(per_model)
    L = v14["layers"]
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
            "layer_targets": indep_audit.get("layer_targets"),
            "same_sorted_targets_in_both_layers": indep_audit.get("same_sorted_targets_in_both_layers"),
            "layer_target_ids_equal_13_inner": {d: len(v) for d, v in layer_ids.items()}},
        "per_model": per_model,
        "n4_plus": {"model_path": "", "trained": False,
                    "note": "N4+ was not set up; no training data, LambdaRank run or alternative search"}}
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
    return {"decision.json": decision, "models.json": frozen}


def stage_decide() -> None:
    started = time.perf_counter()
    ver, errors = gather_inputs()
    ver["ok"] = not errors
    v14 = _load(h14.out_dir() / "inner_validation.json", errors)
    indep = _independent_interval() if not errors else {"models": {}}
    layer_ids = layer_target_ids()
    per_model, err = check_decision(v14, indep["models"], layer_ids, inner_target_ids())
    errors += err
    if errors:
        fail(errors)
    records = build_records(ver, v14, per_model, layer_ids, indep)
    records["decision.json"]["seconds"] = round(time.perf_counter() - started, 1)
    publish(out_dir(), {"verify.json": ver, **records}, errors)
    d = records["decision.json"]
    print(json.dumps({"status": d["status_n4_plus"], "per_model": d["per_model"],
                      "bootstrap_audit": d["bootstrap_audit"]}, default=float, ensure_ascii=False), flush=True)


def audit_existing(d17: Path | None = None) -> tuple[dict, list[str]]:
    """Read-only: the same checks on the published 17 records (no rescoring, no writing)."""
    errors: list[str] = []
    d17 = d17 or out_dir()
    ver, err = gather_inputs()
    errors += err
    decision = _load(d17 / "decision.json", errors)
    models = _load(d17 / "models.json", errors)
    v14 = _load(h14.out_dir() / "inner_validation.json", errors)
    recorded = decision.get("per_model", {}) if isinstance(decision, dict) else {}
    indep = {m: recorded.get(m, {}).get("independent") for m in ("h7", "h8")}
    indep = {m: v for m, v in indep.items() if v is not None}
    per_model, err = check_decision(v14, indep, layer_target_ids(), inner_target_ids())
    errors += err
    for m, new in per_model.items():
        old = recorded.get(m, {})
        for k in ("delta_from_layers", "delta_in_file"):
            if not is_finite_number(old.get(k)) or abs(old[k] - new[k]) > TOL:
                errors.append(f"17 decision.json {m}.{k} differs from the recheck")
        if old.get("ci95_recorded") != new["ci95_recorded"]:
            errors.append(f"17 decision.json {m}.ci95_recorded differs from 14")
        if old.get("passes") is not new["passes"]:
            errors.append(f"17 decision.json {m}.passes differs from the recheck")
    if len(per_model) == 2 and decision.get("status_n4_plus") != decide(per_model):
        errors.append("17 decision.json: status differs from the recheck")
    if decision.get("n4_plus", {}).get("model_path") != "" or decision.get("n4_plus", {}).get("trained") is not False:
        errors.append("17 decision.json: N4+ path not empty or trained")
    ms = models.get("models", {}) if isinstance(models, dict) else {}
    for m in ("n4", "h7", "h8"):
        entry = ms.get(m, {})
        want_path = "nav/" + "/".join(FROZEN[m])
        if entry.get("path") != want_path:
            errors.append(f"17 models.json {m}: path {entry.get('path')!r} != {want_path!r}")
        if m in ver.get("models", {}) and entry.get("sha256") != ver["models"][m]["sha256"]:
            errors.append(f"17 models.json {m}: sha256 differs from the source file")
    if ms.get("n4_plus", {}).get("path") != "":
        errors.append("17 models.json: N4+ path not empty")
    s14 = _load(h14.out_dir() / "settings.json", errors).get("settings", {})
    for m in ("h7", "h8"):
        if ms.get(m, {}).get("features") != s14.get("models", {}).get(m):
            errors.append(f"17 models.json {m}: feature order differs from 14 settings")
        if m in ver.get("models", {}) and ms.get(m, {}).get("categorical") != ver["models"][m]["categorical"]:
            errors.append(f"17 models.json {m}: categorical columns differ from the model file")
    if models.get("inputs_and_rules_14", {}).get("context_rules") != s14.get("context_rules"):
        errors.append("17 models.json: context rules differ from 14 settings")
    if models.get("source_ids") != ver.get("inputs"):
        errors.append("17 models.json: source ids differ from the current 14 / 15 files")
    summary = {"ok": not errors, "status_n4_plus": decision.get("status_n4_plus"), "per_model": per_model,
               "pilot_15": ver.get("pilot_15"), "models": ver.get("models")}
    return summary, errors


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("verify", "decide"))
    args = parser.parse_args(argv)
    {"verify": stage_verify, "decide": stage_decide}[args.stage]()


if __name__ == "__main__":
    main(sys.argv[1:])
