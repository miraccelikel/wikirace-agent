"""Phase 5 evaluation: all agents on the same pairs, with navigation and peeking measured separately.

Three stages, so that settings are never chosen on test results:

- thresholds (once, before training): the threshold rule's τ grid of Phase 4 played on the validation pairs;
  thresholds.json holds the cost table and the τ with the lowest cost for each c. rl_agent imitates this τ
  (Phase 4 chose τ on games of every length, these are the short games of the gate). The threshold rule with
  this τ is also an extra baseline in the tables below, next to the gate reference, which stays as decided.

- validation (run as often as needed): the validation pairs of rl_agent and peek_gate (validation targets,
  shortest path <= 3, generator [pair_seed, 3]). Plays never-peek, always-peek, the Phase 4 threshold rule of
  each c, the gate reference, the classifier-gated agent (θ and mode chosen here, as in peek_gate), every saved
  RL model ppo_c{c}_seed{s}.zip in the model folder (plus --model extras) and the oracle. Writes
  selection.json: the gated agent's setting and the RL models of each c. The final stage tests exactly these.
- final (once): new test pairs: test targets, shortest path <= 3, generator [pair_seed, 5], 5,000 pairs by
  default, without the old gate test pairs (generator pair_seed), which were looked at during development. The
  reference agents are measured again on these pairs. Writes final.json and refuses to run again without
  --again.

Gate decision (decided 8 Dec 2026, "RL beats the reference for at least one c"): for each c the RL agent is the
seed average: each game's penalized cost averaged over the seeds' models, compared game by game with the
reference (paired 95% interval over games). Each seed is also reported on its own. Where the threshold rule
tuned on the short validation games differs from the reference (c = 0.03), the seed average is also compared with
it the same way: passing the gate only by imitating a better-tuned rule is not evidence of learning.

Every table shows, besides the penalized cost, success rate, clicks in won games, peeks per game and the
decision metrics of peek_metrics, and splits each agent's difference from the reference into peek cost, clicks
in games both won and games where at least one lost.

Second round (docs/asama5-kapi.md, section 9, fixed before its first training), with its own pair sets so that
neither the first round's validation nor its test pairs are reused:

- pairs2: draws the selection set (validation targets, half A, generator [pair_seed, 6]), the confirmation set
  (half B, [pair_seed, 9]) and the test set (test targets, [pair_seed, 10]), without the earlier pairs of the same
  targets, caches them and reports their overlaps (all zero).
- selection2 (run as often as needed): on the selection set, the first round's agents, the second round's RL
  models (rl2/) and the cloned policies they started from, and the seed-averaged second-round RL compared with
  the gate reference, its teacher (the threshold rule it imitated), its cloned policies and the first round's RL.
  The confirmation and test sets are played by later stages, once each.

Third round (section 9, "Üçüncü tur", written before its training): page-level peeking, no cloning (rl3/). Stage
round3 plays the same pair sets with --set selection | confirmation | test (see round3_evaluation); the
confirmation rule (point estimates of RL - reference and RL - teacher below zero for at least one c) decides
whether the test set is played, and the test decides the gate.

Usage:
    python -m rl_evaluation --stage thresholds
    python -m rl_evaluation --stage validation [--model 0.02:pilot=path/to/model.zip]
    python -m rl_evaluation --stage final
    python -m rl_evaluation --stage pairs2
    python -m rl_evaluation --stage selection2 --costs 0.02,0.03
    python -m rl_evaluation --stage round3 --set selection --costs 0.02,0.03
"""
import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pairs import Pairs, random_pairs
from peek_gate import MODES, PEEK_SHARES, REFERENCE, gate_pairs, validation_pairs
from peek_metrics import GameMetrics, paired_breakdown, summary
from rl_agent import Workers, _init_worker, cached_pairs

COSTS = (0.005, 0.01, 0.02, 0.03)
THRESHOLDS = "thresholds.json"
STATES = "learnability_d3_s0_3000_1000_2000"  # learnability states and the gate classifier (peek_gate.py)


def fresh_pairs(graph, targets: np.ndarray, n_pairs: int, rng: np.random.Generator, max_distance: int,
                exclude: list[Pairs]) -> Pairs:
    """n_pairs pairs with targets from targets, drawn in batches of n_pairs from rng, skipping every
    (start, target) of the pair sets in exclude."""
    seen = set()
    for pairs in exclude:
        seen.update(zip(pairs.starts.tolist(), pairs.targets.tolist(), strict=True))
    parts: list[Pairs] = []
    while sum(len(p) for p in parts) < n_pairs:
        batch = random_pairs(graph, n_pairs, rng, target_nodes=targets, max_distance=max_distance)
        keep = np.array([pair not in seen for pair in zip(batch.starts.tolist(), batch.targets.tolist(),
                                                          strict=True)], dtype=bool)
        parts.append(Pairs(batch.starts[keep], batch.targets[keep], batch.distances[keep]))
    return Pairs(*(np.concatenate([getattr(p, field) for p in parts])[:n_pairs]
                   for field in ("starts", "targets", "distances")))


def final_pairs(graph, splits: dict[str, np.ndarray], n_pairs: int, seed: int, max_distance: int,
                exclude: Pairs) -> Pairs:
    """n_pairs test-target pairs from the generator [seed, 5], skipping every (start, target) in exclude."""
    return fresh_pairs(graph, splits["test"], n_pairs, np.random.default_rng([seed, 5]), max_distance, [exclude])


# --- Second round (docs/asama5-kapi.md, section 9) ------------------------------------------------------------
ROUND2 = {"selection": 2000, "confirmation": 8000, "test": 20000}  # enlarged before use: section 9
ROUND2_DIR = "rl2"
ROUND3_DIR = "rl3"  # third round: page-level peeking, no cloning (section 9)


def validation_halves(splits: dict[str, np.ndarray], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The validation targets shuffled with the generator [seed, 8] and split in two halves (A, B)."""
    targets = np.random.default_rng([seed, 8]).permutation(splits["validation"])
    half = len(targets) // 2
    return np.sort(targets[:half]), np.sort(targets[half:])


def round2_pairs(graph, splits: dict[str, np.ndarray], seed: int, max_distance: int,
                 earlier: dict[str, list[Pairs]], sizes: dict[str, int] = ROUND2) -> dict[str, Pairs]:
    """The second round's pair sets: selection on validation half A (generator [seed, 6]), confirmation on half B
    ([seed, 9]), both without the earlier validation pairs; test on test targets ([seed, 10]) without the earlier
    test pairs. Selection and confirmation have disjoint targets."""
    a, b = validation_halves(splits, seed)
    return {
        "selection": fresh_pairs(graph, a, sizes["selection"], np.random.default_rng([seed, 6]), max_distance,
                                 earlier["validation"]),
        "confirmation": fresh_pairs(graph, b, sizes["confirmation"], np.random.default_rng([seed, 9]), max_distance,
                                    earlier["validation"]),
        "test": fresh_pairs(graph, splits["test"], sizes["test"], np.random.default_rng([seed, 10]), max_distance,
                            earlier["test"]),
    }


def round2_sets(graph, splits: dict[str, np.ndarray], seed: int, max_distance: int, folder: Path,
                n_validation: int = 2000, n_old_test: int = 2000, n_final: int = 5000) -> dict[str, Pairs]:
    """round2_pairs, drawn once and cached in folder. The earlier sets: the first round's validation pairs, the old
    gate test pairs and the first round's final test pairs (all cached there too)."""
    paths = {k: folder / f"round2_{k}_s{seed}_{n}_d{max_distance}.npz" for k, n in ROUND2.items()}
    if not all(p.exists() for p in paths.values()):
        old_validation = cached_pairs(folder / f"validation_s{seed}_{n_validation}_d{max_distance}.npz",
                                      lambda: validation_pairs(graph, splits, n_validation, seed, max_distance))
        old_test = cached_pairs(folder / f"gate_test_s{seed}_{n_old_test}_d{max_distance}.npz",
                                lambda: gate_pairs(graph, splits, {"validation": 1, "test": n_old_test}, seed,
                                                   max_distance)["test"])
        first_final = cached_pairs(folder / f"final_s{seed}_{n_final}_d{max_distance}.npz",
                                   lambda: final_pairs(graph, splits, n_final, seed, max_distance, old_test))
        drawn = round2_pairs(graph, splits, seed, max_distance,
                             {"validation": [old_validation], "test": [old_test, first_final]})
        for key, path in paths.items():
            cached_pairs(path, lambda key=key: drawn[key])
    return {key: cached_pairs(path, lambda: None) for key, path in paths.items()}


def load_thresholds(model_dir: Path, pair_seed: int, n_pairs: int, max_distance: int) -> dict[str, float]:
    """The τ of each c chosen on the validation pairs (stage thresholds); checks that the pairs match."""
    path = model_dir / THRESHOLDS
    if not path.exists():
        raise SystemExit(f"{path} yok. Önce: python -m rl_evaluation --stage thresholds")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["pair_seed"], data["pairs"], data["max_distance"]) != (pair_seed, n_pairs, max_distance):
        raise SystemExit(f"{path} başka doğrulama çiftleriyle hesaplanmış: {data['pair_seed']}, {data['pairs']}, "
                         f"{data['max_distance']}")
    return {k: float(v) for k, v in data["taus"].items()}


def expert_label(tau: float) -> str:
    if tau == 0:
        return "hiç göz atmayan"
    return "hep göz atan" if np.isinf(tau) else f"eşik τ={tau:g}"


def spec_label(spec: tuple) -> str:
    if spec[0] == "expert":
        return expert_label(spec[1])
    if spec[0] == "gate":
        return f"sınıflandırıcılı θ={spec[1]:.3f} {spec[2]}"
    return "kâhin" if spec[0] == "oracle" else spec[1]


def saved_models(model_dir: Path, c: float, label: str = "RL tohum", suffix: str = "") -> list[dict]:
    """The chosen RL models of rl_agent for c, one per seed (ppo_c{c}_seed{s}{suffix}.zip), in seed order;
    suffix "_bc" gives the cloned policies the trainings started from."""
    pattern = re.compile(rf"ppo_c{re.escape(f'{c:g}')}_seed(\d+){re.escape(suffix)}")
    seeds = sorted(int(m.group(1)) for p in model_dir.glob("*.zip") if (m := pattern.fullmatch(p.stem)))
    return [{"label": f"{label} {seed}", "path": str(model_dir / f"ppo_c{c:g}_seed{seed}{suffix}.zip")}
            for seed in seeds]


def theta_grid(states_dir: Path) -> list[float]:
    """peek_gate's θ grid: quantiles of the gate classifier's probabilities on the stored validation states."""
    import lightgbm as lgb

    from learnability import States

    classifier = lgb.Booster(model_file=str(states_dir / "gate_classifier.txt"))
    probabilities = classifier.predict(States.load(states_dir / "validation.npz").observation)
    return [float(np.quantile(probabilities, 1 - share)) for share in PEEK_SHARES]


def report(c: float, rows: list[tuple[str, GameMetrics]], reference: GameMetrics, log=print) -> dict:
    """Prints the metric table of one c and the paired breakdown against the reference; returns both."""
    log(f"\nc = {c:g}")
    log(f"  {'ajan':34s} {'maliyet':>8s} {'başarı':>7s} {'tık./kaz.':>9s} {'göz atma':>9s} {'gö. sayfa':>9s} "
        f"{'değişen':>8s} {'yararlı':>8s} {'zararlı':>8s} {'boşa gö.':>9s}")
    out = {}
    for name, m in rows:
        s = summary(m, c)
        out[name] = {"summary": s, "versus_reference": paired_breakdown(m, reference, c)}
        log(f"  {name:34s} {s['cost']:8.2f} {100 * s['success']:6.1f}% {s['clicks_won']:9.2f} {s['peeks']:9.1f} "
            f"{100 * s['peek_page_share']:8.1f}% {100 * s['changed_share']:7.1f}% {100 * s['helped_share']:7.1f}% "
            f"{100 * s['hurt_share']:7.1f}% {100 * s['wasted_peek_share']:8.1f}%")
    log(f"  referansa göre fark: {'ajan':34s} {'fark (± %95 GA)':>16s} {'göz atma bedeli':>16s} "
        f"{'ortak kazanılan':>16s} {'sonuç farkı':>12s}")
    for name, _m in rows:
        b = out[name]["versus_reference"]
        interval = f"{b['difference']:+.2f} ±{b['half_width']:.2f}"
        log(f"  {'':20s} {name:34s} {interval:>16s} "
            f"{b['peek_cost']:+16.2f} {b['clicks_both_won']:+16.2f} {b['outcome']:+12.2f}")
    return out


def paired_average(c: float, a: list[GameMetrics], b: list[GameMetrics]) -> dict[str, float]:
    """Each game's penalized cost averaged over the models of a, minus the same average over b, with the paired
    95% half-width over games."""
    x = np.mean([m.penalized(c) for m in a], axis=0)
    y = np.mean([m.penalized(c) for m in b], axis=0)
    diff = x - y
    return {"a": float(x.mean()), "b": float(y.mean()), "difference": float(diff.mean()),
            "half_width": float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff)))}


def gate_decision(c: float, models: list[GameMetrics], reference: GameMetrics) -> dict[str, float]:
    """Seed-averaged RL cost per game minus the reference's, with its paired 95% half-width over games."""
    p = paired_average(c, models, [reference])
    return {"rl": p["a"], "reference_cost": p["b"], "difference": p["difference"], "half_width": p["half_width"]}


def player(workers: Workers, pairs: Pairs, started: float):
    """play(spec): the agent's games on pairs, measured once and remembered (behaviour does not depend on c)."""
    games: dict[tuple, GameMetrics] = {}

    def play(spec: tuple) -> GameMetrics:
        if spec not in games:
            games[spec] = workers.measure(spec, 0.0, pairs)
            print(f"  oynandı: {spec_label(spec):40s} {time.perf_counter() - started:6.0f} sn", flush=True)
        return games[spec]

    return play


def round2_pair_report(graph, splits: dict[str, np.ndarray], args, folder: Path) -> None:
    """Stage pairs2: draws (or reads) the second round's sets and checks that they do not overlap."""
    sets = round2_sets(graph, splits, args.pair_seed, args.max_distance, folder)
    earlier = {
        "ilk turun doğrulaması": cached_pairs(folder / f"validation_s{args.pair_seed}_2000_d{args.max_distance}.npz",
                                              lambda: None),
        "eski kapı testi": cached_pairs(folder / f"gate_test_s{args.pair_seed}_2000_d{args.max_distance}.npz",
                                        lambda: None),
        "ilk turun nihai testi": cached_pairs(folder / f"final_s{args.pair_seed}_5000_d{args.max_distance}.npz",
                                              lambda: None),
    }

    def as_set(p: Pairs) -> set:
        return set(zip(p.starts.tolist(), p.targets.tolist(), strict=True))

    a, b = validation_halves(splits, args.pair_seed)
    print(f"doğrulama hedefleri: A {len(a)}, B {len(b)}, ortak {len(np.intersect1d(a, b))}")
    for key, p in sets.items():
        overlaps = ", ".join(f"{name} {len(as_set(p) & as_set(q))}" for name, q in earlier.items())
        distances = ", ".join(f"{d}: {np.mean(p.distances == d):.0%}" for d in range(1, args.max_distance + 1))
        print(f"{key:13s} {len(p):5d} çift · {len(np.unique(p.targets)):5d} hedef · en kısa yol {distances} · "
              f"kesişim: {overlaps}")
    print(f"seçim ∩ teyit: {len(as_set(sets['selection']) & as_set(sets['confirmation']))} çift, "
          f"{len(np.intersect1d(sets['selection'].targets, sets['confirmation'].targets))} hedef")


def round2_selection(graph, splits: dict[str, np.ndarray], args, costs: list[float], model_dir: Path,
                     round2_dir: Path) -> None:
    """Stage selection2: the second round's agents and the first round's on the selection set (section 9)."""
    import datasets

    pairs = round2_sets(graph, splits, args.pair_seed, args.max_distance, model_dir / "pairs")["selection"]
    first = json.loads((model_dir / "selection.json").read_text(encoding="utf-8"))
    gate_choice = {k: tuple(v) for k, v in first["gate"].items()}
    teacher_taus = load_thresholds(model_dir, args.pair_seed, args.validation_pairs, args.max_distance)
    a, _b = validation_halves(splits, args.pair_seed)
    title = (f"İKİNCİ TUR · SEÇİM · {len(pairs)} çift (doğrulama hedeflerinin A yarısı, {len(a)} hedef, "
             f"üreteç [{args.pair_seed}, 6])")
    print(f"trwiki · {title} · en kısa yol ≤ {args.max_distance} · {args.workers} süreç", flush=True)
    started = time.perf_counter()
    states_dir = datasets.model_dir("trwiki") / STATES
    executor = ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                   initargs=("trwiki", pairs.starts, pairs.targets, False,
                                             str(states_dir / "gate_classifier.txt")))
    play = player(Workers(executor), pairs, started)
    results, decisions = {}, {}
    for c in costs:
        key = f"{c:g}"
        reference_name, reference_tau = REFERENCE[c]
        teacher_tau = teacher_taus[key]
        reference = play(("expert", reference_tau))
        rows = [(f"referans: {expert_label(reference_tau)}", reference)]
        for tau, note in ((0.0, ""), (teacher_tau, " (öğretmen)"), (np.inf, "")):
            if tau != reference_tau and not any(r[0].startswith(expert_label(tau)) for r in rows):
                rows.append((expert_label(tau) + note, play(("expert", tau))))
        rows.append((spec_label(gate_choice[key]), play(gate_choice[key])))
        found = {"round1": saved_models(model_dir, c, "RL γ=0,999 tohum"),
                 "round2": saved_models(round2_dir, c, "RL γ=1 tohum"),
                 "clones": saved_models(round2_dir, c, "taklit γ=1 tohum", "_bc")}
        groups = {name: [(m["label"], play(("model", m["path"]))) for m in models] for name, models in found.items()}
        rows += groups["round1"] + groups["round2"] + groups["clones"]
        rows.append(("kâhin (alt sınır, oynanabilir değil)", play(("oracle",))))
        results[key] = report(c, rows, reference)
        rl = [m for _label, m in groups["round2"]]
        if rl:
            comparisons = {"reference": (f"referans: {reference_name}", [reference]),
                           "teacher": (f"öğretmen: {expert_label(teacher_tau)}", [play(("expert", teacher_tau))]),
                           "clone": ("taklit modeli (tohum ort.)", [m for _label, m in groups["clones"]]),
                           "round1": ("γ=0,999 RL (tohum ort.)", [m for _label, m in groups["round1"]])}
            decisions[key] = {name: paired_average(c, rl, others) | {"versus": label, "seeds": len(rl)}
                              for name, (label, others) in comparisons.items() if others}
    executor.shutdown()

    if decisions:
        print(f"\nγ=1 RL (tohum ortalaması) − karşılaştırılan · {title}")
        print(f"{'c':>6s} {'tohum':>6s} {'RL':>8s} {'karşılaştırılan':30s} {'maliyet':>8s} {'fark (± %95 GA)':>18s}")
        for key, comparison in decisions.items():
            for d in comparison.values():
                interval = f"{d['difference']:+.2f} ±{d['half_width']:.2f}"
                print(f"{float(key):6g} {d['seeds']:6d} {d['a']:8.2f} {d['versus']:30s} {d['b']:8.2f} "
                      f"{interval:>18s}")
    path = round2_dir / "selection_round2.json"
    path.write_text(json.dumps({"pairs": len(pairs), "results": results, "comparisons": decisions,
                                "gate": {k: list(v) for k, v in gate_choice.items()}, "teacher_taus": teacher_taus},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kaydedildi: {path}")


def confirmation_passed(comparisons: dict[str, dict]) -> bool:
    """The confirmation rule of 15 Dec 2026 for one c: the seed average's point estimates against both the gate
    reference and the teacher are below zero (significance is required only on the test set)."""
    return comparisons["reference"]["difference"] < 0 and comparisons["teacher"]["difference"] < 0


def gate_passed(comparison: dict) -> bool:
    """The gate for one c: the paired 95% interval of the seed average minus the reference lies below zero."""
    return comparison["difference"] + comparison["half_width"] < 0


def round3_evaluation(graph, splits: dict[str, np.ndarray], args, costs: list[float], model_dir: Path,
                      round2_dir: Path, round3_dir: Path, which: str) -> dict:
    """Stage round3 on one set (section 9, third round): selection (as often as needed), confirmation and test
    (once each; the test only after a passed confirmation). The same agents on every set: the gate reference,
    never-peek, the teacher τ, always-peek, the gated agent, the second round's RL, the third round's RL (page-level
    models, played in their own mode) and, on the selection set, the oracle. The models are those listed by the
    selection stage, so confirmation and test play exactly what was chosen before them."""
    import datasets

    selection_path = round3_dir / "selection_round3.json"
    out_path = round3_dir / {"selection": "selection_round3.json", "confirmation": "confirmation_round3.json",
                             "test": "test_round3.json"}[which]
    if which != "selection":
        if not selection_path.exists():
            raise SystemExit("Önce seçim kümesi: python -m rl_evaluation --stage round3 --set selection")
        if out_path.exists() and not args.again:
            raise SystemExit(f"{out_path} zaten var; bu küme bir kez oynanır (yeniden: --again, raporda belirtilir).")
    if which == "test":
        confirmation_path = round3_dir / "confirmation_round3.json"
        if not confirmation_path.exists():
            raise SystemExit("Önce teyit kümesi: python -m rl_evaluation --stage round3 --set confirmation")
        if not json.loads(confirmation_path.read_text(encoding="utf-8"))["passed"]:
            raise SystemExit("Teyit kuralı sağlanmadı; plana göre test kümesi oynanmaz.")

    pairs = round2_sets(graph, splits, args.pair_seed, args.max_distance, model_dir / "pairs")[which]
    first = json.loads((model_dir / "selection.json").read_text(encoding="utf-8"))
    gate_choice = {k: tuple(v) for k, v in first["gate"].items()}
    teacher_taus = load_thresholds(model_dir, args.pair_seed, args.validation_pairs, args.max_distance)
    if which == "selection":
        chosen = {f"{c:g}": {"round2": saved_models(round2_dir, c, "RL γ=1 (2. tur) tohum"),
                             "round3": saved_models(round3_dir, c, "RL sayfa düzeyi (3. tur) tohum")}
                  for c in costs}
    else:
        chosen = json.loads(selection_path.read_text(encoding="utf-8"))["models"]
        costs = [c for c in costs if f"{c:g}" in chosen]
    names = {"selection": "SEÇİM", "confirmation": "TEYİT", "test": "TEST"}
    title = f"ÜÇÜNCÜ TUR · {names[which]} · {len(pairs)} çift"
    print(f"trwiki · {title} · en kısa yol ≤ {args.max_distance} · {args.workers} süreç", flush=True)
    started = time.perf_counter()
    states_dir = datasets.model_dir("trwiki") / STATES
    executor = ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                   initargs=("trwiki", pairs.starts, pairs.targets, False,
                                             str(states_dir / "gate_classifier.txt")))
    play = player(Workers(executor), pairs, started)
    results, decisions = {}, {}
    for c in costs:
        key = f"{c:g}"
        _reference_name, reference_tau = REFERENCE[c]
        teacher_tau = teacher_taus[key]
        reference = play(("expert", reference_tau))
        rows = [(f"referans: {expert_label(reference_tau)}", reference)]
        for tau, note in ((0.0, ""), (teacher_tau, " (öğretmen)"), (np.inf, "")):
            if tau != reference_tau and not any(r[0].startswith(expert_label(tau)) for r in rows):
                rows.append((expert_label(tau) + note, play(("expert", tau))))
        gated = play(gate_choice[key])
        rows.append((spec_label(gate_choice[key]), gated))
        groups = {name: [(m["label"], play(("model", m["path"]))) for m in models]
                  for name, models in chosen[key].items()}
        rows += groups["round2"] + groups["round3"]
        if which == "selection":
            rows.append(("kâhin (alt sınır, oynanabilir değil)", play(("oracle",))))
        results[key] = report(c, rows, reference)
        rl = [m for _label, m in groups["round3"]]
        if rl:
            comparisons = {"reference": (f"referans: {expert_label(reference_tau)}", [reference]),
                           "teacher": (f"öğretmen: {expert_label(teacher_tau)}", [play(("expert", teacher_tau))]),
                           "gated": ("sınıflandırıcılı ajan", [gated]),
                           "round2": ("2. tur RL (tohum ort.)", [m for _label, m in groups["round2"]])}
            decisions[key] = {name: paired_average(c, rl, others) | {"versus": label, "seeds": len(rl)}
                              for name, (label, others) in comparisons.items() if others}
    executor.shutdown()

    print(f"\n3. tur RL (tohum ortalaması) − karşılaştırılan · {title}")
    print(f"{'c':>6s} {'tohum':>6s} {'RL':>8s} {'karşılaştırılan':30s} {'maliyet':>8s} {'fark (± %95 GA)':>18s}")
    for key, comparison in decisions.items():
        for d in comparison.values():
            interval = f"{d['difference']:+.2f} ±{d['half_width']:.2f}"
            print(f"{float(key):6g} {d['seeds']:6d} {d['a']:8.2f} {d['versus']:30s} {d['b']:8.2f} {interval:>18s}")
    record = {"set": which, "pairs": len(pairs), "results": results, "comparisons": decisions,
              "gate": {k: list(v) for k, v in gate_choice.items()}, "teacher_taus": teacher_taus}
    if which == "selection":
        record["models"] = chosen
    elif which == "confirmation":
        record["passed_by_c"] = {key: confirmation_passed(d) for key, d in decisions.items()}
        record["passed"] = any(record["passed_by_c"].values())
        print("Teyit kuralı (en az bir c'de RL − referans ve RL − öğretmen nokta tahminleri negatif): "
              + ("SAĞLANDI" if record["passed"] else "SAĞLANMADI")
              + " · " + ", ".join(f"c={k}: {'evet' if v else 'hayır'}" for k, v in record["passed_by_c"].items()))
    else:
        record["gate_by_c"] = {key: gate_passed(d["reference"]) for key, d in decisions.items()}
        record["gate_passed"] = any(record["gate_by_c"].values())
        print("KAPI (en az bir c'de RL − referans farkının %95 güven aralığı tamamen sıfırın altında): "
              + ("SAĞLANDI" if record["gate_passed"] else "SAĞLANMADI")
              + " · " + ", ".join(f"c={k}: {'evet' if v else 'hayır'}" for k, v in record["gate_by_c"].items()))
    out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kaydedildi: {out_path}")
    return record


def main(argv: list[str] | None = None) -> None:
    import datasets
    import training

    parser = argparse.ArgumentParser(description="5. aşama değerlendirmesi: bütün ajanlar aynı çiftlerde, "
                                                 "navigasyon ve göz atma ölçütleri ayrı ayrı")
    parser.add_argument("--stage", choices=["thresholds", "validation", "final", "pairs2", "selection2", "round3"],
                        required=True,
                        help="thresholds: τ ızgarası doğrulamada (eğitimden önce); validation: doğrulama çiftleri "
                             "(tekrarlanabilir); final: yeni test çiftleri (bir kez); pairs2: ikinci turun "
                             "kümeleri; selection2: ikinci turun seçim kümesi (tekrarlanabilir); round3: üçüncü "
                             "tur, --set ile")
    parser.add_argument("--set", choices=["selection", "confirmation", "test"], default="selection",
                        help="round3 için küme: selection (tekrarlanabilir), confirmation ve test (birer kez; test "
                             "yalnızca teyit kuralı sağlanırsa)")
    parser.add_argument("--round3-models", type=Path,
                        help="üçüncü turun modellerinin klasörü (varsayılan: modeller klasöründe rl3/)")
    parser.add_argument("--costs", default=",".join(f"{c:g}" for c in COSTS))
    parser.add_argument("--pair-seed", type=int, default=0)
    parser.add_argument("--validation-pairs", type=int, default=2000)
    parser.add_argument("--final-pairs", type=int, default=5000)
    parser.add_argument("--old-test-pairs", type=int, default=2000, help="dışlanan eski kapı test çifti sayısı")
    parser.add_argument("--max-distance", type=int, default=3)
    parser.add_argument("--models", type=Path, help="RL modellerinin klasörü (varsayılan: modeller klasöründe rl/)")
    parser.add_argument("--model", action="append", default=[],
                        help="ek model, yalnızca doğrulamada: c:etiket=yol (ör. 0.02:pilot=rl/ppo_c0.02_seed0)")
    parser.add_argument("--round2-models", type=Path,
                        help="ikinci turun modellerinin klasörü (varsayılan: modeller klasöründe rl2/)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--again", action="store_true", help="nihai testi yeniden çalıştır (önerilmez)")
    args = parser.parse_args(argv)

    graph, _articles, _information, meta, splits = training.load_trained("trwiki")
    costs = [float(x) for x in args.costs.split(",")]
    taus = training.choose_thresholds(meta["threshold_table"], costs)
    model_dir = args.models or datasets.model_dir("trwiki") / "rl"
    model_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "pairs2":
        round2_pair_report(graph, splits, args, model_dir / "pairs")
        return
    if args.stage == "selection2":
        round2_dir = args.round2_models or datasets.model_dir("trwiki") / ROUND2_DIR
        round2_selection(graph, splits, args, costs, model_dir, round2_dir)
        return
    if args.stage == "round3":
        round2_dir = args.round2_models or datasets.model_dir("trwiki") / ROUND2_DIR
        round3_dir = args.round3_models or datasets.model_dir("trwiki") / ROUND3_DIR
        round3_evaluation(graph, splits, args, costs, model_dir, round2_dir, round3_dir, args.set)
        return
    selection_path, final_path = model_dir / "selection.json", model_dir / "final.json"
    started = time.perf_counter()

    if args.stage in ("thresholds", "validation"):
        pairs = validation_pairs(graph, splits, args.validation_pairs, args.pair_seed, args.max_distance)
        title = f"doğrulama · {len(pairs)} çift (doğrulama hedefleri, üreteç [{args.pair_seed}, 3])"
    else:
        if not selection_path.exists():
            raise SystemExit("Önce doğrulama aşamasını çalıştırın: python -m rl_evaluation --stage validation")
        if final_path.exists() and not args.again:
            raise SystemExit(f"Nihai test daha önce çalıştırıldı: {final_path}. Sonuçlar orada; yeniden "
                             "çalıştırmak için --again (her yeni bakış raporda belirtilmelidir).")
        old = gate_pairs(graph, splits, {"validation": 1, "test": args.old_test_pairs}, args.pair_seed,
                         args.max_distance)["test"]
        pairs = final_pairs(graph, splits, args.final_pairs, args.pair_seed, args.max_distance, old)
        title = (f"NİHAİ TEST · {len(pairs)} yeni çift (test hedefleri, üreteç [{args.pair_seed}, 5], "
                 f"eski {len(old)} kapı test çifti dışlandı)")
    print(f"trwiki · {title} · en kısa yol ≤ {args.max_distance} · {args.workers} süreç", flush=True)

    states_dir = datasets.model_dir("trwiki") / STATES
    executor = ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                   initargs=("trwiki", pairs.starts, pairs.targets, False,
                                             str(states_dir / "gate_classifier.txt")))
    play = player(Workers(executor), pairs, started)

    if args.stage == "thresholds":
        grid = sorted((float(t) for t in meta["threshold_table"]), key=float)
        table = {}
        for tau in grid:
            m = play(("expert", tau))
            table[f"{tau:g}"] = {"penalized_clicks": float(m.penalized_clicks().mean()), "peeks": float(m.peeks.mean()),
                                 "success": float(m.reached.mean())}
        short = training.choose_thresholds(table, COSTS)
        print(f"\n{'τ':>6s} {'cezalı tık.':>11s} {'göz atma':>9s} {'başarı':>7s}  "
              + " ".join(f"{f'c={c:g}':>8s}" for c in COSTS))
        for t, row in table.items():
            print(f"{t:>6s} {row['penalized_clicks']:11.2f} {row['peeks']:9.1f} {100 * row['success']:6.1f}%  "
                  + " ".join(f"{row['penalized_clicks'] + c * row['peeks']:8.2f}" for c in COSTS))
        print("Seçilen τ (kısa yollu doğrulama): " + ", ".join(f"c={k}: {v:g}" for k, v in short.items())
              + " · Aşama 4: " + ", ".join(f"c={k}: {v:g}" for k, v in training.choose_thresholds(
                  meta["threshold_table"], COSTS).items()))
        path = model_dir / THRESHOLDS
        path.write_text(json.dumps({"pair_seed": args.pair_seed, "pairs": len(pairs), "max_distance": args.max_distance,
                                    "table": table, "taus": short}, indent=2), encoding="utf-8")
        print(f"Kaydedildi: {path}")
        executor.shutdown()
        return

    short_taus = load_thresholds(model_dir, args.pair_seed, args.validation_pairs, args.max_distance)
    if args.stage == "validation":
        gated = [("expert", 0.0)] + [("gate", t, m) for m in MODES for t in theta_grid(states_dir)]
        for spec in gated:
            play(spec)
        gate_choice = {f"{c:g}": min(gated, key=lambda s, c=c: play(s).penalized(c).mean()) for c in costs}
        extras: dict[str, list[dict]] = {}
        for item in args.model:
            c_text, rest = item.split(":", 1)
            label, path = rest.split("=", 1)
            extras.setdefault(f"{float(c_text):g}", []).append({"label": label, "path": path})
        models = {f"{c:g}": saved_models(model_dir, c) for c in costs}
        selection = {"pair_seed": args.pair_seed, "max_distance": args.max_distance, "taus": taus,
                     "short_taus": {f"{c:g}": short_taus[f"{c:g}"] for c in costs},
                     "gate": {k: list(v) for k, v in gate_choice.items()}, "models": models}
        selection_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Seçimler kaydedildi: {selection_path}", flush=True)
    else:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        gate_choice = {k: tuple(v) for k, v in selection["gate"].items()}
        models, extras = selection["models"], {}
        if selection["taus"] != taus or any(selection["short_taus"][f"{c:g}"] != short_taus[f"{c:g}"] for c in costs):
            raise SystemExit("Eşik kuralı τ değerleri doğrulamadakinden farklı; önce doğrulamayı yeniden çalıştırın.")

    results, decisions = {}, {}
    for c in costs:
        key = f"{c:g}"
        reference_name, reference_tau = REFERENCE[c]
        reference = play(("expert", reference_tau))
        rows = [(f"referans: {expert_label(reference_tau)}", reference)]
        shown = {reference_tau}
        for tau, note in ((0.0, ""), (taus[key], " (Aşama 4)"), (short_taus[key], " (kısa doğr.)"), (np.inf, "")):
            if tau not in shown:
                shown.add(tau)
                rows.append((expert_label(tau) + (note if 0 < tau < np.inf else ""), play(("expert", tau))))
        rows.append((spec_label(gate_choice[key]), play(gate_choice[key])))
        rl = [(m["label"], play(("model", m["path"]))) for m in models.get(key, [])]
        rl += [(m["label"], play(("model", m["path"]))) for m in extras.get(key, [])]
        rows += rl + [("kâhin (alt sınır, oynanabilir değil)", play(("oracle",)))]
        results[key] = report(c, rows, reference)
        seeds = [m for label, m in rl if label.startswith("RL tohum")]
        if seeds:
            decisions[key] = gate_decision(c, seeds, reference) | {"seeds": len(seeds), "reference": reference_name}
            if short_taus[key] != reference_tau:
                tuned = gate_decision(c, seeds, play(("expert", short_taus[key])))
                decisions[key]["versus_tuned"] = {"tau": short_taus[key], "cost": tuned["reference_cost"],
                                                  "difference": tuned["difference"],
                                                  "half_width": tuned["half_width"]}
    executor.shutdown()

    if decisions:
        print(f"\nRL (tohum ortalaması) − referans · {title}")
        print(f"{'c':>6s} {'tohum':>6s} {'RL':>8s} {'referans':22s} {'maliyet':>8s} {'fark (± %95 GA)':>18s}")
        for key, d in decisions.items():
            interval = f"{d['difference']:+.2f} ±{d['half_width']:.2f}"
            print(f"{float(key):6g} {d['seeds']:6d} {d['rl']:8.2f} {d['reference']:22s} {d['reference_cost']:8.2f} "
                  f"{interval:>18s}")
            if "versus_tuned" in d:
                t = d["versus_tuned"]
                interval = f"{t['difference']:+.2f} ±{t['half_width']:.2f}"
                name = f"ek: eşik τ={t['tau']:g} (kısa doğr.)"
                print(f"{'':6s} {'':6s} {'':8s} {name:22s} {t['cost']:8.2f} {interval:>18s}")
    if args.stage == "final":
        final_path.write_text(json.dumps({"pairs": len(pairs), "selection": selection, "results": results,
                                          "gate": decisions}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Nihai sonuçlar kaydedildi: {final_path}")


if __name__ == "__main__":
    main()
