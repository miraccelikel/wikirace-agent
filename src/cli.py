"""wikirace command line.

    wikirace eval --graph wikispeedia --agents random,title-greedy,intro-greedy,bfs --cost 0.005,0.01,0.02,0.03

Takes a graph, a list of agents and the peek cost c; plays the agents on the same test
pairs under the information-cost rules and prints the results table. Runs with the
same seed give the same result.

--rules west-leskovec is for the comparison with West and Leskovec (2012): Algorithm 1
of the paper, without peek costs (agents: random, sbn, bfs).
"""
import argparse
import csv
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

import datasets
import training
import westleskovec
from agents import AGENT_NAMES, ThresholdAgent, make_agent
from data import wikispeedia
from evaluate import (
    Summary,
    breakdown_by_distance,
    human_missions,
    paired,
    paired_penalized_cost,
    run_agent,
    summarize_games,
)
from game import N_CANDIDATES
from pairs import random_pairs, stratified_pairs

RULES = {"cost": AGENT_NAMES, "west-leskovec": ["random", "sbn", "bfs"]}
DEFAULT_COSTS = ",".join(f"{c:g}" for c in training.COSTS)  # c values chosen by the Phase 4 decision


def format_summaries(summaries: list[Summary], costs: list[float], show_gave_up: bool) -> str:
    header = f"{'ajan':<20}{'oyun':>7}{'başarı':>9}"
    header += f"{'bırakılan':>11}" if show_gave_up else ""
    header += f"{'tıklama':>9}{'göz atma':>10}" + "".join(f"{f'maliyet c={c:g}':>17}" for c in costs)
    header += f"{'ort. ek yük':>13}{'medyan':>8}{'uzun yol':>10}"
    lines = [header, "-" * len(header)]
    for s in summaries:
        line = f"{s.name:<20}{s.games:>7}{s.success_rate:>9.1%}"
        line += f"{s.gave_up:>11}" if show_gave_up else ""
        line += f"{s.mean_clicks:>9.2f}{s.mean_peeks:>10.2f}"
        line += "".join(f"{s.mean_costs[c]:>17.2f}" if c in s.mean_costs else f"{'—':>17}" for c in costs)
        line += f"{s.mean_overhead:>13.2f}{s.median_overhead:>8.2f}{s.long_rate:>10.1%}"
        lines.append(line)
    return "\n".join(lines)


def format_penalized(summaries: list[Summary], costs: list[float]) -> str:
    header = f"{'ajan':<20}" + "".join(f"{f'c={c:g}':>10}" for c in costs)
    lines = [header, "-" * len(header)]
    for s in summaries:
        if s.penalized_costs:
            lines.append(f"{s.name:<20}" + "".join(f"{s.penalized_costs[c]:>10.2f}" for c in costs))
    return "\n".join(lines)


PENALIZED_COMPARISONS = [
    ("eşik kuralı − hiç göz atmayan", "threshold", "title-greedy"),
    ("hep göz atan − hiç göz atmayan", "intro-greedy", "title-greedy"),
    ("kâhin − eşik kuralı", "oracle", "threshold"),
    ("kâhin − hiç göz atmayan", "oracle", "title-greedy"),
]


def format_penalized_pairs(results: dict[str, list], costs: list[float], failure_clicks: float,
                           threshold_name: Callable[[float], str]) -> str:
    """Paired penalized cost differences for the comparisons whose agents were played."""

    def name_at(agent: str, c: float) -> str:
        return threshold_name(c) if agent == "threshold" else agent

    lines = []
    for label, a, b in PENALIZED_COMPARISONS:
        if not all(name_at(agent, c) in results for agent in (a, b) for c in costs):
            continue
        cells = []
        for c in costs:
            mean, half = paired_penalized_cost(results[name_at(a, c)], results[name_at(b, c)], c, failure_clicks)
            cells.append(f"{mean:+.2f} ±{half:.2f}")
        lines.append(f"{label:<32}" + "".join(f"{cell:>16}" for cell in cells))
    if not lines:
        return ""
    header = f"{'karşılaştırma':<32}" + "".join(f"{f'c={c:g}':>16}" for c in costs)
    return "\n".join([header, "-" * len(header), *lines])


def format_breakdown(breakdowns: dict[str, dict[int, Summary]]) -> str:
    levels = sorted({d for b in breakdowns.values() for d in b})
    header = f"{'ajan':<20}" + "".join(f"{f'ℓ*={d}':>16}" for d in levels)
    counts = next(iter(breakdowns.values()))
    lines = [
        header,
        f"{'(oyun sayısı)':<20}" + "".join(f"{counts[d].games if d in counts else 0:>16}" for d in levels),
        "-" * len(header),
    ]
    for name, by_level in breakdowns.items():
        cells = []
        for d in levels:
            s = by_level.get(d)
            if s is None or s.games == s.gave_up:
                cells.append("—")  # no games at this level, or all of them were abandoned
            elif s.reached == 0:
                cells.append(f"{0:>7.0%} /   —  ")
            else:
                cells.append(f"{s.success_rate:>7.0%} / {s.mean_overhead:<5.2f}")
        lines.append(f"{name:<20}" + "".join(f"{c:>16}" for c in cells))
    return "\n".join(lines)


def format_paired(title_results: list, intro_results: list, distances: np.ndarray) -> str:
    overall = paired(title_results, intro_results)
    lines = [
        f"  yalnız başlık kazandı {overall.only_a}, yalnız giriş kazandı {overall.only_b}, ikisi de {overall.both}",
        f"{'':2}{'ℓ*':<8}{'ortak oyun':>11}{'tıklama başlık':>16}{'tıklama giriş':>15}{'fark':>14}"
        f"{'göz atma':>10}{'c*':>8}",
    ]
    groups = [("hepsi", np.ones(len(distances), dtype=bool))]
    groups += [(str(d), distances == d) for d in np.unique(distances)]
    for label, mask in groups:
        a = [r for r, keep in zip(title_results, mask, strict=True) if keep]
        b = [r for r, keep in zip(intro_results, mask, strict=True) if keep]
        p = paired(a, b)
        if p.both < 2:
            continue
        lines.append(
            f"{'':2}{label:<8}{p.both:>11}{p.clicks_a:>16.2f}{p.clicks_b:>15.2f}"
            f"{p.clicks_a - p.clicks_b:>8.2f} ±{p.click_diff_ci:<4.2f}{p.peeks_b:>10.1f}{p.break_even_cost:>8.3f}"
        )
    lines.append("  c*: her şeye göz atmanın kendini amorti ettiği maliyet (c < c* iken giriş açgözlüsü daha ucuz)")
    return "\n".join(lines)


def run_eval(args: argparse.Namespace) -> None:
    agent_names = RULES[args.rules]
    if args.agents:
        agent_names = [name.strip() for name in args.agents.split(",") if name.strip()]
    unknown = [name for name in agent_names if name not in RULES[args.rules]]
    if unknown:
        raise SystemExit(f"{args.rules} kurallarında olmayan ajan: {', '.join(unknown)} "
                         f"(seçenekler: {', '.join(RULES[args.rules])})")
    costs = [float(c) for c in args.cost.split(",")] if args.rules == "cost" else []
    if args.graph == "trwiki" and (args.rules == "west-leskovec" or args.test_set == "human"):
        raise SystemExit("West ve Leskovec protokolü ve insan görevleri yalnızca Wikispeedia'da vardır")
    if args.text not in [*datasets.EVAL_TEXTS[args.graph], "models"]:
        raise SystemExit(f"{args.graph} için metin temsili yok: {args.text}")
    models = args.text == "models"
    if models and (args.rules != "cost" or args.test_set != "random"):
        raise SystemExit("Mesafe modelleri yalnızca bilgi maliyetli kurallarla ve test hedefli rastgele çiftlerde "
                         "değerlendirilir (--rules cost --test-set random)")

    meta = None
    if models:
        graph, articles, information, meta, splits = training.load_trained(args.graph)
        target_nodes = splits["test"]  # targets never seen in training
    else:
        graph, articles = datasets.load_graph(args.graph)
        target_nodes = None
    node_ids = {article: i for i, article in enumerate(articles)}

    rng = np.random.default_rng(args.seed)
    humans = None
    if args.max_distance is not None and args.test_set != "random":
        raise SystemExit("--max-distance yalnızca random test setiyle kullanılır")
    if args.test_set == "random":
        pairs = random_pairs(graph, args.pairs, rng, target_nodes=target_nodes, max_distance=args.max_distance)
    elif args.test_set == "stratified":
        pairs = stratified_pairs(graph, args.per_level, rng)
    else:
        humans = human_missions(graph, node_ids, wikispeedia.load_human_paths(), args.min_plays)
        pairs = humans.pairs

    # The threshold rule depends on c: with the distance models a separate agent plays each c, with the τ
    # chosen from the validation games
    taus = training.choose_thresholds(meta["threshold_table"], costs) if models else {}
    trained_taus = {}
    if models and args.max_distance is not None and "threshold" in agent_names:
        # The τ stored by wikirace train was chosen on validation games of every length. On a restricted test
        # set the rule is tuned again on validation games restricted the same way, so that it is compared at
        # its best; the stored τ is also played if it differs.
        validation = random_pairs(graph, training.SIZES["validation"], np.random.default_rng([args.seed, 1]),
                                  target_nodes=splits["validation"], max_distance=args.max_distance)
        print(f"Eşik kuralı en kısa yolu ≤ {args.max_distance} olan {len(validation)} doğrulama oyununda "
              "yeniden ayarlanıyor:", file=sys.stderr)
        trained_taus = taus
        taus, _ = training.tune_thresholds(graph, information, validation, args.seed, costs, args.max_clicks,
                                           log=lambda message: print(message, file=sys.stderr))
    if args.rules == "cost":
        if not models:
            information = datasets.load_information(args.graph, args.text, articles)
        split = " · test hedefleri" if models else ""
        details = f"metin {args.text}{split} · tıklama sınırı {args.max_clicks} · {args.candidates} aday"
        if models and "threshold" in agent_names:
            details += " · eşikler " + ", ".join(f"c={c}: τ={tau:g}" for c, tau in taus.items())
            if trained_taus:
                details += (f" (en kısa yolu ≤ {args.max_distance} doğrulama oyunlarında; tüm doğrulama oyunlarında "
                            + ", ".join(f"τ={tau:g}" for tau in trained_taus.values()) + ")")
        if args.max_distance is not None:
            details += f" · en kısa yol ≤ {args.max_distance}"
    else:
        full_text = wikispeedia.load_full_text_tfidf(articles) if "sbn" in agent_names else None
        scorers = {
            "random": westleskovec.random_scorer,
            "sbn": westleskovec.similarity_scorer(full_text) if full_text else None,
            "bfs": westleskovec.bfs_scorer(graph),
        }
        details = f"bırakma olasılığı {args.give_up}"
    print(f"{args.graph} · {args.test_set} test seti · {len(pairs)} çift · tohum {args.seed} · "
          f"kurallar {args.rules} · {details}\n")

    players = []
    for name in agent_names:
        if name == "threshold" and models:
            players += [(f"threshold c={c:g}", ThresholdAgent(taus[f"{c:g}"])) for c in costs]
            players += [(f"threshold-tüm c={c:g}", ThresholdAgent(trained_taus[f"{c:g}"])) for c in costs
                        if trained_taus and trained_taus[f"{c:g}"] != taus[f"{c:g}"]]
        elif name == "threshold":
            players.append((f"threshold τ={args.tau:g}", ThresholdAgent(args.tau)))
        else:
            players.append((name, make_agent(name, graph, information=information) if args.rules == "cost" else None))

    summaries = [humans.summary()] if humans else []
    all_results = {}
    breakdowns = {}
    rows = []
    for name, agent in players:
        started = time.perf_counter()
        if args.rules == "cost":
            results = run_agent(graph, information, agent, pairs, args.max_clicks, args.seed, args.candidates)
        else:
            results = westleskovec.run(graph, scorers[name], pairs, args.seed, args.give_up)
        print(f"  {name}: {time.perf_counter() - started:.1f} sn", file=sys.stderr)
        all_results[name] = results
        failure_clicks = args.max_clicks if args.rules == "cost" else None
        summaries.append(summarize_games(name, results, pairs.distances, costs, failure_clicks))
        breakdowns[name] = breakdown_by_distance(name, results, pairs.distances)
        for r, d in zip(results, pairs.distances.tolist(), strict=True):
            rows.append([name, articles[r.start], articles[r.target], d, r.clicks, r.peeks, r.reached,
                         getattr(r, "gave_up", False)])

    print(format_summaries(summaries, costs, show_gave_up=args.rules == "west-leskovec"))
    if costs:
        print(f"\nCezalı maliyet: bütün oyunlar, kazanılamayan oyun {args.max_clicks} tıklama sayılır "
              "(başarısı farklı ajanları karşılaştırmak için)")
        print(format_penalized(summaries, costs))
        threshold_name = (lambda c: f"threshold c={c:g}") if models else (lambda c: f"threshold τ={args.tau:g}")
        pairs_table = format_penalized_pairs(all_results, costs, args.max_clicks, threshold_name)
        if pairs_table:
            print("\nCezalı maliyet farkı, eşleştirilmiş (aynı çiftler; ortalama ± %95 güven aralığı yarı genişliği):")
            print(pairs_table)
    print("\nEn kısa yol uzunluğuna göre (başarı / ortalama ek yük):")
    print(format_breakdown(breakdowns))
    if {"title-greedy", "intro-greedy"} <= all_results.keys():
        print("\nGöz atmanın değeri: başlık ve giriş açgözlüsü, eşleştirilmiş (ikisinin de kazandığı oyunlar)")
        print(format_paired(all_results["title-greedy"], all_results["intro-greedy"], pairs.distances))

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["agent", "start", "target", "shortest", "clicks", "peeks", "reached", "gave_up"])
            writer.writerows(rows)
        print(f"\nOyun bazında sonuçlar: {args.csv}")


def run_train(args: argparse.Namespace) -> None:
    sizes = {name: getattr(args, f"{name}_pairs") for name in training.SIZES}
    meta = training.train_and_evaluate(args.graph, args.seed, sizes)
    m = meta["metrics"]
    low, high = m["mae_difference_ci"]
    print(f"\nTest hedeflerinde ({m['states']} karar durumu):")
    print(f"  mesafe tahmin hatası (MAE): başlık {m['title_mae']:.3f}, giriş {m['intro_mae']:.3f}, "
          f"fark {m['title_mae'] - m['intro_mae']:.3f} (%95 güven aralığı {low:.3f} – {high:.3f})")
    print(f"  RMSE: başlık {m['title_rmse']:.3f}, giriş {m['intro_rmse']:.3f}")
    print(f"  recall@10: başlık modeli {m['recall_at_10']:.1%}, "
          f"yalnızca TF-IDF başlık benzerliği {m['baseline_recall_at_10']:.1%}")
    print(f"  en iyi aday iyi link: başlık modeli {m['title_precision_at_1']:.1%}, "
          f"giriş modeli (10 aday içinde) {m['intro_precision_at_1']:.1%}")
    print("Eşik kuralı: " + ", ".join(f"c={c}: τ={tau:g}" for c, tau in meta["thresholds"].items()))


def use_utf8_output() -> None:
    """Switches stdout and stderr to UTF-8 when their encoding cannot write the output's symbols.

    Help texts and tables use characters such as τ, ρ, × and ℓ. A Windows console writes them fine, but
    when the output is redirected to a file or a pipe Python falls back to the legacy code page (cp1254),
    which has no τ and fails with UnicodeEncodeError.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            "τρ×ℓ".encode(stream.encoding or "ascii")
        except (UnicodeEncodeError, LookupError):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    use_utf8_output()
    parser = argparse.ArgumentParser(prog="wikirace", description="Wikirace ajanı araçları")
    commands = parser.add_subparsers(dest="command", required=True)

    ev = commands.add_parser("eval", help="ajanları test çiftlerinde oynatıp sonuç tablosu üretir")
    ev.add_argument("--graph", choices=["wikispeedia", "trwiki"], default="wikispeedia",
                    help="trwiki: Türkçe Vikipedi alt grafı (python -m data.trwiki_graph ile kurulur)")
    ev.add_argument("--text", choices=["tfidf", "multilingual", "berturk", "bilge", "models"], default="tfidf",
                    help="başlık ve giriş puanları: metin benzerliği (gömmeler yalnızca trwiki için) ya da "
                         "models: wikirace train ile eğitilmiş mesafe modelleri (test hedeflerinde)")
    ev.add_argument("--rules", choices=list(RULES), default="cost",
                    help="cost: bilgi maliyetli oyun; west-leskovec: makalenin Algoritma 1'i (karşılaştırma için)")
    ev.add_argument("--agents", help="virgülle ayrılmış; cost: " + ", ".join(RULES["cost"])
                    + "; west-leskovec: " + ", ".join(RULES["west-leskovec"]) + " (varsayılan: hepsi)")
    ev.add_argument("--cost", default=DEFAULT_COSTS, help="göz atma maliyetleri c, virgülle ayrılmış")
    ev.add_argument("--test-set", choices=["random", "stratified", "human"], default="random",
                    help="random: en büyük güçlü bağlı bileşenden rastgele çiftler; stratified: her en kısa "
                         "yol uzunluğundan eşit sayıda çift; human: insanların en az --min-plays kez oynadığı görevler")
    ev.add_argument("--pairs", type=int, default=1000, help="random test seti için çift sayısı")
    ev.add_argument("--max-distance", type=int,
                    help="random test setinde yalnızca en kısa yolu en çok bu kadar tıklama olan çiftler (5. aşamanın "
                         "kısa yol oyunları: 3); mesafe modelleriyle eşik kuralı da aynı sınırlı doğrulama "
                         "oyunlarında yeniden ayarlanır")
    ev.add_argument("--per-level", type=int, default=200, help="stratified test seti için seviye başına çift")
    ev.add_argument("--min-plays", type=int, default=4, help="human test seti için en az oynanma sayısı")
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--max-clicks", type=int, default=100, help="tıklama sınırı (cost kuralları)")
    ev.add_argument("--candidates", type=int, default=N_CANDIDATES, help="aday sayısı (cost kuralları)")
    ev.add_argument("--give-up", type=float, default=0.0,
                    help="her adımda aramayı bırakma olasılığı ρ (west-leskovec kuralları)")
    ev.add_argument("--tau", type=float, default=0.05,
                    help="eşik kuralının τ'su (--text models dışında; modellerle her c için ayarlanmış τ kullanılır)")
    ev.add_argument("--csv", type=Path, help="oyun bazında sonuçların yazılacağı CSV dosyası")
    ev.set_defaults(func=run_eval)

    tr = commands.add_parser("train", help="başlık ve giriş mesafe modellerini eğitir, ölçer ve eşik kuralını ayarlar")
    tr.add_argument("--graph", choices=list(datasets.GRAPHS), default="trwiki")
    tr.add_argument("--seed", type=int, default=0, help="hedef bölümleri, çiftler ve modeller için tohum")
    for name, n in training.SIZES.items():
        tr.add_argument(f"--{name}-pairs", type=int, default=n, help=f"{name} bölümündeki çift sayısı")
    tr.set_defaults(func=run_train)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
