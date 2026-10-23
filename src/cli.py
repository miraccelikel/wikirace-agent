"""wikirace komut satırı.

    wikirace eval --graph wikispeedia --agents random,title-greedy,intro-greedy,bfs --cost 0.05,0.2,0.5

Bir grafı, ajan listesini ve göz atma maliyeti c'yi alır; ajanları aynı test
çiftlerinde bilgi maliyetli kurallarla oynatır ve sonuç tablosunu yazdırır.
Aynı tohumla çalıştırıldığında aynı sonucu verir.

--rules west-leskovec, West ve Leskovec (2012) ile karşılaştırma içindir:
makalenin Algoritma 1'i, göz atma maliyeti olmadan (ajanlar: random, sbn, bfs).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

import westleskovec
from agents import AGENT_NAMES, make_agent
from data import embeddings, trwiki_graph, trwiki_texts, wikispeedia
from evaluate import Summary, breakdown_by_distance, human_missions, paired, run_agent, summarize_games
from game import N_CANDIDATES
from information import EmbeddingInformation, TfidfInformation
from pairs import random_pairs, stratified_pairs

RULES = {"cost": AGENT_NAMES, "west-leskovec": ["random", "sbn", "bfs"]}
DEFAULT_COSTS = "0.05,0.2,0.5"  # öneri belgesinde denenen üç c değeri


def format_summaries(summaries: list[Summary], costs: list[float], show_gave_up: bool) -> str:
    header = f"{'ajan':<16}{'oyun':>7}{'başarı':>9}"
    header += f"{'bırakılan':>11}" if show_gave_up else ""
    header += f"{'tıklama':>9}{'göz atma':>10}" + "".join(f"{f'maliyet c={c:g}':>15}" for c in costs)
    header += f"{'ort. ek yük':>13}{'medyan':>8}{'uzun yol':>10}"
    lines = [header, "-" * len(header)]
    for s in summaries:
        line = f"{s.name:<16}{s.games:>7}{s.success_rate:>9.1%}"
        line += f"{s.gave_up:>11}" if show_gave_up else ""
        line += f"{s.mean_clicks:>9.2f}{s.mean_peeks:>10.2f}"
        line += "".join(f"{s.mean_costs[c]:>15.2f}" if c in s.mean_costs else f"{'—':>15}" for c in costs)
        line += f"{s.mean_overhead:>13.2f}{s.median_overhead:>8.2f}{s.long_rate:>10.1%}"
        lines.append(line)
    return "\n".join(lines)


def format_breakdown(breakdowns: dict[str, dict[int, Summary]]) -> str:
    levels = sorted({d for b in breakdowns.values() for d in b})
    header = f"{'ajan':<16}" + "".join(f"{f'ℓ*={d}':>16}" for d in levels)
    counts = next(iter(breakdowns.values()))
    lines = [
        header,
        f"{'(oyun sayısı)':<16}" + "".join(f"{counts[d].games if d in counts else 0:>16}" for d in levels),
        "-" * len(header),
    ]
    for name, by_level in breakdowns.items():
        cells = []
        for d in levels:
            s = by_level.get(d)
            if s is None or s.games == s.gave_up:
                cells.append("—")  # bu seviyede oyun yok ya da hepsi bırakıldı
            elif s.reached == 0:
                cells.append(f"{0:>7.0%} /   —  ")
            else:
                cells.append(f"{s.success_rate:>7.0%} / {s.mean_overhead:<5.2f}")
        lines.append(f"{name:<16}" + "".join(f"{c:>16}" for c in cells))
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
    if args.graph == "wikispeedia" and args.text != "tfidf":
        raise SystemExit("Gömmeler yalnızca Türkçe alt graf için hesaplanır (--graph trwiki)")

    if args.graph == "wikispeedia":
        graph, articles = wikispeedia.build_graph()
    else:
        subgraph = trwiki_graph.Subgraph.load(trwiki_graph.SUBGRAPH_PATH)
        graph, articles = subgraph.graph, subgraph.titles
    node_ids = {article: i for i, article in enumerate(articles)}

    rng = np.random.default_rng(args.seed)
    humans = None
    if args.test_set == "random":
        pairs = random_pairs(graph, args.pairs, rng)
    elif args.test_set == "stratified":
        pairs = stratified_pairs(graph, args.per_level, rng)
    else:
        humans = human_missions(graph, node_ids, wikispeedia.load_human_paths(), args.min_plays)
        pairs = humans.pairs

    if args.rules == "cost":
        if args.graph == "wikispeedia":
            information = TfidfInformation(*wikispeedia.load_title_intro_tfidf(articles))
        elif args.text == "tfidf":
            information = TfidfInformation(*trwiki_texts.load_title_intro_tfidf())
        else:
            information = EmbeddingInformation(*embeddings.load_embeddings(args.text))
        details = f"metin {args.text} · tıklama sınırı {args.max_clicks} · {args.candidates} aday"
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

    summaries = [humans.summary()] if humans else []
    all_results = {}
    breakdowns = {}
    rows = []
    for name in agent_names:
        started = time.perf_counter()
        if args.rules == "cost":
            results = run_agent(graph, information, make_agent(name, graph), pairs, args.max_clicks, args.seed,
                                args.candidates)
        else:
            results = westleskovec.run(graph, scorers[name], pairs, args.seed, args.give_up)
        print(f"  {name}: {time.perf_counter() - started:.1f} sn", file=sys.stderr)
        all_results[name] = results
        summaries.append(summarize_games(name, results, pairs.distances, costs))
        breakdowns[name] = breakdown_by_distance(name, results, pairs.distances)
        for r, d in zip(results, pairs.distances.tolist(), strict=True):
            rows.append([name, articles[r.start], articles[r.target], d, r.clicks, r.peeks, r.reached,
                         getattr(r, "gave_up", False)])

    print(format_summaries(summaries, costs, show_gave_up=args.rules == "west-leskovec"))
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wikirace", description="Wikirace ajanı araçları")
    commands = parser.add_subparsers(dest="command", required=True)

    ev = commands.add_parser("eval", help="ajanları test çiftlerinde oynatıp sonuç tablosu üretir")
    ev.add_argument("--graph", choices=["wikispeedia", "trwiki"], default="wikispeedia",
                    help="trwiki: Türkçe Vikipedi alt grafı (python -m data.trwiki_graph ile kurulur)")
    ev.add_argument("--text", choices=["tfidf", *embeddings.MODELS], default="tfidf",
                    help="başlık ve giriş puanlarının metin temsili (gömmeler yalnızca trwiki için)")
    ev.add_argument("--rules", choices=list(RULES), default="cost",
                    help="cost: bilgi maliyetli oyun; west-leskovec: makalenin Algoritma 1'i (karşılaştırma için)")
    ev.add_argument("--agents", help="virgülle ayrılmış; cost: " + ", ".join(RULES["cost"])
                    + "; west-leskovec: " + ", ".join(RULES["west-leskovec"]) + " (varsayılan: hepsi)")
    ev.add_argument("--cost", default=DEFAULT_COSTS, help="göz atma maliyetleri c, virgülle ayrılmış")
    ev.add_argument("--test-set", choices=["random", "stratified", "human"], default="random",
                    help="random: en büyük güçlü bağlı bileşenden rastgele çiftler; stratified: her en kısa "
                         "yol uzunluğundan eşit sayıda çift; human: insanların en az --min-plays kez oynadığı görevler")
    ev.add_argument("--pairs", type=int, default=1000, help="random test seti için çift sayısı")
    ev.add_argument("--per-level", type=int, default=200, help="stratified test seti için seviye başına çift")
    ev.add_argument("--min-plays", type=int, default=4, help="human test seti için en az oynanma sayısı")
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--max-clicks", type=int, default=100, help="tıklama sınırı (cost kuralları)")
    ev.add_argument("--candidates", type=int, default=N_CANDIDATES, help="aday sayısı (cost kuralları)")
    ev.add_argument("--give-up", type=float, default=0.0,
                    help="her adımda aramayı bırakma olasılığı ρ (west-leskovec kuralları)")
    ev.add_argument("--csv", type=Path, help="oyun bazında sonuçların yazılacağı CSV dosyası")
    ev.set_defaults(func=run_eval)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
