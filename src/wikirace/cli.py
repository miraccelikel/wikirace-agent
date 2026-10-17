"""wikirace komut satırı.

    wikirace eval --graph wikispeedia --agents random,greedy-tfidf-noloop,bfs --pairs 1000

Bir grafı ve ajan listesini alır, ajanları aynı test çiftlerinde oynatır ve
sonuç tablosunu yazdırır. Aynı tohumla çalıştırıldığında aynı sonucu verir.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from wikirace.agents import AGENT_NAMES, make_agent
from wikirace.data import wikispeedia
from wikirace.evaluate import RULES, Summary, breakdown_by_distance, human_missions, run_agent, summarize_games
from wikirace.pairs import random_pairs, stratified_pairs


def format_summaries(summaries: list[Summary]) -> str:
    header = f"{'ajan':<22}{'oyun':>7}{'başarı':>9}{'bırakılan':>11}{'ort. ek yük':>13}{'medyan':>9}{'uzun yol':>10}"
    lines = [header, "-" * len(header)]
    for s in summaries:
        lines.append(
            f"{s.name:<22}{s.games:>7}{s.success_rate:>9.1%}{s.gave_up:>11}"
            f"{s.mean_overhead:>13.2f}{s.median_overhead:>9.2f}{s.long_rate:>10.1%}"
        )
    return "\n".join(lines)


def format_breakdown(breakdowns: dict[str, dict[int, Summary]]) -> str:
    levels = sorted({d for b in breakdowns.values() for d in b})
    header = f"{'ajan':<22}" + "".join(f"{f'ℓ*={d}':>16}" for d in levels)
    counts = next(iter(breakdowns.values()))
    lines = [
        header,
        f"{'(oyun sayısı)':<22}" + "".join(f"{counts[d].games if d in counts else 0:>16}" for d in levels),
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
        lines.append(f"{name:<22}" + "".join(f"{c:>16}" for c in cells))
    return "\n".join(lines)


def run_eval(args: argparse.Namespace) -> None:
    graph, titles = wikispeedia.build_graph()
    node_ids = {title: i for i, title in enumerate(titles)}
    agent_names = [name.strip() for name in args.agents.split(",") if name.strip()]
    needs_tfidf = any(name.startswith("greedy-tfidf") for name in agent_names)
    index = wikispeedia.load_tfidf(titles) if needs_tfidf else None
    agents = [make_agent(name, graph, index) for name in agent_names]

    rng = np.random.default_rng(args.seed)
    humans = None
    if args.test_set == "random":
        pairs = random_pairs(graph, args.pairs, rng)
    elif args.test_set == "stratified":
        pairs = stratified_pairs(graph, args.per_level, rng)
    else:
        humans = human_missions(graph, node_ids, wikispeedia.load_human_paths(), args.min_plays)
        pairs = humans.pairs

    max_steps = args.max_steps or 2 * graph.n_nodes  # 0: döngüsüz ajan için fiilen sınırsız
    limit = "yok" if args.max_steps == 0 or args.rules == "west-leskovec" else args.max_steps
    print(
        f"{args.graph} · {args.test_set} test seti · {len(pairs)} çift · tohum {args.seed} · kurallar {args.rules} · "
        f"adım sınırı {limit} · bırakma olasılığı {args.give_up}\n"
    )

    summaries = [humans.summary()] if humans else []
    breakdowns = {}
    rows = []
    for agent in agents:
        started = time.perf_counter()
        results = run_agent(graph, agent, pairs, max_steps, args.seed, args.give_up, args.rules)
        print(f"  {agent.name}: {time.perf_counter() - started:.1f} sn", file=sys.stderr)
        summaries.append(summarize_games(agent.name, results, pairs.distances))
        breakdowns[agent.name] = breakdown_by_distance(agent.name, results, pairs.distances)
        for r, d in zip(results, pairs.distances.tolist(), strict=True):
            rows.append([agent.name, titles[r.start], titles[r.target], d, r.length, r.reached, r.gave_up])

    print(format_summaries(summaries))
    print("\nEn kısa yol uzunluğuna göre (başarı / ortalama ek yük):")
    print(format_breakdown(breakdowns))

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["agent", "start", "target", "shortest", "length", "reached", "gave_up"])
            writer.writerows(rows)
        print(f"\nOyun bazında sonuçlar: {args.csv}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="wikirace", description="Wikirace ajanı araçları")
    commands = parser.add_subparsers(dest="command", required=True)

    ev = commands.add_parser("eval", help="ajanları test çiftlerinde oynatıp sonuç tablosu üretir")
    ev.add_argument("--graph", choices=["wikispeedia"], default="wikispeedia")
    ev.add_argument("--agents", default=",".join(AGENT_NAMES), help=f"virgülle ayrılmış: {', '.join(AGENT_NAMES)}")
    ev.add_argument("--test-set", choices=["random", "stratified", "human"], default="random",
                    help="random: en büyük güçlü bağlı bileşenden rastgele çiftler; stratified: her en kısa "
                         "yol uzunluğundan eşit sayıda çift; human: insanların en az --min-plays kez oynadığı görevler")
    ev.add_argument("--pairs", type=int, default=1000, help="random test seti için çift sayısı")
    ev.add_argument("--per-level", type=int, default=200, help="stratified test seti için seviye başına çift")
    ev.add_argument("--min-plays", type=int, default=4, help="human test seti için en az oynanma sayısı")
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--max-steps", type=int, default=100, help="adım sınırı (0: sınırsız)")
    ev.add_argument("--give-up", type=float, default=0.0, help="her adımda oyunu bırakma olasılığı (ρ)")
    ev.add_argument("--rules", choices=RULES, default="project",
                    help="project: öneri belgesindeki kurallar; west-leskovec: makaledeki Algoritma 1 "
                         "(yayımlanmış sonuçlarla karşılaştırma için, adım sınırı yok)")
    ev.add_argument("--csv", type=Path, help="oyun bazında sonuçların yazılacağı CSV dosyası")
    ev.set_defaults(func=run_eval)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
