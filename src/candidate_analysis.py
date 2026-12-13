"""Why text representations differ: candidate quality, tie-breaking and the Bilge comparison.

python -m candidate_analysis runs three analyses on the Turkish subgraph (all with fixed seeds):

1. Candidate rates by distance. For random (current page, target) states at shortest distance d, the share of the
   10 title-score candidates that bring the walker one click closer to the target, and the share that take it
   further away, per text representation (and over all links, as a reference). The random agent picks one of
   these candidates uniformly, so its success follows the rate of moving away at d = 2, where the last approach
   is hardest.
2. Random-agent controls on TF-IDF. Many TF-IDF title scores are exactly 0 (no shared word with the target), so
   the 10th candidate slot is often filled among tied links in link order, which is page-id order: older, more
   linked articles first. The share of such states is measured, and the same games are replayed with ties broken
   at random, and with a random agent that chooses among all links (independent of the representation).
3. Bilge against TF-IDF: paired penalized-cost differences of the greedy agents on the same pairs.
"""
import argparse
from collections.abc import Sequence

import numpy as np

from agents import IntroGreedyAgent, RandomAgent, TitleGreedyAgent
from evaluate import paired_penalized_cost, run_agent
from game import N_CANDIDATES
from graph import Graph
from information import Information
from pairs import random_pairs

MAX_CLICKS = 100
FAILURE_CLICKS = 100.0
COSTS = (0.005, 0.01, 0.02, 0.03)
DISTANCES = (2, 3, 4, 5)
ALL_LINKS = "tüm linkler"


class TieBrokenInformation:
    """Title scores with ties broken at random instead of by link order; intro scores unchanged."""

    def __init__(self, information: Information, seed: int):
        self.information = information
        self.rng = np.random.default_rng(seed)

    def title_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        scores = self.information.title_scores(candidates, target, current, step)
        # Far below any real score gap (scores are float64 similarities), so only exact ties are reordered
        return scores + 1e-9 * self.rng.random(len(candidates))

    def intro_scores(self, candidates: np.ndarray, target: int, current: int = -1, step: int = 0) -> np.ndarray:
        return self.information.intro_scores(candidates, target, current, step)


class AllLinksRandomAgent(RandomAgent):
    """Random agent that chooses among all unvisited links: the representation plays no part."""

    name = "random-all"
    sees_all_links = True


def candidate_rates(
    graph: Graph,
    informations: dict[str, Information],
    rng: np.random.Generator,
    n_targets: int = 600,
    per_distance: int = 3,
    distances: Sequence[int] = DISTANCES,
    n_candidates: int = N_CANDIDATES,
) -> dict[tuple[str, int], tuple[float, float, int]]:
    """(representation, d) -> (share of candidates one click closer, share further away, number of states).

    States: for each random target, up to per_distance random pages at shortest distance d from it. Pages with
    at most n_candidates links are skipped (every link is a candidate, so representations cannot differ) and so
    are pages that link to the target (the game clicks it directly).
    """
    nodes = graph.largest_scc()
    rates: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for _ in range(n_targets):
        target = int(rng.choice(nodes))
        dist = graph.distances_to(target)
        for d in distances:
            pool = nodes[dist[nodes] == d]
            for current in rng.choice(pool, min(per_distance, pool.size), replace=False).tolist():
                links = graph.neighbors(current)
                if links.size <= n_candidates or np.any(links == target):
                    continue
                closer, further = dist[links] == d - 1, dist[links] > d
                rates.setdefault((ALL_LINKS, d), []).append((closer.mean(), further.mean()))
                for name, information in informations.items():
                    scores = information.title_scores(links, target, current, 0)
                    top = np.argsort(-scores, kind="stable")[:n_candidates]  # the game's candidate selector
                    rates.setdefault((name, d), []).append((closer[top].mean(), further[top].mean()))
    return {
        key: (float(np.mean([c for c, _ in values])), float(np.mean([f for _, f in values])), len(values))
        for key, values in rates.items()
    }


def tie_cut_share(
    graph: Graph,
    information: Information,
    rng: np.random.Generator,
    n_states: int = 2000,
    n_candidates: int = N_CANDIDATES,
) -> float:
    """Share of random (page, target) states where the last candidate slot is decided by a tie.

    That is, the n-th highest title score is shared by a link that is left out, so the stable sort picks among the
    tied links by their position in the link list. Pages with at most n_candidates links and pages that link to
    the target are skipped, as in candidate_rates.
    """
    nodes = graph.largest_scc()
    cut = total = 0
    while total < n_states:
        current, target = (int(v) for v in rng.choice(nodes, 2, replace=False))
        links = graph.neighbors(current)
        if links.size <= n_candidates or np.any(links == target):
            continue
        scores = information.title_scores(links, target, current, 0)
        order = np.argsort(-scores, kind="stable")
        total += 1
        cut += bool(np.any(scores[order[n_candidates:]] == scores[order[n_candidates - 1]]))
    return cut / total


def in_degree_by_node_quarter(graph: Graph) -> list[float]:
    """Mean number of incoming links in each quarter of the node order (page-id order in the Turkish subgraph)."""
    incoming = graph.reversed.out_degree()
    return [float(incoming[part].mean()) for part in np.array_split(np.arange(graph.n_nodes), 4)]


def _success(results) -> float:
    return float(np.mean([r.reached for r in results]))


def _penalized(results) -> float:
    return float(np.mean([r.clicks if r.reached else FAILURE_CLICKS for r in results]))


def _print_rates(rates: dict[tuple[str, int], tuple[float, float, int]], names: list[str]) -> None:
    print("\n1. Adaylar içinde hedefe yaklaştıran / uzaklaştıran link oranı, "
          "mevcut sayfanın hedefe mesafesine (d) göre")
    print(f"{'temsil':14s}" + "".join(f"{f'd={d}':>18s}" for d in DISTANCES))
    for name in [ALL_LINKS, *names]:
        print(f"{name:14s}" + "".join(
            f"{f'%{100 * rates[(name, d)][0]:.1f} / %{100 * rates[(name, d)][1]:.1f}':>18s}" for d in DISTANCES))
    print(f"{'durum sayısı':14s}" + "".join(f"{rates[(ALL_LINKS, d)][2]:>18d}" for d in DISTANCES))


def main(argv: list[str] | None = None) -> None:
    import datasets

    parser = argparse.ArgumentParser(
        description="Metin temsillerinin aday seçimini ve Bilge ile TF-IDF'i karşılaştırır "
                    "(Türkçe alt graf; Bilge gömmeleri gerekir)")
    parser.add_argument("--pairs", type=int, default=10000, help="oyun çifti sayısı (wikirace eval ile aynı çiftler)")
    parser.add_argument("--seed", type=int, default=0, help="çiftlerin tohumu")
    parser.add_argument("--targets", type=int, default=600, help="aday oranları için rastgele hedef sayısı")
    args = parser.parse_args(argv)

    graph, articles = datasets.load_graph("trwiki")
    names = datasets.EVAL_TEXTS["trwiki"]
    informations = {name: datasets.load_information("trwiki", name, articles) for name in names}
    print(f"trwiki · {args.pairs} çift · tohum {args.seed} · "
          f"aday oranları: {args.targets} hedef (tohum {args.seed + 2})")

    _print_rates(candidate_rates(graph, informations, np.random.default_rng(args.seed + 2), args.targets), names)

    # Same pairs as wikirace eval --graph trwiki --pairs N --seed S
    pairs = random_pairs(graph, args.pairs, np.random.default_rng(args.seed))

    def play(information: Information, agent) -> list:
        return run_agent(graph, information, agent, pairs, MAX_CLICKS, args.seed)

    print("\n2. TF-IDF'te eşitlikler ve rastgele ajan (aynı çiftler)")
    for name in names:
        share = tie_cut_share(graph, informations[name], np.random.default_rng(args.seed + 3))
        print(f"10. aday yeri eşitlikle belirlenen durumlar, {name}: %{100 * share:.1f}")
    quarters = ", ".join(f"{v:.1f}" for v in in_degree_by_node_quarter(graph))
    print(f"Düğüm sırasının (sayfa kimliği) çeyreklerinde ortalama gelen link: {quarters}")
    print(f"{'temsil / ajan':44s} {'başarı':>8s} {'cezalı maliyet':>15s}")
    rows = [(f"random, {name}", informations[name], RandomAgent()) for name in names]
    rows += [
        ("random, TF-IDF, eşitlikler rastgele", TieBrokenInformation(informations["tfidf"], args.seed + 123),
         RandomAgent()),
        ("random, tüm linklerden (temsilden bağımsız)", informations["tfidf"], AllLinksRandomAgent()),
    ]
    for label, information, agent in rows:
        results = play(information, agent)
        print(f"{label:44s} {100 * _success(results):7.1f}% {_penalized(results):15.2f}", flush=True)

    print("\n3. Bilge − TF-IDF, eşleştirilmiş cezalı maliyet farkı (ortalama ± %95 güven aralığı yarı genişliği)")
    games = {
        (text, agent.name): play(informations[text], agent)
        for text in ("bilge", "tfidf")
        for agent in (TitleGreedyAgent(), IntroGreedyAgent())
    }
    comparisons = [
        ("Bilge başlık − TF-IDF başlık", ("bilge", "title-greedy"), ("tfidf", "title-greedy")),
        ("Bilge başlık − TF-IDF giriş", ("bilge", "title-greedy"), ("tfidf", "intro-greedy")),
        ("Bilge giriş − TF-IDF giriş", ("bilge", "intro-greedy"), ("tfidf", "intro-greedy")),
        ("Bilge giriş − Bilge başlık", ("bilge", "intro-greedy"), ("bilge", "title-greedy")),
    ]
    print(f"{'karşılaştırma':32s}" + "".join(f"{f'c={c:g}':>16s}" for c in COSTS))
    for label, a, b in comparisons:
        cells = []
        for c in COSTS:
            mean, half_width = paired_penalized_cost(games[a], games[b], c, FAILURE_CLICKS)
            cells.append(f"{mean:+.2f} ±{half_width:.2f}")
        print(f"{label:32s}" + "".join(f"{cell:>16s}" for cell in cells))


if __name__ == "__main__":
    main()
