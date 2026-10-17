"""Değerlendirme: ajanları aynı çiftlerde oynatır ve West ve Leskovec (2012) ile aynı
tanımlarla ölçer.

- Başarı oranı: hedefe varılan oyunların, bırakılmayan oyunlara oranı.
- Ek yük: yol uzunluğu / en kısa yol uzunluğu (ℓ/ℓ*), başarılı oyunlarda.
- Uzun yol oranı: en kısa yolun iki katından uzun başarılı oyunların oranı.

Yol uzunluğu geri dönüşleri de sayar. Bırakılan oyunlar (give_up) ek yük ve uzun
yol hesabından çıkarılır.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from wikirace.game import Agent, GameResult, play
from wikirace.graph import Graph
from wikirace.pairs import Pairs, shortest_distances
from wikirace.westleskovec import play_algorithm1


@dataclass
class Summary:
    name: str
    games: int
    reached: int
    gave_up: int
    mean_overhead: float
    median_overhead: float
    long_rate: float

    @property
    def success_rate(self) -> float:
        played = self.games - self.gave_up
        return self.reached / played if played else float("nan")


def summarize(
    name: str, lengths: np.ndarray, distances: np.ndarray, reached: np.ndarray, gave_up: np.ndarray
) -> Summary:
    overhead = lengths[reached] / distances[reached]
    return Summary(
        name=name,
        games=len(lengths),
        reached=int(reached.sum()),
        gave_up=int(gave_up.sum()),
        mean_overhead=float(overhead.mean()) if overhead.size else float("nan"),
        median_overhead=float(np.median(overhead)) if overhead.size else float("nan"),
        long_rate=float((overhead > 2).mean()) if overhead.size else float("nan"),
    )


RULES = ["project", "west-leskovec"]


def run_agent(
    graph: Graph,
    agent: Agent,
    pairs: Pairs,
    max_steps: int,
    seed: int,
    give_up_prob: float = 0.0,
    rules: str = "project",
) -> list[GameResult]:
    """Ajanı bütün çiftlerde oynatır.

    rules="project" öneri belgesindeki oyun kurallarıdır (game.py);
    rules="west-leskovec" yayımlanmış sonuçlarla karşılaştırma için makaledeki
    Algoritma 1'dir (westleskovec.py) ve adım sınırı kullanmaz.

    Her oyunun kendi rastgele üreteci (seed, oyun no) vardır; böylece sonuçlar
    oyunların oynanma sırasından bağımsızdır ve aynı tohumla aynen tekrarlanır.
    Oyunlar hedefe göre sıralı oynanır ki hedefe bağlı hesaplar önbellekte kalsın.
    """
    if rules not in RULES:
        raise ValueError(f"Bilinmeyen kural seti: {rules} (seçenekler: {', '.join(RULES)})")
    results: list[GameResult | None] = [None] * len(pairs)
    for i in np.argsort(pairs.targets, kind="stable").tolist():
        rng = np.random.default_rng([seed, i])
        start, target = int(pairs.starts[i]), int(pairs.targets[i])
        if rules == "project":
            results[i] = play(graph, agent, start, target, max_steps, rng, give_up_prob)
        else:
            results[i] = play_algorithm1(graph, agent, start, target, rng, give_up_prob)
    return results


def summarize_games(name: str, results: list[GameResult], distances: np.ndarray) -> Summary:
    return summarize(
        name,
        np.array([r.length for r in results], dtype=np.float64),
        np.asarray(distances, dtype=np.float64),
        np.array([r.reached for r in results], dtype=bool),
        np.array([r.gave_up for r in results], dtype=bool),
    )


def breakdown_by_distance(name: str, results: list[GameResult], distances: np.ndarray) -> dict[int, Summary]:
    """En kısa yol uzunluğuna (zorluk seviyesine) göre ayrı özetler."""
    distances = np.asarray(distances)
    return {
        int(d): summarize_games(name, [r for r, keep in zip(results, distances == d, strict=True) if keep],
                                distances[distances == d])
        for d in np.unique(distances)
    }


@dataclass
class HumanMissions:
    """İnsanların oynadığı görevler ve her görevin medyan insan yol uzunluğu."""

    pairs: Pairs
    lengths: np.ndarray
    plays: np.ndarray

    def summary(self) -> Summary:
        n = len(self.lengths)
        return summarize(
            "insanlar", self.lengths, self.pairs.distances.astype(np.float64),
            np.ones(n, dtype=bool), np.zeros(n, dtype=bool),
        )


def human_missions(
    graph: Graph, node_ids: dict[str, int], paths: list[list[str]], min_plays: int = 4
) -> HumanMissions:
    """En az min_plays kez tamamlanmış görevler (West ve Leskovec: en az 4).

    Bir insan yolunun uzunluğu, geri tıklamalar ('<') dahil tıklama sayısıdır.
    Görevin insan performansı olarak tamamlanan oyunların medyan uzunluğu alınır.
    """
    lengths_by_mission: dict[tuple[int, int], list[int]] = defaultdict(list)
    for path in paths:
        start, target = path[0], path[-1]
        if start != target and start in node_ids and target in node_ids:
            lengths_by_mission[node_ids[start], node_ids[target]].append(len(path) - 1)

    missions = sorted((m, lengths) for m, lengths in lengths_by_mission.items() if len(lengths) >= min_plays)
    starts = np.array([s for (s, _), _ in missions], dtype=np.int64)
    targets = np.array([t for (_, t), _ in missions], dtype=np.int64)
    distances = shortest_distances(graph, starts, targets)
    keep = distances > 0  # grafta yolu olmayan görevler karşılaştırılamaz
    return HumanMissions(
        Pairs(starts[keep], targets[keep], distances[keep]),
        np.array([np.median(lengths) for _, lengths in missions], dtype=np.float64)[keep],
        np.array([len(lengths) for _, lengths in missions], dtype=np.int64)[keep],
    )
