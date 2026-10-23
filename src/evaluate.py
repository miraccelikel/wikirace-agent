"""Değerlendirme: ajanları aynı çiftlerde oynatır ve ölçer.

- Başarı oranı: hedefe varılan oyunların, bırakılmayan oyunlara oranı.
- Tıklama ve göz atma sayısı; toplam maliyet = tıklama + c × göz atma.
- Ek yük: tıklama sayısı / en kısa yol uzunluğu (ℓ/ℓ*). BFS tıklama için alt
  sınırdır; toplam maliyet için optimum bilinmez.
- Uzun yol oranı: en kısa yolun iki katından uzun yolların oranı (West ve Leskovec).

Tıklama, göz atma, maliyet ve ek yük başarılı oyunlar üzerinden ortalanır;
bırakılan oyunlar (yalnızca West ve Leskovec protokolünde) hesaba girmez.
"""
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from game import N_CANDIDATES, Agent, GameResult, play
from graph import Graph
from information import TfidfInformation
from pairs import Pairs, shortest_distances


class Result(Protocol):
    clicks: int
    peeks: int
    reached: bool


@dataclass
class Summary:
    name: str
    games: int
    reached: int
    gave_up: int
    mean_clicks: float
    mean_peeks: float
    mean_overhead: float
    median_overhead: float
    long_rate: float
    mean_costs: dict[float, float] = field(default_factory=dict)  # c -> ortalama toplam maliyet

    @property
    def success_rate(self) -> float:
        played = self.games - self.gave_up
        return self.reached / played if played else float("nan")


def summarize(
    name: str,
    clicks: np.ndarray,
    peeks: np.ndarray,
    distances: np.ndarray,
    reached: np.ndarray,
    gave_up: np.ndarray,
    costs: Sequence[float] = (),
) -> Summary:
    clicks, peeks, distances = clicks[reached], peeks[reached], distances[reached]
    overhead = clicks / distances

    def mean(values: np.ndarray) -> float:
        return float(values.mean()) if values.size else float("nan")

    return Summary(
        name=name,
        games=len(reached),
        reached=int(reached.sum()),
        gave_up=int(gave_up.sum()),
        mean_clicks=mean(clicks),
        mean_peeks=mean(peeks),
        mean_overhead=mean(overhead),
        median_overhead=float(np.median(overhead)) if overhead.size else float("nan"),
        long_rate=mean(overhead > 2),
        mean_costs={c: mean(clicks + c * peeks) for c in costs},
    )


def run_agent(
    graph: Graph,
    information: TfidfInformation,
    agent: Agent,
    pairs: Pairs,
    max_clicks: int,
    seed: int,
    n_candidates: int = N_CANDIDATES,
) -> list[GameResult]:
    """Ajanı bütün çiftlerde bilgi maliyetli kurallarla oynatır.

    Her oyunun kendi rastgele üreteci (seed, oyun no) vardır; böylece sonuçlar
    oyunların oynanma sırasından bağımsızdır ve aynı tohumla aynen tekrarlanır.
    Oyunlar hedefe göre sıralı oynanır ki hedefe bağlı hesaplar önbellekte kalsın.
    """
    results: list[GameResult | None] = [None] * len(pairs)
    for i in np.argsort(pairs.targets, kind="stable").tolist():
        rng = np.random.default_rng([seed, i])
        results[i] = play(
            graph, information, agent, int(pairs.starts[i]), int(pairs.targets[i]), max_clicks, rng, n_candidates
        )
    return results


def summarize_games(
    name: str, results: Sequence[Result], distances: np.ndarray, costs: Sequence[float] = ()
) -> Summary:
    return summarize(
        name,
        np.array([r.clicks for r in results], dtype=np.float64),
        np.array([r.peeks for r in results], dtype=np.float64),
        np.asarray(distances, dtype=np.float64),
        np.array([r.reached for r in results], dtype=bool),
        np.array([getattr(r, "gave_up", False) for r in results], dtype=bool),
        costs,
    )


def breakdown_by_distance(
    name: str, results: Sequence[Result], distances: np.ndarray, costs: Sequence[float] = ()
) -> dict[int, Summary]:
    """En kısa yol uzunluğuna (zorluk seviyesine) göre ayrı özetler."""
    distances = np.asarray(distances)
    return {
        int(d): summarize_games(
            name, [r for r, keep in zip(results, distances == d, strict=True) if keep], distances[distances == d], costs
        )
        for d in np.unique(distances)
    }


@dataclass
class HumanMissions:
    """İnsanların oynadığı görevler ve her görevin medyan insan tıklama sayısı.

    İnsanlar sayfanın tamamını gördüğü için onlarla yalnızca tıklama karşılaştırılır.
    """

    pairs: Pairs
    clicks: np.ndarray
    plays: np.ndarray

    def summary(self) -> Summary:
        n = len(self.clicks)
        return summarize(
            "insanlar", self.clicks, np.zeros(n), self.pairs.distances.astype(np.float64),
            np.ones(n, dtype=bool), np.zeros(n, dtype=bool),
        )


def human_missions(
    graph: Graph, node_ids: dict[str, int], paths: list[list[str]], min_plays: int = 4
) -> HumanMissions:
    """En az min_plays kez tamamlanmış görevler (West ve Leskovec: en az 4).

    Bir insan yolunun uzunluğu, geri tıklamalar ('<') dahil tıklama sayısıdır.
    Görevin insan performansı olarak tamamlanan oyunların medyan uzunluğu alınır.
    """
    clicks_by_mission: dict[tuple[int, int], list[int]] = defaultdict(list)
    for path in paths:
        start, target = path[0], path[-1]
        if start != target and start in node_ids and target in node_ids:
            clicks_by_mission[node_ids[start], node_ids[target]].append(len(path) - 1)

    missions = sorted((m, clicks) for m, clicks in clicks_by_mission.items() if len(clicks) >= min_plays)
    starts = np.array([s for (s, _), _ in missions], dtype=np.int64)
    targets = np.array([t for (_, t), _ in missions], dtype=np.int64)
    distances = shortest_distances(graph, starts, targets)
    keep = distances > 0  # grafta yolu olmayan görevler karşılaştırılamaz
    return HumanMissions(
        Pairs(starts[keep], targets[keep], distances[keep]),
        np.array([np.median(clicks) for _, clicks in missions], dtype=np.float64)[keep],
        np.array([len(clicks) for _, clicks in missions], dtype=np.int64)[keep],
    )
