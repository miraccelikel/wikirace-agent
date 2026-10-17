"""Wikirace oyununun kuralları.

Ajan yalnızca bulunduğu sayfayı, o sayfanın linklerini ve hedefi görür
(West ve Leskovec 2012'deki adalet ilkesi). Kurallar:

- Hedef bulunulan sayfanın linkleri arasındaysa ona gidilir.
- Döngü önleyen ajan daha önce ziyaret ettiği sayfaları aday saymaz; uygun
  aday kalmazsa bir önceki sayfaya döner. Her ajan, linki olmayan bir
  sayfadan da geri döner. Geri dönüş de bir adım sayılır.
- Oyun hedefe varınca biter; adım sınırına ulaşan oyun başarısızdır.
- İstenirse ajan her adımda give_up_prob olasılıkla oyunu bırakır
  (West ve Leskovec'in insanların oyunu yarıda bırakmasını taklit eden ρ'su).
"""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from wikirace.graph import Graph


@dataclass
class GameState:
    current: int
    target: int
    candidates: np.ndarray
    step: int
    rng: np.random.Generator


class Agent(Protocol):
    name: str
    avoids_loops: bool

    def scores(self, state: GameState) -> np.ndarray:
        """Her aday için bir puan; en yüksek puanlı adaya gidilir (eşitlikte ilki)."""
        ...


@dataclass
class GameResult:
    start: int
    target: int
    path: list[int]  # geri dönüşler dahil ziyaret edilen sayfalar
    reached: bool
    gave_up: bool = False

    @property
    def length(self) -> int:
        """Tıklama sayısı; geri dönüşler de sayılır."""
        return len(self.path) - 1


def play(
    graph: Graph,
    agent: Agent,
    start: int,
    target: int,
    max_steps: int,
    rng: np.random.Generator,
    give_up_prob: float = 0.0,
) -> GameResult:
    path = [start]
    trail = [start]  # geri tuşunun döneceği sayfalar
    visited = np.zeros(graph.n_nodes, dtype=bool)
    visited[start] = True

    while path[-1] != target:
        if len(path) - 1 >= max_steps:
            return GameResult(start, target, path, reached=False)
        if give_up_prob and rng.random() < give_up_prob:
            return GameResult(start, target, path, reached=False, gave_up=True)

        current = trail[-1]
        links = graph.neighbors(current)
        candidates = links[~visited[links]] if agent.avoids_loops else links

        if candidates.size == 0:
            if len(trail) == 1:  # başlangıçta takıldı, dönülecek sayfa yok
                return GameResult(start, target, path, reached=False)
            trail.pop()
            path.append(trail[-1])
            continue

        if np.any(candidates == target):
            chosen = target
        else:
            scores = agent.scores(GameState(current, target, candidates, len(path) - 1, rng))
            chosen = int(candidates[np.argmax(scores)])
        path.append(chosen)
        trail.append(chosen)
        visited[chosen] = True

    return GameResult(start, target, path, reached=True)
