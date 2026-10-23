"""Bilgi maliyetli Wikirace oyununun kuralları (öneri belgesi, "Oyun tanımı").

- Ajan hedefi ve bulunduğu sayfanın giriş metnini bilir. Sayfadaki linklerin
  yalnızca başlık temelli bilgisini bedavaya görür.
- Her adımda aday seçici, ziyaret edilmemiş linklerden başlık puanı en
  yüksek n_candidates (10) tanesini aday yapar.
- Ajan adaylardan birine göz atabilir (maliyet c: adayın giriş metni temelli
  bilgisi açılır) ya da birine tıklayabilir (maliyet 1: aday sayfaya geçilir).
  Aynı sayfada aynı adaya ikinci kez göz atmak ek bilgi vermez ve sayılmaz.
- Geri dönüş eylemi yoktur; döngüler, ziyaret edilmiş sayfaların aday
  listesinden çıkarılmasıyla önlenir. Ziyaret edilmemiş link kalmazsa ya da
  tıklama sınırına ulaşılırsa oyun başarısız biter.
- Hedefin linki sayfadaysa ona tıklanır: hedefin başlığı bedava bilgidir.
- Toplam maliyet = tıklama sayısı + c × göz atma sayısı. c oyunun akışını
  değil yalnızca maliyeti etkiler; sabit kurallı ajanlar c'den bağımsız oynar.
"""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from graph import Graph
from information import Information

N_CANDIDATES = 10


@dataclass
class GameState:
    current: int
    target: int
    candidates: np.ndarray  # başlık puanına göre sıralı adaylar
    title_scores: np.ndarray  # bedava bilgi
    clicks: int  # şimdiye kadarki tıklama sayısı
    rng: np.random.Generator


class Agent(Protocol):
    name: str
    sees_all_links: bool  # yalnızca BFS üst sınırı: aday sınırı olmadan bütün linkleri görür

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        """Tıklanacak adayın sırasını döndürür; gerekirse önce peek(i) ile göz atar."""
        ...


@dataclass
class GameResult:
    start: int
    target: int
    path: list[int]  # tıklanan sayfalar, başlangıç dahil
    peeks: int
    reached: bool

    @property
    def clicks(self) -> int:
        return len(self.path) - 1

    def cost(self, c: float) -> float:
        return self.clicks + c * self.peeks


class _Peek:
    """Bir sayfadaki göz atmalar: i. adayın giriş puanını açar, açılanları sayar."""

    def __init__(self, information: Information, candidates: np.ndarray, target: int, current: int, step: int):
        self.information = information
        self.candidates = candidates
        self.target = target
        self.current = current
        self.step = step
        self.revealed: dict[int, float] = {}

    def __call__(self, i: int) -> float:
        if i not in self.revealed:
            self.revealed[i] = float(
                self.information.intro_scores(self.candidates[i : i + 1], self.target, self.current, self.step)[0]
            )
        return self.revealed[i]


def play(
    graph: Graph,
    information: Information,
    agent: Agent,
    start: int,
    target: int,
    max_clicks: int,
    rng: np.random.Generator,
    n_candidates: int = N_CANDIDATES,
) -> GameResult:
    path = [start]
    visited = np.zeros(graph.n_nodes, dtype=bool)
    visited[start] = True
    peeks = 0

    while path[-1] != target:
        if len(path) - 1 >= max_clicks:
            return GameResult(start, target, path, peeks, reached=False)
        links = graph.neighbors(path[-1])
        links = links[~visited[links]]
        if links.size == 0:  # çıkmaz: geri dönüş eylemi yok
            return GameResult(start, target, path, peeks, reached=False)

        if np.any(links == target):
            chosen = target
        else:
            title_scores = information.title_scores(links, target, path[-1], len(path) - 1)
            order = np.argsort(-title_scores, kind="stable")
            if not agent.sees_all_links:
                order = order[:n_candidates]
            candidates, title_scores = links[order], title_scores[order]
            peek = _Peek(information, candidates, target, path[-1], len(path) - 1)
            state = GameState(path[-1], target, candidates, title_scores, len(path) - 1, rng)
            chosen = int(candidates[agent.act(state, peek)])
            peeks += len(peek.revealed)

        path.append(chosen)
        visited[chosen] = True

    return GameResult(start, target, path, peeks, reached=True)
