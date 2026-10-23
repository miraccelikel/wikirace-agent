"""Bilgi maliyetli oyunun sabit kurallı karşılaştırma ajanları.

- random: adaylardan birine rastgele tıklar, hiç göz atmaz (alt sınır).
- title-greedy (hiç göz atmayan): başlık puanı en yüksek adaya tıklar.
- intro-greedy (hep göz atan): 10 adayın hepsine göz atar; giriş puanı en yüksek adaya tıklar.
- threshold (eşik kuralı): en iyi adaylar arasındaki fark küçükse onlara göz atar (4. aşama).
- bfs: grafın tamamını bilir, aday sınırı olmadan en kısa yolu izler; tıklama
  sayısı için alt sınırdır, oyun kuralına tabi bir rakip değildir.

Puanlar 2. ve 3. aşamada TF-IDF ya da gömme benzerliği, 4. aşamada mesafe
modellerinin tahminidir (distance.ModelInformation).
"""
from collections.abc import Callable

import numpy as np

from game import Agent, GameState
from graph import Graph


class RandomAgent:
    name = "random"
    sees_all_links = False

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        return int(state.rng.integers(len(state.candidates)))


class TitleGreedyAgent:
    name = "title-greedy"
    sees_all_links = False

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        return 0  # adaylar başlık puanına göre sıralı gelir


class IntroGreedyAgent:
    name = "intro-greedy"
    sees_all_links = False

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        intro_scores = [peek(i) for i in range(len(state.candidates))]
        return int(np.argmax(intro_scores))  # eşitlikte başlık sırası önce gelir


class ThresholdAgent:
    """Eşik kuralı: başlık puanı en iyi adaya τ'dan yakın olan adaylara göz atar.

    Öneri belgesindeki "ilk iki adayın puan farkı küçükse göz atan" kuralı: en iyi
    iki aday arasındaki fark τ'dan küçükse, en iyiye τ'dan yakın bütün adaylara göz
    atılır ve göz atılanlar arasında giriş puanı, diğerlerinde başlık puanı kullanılır.
    Mesafe modelleriyle iki puan da aynı birimdedir (tahmini kalan tıklama).
    τ = 0 hiç göz atmayan, τ = ∞ hep göz atan ajana denktir; τ her c için doğrulama
    setinde ayarlanır.
    """

    sees_all_links = False

    def __init__(self, tau: float, name: str = "threshold"):
        self.tau = tau
        self.name = name

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        scores = state.title_scores.astype(np.float64)
        close = np.flatnonzero(scores[0] - scores < self.tau)  # adaylar başlık puanına göre sıralı
        if len(close) < 2:
            return 0
        values = scores.copy()
        for i in close.tolist():
            values[i] = peek(i)
        return int(np.argmax(values))


class BfsAgent:
    name = "bfs"
    sees_all_links = True

    def __init__(self, graph: Graph):
        self.graph = graph
        self._cache: tuple[int, np.ndarray] | None = None

    def act(self, state: GameState, peek: Callable[[int], float]) -> int:
        if self._cache is None or self._cache[0] != state.target:
            self._cache = (state.target, self.graph.distances_to(state.target))
        distances = self._cache[1][state.candidates].astype(np.float64)
        distances[distances < 0] = np.inf  # hedefe ulaşamayan aday
        return int(np.argmin(distances))


AGENT_NAMES = ["random", "title-greedy", "intro-greedy", "threshold", "bfs"]


def make_agent(name: str, graph: Graph, tau: float | None = None) -> Agent:
    agents = {
        "random": RandomAgent,
        "title-greedy": TitleGreedyAgent,
        "intro-greedy": IntroGreedyAgent,
        "threshold": lambda: ThresholdAgent(tau if tau is not None else 0.0),
        "bfs": lambda: BfsAgent(graph),
    }
    if name not in agents:
        raise ValueError(f"Bilinmeyen ajan: {name} (seçenekler: {', '.join(AGENT_NAMES)})")
    return agents[name]()
