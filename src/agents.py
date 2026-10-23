"""Bilgi maliyetli oyunun sabit kurallı karşılaştırma ajanları (2. aşama).

- random: adaylardan birine rastgele tıklar, hiç göz atmaz (alt sınır).
- title-greedy: hiç göz atmaz; başlık puanı en yüksek adaya tıklar.
- intro-greedy: her adımda bütün adaylara göz atar; giriş puanı en yüksek adaya tıklar.
- bfs: grafın tamamını bilir, aday sınırı olmadan en kısa yolu izler; tıklama
  sayısı için alt sınırdır, oyun kuralına tabi bir rakip değildir.

Eşik kuralı ajanı (ilk iki adayın puan farkı küçükse göz atan) 4. aşamada
mesafe modelleriyle birlikte eklenir.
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


AGENT_NAMES = ["random", "title-greedy", "intro-greedy", "bfs"]


def make_agent(name: str, graph: Graph) -> Agent:
    agents = {
        "random": RandomAgent,
        "title-greedy": TitleGreedyAgent,
        "intro-greedy": IntroGreedyAgent,
        "bfs": lambda: BfsAgent(graph),
    }
    if name not in agents:
        raise ValueError(f"Bilinmeyen ajan: {name} (seçenekler: {', '.join(AGENT_NAMES)})")
    return agents[name]()
