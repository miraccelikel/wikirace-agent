"""Karşılaştırma ajanları.

- random: adaylar arasından rastgele seçer (alt sınır).
- greedy-tfidf: her adımda hedefe TF-IDF benzerliği en yüksek linke gider;
  hafızası yoktur, aynı sayfalar arasında döngüye girebilir.
- greedy-tfidf-noloop: aynı seçim, ama ziyaret ettiği sayfalara dönmez ve
  çıkmazda geri döner; West ve Leskovec'in benzerlik tabanlı ajanı (SBN).
- bfs: grafın tamamını bilir ve her zaman en kısa yolu izler (üst sınır);
  oyun kuralını değil, ulaşılabilecek en iyi sonucu temsil eder.
"""
import numpy as np

from wikirace.game import Agent, GameState
from wikirace.graph import Graph
from wikirace.tfidf import TfidfIndex


class RandomAgent:
    name = "random"
    avoids_loops = True

    def scores(self, state: GameState) -> np.ndarray:
        return state.rng.random(len(state.candidates))


class GreedyTfidfAgent:
    def __init__(self, index: TfidfIndex, avoids_loops: bool):
        self.index = index
        self.avoids_loops = avoids_loops
        self.name = "greedy-tfidf-noloop" if avoids_loops else "greedy-tfidf"

    def scores(self, state: GameState) -> np.ndarray:
        return self.index.similarities(state.candidates, state.target)


class BfsAgent:
    name = "bfs"
    avoids_loops = True

    def __init__(self, graph: Graph):
        self.graph = graph
        self._cache: tuple[int, np.ndarray] | None = None

    def scores(self, state: GameState) -> np.ndarray:
        if self._cache is None or self._cache[0] != state.target:
            self._cache = (state.target, self.graph.distances_to(state.target))
        distances = self._cache[1][state.candidates].astype(np.float64)
        distances[distances < 0] = np.inf  # hedefe ulaşamayan aday
        return -distances


AGENT_NAMES = ["random", "greedy-tfidf", "greedy-tfidf-noloop", "bfs"]


def make_agent(name: str, graph: Graph, index: TfidfIndex | None) -> Agent:
    if name == "random":
        return RandomAgent()
    if name in ("greedy-tfidf", "greedy-tfidf-noloop"):
        if index is None:
            raise ValueError(f"{name} ajanı TF-IDF indeksi gerektirir")
        return GreedyTfidfAgent(index, avoids_loops=name.endswith("noloop"))
    if name == "bfs":
        return BfsAgent(graph)
    raise ValueError(f"Bilinmeyen ajan: {name} (seçenekler: {', '.join(AGENT_NAMES)})")
