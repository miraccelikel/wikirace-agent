"""West ve Leskovec (2012) Algoritma 1 ve ajanlarının harfiyen uygulaması.

Yalnızca yayımlanmış sonuçlarla karşılaştırma için kullanılır (2. aşama kapısı,
AS4). Bu protokolde göz atma maliyeti ve aday sınırı yoktur: ajan bir sayfanın
bütün komşularını puanlar. Bilgi maliyetli oyun game.py'dedir.

- Algoritma 1 bir yığın kullanır: bir sayfa ilk kez ziyaret edildiğinde bütün
  komşuları, daha önce ziyaret edilmiş olanlar dahil, değere göre artan sırayla
  yığına konur. Yığından çıkan her sayfa, daha önce ziyaret edilmiş olsa bile,
  ziyaret dizisine eklenir ve bir adım sayılır.
- Çıkmazda geri tıklama ayrıca sayılmaz; yığından doğrudan bir sonraki aday
  (çoğunlukla bir üst sayfanın bir sonraki en iyi komşusu) çıkar.
- Ajan her adımda give_up_prob olasılıkla aramayı bırakabilir (makaledeki ρ).
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from graph import Graph
from pairs import Pairs
from tfidf import TfidfMatrix

# (adaylar, hedef, rastgele üreteç) -> her adayın değeri V(u'|u, t)
Scorer = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]


@dataclass
class SearchResult:
    start: int
    target: int
    path: list[int]  # Algoritma 1'in ziyaret dizisi
    reached: bool
    gave_up: bool = False
    peeks: int = 0  # bu protokolde göz atma yok

    @property
    def clicks(self) -> int:
        return len(self.path) - 1


def random_scorer(candidates: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
    return rng.random(len(candidates))


def similarity_scorer(full_text: TfidfMatrix) -> Scorer:
    """Benzerlik tabanlı gezinme (SBN): adayın ve hedefin tam metninin TF-IDF kosinüsü."""
    return lambda candidates, target, rng: full_text.similarities_to(full_text, target)[candidates]


def bfs_scorer(graph: Graph) -> Scorer:
    cache: dict[int, np.ndarray] = {}

    def score(candidates: np.ndarray, target: int, rng: np.random.Generator) -> np.ndarray:
        if target not in cache:
            cache.clear()
            cache[target] = graph.distances_to(target)
        distances = cache[target][candidates].astype(np.float64)
        distances[distances < 0] = np.inf
        return -distances

    return score


def play_algorithm1(
    graph: Graph, score: Scorer, start: int, target: int, rng: np.random.Generator, give_up_prob: float = 0.0
) -> SearchResult:
    stack = [start]
    visited = np.zeros(graph.n_nodes, dtype=bool)
    sequence: list[int] = []
    while stack:
        if sequence and give_up_prob and rng.random() < give_up_prob:
            return SearchResult(start, target, sequence, reached=False, gave_up=True)
        node = stack.pop()
        sequence.append(node)
        if node == target:
            return SearchResult(start, target, sequence, reached=True)
        if visited[node]:
            continue
        visited[node] = True
        neighbors = graph.neighbors(node)
        if neighbors.size == 0:
            continue
        values = score(neighbors, target, rng)
        for neighbor in neighbors[np.argsort(values, kind="stable")].tolist():
            stack.append(neighbor)
            if neighbor == target:
                break  # hedef bir sonraki adımda seçilsin
    return SearchResult(start, target, sequence, reached=False)


def run(graph: Graph, score: Scorer, pairs: Pairs, seed: int, give_up_prob: float = 0.0) -> list[SearchResult]:
    """Bütün çiftlerde Algoritma 1; her oyunun kendi rastgele üreteci vardır (bkz. evaluate.run_agent)."""
    results: list[SearchResult | None] = [None] * len(pairs)
    for i in np.argsort(pairs.targets, kind="stable").tolist():
        rng = np.random.default_rng([seed, i])
        results[i] = play_algorithm1(graph, score, int(pairs.starts[i]), int(pairs.targets[i]), rng, give_up_prob)
    return results
