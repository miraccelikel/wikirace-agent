"""West ve Leskovec (2012) Algoritma 1'in harfiyen uygulaması.

Yalnızca yayımlanmış sonuçlarla karşılaştırma (Aşama 2 kapısı, AS3) için
kullanılır; projenin oyun kuralları game.py'dedir. İki uygulama arasındaki fark:

- Algoritma 1 bir yığın kullanır: bir sayfa ilk kez ziyaret edildiğinde bütün
  komşuları, daha önce ziyaret edilmiş olanlar dahil, değere göre artan sırayla
  yığına konur. Yığından çıkan her sayfa, daha önce ziyaret edilmiş olsa bile,
  ziyaret dizisine eklenir ve bir adım sayılır.
- Çıkmazda geri tıklama ayrıca sayılmaz; yığından doğrudan bir sonraki aday
  (çoğunlukla bir üst sayfanın bir sonraki en iyi komşusu) çıkar.

game.py ise yalnızca ziyaret edilmemiş komşuları aday sayar ve geri dönüşü
ayrı bir adım olarak sayar (öneri belgesindeki kural).
"""
import numpy as np

from wikirace.game import Agent, GameResult, GameState
from wikirace.graph import Graph


def play_algorithm1(
    graph: Graph,
    agent: Agent,
    start: int,
    target: int,
    rng: np.random.Generator,
    give_up_prob: float = 0.0,
) -> GameResult:
    stack = [start]
    visited = np.zeros(graph.n_nodes, dtype=bool)
    sequence: list[int] = []
    while stack:
        if sequence and give_up_prob and rng.random() < give_up_prob:
            return GameResult(start, target, sequence, reached=False, gave_up=True)
        node = stack.pop()
        sequence.append(node)
        if node == target:
            return GameResult(start, target, sequence, reached=True)
        if visited[node]:
            continue
        visited[node] = True
        neighbors = graph.neighbors(node)
        if neighbors.size == 0:
            continue
        scores = agent.scores(GameState(node, target, neighbors, len(sequence) - 1, rng))
        for neighbor in neighbors[np.argsort(scores, kind="stable")].tolist():
            stack.append(neighbor)
            if neighbor == target:
                break  # hedef bir sonraki adımda seçilsin
    return GameResult(start, target, sequence, reached=False)
