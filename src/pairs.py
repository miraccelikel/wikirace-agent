"""Test çifti (başlangıç, hedef) üreteci.

Çiftler varsayılan olarak grafın en büyük güçlü bağlı bileşeninden seçilir;
böylece her oyunun bir çözümü vardır (West ve Leskovec 2012). Bir çiftin
zorluk seviyesi, başlangıçtan hedefe en kısa yol uzunluğudur.
"""
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from graph import Graph


@dataclass
class Pairs:
    starts: np.ndarray
    targets: np.ndarray
    distances: np.ndarray  # en kısa yol uzunluğu (zorluk seviyesi)

    def __len__(self) -> int:
        return len(self.starts)

    def __iter__(self) -> Iterator[tuple[int, int, int]]:
        return zip(self.starts.tolist(), self.targets.tolist(), self.distances.tolist(), strict=True)


def shortest_distances(graph: Graph, starts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Her çiftin en kısa yol uzunluğu; aynı hedefli çiftler tek bir BFS'i paylaşır."""
    distances = np.empty(len(starts), dtype=np.int32)
    order = np.argsort(targets, kind="stable")
    unique_targets, first = np.unique(targets[order], return_index=True)
    for target, group in zip(unique_targets.tolist(), np.split(order, first[1:]), strict=True):
        distances[group] = graph.distances_to(target)[starts[group]]
    return distances


def random_pairs(
    graph: Graph,
    n_pairs: int,
    rng: np.random.Generator,
    nodes: np.ndarray | None = None,
    target_nodes: np.ndarray | None = None,
) -> Pairs:
    """Düğüm kümesinden düzgün dağılımlı rastgele çiftler (başlangıç hedeften farklı).

    target_nodes verilirse hedefler yalnızca oradan seçilir (ör. test hedefleri).
    """
    nodes = graph.largest_scc() if nodes is None else np.asarray(nodes)
    starts = rng.choice(nodes, n_pairs)
    targets = rng.choice(nodes if target_nodes is None else target_nodes, n_pairs)
    same = starts == targets
    while same.any():
        # Hedef havuzu kısıtlıysa başlangıç, değilse (önceki sürümlerle aynı sonuç için) hedef yeniden çekilir
        if target_nodes is None:
            targets[same] = rng.choice(nodes, int(same.sum()))
        else:
            starts[same] = rng.choice(nodes, int(same.sum()))
        same = starts == targets
    return Pairs(starts, targets, shortest_distances(graph, starts, targets))


def stratified_pairs(
    graph: Graph,
    per_level: int,
    rng: np.random.Generator,
    levels: range = range(1, 7),
    nodes: np.ndarray | None = None,
    max_targets: int = 100_000,
) -> Pairs:
    """Her zorluk seviyesinden eşit sayıda çift.

    Rastgele seçilen her hedef için o hedefe her seviyede uzaklıktaki
    düğümlerden biri başlangıç olarak alınır. Seyrek seviyeler (çok uzun
    yollar) max_targets hedef denendikten sonra eksik kalabilir.
    """
    nodes = graph.largest_scc() if nodes is None else np.asarray(nodes)
    in_nodes = np.zeros(graph.n_nodes, dtype=bool)
    in_nodes[nodes] = True
    collected: dict[int, list[tuple[int, int]]] = {level: [] for level in levels}

    for _ in range(max_targets):
        missing = [level for level, found in collected.items() if len(found) < per_level]
        if not missing:
            break
        target = int(rng.choice(nodes))
        distances = graph.distances_to(target)
        for level in missing:
            candidates = np.flatnonzero((distances == level) & in_nodes)
            if candidates.size:
                collected[level].append((int(rng.choice(candidates)), target))

    found = [(start, target, level) for level, pairs in collected.items() for start, target in pairs]
    starts, targets, distances = (np.array(column, dtype=np.int64) for column in zip(*found, strict=True))
    return Pairs(starts, targets, distances.astype(np.int32))
