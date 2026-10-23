"""Yönlü graf: NumPy dizileriyle sıkıştırılmış komşuluk listesi (CSR).

Düğümler 0..n-1 tamsayılarıdır. i düğümünün komşuları sıralı olarak
indices[indptr[i]:indptr[i + 1]] aralığında durur. Bir düğümün hedefe
uzaklığı, ters grafta (bütün kenarlar ters çevrilmiş) hedeften başlayan
BFS ile tek seferde bütün düğümler için hesaplanır.
"""
import numpy as np


class Graph:
    def __init__(self, indptr: np.ndarray, indices: np.ndarray):
        self.indptr = indptr
        self.indices = indices
        self._reversed: Graph | None = None

    @classmethod
    def from_edges(cls, n_nodes: int, sources, targets) -> "Graph":
        """Kenar listesinden graf kurar; tekrar eden kenarlar ve kendine kenarlar atılır."""
        sources = np.asarray(sources, dtype=np.int64)
        targets = np.asarray(targets, dtype=np.int64)
        if sources.shape != targets.shape:
            raise ValueError("Kaynak ve hedef dizileri aynı uzunlukta olmalı")
        if sources.size and (min(sources.min(), targets.min()) < 0 or max(sources.max(), targets.max()) >= n_nodes):
            raise ValueError(f"Düğüm numaraları 0..{n_nodes - 1} aralığında olmalı")

        keep = sources != targets
        # (kaynak, hedef) çiftini tek sayıya paketlemek sıralamayı ve tekrar atmayı tek adımda yapar
        keys = np.unique(sources[keep] * n_nodes + targets[keep])
        indptr = np.zeros(n_nodes + 1, dtype=np.int64)
        np.cumsum(np.bincount(keys // n_nodes, minlength=n_nodes), out=indptr[1:])
        return cls(indptr, (keys % n_nodes).astype(np.int32))

    @property
    def n_nodes(self) -> int:
        return len(self.indptr) - 1

    @property
    def n_edges(self) -> int:
        return len(self.indices)

    def neighbors(self, node: int) -> np.ndarray:
        return self.indices[self.indptr[node]:self.indptr[node + 1]]

    def out_degree(self) -> np.ndarray:
        return np.diff(self.indptr)

    def has_edge(self, source: int, target: int) -> bool:
        neighbors = self.neighbors(source)
        i = np.searchsorted(neighbors, target)
        return bool(i < len(neighbors) and neighbors[i] == target)

    @property
    def reversed(self) -> "Graph":
        """Bütün kenarları ters çevrilmiş graf (bir kez kurulup saklanır)."""
        if self._reversed is None:
            sources = np.repeat(np.arange(self.n_nodes), self.out_degree())
            self._reversed = Graph.from_edges(self.n_nodes, self.indices, sources)
            self._reversed._reversed = self
        return self._reversed

    def _gather(self, nodes: np.ndarray) -> np.ndarray:
        """Verilen düğümlerin bütün komşularını tek dizide döndürür (döngüsüz)."""
        starts = self.indptr[nodes]
        lengths = self.indptr[nodes + 1] - starts
        total = int(lengths.sum())
        if total == 0:
            return np.empty(0, dtype=self.indices.dtype)
        # Her düğümün komşu aralığını [start, start + length) tek bir indeks dizisine aç
        offsets = np.repeat(starts - np.cumsum(lengths) + lengths, lengths) + np.arange(total)
        return self.indices[offsets]

    def bfs(self, source: int) -> np.ndarray:
        """source'tan her düğüme en kısa yol uzunluğu; ulaşılamayanlar -1."""
        distances = np.full(self.n_nodes, -1, dtype=np.int32)
        distances[source] = 0
        frontier = np.array([source], dtype=np.int64)
        level = 0
        while frontier.size:
            level += 1
            reached = self._gather(frontier)
            frontier = np.unique(reached[distances[reached] < 0])
            distances[frontier] = level
        return distances

    def distances_to(self, target: int) -> np.ndarray:
        """Her düğümden target'a en kısa yol uzunluğu (ters grafta BFS); ulaşamayanlar -1."""
        return self.reversed.bfs(target)

    def shortest_path(self, source: int, target: int) -> list[int] | None:
        """source'tan target'a bir en kısa yol; yol yoksa None."""
        distances = self.distances_to(target)
        if distances[source] < 0:
            return None
        path = [source]
        while path[-1] != target:
            neighbors = self.neighbors(path[-1])
            closer = neighbors[distances[neighbors] == distances[path[-1]] - 1]
            path.append(int(closer[0]))
        return path

    def strongly_connected_components(self) -> np.ndarray:
        """Her düğümün güçlü bağlı bileşen etiketi (Kosaraju algoritması).

        1. geçiş: ileri grafta derinlik öncelikli arama ile düğümlerin bitiş sırası.
        2. geçiş: ters grafta, bitiş sırasının tersinden başlayarak her aramanın
        ulaştığı etiketsiz düğümler bir bileşen oluşturur.
        """
        n = self.n_nodes
        indptr = self.indptr.tolist()
        indices = self.indices.tolist()
        visited = [False] * n
        finish_order = []
        for root in range(n):
            if visited[root]:
                continue
            visited[root] = True
            stack = [(root, indptr[root])]
            while stack:
                node, pos = stack[-1]
                end = indptr[node + 1]
                while pos < end and visited[indices[pos]]:
                    pos += 1
                if pos < end:
                    child = indices[pos]
                    stack[-1] = (node, pos + 1)
                    visited[child] = True
                    stack.append((child, indptr[child]))
                else:
                    stack.pop()
                    finish_order.append(node)

        labels = np.full(n, -1, dtype=np.int64)
        reverse = self.reversed
        n_components = 0
        for root in reversed(finish_order):
            if labels[root] >= 0:
                continue
            labels[root] = n_components
            frontier = np.array([root], dtype=np.int64)
            while frontier.size:
                reached = reverse._gather(frontier)
                frontier = np.unique(reached[labels[reached] < 0])
                labels[frontier] = n_components
            n_components += 1
        return labels

    def largest_scc(self) -> np.ndarray:
        """En büyük güçlü bağlı bileşenin düğümleri (sıralı)."""
        labels = self.strongly_connected_components()
        largest = np.argmax(np.bincount(labels))
        return np.flatnonzero(labels == largest)
