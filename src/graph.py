"""Directed graph: compressed adjacency lists in NumPy arrays (CSR).

Nodes are the integers 0..n-1. The sorted neighbours of node i are in
indices[indptr[i]:indptr[i + 1]]. The distances of all nodes to a target are
computed in one pass by a BFS from the target on the reverse graph (all edges
reversed).
"""
import numpy as np


class Graph:
    def __init__(self, indptr: np.ndarray, indices: np.ndarray):
        self.indptr = indptr
        self.indices = indices
        self._reversed: Graph | None = None

    @classmethod
    def from_edges(cls, n_nodes: int, sources, targets) -> "Graph":
        """Builds a graph from an edge list; duplicate edges and self-loops are dropped."""
        sources = np.asarray(sources, dtype=np.int64)
        targets = np.asarray(targets, dtype=np.int64)
        if sources.shape != targets.shape:
            raise ValueError("Sources and targets must have the same shape")
        if sources.size and (min(sources.min(), targets.min()) < 0 or max(sources.max(), targets.max()) >= n_nodes):
            raise ValueError(f"Edges numbers must be between 0 and {n_nodes - 1}")

        keep = sources != targets
        # packing each (source, target) pair into one number sorts and deduplicates in one step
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
        """Graph with all edges reversed (built once and cached)."""
        if self._reversed is None:
            sources = np.repeat(np.arange(self.n_nodes), self.out_degree())
            self._reversed = Graph.from_edges(self.n_nodes, self.indices, sources)
            self._reversed._reversed = self
        return self._reversed

    def _gather(self, nodes: np.ndarray) -> np.ndarray:
        """Returns all neighbours of the given nodes in a single array (no Python loop)."""
        starts = self.indptr[nodes]
        lengths = self.indptr[nodes + 1] - starts
        total = int(lengths.sum())
        if total == 0:
            return np.empty(0, dtype=self.indices.dtype)
        # Expand each node's neighbour range [start, start + length) into one index array
        offsets = np.repeat(starts - np.cumsum(lengths) + lengths, lengths) + np.arange(total)
        return self.indices[offsets]

    def bfs(self, source: int) -> np.ndarray:
        """Shortest path length from source to every node; unreachable nodes are -1."""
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
        """Shortest path length from every node to target (BFS on the reverse graph); unreachable nodes are -1."""
        return self.reversed.bfs(target)

    def shortest_path(self, source: int, target: int) -> list[int] | None:
        """A shortest path from source to target; None if there is no path."""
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
        """Strongly connected component label of every node (Kosaraju's algorithm).

        Pass 1: a depth-first search on the forward graph gives the nodes' finishing order.
        Pass 2: on the reverse graph, starting from the end of the finishing order, the
        unlabelled nodes reached by each search form one component.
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
        """Nodes of the largest strongly connected component (sorted)."""
        labels = self.strongly_connected_components()
        largest = np.argmax(np.bincount(labels))
        return np.flatnonzero(labels == largest)
