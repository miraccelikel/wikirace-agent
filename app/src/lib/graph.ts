// Game graph in compressed sparse rows (WRG1 files from src/wikirace/export/graph.py) and breadth-first search.

export interface Csr {
  n: number;
  indptr: Uint32Array;
  indices: Uint16Array;
}

export function parseCsr(bytes: Uint8Array): Csr {
  const magic = String.fromCharCode(...bytes.subarray(0, 4));
  if (magic !== 'WRG1') throw new Error('not a WRG1 graph file');
  const buf = bytes.slice().buffer; // a fresh, aligned buffer
  const view = new DataView(buf);
  const n = view.getUint32(4, true);
  const m = view.getUint32(8, true);
  const indptr = new Uint32Array(buf, 12, n + 1);
  const indices = new Uint16Array(buf, 12 + 4 * (n + 1), m);
  if (indptr[n] !== m) throw new Error('graph file offsets do not match the edge count');
  return { n, indptr, indices };
}

/** Distances from source along the graph's edges; -1 when unreachable. On the reverse graph: distances to source. */
export function bfs(g: Csr, source: number): Int32Array {
  const dist = new Int32Array(g.n).fill(-1);
  const queue = new Int32Array(g.n);
  let head = 0;
  let tail = 0;
  dist[source] = 0;
  queue[tail++] = source;
  while (head < tail) {
    const u = queue[head++];
    const next = dist[u] + 1;
    for (let i = g.indptr[u]; i < g.indptr[u + 1]; i++) {
      const v = g.indices[i];
      if (dist[v] < 0) {
        dist[v] = next;
        queue[tail++] = v;
      }
    }
  }
  return dist;
}

/** One shortest route from start to target that enters none of the closed pages, found on the reverse graph; null when
 * there is none. */
export function shortestPath(reverse: Csr, start: number, target: number, closed: Iterable<number> = []): number[] | null {
  const shut = new Set(closed);
  shut.delete(start);
  const next = new Int32Array(reverse.n).fill(-1); // the following page on a shortest route to the target
  const queue = [target];
  next[target] = target;
  for (let head = 0; head < queue.length && next[start] < 0; head++) {
    const u = queue[head];
    for (let i = reverse.indptr[u]; i < reverse.indptr[u + 1]; i++) {
      const v = reverse.indices[i];
      if (next[v] < 0 && !shut.has(v)) {
        next[v] = u;
        queue.push(v);
      }
    }
  }
  if (next[start] < 0) return null;
  const path = [start];
  while (path[path.length - 1] !== target) path.push(next[path[path.length - 1]]);
  return path;
}

/**
 * Fewest clicks from a page to the target when the closed pages (the ones already visited) can no longer be entered;
 * -1 when they cut off every way. This is what the player's hint shows.
 */
export function stepsLeft(reverse: Csr, from: number, target: number, closed: Iterable<number>): number {
  if (from === target) return 0;
  const dist = new Int32Array(reverse.n).fill(-1);
  const shut = new Set(closed);
  shut.delete(from);
  const queue = [target];
  dist[target] = 0;
  for (let head = 0; head < queue.length; head++) {
    const u = queue[head];
    for (let i = reverse.indptr[u]; i < reverse.indptr[u + 1]; i++) {
      const v = reverse.indices[i];
      if (dist[v] >= 0 || shut.has(v)) continue;
      dist[v] = dist[u] + 1;
      if (v === from) return dist[v];
      queue.push(v);
    }
  }
  return -1;
}

/** Success weighted by path length: d0 / max(clicks, d0) for a win, 0 for a loss. */
export function spl(reached: boolean, clicks: number, d0: number): number {
  return reached && d0 > 0 ? d0 / Math.max(clicks, d0) : 0;
}
