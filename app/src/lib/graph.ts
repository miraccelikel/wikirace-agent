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

/** Success weighted by path length: d0 / max(clicks, d0) for a win, 0 for a loss. */
export function spl(reached: boolean, clicks: number, d0: number): number {
  return reached && d0 > 0 ? d0 / Math.max(clicks, d0) : 0;
}
