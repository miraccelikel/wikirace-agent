// The browser BFS must give the same distances as the Python BFS (graph.Graph.distances_to).
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { gunzip, readJson } from '../src/lib/data/gz';
import { bfs, parseCsr, spl } from '../src/lib/graph';
import { diskFetcher } from './helpers';

const fixture = JSON.parse(readFileSync(new URL('./fixtures/bfs_python.json', import.meta.url), 'utf8')) as {
  targets: Record<string, { sha256: string; reachable: number; max: number }>;
};

async function reverse() {
  return parseCsr(await gunzip(await diskFetcher('graph/reverse.bin.gz')));
}

describe('bfs on a small graph', () => {
  it('finds distances and unreachable nodes', () => {
    // 0 -> 1 -> 2, 0 -> 2, 3 isolated
    const g = { n: 4, indptr: new Uint32Array([0, 2, 3, 3, 3]), indices: new Uint16Array([1, 2, 2]) };
    expect(Array.from(bfs(g, 0))).toEqual([0, 1, 1, -1]);
  });
  it('computes SPL', () => {
    expect(spl(true, 4, 4)).toBe(1);
    expect(spl(true, 8, 4)).toBe(0.5);
    expect(spl(false, 3, 4)).toBe(0);
  });
});

describe('bfs equals the Python BFS on the game graph', () => {
  it('gives identical distance vectors to five targets', async () => {
    const rev = await reverse();
    for (const [target, ref] of Object.entries(fixture.targets)) {
      const d = bfs(rev, Number(target));
      const sha = createHash('sha256').update(Buffer.from(d.buffer)).digest('hex');
      expect(sha, `target ${target}`).toBe(ref.sha256);
      expect(d.filter((x) => x >= 0).length).toBe(ref.reachable);
    }
  });

  it('gives the recorded start distance of all 3,200 selection tasks', async () => {
    const rev = await reverse();
    const play = await readJson<{ tasks: [number, number, string][] }>(diskFetcher, 'tasks/play.json.gz');
    const watch = await readJson<{ d0: number[] }>(diskFetcher, 'watch/tasks.json.gz');
    const cache = new Map<number, Int32Array>();
    let checked = 0;
    play.tasks.forEach(([start, target], i) => {
      if (!cache.has(target)) cache.set(target, bfs(rev, target));
      expect(cache.get(target)![start]).toBe(watch.d0[i]);
      checked++;
    });
    expect(checked).toBe(3200);
  });
});
