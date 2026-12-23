import { describe, expect, it } from 'vitest';
import { buildMap, recordedDistances } from '../src/lib/compare';
import { StaticFiles } from '../src/lib/data/source';
import type { RunId } from '../src/lib/data/types';
import { bfs, stepsLeft, type Csr } from '../src/lib/graph';
import { pointAlong } from '../src/lib/maplayout';
import { comesLate, shuffle, STARTER_POOL, taskOrder } from '../src/lib/starters';
import { diskFetcher } from './helpers';

const data = new StaticFiles(diskFetcher);

describe("the player's hint", async () => {
  const [tasks, rev] = await Promise.all([data.tasks(), data.reverseGraph()]);
  it('is the true distance while no visited page is in the way', () => {
    for (const t of tasks.filter((_, i) => i % 400 === 0)) {
      expect(stepsLeft(rev, t.start, t.target, [t.start])).toBe(bfs(rev, t.target)[t.start]);
    }
  });
  it('goes around the visited pages, and says when they cut the target off', () => {
    // 0 → 1 → 4 and 0 → 2 → 3 → 4, given by incoming links
    const g: Csr = { n: 5, indptr: new Uint32Array([0, 0, 1, 2, 3, 5]), indices: new Uint16Array([0, 0, 2, 1, 3]) };
    expect(stepsLeft(g, 0, 4, [0])).toBe(2);
    expect(stepsLeft(g, 0, 4, [1, 0])).toBe(3);
    expect(stepsLeft(g, 0, 4, [1, 3, 0])).toBe(-1);
    expect(stepsLeft(g, 4, 4, [0, 1, 4])).toBe(0);
  });
});

describe('the replay on the map', async () => {
  it('has a box for every click, on a line that exists', async () => {
    for (const id of [1522, 52, 2047, 700]) {
      const inputs = await Promise.all((['ppo0', 'n4', 'b'] as RunId[]).map(async (run) => ({ run, trace: await data.trace(run, id) })));
      const dist = recordedDistances(inputs.map((i) => i.trace));
      const map = buildMap(inputs, dist, false);
      expect(map.nodes.every((n) => n.kind !== 'rejected') && map.edges.every((e) => e.runs.length)).toBe(true);
      for (const { run, trace } of inputs) {
        const stops = map.stops[run]!;
        expect(stops).toHaveLength(trace.path.length);
        stops.forEach((key, i) => {
          const n = map.nodes.find((x) => x.key === key)!;
          if (n.kind === 'page') expect([n.page, n.steps[run]]).toEqual([trace.path[i], i]);
          else expect(n.steps[run]).toBe(stops.indexOf(key));
          if (i && stops[i - 1] !== key) expect(map.edges.some((e) => e.from === stops[i - 1] && e.to === key && e.runs.includes(run))).toBe(true);
        });
      }
    }
  });
  it('moves the marker along the corners of a line', () => {
    const line: [number, number][] = [[0, 0], [10, 0], [10, 30]];
    expect(pointAlong(line, 0)).toEqual([0, 0]);
    expect(pointAlong(line, 0.5)).toEqual([10, 10]);
    expect(pointAlong(line, 1)).toEqual([10, 30]);
  });
});

it('the task list opens in another order each time, with every task in it', () => {
  const items = Array.from({ length: 200 }, (_, i) => i);
  const [a, b] = [shuffle(items), shuffle(items)];
  expect(a).not.toEqual(b);
  expect([...a].sort((x, y) => x - y)).toEqual(items);
});

it('tasks about sex or violence stay in the list, but after all the others', async () => {
  const [tasks, titles] = await Promise.all([data.tasks(), data.titles()]);
  const { order, early } = taskOrder(tasks, titles);
  const late = (i: number) => comesLate(titles[order[i].start]) || comesLate(titles[order[i].target]);
  expect(new Set(order.map((t) => t.id)).size).toBe(tasks.length);
  expect(order.every((_, i) => late(i) === i >= early)).toBe(true);
  expect([comesLate('Agapornis'), comesLate('İnternet pornografisi')]).toEqual([false, true]);
  expect(tasks.length - early).toBeLessThan(300);
  for (const id of Object.values(STARTER_POOL).flat()) expect(comesLate(titles[tasks[id].start]) || comesLate(titles[tasks[id].target]), `task ${id}`).toBe(false);
});
