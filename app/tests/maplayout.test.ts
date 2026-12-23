import { describe, expect, it } from 'vitest';
import { bestInput, buildMap, recordedDistances, type RouteMap } from '../src/lib/compare';
import { StaticFiles } from '../src/lib/data/source';
import type { RunId } from '../src/lib/data/types';
import { shortestPath } from '../src/lib/graph';
import { assignTracks, BOX_H, layoutMap, roundedPath, type MapLayout, type Point } from '../src/lib/maplayout';
import { diskFetcher } from './helpers';

const data = new StaticFiles(diskFetcher);
const RUN_SETS: RunId[][] = [['ppo0', 'n4'], ['ppo1', 'n4', 'b'], ['c0', 'g', 'ppo2']];

async function mapOf(id: number, runs: RunId[], best?: number[]): Promise<RouteMap> {
  const inputs = await Promise.all(runs.map(async (run) => ({ run, trace: await data.trace(run, id) })));
  const dist = recordedDistances(inputs.map((i) => i.trace));
  if (!best) return buildMap(inputs, dist);
  const b = bestInput(best);
  return buildMap([...inputs, b.input], { ...dist, ...b.dist });
}

const segments = (points: Point[]) => points.slice(1).map((q, i) => [points[i], q] as [Point, Point]);

/** Boxes a line runs through, other than touching the edge of the two boxes it joins. */
function boxesCrossed(map: RouteMap, l: MapLayout): string[] {
  const bad: string[] = [];
  for (const line of l.lines) {
    for (const [p, q] of segments(line.points)) {
      const [x0, x1] = [Math.min(p[0], q[0]), Math.max(p[0], q[0])];
      const [y0, y1] = [Math.min(p[1], q[1]), Math.max(p[1], q[1])];
      for (const n of map.nodes) {
        const [bx, by] = [l.colX[n.col], l.rowY[n.row]];
        if (x1 > bx + 0.01 && x0 < bx + l.boxW - 0.01 && y1 > by + 0.01 && y0 < by + BOX_H - 0.01) bad.push(`${line.key} through ${n.key}`);
      }
    }
  }
  return bad;
}

/** Pairs of lines that lie on top of each other along a stretch, vertically or horizontally. */
function overlaps(l: MapLayout): string[] {
  const bad: string[] = [];
  const segs = l.lines.flatMap((line) => segments(line.points).map((s) => ({ key: line.key, s })));
  for (let i = 0; i < segs.length; i++) {
    for (let j = i + 1; j < segs.length; j++) {
      if (segs[i].key === segs[j].key) continue;
      for (const [along, across] of [[0, 1], [1, 0]] as const) {
        const [[a, b], [c, d]] = [segs[i].s, segs[j].s];
        if (a[across] !== b[across] || c[across] !== d[across] || Math.abs(a[across] - c[across]) > 0.5) continue;
        const shared = Math.min(Math.max(a[along], b[along]), Math.max(c[along], d[along])) - Math.max(Math.min(a[along], b[along]), Math.min(c[along], d[along]));
        if (shared > 1) bad.push(`${segs[i].key} on ${segs[j].key}`);
      }
    }
  }
  return bad;
}

describe('map layout on recorded games', () => {
  it('gives every box its own cell, and no line runs through a box or on another line', async () => {
    let lines = 0;
    const [tasks, rev] = await Promise.all([data.tasks(), data.reverseGraph()]);
    for (let id = 0; id < 3200; id += 8) {
      // 8 and 4 share a factor with the task order (one distance group in four), so step through the groups too
      const task = id + ((id / 8) % 4);
      const runs = RUN_SETS[(id / 8) % RUN_SETS.length];
      // half of the maps also carry a shortest route
      const map = await mapOf(task, runs, (id / 8) % 2 ? shortestPath(rev, tasks[task].start, tasks[task].target)! : undefined);
      expect(new Set(map.nodes.map((n) => `${n.col}:${n.row}`)).size, `task ${task}`).toBe(map.nodes.length);
      const l = layoutMap(map, id % 16 ? 1270 : undefined);
      lines += l.lines.length;
      expect(boxesCrossed(map, l), `task ${task}`).toEqual([]);
      expect(overlaps(l), `task ${task}`).toEqual([]);
      for (const [x, y] of l.lines.flatMap((v) => v.points)) {
        expect(x > 0 && x < l.width && y > 0 && y < l.height, `task ${task}`).toBe(true);
      }
    }
    expect(lines).toBeGreaterThan(4000);
  });

  it('narrows the boxes only when the whole map then fits', async () => {
    const map = await mapOf(2047, ['ppo0', 'n4', 'b']); // six columns
    const wide = layoutMap(map);
    const fitted = layoutMap(map, 1270);
    expect(wide.width).toBeGreaterThan(1270);
    expect(fitted.width).toBeLessThanOrEqual(1270);
    expect(fitted.boxW).toBeLessThan(wide.boxW);
    expect(layoutMap(map, 360).boxW).toBe(wide.boxW);
  });

  it('draws a shortest route as one straight row', async () => {
    const map = await mapOf(1522, ['ppo1', 'n4']);
    expect(map.nodes.filter((n) => n.kind === 'page' && n.runs.includes('ppo1')).map((n) => n.row)).toEqual([0, 0, 0, 0, 0]);
  });
});

describe('layout helpers', () => {
  it('separates overlapping intervals and reuses tracks for the others', () => {
    expect(assignTracks([[0, 10], [2, 4], [5, 7], [20, 30]])).toEqual([1, 0, 0, 0]);
  });
  it('rounds corners and keeps the ends', () => {
    expect(roundedPath([[0, 0], [20, 0], [20, 20]], 6)).toBe('M 0 0 L 14 0 Q 20 0 20 6 L 20 20');
  });
});
