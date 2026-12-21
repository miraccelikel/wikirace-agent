import { describe, expect, it } from 'vitest';
import { StaticFiles } from '../src/lib/data/source';
import type { RunId, Trace } from '../src/lib/data/types';
import { RUNS } from '../src/lib/names';
import {
  checkTrace, chosenIndex, decisionNumbers, EDGE_NAMES, edgeKind, explain, routeWindow, splOf, startDistance, stepCount,
} from '../src/lib/watch';
import { diskFetcher } from './helpers';

const CODE_NAMES = /\b(n4|N4|a0|a1|ppo_v1|ppo[0-2]|[ABCDG]|B′|R0|H1|lr_gap\w*|bilge_gap)\b/;
const data = new StaticFiles(diskFetcher);

describe('watch helpers', () => {
  it('shows head, a window around the step and the tail, with gaps', () => {
    expect(routeWindow(5, 2)).toEqual([0, 1, 2, 3, 4]);
    expect(routeWindow(101, 50)).toEqual([0, 1, null, 48, 49, 50, 51, 52, null, 100]);
    expect(routeWindow(101, 0)).toEqual([0, 1, 2, null, 100]);
    expect(routeWindow(101, 100)).toEqual([0, 1, null, 98, 99, 100]);
  });
  it('computes SPL as in the reports', () => {
    expect(splOf(true, 4, 4)).toBe(1);
    expect(splOf(true, 3, 6)).toBe(0.5);
    expect(splOf(false, 3, 100)).toBe(0);
  });
});

describe('task 1522, PPO seed 1 (the acceptance case)', async () => {
  const [titles, t] = await Promise.all([data.titles(), data.trace('ppo1', 1522)]);
  const name = (v: number) => titles[v];

  it('follows the recorded route with the recorded click kinds', () => {
    expect(checkTrace(t)).toBeNull();
    expect(t.path.map(name)).toEqual(['Aile (dizi)', 'Türkiye', 'Anadolu çoban köpeği', 'Köpek', 'Golden Retriever']);
    expect(stepCount(t)).toBe(5);
    expect([0, 1, 2, 3].map((i) => EDGE_NAMES[edgeKind(t, i)])).toEqual(['sıralayıcı', 'Bilge', 'sıralayıcı', 'otomatik']);
    expect(startDistance(t)).toBe(4);
    expect(t.ok && t.clicks === 4).toBe(true);
  });

  it('at Türkiye: ranker proposes Birleşik Krallık, Bilge proposes Anadolu çoban köpeği at rank 6, PPO switches', () => {
    const p = t.pts[1];
    expect(name(p.u)).toBe('Türkiye');
    expect(name(p.k[0])).toBe('Birleşik Krallık');
    expect(name(p.k[p.a1])).toBe('Anadolu çoban köpeği');
    expect(p.a1 + 1).toBe(6);
    expect(p.a).toBe(1);
    expect(name(p.k[chosenIndex(p)])).toBe('Anadolu çoban köpeği');
    expect(p.n).toBe(1081);
    const n = decisionNumbers(p);
    expect(n.rankerGap).toBeCloseTo(p.r[0]! - p.r[p.a1]!, 3);
    expect(n.bilgeGap).toBeCloseTo(p.b[p.a1]! - p.b[0]!, 3);
  });

  it('writes template sentences without code names and without a PPO probability', () => {
    for (const p of t.pts) {
      expect(p.p).toBeNull();
      for (const showD of [false, true]) {
        const lines = explain(p, 'ppo1', titles, showD);
        for (const s of lines) expect(s).not.toMatch(CODE_NAMES);
        expect(lines.join(' ')).not.toMatch(/olasılık/);
        expect(lines.join(' ').includes('Gerçek uzaklık')).toBe(showD);
      }
    }
    expect(explain(t.pts[1], 'ppo1', titles, false)[1]).toBe("PPO ajanı Bilge'nin önerisine geçti.");
  });

  it('the ranker-following agent goes to Birleşik Krallık and loses at 100 clicks', async () => {
    const n4 = await data.trace('n4', 1522);
    expect(checkTrace(n4)).toBeNull();
    expect(name(n4.path[2])).toBe('Birleşik Krallık');
    expect(n4.ok).toBe(false);
    expect(n4.clicks).toBe(100);
    expect(n4.pts.every((p) => p.a !== 1)).toBe(true);
  });

  it('shows a recorded selector probability only where one exists (imitation tree)', async () => {
    const c = await data.trace('c1', 1522);
    const p = c.pts.find((x) => x.a !== -1 && x.p !== null)!;
    expect(explain(p, 'c1', titles, false).some((s) => s.startsWith('Kayıtlı olasılık'))).toBe(true);
  });
});

describe('recorded traces are consistent with their routes', () => {
  const shards = (run: RunId) => (run === 'ppo1' ? [...Array(100).keys()] : [0, 33, 66, 99]);
  for (const run of Object.keys(RUNS) as RunId[]) {
    it(`${run}`, async () => {
      for (const s of shards(run)) {
        const first = s * 32;
        const [traces, routes] = await Promise.all([
          Promise.all([...Array(32).keys()].map((i) => data.trace(run, first + i))),
          Promise.all([...Array(32).keys()].map((i) => data.routes(first + i))),
        ]);
        traces.forEach((t: Trace, i) => {
          expect(checkTrace(t), `task ${first + i}`).toBeNull();
          const r = routes[i][run]!;
          expect(r[0]).toEqual(t.path);
          expect([r[1], r[2], r[3]]).toEqual([t.ok, t.why, t.clicks]);
        });
      }
    }, 60_000);
  }
});
