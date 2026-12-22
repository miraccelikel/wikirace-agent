import { describe, expect, it } from 'vitest';
import { buildMap, recordedDistances, shownSteps } from '../src/lib/compare';
import { StaticFiles } from '../src/lib/data/source';
import type { RunId, Trace } from '../src/lib/data/types';
import { failureOf, routeDistances, stuckSentence } from '../src/lib/failure';
import { bfs } from '../src/lib/graph';
import { chainParts } from '../src/lib/routes';
import { drawStarters, STARTER_MIX, STARTER_POOL } from '../src/lib/starters';
import { diskFetcher } from './helpers';

const data = new StaticFiles(diskFetcher);

describe('where a lost game got stuck', async () => {
  const [tasks, rev] = await Promise.all([data.tasks(), data.reverseGraph()]);
  const lost: { id: number; trace: Trace }[] = [];
  for (const run of ['n4', 'ppo0', 'b', 'g'] as RunId[]) {
    for (let id = 0; id < 3200; id += 7) {
      const trace = await data.trace(run, id);
      if (trace.ok) expect(failureOf(trace)).toBeNull();
      else lost.push({ id, trace });
    }
  }

  it('is the first page at the smallest distance, and no later page is closer', () => {
    expect(lost.length).toBeGreaterThan(200);
    for (const { trace } of lost) {
      const f = failureOf(trace)!;
      const d = routeDistances(trace) as number[];
      expect(f.d).toBe(Math.min(...d));
      expect(d.slice(0, f.step).every((x) => x > f.d)).toBe(true);
      expect(trace.path[f.step]).toBe(f.page);
      expect(f.step + f.after).toBe(trace.clicks);
      expect(Object.values(f.reasons).reduce((a, b) => a + b, 0)).toBe(f.pages);
    }
  });

  it('uses the distances of the graph, the last page included', () => {
    for (const { id, trace } of lost.slice(0, 12)) {
      const dist = bfs(rev, tasks[id].target);
      expect(routeDistances(trace)).toEqual(trace.path.map((v) => dist[v]));
    }
  });

  it('is marked on the map even when it falls into the summarised middle', () => {
    let inMiddle = 0;
    for (const { trace } of lost) {
      const f = failureOf(trace)!;
      const steps = shownSteps(trace, f.step);
      expect(steps.some((s) => s.kind === 'page' && s.step === f.step)).toBe(true);
      const pages = steps.filter((s) => s.kind === 'page').length;
      const gaps = steps.filter((s) => s.kind === 'gap');
      // clicks between neighbouring pages (1 each, unless a gap box stands between them) add up to the game
      expect(pages - 1 - gaps.length + gaps.reduce((a, g) => a + g.clicks, 0)).toBe(trace.clicks);
      if (gaps.length > 1) inMiddle++;
      const map = buildMap([{ run: 'n4', trace }], recordedDistances([trace]));
      expect(map.nodes.filter((n) => n.stuck).map((n) => n.page)).toEqual([f.page]);
      expect(map.nodes.filter((n) => n.ended).map((n) => n.page)).toEqual([trace.path[trace.clicks]]);
    }
    expect(inMiddle).toBeGreaterThan(0);
  });

  it('is told in one sentence', () => {
    const f = { step: 3, page: 1, d: 2, after: 97, pages: 1, reasons: { outside: 1, notProposed: 0, otherChosen: 0, none: 0 } };
    expect(stuckSentence(f, 'Köpek')).toBe('3. tıkta geldiği Köpek sayfasında hedefe 2 tık vardı; sonraki 97 tıkta daha fazla yaklaşamadı.');
    expect(stuckSentence({ ...f, step: 0, after: 100 }, 'Köpek')).toContain('Daha başlangıç sayfasında (Köpek)');
    expect(stuckSentence({ ...f, step: 100, after: 0 }, 'Köpek')).toContain('2 tık kala oyun bitti');
  });
});

describe('routes as text', () => {
  it('keep the stuck step between two gaps', () => {
    expect(chainParts(5, 4, 3)).toHaveLength(5);
    expect(chainParts(20, 2, 2, 9)).toEqual([{ step: 0 }, { step: 1 }, { hidden: 7 }, { step: 9 }, { hidden: 8 }, { step: 18 }, { step: 19 }]);
    expect(chainParts(20, 2, 2, 1)).toEqual([{ step: 0 }, { step: 1 }, { hidden: 16 }, { step: 18 }, { step: 19 }]);
  });
});

describe('tasks on the opening screen', async () => {
  const tasks = await data.tasks();
  it('are listed under their own distance, once each', () => {
    for (const [group, ids] of Object.entries(STARTER_POOL)) {
      expect(new Set(ids).size).toBe(ids.length);
      for (const id of ids) expect(tasks[id].group, `task ${id}`).toBe(group);
    }
  });
  it('are a fresh, repetition-free mix on every draw', () => {
    const draws = Array.from({ length: 20 }, () => drawStarters(tasks).map((t) => t.id));
    for (const d of draws) expect(new Set(d).size).toBe(STARTER_MIX.reduce((a, [, n]) => a + n, 0));
    expect(new Set(draws.map(String)).size).toBeGreaterThan(15);
  });
});
