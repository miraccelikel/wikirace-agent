import { describe, expect, it } from 'vitest';
import { assignSlots, buildMap, HEAD, LONG, outcome, OUTCOME_COLORS, recordedDistances, shownSteps, SLOT_COLORS, TAIL } from '../src/lib/compare';
import { StaticFiles } from '../src/lib/data/source';
import type { RunId, Trace } from '../src/lib/data/types';
import { bfs } from '../src/lib/graph';
import { RUNS } from '../src/lib/names';
import { diskFetcher } from './helpers';

const data = new StaticFiles(diskFetcher);

describe('agent colour slots', () => {
  it('keep every agent on its colour when others come and go', () => {
    let s = assignSlots([], ['ppo1', 'n4']);
    expect(s).toEqual(['ppo1', 'n4', null]);
    s = assignSlots(s, ['n4']);
    expect(s).toEqual([null, 'n4', null]);
    s = assignSlots(s, ['n4', 'c0', 'g']);
    expect(s).toEqual(['c0', 'n4', 'g']);
    expect(assignSlots(s, ['n4', 'c0', 'g', 'b'])).toEqual(['c0', 'n4', 'g']);
  });
});

describe('long routes', () => {
  const trace = (clicks: number): Trace => ({ path: [...Array(clicks + 1).keys()], ok: false, why: 'budget', clicks, pts: [] });
  it('show short routes whole', () => {
    expect(shownSteps(trace(LONG))).toHaveLength(LONG + 1);
  });
  it('show the first clicks, a gap box and the last approach', () => {
    const s = shownSteps(trace(100));
    expect(s.filter((x) => x.kind === 'page')).toHaveLength(HEAD + 1 + TAIL + 1);
    expect(s[HEAD + 1]).toEqual({ kind: 'gap', clicks: 100 - TAIL - HEAD });
    expect(s.at(-1)).toEqual({ kind: 'page', step: 100 });
  });
});

describe('task 1522 map (the acceptance case)', async () => {
  const [titles, rev, tasks] = await Promise.all([data.titles(), data.reverseGraph(), data.tasks()]);
  const task = tasks[1522];
  const dist = bfs(rev, task.target);
  const runs: RunId[] = ['ppo1', 'n4'];
  const traces = await Promise.all(runs.map((r) => data.trace(r, 1522)));
  const map = buildMap(runs.map((run, i) => ({ run, trace: traces[i] })), dist);
  const node = (title: string) => map.nodes.find((n) => n.page !== null && titles[n.page] === title)!;

  it('browser distances equal the recorded ones on every decision', () => {
    for (const t of traces) {
      for (const p of t.pts) {
        expect(dist[p.u]).toBe(p.d);
        expect(p.k.map((v) => dist[v])).toEqual(p.dk);
      }
    }
  });

  it('puts pages in columns by distance, from the start (4) to the target', () => {
    expect(map.maxD).toBe(4);
    expect(node('Aile (dizi)').col).toBe(0);
    expect(node('Türkiye').col).toBe(1);
    expect(node('Golden Retriever').col).toBe(4);
    expect(node('Aile (dizi)').runs).toEqual(['ppo1', 'n4']);
  });

  it('the ranker-following agent goes from Türkiye to Birleşik Krallık and its 100 clicks are summarised', () => {
    expect(map.edges.find((e) => e.from === node('Türkiye').key && e.to === node('Birleşik Krallık').key)?.runs).toEqual(['n4']);
    expect(map.edges.find((e) => e.from === node('Türkiye').key && e.to === node('Anadolu çoban köpeği').key)?.runs).toEqual(['ppo1']);
    const gap = map.nodes.find((n) => n.kind === 'gap')!;
    expect(gap.runs).toEqual(['n4']);
    expect(gap.gapClicks).toBe(100 - TAIL - HEAD);
    expect(traces[1].ok).toBe(false);
  });

  it('shows the proposals not taken in grey, and shared edges once per agent', () => {
    expect(node('Köpek ırkları listesi').kind).toBe('rejected');
    expect(node('Nur Sürer').kind).toBe('rejected');
    expect(node('Birleşik Krallık').kind).toBe('page'); // rejected by PPO but visited by the other agent
    expect(map.edges.find((e) => e.from === node('Aile (dizi)').key && e.to === node('Türkiye').key)?.runs).toEqual(['ppo1', 'n4']);
    expect(map.edges.filter((e) => e.runs.length === 0).every((e) => map.nodes.find((n) => n.key === e.to)!.kind === 'rejected')).toBe(true);
  });

  it('counts closer links outside the ten candidates from the record', () => {
    const p = traces[0].pts[1];
    expect(node('Türkiye').outside).toBe(p.nc! - p.dk!.filter((x) => x === p.d! - 1).length);
  });
});

describe('the map from recorded distances', () => {
  it('equals the map from breadth-first search for every agent, on won and lost games', async () => {
    const [rev, tasks] = await Promise.all([data.reverseGraph(), data.tasks()]);
    const runs = Object.keys(RUNS) as RunId[];
    let lost = 0;
    for (const id of [0, 108, 605, 1522, 1523, 2047, 3199]) {
      const dist = bfs(rev, tasks[id].target);
      expect(await data.startDistance(id)).toBe(dist[tasks[id].start]);
      const inputs = await Promise.all(runs.map(async (run) => ({ run, trace: await data.trace(run, id) })));
      lost += inputs.filter((i) => !i.trace.ok).length;
      for (const [v, d] of Object.entries(recordedDistances(inputs.map((i) => i.trace)))) expect(d).toBe(dist[Number(v)]);
      for (const i of inputs) expect(buildMap([i], recordedDistances([i.trace]))).toEqual(buildMap([i], dist));
      expect(buildMap(inputs.slice(0, 3), recordedDistances(inputs.slice(0, 3).map((i) => i.trace)))).toEqual(buildMap(inputs.slice(0, 3), dist));
    }
    expect(lost).toBeGreaterThan(0);
  });
});

describe('results come verbatim from the summary file', async () => {
  const s = await data.results();

  it('labels both sets and their sizes', () => {
    expect(s.selection.set).toBe('selection');
    expect(s.selection.tasks).toBe(3200);
    expect(s.final_test.set).toBe('final_test');
    expect(s.final_test.tasks).toBe(12000);
    expect(Object.keys(s.final_test.policies).sort()).toEqual(['ppo', 'ranker']);
  });

  it('splits every agent into four outcomes that add up to 100 tasks', () => {
    const all = [
      ...Object.values(s.selection.agents).map((a) => outcome(a.all_games.optimal, a.all_games.within1, a.win_rate)),
      ...Object.values(s.final_test.policies).map((p) => outcome(p.optimal, p.within1, p.success)),
    ];
    for (const o of all) {
      expect(o.shortest + o.plusOne + o.longer + o.lost).toBeCloseTo(100, 9);
      expect(Math.min(o.shortest, o.plusOne, o.longer, o.lost)).toBeGreaterThanOrEqual(0);
    }
    const lostShare = Object.values(s.selection.agents).map((a) => outcome(a.all_games.optimal, a.all_games.within1, a.win_rate).lost / 100);
    expect(lostShare).toEqual(Object.values(s.selection.agents).map((a) => expect.closeTo(a.all_games.lost, 12)));
  });

  it('keeps the reported final-test figures', () => {
    expect(s.final_test.policies.ranker.spl).toBeCloseTo(0.4406, 4);
    expect(s.final_test.policies.ppo.spl).toBeCloseTo(0.5008, 4);
    expect(s.final_test.policies.ppo.runs).toBe(3);
  });
});

// WCAG relative luminance and contrast ratio.
function contrast(a: string, b: string): number {
  const lum = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255)
    .map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
    .reduce((s, c, i) => s + c * [0.2126, 0.7152, 0.0722][i], 0);
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

describe('colour contrast', () => {
  it('agent lines stand out from the map columns (3:1 for graphics)', () => {
    for (const c of SLOT_COLORS) expect(contrast(c, '#f4f7f8')).toBeGreaterThanOrEqual(3);
  });
  it('numbers inside the result bars are readable (4.5:1 for text)', () => {
    const ink: Record<keyof typeof OUTCOME_COLORS, string> = { shortest: '#ffffff', plusOne: '#ffffff', longer: '#102d40', lost: '#ffffff' };
    for (const k of Object.keys(OUTCOME_COLORS) as (keyof typeof OUTCOME_COLORS)[]) {
      expect(contrast(ink[k], OUTCOME_COLORS[k])).toBeGreaterThanOrEqual(4.5);
    }
  });
});
