import { describe, expect, it } from 'vitest';
import { recordedDistances } from '../src/lib/compare';
import { StaticFiles } from '../src/lib/data/source';
import { duelRows, firstSplit, missedTargets, moveCounts, verdict, winnerOf } from '../src/lib/duel';
import { bfs } from '../src/lib/graph';
import { diskFetcher } from './helpers';

const data = new StaticFiles(diskFetcher);

describe('who wins', () => {
  it('compares success first, then clicks', () => {
    expect(winnerOf(true, 9, false, 100)).toBe('you');
    expect(winnerOf(false, 3, true, 80)).toBe('agent');
    expect(winnerOf(true, 4, true, 6)).toBe('you');
    expect(winnerOf(true, 4, true, 4)).toBe('tie');
    expect(winnerOf(false, 5, false, 100)).toBe('none');
  });
  it('says so in words', () => {
    expect(verdict('you', true, 4, true, 6, 'PPO ajanı')).toBe('Kazandın: PPO ajanı senden 2 tık fazla kullandı.');
    expect(verdict('agent', false, 100, true, 7, 'PPO ajanı')).toBe('PPO ajanı kazandı: 7 tıkta ulaştı.');
  });
});

describe('steps', () => {
  const dist = { 0: 2, 1: 1, 2: 2, 3: 3, 9: 0 };
  it('lines the routes up and marks how each click changed the distance', () => {
    const rows = duelRows([0, 2, 3], [0, 1, 9], dist);
    expect(rows.map((r) => r.same)).toEqual([true, false, false]);
    expect(rows.map((r) => r.you?.move)).toEqual([undefined, 'same', 'farther']);
    expect(rows.map((r) => r.agent?.move)).toEqual([undefined, 'closer', 'closer']);
    expect(duelRows([0], [0, 1, 9], dist)[2].you).toBeNull();
  });
  it('gives no totals while a distance is unknown', () => {
    expect(moveCounts([0, 1, 9], dist)).toEqual({ closer: 2, same: 0, farther: 0 });
    expect(moveCounts([0, 77, 9], dist)).toBeNull();
  });
  it('finds the pages that linked to the target but were left another way', () => {
    expect(missedTargets([0, 1, 2, 1, 9], 9, dist)).toEqual([1]);
    expect(missedTargets([0, 1], 9, dist)).toEqual([]); // the game ended there, no click was left
    expect(missedTargets([0, 1, 9], 9, dist)).toEqual([]);
  });
});

describe('against a recorded game', async () => {
  const [trace, tasks, rev] = await Promise.all([data.trace('ppo1', 1522), data.tasks(), data.reverseGraph()]);

  it('finds the first different choice and its place among the candidates', () => {
    const [start, second] = trace.path;
    const other = trace.pts[1].k[3];
    expect(firstSplit([start, second, other], trace)).toMatchObject({ step: 1, page: second, you: other, agent: trace.path[2], rank: 4, offered: 10 });
    expect(firstSplit([start, 29000], trace)).toMatchObject({ step: 0, rank: null });
    expect(firstSplit(trace.path, trace)).toBeNull();
    expect(firstSplit(trace.path.slice(0, 2), trace)).toBeNull();
    const last = trace.path.length - 2; // page of the automatic click: nothing was ranked
    expect(firstSplit([...trace.path.slice(0, last + 1), start], trace)).toMatchObject({ step: last, offered: 0 });
  });

  it('gets the same rows from the recorded distances as from the graph', () => {
    const graph = bfs(rev, tasks[1522].target);
    expect(duelRows(trace.path, trace.path, recordedDistances([trace]))).toEqual(duelRows(trace.path, trace.path, graph as never));
  });
});
