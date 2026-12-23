import { describe, expect, it } from 'vitest';
import { StaticFiles } from '../src/lib/data/source';
import type { Routes, RunId } from '../src/lib/data/types';
import { shortestPath } from '../src/lib/graph';
import { runsName } from '../src/lib/names';
import { groupRoutes } from '../src/lib/routes';
import { pageLinks } from '../src/lib/data/source';
import { diskFetcher } from './helpers';

const data = new StaticFiles(diskFetcher);

describe('a shortest route', () => {
  it('has the recorded length and follows links that are on the pages', async () => {
    const [rev, tasks] = await Promise.all([data.reverseGraph(), data.tasks()]);
    for (const id of [52, 108, 605, 1522, 1523]) {
      const { start, target } = tasks[id];
      const path = shortestPath(rev, start, target)!;
      expect(path[0]).toBe(start);
      expect(path[path.length - 1]).toBe(target);
      expect(path.length - 1).toBe(await data.startDistance(id));
      for (let i = 0; i + 1 < path.length; i++) expect(pageLinks(await data.page(path[i])).has(path[i + 1])).toBe(true);
    }
  });

  it('is null when the target cannot be reached', () => {
    // one link 0 -> 1, stored as the reverse graph
    const rev = { n: 3, indptr: new Uint32Array([0, 0, 1, 1]), indices: new Uint16Array([0]) };
    expect(shortestPath(rev, 0, 1)).toEqual([0, 1]);
    expect(shortestPath(rev, 2, 1)).toBeNull();
  });
});

describe('agent rows of the end card', () => {
  const routes: Routes = {
    ppo0: [[1, 2, 3], true, 'reached', 2],
    ppo1: [[1, 4, 3], true, 'reached', 2],
    ppo2: [[1, 2, 3], true, 'reached', 2],
    n4: [[1, 2, 3], true, 'reached', 2],
  };
  const runs: RunId[] = ['ppo0', 'ppo1', 'ppo2', 'n4'];

  it('joins seeds with the same route but never two different agents', () => {
    const groups = groupRoutes(routes, runs);
    expect(groups.map((g) => g.runs)).toEqual([['ppo0', 'ppo2'], ['ppo1'], ['n4']]);
    expect(groups.map((g) => runsName(g.runs))).toEqual(['PPO ajanı · tohum 0, 2', 'PPO ajanı · tohum 1', 'Sıralayıcıya uyan ajan']);
  });

  it('keeps missing records apart from recorded routes', () => {
    expect(groupRoutes({ ppo1: routes.ppo1 }, ['ppo0', 'ppo1']).map((g) => g.route)).toEqual([null, routes.ppo1]);
  });
});
