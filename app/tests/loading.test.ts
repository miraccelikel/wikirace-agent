import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { httpFetcher, RETRY_MS } from '../src/lib/data/gz';
import { StaticFiles } from '../src/lib/data/source';
import { PlayerGame } from '../src/lib/game';
import { shortestPath, stepsLeft } from '../src/lib/graph';
import { diskFetcher } from './helpers';

describe('downloads', () => {
  const ok = () => new Response(new Uint8Array([1, 2, 3]), { headers: { 'content-type': 'application/gzip' } });
  const calls = vi.fn<() => Promise<Response>>();
  beforeEach(() => {
    vi.useFakeTimers();
    calls.mockReset();
    vi.stubGlobal('fetch', calls);
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });
  const settle = async <T>(p: Promise<T>) => {
    const r = p.then((value) => ({ value }), (error: Error) => ({ error }));
    await vi.runAllTimersAsync();
    return r;
  };

  it('are tried again when the connection drops or the server fails', async () => {
    calls.mockRejectedValueOnce(new TypeError('Failed to fetch')).mockResolvedValueOnce(new Response('', { status: 503 })).mockResolvedValueOnce(ok());
    expect(await settle(httpFetcher('data/')('x'))).toEqual({ value: new Uint8Array([1, 2, 3]) });
    expect(calls).toHaveBeenCalledTimes(3);
  });
  it('fail after the last try', async () => {
    calls.mockRejectedValue(new TypeError('Failed to fetch'));
    expect(await settle(httpFetcher('data/')('x'))).toHaveProperty('error');
    expect(calls).toHaveBeenCalledTimes(RETRY_MS.length + 1);
  });
  it('are not repeated for a missing file, even if the server answers with a page', async () => {
    calls.mockResolvedValueOnce(new Response('', { status: 404 }));
    expect(await settle(httpFetcher('data/')('x'))).toHaveProperty('error');
    calls.mockResolvedValueOnce(new Response('<!doctype html>', { headers: { 'content-type': 'text/html' } }));
    expect(await settle(httpFetcher('data/')('x'))).toHaveProperty('error');
    expect(calls).toHaveBeenCalledTimes(2);
  });
  it('that failed once can be asked for again', async () => {
    let up = false;
    const data = new StaticFiles((path) => (up ? diskFetcher(path) : Promise.reject(new Error('down'))));
    vi.useRealTimers();
    await expect(data.routes(268)).rejects.toThrow('down');
    up = true;
    expect(Object.keys(await data.routes(268))).toHaveLength(10);
  });
});

describe('ending the game early', () => {
  it('stops it for good, but does not change a finished game', () => {
    const g = new PlayerGame(0, 9);
    g.click(1);
    g.giveUp();
    expect([g.status, g.canClick(2), g.clicks]).toEqual(['ended', false, 1]);
    const won = new PlayerGame(0, 9);
    won.click(9);
    won.giveUp();
    expect(won.status).toBe('reached');
  });
  it('offers a way on from the last page that enters no visited page', async () => {
    const data = new StaticFiles(diskFetcher);
    const [tasks, rev] = await Promise.all([data.tasks(), data.reverseGraph()]);
    for (const id of [1522, 268, 700]) {
      const { path } = await data.trace('n4', id);
      const visited = path.slice(0, Math.min(path.length - 1, 30));
      const from = visited[visited.length - 1];
      const rest = shortestPath(rev, from, tasks[id].target, visited);
      expect(rest ? rest.length - 1 : -1).toBe(stepsLeft(rev, from, tasks[id].target, visited));
      expect(rest?.slice(1).some((v) => visited.includes(v)) ?? false).toBe(false);
    }
  });
});
