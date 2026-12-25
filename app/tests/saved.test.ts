import { beforeEach, describe, expect, it, vi } from 'vitest';
import { Clock } from '../src/lib/clock';
import { StaticFiles } from '../src/lib/data/source';
import { PlayerGame } from '../src/lib/game';
import { forgetFinished, forgetGame, savedGame, saveGame, unfinishedGame, type SavedGame } from '../src/lib/saved';
import { fold } from '../src/lib/search';
import { diskFetcher } from './helpers';

const game = (task: number, path: number[], status: SavedGame['status'] = 'playing'): SavedGame => ({ task, path, status, ms: 4200, hints: 1 });

describe('the games kept in the tab', () => {
  let store: Map<string, string>;
  beforeEach(() => {
    store = new Map();
    vi.stubGlobal('sessionStorage', { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) });
  });

  it('come back as they were left', () => {
    saveGame(game(7, [1, 2, 3]));
    expect(savedGame(7)).toEqual(game(7, [1, 2, 3]));
    expect(savedGame(8)).toBeNull();
    const g = PlayerGame.replay(9, [1, 2, 3], 'playing');
    expect([g.current, g.clicks, g.status, g.canClick(2), g.canClick(9)]).toEqual([3, 2, 'playing', false, true]);
    const clock = new Clock(() => 0);
    clock.reset(4200);
    expect(clock.seconds).toBe(4);
  });
  it('keep their end', () => {
    expect(PlayerGame.replay(3, [1, 2, 3], 'reached').status).toBe('reached');
    expect(PlayerGame.replay(9, [1, 2], 'ended').status).toBe('ended');
    expect(() => PlayerGame.replay(9, [1, 2, 1], 'playing')).toThrow();
  });
  it('offer the latest one that was started and is not over', () => {
    saveGame(game(1, [5, 6]));
    saveGame(game(2, [5, 6, 7]));
    saveGame(game(3, [5]));
    saveGame(game(4, [5, 9], 'reached'));
    expect(unfinishedGame()?.task).toBe(2);
    saveGame(game(1, [5, 6, 8]));
    expect(unfinishedGame()?.task).toBe(1);
    forgetGame(1);
    expect(unfinishedGame()?.task).toBe(2);
  });
  it('are dropped when a finished task is chosen again, and kept when it is still going on', () => {
    saveGame(game(1, [5, 6]));
    saveGame(game(2, [5, 6], 'ended'));
    forgetFinished(1);
    forgetFinished(2);
    expect([savedGame(1)?.task, savedGame(2)]).toEqual([1, null]);
  });
  it('are at most twenty, and damaged or blocked storage is no error', () => {
    for (let k = 0; k < 30; k++) saveGame(game(k, [1, 2]));
    expect([savedGame(9), savedGame(10)?.task]).toEqual([null, 10]);
    store.set('wikirace-games', '[{"task":"x"},3,null]');
    expect(unfinishedGame()).toBeNull();
    store.set('wikirace-games', '{broken');
    expect(savedGame(1)).toBeNull();
    vi.stubGlobal('sessionStorage', undefined);
    saveGame(game(1, [1, 2]));
    expect(savedGame(1)).toBeNull();
  });
});

describe('the title search', () => {
  it('asks for no Turkish letters, accents or case', () => {
    expect(['Atatürk', 'IZMIR', 'İzmir', 'Diyarbakır', 'Hükûmeti', 'Đurađ', 'Pi’nin'].map(fold)).toEqual(['ataturk', 'izmir', 'izmir', 'diyarbakir', 'hukumeti', 'durad', "pi'nin"]);
  });
  it('finds the same tasks with and without Turkish letters', async () => {
    const data = new StaticFiles(diskFetcher);
    const [tasks, titles] = await Promise.all([data.tasks(), data.titles()]);
    const found = (q: string) => tasks.filter((t) => [t.start, t.target].some((v) => fold(titles[v]).includes(fold(q)))).length;
    expect([found('ataturk'), found('osmanli'), found('IZMIR')]).toEqual([found('Atatürk'), found('Osmanlı'), found('İzmir')]);
    expect([found('ataturk'), found('osmanli'), found('IZMIR')]).toEqual([12, 41, 26]);
  });
});
