// Games of this browser tab, so that the back button, another screen or a reload does not lose them. They stay in the
// tab's own session storage, are sent nowhere and are gone when the tab is closed.
import type { Status } from './game';

export interface SavedGame {
  task: number;
  path: number[];
  status: Status;
  ms: number; // time on the clock
  hints: number;
}

const KEY = 'wikirace-games';
const MAX = 20; // the latest games; older ones are dropped

const isGame = (g: SavedGame): boolean =>
  Number.isInteger(g?.task) && Array.isArray(g.path) && g.path.length > 0 && g.path.every((v) => Number.isInteger(v) && v >= 0) &&
  Number.isFinite(g.ms) && Number.isInteger(g.hints) && ['playing', 'reached', 'budget', 'dead_end', 'ended'].includes(g.status);

/** Oldest first. */
function read(): SavedGame[] {
  try {
    const all: unknown = JSON.parse(sessionStorage.getItem(KEY) ?? '[]');
    return Array.isArray(all) ? all.filter(isGame) : [];
  } catch {
    return []; // storage blocked or damaged: the game lasts as long as the screen
  }
}

function write(games: SavedGame[]): void {
  try {
    sessionStorage.setItem(KEY, JSON.stringify(games.slice(-MAX)));
  } catch {
    // nothing to keep
  }
}

export const savedGame = (task: number): SavedGame | null => read().find((g) => g.task === task) ?? null;

export function saveGame(game: SavedGame): void {
  write([...read().filter((g) => g.task !== game.task), game]);
}

export function forgetGame(task: number): void {
  write(read().filter((g) => g.task !== task));
}

/** A task chosen from a list starts anew if its game is over; one that is still going on is taken up again. */
export function forgetFinished(task: number): void {
  if (savedGame(task)?.status !== 'playing') forgetGame(task);
}

/** The latest game with at least one click that is not over. */
export const unfinishedGame = (): SavedGame | null => read().reverse().find((g) => g.status === 'playing' && g.path.length > 1) ?? null;
