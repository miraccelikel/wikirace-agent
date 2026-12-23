// The player's finished game next to a recorded agent game on the same task. Pure functions; used only once the
// player's game is over. Distances are true distances to the target and may be unknown for the player's pages.
import type { Trace } from './data/types';

export type Winner = 'you' | 'agent' | 'tie' | 'none'; // none: neither reached the target

export function winnerOf(youWon: boolean, youClicks: number, agentWon: boolean, agentClicks: number): Winner {
  if (!youWon && !agentWon) return 'none';
  if (youWon !== agentWon) return youWon ? 'you' : 'agent';
  return youClicks === agentClicks ? 'tie' : youClicks < agentClicks ? 'you' : 'agent';
}

export function verdict(winner: Winner, youWon: boolean, youClicks: number, agentWon: boolean, agentClicks: number, agent: string): string {
  if (winner === 'none') return `Berabere: ne sen ne ${agent} hedefe ulaştı.`;
  if (winner === 'tie') return `Berabere: ikiniz de ${youClicks} tıkta ulaştınız.`;
  const gap = Math.abs(youClicks - agentClicks);
  if (winner === 'you') return agentWon ? `Kazandın: ${agent} senden ${gap} tık fazla kullandı.` : `Kazandın: ${agent} hedefe ulaşamadı.`;
  return youWon ? `${agent} kazandı: ${gap} tık daha az kullandı.` : `${agent} kazandı: ${agentClicks} tıkta ulaştı.`;
}

/** Distances by page; undefined when not known, negative when the target cannot be reached from the page. */
export type Distances = Record<number, number | undefined>;

export type Move = 'closer' | 'same' | 'farther';
export const MOVE_NAMES: Record<Move, string> = { closer: 'yaklaştı', same: 'aynı uzaklıkta', farther: 'uzaklaştı' };

export interface Cell {
  page: number;
  d?: number;
  move?: Move; // how the click that led here changed the distance
}

export interface DuelRow {
  step: number;
  you: Cell | null;
  agent: Cell | null;
  same: boolean; // both routes are still identical up to this page
}

function cells(path: number[], dist: Distances): Cell[] {
  return path.map((page, i) => {
    const d = dist[page];
    const before = i ? dist[path[i - 1]] : undefined;
    if (d === undefined || before === undefined || d < 0 || before < 0) return { page, d };
    return { page, d, move: d < before ? 'closer' : d === before ? 'same' : 'farther' };
  });
}

export function duelRows(you: number[], agent: number[], dist: Distances): DuelRow[] {
  const a = cells(you, dist);
  const b = cells(agent, dist);
  let same = true;
  return Array.from({ length: Math.max(a.length, b.length) }, (_, step) => {
    same &&= a[step]?.page === b[step]?.page;
    return { step, you: a[step] ?? null, agent: b[step] ?? null, same };
  });
}

export interface MoveCounts {
  closer: number;
  same: number;
  farther: number;
}

/** Counts of the moves of a route, or null while some distance on it is unknown. */
export function moveCounts(path: number[], dist: Distances): MoveCounts | null {
  const list = cells(path, dist).slice(1);
  if (list.some((c) => c.move === undefined)) return null;
  const count = (m: Move) => list.filter((c) => c.move === m).length;
  return { closer: count('closer'), same: count('same'), farther: count('farther') };
}

export interface Split {
  step: number; // both were on this page after the same clicks
  page: number;
  you: number; // where the player went
  agent: number; // where the agent went
  rank: number | null; // place of the player's choice among the agent's ten candidates (1 = first), null: not among them
  offered: number; // candidates the agent had; 0 when it clicked the target's link without ranking
}

/** The first page on which player and agent chose differently; null when one route is the start of the other. */
export function firstSplit(you: number[], trace: Trace): Split | null {
  const agent = trace.path;
  const at = you.findIndex((v, i) => v !== agent[i]);
  if (at < 1 || at >= agent.length) return null;
  const step = at - 1;
  // Same page and same pages visited before it, so the recorded candidates are the ones the player's page offered too.
  const k = trace.pts[step]?.k ?? [];
  const i = k.indexOf(you[at]);
  return { step, page: you[step], you: you[at], agent: agent[at], rank: i < 0 ? null : i + 1, offered: k.length };
}

/** Pages on which the target was one click away and the player went elsewhere. */
export function missedTargets(you: number[], target: number, dist: Distances): number[] {
  return you.slice(0, -1).filter((v, i) => dist[v] === 1 && you[i + 1] !== target);
}
