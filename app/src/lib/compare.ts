// The Compare screen: the single-task map (columns by true distance to the target) and the result rows.
// Pure functions; the distances are the ones recorded in the traces (d and dk), so no graph is needed.
import type { RunId, Trace } from './data/types';
import { chosenIndex } from './watch';

/** Map colours of the (at most three) selected agents: a palette validated all-pairs for colour-vision deficiency. */
export const SLOT_COLORS = ['#257de0', '#e0601c', '#00977a'] as const;
export const MAX_SELECTED = SLOT_COLORS.length;

/** Keeps every selected run on its slot when another one is added or removed (colour follows the agent). */
export function assignSlots(previous: (RunId | null)[], selected: RunId[]): (RunId | null)[] {
  const slots: (RunId | null)[] = Array.from({ length: MAX_SELECTED }, (_, i) =>
    previous[i] && selected.includes(previous[i]!) ? previous[i]! : null);
  for (const r of selected) {
    if (slots.includes(r)) continue;
    const free = slots.indexOf(null);
    if (free >= 0) slots[free] = r;
  }
  return slots;
}

/** Routes longer than LONG clicks show their first HEAD clicks and their last TAIL pages, with a gap box between. */
export const LONG = 10;
export const HEAD = 4;
export const TAIL = 3;

export type Shown = { kind: 'page'; step: number } | { kind: 'gap'; clicks: number };

export function shownSteps(t: Trace): Shown[] {
  const n = t.path.length - 1;
  if (n <= LONG) return t.path.map((_, step) => ({ kind: 'page', step }));
  const out: Shown[] = [];
  for (let s = 0; s <= HEAD; s++) out.push({ kind: 'page', step: s });
  out.push({ kind: 'gap', clicks: n - TAIL - HEAD });
  for (let s = n - TAIL; s <= n; s++) out.push({ kind: 'page', step: s });
  return out;
}

export type NodeKind = 'page' | 'rejected' | 'gap';

export interface MapNode {
  key: string;
  kind: NodeKind;
  page: number | null; // graph node; null for a gap box
  d: number; // true distance to the target (the column)
  runs: RunId[]; // agents that visited the page (or whose route the gap box belongs to)
  gapClicks?: number;
  outside?: number; // closer links on the page that were not among the ten candidates
  col: number;
  row: number;
}

export interface MapEdge {
  from: string;
  to: string;
  runs: RunId[]; // empty for the edge to a rejected proposal
}

export interface RouteMap {
  nodes: MapNode[];
  edges: MapEdge[];
  maxD: number;
  cols: number;
  rows: number;
}

export interface MapInput {
  run: RunId;
  trace: Trace;
}

/**
 * True distances of every page the map can show: the decision pages (d), their candidates (dk, which include the
 * next page and both proposals), the page of the automatic last click (1) and the target (0).
 */
export function recordedDistances(traces: Trace[]): Record<number, number> {
  const dist: Record<number, number> = {};
  for (const t of traces) {
    for (const p of t.pts) {
      if (p.d !== undefined) dist[p.u] = p.d;
      p.dk?.forEach((d, i) => (dist[p.k[i]] = d));
    }
    if (t.ok) {
      dist[t.path[t.path.length - 1]] = 0;
      if (t.path.length > 1) dist[t.path[t.path.length - 2]] = 1;
    }
  }
  return dist;
}

/**
 * Builds the map of the selected runs on one task. dist[v] is the true distance of page v to the target.
 * Columns run from the farthest distance shown (at least the start's) down to the target (0).
 */
export function buildMap(inputs: MapInput[], dist: Record<number, number>): RouteMap {
  const nodes = new Map<string, MapNode>();
  const edges = new Map<string, MapEdge>();
  const add = (key: string, init: () => Omit<MapNode, 'col' | 'row'>): MapNode => {
    let n = nodes.get(key);
    if (!n) {
      n = { ...init(), col: 0, row: 0 };
      nodes.set(key, n);
    }
    return n;
  };
  const link = (from: string, to: string, run: RunId | null) => {
    const key = `${from}>${to}`;
    let e = edges.get(key);
    if (!e) edges.set(key, (e = { from, to, runs: [] }));
    if (run && !e.runs.includes(run)) e.runs.push(run);
  };

  // Visited pages and gap boxes first, so a page visited by one agent and rejected by another stays a visited page.
  const visited = new Set<number>();
  for (const { trace } of inputs) for (const s of shownSteps(trace)) if (s.kind === 'page') visited.add(trace.path[s.step]);

  for (const { run, trace } of inputs) {
    let prev: string | null = null;
    let prevD = dist[trace.path[0]];
    for (const s of shownSteps(trace)) {
      let key: string;
      if (s.kind === 'page') {
        const v = trace.path[s.step];
        key = `p${v}`;
        const n = add(key, () => ({ key, kind: 'page', page: v, d: dist[v], runs: [] }));
        if (!n.runs.includes(run)) n.runs.push(run);
        const p = trace.pts[s.step];
        if (p && p.nc !== undefined && p.dk && n.outside === undefined) {
          n.outside = p.nc - p.dk.filter((x) => x === dist[v] - 1).length;
        }
        prevD = dist[v];
      } else {
        key = `g${run}`;
        add(key, () => ({ key, kind: 'gap', page: null, d: prevD, runs: [run], gapClicks: s.clicks }));
      }
      if (prev) link(prev, key, run);
      prev = key;
    }
    // The proposal the agent did not take at each shown decision (none at an agreement).
    for (const s of shownSteps(trace)) {
      if (s.kind !== 'page') continue;
      const p = trace.pts[s.step];
      if (!p || p.a === -1) continue;
      const rejected = p.k[chosenIndex(p) === 0 ? p.a1 : 0];
      if (visited.has(rejected)) continue;
      const key = `p${rejected}`;
      add(key, () => ({ key, kind: 'rejected', page: rejected, d: dist[rejected], runs: [] }));
      link(`p${p.u}`, key, null);
    }
  }

  const all = [...nodes.values()];
  const starts = inputs.map((i) => dist[i.trace.path[0]]);
  const maxD = Math.max(...all.map((n) => n.d), ...starts, 1);
  const perCol = new Map<number, number>();
  const order: NodeKind[] = ['page', 'gap', 'rejected'];
  for (const kind of order) {
    for (const n of all.filter((x) => x.kind === kind)) {
      n.col = maxD - n.d;
      n.row = perCol.get(n.col) ?? 0;
      perCol.set(n.col, n.row + 1);
    }
  }
  return { nodes: all, edges: [...edges.values()], maxD, cols: maxD + 1, rows: Math.max(...perCol.values(), 1) };
}

/** Outcome shares of a set of games, per 100 tasks: shortest path, one click more, a longer win, a loss. */
export interface Outcome {
  shortest: number;
  plusOne: number;
  longer: number;
  lost: number;
}

/**
 * From recorded shares: optimal (won on a shortest path), within1 (won with at most one click more, cumulative,
 * so it includes optimal) and the win rate. Nothing is recomputed from games.
 */
export function outcome(optimal: number, within1: number, winRate: number): Outcome {
  return { shortest: 100 * optimal, plusOne: 100 * (within1 - optimal), longer: 100 * (winRate - within1), lost: 100 * (1 - winRate) };
}

export const OUTCOME_NAMES: Record<keyof Outcome, string> = {
  shortest: 'En kısa yolla',
  plusOne: '+1 tıkla',
  longer: 'Daha uzun galibiyet',
  lost: 'Kayıp',
};

/** Ordinal teal ramp for the wins (validated: one hue, monotone lightness) and the design's loss colour. */
export const OUTCOME_COLORS: Record<keyof Outcome, string> = {
  shortest: '#073f3a',
  plusOne: '#1d7a70',
  longer: '#6cbdb3',
  lost: '#ad4926',
};

export interface BarRow {
  id: string;
  name: string;
  note?: string;
  outcome: Outcome;
  spl: number;
  highlight: boolean;
}
