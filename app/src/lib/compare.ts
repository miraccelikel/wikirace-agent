// The Compare screen: the single-task map (columns by true distance to the target) and the result rows.
// Pure functions; the distances are the ones recorded in the traces (d and dk), so no graph is needed.
import type { Routes, RunId, Trace } from './data/types';
import { failureOf } from './failure';
import { chosenIndex } from './watch';

/** Map colours of the (at most three) selected agents; app.css holds a set for each theme, validated all-pairs for
 * colour-vision deficiency. */
export const SLOT_COLORS = ['var(--agent-1)', 'var(--agent-2)', 'var(--agent-3)'] as const;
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

/** The keep step (where the agent got stuck) stays visible even when it falls into the gap. */
export function shownSteps(t: Trace, keep: number | null = null): Shown[] {
  const n = t.path.length - 1;
  if (n <= LONG) return t.path.map((_, step) => ({ kind: 'page', step }));
  const out: Shown[] = [];
  for (let s = 0; s <= HEAD; s++) out.push({ kind: 'page', step: s });
  const between = keep !== null && keep > HEAD && keep < n - TAIL ? [keep] : [];
  let last = HEAD;
  for (const s of [...between, n - TAIL]) {
    if (s - last > 1) out.push({ kind: 'gap', clicks: s - last });
    if (s !== n - TAIL) out.push({ kind: 'page', step: s });
    last = s;
  }
  for (let s = n - TAIL; s <= n; s++) out.push({ kind: 'page', step: s });
  return out;
}

/** A line on the map: an agent's route or a shortest route. */
export type LineId = RunId | 'best';

/** The first of the given runs that reached the target in d0 clicks: its recorded route is a shortest one. */
export function optimalRoute(routes: Routes, d0: number, order: RunId[]): { run: RunId; path: number[] } | null {
  const run = order.find((r) => routes[r]?.[1] && routes[r][3] === d0);
  return run ? { run, path: routes[run]![0] } : null;
}

/** A shortest route as an input of the map, and the distances of its pages. */
export function bestInput(path: number[]): { input: MapInput; dist: Record<number, number> } {
  const clicks = path.length - 1;
  return {
    input: { run: 'best', trace: { path, ok: true, why: 'reached', clicks, pts: [] } },
    dist: Object.fromEntries(path.map((v, i) => [v, clicks - i])),
  };
}

export type NodeKind = 'page' | 'rejected' | 'gap';

export interface MapNode {
  key: string;
  kind: NodeKind;
  page: number | null; // graph node; null for a gap box
  d: number; // true distance to the target (the column)
  runs: LineId[]; // agents that visited the page (or whose route the gap box belongs to)
  steps: Partial<Record<LineId, number>>; // the click each agent arrived with (the first hidden one for a gap box)
  gapClicks?: number;
  stuck?: LineId[]; // lost agents that never got closer than here
  ended?: LineId[]; // lost agents whose game ended here
  outside?: number; // closer links on the page that were not among the ten candidates
  col: number;
  row: number;
}

export interface MapEdge {
  from: string;
  to: string;
  runs: LineId[]; // empty for the edge to a rejected proposal
}

export interface RouteMap {
  nodes: MapNode[];
  edges: MapEdge[];
  maxD: number;
  cols: number;
  rows: number;
  stops: Partial<Record<LineId, string[]>>; // the box an agent is on after each click, hidden clicks included
}

export interface MapInput {
  run: LineId;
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
 * The proposals the agents did not take are left out when rejected is false.
 */
export function buildMap(inputs: MapInput[], dist: Record<number, number>, rejected = true): RouteMap {
  const stops: Partial<Record<LineId, string[]>> = {};
  const nodes = new Map<string, MapNode>();
  const edges = new Map<string, MapEdge>();
  const add = (key: string, init: () => Omit<MapNode, 'col' | 'row' | 'steps'>): MapNode => {
    let n = nodes.get(key);
    if (!n) {
      n = { ...init(), steps: {}, col: 0, row: 0 };
      nodes.set(key, n);
    }
    return n;
  };
  const link = (from: string, to: string, run: LineId | null) => {
    const key = `${from}>${to}`;
    let e = edges.get(key);
    if (!e) edges.set(key, (e = { from, to, runs: [] }));
    if (run && !e.runs.includes(run)) e.runs.push(run);
  };

  // Visited pages and gap boxes first, so a page visited by one agent and rejected by another stays a visited page.
  const visited = new Set<number>();
  const routeKeys = new Map<LineId, string[]>();
  const shown = new Map(inputs.map((i) => [i.run, shownSteps(i.trace, failureOf(i.trace)?.step)]));
  for (const { run, trace } of inputs) for (const s of shown.get(run)!) if (s.kind === 'page') visited.add(trace.path[s.step]);

  for (const { run, trace } of inputs) {
    let prev: string | null = null;
    let prevD = dist[trace.path[0]];
    let gaps = 0;
    const at: string[] = (stops[run] = []);
    const stuck = failureOf(trace)?.step;
    for (const s of shown.get(run)!) {
      let key: string;
      if (s.kind === 'page') {
        const v = trace.path[s.step];
        key = `p${v}`;
        const n = add(key, () => ({ key, kind: 'page', page: v, d: dist[v], runs: [] }));
        if (!n.runs.includes(run)) n.runs.push(run);
        n.steps[run] = s.step;
        at.push(key);
        const p = trace.pts[s.step];
        if (p && p.nc !== undefined && p.dk && n.outside === undefined) {
          n.outside = p.nc - p.dk.filter((x) => x === dist[v] - 1).length;
        }
        if (s.step === stuck) (n.stuck ??= []).push(run);
        if (!trace.ok && s.step === trace.path.length - 1) (n.ended ??= []).push(run);
        prevD = dist[v];
      } else {
        key = `g${run}${gaps++ || ''}`;
        const n = add(key, () => ({ key, kind: 'gap', page: null, d: prevD, runs: [run], gapClicks: s.clicks }));
        n.steps[run] = at.length;
        for (let k = 1; k < s.clicks; k++) at.push(key);
      }
      if (prev) link(prev, key, run);
      routeKeys.set(run, [...(routeKeys.get(run) ?? []), key]);
      prev = key;
    }
    if (!rejected) continue;
    // The proposal the agent did not take at each shown decision (none at an agreement).
    for (const s of shown.get(run)!) {
      if (s.kind !== 'page') continue;
      const p = trace.pts[s.step];
      if (!p || p.a === -1) continue;
      const other = p.k[chosenIndex(p) === 0 ? p.a1 : 0];
      if (visited.has(other)) continue;
      const key = `p${other}`;
      add(key, () => ({ key, kind: 'rejected', page: other, d: dist[other], runs: [] }));
      link(`p${p.u}`, key, null);
    }
  }

  const all = [...nodes.values()];
  const starts = inputs.map((i) => dist[i.trace.path[0]]);
  const maxD = Math.max(...all.map((n) => n.d), ...starts, 1);
  for (const n of all) n.col = maxD - n.d;
  // Winning and shorter routes take their rows first, so they run straight along the top.
  const byResult = [...inputs].sort((a, b) => Number(b.trace.ok) - Number(a.trace.ok) || a.trace.clicks - b.trace.clicks);
  const rows = assignRows(nodes, byResult.map((i) => routeKeys.get(i.run)!), [...edges.values()]);
  return { nodes: all, edges: [...edges.values()], maxD, cols: maxD + 1, rows, stops };
}

/**
 * Rows of the map: a route keeps its row while it moves to another distance and goes down a row when it stays at the
 * same one; proposals not taken land next to the page they were offered on. Returns the number of rows.
 */
function assignRows(nodes: Map<string, MapNode>, routes: string[][], edges: MapEdge[]): number {
  const taken = new Set<string>();
  const placed = new Set<string>();
  const place = (key: string, prev: MapNode | null) => {
    if (placed.has(key)) return;
    const n = nodes.get(key)!;
    const free = (r: number) => r >= 0 && !taken.has(`${n.col}:${r}`);
    let row = prev ? prev.row : 0;
    if (!prev || prev.col === n.col) {
      while (!free(row)) row++;
    } else {
      const from = row;
      for (let k = 1; !free(row); k++) row = from + (k % 2 ? (k + 1) / 2 : -k / 2);
    }
    n.row = row;
    taken.add(`${n.col}:${row}`);
    placed.add(key);
  };
  for (const keys of routes) keys.forEach((key, i) => place(key, i ? nodes.get(keys[i - 1])! : null));
  for (const e of edges) if (e.runs.length === 0) place(e.to, nodes.get(e.from)!);
  const used = [...new Set([...nodes.values()].map((n) => n.row))].sort((a, b) => a - b);
  for (const n of nodes.values()) n.row = used.indexOf(n.row);
  return Math.max(used.length, 1);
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

/** One-hue ordinal ramp for the wins and the loss colour, each with the text colour written on it (app.css). */
export const OUTCOME_COLORS: Record<keyof Outcome, string> = {
  shortest: 'var(--win-1)',
  plusOne: 'var(--win-2)',
  longer: 'var(--win-3)',
  lost: 'var(--lost)',
};
export const OUTCOME_INKS: Record<keyof Outcome, string> = {
  shortest: 'var(--win-1-ink)',
  plusOne: 'var(--win-2-ink)',
  longer: 'var(--win-3-ink)',
  lost: 'var(--lost-ink)',
};

export interface BarRow {
  id: string;
  name: string;
  note?: string;
  outcome: Outcome;
  spl: number;
}
