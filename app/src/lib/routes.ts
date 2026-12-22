// Agent routes as listed on the end-of-game card.
import type { Route, Routes, RunId } from './data/types';
import { RUNS } from './names';

export interface RouteGroup {
  runs: RunId[]; // runs of one agent that took exactly the same route
  route: Route | null; // null: not recorded
}

/** Puts the runs (seeds) of one agent that took the same route on one row, in the order given. */
export function groupRoutes(routes: Routes, runs: RunId[]): RouteGroup[] {
  const out: RouteGroup[] = [];
  for (const run of runs) {
    const route = routes[run] ?? null;
    const same = out.find((g) => RUNS[g.runs[0]].family === RUNS[run].family && String(g.route?.[0]) === String(route?.[0]));
    if (same) same.runs.push(run);
    else out.push({ runs: [run], route });
  }
  return out;
}
