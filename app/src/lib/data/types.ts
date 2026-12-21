// Shapes of the exported data (see src/wikirace/export and src/wikirace/trace.py).

export type Group = '2' | '3' | '4' | '5+';

/** Where a task comes from: the selection set, or (later, from a live service) a free, unevaluated pair. */
export type TaskOrigin = 'selection' | 'free';

export interface Task {
  id: number;
  start: number;
  target: number;
  group: Group;
  origin: TaskOrigin;
}

/** [start, end, node]: a prose link; node -1 when it cannot be clicked (not a link of the game graph). */
export type LinkSpan = [number, number, number];

export interface Section {
  level: number;
  title: string;
  text: string;
  breaks: number[];
  links: LinkSpan[];
}

/** Kind of place a graph link not visible in the text was found in (index into OTHER_KINDS on the Python side). */
export type OtherKind = 0 | 1 | 2 | 3 | 4;

/** A row of the infobox: a group heading, or a label with its value (plain text, line breaks, link spans). */
export type InfoRow = { heading: string } | { label: string; text: string; breaks: number[]; links: LinkSpan[] };

/** The lead's infobox rebuilt from the raw template call of the dump (no images, labels from parameter names). */
export interface Infobox {
  template: string;
  header: string;
  rows: InfoRow[];
}

export interface Page {
  node: number;
  sections: Section[];
  other: [number, OtherKind][];
  infobox: Infobox | null;
}

export type Reason = 'reached' | 'budget' | 'dead_end' | 'no_options';

/** [path, reached, reason, clicks] of one run on one task; carries no distance. */
export type Route = [number[], boolean, Reason, number];

export type RunId = 'n4' | 'b' | 'ppo0' | 'ppo1' | 'ppo2' | 'bp' | 'c0' | 'c1' | 'c2' | 'g';

export type Routes = Partial<Record<RunId, Route>>;

export interface TracePoint {
  c: number; // clicks so far
  u: number; // page
  n: number; // unvisited links on the page
  k: number[]; // the ten candidates in ranker order
  r: (number | null)[]; // ranker scores
  b: (number | null)[]; // Bilge similarities
  a1: number; // index of Bilge's proposal among the candidates
  a: number; // -1 agreement, 0 ranker's proposal, 1 Bilge's proposal
  e: number | null; // estimated remaining distance of the ranker's proposal
  f: (number | null)[]; // the 12 raw features
  p: number | null; // recorded probability of Bilge's proposal (null when not recorded)
  d?: number; // true distance of the page (watch files only)
  dk?: number[]; // true distances of the candidates
  nc?: number; // unvisited links one click closer to the target
}

export interface Trace {
  path: number[];
  ok: boolean;
  why: Reason;
  clicks: number;
  pts: TracePoint[];
}

/** Shares over all games of an agent (all_games in the behaviour summaries); within1 includes optimal. */
export interface AllGames {
  optimal: number;
  within1: number;
  plus11: number;
  lost: number;
}

export interface SelectionAgent {
  games: number;
  won: number;
  win_rate: number;
  spl: number;
  all_games: AllGames;
}

export interface FinalPolicy {
  runs: number;
  spl: number;
  success: number;
  optimal: number;
  within1: number;
}

/** results/summary.json.gz: copied verbatim from the reports' summary files, with their paths and hashes. */
export interface Summary {
  selection: { set: 'selection'; tasks: number; families: Record<string, string>; agents: Record<string, SelectionAgent> };
  final_test: { set: 'final_test'; tasks: number; policies: { ranker: FinalPolicy; ppo: FinalPolicy } };
  sources: Record<string, { path: string; sha256: string }>;
  documents: { selection: string; final_test: string };
}
