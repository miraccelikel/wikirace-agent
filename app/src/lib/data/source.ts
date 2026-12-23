// The single data layer of the app. Screens ask GameData; today StaticFiles reads the exported files, later a
// live service can implement the same interface (trace() would then come from POST /play).
import { gunzip, readJson, type Fetcher } from './gz';
import { parseCsr, type Csr } from '../graph';
import type { Group, Infobox, InfoRow, Page, Route, RunId, Routes, Section, Summary, Task, Trace } from './types';

export interface GameData {
  /** Display titles of all nodes. */
  titles(): Promise<string[]>;
  /** Selection tasks for the play list (no distances). */
  tasks(): Promise<Task[]>;
  page(node: number): Promise<Page>;
  /** Routes of every exported run on a task (no distances). */
  routes(task: number): Promise<Routes>;
  /** Recorded shortest path length of a task; asked only once a game is over, or outside the Play screen. */
  startDistance(task: number): Promise<number>;
  /** Reverse graph (2.7 MB), only to show a shortest route on request once a game is over. */
  reverseGraph(): Promise<Csr>;
  /** A run's decision trace on a task, with true distances (Watch and Compare only). */
  trace(run: RunId, task: number): Promise<Trace>;
  /** Recorded result summaries of the selection set and the final test. */
  results(): Promise<Summary>;
}

interface PlayFile {
  set: string;
  tasks: [number, number, Group][];
}

interface ContentFile {
  first: number;
  pages: { s: [number, string, string, number[], [number, number, number][]][]; x: [number, number][] }[];
}

type InfoRecord = { t: string; h: string; r: ([string] | [string, string, number[], [number, number, number][]])[] } | null;

interface InfoboxFile {
  first: number;
  pages: InfoRecord[];
}

interface ShardFile<T> {
  first: number;
  tasks: T[];
}

export const PAGES_PER_SHARD = 32;
export const SHARD_TASKS = 32;

const pad = (k: number, width: number) => String(k).padStart(width, '0');

export class StaticFiles implements GameData {
  private cache = new Map<string, Promise<unknown>>();

  constructor(private readonly fetcher: Fetcher) {}

  private json<T>(path: string): Promise<T> {
    let p = this.cache.get(path);
    if (!p) {
      p = readJson<T>(this.fetcher, path);
      p.catch(() => this.cache.delete(path));
      this.cache.set(path, p);
    }
    return p as Promise<T>;
  }

  titles(): Promise<string[]> {
    return this.json<string[]>('graph/titles.json.gz');
  }

  async tasks(): Promise<Task[]> {
    const f = await this.json<PlayFile>('tasks/play.json.gz');
    return f.tasks.map(([start, target, group], id) => ({ id, start, target, group, origin: 'selection' }));
  }

  async page(node: number): Promise<Page> {
    const shard = Math.floor(node / PAGES_PER_SHARD);
    const [f, b] = await Promise.all([
      this.json<ContentFile>(`content/p${pad(shard, 4)}.json.gz`),
      this.json<InfoboxFile>(`infobox/b${pad(shard, 4)}.json.gz`),
    ]);
    const rec = f.pages[node - f.first];
    if (!rec) throw new Error(`page ${node} missing from its shard`);
    const sections: Section[] = rec.s.map(([level, title, text, breaks, links]) => ({ level, title, text, breaks, links }));
    return { node, sections, other: rec.x as Page['other'], infobox: infoboxOf(b.pages[node - b.first] ?? null) };
  }

  async routes(task: number): Promise<Routes> {
    const shard = Math.floor(task / SHARD_TASKS);
    const f = await this.json<ShardFile<Record<string, Route>>>(`routes/r${pad(shard, 3)}.json.gz`);
    const r = f.tasks[task - f.first];
    if (!r) throw new Error(`task ${task} missing from its shard`);
    return r as Routes;
  }

  async startDistance(task: number): Promise<number> {
    const d = (await this.json<{ d0: number[] }>('watch/tasks.json.gz')).d0[task];
    if (d === undefined) throw new Error(`no recorded distance for task ${task}`);
    return d;
  }

  private reverse?: Promise<Csr>;

  reverseGraph(): Promise<Csr> {
    if (!this.reverse) {
      this.reverse = this.fetcher('graph/reverse.bin.gz').then(async (b) => parseCsr(await gunzip(b)));
      this.reverse.catch(() => (this.reverse = undefined));
    }
    return this.reverse;
  }

  async trace(run: RunId, task: number): Promise<Trace> {
    const shard = Math.floor(task / SHARD_TASKS);
    const f = await this.json<ShardFile<Trace>>(`watch/${run}/t${pad(shard, 3)}.json.gz`);
    const t = f.tasks[task - f.first];
    if (!t) throw new Error(`task ${task} missing from the shard of ${run}`);
    return t;
  }

  results(): Promise<Summary> {
    return this.json<Summary>('results/summary.json.gz');
  }
}

/** All graph out-links of a page: clickable prose links and the links listed apart. */
export function pageLinks(page: Page): Set<number> {
  const out = new Set<number>();
  for (const s of page.sections) for (const [, , v] of s.links) if (v >= 0) out.add(v);
  for (const [v] of page.other) out.add(v);
  return out;
}

function infoboxOf(rec: InfoRecord): Infobox | null {
  if (!rec) return null;
  const rows: InfoRow[] = rec.r.map((r) =>
    r.length === 1 ? { heading: r[0] } : { label: r[0], text: r[1], breaks: r[2], links: r[3] });
  return { template: rec.t, header: rec.h, rows };
}
