// Cuts the data shards of the repository into the small files the app downloads (src/lib/data/layout.ts). The build
// writes all of them to dist/; the development server and the tests make a file when it is asked for.
import { existsSync } from 'node:fs';
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { gunzipSync, gzip } from 'node:zlib';
import type { Plugin } from 'vite';
import { gameFile, pageFile, PAGES_PER_FILE, PAGES_PER_SHARD, SHARD_TASKS, TASKS_PER_FILE } from '../src/lib/data/layout.ts';

const zip = promisify(gzip);
const pad = (k: number, width: number) => String(k).padStart(width, '0');
const read = async <T>(path: string): Promise<T> => JSON.parse(gunzipSync(await readFile(path)).toString('utf8')) as T;

/** The files made of one shard: name and JSON text. */
type Part = [string, string];

async function pageParts(dir: string, shard: number): Promise<Part[]> {
  const [text, info] = await Promise.all([
    read<{ first: number; pages: unknown[] }>(join(dir, 'content', `p${pad(shard, 4)}.json.gz`)),
    read<{ first: number; pages: unknown[] }>(join(dir, 'infobox', `b${pad(shard, 4)}.json.gz`)),
  ]);
  if (text.first !== info.first || text.pages.length !== info.pages.length) throw new Error(`page shard ${shard}: text and infoboxes differ`);
  const out: Part[] = [];
  for (let i = 0; i < text.pages.length; i += PAGES_PER_FILE) {
    const pages = text.pages.slice(i, i + PAGES_PER_FILE).map((p, k) => [p, info.pages[i + k]]);
    out.push([pageFile(text.first + i), JSON.stringify({ first: text.first + i, pages })]);
  }
  return out;
}

async function gameParts(dir: string, run: string, shard: number): Promise<Part[]> {
  const games = await read<{ first: number; tasks: unknown[] }>(join(dir, 'watch', run, `t${pad(shard, 3)}.json.gz`));
  const out: Part[] = [];
  for (let i = 0; i < games.tasks.length; i += TASKS_PER_FILE) {
    out.push([gameFile(run, games.first + i), JSON.stringify({ first: games.first + i, tasks: games.tasks.slice(i, i + TASKS_PER_FILE) })]);
  }
  return out;
}

/** Makes single files on request; null for a path that is not one of the cut files. */
export function partReader(dir: string): (path: string) => Promise<string | null> {
  const shards = new Map<string, Promise<Map<string, string>>>();
  const from = (key: string, parts: () => Promise<Part[]>) => {
    let p = shards.get(key);
    if (!p) {
      p = parts().then((x) => new Map(x));
      p.catch(() => shards.delete(key));
      shards.set(key, p);
      if (shards.size > 64) shards.delete(shards.keys().next().value!);
    }
    return p;
  };
  const missing = (e: NodeJS.ErrnoException) => {
    if (e.code === 'ENOENT') return null;
    throw e;
  };
  return async (path) => {
    const page = /^pages\/(\d+)\.json\.gz$/.exec(path);
    const game = /^games\/(\w+)\/(\d+)\.json\.gz$/.exec(path);
    if (page) {
      const shard = Math.floor((Number(page[1]) * PAGES_PER_FILE) / PAGES_PER_SHARD);
      return (await from(`p${shard}`, () => pageParts(dir, shard)).catch(missing))?.get(path) ?? null;
    }
    if (game) {
      const shard = Math.floor((Number(game[2]) * TASKS_PER_FILE) / SHARD_TASKS);
      return (await from(`${game[1]}${shard}`, () => gameParts(dir, game[1], shard)).catch(missing))?.get(path) ?? null;
    }
    return null;
  };
}

/** Writes every cut file under out and removes the shards that were copied there. */
export async function splitAll(dir: string, out: string): Promise<number> {
  const runs = (await readdir(join(dir, 'watch'), { withFileTypes: true })).filter((e) => e.isDirectory()).map((e) => e.name);
  const jobs = (await readdir(join(dir, 'content'))).map((_, k) => () => pageParts(dir, k));
  for (const run of runs) jobs.push(...(await readdir(join(dir, 'watch', run))).map((_, k) => () => gameParts(dir, run, k)));
  for (const d of ['pages', ...runs.map((r) => `games/${r}`)]) await mkdir(join(out, d), { recursive: true });
  let files = 0;
  const work = async () => {
    for (let job = jobs.pop(); job; job = jobs.pop()) {
      for (const [name, text] of await job()) {
        await writeFile(join(out, name), await zip(text, { level: 9 }));
        files += 1;
      }
    }
  };
  await Promise.all(Array.from({ length: 4 }, work));
  for (const d of ['content', 'infobox', ...runs.map((r) => `watch/${r}`)]) await rm(join(out, d), { recursive: true, force: true });
  return files;
}

export function splitData(): Plugin {
  let [dir, out, build] = ['', '', false];
  return {
    name: 'split-data',
    configResolved(c) {
      dir = join(c.publicDir, 'data');
      out = join(c.root, c.build.outDir, 'data');
      build = c.command === 'build';
    },
    configureServer(server) {
      const part = partReader(dir);
      server.middlewares.use((req, res, next) => {
        const path = /\/data\/((?:pages|games)\/[^?]+)/.exec(req.url ?? '')?.[1];
        if (!path) return next();
        part(path).then((text) => {
          if (text === null) return next();
          res.setHeader('Content-Type', 'application/json');
          res.end(text);
        }).catch(next);
      });
    },
    async closeBundle() {
      if (build && existsSync(out)) console.log(`${await splitAll(dir, out)} data files written`);
    },
  };
}
