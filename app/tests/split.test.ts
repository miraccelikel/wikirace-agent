import { cp, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { gzipSync } from 'node:zlib';
import { partReader, splitAll } from '../tools/split';
import { Clock } from '../src/lib/clock';
import { gunzip, readJson } from '../src/lib/data/gz';
import { gameFile, pageFile } from '../src/lib/data/layout';
import { StaticFiles } from '../src/lib/data/source';
import { DATA_DIR, diskFetcher } from './helpers';

const pages = (k: number) => readJson<{ first: number; pages: unknown[] }>(diskFetcher, `content/p${String(k).padStart(4, '0')}.json.gz`);

describe('the small files of the site', () => {
  it('hold every page of a shard with its infobox, unchanged', async () => {
    const [text, info] = await Promise.all([pages(911), readJson<{ pages: unknown[] }>(diskFetcher, 'infobox/b0911.json.gz')]);
    for (let i = 0; i < text.pages.length; i++) {
      const f = await readJson<{ first: number; pages: unknown[][] }>(diskFetcher, pageFile(text.first + i));
      expect(f.pages[text.first + i - f.first]).toEqual([text.pages[i], info.pages[i]]);
    }
  });
  it('hold every recorded game of a shard, unchanged', async () => {
    const all = await readJson<{ first: number; tasks: unknown[] }>(diskFetcher, 'watch/ppo1/t047.json.gz');
    for (let i = 0; i < all.tasks.length; i++) {
      const f = await readJson<{ first: number; tasks: unknown[] }>(diskFetcher, gameFile('ppo1', all.first + i));
      expect(f.tasks[all.first + i - f.first]).toEqual(all.tasks[i]);
    }
  });
  it('are not made up for a page or a run that does not exist', async () => {
    const part = partReader(DATA_DIR);
    for (const path of [pageFile(29180), pageFile(40000), gameFile('nobody', 0)]) expect(await part(path), path).toBeNull();
    expect(await part('graph/titles.json.gz')).toBeNull();
  });
  it('are written by the build in place of the shards', async () => {
    const out = await mkdtemp(join(tmpdir(), 'wikirace-'));
    const src = join(out, 'src');
    const zip = (first: number, key: string, n: number) => gzipSync(JSON.stringify({ first, [key]: Array.from({ length: n }, (_, i) => first + i) }));
    for (const d of ['content', 'infobox', 'watch/n4']) await mkdir(join(src, d), { recursive: true });
    await writeFile(join(src, 'content/p0000.json.gz'), zip(0, 'pages', 5));
    await writeFile(join(src, 'infobox/b0000.json.gz'), zip(0, 'pages', 5));
    await writeFile(join(src, 'watch/n4/t000.json.gz'), zip(0, 'tasks', 5));
    await cp(src, join(out, 'data'), { recursive: true });
    expect(await splitAll(src, join(out, 'data'))).toBe(3 + 2);
    expect((await readdir(join(out, 'data'))).sort()).toEqual(['games', 'pages', 'watch']);
    expect(await readdir(join(out, 'data/watch'))).toEqual([]);
    const last = JSON.parse(new TextDecoder().decode(await gunzip(new Uint8Array(await readFile(join(out, 'data', pageFile(4)))))));
    expect(last).toEqual({ first: 4, pages: [[4, 4]] });
    await rm(out, { recursive: true });
  });
});

describe('the recorded shortest routes', () => {
  it('lead from start to target in the recorded number of clicks, over links of the graph', async () => {
    const data = new StaticFiles(diskFetcher);
    const [tasks, rev] = await Promise.all([data.tasks(), data.reverseGraph()]);
    for (const t of tasks) {
      const path = await data.shortest(t.id);
      expect([path[0], path.at(-1), path.length - 1]).toEqual([t.start, t.target, await data.startDistance(t.id)]);
      for (let i = 1; i < path.length; i++) {
        const linked = rev.indices.subarray(rev.indptr[path[i]], rev.indptr[path[i] + 1]).includes(path[i - 1]);
        if (!linked) throw new Error(`task ${t.id}: no link ${path[i - 1]} -> ${path[i]}`);
      }
    }
  });
});

describe('the clock of the game', () => {
  it('does not count while a page is loading', () => {
    let now = 0;
    const clock = new Clock(() => now);
    now = 5000; // the first page is loading
    expect(clock.seconds).toBe(0);
    clock.run();
    now += 3400;
    expect(clock.seconds).toBe(3);
    clock.pause();
    now += 9000; // the next page is loading
    expect(clock.seconds).toBe(3);
    clock.run();
    clock.run();
    now += 700;
    expect(clock.seconds).toBe(4);
    clock.reset();
    expect(clock.seconds).toBe(0);
  });
});
