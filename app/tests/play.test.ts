import { gunzip } from '../src/lib/data/gz';
import { describe, expect, it } from 'vitest';
import { firstSentence, isEmptySection, leadGoesOn, paragraphs } from '../src/lib/article';
import { pageLinks, StaticFiles } from '../src/lib/data/source';
import type { Page } from '../src/lib/data/types';
import { BUDGET, PlayerGame } from '../src/lib/game';
import { FAMILY_NAMES, REASON_NAMES, runName, RUNS } from '../src/lib/names';
import { parseHash } from '../src/lib/router.svelte';
import { pageFile } from '../src/lib/data/layout';
import { diskFetcher } from './helpers';

describe('paragraphs', () => {
  it('splits at breaks and keeps link spans', () => {
    const text = 'Ankara başkenttir. İzmir kıyıdadır.';
    const out = paragraphs(text, [19], [[0, 6, 5], [19, 24, -1]]);
    expect(out).toEqual([
      [{ text: 'Ankara', node: 5 }, { text: ' başkenttir. ' }],
      [{ text: 'İzmir', node: -1 }, { text: ' kıyıdadır.' }],
    ]);
  });
  it('skips overlapping links and empty paragraphs', () => {
    expect(paragraphs('abcdef', [0, 6], [[0, 4, 1], [2, 5, 2]])).toEqual([[{ text: 'abcd', node: 1 }, { text: 'ef' }]]);
    expect(paragraphs('  ', [], [])).toEqual([]);
  });
  it('tells a heading left without content from one that only holds subsections', () => {
    const sec = (level: number, text = '') => ({ level, title: 'x', text, breaks: [], links: [] });
    const s = [sec(0), sec(2), sec(3, 'metin'), sec(2), sec(2, 'metin'), sec(2)];
    expect(s.map((_, i) => isEmptySection(s, i))).toEqual([false, false, false, true, false, true]);
  });
  it('finds the first sentence of the lead', () => {
    const page: Page = { node: 0, other: [], infobox: null, sections: [{ level: 0, title: '', text: 'Bir köpek ırkıdır. İskoçya kökenli.', breaks: [], links: [] }] };
    expect(firstSentence(page)).toBe('Bir köpek ırkıdır.');
  });
  const lead = (text: string, breaks: number[] = []): Page => ({ node: 0, other: [], infobox: null, sections: [{ level: 0, title: '', text, breaks, links: [] }] });
  it.each([
    ['Walter Bruce Willis (d. 19 Mart 1955), Amerikalı oyuncu. Emmy ödüllüdür.', 'Walter Bruce Willis (d. 19 Mart 1955), Amerikalı oyuncu.'],
    ['Harry S. Truman, ABD başkanıdır. 1884 doğumludur.', 'Harry S. Truman, ABD başkanıdır.'],
    ['58. Türkiye Hükûmeti, II. Abdullah döneminde kuruldu. Kısa sürdü.', '58. Türkiye Hükûmeti, II. Abdullah döneminde kuruldu.'],
    ['Yetenekli Bay Ripley (özgün adı: The Talented Mr. Ripley. Film), Dr. No gibi bir filmdir. ABD yapımı.', 'Yetenekli Bay Ripley (özgün adı: The Talented Mr. Ripley. Film), Dr. No gibi bir filmdir.'],
    ['Süper Lig sezonudur. 8 Ağustos 2003 günü başladı.', 'Süper Lig sezonudur.'],
    ['Yahoo! Inc., bir web sitesidir. ABD merkezlidir.', 'Yahoo! Inc., bir web sitesidir.'],
    ['Süfyan Amrabat (; d. 1996), futbolcudur.', 'Süfyan Amrabat (d. 1996), futbolcudur.'],
  ])('does not end the sentence at an abbreviation, an ordinal or inside a parenthesis: %s', (text, sentence) => {
    expect(firstSentence(lead(text))).toBe(sentence);
  });
  it('skips the lines of a template left in the text and says whether the lead goes on', () => {
    const text = '{{Bilgi kutusu |üst = Ad }}Ad, bir kavramdır.';
    expect(firstSentence(lead(text, [14, 25, 27]))).toBe('Ad, bir kavramdır.');
    expect(leadGoesOn(lead('Ad, bir kavramdır.'))).toBe(false);
    expect(leadGoesOn(lead('Ad, bir kavramdır. İkinci cümle.'))).toBe(true);
    expect(leadGoesOn(lead('Ad, bir kavramdır.İkinci paragraf.', [18]))).toBe(true);
  });
});

describe('player game rules', () => {
  it('wins on the target, forbids revisits and ends at dead ends and the budget', () => {
    const g = new PlayerGame(0, 9);
    g.click(1);
    expect(g.canClick(0)).toBe(false);
    expect(() => g.click(0)).toThrow();
    g.opened(new Set([0, 1]));
    expect(g.status).toBe('dead_end');
    const w = new PlayerGame(0, 9);
    w.click(9);
    expect(w.status).toBe('reached');
    const b = new PlayerGame(0, 100000);
    for (let i = 1; i <= BUDGET; i++) b.click(i);
    expect(b.status).toBe('budget');
    expect(b.clicks).toBe(BUDGET);
  });
});

describe('routes and names', () => {
  it('parses hashes', () => {
    expect(parseHash('#/izle/1522?run=ppo1')).toMatchObject({ screen: 'izle', task: 1522 });
    expect(parseHash('#/izle/1522?run=ppo1').params.get('run')).toBe('ppo1');
    expect(parseHash('#/sonuclar')).toMatchObject({ screen: 'sonuclar', task: null });
    expect(parseHash('')).toMatchObject({ screen: 'oyna', task: null });
  });
  it('never shows code names', () => {
    const shown = [...Object.values(FAMILY_NAMES), ...Object.values(REASON_NAMES), ...Object.keys(RUNS).map((r) => runName(r as never))];
    for (const s of shown) expect(s).not.toMatch(/\b(n4|N4|a0|a1|ppo_v1|[ABCDG]|B′|R0|H1)\b/);
  });
});

describe('static data layer on the exported files', () => {
  const data = new StaticFiles(diskFetcher);

  it('lists the 3,200 selection tasks without distances', async () => {
    const tasks = await data.tasks();
    expect(tasks).toHaveLength(3200);
    expect(new Set(tasks.map((t) => t.group))).toEqual(new Set(['2', '3', '4', '5+']));
    expect(tasks.every((t) => t.origin === 'selection')).toBe(true);
  });

  it('keeps every distance out of the files the play screen loads', async () => {
    const files = ['tasks/play.json.gz', 'graph/titles.json.gz', 'routes/r047.json.gz', pageFile(0), pageFile(27296)];
    for (const f of files) {
      const text = new TextDecoder().decode(await gunzip(await diskFetcher(f)));
      expect(text, f).not.toMatch(/"(d|dk|d0|nc)":/);
    }
  });

  it('gives task 1522 with the recorded routes', async () => {
    const [titles, tasks] = await Promise.all([data.titles(), data.tasks()]);
    const t = tasks[1522];
    expect([titles[t.start], titles[t.target], t.group]).toEqual(['Aile (dizi)', 'Golden Retriever', '4']);
    const routes = await data.routes(1522);
    expect(routes.ppo1![0].map((v) => titles[v])).toEqual(['Aile (dizi)', 'Türkiye', 'Anadolu çoban köpeği', 'Köpek', 'Golden Retriever']);
    expect(routes.n4!.slice(1)).toEqual([false, 'budget', 100]);
    expect(titles[routes.n4![0][2]]).toBe('Birleşik Krallık');
  });

  it('describes every target with a whole sentence', async () => {
    const targets = new Set((await data.tasks()).map((t) => t.target));
    expect(targets.size).toBe(800);
    for (const v of targets) {
      const s = firstSentence(await data.page(v));
      expect(s.length, s).toBeGreaterThan(25);
      expect(s, s).not.toMatch(/(^|[\s(;])(\p{L}|Mr|Dr|Jr)\.$|^\{\{/u);
      if (!s.endsWith('…')) expect(s.split('(').length, s).toBeLessThanOrEqual(s.split(')').length);
    }
  });

  it('opens pages whose links are exactly the graph links', async () => {
    const titles = await data.titles();
    const start = await data.page(27284);
    expect(titles[start.node]).toBe('Aile (dizi)');
    expect(pageLinks(start).has(30)).toBe(true); // Türkiye
    expect(pageLinks(start).size).toBe(43); // the recorded number of links on the first decision
  });

  it('reads the infobox of a page, with links only to graph links of the page', async () => {
    const page = await data.page(27284); // Aile (dizi)
    const box = page.infobox!;
    expect(box.template).toBe('Televizyon bilgi kutusu');
    const rows = new Map(box.rows.flatMap((r) => ('label' in r ? [[r.label, r]] as const : [])));
    expect(rows.get('İlk yayın')?.text).toBe('7 Mart 2023');
    expect(rows.get('Kanal')?.text).toBe('Show TV');
    const links = pageLinks(page);
    for (const r of rows.values()) for (const [, , v] of r.links) if (v >= 0) expect(links.has(v)).toBe(true);
    expect((await data.page(30)).infobox?.template).toBe('Ülke bilgi kutusu'); // Türkiye
  });
});
