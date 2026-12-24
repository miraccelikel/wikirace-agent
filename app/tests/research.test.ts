import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import * as R from '../src/lib/research';
import { StaticFiles } from '../src/lib/data/source';
import { parseHash } from '../src/lib/router.svelte';
import { diskFetcher } from './helpers';

const repo = (file: string) => fileURLToPath(new URL(`../../${file}`, import.meta.url));
const flat = (s: string) => s.replace(/\s+/g, ' ').replaceAll('’', "'");
/** Numbers with at least two digits; single digits are ordinary words of the text. */
const numbers = (s: string) => (s.match(/\d[\d.,]*\d/g) ?? []);

describe('the research screen', () => {
  it('quotes its sources word for word', () => {
    for (const { file, quotes } of R.SOURCES) {
      const text = flat(readFileSync(repo(file), 'utf8'));
      for (const q of quotes) expect(text.includes(flat(q)), `${file}: ${q}`).toBe(true);
    }
  });
  it('shows no number that is missing from the quoted passages', () => {
    const known = new Set(R.SOURCES.flatMap((s) => s.quotes.flatMap(numbers)));
    const { HERO, KEY_FIGURES, TEXT, QUESTIONS, GRAPH_STEPS, DECISION_STEPS, METHODS, FINAL_TABLE, LIMITS } = R;
    const effects = R.EFFECTS.map((e) => [e.set, e.text, e.range]);
    const shown = numbers(JSON.stringify([HERO, KEY_FIGURES, TEXT, QUESTIONS, GRAPH_STEPS, DECISION_STEPS, METHODS, FINAL_TABLE, LIMITS, effects]));
    expect(shown.length).toBeGreaterThan(30);
    expect(shown.filter((x) => !known.has(x))).toEqual([]);
  });
  it('draws the intervals it prints', () => {
    const parse = (s: string) => numbers(s.replaceAll('−', '-')).map((x) => Number(x.replace(',', '.')));
    for (const e of R.EFFECTS) {
      expect(Math.abs(e.value)).toBe(parse(e.text)[0]);
      expect([Math.abs(e.low), Math.abs(e.high)]).toEqual(parse(e.range));
      expect(e.low < 0).toBe(e.range.startsWith('[−'));
    }
  });
  it('agrees with the summary file of the results screen', async () => {
    const { ranker, ppo } = (await new StaticFiles(diskFetcher).results()).final_test.policies;
    const pct = (x: number) => `%${(100 * x).toFixed(2).replace('.', ',')}`;
    expect(R.FINAL_TABLE[0]).toMatchObject({ ranker: pct(ranker.success), ppo: pct(ppo.success) });
  });
  it('links only to reports that exist', () => {
    const files = R.REPORTS.flatMap((g) => g.items.flatMap((i) => [i.file, ...(i.english ? [i.english] : [])]));
    expect(files.filter((f) => !existsSync(repo(f)))).toEqual([]);
  });
  it('has an address, also for one section', () => {
    expect(parseHash('#/arastirma').screen).toBe('arastirma');
    expect(parseHash('#/arastirma?bolum=rl').params.get('bolum')).toBe('rl');
  });
});
