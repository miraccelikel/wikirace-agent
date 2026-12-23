import { describe, expect, it } from 'vitest';
import { StaticFiles } from '../src/lib/data/source';
import { wikipediaUrl } from '../src/lib/source';
import { diskFetcher } from './helpers';

describe('links to the original articles', () => {
  it('use underscores and escape the characters that would end the path', () => {
    expect(wikipediaUrl('Oyuncak Hikâyesi 4')).toBe('https://tr.wikipedia.org/wiki/Oyuncak_Hik%C3%A2yesi_4');
    expect(wikipediaUrl('C#')).toBe('https://tr.wikipedia.org/wiki/C%23');
    expect(wikipediaUrl('Kim?')).toBe('https://tr.wikipedia.org/wiki/Kim%3F');
  });
  it('lead back to the same title for every page', async () => {
    const titles = await new StaticFiles(diskFetcher).titles();
    const wrong = titles.filter((t) => {
      const url = new URL(wikipediaUrl(t));
      return url.search || url.hash || decodeURIComponent(url.pathname.slice('/wiki/'.length)).replaceAll('_', ' ') !== t;
    });
    expect(wrong).toEqual([]);
  });
});
