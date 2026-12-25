import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { partReader } from '../tools/split';
import type { Fetcher } from '../src/lib/data/gz';

export const DATA_DIR = fileURLToPath(new URL('../public/data/', import.meta.url));

/** Reads the exported data from disk, as the browser would fetch it. */
const part = partReader(DATA_DIR);
export const diskFetcher: Fetcher = async (path) => {
  const text = await part(path);
  return new Uint8Array(text === null ? await readFile(DATA_DIR + path) : Buffer.from(text));
};
