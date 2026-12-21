import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import type { Fetcher } from '../src/lib/data/gz';

export const DATA_DIR = fileURLToPath(new URL('../public/data/', import.meta.url));

/** Reads the exported data from disk, as the browser would fetch it. */
export const diskFetcher: Fetcher = async (path) => new Uint8Array(await readFile(DATA_DIR + path));
