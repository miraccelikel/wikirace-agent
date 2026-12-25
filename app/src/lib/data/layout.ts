// Where the data of a page or of a recorded game is found. The repository keeps them in shards of 32 (few files, small
// repository); tools/split.ts cuts these into the small files below, so that a visitor downloads only what is shown.
import type { RunId } from './types';

/** Pages and tasks in one file of the repository. */
export const PAGES_PER_SHARD = 32;
export const SHARD_TASKS = 32;
/** Pages and tasks in one file of the site. */
export const PAGES_PER_FILE = 2;
export const TASKS_PER_FILE = 4;

const file = (k: number) => String(k).padStart(5, '0');

export const pageFile = (node: number): string => `pages/${file(Math.floor(node / PAGES_PER_FILE))}.json.gz`;
export const gameFile = (run: RunId | string, task: number): string => `games/${run}/${file(Math.floor(task / TASKS_PER_FILE))}.json.gz`;
