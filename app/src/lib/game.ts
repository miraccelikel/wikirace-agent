// The player's game under the agents' rules: 100 clicks, no return to a visited page, a page without unvisited
// links ends the game. Nothing here knows any distance.

export const BUDGET = 100;

export type Status = 'playing' | 'reached' | 'budget' | 'dead_end' | 'ended';

export class PlayerGame {
  readonly path: number[];
  readonly visited: Set<number>;
  status: Status = 'playing';

  constructor(readonly start: number, readonly target: number) {
    if (start === target) throw new Error('start and target must differ');
    this.path = [start];
    this.visited = new Set([start]);
  }

  /** A saved game: its clicks are made again, under the same rules. A dead end shows when its page is opened. */
  static replay(target: number, path: number[], status: Status): PlayerGame {
    const g = new PlayerGame(path[0], target);
    for (const v of path.slice(1)) g.click(v);
    if (status === 'ended') g.giveUp();
    return g;
  }

  get current(): number {
    return this.path[this.path.length - 1];
  }

  get clicks(): number {
    return this.path.length - 1;
  }

  canClick(node: number): boolean {
    return this.status === 'playing' && node >= 0 && !this.visited.has(node);
  }

  /** Follows a link of the current page. */
  click(node: number): void {
    if (!this.canClick(node)) throw new Error(`cannot click ${node}`);
    this.path.push(node);
    this.visited.add(node);
    if (node === this.target) this.status = 'reached';
    else if (this.clicks >= BUDGET) this.status = 'budget';
  }

  /** The player stops before reaching the target. */
  giveUp(): void {
    if (this.status === 'playing') this.status = 'ended';
  }

  /** Called with the graph links of the page just opened: no unvisited link left ends the game. */
  opened(links: Set<number>): void {
    if (this.status !== 'playing') return;
    for (const v of links) if (!this.visited.has(v)) return;
    this.status = 'dead_end';
  }
}
