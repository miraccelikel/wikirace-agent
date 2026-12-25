/** The game's clock: it counts only while it runs, so the time a page takes to download is not the player's. */
export class Clock {
  private spent = 0;
  private since: number | null = null;

  constructor(private readonly now: () => number = () => performance.now()) {}

  run(): void {
    this.since ??= this.now();
  }

  pause(): void {
    if (this.since !== null) this.spent += this.now() - this.since;
    this.since = null;
  }

  /** Stands still at the given time. */
  reset(ms = 0): void {
    this.spent = ms;
    this.since = null;
  }

  get ms(): number {
    return this.spent + (this.since === null ? 0 : this.now() - this.since);
  }

  get seconds(): number {
    return Math.floor(this.ms / 1000);
  }
}
