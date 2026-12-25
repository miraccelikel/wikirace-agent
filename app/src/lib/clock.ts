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

  reset(): void {
    this.spent = 0;
    this.since = null;
  }

  get seconds(): number {
    return Math.floor((this.spent + (this.since === null ? 0 : this.now() - this.since)) / 1000);
  }
}
