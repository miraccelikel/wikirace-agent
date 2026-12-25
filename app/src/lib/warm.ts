// Downloads made before they are needed, so that the next screen opens at once. A failure here is silent: the screen
// that really needs the file asks for it again and reports it.
import { data } from './data';
import type { RunId, Task } from './data/types';
import type { Screen } from './router.svelte';

const quiet = (p: Promise<unknown>): Promise<unknown> => p.catch(() => {});

/** What a screen shows first of a task. */
export function warmTask(screen: Screen, t: Task, params: Record<string, string> = {}): void {
  if (screen === 'oyna' || screen === 'izle') quiet(data.page(t.start));
  if (screen === 'oyna') quiet(data.page(t.target));
  if (screen === 'izle') quiet(data.trace((params.run ?? 'ppo0') as RunId, t.id));
  if (screen === 'karsilastir') for (const r of (params.ajanlar ?? 'ppo0,n4').split(',')) quiet(data.trace(r as RunId, t.id));
}

/** Pages one after another, so that they never crowd out a page that is really opened; returns a way to stop. */
export function warmPages(nodes: number[]): () => void {
  let on = !(navigator as { connection?: { saveData?: boolean } }).connection?.saveData;
  (async () => {
    for (const v of nodes) if (on) await quiet(data.page(v));
  })();
  return () => (on = false);
}

/** Attachment that calls back when the pointer rests on the element, a finger touches it or it gets the focus. */
export function intent(act: () => void): (el: HTMLElement) => () => void {
  return (el) => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const rest = () => {
      clearTimeout(timer);
      timer = setTimeout(act, 80);
    };
    const leave = () => clearTimeout(timer);
    el.addEventListener('pointerenter', rest);
    el.addEventListener('pointerleave', leave);
    el.addEventListener('pointerdown', act);
    el.addEventListener('focus', act);
    return () => {
      leave();
      el.removeEventListener('pointerenter', rest);
      el.removeEventListener('pointerleave', leave);
      el.removeEventListener('pointerdown', act);
      el.removeEventListener('focus', act);
    };
  };
}
