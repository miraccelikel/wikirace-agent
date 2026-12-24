// Hash routes: #/oyna, #/oyna/<task>, #/izle/<task>?run=<run>, #/karsilastir/<task>, #/sonuclar, #/arastirma?bolum=<section>.

export type Screen = 'oyna' | 'izle' | 'karsilastir' | 'sonuclar' | 'arastirma';
const SCREENS: readonly string[] = ['oyna', 'izle', 'karsilastir', 'sonuclar', 'arastirma'];

export interface Route {
  screen: Screen;
  task: number | null;
  params: URLSearchParams;
}

export function parseHash(hash: string): Route {
  const [path, query = ''] = hash.replace(/^#\/?/, '').split('?');
  const [head, id] = path.split('/');
  const screen: Screen = SCREENS.includes(head) ? (head as Screen) : 'oyna';
  const task = id !== undefined && /^\d+$/.test(id) ? Number(id) : null;
  return { screen, task, params: new URLSearchParams(query) };
}

export function href(screen: Screen, task?: number | null, params?: Record<string, string>): string {
  const q = params ? `?${new URLSearchParams(params)}` : '';
  return `#/${screen}${task === null || task === undefined ? '' : `/${task}`}${q}`;
}

class Router {
  current = $state<Route>(parseHash(typeof location === 'undefined' ? '' : location.hash));

  constructor() {
    if (typeof window !== 'undefined') {
      window.addEventListener('hashchange', () => (this.current = parseHash(location.hash)));
    }
  }

  go(screen: Screen, task?: number | null, params?: Record<string, string>): void {
    location.hash = href(screen, task, params);
  }
}

export const router = new Router();
