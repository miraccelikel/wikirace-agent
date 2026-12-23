// Light or dark theme. It follows the system until the visitor picks the other one; only that choice is stored, in the
// browser itself, and picking the system's theme again goes back to following it.
export type Theme = 'light' | 'dark';
const KEY = 'wikirace-theme';

const system = matchMedia('(prefers-color-scheme: dark)');
const systemTheme = (): Theme => (system.matches ? 'dark' : 'light');

function stored(): Theme | null {
  try {
    const v = localStorage.getItem(KEY);
    return v === 'dark' || v === 'light' ? v : null;
  } catch {
    return null; // storage blocked: the choice lasts as long as the page
  }
}

let current = $state<Theme>(stored() ?? systemTheme());

function apply(t: Theme): void {
  current = t;
  document.documentElement.dataset.theme = t;
}

system.addEventListener('change', () => {
  if (!stored()) apply(systemTheme());
});

export const theme = {
  get current(): Theme {
    return current;
  },
  toggle(): void {
    const next: Theme = current === 'dark' ? 'light' : 'dark';
    apply(next);
    try {
      if (next === systemTheme()) localStorage.removeItem(KEY);
      else localStorage.setItem(KEY, next);
    } catch {
      // nothing to keep
    }
  },
};
