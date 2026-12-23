import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { OUTCOME_COLORS, OUTCOME_INKS, SLOT_COLORS } from '../src/lib/compare';

// WCAG relative luminance and contrast ratio.
function contrast(a: string, b: string): number {
  const lum = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255)
    .map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
    .reduce((s, c, i) => s + c * [0.2126, 0.7152, 0.0722][i], 0);
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

const css = readFileSync(new URL('../src/app.css', import.meta.url), 'utf8');
const tokens = (selector: string) => {
  const block = css.slice(css.indexOf(`${selector} {`)).split('}')[0];
  return Object.fromEntries([...block.matchAll(/--([\w-]+): (#[0-9a-f]{6});/g)].map((m) => [m[1], m[2]]));
};
const themes = { light: tokens(':root'), dark: tokens(":root[data-theme='dark']") };
const name = (v: string) => v.slice('var(--'.length, -1);

const TEXT: [string, string[]][] = [
  ['ink', ['bg', 'card', 'inset', 'field', 'accent-soft', 'goal-soft', 'fail-soft']],
  ['muted', ['bg', 'card', 'inset', 'accent-soft', 'goal-soft']],
  ['accent', ['bg', 'card', 'inset']],
  ['accent-ink', ['accent-soft']],
  ['on-accent', ['accent', 'accent-strong']],
  ['on-strong', ['strong']],
  ['goal', ['bg', 'card', 'inset', 'goal-soft', 'accent-soft']],
  ['fail', ['bg', 'card', 'inset', 'fail-soft']],
  ['hint', ['card', 'hint-soft']],
  ['link', ['bg', 'card', 'inset']],
];

describe.each(Object.entries(themes))('%s theme', (_, t) => {
  it('text is readable on every surface it is used on (4.5:1)', () => {
    for (const [ink, surfaces] of TEXT) for (const s of surfaces) expect(contrast(t[ink], t[s]), `${ink} on ${s}`).toBeGreaterThanOrEqual(4.5);
  });
  it('agent lines and the borders of controls stand out (3:1)', () => {
    for (const c of SLOT_COLORS) for (const s of ['card', 'inset', 'goal-soft']) expect(contrast(t[name(c)], t[s]), `${c} on ${s}`).toBeGreaterThanOrEqual(3);
    expect(contrast(t.control, t.card)).toBeGreaterThanOrEqual(3);
  });
  it('numbers inside the result bars are readable (4.5:1)', () => {
    for (const k of Object.keys(OUTCOME_COLORS) as (keyof typeof OUTCOME_COLORS)[]) {
      expect(contrast(t[name(OUTCOME_INKS[k])], t[name(OUTCOME_COLORS[k])]), k).toBeGreaterThanOrEqual(4.5);
    }
  });
});

it('both themes define the same colours', () => {
  expect(Object.keys(themes.dark).sort()).toEqual(Object.keys(themes.light).sort());
});
