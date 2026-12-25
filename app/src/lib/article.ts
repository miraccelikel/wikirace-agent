// Turning a section's plain text, line breaks and link spans into paragraphs of pieces.
import type { LinkSpan, Page, Section } from './data/types';

export interface Piece {
  text: string;
  /** Linked node; -1 for an article link that cannot be clicked; undefined for plain text. */
  node?: number;
}

export function paragraphs(text: string, breaks: number[], links: LinkSpan[]): Piece[][] {
  const cuts = [0, ...breaks.filter((b) => b > 0 && b < text.length), text.length];
  const sorted = [...links].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const out: Piece[][] = [];
  for (let p = 0; p < cuts.length - 1; p++) {
    const lo = cuts[p];
    const hi = cuts[p + 1];
    const pieces: Piece[] = [];
    let at = lo;
    for (const [s, e, node] of sorted) {
      const a = Math.max(s, lo);
      const b = Math.min(e, hi);
      if (b <= a || a < at) continue; // outside this paragraph, or overlapping an earlier link
      if (a > at) pieces.push({ text: text.slice(at, a) });
      pieces.push({ text: text.slice(a, b), node });
      at = b;
    }
    if (at < hi) pieces.push({ text: text.slice(at, hi) });
    const trimmed = pieces.filter((x) => x.text.length > 0);
    if (trimmed.some((x) => x.text.trim().length > 0)) out.push(trimmed);
  }
  return out;
}

// A mark that may end a sentence: something that can open the next one follows it. "!" and "?" are left out; in a lead
// they belong to names (Yahoo!, Aman Tanrım!).
const MARK = /[.…]+(?=["”'’)\]]*\s+["“'‘(\[]?[A-ZÇĞİÖŞÜÂÎÛ0-9])/gu;
// Words whose period belongs to them. Single letters ("d.", "ö.", "J."), ordinals ("58.", "II.") and words with a period
// inside ("M.Ö.") are recognised by their form.
const ABBREVIATIONS = new Set(('dr mr mrs ms jr sr st mt ft prof doç yrd öğr gör arş av op uzm alb gen org kor tüm tuğ yzb bnb çvş hz bkz vb vs vd örn yy ' +
  'no nr nu cad sok mah apt ltd şti inc corp co bros vol ed haz çev yay lat ing fr alm ar far osm tr is rus yun it isp').split(' '));

function endsSentence(line: string, at: number): boolean {
  const before = line.slice(0, at);
  const word = /[^\s("“'‘[;,/]*$/u.exec(before)![0];
  if (line[at] === '.' && (/^\d+$/.test(word) || /^[IVXLCDM]+$/.test(word) || word.includes('.') || ABBREVIATIONS.has(word.toLocaleLowerCase('tr-TR')))) return false;
  if ([...word].length < 2) return false;
  // Never inside a parenthesis: "(özgün adı: The Talented Mr. Ripley)", "(d. 19 Mart 1955)".
  return before.lastIndexOf('(') <= before.lastIndexOf(')');
}

/** The paragraphs of the lead, without the lines of a template the text extraction could not remove and without the marks
 * a removed one leaves behind: "(; d. 1947)". */
function leadLines(page: Page): string[] {
  const lead = page.sections.find((s) => s.text.trim().length > 0);
  if (!lead) return [];
  const cuts = [0, ...lead.breaks, lead.text.length];
  const lines = cuts.slice(1).map((end, i) => lead.text.slice(cuts[i], end).trim());
  const prose = lines.filter((x) => x && !/^(\{\{|\}\}|\|)/.test(x));
  return (prose.length ? prose : lines.filter(Boolean)).map((x) => x.replace(/\(\s*[;,]\s*/g, '(').replace(/([;,])\s*,/g, '$1'));
}

/** The first sentence of a page's lead (the short description of a target), cut at max characters. */
export function firstSentence(page: Page, max = 240): string {
  const line = leadLines(page)[0] ?? '';
  let end = line.length;
  for (const m of line.matchAll(MARK)) {
    if (!endsSentence(line, m.index)) continue;
    end = m.index + m[0].length;
    break;
  }
  const sentence = line.slice(0, end);
  if (sentence.length <= max) return sentence;
  const cut = sentence.slice(0, max - 1);
  return `${cut.slice(0, Math.max(cut.lastIndexOf(' '), max / 2)).replace(/[\s,;:(]+$/u, '')}…`;
}

/** Whether the lead goes on after the sentence that is shown of it. */
export function leadGoesOn(page: Page): boolean {
  const lines = leadLines(page);
  return lines.length > 1 || (lines.length === 1 && firstSentence(page) !== lines[0]);
}

/** True for a titled section with no text of its own and no subsection: only its heading would be left on the page. */
export function isEmptySection(sections: Section[], i: number): boolean {
  const s = sections[i];
  const next = sections[i + 1];
  return s.level > 0 && !s.text.trim() && !(next && next.level > s.level);
}
