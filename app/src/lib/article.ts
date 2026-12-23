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

const SENTENCE_END = /[.!?…](?=\s+[A-ZÇĞİÖŞÜÂÎÛ0-9"“'(\[])/u;

/** The first sentence of a page's lead (the short description of a target), cut at max characters. */
export function firstSentence(page: Page, max = 240): string {
  const lead = page.sections.find((s) => s.text.trim().length > 0)?.text ?? '';
  const firstLine = lead.slice(0, page.sections[0]?.breaks.find((b) => b > 0) ?? lead.length);
  const m = SENTENCE_END.exec(firstLine);
  const sentence = m ? firstLine.slice(0, m.index + 1) : firstLine;
  return sentence.length > max ? `${sentence.slice(0, max - 1).trimEnd()}…` : sentence;
}

/** True for a titled section with no text of its own and no subsection: only its heading would be left on the page. */
export function isEmptySection(sections: Section[], i: number): boolean {
  const s = sections[i];
  const next = sections[i + 1];
  return s.level > 0 && !s.text.trim() && !(next && next.level > s.level);
}
