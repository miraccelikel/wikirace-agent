// Where and why a recorded game got stuck. Pure functions over a Trace; every number is counted from the record.
import type { Trace } from './data/types';
import { chosenIndex } from './watch';

/** Why a page at the closest distance led no closer. */
export interface StuckReasons {
  outside: number; // no closer link among the ranker's ten candidates
  notProposed: number; // among the ten, but neither proposal was one
  otherChosen: number; // one proposal was closer, the agent took the other
  none: number; // every closer link led to a page already visited
}

export interface Failure {
  step: number; // clicks made when the agent first got this close
  page: number;
  d: number; // the smallest distance it ever reached
  after: number; // clicks after that, none of which got closer
  pages: number; // decisions taken at that distance
  reasons: StuckReasons;
}

/** Distances along the route; the last page's comes from the decision that led there. Undefined when not recorded. */
export function routeDistances(t: Trace): (number | undefined)[] {
  return t.path.map((_, i) => {
    if (t.pts[i]) return t.pts[i].d;
    if (t.ok) return t.path.length - 1 - i;
    const p = t.pts[i - 1];
    return p?.dk?.[chosenIndex(p)];
  });
}

/** The point a lost game never got past; null for a won game or one without recorded distances. */
export function failureOf(t: Trace): Failure | null {
  if (t.ok) return null;
  const known = routeDistances(t).filter((d): d is number => d !== undefined && d >= 0);
  if (known.length !== t.path.length) return null;
  const d = Math.min(...known);
  const step = known.indexOf(d);
  const at = t.pts.filter((p) => p.d === d);
  const reasons: StuckReasons = { outside: 0, notProposed: 0, otherChosen: 0, none: 0 };
  for (const p of at) {
    const closer = (i: number) => p.dk![i] === d - 1;
    if (p.nc === 0) reasons.none++;
    else if (!p.dk!.some((_, i) => closer(i))) reasons.outside++;
    else if (closer(0) || closer(p.a1)) reasons.otherChosen++;
    else reasons.notProposed++;
  }
  return { step, page: t.path[step], d, after: t.path.length - 1 - step, pages: at.length, reasons };
}

export const STUCK_REASON_NAMES: Record<keyof StuckReasons, string> = {
  outside: "yaklaştıran bağlantı sıralayıcının ilk 10 adayı arasında değildi",
  notProposed: "yaklaştıran bağlantı ilk 10'daydı ama iki öneriden biri değildi",
  otherChosen: 'önerilerden biri yaklaştırıyordu, ajan ötekini seçti',
  none: 'yaklaştıran bağlantıların hepsi zaten ziyaret edilmişti',
};

/** One sentence on where the game got stuck; title is the page's. */
export function stuckSentence(f: Failure, title: string): string {
  if (f.after === 0) return `Hedefe en çok son sayfada yaklaştı: ${title}, ${f.d} tık kala oyun bitti.`;
  const where = f.step === 0 ? `Daha başlangıç sayfasında (${title})` : `${f.step}. tıkta geldiği ${title} sayfasında`;
  return `${where} hedefe ${f.d} tık vardı; sonraki ${f.after} tıkta daha fazla yaklaşamadı.`;
}
