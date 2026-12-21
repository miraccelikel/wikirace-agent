// Step-by-step reading of a recorded game (the Watch screen). Pure functions over a Trace; no I/O.
//
// A trace has one decision point per click except the last automatic click on the target's link, so a game with
// path v0..vN has N clicks and N or N-1 points. Step i (0 <= i < N) shows page path[i] and the decision taken there;
// step N shows the last page.
import type { RunId, Trace, TracePoint } from './data/types';
import { FAMILY_NAMES, formatNumber, RUNS } from './names';

/** How a click was made: both proposals equal, the ranker's proposal, Bilge's proposal, or the automatic target click. */
export type EdgeKind = 'agree' | 'ranker' | 'bilge' | 'auto';

export const EDGE_NAMES: Record<EdgeKind, string> = {
  agree: 'anlaşma',
  ranker: 'sıralayıcı',
  bilge: 'Bilge',
  auto: 'otomatik',
};

export function stepCount(t: Trace): number {
  return t.path.length;
}

/** Index of the clicked candidate among the ten: Bilge's proposal when the agent switched, else the first one. */
export function chosenIndex(p: TracePoint): number {
  return p.a === 1 ? p.a1 : 0;
}

export function edgeKind(t: Trace, i: number): EdgeKind {
  const p = t.pts[i];
  if (!p) return 'auto';
  return p.a === -1 ? 'agree' : p.a === 1 ? 'bilge' : 'ranker';
}

/** Checks the invariants the screen relies on; returns the first problem or null. */
export function checkTrace(t: Trace): string | null {
  const n = t.path.length - 1;
  if (t.pts.length !== n && t.pts.length !== n - 1) return `points ${t.pts.length} vs clicks ${n}`;
  if (t.pts.length === n - 1 && !t.ok) return 'automatic last click on a lost game';
  for (let i = 0; i < t.pts.length; i++) {
    const p = t.pts[i];
    if (p.u !== t.path[i] || p.c !== i) return `point ${i} is not at page ${i} of the path`;
    if (p.k[chosenIndex(p)] !== t.path[i + 1]) return `point ${i} chose a candidate that is not the next page`;
    if (p.a === -1 && p.a1 !== 0) return `point ${i} is an agreement with a different Bilge proposal`;
  }
  return null;
}

/** Shortest path length of the task: the true distance of the start page (watch files carry it). */
export function startDistance(t: Trace): number | null {
  return t.pts[0]?.d ?? null;
}

export function splOf(ok: boolean, d0: number, clicks: number): number {
  return ok ? d0 / Math.max(d0, clicks) : 0;
}

const signed = (x: number, digits: number) => formatNumber(x, digits).replace('-', '−');

/** Index of a candidate's feature in the raw feature vector (FEATURES in src/nav_env.py). */
export const F = { estimate: 0, lrGapA0A1: 2, bilgeGap: 5 } as const;

export interface DecisionNumbers {
  rankerGap: number | null; // ranker score of its proposal minus that of Bilge's proposal
  bilgeGap: number | null; // Bilge similarity of its proposal minus that of the ranker's proposal
  estimate: number | null; // estimated remaining distance of the ranker's proposal
}

export function decisionNumbers(p: TracePoint): DecisionNumbers {
  return { rankerGap: p.f[F.lrGapA0A1] ?? null, bilgeGap: p.f[F.bilgeGap] ?? null, estimate: p.e };
}

/**
 * Template sentences about one decision. They state only what the record holds: the two proposals, their score
 * gaps, what the agent did and, when recorded, the selector's probability; true distances only when shown.
 */
export function explain(p: TracePoint, run: RunId, titles: string[], showD: boolean): string[] {
  const agent = FAMILY_NAMES[RUNS[run].family];
  const a0 = titles[p.k[0]];
  const out: string[] = [];
  if (p.a === -1) {
    out.push(`İki öneri aynı: ${a0}. Seçim gerekmedi; politika çağrılmadı ve ajan bu bağlantıya geçti.`);
  } else {
    const a1 = titles[p.k[p.a1]];
    const n = decisionNumbers(p);
    const gap = n.rankerGap === null ? 'kayıt yok' : signed(n.rankerGap, 2);
    const bgap = n.bilgeGap === null ? 'kayıt yok' : signed(n.bilgeGap, 3);
    out.push(`Sıralayıcı ${a0} bağlantısını öne koyuyor; Bilge'nin önerisi ${a1}, sıralayıcıda ${p.a1 + 1}. sırada. `
      + `Sıralayıcı puan farkı ${gap}, Bilge benzerlik farkı ${bgap}.`);
    if (RUNS[run].family === 'ranker') out.push(`${agent} her kararda sıralayıcının ilk adayına geçer.`);
    else out.push(p.a === 1 ? `${agent} Bilge'nin önerisine geçti.` : `${agent} sıralayıcının önerisinde kaldı.`);
    if (p.p !== null) {
      out.push(`Kayıtlı olasılık: Bilge'nin önerisi için %${formatNumber(100 * p.p, 1)}; `
        + `seçici yüzde 50'nin üstünde Bilge'ye geçer.`);
    }
  }
  if (showD && p.d !== undefined && p.dk) {
    const dc = p.dk[chosenIndex(p)];
    const moved = dc < p.d ? 'hedefe bir adım yaklaştırdı' : dc === p.d ? 'uzaklığı değiştirmedi' : 'hedeften uzaklaştırdı';
    const closer = p.dk.filter((x) => x === p.d! - 1).length;
    const where = p.nc === undefined ? 'Yaklaştıran bağlantı sayısı: kayıt yok.'
      : p.nc === 0 ? 'Sayfada hedefe yaklaştıran ziyaret edilmemiş bağlantı yok.'
        : `Sayfadaki ${p.nc} yaklaştıran bağlantının ${closer} tanesi ilk ${p.k.length} adaydaydı.`;
    out.push(`Gerçek uzaklıklar: sayfa ${p.d}, seçilen bağlantı ${dc}; bu tık ${moved}. ${where}`);
  }
  return out;
}

/** Positions of the route strip to show around the current step: head, a window and the tail; null marks a gap. */
export function routeWindow(n: number, step: number, head = 2, radius = 2, tail = 1): (number | null)[] {
  const keep = new Set<number>();
  for (let i = 0; i < Math.min(head, n); i++) keep.add(i);
  for (let i = Math.max(0, step - radius); i <= Math.min(n - 1, step + radius); i++) keep.add(i);
  for (let i = Math.max(0, n - tail); i < n; i++) keep.add(i);
  const sorted = [...keep].sort((a, b) => a - b);
  const out: (number | null)[] = [];
  sorted.forEach((v, j) => {
    if (j > 0 && v > sorted[j - 1] + 1) out.push(null);
    out.push(v);
  });
  return out;
}
