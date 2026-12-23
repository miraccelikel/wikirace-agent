// Pixel layout of the task map. Boxes sit on a grid (columns by distance, rows from compare.ts); lines run only in the
// free space between them: vertically in the gutters between columns, horizontally in the channels between rows.
// Lines that would share a stretch get separate tracks, and gutters and channels grow with their number of tracks.
import type { MapEdge, MapNode, RouteMap } from './compare';
import type { RunId } from './data/types';

export const BOX_W = 190;
export const MIN_BOX_W = 146;
export const BOX_H = 52;
export const HEAD_H = 44;
const PAD = 14;
const LANE = 7; // distance between the lines of agents that run straight together
const TIP = 4; // room for the arrow head's tip between a line's end and the box
const TRACK = 9; // distance between parallel lines
const GUTTER = 62; // smallest gutter: room for an arrow head on both sides of the tracks
const ENDS = 24; // free space on each side of a gutter's tracks
const CHANNEL = 20;

export type Point = [number, number];

export interface MapLine {
  key: string;
  from: string;
  to: string;
  run: RunId | null; // null: the edge to a proposal that was not taken
  points: Point[];
}

export interface MapLayout {
  width: number;
  height: number;
  boxW: number;
  colX: number[];
  rowY: number[];
  lines: MapLine[];
}

type Side = 'L' | 'R';

interface Wire {
  key: string;
  edge: MapEdge;
  run: RunId | null;
  a: MapNode;
  b: MapNode;
  sideA: Side;
  sideB: Side;
  gutters: number[]; // one, or two when the line crosses whole columns
  channel: number | null; // index of the row it runs above
  ya: number;
  yb: number;
  tracks: number[];
  channelTrack: number;
}

/** Gives every interval the lowest track on which it touches no other one; short intervals choose first. */
export function assignTracks(intervals: [number, number][], margin = 0): number[] {
  const order = intervals.map((_, i) => i).sort((i, j) =>
    (intervals[i][1] - intervals[i][0]) - (intervals[j][1] - intervals[j][0]) || i - j);
  const placed: [number, number][][] = [];
  const out = new Array<number>(intervals.length).fill(0);
  for (const i of order) {
    const [lo, hi] = intervals[i];
    let t = 0;
    while (placed[t]?.some(([l, h]) => lo < h + margin && l < hi + margin)) t++;
    (placed[t] ??= []).push([lo, hi]);
    out[i] = t;
  }
  return out;
}

const isStraight = (w: Wire) => w.channel === null && w.a.row === w.b.row;

/** Lays the map out; boxes get narrower when that lets the whole map fit into the available width without scrolling. */
export function layoutMap(map: RouteMap, available = Infinity): MapLayout {
  const wide = place(map, BOX_W);
  if (wide.width <= available) return wide;
  const boxW = Math.floor(BOX_W - (wide.width - available) / map.cols);
  return boxW >= MIN_BOX_W ? place(map, boxW) : wide;
}

function place(map: RouteMap, boxW: number): MapLayout {
  const byKey = new Map(map.nodes.map((n) => [n.key, n]));
  const wires: Wire[] = map.edges.flatMap((edge) => {
    const a = byKey.get(edge.from)!;
    const b = byKey.get(edge.to)!;
    const dc = b.col - a.col;
    const sideA: Side = dc < 0 ? 'L' : 'R';
    const sideB: Side = dc > 0 ? 'L' : 'R';
    const gutterA = dc < 0 ? a.col - 1 : a.col;
    const gutterB = dc > 0 ? b.col - 1 : b.col;
    const far = Math.abs(dc) > 1;
    const runs: (RunId | null)[] = edge.runs.length ? edge.runs : [null];
    return runs.map((run) => ({
      key: `${edge.from}>${edge.to}>${run ?? ''}`, edge, run, a, b, sideA, sideB, gutters: far ? [gutterA, gutterB] : [gutterA],
      channel: far ? (a.row < b.row ? b.row : b.row + 1) : null, ya: 0, yb: 0, tracks: [], channelTrack: 0,
    }));
  });

  // Channels first: their heights fix the rows.
  const channelTracks = new Array<number>(map.rows + 1).fill(0);
  for (let k = 0; k <= map.rows; k++) {
    const ws = wires.filter((w) => w.channel === k);
    const tracks = assignTracks(ws.map((w) => [Math.min(...w.gutters), Math.max(...w.gutters) + 1]));
    ws.forEach((w, i) => (w.channelTrack = tracks[i]));
    channelTracks[k] = ws.length ? Math.max(...tracks) + 1 : 0;
  }
  const channelH = channelTracks.map((n, k) => (k === 0 || k === map.rows ? (n ? n * TRACK + 8 : 6) : Math.max(CHANNEL, n * TRACK + 11)));
  const channelY: number[] = [];
  const rowY: number[] = [];
  let y = HEAD_H;
  for (let k = 0; k <= map.rows; k++) {
    channelY.push(y);
    y += channelH[k];
    if (k < map.rows) {
      rowY.push(y);
      y += BOX_H;
    }
  }
  const height = y + 8;
  const yChannel = (w: Wire) =>
    channelY[w.channel!] + channelH[w.channel!] / 2 + (w.channelTrack - (channelTracks[w.channel!] - 1) / 2) * TRACK;

  // Ports: where each line leaves and enters its boxes. Straight lines keep the middle; of the others, those going up
  // attach above it and those going down below it, the longest nearest to the middle, so that they nest.
  const mid = (n: MapNode) => rowY[n.row] + BOX_H / 2;
  const straight = new Map<string, Wire[]>();
  for (const w of wires.filter(isStraight)) {
    const k = `${w.gutters[0]}:${w.a.row}`;
    straight.set(k, [...(straight.get(k) ?? []), w]);
  }
  for (const group of straight.values()) {
    group.forEach((w, i) => (w.ya = w.yb = mid(w.a) + (i - (group.length - 1) / 2) * LANE));
  }
  const ends = new Map<string, { w: Wire; end: 'a' | 'b'; dy: number }[]>();
  for (const w of wires) {
    if (isStraight(w)) continue;
    for (const end of ['a', 'b'] as const) {
      const n = w[end];
      const other = w.channel !== null ? yChannel(w) : mid(end === 'a' ? w.b : w.a);
      const k = `${n.key}:${end === 'a' ? w.sideA : w.sideB}`;
      ends.set(k, [...(ends.get(k) ?? []), { w, end, dy: other - mid(n) }]);
    }
  }
  for (const [k, list] of ends) {
    const side = k.slice(-1) as Side;
    const n = list[0].w[list[0].end];
    const through = straight.get(`${side === 'R' ? n.col : n.col - 1}:${n.row}`)?.length ?? 0;
    const inner = through ? ((through - 1) / 2) * LANE : 0;
    const up = list.filter((e) => e.dy < 0).sort((p, q) => p.dy - q.dy);
    const down = list.filter((e) => e.dy >= 0).sort((p, q) => q.dy - p.dy);
    const room = BOX_H / 2 - 5 - inner;
    const step = Math.min(8, room / Math.max(up.length, down.length, 1));
    const first = through || (up.length && down.length) ? 1 : 0; // a lone direction may start in the middle
    // Even offsets on right sides and odd ones on left sides keep the stubs of two facing boxes apart.
    const snap = (v: number) => (side === 'R' ? 2 * Math.round(v / 2) : 2 * Math.round((v - 1) / 2) + 1);
    up.forEach((e, i) => (e.w[e.end === 'a' ? 'ya' : 'yb'] = mid(n) + snap(-inner - (i + first) * step)));
    down.forEach((e, i) => (e.w[e.end === 'a' ? 'ya' : 'yb'] = mid(n) + snap(inner + (i + first) * step)));
  }

  // Gutters: vertical stretches on tracks, the shortest next to the column on the left.
  const gutterTracks: number[] = [];
  for (let g = 0; g < map.cols; g++) {
    const parts = wires.flatMap((w) => (isStraight(w) ? [] : w.gutters.flatMap((gg, i) => {
      if (gg !== g) return [];
      const p = i === 0 ? w.ya : yChannel(w);
      const q = w.channel !== null && i === 0 ? yChannel(w) : w.yb;
      return [{ w, i, span: [Math.min(p, q), Math.max(p, q)] as [number, number] }];
    })));
    const tracks = assignTracks(parts.map((p) => p.span), 3);
    parts.forEach((p, i) => (p.w.tracks[p.i] = tracks[i]));
    gutterTracks.push(parts.length ? Math.max(...tracks) + 1 : 0);
  }
  const colX: number[] = [];
  let x = PAD;
  let width = 0;
  for (let c = 0; c < map.cols; c++) {
    colX.push(x);
    const last = c === map.cols - 1;
    width = x + boxW + (last && !gutterTracks[c] ? PAD : ENDS * 2 + gutterTracks[c] * TRACK);
    x += boxW + Math.max(GUTTER, ENDS * 2 + (gutterTracks[c] - 1) * TRACK);
  }
  const xTrack = (g: number, t: number) => {
    const w = Math.max(GUTTER, ENDS * 2 + (gutterTracks[g] - 1) * TRACK);
    return colX[g] + boxW + w / 2 + (t - (gutterTracks[g] - 1) / 2) * TRACK;
  };

  const lines = wires.map((w): MapLine => {
    const x1 = colX[w.a.col] + (w.sideA === 'R' ? boxW : 0);
    const x2 = colX[w.b.col] + (w.sideB === 'R' ? boxW + TIP : -TIP);
    const base = { key: w.key, from: w.edge.from, to: w.edge.to, run: w.run };
    if (isStraight(w)) return { ...base, points: [[x1, w.ya], [x2, w.yb]] };
    const g1 = xTrack(w.gutters[0], w.tracks[0]);
    if (w.channel === null) return { ...base, points: [[x1, w.ya], [g1, w.ya], [g1, w.yb], [x2, w.yb]] };
    const g2 = xTrack(w.gutters[1], w.tracks[1]);
    const yc = yChannel(w);
    return { ...base, points: [[x1, w.ya], [g1, w.ya], [g1, yc], [g2, yc], [g2, w.yb], [x2, w.yb]] };
  });
  return { width, height, boxW, colX, rowY, lines };
}

/** SVG path through the points with rounded corners. */
export function roundedPath(points: Point[], radius = 12): string {
  let d = `M ${points[0][0]} ${points[0][1]}`;
  for (let i = 1; i < points.length - 1; i++) {
    const [p, c, q] = [points[i - 1], points[i], points[i + 1]];
    const l1 = Math.hypot(c[0] - p[0], c[1] - p[1]);
    const l2 = Math.hypot(q[0] - c[0], q[1] - c[1]);
    const r = Math.min(radius, l1 / 2, l2 / 2);
    if (r < 0.5) {
      d += ` L ${c[0]} ${c[1]}`;
      continue;
    }
    d += ` L ${c[0] + ((p[0] - c[0]) / l1) * r} ${c[1] + ((p[1] - c[1]) / l1) * r}`;
    d += ` Q ${c[0]} ${c[1]} ${c[0] + ((q[0] - c[0]) / l2) * r} ${c[1] + ((q[1] - c[1]) / l2) * r}`;
  }
  const end = points[points.length - 1];
  return `${d} L ${end[0]} ${end[1]}`;
}

/** The point a share t (0–1) of the way along a line. */
export function pointAlong(points: Point[], t: number): Point {
  const lengths = points.slice(1).map((p, i) => Math.hypot(p[0] - points[i][0], p[1] - points[i][1]));
  let left = Math.min(Math.max(t, 0), 1) * lengths.reduce((a, b) => a + b, 0);
  for (let i = 0; i < lengths.length; i++) {
    if (left <= lengths[i] && lengths[i] > 0) {
      const f = left / lengths[i];
      return [points[i][0] + (points[i + 1][0] - points[i][0]) * f, points[i][1] + (points[i + 1][1] - points[i][1]) * f];
    }
    left -= lengths[i];
  }
  return points[points.length - 1];
}
