<script lang="ts">
  // Single-task map: one column per true distance to the target, the selected agents' pages and the proposals
  // they did not take (grey). Shared edges are drawn as parallel lines, one per agent.
  import type { RunId } from '../lib/data/types';
  import type { MapNode, RouteMap } from '../lib/compare';
  import { runName } from '../lib/names';

  let { map, titles, colors, start, target }: {
    map: RouteMap; titles: string[]; colors: Map<RunId, string>; start: number; target: number;
  } = $props();

  const COLW = 236;
  const W = 176;
  const H = 38;
  const ROWH = 70;
  const PAD = 16;
  const TOP = 40;

  const byKey = $derived(new Map(map.nodes.map((n) => [n.key, n])));
  const width = $derived(PAD * 2 + (map.cols - 1) * COLW + W);
  const height = $derived(TOP + map.rows * ROWH + 4);
  const x = (n: MapNode) => PAD + n.col * COLW;
  const y = (n: MapNode) => TOP + n.row * ROWH;
  const cx = (n: MapNode) => x(n) + W / 2;
  const cy = (n: MapNode) => y(n) + H / 2;

  /** Point where the segment from the centre of n towards (tx, ty) leaves n's box. */
  function exit(n: MapNode, tx: number, ty: number): [number, number] {
    const dx = tx - cx(n);
    const dy = ty - cy(n);
    const s = Math.min(dx === 0 ? Infinity : (W / 2 + 3) / Math.abs(dx), dy === 0 ? Infinity : (H / 2 + 3) / Math.abs(dy));
    return [cx(n) + dx * s, cy(n) + dy * s];
  }

  function edgePath(a: MapNode, b: MapNode, offset: number): string {
    if (a.col === b.col) {
      // same distance: a curve outside the column, so it does not run through the boxes between
      const side = x(a) + W + 26 + offset * 2;
      const y1 = cy(a) + offset;
      const y2 = cy(b) + offset;
      return `M ${x(a) + W} ${y1} C ${side} ${y1}, ${side} ${y2}, ${x(b) + W + 4} ${y2}`;
    }
    const [x1, y1] = exit(a, cx(b), cy(b));
    const [x2, y2] = exit(b, cx(a), cy(a));
    const len = Math.hypot(x2 - x1, y2 - y1) || 1;
    const ox = (-(y2 - y1) / len) * offset;
    const oy = ((x2 - x1) / len) * offset;
    return `M ${x1 + ox} ${y1 + oy} L ${x2 + ox} ${y2 + oy}`;
  }

  const lines = $derived(map.edges.flatMap((e) => {
    const a = byKey.get(e.from)!;
    const b = byKey.get(e.to)!;
    if (e.runs.length === 0) return [{ key: `${e.from}>${e.to}`, run: null, d: edgePath(a, b, 0) }];
    return e.runs.map((r, j) => ({ key: `${e.from}>${e.to}>${r}`, run: r as RunId | null, d: edgePath(a, b, (j - (e.runs.length - 1) / 2) * 5) }));
  }));

  const short = (s: string, n = 24) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
  const colLabel = (c: number) => {
    const d = map.maxD - c;
    return d === 0 ? 'Hedef' : `${d} tık uzakta`;
  };
  const markerId = (c: string) => `arrow-${c.slice(1)}`;
  const nodeTitle = (n: MapNode) => {
    if (n.kind === 'gap') return `${runName(n.runs[0])}: aradaki ${n.gapClicks} tık gösterilmiyor`;
    const who = n.runs.length ? `Ziyaret eden: ${n.runs.map(runName).join(', ')}` : 'Reddedilen öneri: hiçbir seçili ajan gitmedi';
    const out = n.outside ? ` · +${n.outside} yaklaştıran bağlantı ilk 10'un dışında` : '';
    return `${titles[n.page!]} · hedefe uzaklık ${n.d} · ${who}${out}`;
  };
  // Text equivalent of the map: the boxes of each column, nearest-to-start first.
  const columns = $derived(Array.from({ length: map.cols }, (_, c) => ({
    label: colLabel(c),
    nodes: map.nodes.filter((n) => n.col === c).sort((a, b) => a.row - b.row),
  })));
</script>

<!-- focusable so that keyboard users can scroll a map wider than the card (WCAG 2.1.1, scrollable region) -->
<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<div class="scroll" role="region" aria-label="Görev haritası, yatay kaydırılabilir" tabindex="0">
  <svg {width} {height} viewBox={`0 0 ${width} ${height}`} role="img"
    aria-label="Görev haritası: sütunlar hedefe uzaklık; ajanların rotaları ve reddedilen öneriler. Metin karşılığı haritanın altında.">
    <defs>
      {#each [...colors.values(), '#8a9aa3'] as c (c)}
        <marker id={markerId(c)} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0 L8 4 L0 8 z" fill={c} />
        </marker>
      {/each}
    </defs>

    {#each Array.from({ length: map.cols }, (_, c) => c) as c (c)}
      <rect class={['colbg', { target: c === map.cols - 1 }]} x={PAD + c * COLW - 8} y={4} width={W + 16} height={height - 8} rx="10" />
      <text class={['colhead', { target: c === map.cols - 1 }]} x={PAD + c * COLW + W / 2} y={24} text-anchor="middle">{colLabel(c)}</text>
    {/each}

    {#each lines as l (l.key)}
      {#if l.run === null}
        <path class="rejected-edge" d={l.d} marker-end={`url(#${markerId('#8a9aa3')})`} />
      {:else}
        <path class="edge" d={l.d} stroke={colors.get(l.run)} marker-end={`url(#${markerId(colors.get(l.run)!)})`}><title>{runName(l.run)}</title></path>
      {/if}
    {/each}

    {#each map.nodes as n (n.key)}
      <g class={['node', n.kind, { start: n.page === start, target: n.page === target }]} transform={`translate(${x(n)} ${y(n)})`}>
        <title>{nodeTitle(n)}</title>
        <rect width={W} height={H} rx="8" />
        {#if n.kind === 'gap'}
          <circle cx="13" cy={H / 2} r="4.5" fill={colors.get(n.runs[0])} />
          <text x="24" y={H / 2 + 4.5}>… {n.gapClicks} tık</text>
        {:else}
          {#each n.runs as r, j (r)}<circle cx={11 + j * 9} cy={H / 2} r="4.5" fill={colors.get(r)} />{/each}
          <text x={n.runs.length ? 14 + n.runs.length * 9 : 10} y={H / 2 + 4.5}>{short(titles[n.page!], n.runs.length > 1 ? 21 : 24)}</text>
        {/if}
        {#if n.outside && n.outside > 0}
          <rect class="outside" y={H + 5} width={W} height="20" rx="5" />
          <text class="outside-t" x={W / 2} y={H + 19} text-anchor="middle">+{n.outside} yaklaştıran, ilk 10'un dışında</text>
        {/if}
      </g>
    {/each}
  </svg>
</div>
<details class="text">
  <summary>Haritayı metin olarak göster</summary>
  <dl>
    {#each columns as col (col.label)}
      <dt>{col.label}</dt>
      {#each col.nodes as n (n.key)}<dd>{nodeTitle(n)}</dd>{/each}
    {/each}
  </dl>
</details>

<style>
  .scroll { overflow-x: auto; }
  .text { font-size: 0.85rem; margin-top: 0.5rem; }
  .text summary { cursor: pointer; color: var(--teal); font-weight: 600; }
  .text dt { font-weight: 700; margin-top: 0.5rem; }
  .text dd { margin: 0.1rem 0 0 1rem; }
  svg { display: block; font-family: var(--sans); }
  .colbg { fill: #f4f7f8; }
  .colbg.target { fill: var(--brick-soft); }
  .colhead { font-size: 11.5px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; fill: var(--muted); }
  .colhead.target { fill: var(--brick); }
  .edge { fill: none; stroke-width: 2; }
  .rejected-edge { fill: none; stroke: #8a9aa3; stroke-width: 1.5; stroke-dasharray: 4 3; }
  .node rect { fill: #fff; stroke: #8fa6b1; stroke-width: 1.2; }
  .node text { font-size: 12.5px; fill: var(--ink); font-weight: 600; }
  .node.start rect { stroke: var(--navy); stroke-width: 2; }
  .node.target rect { stroke: var(--brick); stroke-width: 2; }
  .node.target text { fill: var(--brick); }
  .node.rejected rect { fill: #f4f6f7; stroke: #a9b8bf; stroke-dasharray: 4 3; }
  .node.rejected text { fill: #5d6b74; font-weight: 500; }
  .node.gap rect { fill: #fff; stroke: #536570; stroke-dasharray: 2 3; }
  .node.gap text { fill: var(--muted); font-style: italic; }
  .node .outside { fill: none; stroke: #8a9aa3; stroke-dasharray: 3 3; }
  .node .outside-t { font-size: 10.5px; font-weight: 500; fill: var(--muted); }
</style>
