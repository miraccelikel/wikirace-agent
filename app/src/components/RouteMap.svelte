<script lang="ts">
  // Single-task map: one column per true distance to the target, the selected agents' pages and the proposals
  // they did not take (grey). Shared edges are drawn as parallel lines, one per agent; positions from maplayout.ts.
  import type { RunId } from '../lib/data/types';
  import type { MapNode, RouteMap } from '../lib/compare';
  import { BOX_H as H, layoutMap, roundedPath } from '../lib/maplayout';
  import { runName } from '../lib/names';

  let { map, titles, colors, start, target, focus = null }: {
    map: RouteMap; titles: string[]; colors: Map<RunId, string>; start: number; target: number; focus?: RunId | null;
  } = $props();

  let available = $state(0);
  const layout = $derived(layoutMap(map, available || undefined));
  const x = (n: MapNode) => layout.colX[n.col];
  const y = (n: MapNode) => layout.rowY[n.row];
  // Lines to proposals first, then the routes, so the grey ones never cover a route.
  const lines = $derived([...layout.lines].sort((a, b) => Number(a.run !== null) - Number(b.run !== null)));

  // Pointing at a line singles out its agent; the screen can do the same from outside (focus).
  let pointed = $state<RunId | null>(null);
  const only = $derived(pointed ?? focus);
  const dim = (runs: RunId[]) => only !== null && !runs.includes(only);

  /** Second line of a box: where an agent got stuck or lost comes before the count of closer links. */
  const note = (n: MapNode) =>
    n.stuck ? 'burada tıkandı' : n.ended ? 'kayıp: oyun burada bitti' : n.outside ? `+${n.outside} ilk 10'un dışında` : '';
  /** On a page several agents visited, the dots of those the second line is about. */
  const failed = (n: MapNode) => (n.runs.length > 1 ? (n.stuck ?? n.ended ?? []) : []);
  const textX = (n: MapNode) => (n.runs.length ? 14 + n.runs.length * 9 : 10); // after the agents' dots
  /** The title cut to the characters that fit into its box (about 7 px each at this size). */
  const label = (n: MapNode) => {
    const s = titles[n.page!];
    const fit = Math.floor((layout.boxW - textX(n) - 6) / 7);
    return s.length > fit ? `${s.slice(0, fit - 1).trimEnd()}…` : s;
  };
  const colLabel = (c: number) => {
    const d = map.maxD - c;
    return d === 0 ? 'Hedef' : `${d} tık uzakta`;
  };
  const markerId = (c: string) => `arrow-${c.slice(1)}`;
  const nodeTitle = (n: MapNode) => {
    if (n.kind === 'gap') return `${runName(n.runs[0])}: aradaki ${n.gapClicks} tık gösterilmiyor`;
    const who = n.runs.length ? `Ziyaret eden: ${n.runs.map(runName).join(', ')}` : 'Reddedilen öneri: hiçbir seçili ajan gitmedi';
    const out = n.outside ? ` · +${n.outside} yaklaştıran bağlantı ilk 10'un dışında` : '';
    const stuck = n.stuck ? ` · Burada tıkandı: ${n.stuck.map(runName).join(', ')}` : '';
    const ended = n.ended ? ` · Oyunu burada kaybetti: ${n.ended.map(runName).join(', ')}` : '';
    return `${titles[n.page!]} · hedefe uzaklık ${n.d} · ${who}${stuck}${ended}${out}`;
  };
  // Text equivalent of the map: the boxes of each column, nearest-to-start first.
  const columns = $derived(Array.from({ length: map.cols }, (_, c) => ({
    label: colLabel(c),
    nodes: map.nodes.filter((n) => n.col === c).sort((a, b) => a.row - b.row),
  })));
</script>

<!-- focusable so that keyboard users can scroll a map wider than the card (WCAG 2.1.1, scrollable region) -->
<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<div class="scroll" bind:clientWidth={available} role="region" aria-label="Görev haritası, yatay kaydırılabilir" tabindex="0">
  <svg width={layout.width} height={layout.height} viewBox={`0 0 ${layout.width} ${layout.height}`} role="img"
    aria-label="Görev haritası: sütunlar hedefe uzaklık; ajanların rotaları ve reddedilen öneriler. Metin karşılığı haritanın altında.">
    <defs>
      {#each [...colors.values(), '#8a9aa3'] as c (c)}
        <marker id={markerId(c)} viewBox="0 0 8 8" refX="8" refY="4" markerWidth="5" markerHeight="5" orient="auto">
          <path d="M0 0 L8 4 L0 8 z" fill={c} />
        </marker>
      {/each}
    </defs>

    {#each Array.from({ length: map.cols }, (_, c) => c) as c (c)}
      <rect class={['colbg', { target: c === map.cols - 1 }]} x={layout.colX[c] - 7} y={4} width={layout.boxW + 14} height={layout.height - 8} rx="10" />
      <text class={['colhead', { target: c === map.cols - 1 }]} x={layout.colX[c] + layout.boxW / 2} y={23} text-anchor="middle">{colLabel(c)}</text>
    {/each}

    {#each lines as l (l.key)}
      {#if l.run === null}
        <path class={['rejected-edge', { dim: only !== null }]} d={roundedPath(l.points)} marker-end={`url(#${markerId('#8a9aa3')})`} />
      {:else}
        <path class={['edge', { dim: dim([l.run]) }]} d={roundedPath(l.points)} stroke={colors.get(l.run)}
          marker-end={`url(#${markerId(colors.get(l.run)!)})`} />
        <path class="hit" role="presentation" d={roundedPath(l.points)} onpointerenter={() => (pointed = l.run)}
          onpointerleave={() => (pointed = null)}><title>{runName(l.run)}</title></path>
      {/if}
    {/each}

    {#each map.nodes as n (n.key)}
      <g class={['node', n.kind, { dim: dim(n.runs), stuck: n.stuck, start: n.page === start, target: n.page === target }]} transform={`translate(${x(n)} ${y(n)})`}>
        <title>{nodeTitle(n)}</title>
        <rect width={layout.boxW} height={H} rx="8" />
        {#if n.kind === 'gap'}
          <circle cx="13" cy={H / 2} r="4.5" fill={colors.get(n.runs[0])} />
          <text x="24" y={H / 2 + 4.5}>… {n.gapClicks} tık</text>
        {:else}
          {#each n.runs as r, j (r)}<circle cx={11 + j * 9} cy={H / 2} r="4.5" fill={colors.get(r)} />{/each}
          <text x={textX(n)} y={note(n) ? H / 2 - 2 : H / 2 + 4.5}>{label(n)}</text>
          {#each failed(n) as r, j (r)}<circle cx={textX(n) + 4 + j * 9} cy={H / 2 + 9.5} r="3.5" fill={colors.get(r)} />{/each}
          {#if note(n)}<text class={['outside', { fail: n.stuck || n.ended }]} x={textX(n) + failed(n).length * 9 + (failed(n).length ? 3 : 0)} y={H / 2 + 13}>{note(n)}</text>{/if}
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
  .node .outside, .node.target .outside { font-size: 10.5px; font-weight: 500; fill: var(--muted); }
  .node .outside.fail { fill: var(--brick); font-weight: 700; }
  .node.stuck rect { stroke: var(--brick); stroke-width: 2; fill: #fdf5f1; }
  .hit { fill: none; stroke: transparent; stroke-width: 10; pointer-events: stroke; }
  .edge, .rejected-edge, .node { transition: opacity 0.12s; }
  .dim { opacity: 0.18; }
</style>
