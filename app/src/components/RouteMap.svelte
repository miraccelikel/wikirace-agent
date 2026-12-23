<script lang="ts">
  // Single-task map, drawn like a metro map: one column per true distance to the target, one line per agent, a
  // dashed one for a shortest route, and on request the proposals the agents did not take. During a replay (at) only the part played so far is lit and a marker per
  // agent moves along its line. Positions come from maplayout.ts.
  import type { LineId, MapNode, RouteMap } from '../lib/compare';
  import { BOX_H as H, layoutMap, pointAlong, roundedPath, type Point } from '../lib/maplayout';
  import { lineName } from '../lib/names';

  let { map, titles, colors, start, target, focus = null, at = null, zoom = 1, selected = null, onselect }: {
    map: RouteMap; titles: string[]; colors: Map<LineId, string>; start: number; target: number; focus?: LineId | null;
    at?: number | null; zoom?: number; selected?: string | null; onselect: (key: string | null) => void;
  } = $props();

  let available = $state(0);
  const layout = $derived(layoutMap(map, available || undefined));
  const byKey = $derived(new Map(map.nodes.map((n) => [n.key, n])));
  const x = (n: MapNode) => layout.colX[n.col];
  const y = (n: MapNode) => layout.rowY[n.row];
  // Lines to proposals first, then the routes, so the grey ones never cover a route.
  const lines = $derived([...layout.lines].sort((a, b) => Number(a.run !== null) - Number(b.run !== null)));
  const runs = $derived(Object.keys(map.stops) as LineId[]);

  // Pointing at a line singles out its agent; the screen can do the same from outside (focus).
  let pointed = $state<LineId | null>(null);
  const only = $derived(pointed ?? focus);
  /** Whether an agent has reached a box by now (always, outside a replay). */
  const reached = (run: LineId, key: string) => at === null || (byKey.get(key)?.steps[run] ?? Infinity) <= Math.ceil(at);
  const dimNode = (n: MapNode) =>
    (only !== null && !n.runs.includes(only)) || (at !== null && n.page !== target && !n.runs.some((r) => reached(r, n.key)));

  /** Where an agent's marker is: pinned to the top edge of its box, or on the line to the next one. */
  function marker(run: LineId, t: number): Point {
    const stops = map.stops[run]!;
    const i = Math.min(Math.floor(t), stops.length - 1);
    const pin = (key: string): Point => {
      const n = byKey.get(key)!;
      return [x(n) + layout.boxW - 16 - n.runs.indexOf(run) * 18, y(n)];
    };
    const next = stops[i + 1];
    if (!next || next === stops[i]) return pin(stops[i]);
    const line = layout.lines.find((l) => l.run === run && l.from === stops[i] && l.to === next);
    return pointAlong([pin(stops[i]), ...(line?.points ?? []), pin(next)], t - i);
  }

  const tokens = $derived(at === null ? [] : runs.map((run) => ({ run, p: marker(run, at) })));

  /** On a page several agents visited, the dots of those the second line is about. */
  const failed = (n: MapNode) => (n.runs.length > 1 ? (n.stuck ?? n.ended ?? []) : []);
  const textX = (n: MapNode) => (n.runs.length ? 11 + n.runs.length * 7 : 12); // after the agents' bars
  const subX = (n: MapNode) => textX(n) + (failed(n).length ? failed(n).length * 10 + 2 : 0);
  /** Second line of a box: the click it was reached with, then what happened there. */
  const note = (n: MapNode) => {
    const agents = n.runs.filter((r) => r !== 'best');
    if (!agents.length && n.runs.length) return `en kısa yol · ${n.steps.best}. tık`;
    const steps = [...new Set(agents.map((r) => n.steps[r]))];
    const when = n.page === start ? 'başlangıç' : steps.length === 1 ? `${steps[0]}. tık` : '';
    const what = n.stuck ? 'burada tıkandı' : n.ended ? 'oyun burada bitti' : n.outside ? `+${n.outside} ilk 10 dışında` : '';
    const both = [when, what].filter(Boolean).join(' · ');
    return what && both.length * 5.9 > layout.boxW - subX(n) - 6 ? what : both; // a narrow box keeps what happened
  };
  /** The title cut to the characters that fit into its box (about 7 px each at this size). */
  const label = (n: MapNode) => {
    const s = titles[n.page!];
    const fit = Math.floor((layout.boxW - textX(n) - 9) / 7.2);
    return s.length > fit ? `${s.slice(0, fit - 1).trimEnd()}…` : s;
  };
  const colLabel = (c: number) => (map.maxD - c === 0 ? 'Hedef' : `${map.maxD - c} tık uzakta`);
  const markerId = (run: LineId | null) => `arrow-${run ?? 'other'}`;
  const nodeTitle = (n: MapNode) => {
    if (n.kind === 'gap') return `${lineName(n.runs[0])}: aradaki ${n.gapClicks} tık gösterilmiyor`;
    const agents = n.runs.filter((r) => r !== 'best');
    const who = [agents.length ? `Ziyaret eden: ${agents.map((r) => `${lineName(r)} (${n.steps[r]}. tık)`).join(', ')}` : '',
      n.steps.best === undefined ? '' : `En kısa yolun ${n.steps.best}. tıkı`, n.runs.length ? '' : 'Seçilmeyen öneri: hiçbir seçili ajan gitmedi'].filter(Boolean).join(' · ');
    const out = n.outside ? ` · +${n.outside} yaklaştıran bağlantı ilk 10'un dışında` : '';
    const stuck = n.stuck ? ` · Burada tıkandı: ${n.stuck.map(lineName).join(', ')}` : '';
    const ended = n.ended ? ` · Oyunu burada kaybetti: ${n.ended.map(lineName).join(', ')}` : '';
    return `${titles[n.page!]} · hedefe uzaklık ${n.d} · ${who}${stuck}${ended}${out}`;
  };
  const choose = (n: MapNode) => onselect(selected === n.key ? null : n.key);
  // Text equivalent of the map: the boxes of each column, nearest-to-start first.
  const columns = $derived(Array.from({ length: map.cols }, (_, c) => ({
    label: colLabel(c),
    nodes: map.nodes.filter((n) => n.col === c).sort((a, b) => a.row - b.row),
  })));

  // Dragging the background moves a map wider or taller than its frame.
  let frame: HTMLElement | undefined = $state();
  let grab: { x: number; y: number; left: number; top: number } | null = null;
  function down(e: PointerEvent): void {
    if (!frame || e.pointerType !== 'mouse' || e.button !== 0 || (e.target as Element).closest('.node')) return;
    grab = { x: e.clientX, y: e.clientY, left: frame.scrollLeft, top: frame.scrollTop };
    frame.setPointerCapture(e.pointerId);
  }
  function move(e: PointerEvent): void {
    if (!grab || !frame) return;
    frame.scrollTo(grab.left + grab.x - e.clientX, grab.top + grab.y - e.clientY);
  }
</script>

<!-- focusable so that keyboard users can scroll a map wider than the card (WCAG 2.1.1, scrollable region) -->
<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
<div class={['scroll', { zoomed: zoom > 1 }]} bind:clientWidth={available} bind:this={frame} role="region" aria-label="Görev haritası, kaydırılabilir" tabindex="0"
  onpointerdown={down} onpointermove={move} onpointerup={() => (grab = null)} onpointercancel={() => (grab = null)}>
  <svg width={layout.width * zoom} height={layout.height * zoom} viewBox={`0 0 ${layout.width} ${layout.height}`} role="group"
    aria-label="Görev haritası: sütunlar hedefe uzaklık, çizgiler ajanların rotaları. Metin karşılığı haritanın altında.">
    <defs>
      {#each [...runs, null] as r (r)}
        <marker id={markerId(r)} viewBox="0 0 12 12" refX="7" refY="6" markerWidth={r ? 12 : 9} markerHeight={r ? 12 : 9} markerUnits="userSpaceOnUse" orient="auto">
          <path d="M1 1 L11 6 L1 11 L3.5 6 z" style:fill={r ? colors.get(r) : 'var(--control)'} />
        </marker>
      {/each}
    </defs>

    {#each Array.from({ length: map.cols }, (_, c) => c) as c (c)}
      <!-- the nearer a column is to the target, the greener it gets -->
      <rect class="colbg" x={layout.colX[c] - 9} y={2} width={layout.boxW + 18} height={layout.height - 4} rx="14"
        style:fill={`color-mix(in oklab, var(--goal-soft) ${Math.round((100 * c) / Math.max(map.cols - 1, 1))}%, var(--inset))`} />
      <text class={['colhead', { target: c === map.cols - 1 }]} x={layout.colX[c] + layout.boxW / 2} y={27} text-anchor="middle">{colLabel(c)}</text>
    {/each}

    {#each lines as l (l.key)}
      {#if l.run === null}
        <path class={['rejected-edge', { dim: only !== null || at !== null }]} d={roundedPath(l.points)} marker-end={`url(#${markerId(null)})`} />
      {:else}
        <g class={{ dim: (only !== null && only !== l.run) || !reached(l.run, l.to) }}>
          <path class="casing" d={roundedPath(l.points)} />
          <path class={['edge', { best: l.run === 'best' }]} d={roundedPath(l.points)} style:stroke={colors.get(l.run)} marker-end={`url(#${markerId(l.run)})`} />
        </g>
        <path class="hit" role="presentation" d={roundedPath(l.points)} onpointerenter={() => (pointed = l.run)}
          onpointerleave={() => (pointed = null)}><title>{lineName(l.run)}</title></path>
      {/if}
    {/each}

    {#each map.nodes as n (n.key)}
      <g class={['node', n.kind, { dim: dimNode(n), stuck: n.stuck, start: n.page === start, target: n.page === target, selected: n.key === selected }]}
        transform={`translate(${x(n)} ${y(n)})`} role="button" tabindex="0" aria-pressed={n.key === selected} aria-label={nodeTitle(n)}
        onclick={() => choose(n)} onkeydown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); choose(n); } }}>
        <title>{nodeTitle(n)}</title>
        <rect class="box" width={layout.boxW} height={H} rx="11" />
        {#each n.runs as r, j (r)}<rect x={8 + j * 7} y="10" width="4" height={H - 20} rx="2" style:fill={colors.get(r)} />{/each}
        {#if n.kind === 'gap'}
          <text x={textX(n)} y={H / 2 - 2}>… {n.gapClicks} tık</text>
          <text class="sub" x={textX(n)} y={H / 2 + 14}>sayfaları gör</text>
        {:else}
          {#each failed(n) as r, j (r)}<circle cx={textX(n) + 4 + j * 10} cy={H / 2 + 10} r="4" style:fill={colors.get(r)} />{/each}
          <text x={textX(n)} y={note(n) ? H / 2 - 2 : H / 2 + 4.5}>{label(n)}</text>
          {#if note(n)}<text class={['sub', { fail: n.stuck || n.ended }]} x={subX(n)} y={H / 2 + 14}>{note(n)}</text>{/if}
        {/if}
      </g>
    {/each}

    {#if at !== null}
      {#each tokens as k (k.run)}
        <circle class="token" cx={k.p[0]} cy={k.p[1]} r="8" style:fill={colors.get(k.run)} />
      {/each}
    {/if}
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
  .scroll { overflow: auto; cursor: grab; border-radius: 14px; }
  .scroll:active { cursor: grabbing; }
  .scroll.zoomed { max-height: 78vh; }
  .text { font-size: 0.85rem; margin-top: 0.7rem; }
  .text summary { cursor: pointer; color: var(--accent); font-weight: 600; }
  .text dt { font-weight: 700; margin-top: 0.5rem; }
  .text dd { margin: 0.1rem 0 0 1rem; }
  svg { display: block; font-family: var(--sans); user-select: none; }
  .colhead { font-size: 13px; font-weight: 700; fill: var(--muted); }
  .colhead.target { fill: var(--goal); }
  .casing { fill: none; stroke: var(--card); stroke-width: 6; }
  .edge { fill: none; stroke-width: 3; }
  .edge.best { stroke-dasharray: 8 5; }
  .rejected-edge { fill: none; stroke: var(--control); stroke-width: 1.5; stroke-dasharray: 2 4; stroke-linecap: round; }
  .node { cursor: pointer; }
  .node .box { fill: var(--card); stroke: var(--line); stroke-width: 1.2; }
  .node:hover .box { stroke: var(--accent); }
  .node text { font-size: 13px; fill: var(--ink); font-weight: 600; }
  .node text.sub { font-size: 11px; font-weight: 500; fill: var(--muted); }
  .node text.sub.fail { fill: var(--fail); font-weight: 700; }
  .node.start .box { stroke: var(--ink); stroke-width: 1.8; }
  .node.target .box { stroke: var(--goal); stroke-width: 2; }
  .node.target text:not(.sub) { fill: var(--goal); }
  .node.rejected .box { fill: transparent; stroke: var(--control); stroke-dasharray: 3 4; }
  .node.rejected text { fill: var(--muted); font-weight: 500; }
  .node.gap .box { stroke: var(--control); stroke-dasharray: 3 4; }
  .node.stuck .box { stroke: var(--fail); stroke-width: 2; fill: var(--fail-soft); }
  .node.selected .box { stroke: var(--accent); stroke-width: 3; }
  .node:focus-visible { outline: none; }
  .node:focus-visible .box { stroke: var(--accent); stroke-width: 3; }
  .token { stroke: var(--card); stroke-width: 3; }
  .hit { fill: none; stroke: transparent; stroke-width: 12; pointer-events: stroke; }
  g, .rejected-edge { transition: opacity 0.18s; }
  .dim { opacity: 0.16; }
</style>
