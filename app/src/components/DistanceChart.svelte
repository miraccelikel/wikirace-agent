<script lang="ts">
  // The whole games, hidden clicks included: distance to the target after every click, one stepped line per agent.
  // Pointing shows the pages at that click; a click moves the map's replay there.
  import type { LineId } from '../lib/compare';
  import type { RunId, Trace } from '../lib/data/types';
  import { routeDistances } from '../lib/failure';
  import { runName } from '../lib/names';

  let { inputs, titles, colors, cursor, onseek, focus = null }: {
    inputs: { run: RunId; trace: Trace }[]; titles: string[]; colors: Map<LineId, string>; cursor: number | null; onseek: (click: number) => void;
    focus?: RunId | null;
  } = $props();

  const H = 168;
  const [L, R, T, B] = [64, 18, 12, 26];
  let width = $state(0);
  const series = $derived(inputs.map((i) => ({ ...i, d: routeDistances(i.trace) })));
  const maxX = $derived(Math.max(...inputs.map((i) => i.trace.path.length - 1), 1));
  const maxD = $derived(Math.max(...series.flatMap((s) => s.d.map((d) => d ?? 0)), 1));
  const x = (c: number) => L + (c / maxX) * Math.max(width - L - R, 1);
  const y = (d: number) => T + (1 - d / maxD) * (H - T - B);
  const ticks = $derived.by(() => {
    const step = [1, 2, 5, 10, 20, 25].find((s) => maxX / s <= Math.max(2, (width - L - R) / 60)) ?? 50;
    return Array.from({ length: Math.floor(maxX / step) + 1 }, (_, i) => i * step);
  });
  /** Agents at the same distance would hide each other, so their lines sit side by side. */
  const shift = (i: number) => (i - (series.length - 1) / 2) * 3;
  const line = (ds: (number | undefined)[], i: number) => {
    let out = '';
    ds.forEach((d, c) => {
      if (d === undefined || d < 0) return;
      out += out ? ` H ${x(c)} V ${y(d) + shift(i)}` : `M ${x(c)} ${y(d) + shift(i)}`;
    });
    return out;
  };

  let over = $state<number | null>(null);
  const at = (e: PointerEvent | MouseEvent) => {
    const box = (e.currentTarget as SVGElement).getBoundingClientRect();
    return Math.min(maxX, Math.max(0, Math.round(((e.clientX - box.left - L) / Math.max(width - L - R, 1)) * maxX)));
  };
  const mark = $derived(over ?? (cursor === null ? null : Math.round(cursor)));
</script>

<figure>
  <figcaption><b>Hedefe uzaklık, tık tık</b> <span>Çizgi aşağı indikçe ajan hedefe yaklaşır. Haritada gizlenen tıklar da burada.</span></figcaption>
  <div class="plot" bind:clientWidth={width}>
    <!-- the replay slider above the map does the same from the keyboard; the routes below carry the text -->
    <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
    <svg {width} height={H} role="img" aria-label={`Hedefe uzaklık grafiği: ${series.map((s) => `${runName(s.run)} ${s.trace.path.length - 1} tık, ${s.trace.ok ? 'hedefe ulaştı' : 'ulaşamadı'}`).join('; ')}`}
      onpointermove={(e) => (over = at(e))} onpointerleave={() => (over = null)} onclick={(e) => onseek(at(e))}>
      {#each Array.from({ length: maxD + 1 }, (_, d) => d) as d (d)}
        <line class={['grid', { goal: d === 0 }]} x1={L} x2={width - R} y1={y(d)} y2={y(d)} />
        {#if maxD <= 6 || d % 2 === 0}<text class={['ylab', { goal: d === 0 }]} x={L - 10} y={y(d) + 4} text-anchor="end">{d === 0 ? 'Hedef' : `${d} tık`}</text>{/if}
      {/each}
      {#each ticks as t (t)}<text class="xlab" x={x(t)} y={H - 7} text-anchor="middle">{t}</text>{/each}
      {#if mark !== null}<line class="cross" x1={x(mark)} x2={x(mark)} y1={T - 4} y2={H - B + 4} />{/if}
      {#each series as s, i (s.run)}
        {@render curve(s.run, line(s.d, i), i, s.d[s.d.length - 1], s.d.length - 1)}
      {/each}
      {#if mark !== null}
        {#each series as s, i (s.run)}
          {#if s.d[mark] !== undefined}<circle cx={x(mark)} cy={y(s.d[mark]!) + shift(i)} r="4.5" style:fill={colors.get(s.run)} class="dot" />{/if}
        {/each}
      {/if}
    </svg>
    {#if over !== null}
      <div class="tip" style:left={`${Math.min(Math.max(x(over), 120), Math.max(width - 120, 120))}px`}>
        <b>{over}. tık</b>
        {#each series as s (s.run)}
          {#if over < s.trace.path.length}<div><i style:background={colors.get(s.run)}></i>{titles[s.trace.path[over]]} · {s.d[over] === 0 ? 'hedef' : `${s.d[over] ?? '?'} tık kaldı`}</div>{/if}
        {/each}
      </div>
    {/if}
  </div>
</figure>

{#snippet curve(run: RunId, d: string, i: number, end: number | undefined, last: number)}
  <g class={{ dim: focus !== null && focus !== run }}>
    <path class="curve" {d} style:stroke={colors.get(run)} />
    {#if end !== undefined}<circle class="dot" cx={x(last)} cy={y(end) + shift(i)} r="5" style:fill={colors.get(run)} />{/if}
  </g>
{/snippet}

<style>
  figure { margin: 1.1rem 0 0; padding-top: 1rem; border-top: 1px solid var(--line); }
  figcaption { font-size: 0.86rem; margin-bottom: 0.4rem; }
  figcaption span { color: var(--muted); margin-left: 0.4rem; }
  .plot { position: relative; }
  svg { display: block; cursor: crosshair; font-family: var(--sans); touch-action: pan-y; }
  .grid { stroke: var(--line); }
  .grid.goal { stroke: var(--goal); stroke-width: 1.5; }
  .xlab, .ylab { font-size: 11.5px; fill: var(--muted); font-variant-numeric: tabular-nums; }
  .ylab.goal { fill: var(--goal); font-weight: 700; }
  .curve { fill: none; stroke-width: 2; stroke-linejoin: round; }
  .dot { stroke: var(--card); stroke-width: 2; }
  .cross { stroke: var(--control); stroke-dasharray: 3 3; }
  .dim { opacity: 0.2; }
  .tip { position: absolute; bottom: 100%; transform: translate(-50%, 0.6rem); background: var(--card); box-shadow: var(--shadow-high); border: 1px solid var(--line); border-radius: 10px;
    padding: 0.45rem 0.7rem; font-size: 0.82rem; pointer-events: none; z-index: 3; width: max-content; max-width: 240px; }
  .tip i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 0.4rem; }
</style>
