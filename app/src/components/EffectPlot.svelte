<script lang="ts">
  // SPL differences as points with their 95% intervals around a zero line.
  import { EFFECTS } from '../lib/research';

  const [MIN, MAX] = [-0.02, 0.08];
  const TICKS = [-0.02, 0, 0.02, 0.04, 0.06, 0.08];
  const x = (v: number) => `${(100 * (v - MIN)) / (MAX - MIN)}%`;
  const label = (v: number) => (v === 0 ? '0' : `${v > 0 ? '+' : '−'}${Math.abs(v).toLocaleString('tr-TR', { minimumFractionDigits: 2 })}`);
</script>

<figure>
  <figcaption>SPL farkı ve %95 güven aralığı. Aralık sıfırı içeriyorsa iki ajan birbirinden ayırt edilemiyor demektir.</figcaption>
  {#each EFFECTS as e (e.name)}
    <div class="row">
      <div class="name"><b>{e.name}</b><span>{e.set}</span></div>
      <div class="plot" aria-hidden="true">
        {#each TICKS as t (t)}<i class={['tick', { zero: t === 0 }]} style:left={x(t)}></i>{/each}
        <i class="range" style:left={x(e.low)} style:width={`calc(${x(e.high)} - ${x(e.low)})`}></i>
        <i class="point" style:left={x(e.value)}></i>
      </div>
      <div class="value"><b>{e.text}</b><span>{e.range}</span></div>
    </div>
  {/each}
  <div class="row axis" aria-hidden="true">
    <div class="plot">{#each TICKS as t (t)}<span style:left={x(t)}>{label(t)}</span>{/each}</div>
  </div>
</figure>

<style>
  figure { margin: 0 0 1.2rem; background: var(--inset); border-radius: 12px; padding: 1.1rem 1.3rem 0.8rem; }
  figcaption { color: var(--muted); font-size: 0.86rem; margin-bottom: 0.7rem; }
  .row { display: grid; grid-template-columns: 13.5rem minmax(0, 1fr) 9rem; gap: 1.4rem; align-items: center; }
  .name, .value { display: grid; font-size: 0.92rem; }
  .name span, .value span { color: var(--muted); font-size: 0.82rem; }
  .value { font-variant-numeric: tabular-nums; }
  .plot { position: relative; height: 52px; }
  .plot i { position: absolute; }
  .tick { top: 0; bottom: 0; width: 1px; background: var(--line); }
  .tick.zero { width: 2px; margin-left: -0.5px; background: var(--control); }
  .range { top: 50%; height: 4px; margin-top: -2px; border-radius: 2px; background: var(--accent); }
  .point { top: 50%; width: 14px; height: 14px; margin: -7px 0 0 -7px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 0 2px var(--inset); }
  .axis .plot { grid-column: 2; height: 1.4rem; }
  .axis span { position: absolute; transform: translateX(-50%); font-size: 0.76rem; color: var(--muted); white-space: nowrap; }
  @media (max-width: 760px) {
    .row { grid-template-columns: minmax(0, 1fr) auto; gap: 0.2rem 1rem; margin-bottom: 0.6rem; }
    .row .plot { grid-column: 1 / -1; grid-row: 2; height: 34px; margin: 0 0.9rem; }
    .axis { margin: 0; }
  }
</style>
