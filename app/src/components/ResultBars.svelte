<script lang="ts">
  // "Her 100 görevde ne oluyor?": stacked bars of recorded outcome shares, with SPL beside them.
  import { OUTCOME_COLORS, OUTCOME_NAMES, type BarRow, type Outcome } from '../lib/compare';
  import { formatNumber } from '../lib/names';

  let { rows, setLabel, source, caption }: { rows: BarRow[]; setLabel: string; source: string; caption: string } = $props();

  const keys = Object.keys(OUTCOME_NAMES) as (keyof Outcome)[];
  const anyHighlight = $derived(rows.some((r) => r.highlight));
  const pct = (x: number) => formatNumber(x, 1);
</script>

<figure class="bars">
  <figcaption>
    <span class="set">{setLabel}</span>
    <span class="cap">{caption}</span>
  </figcaption>
  <div class="head" aria-hidden="true"><span></span><span>Her 100 görevde</span><span class="spl">SPL</span></div>
  {#each rows as r (r.id)}
    <div class={['row', { faded: anyHighlight && !r.highlight }]}>
      <div class="name">{r.name}{#if r.note}<small>{r.note}</small>{/if}</div>
      <div class="bar" role="img"
        aria-label={`${r.name}: ${keys.map((k) => `${OUTCOME_NAMES[k]} ${pct(r.outcome[k])}`).join(', ')}`}>
        {#each keys as k (k)}
          {#if r.outcome[k] > 0}
            <span class={['seg', k]} style:flex-grow={r.outcome[k]} style:background={OUTCOME_COLORS[k]}
              title={`${r.name} · ${OUTCOME_NAMES[k]}: ${pct(r.outcome[k])} görev / 100`}>
              {#if r.outcome[k] >= 7 && !(anyHighlight && !r.highlight)}{pct(r.outcome[k])}{/if}
            </span>
          {/if}
        {/each}
      </div>
      <div class="spl">{formatNumber(r.spl, 3)}</div>
    </div>
  {/each}
  <p class="src">Kaynak: {source}</p>
  <details>
    <summary>Tablo olarak göster</summary>
    <table>
      <caption>{setLabel} · her 100 görevde</caption>
      <thead>
        <tr><th scope="col">Ajan</th>{#each keys as k (k)}<th scope="col">{OUTCOME_NAMES[k]}</th>{/each}<th scope="col">SPL</th></tr>
      </thead>
      <tbody>
        {#each rows as r (r.id)}
          <tr><th scope="row">{r.name}{r.note ? ` (${r.note})` : ''}</th>{#each keys as k (k)}<td>{pct(r.outcome[k])}</td>{/each}
            <td>{formatNumber(r.spl, 3)}</td></tr>
        {/each}
      </tbody>
    </table>
  </details>
</figure>

<style>
  .bars { margin: 0; }
  figcaption { display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: baseline; margin-bottom: 0.6rem; }
  .set { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #fff; background: var(--navy);
    padding: 0.15rem 0.5rem; border-radius: 5px; }
  .cap { font-weight: 600; }
  .head, .row { display: grid; grid-template-columns: 13rem minmax(0, 1fr) 4rem; gap: 0.8rem; align-items: center; }
  .head { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 700; margin-bottom: 0.2rem; }
  .row { padding: 0.3rem 0; }
  .bar { transition: opacity 0.15s; }
  .row.faded .bar { opacity: 0.4; }
  .row.faded .name, .row.faded .spl { font-weight: 500; color: var(--muted); }
  .name { font-weight: 600; font-size: 0.92rem; display: flex; flex-direction: column; }
  .name small { font-weight: 400; color: var(--muted); font-size: 0.76rem; }
  .bar { display: flex; gap: 2px; height: 26px; }
  .seg { display: flex; align-items: center; justify-content: center; font-size: 0.75rem; font-weight: 600; color: #fff; min-width: 2px;
    flex-basis: 0; }
  .seg:first-child { border-radius: 4px 0 0 4px; }
  .seg:last-child { border-radius: 0 4px 4px 0; }
  .seg.longer { color: var(--navy); }
  .spl { text-align: right; font-variant-numeric: tabular-nums; font-weight: 700; }
  .head .spl { font-weight: 700; }
  .src { color: var(--muted); font-size: 0.78rem; margin: 0.4rem 0 0.2rem; }
  details { font-size: 0.85rem; }
  summary { cursor: pointer; color: var(--teal); font-weight: 600; }
  table { border-collapse: collapse; margin-top: 0.5rem; width: 100%; }
  caption { text-align: left; color: var(--muted); font-size: 0.78rem; padding-bottom: 0.3rem; }
  th, td { border-bottom: 1px solid var(--line); padding: 0.3rem 0.5rem; text-align: right; }
  th:first-child { text-align: left; }
  @media (max-width: 700px) { .head, .row { grid-template-columns: 1fr 3.5rem; } .head span:first-child { display: none; }
    .name { grid-column: 1 / -1; } }
</style>
