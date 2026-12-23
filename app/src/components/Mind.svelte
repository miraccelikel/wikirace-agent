<script lang="ts">
  // "Ajanın aklı": the ten candidates with ranker score, Bilge similarity and (on request) true distance, then the
  // decision card. Everything comes from the recorded decision point.
  import type { RunId, TracePoint } from '../lib/data/types';
  import { formatNumber, RANKER } from '../lib/names';
  import { chosenIndex, decisionNumbers, explain } from '../lib/watch';

  let { point, run, titles, index, showD, ontoggle }: {
    point: TracePoint; run: RunId; titles: string[]; index: number; showD: boolean; ontoggle: () => void;
  } = $props();

  const chosen = $derived(chosenIndex(point));
  const agree = $derived(point.a === -1);
  const scores = $derived(point.r.map((x) => x ?? 0));
  const lo = $derived(Math.min(...scores));
  const hi = $derived(Math.max(...scores));
  const width = (x: number | null) => (x === null ? 0 : 6 + (94 * (x - lo)) / (hi - lo || 1));
  const num = (x: number | null, digits: number) => (x === null ? 'kayıt yok' : formatNumber(x, digits).replace('-', '−'));
  const n = $derived(decisionNumbers(point));
  const lines = $derived(explain(point, run, titles, showD));
  const dClass = (x: number) => (point.d === undefined ? '' : x < point.d ? 'closer' : x > point.d ? 'farther' : 'same');
</script>

<aside class="card mind" aria-label="Ajanın aklı">
  <div class="top">
    <div>
      <div class="eyebrow">Ajanın aklı</div>
      <h2>Karar {index + 1} · {agree ? 'anlaşma' : 'anlaşmazlık'}{showD && point.d !== undefined ? ` · gerçek d = ${point.d}` : ''}</h2>
    </div>
    <button class={['btn', { on: showD }]} aria-pressed={showD} onclick={ontoggle}>
      {showD ? 'Gerçek uzaklıkları gizle' : 'Gerçek uzaklıkları göster'}
    </button>
  </div>

  <table>
    <thead>
      <tr><th scope="col">#</th><th scope="col">Aday</th><th scope="col">Sıralayıcı</th><th scope="col">Bilge</th>
        <th scope="col" title="Hedefe gerçek uzaklık">d</th></tr>
    </thead>
    <tbody>
      {#each point.k as v, i (i)}
        <tr class={{ chosen: i === chosen, proposal: i !== chosen && (i === 0 || i === point.a1) }}>
          <td class="rank">{i + 1}</td>
          <td class="title">
            <span class="t">{titles[v]}</span>{#if i === chosen}<span class="sr-only"> (seçilen)</span>{/if}
            {#if i === 0}<span class="tag ranker">{RANKER}</span>{/if}
            {#if i === point.a1}<span class="tag bilge">Bilge</span>{/if}
          </td>
          <td class="score"><span class="bar" style:width={`${width(point.r[i]) * 0.5}px`}></span>{num(point.r[i], 2)}</td>
          <td class={{ sim: true, best: i === point.a1 }}>{num(point.b[i], 3)}</td>
          <td class={['d', showD && point.dk ? dClass(point.dk[i]) : 'hidden']}>
            {#if showD && point.dk}{point.dk[i]}{:else}<span aria-label="gizli">·</span>{/if}
          </td>
        </tr>
      {/each}
    </tbody>
  </table>

  <div class="decision">
    {#if agree}
      <div class="dh"><span class="eyebrow">Karar</span><span class="choice agree">Anlaşma, politika çağrılmadı</span></div>
    {:else}
      <div class="dh"><span class="eyebrow">Karar</span>
        <span class={['choice', { bilge: point.a === 1 }]}>{point.a === 1 ? "Bilge'ye geç" : 'Sıralayıcıda kal'}</span></div>
    {/if}
    {#each lines as line, i (i)}<p>{line}</p>{/each}
    {#if !agree}
      <dl class="nums">
        <div><dt>Sıralayıcı puan farkı</dt><dd>{num(n.rankerGap, 2)}</dd></div>
        <div><dt>Bilge farkı</dt><dd>{num(n.bilgeGap, 3)}</dd></div>
        <div><dt>Tahmini kalan</dt><dd>{n.estimate === null ? 'kayıt yok' : `${num(n.estimate, 2)} tık`}</dd></div>
      </dl>
    {/if}
  </div>
</aside>

<style>
  .mind { padding: 1.3rem 1.3rem 1.1rem; min-width: 0; }
  .top { display: flex; justify-content: space-between; align-items: flex-start; gap: 0.8rem; flex-wrap: wrap; }
  .top .eyebrow { color: var(--accent); }
  h2 { margin: 0.2rem 0 0; font-family: var(--sans); font-size: 1.05rem; }
  .btn.on { background: var(--strong); border-color: var(--strong); color: var(--on-strong); }
  table { width: 100%; border-collapse: separate; border-spacing: 0 2px; margin-top: 0.9rem; font-size: 0.86rem; table-layout: fixed; }
  th { text-align: left; font-size: 0.7rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); padding: 0 0.4rem 0.4rem;
    border-bottom: 1px solid var(--line); }
  th:nth-child(1) { width: 1.8rem; } th:nth-child(3) { width: 6.4rem; } th:nth-child(4) { width: 3.6rem; } th:nth-child(5) { width: 2.4rem; }
  td { padding: 0.38rem 0.4rem; vertical-align: middle; }
  tr.proposal td { background: var(--inset); }
  tr.chosen td { background: var(--accent-soft); box-shadow: inset 0 1.5px 0 var(--accent), inset 0 -1.5px 0 var(--accent); font-weight: 600; }
  tr.chosen td:first-child { box-shadow: inset 1.5px 1.5px 0 var(--accent), inset 0 -1.5px 0 var(--accent); border-radius: 8px 0 0 8px; }
  tr.chosen td:last-child { box-shadow: inset -1.5px 1.5px 0 var(--accent), inset 0 -1.5px 0 var(--accent); border-radius: 0 8px 8px 0; }
  .rank { color: var(--muted); }
  .title { display: flex; align-items: center; gap: 0.35rem; min-width: 0; }
  .t { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .tag { flex: none; font-size: 0.68rem; font-weight: 700; padding: 1px 6px; border-radius: 4px; }
  .tag.ranker { background: var(--strong); color: var(--on-strong); }
  .tag.bilge { background: var(--accent); color: var(--on-accent); }
  .score { color: var(--muted); font-size: 0.78rem; white-space: nowrap; }
  .bar { display: inline-block; height: 8px; border-radius: 4px; background: var(--control); margin-right: 0.35rem; vertical-align: middle; }
  .sim.best { font-weight: 700; }
  .d { font-weight: 700; text-align: center; }
  .d.hidden { color: var(--muted); }
  .d.closer { color: var(--goal); }
  .d.farther { color: var(--fail); }
  .d.same { color: var(--muted); }
  .decision { margin-top: 0.9rem; border-radius: 12px; background: var(--inset); padding: 0.9rem 1rem; }
  .dh { display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; margin-bottom: 0.4rem; }
  .choice { font-weight: 700; color: var(--on-strong); background: var(--strong); padding: 0.2rem 0.6rem; border-radius: 6px; font-size: 0.9rem; }
  .choice.bilge { background: var(--accent); color: var(--on-accent); }
  .choice.agree { background: var(--muted); color: var(--card); }
  .decision p { margin: 0.35rem 0; font-size: 0.88rem; line-height: 1.55; }
  .nums { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.5rem; margin: 0.7rem 0 0; }
  .nums div { background: var(--card); border-radius: 8px; padding: 0.5rem 0.7rem; }
  dt { font-size: 0.72rem; color: var(--muted); }
  dd { margin: 0; font-size: 1.05rem; font-weight: 700; color: var(--ink); }
</style>
