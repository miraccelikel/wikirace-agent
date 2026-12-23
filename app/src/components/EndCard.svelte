<script lang="ts">
  // End-of-game card. The shortest path length is read only now; one shortest route is
  // computed on request, by breadth-first search on the reverse graph.
  import { data } from '../lib/data';
  import type { Routes, RunId, Task } from '../lib/data/types';
  import type { Status } from '../lib/game';
  import { shortestPath, spl } from '../lib/graph';
  import { formatNumber, REASON_NAMES, runsName } from '../lib/names';
  import { href } from '../lib/router.svelte';
  import { groupRoutes, type RouteGroup } from '../lib/routes';
  import { failureOf, type Failure as FailureInfo } from '../lib/failure';
  import Duel from './Duel.svelte';
  import Failure from './Failure.svelte';
  import RouteChain from './RouteChain.svelte';

  let { task, path, status, titles, seconds, hints, opponent = $bindable() }: {
    task: Task; path: number[]; status: Status; titles: string[]; seconds: number; hints: number; opponent: RunId;
  } = $props();

  const clicks = $derived(path.length - 1);
  const won = $derived(status === 'reached');
  let d0 = $state<number | null>(null);
  let routes = $state<Routes | null>(null);
  let failed = $state(false);

  $effect(() => {
    const t = task;
    d0 = null;
    routes = null;
    failed = false;
    best = null;
    bestState = 'idle';
    data.startDistance(t.id).then((d) => (d0 = d)).catch(() => {});
    data.routes(t.id).then((r) => (routes = r)).catch(() => (failed = true));
  });

  // Lost agent games are read whole, to say where they got stuck.
  let lost = $state<Partial<Record<RunId, FailureInfo | null>>>({});
  $effect(() => {
    const t = task;
    lost = {};
    for (const run of agentRuns) {
      if (!routes?.[run] || routes[run][1]) continue;
      data.trace(run, t.id).then((tr) => {
        if (task === t) lost = { ...lost, [run]: failureOf(tr) };
      }).catch(() => {});
    }
  });

  let best = $state<number[] | null>(null);
  let bestState = $state<'idle' | 'loading' | 'failed'>('idle');
  function showBest(): void {
    const t = task;
    bestState = 'loading';
    data.reverseGraph()
      .then((rev) => {
        if (task === t) best = shortestPath(rev, t.start, t.target);
      })
      .catch(() => (bestState = 'failed'));
  }

  const agentRuns: RunId[] = ['ppo0', 'ppo1', 'ppo2', 'n4'];
  const headline = $derived(
    won ? 'Hedefe ulaştın' : status === 'budget' ? '100 tıkta ulaşılamadı' : 'Çıkmaz sayfa: bağlantıların hepsi ziyaret edilmiş',
  );
  let heading: HTMLHeadingElement | undefined = $state();
  $effect(() => heading?.focus({ preventScroll: true }));
  const time = $derived(`${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`);
</script>

<section class={['card end', { lost: !won }]}>
  <p class="eyebrow">Oyun bitti · görev #{task.id} · seçim kümesi</p>
  <h2 bind:this={heading} tabindex="-1">{headline}</h2>

  <dl class="stats">
    <div><dt>Tık</dt><dd>{clicks}</dd></div>
    <div><dt>En kısa yol</dt><dd>{d0 ?? '…'}</dd></div>
    <div><dt>SPL</dt><dd>{d0 === null ? '…' : formatNumber(spl(won, clicks, d0))}</dd></div>
    <div><dt>Süre</dt><dd>{time}</dd></div>
    <div><dt>İpucu</dt><dd>{hints}</dd></div>
  </dl>
  <p class="spl-note">SPL: kazanılan oyunda en kısa yol ÷ tık sayısı (en çok 1), kayıpta 0.{#if hints > 0}{' '}Ajanlar kalan uzaklığı hiç görmedi; ipucu yalnız sana açıktı.{/if}</p>

  <Duel {task} {path} {won} {titles} bind:run={opponent} />

  <h3>Rotalar</h3>
  <div class="routes">
    <div class="row you">
      <div class="who">Senin rotan <span class={['res', { bad: !won }]}>{won ? `${clicks} tık` : REASON_NAMES[status === 'budget' ? 'budget' : 'dead_end']}</span></div>
      <RouteChain {path} {titles} />
    </div>
    <div class="row">
      {#if best}
        <div class="who">Bir en kısa yol <span class="res">{best.length - 1} tık</span></div>
        <RouteChain path={best} {titles} />
        <p class="note">Aynı uzunlukta başka yollar da olabilir.</p>
      {:else}
        <button class="btn" onclick={showBest} disabled={bestState === 'loading'}>{bestState === 'loading' ? 'Yol aranıyor…' : 'Bir en kısa yolu göster'}</button>
        {#if bestState === 'failed'}<span class="missing" role="alert">Yol yüklenemedi; yeniden dene.</span>{/if}
      {/if}
    </div>
    {#if failed}
      <p class="missing">Ajan rotaları yüklenemedi.</p>
    {:else if routes}
      {#each groupRoutes(routes, agentRuns) as g (g.runs[0])}
        {@render agentRow(g)}
      {/each}
      <p class="note">Ajanlar aynı kurallarla oynar; hedefin bağlantısı sayfada görünürse onu kendiliğinden tıklarlar.</p>
    {/if}
  </div>
{#snippet agentRow({ runs, route: r }: RouteGroup)}
        <div class="row">
          {#if r}
            <div class="who">{runsName(runs)} <span class={['res', { bad: !r[1] }]}>{r[1] ? `${r[3]} tık` : REASON_NAMES[r[2]]}</span></div>
            <RouteChain path={r[0]} {titles} stuck={lost[runs[0]]?.step} />
            {#if lost[runs[0]]}<Failure failure={lost[runs[0]]!} {titles} brief />{/if}
          {:else}
            <div class="who">{runsName(runs)} <span class="res">kayıt yok</span></div>
          {/if}
        </div>
{/snippet}

  <div class="actions">
    <a class="btn" href={href('karsilastir', task.id)}>Haritada karşılaştır</a>
    <a class="btn" href={href('izle', task.id, { run: opponent })}>Rakibin kararlarını izle</a>
    <a class="btn primary" href={href('oyna')}>Yeni görev</a>
  </div>
</section>

<style>
  .end { padding: 1.4rem 1.6rem; border-top: 5px solid var(--goal); }
  .end.lost { border-top-color: var(--fail); }
  h2 { margin: 0.2rem 0 0.8rem; font-size: 1.5rem; }
  h2:focus { outline: none; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(6.5rem, 1fr)); gap: 0.6rem; margin: 0; }
  .stats div { background: var(--bg); border-radius: 10px; padding: 0.6rem 0.8rem; }
  dt { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  dd { margin: 0; font-size: 1.5rem; font-weight: 700; font-variant-numeric: tabular-nums; }
  .spl-note, .note { color: var(--muted); font-size: 0.82rem; margin: 0.5rem 0 0; }
  h3 { font-family: var(--sans); font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 1.2rem 0 0.5rem; }
  .row { padding: 0.55rem 0; border-top: 1px solid var(--line); }
  .who { font-weight: 600; margin-bottom: 0.2rem; }
  .res { font-weight: 500; color: var(--goal); margin-left: 0.4rem; }
  .res.bad { color: var(--fail); }
  .you .who { color: var(--ink); }
  .missing { color: var(--fail); }
  .actions { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 1.2rem; }
  .actions a { text-decoration: none; }
</style>
