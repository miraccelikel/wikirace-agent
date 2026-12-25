<script lang="ts">
  // End-of-game card. The shortest path length and the recorded shortest route are read only now. The way on from the
  // page the player stopped on is computed on request, by breadth-first search on the reverse graph.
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
  import LoadError from './LoadError.svelte';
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
    whole = null;
    rest = undefined;
    bestState = 'idle';
    restState = 'idle';
    load(t);
    // What the button below will need.
    data.shortest(t.id).catch(() => {});
    if (needsRest) data.reverseGraph().catch(() => {});
  });
  function load(t: Task): void {
    failed = false;
    Promise.all([data.startDistance(t.id), data.routes(t.id)])
      .then(([d, r]) => {
        if (task === t) [d0, routes] = [d, r];
      })
      .catch(() => {
        if (task === t) failed = true;
      });
  }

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

  // One shortest route from the start and, after a game that was not won, one from the page the player stopped on
  // (visited pages stay closed, as in the game).
  let whole = $state<number[] | null>(null);
  let rest = $state<number[] | null | undefined>(undefined); // null: no way was left; undefined: not known yet
  let bestState = $state<'idle' | 'loading' | 'failed'>('idle');
  let restState = $state<'idle' | 'loading' | 'failed'>('idle');
  const needsRest = $derived(!won && clicks > 0);
  function showBest(): void {
    const t = task;
    bestState = 'loading';
    data.shortest(t.id)
      .then((p) => {
        if (task !== t) return;
        whole = p;
        bestState = 'idle';
        if (needsRest) showRest();
      })
      .catch(() => {
        if (task === t) bestState = 'failed';
      });
  }
  function showRest(): void {
    const t = task;
    restState = 'loading';
    data.reverseGraph()
      .then((rev) => {
        if (task !== t) return;
        rest = shortestPath(rev, path[path.length - 1], t.target, path);
        restState = 'idle';
      })
      .catch(() => {
        if (task === t) restState = 'failed';
      });
  }

  const agentRuns: RunId[] = ['ppo0', 'ppo1', 'ppo2', 'n4'];
  const headline = $derived(
    won ? 'Hedefe ulaştın' : status === 'ended' ? 'Oyunu bitirdin' : status === 'budget' ? '100 tıkta ulaşılamadı' : 'Çıkmaz sayfa: bağlantıların hepsi ziyaret edilmiş',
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

  <section class="best" aria-label="En kısa yol" aria-live="polite">
    {#if whole}
      <h3>En kısa yol <span class="res">{whole.length - 1} tık</span></h3>
      <RouteChain path={whole} {titles} head={9} tail={9} />
      {#if won && clicks === whole.length - 1}<p class="note">Sen de en kısa sayıda tıkla ulaştın.</p>{/if}
      {#if needsRest}
        {#if rest}
          <h3 class="from">Kaldığın yerden <span class="res">{rest.length - 1} tık</span></h3>
          <RouteChain path={rest} {titles} head={9} tail={9} />
        {:else if rest === null}
          <p class="note">Ziyaret ettiğin sayfalar kapandığı için kaldığın yerden hedefe yol kalmamıştı.</p>
        {:else if restState === 'failed'}
          <p class="note"><button class="btn" onclick={showRest}>Kaldığın yerden yolu yeniden ara</button></p>
        {:else}
          <p class="note">Kaldığın yerden en kısa yol aranıyor…</p>
        {/if}
      {/if}
      <p class="note">Aynı uzunlukta başka yollar da olabilir.</p>
    {:else}
      <button class="btn primary" onclick={showBest} disabled={bestState === 'loading'}>{bestState === 'loading' ? 'Yol aranıyor…' : 'En kısa yolu göster'}</button>
      {#if bestState === 'failed'}<span class="missing">Yol yüklenemedi; yeniden dene.</span>{/if}
    {/if}
  </section>

  <Duel {task} {path} {won} {titles} bind:run={opponent} />

  <h3>Rotalar</h3>
  <div class="routes">
    <div class="row you">
      <div class="who">Senin rotan <span class={['res', { bad: !won }]}>{won ? `${clicks} tık` : status === 'ended' ? `${clicks}. tıkta bıraktın` : REASON_NAMES[status === 'budget' ? 'budget' : 'dead_end']}</span></div>
      <RouteChain {path} {titles} />
    </div>
    {#if failed}
      <LoadError onretry={() => load(task)} />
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
  .best { margin-top: 1.1rem; background: var(--goal-soft); border-radius: 12px; padding: 1rem 1.2rem; }
  .best h3 { margin: 0 0 0.35rem; font-size: 1rem; text-transform: none; letter-spacing: 0; color: var(--ink); }
  .best h3.from { margin-top: 0.9rem; }
  .row { padding: 0.55rem 0; border-top: 1px solid var(--line); }
  .who { font-weight: 600; margin-bottom: 0.2rem; }
  .res { font-weight: 500; color: var(--goal); margin-left: 0.4rem; }
  .res.bad { color: var(--fail); }
  .you .who { color: var(--ink); }
  .missing { color: var(--fail); }
  .actions { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 1.2rem; }
  .actions a { text-decoration: none; }
</style>
