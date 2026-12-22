<script lang="ts" module>
  let graphLoaded = false; // once downloaded in this visit, distances are filled in without asking
</script>

<script lang="ts">
  // Player against agent, step by step. Shown only on the end-of-game card, never during a game.
  import { recordedDistances } from '../lib/compare';
  import { data } from '../lib/data';
  import type { RunId, Task, Trace } from '../lib/data/types';
  import { duelRows, firstSplit, missedTargets, moveCounts, MOVE_NAMES, verdict, winnerOf, type Cell, type Distances } from '../lib/duel';
  import { failureOf } from '../lib/failure';
  import { bfs } from '../lib/graph';
  import { runName, RUNS } from '../lib/names';
  import { href } from '../lib/router.svelte';
  import Failure from './Failure.svelte';

  let { task, path, won, titles, run = $bindable() }: {
    task: Task; path: number[]; won: boolean; titles: string[]; run: RunId;
  } = $props();

  const ALL_RUNS = Object.keys(RUNS) as RunId[];
  let trace = $state.raw<Trace | null>(null);
  let failed = $state(false);
  $effect(() => {
    const [t, r] = [task, run];
    trace = null;
    failed = false;
    data.trace(r, t.id).then((tr) => {
      if (task === t && run === r) trace = tr;
    }).catch(() => (failed = true));
  });

  // Distances recorded with the agent's game cover the pages it saw; the rest of the player's pages need the graph.
  let computed = $state.raw<Int32Array | null>(null);
  let graphState = $state<'idle' | 'loading' | 'failed'>('idle');
  function compute(): void {
    const t = task;
    graphState = 'loading';
    data.reverseGraph().then((g) => {
      graphLoaded = true;
      if (task === t) computed = bfs(g, t.target);
      graphState = 'idle';
    }).catch(() => (graphState = 'failed'));
  }
  $effect(() => {
    void task;
    computed = null;
    if (graphLoaded) compute();
  });

  const dist = $derived<Distances>(computed ?? (trace ? { ...recordedDistances([trace]), [task.target]: 0 } : {}));
  const unknown = $derived(path.some((v) => dist[v] === undefined));
  const rows = $derived(trace ? duelRows(path, trace.path, dist) : []);
  const split = $derived(trace ? firstSplit(path, trace) : null);
  const missed = $derived(missedTargets(path, task.target, dist));
  const winner = $derived(trace ? winnerOf(won, path.length - 1, trace.ok, trace.clicks) : null);
  const counts = $derived(trace ? { you: moveCounts(path, dist), agent: moveCounts(trace.path, dist) } : null);
  const failure = $derived(trace ? failureOf(trace) : null);
  const name = $derived(runName(run));
</script>

{#snippet cell(c: Cell | null)}
  {#if c}
    <span class="page">{titles[c.page]}</span>
    {#if c.d !== undefined}
      <span class={['d', c.move]}>{c.d < 0 ? 'hedefe yol yok' : c.d === 0 ? 'hedef' : `${c.d} tık kaldı`}{c.move && c.d !== 0 ? ` · ${MOVE_NAMES[c.move]}` : ''}</span>
    {/if}
  {:else}<span class="none">oyun bitti</span>{/if}
{/snippet}

<section class="duel" aria-labelledby="duel-title">
  <div class="top">
    <h3 id="duel-title">Ajana karşı</h3>
    <label>Rakip
      <select bind:value={run}>{#each ALL_RUNS as r (r)}<option value={r}>{runName(r)}</option>{/each}</select>
    </label>
  </div>
  {#if failed}
    <p class="bad" role="alert">Ajanın oyunu yüklenemedi.</p>
  {:else if !trace || !winner}
    <p class="note" role="status">Ajanın oyunu yükleniyor…</p>
  {:else}
    <p class={['verdict', winner]}>{verdict(winner, won, path.length - 1, trace.ok, trace.clicks, name)}</p>
    {#if failure}<Failure {failure} {titles} />{/if}
    <ul class="moments">
      {#if split}
        <li>İlk ayrılık <b>{titles[split.page]}</b> sayfasında: sen <b>{titles[split.you]}</b>, ajan <b>{titles[split.agent]}</b> bağlantısını seçti.
          {#if split.offered === 0}Hedefin bağlantısı bu sayfadaydı; ajan onu kendiliğinden tıkladı.
          {:else if split.rank}Senin seçimin sıralayıcının {split.rank}. adayıydı.
          {:else}Senin seçimin sıralayıcının ilk {split.offered} adayı arasında yoktu.{/if}
          <a href={href('izle', task.id, { run, adim: String(split.step + 1) })}>Ajanın bu adımını izle</a></li>
      {:else if winner === 'tie'}
        <li>İkiniz de aynı yoldan gittiniz.</li>
      {/if}
      {#if missed.length}
        <!-- the number of pages is stated only when the distance of every page is known -->
        <li><b>{titles[missed[0]]}</b> sayfasında hedefin bağlantısı vardı ama başka yere gittin{!unknown && missed.length > 1 ? `; bu ${missed.length} sayfada oldu` : ''}.</li>
      {/if}
      {#if counts?.you && counts.agent}
        <li>Yaklaştıran / aynı uzaklıkta kalan / uzaklaştıran tık: sen {counts.you.closer} / {counts.you.same} / {counts.you.farther},
          ajan {counts.agent.closer} / {counts.agent.same} / {counts.agent.farther}.</li>
      {/if}
    </ul>
    {#if unknown}
      <p class="ask"><button class="btn" onclick={compute} disabled={graphState === 'loading'}>
          {graphState === 'loading' ? 'Hesaplanıyor…' : 'Her adımda kaç tık kaldığını göster'}</button>
        {#if graphState === 'failed'}<span class="bad" role="alert">Yüklenemedi; yeniden dene.</span>
        {:else}<span class="note">Bağlantı grafını indirir (2,7 MB).</span>{/if}</p>
    {/if}
    <!-- focusable so that keyboard users can scroll a long game (WCAG 2.1.1, scrollable region) -->
    <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
    <div class="rows" role="region" aria-label="Adım adım iki rota" tabindex="0">
      <table>
        <thead><tr><th scope="col"><span class="sr-only">Tık</span></th><th scope="col">Sen</th><th scope="col">{name}</th></tr></thead>
        <tbody>
          {#each rows as r (r.step)}
            <tr class={{ same: r.same }}>
              <th scope="row">{r.step}</th>
              <td>{@render cell(r.you)}</td>
              <td>{@render cell(r.agent)}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
</section>

<style>
  .duel { margin-top: 1.2rem; }
  .top { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem 1rem; flex-wrap: wrap; }
  h3 { font-size: 1.15rem; margin: 0; }
  label { display: flex; align-items: center; gap: 0.5rem; color: var(--muted); font-size: 0.88rem; }
  select { font: inherit; border: 1px solid var(--line); border-radius: 8px; padding: 0.3rem 0.5rem; background: #fff; color: var(--ink); }
  .verdict { font-weight: 600; font-size: 1.05rem; margin: 0.5rem 0; }
  .verdict.you { color: var(--teal); }
  .verdict.agent { color: var(--brick); }
  .moments { margin: 0 0 0.8rem; padding-left: 1.1rem; font-size: 0.92rem; }
  .moments li { margin-bottom: 0.3rem; }
  .ask { display: flex; align-items: center; flex-wrap: wrap; gap: 0.3rem 0.8rem; margin: 0 0 0.8rem; }
  .note { color: var(--muted); font-size: 0.85rem; }
  .bad { color: var(--brick); }
  .rows { max-height: 24rem; overflow: auto; border: 1px solid var(--line); border-radius: 10px; }
  table { width: 100%; border-collapse: separate; border-spacing: 0; table-layout: fixed; font-size: 0.92rem; }
  thead th { position: sticky; top: 0; background: var(--bg); text-align: left; padding: 0.45rem 0.7rem; font-size: 0.82rem; }
  th:first-child { width: 2.8rem; text-align: right; }
  tbody th { color: var(--muted); font-weight: 500; font-variant-numeric: tabular-nums; padding: 0.4rem 0.7rem; vertical-align: top; }
  td { padding: 0.4rem 0.7rem; vertical-align: top; overflow-wrap: anywhere; }
  tbody th, td { border-top: 1px solid var(--line); }
  tr.same td { background: #f4f7f8; }
  .page { display: block; font-weight: 500; }
  .d { font-size: 0.8rem; color: var(--muted); }
  .d.closer { color: var(--teal); }
  .d.farther { color: var(--brick); }
  .none { color: var(--muted); font-size: 0.85rem; }
</style>
