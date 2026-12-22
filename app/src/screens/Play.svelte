<script lang="ts" module>
  import type { RunId } from '../lib/data/types';

  let chosen: RunId = 'ppo0'; // the opponent stays the same from game to game
</script>

<script lang="ts">
  import Article from '../components/Article.svelte';
  import EndCard from '../components/EndCard.svelte';
  import Intro from '../components/Intro.svelte';
  import TaskPicker from '../components/TaskPicker.svelte';
  import { firstSentence } from '../lib/article';
  import { data } from '../lib/data';
  import { pageLinks } from '../lib/data/source';
  import type { Page, Task } from '../lib/data/types';
  import { BUDGET, PlayerGame, type Status } from '../lib/game';
  import { runName, RUNS } from '../lib/names';
  import { href } from '../lib/router.svelte';
  import { untrack } from 'svelte';

  let { task }: { task: number | null } = $props();

  let titles = $state<string[] | null>(null);
  let tasks = $state<Task[] | null>(null);
  let error = $state<string | null>(null);

  $effect(() => {
    Promise.all([data.titles(), data.tasks()])
      .then(([t, ts]) => {
        titles = t;
        tasks = ts;
      })
      .catch((e) => (error = String(e)));
  });

  const current = $derived(tasks && task !== null ? (tasks[task] ?? null) : null);

  // The recorded agent game the player's is compared with once it is over; nothing of it is loaded before.
  let opponent = $state<RunId>(chosen);
  $effect(() => {
    chosen = opponent;
  });

  let game: PlayerGame | null = null;
  let path = $state<number[]>([]);
  let status = $state<Status>('playing');
  let page = $state<Page | null>(null);
  let description = $state('');
  let seconds = $state(0);
  let loading = $state(false);
  let timer: ReturnType<typeof setInterval> | undefined;

  function stopTimer(): void {
    clearInterval(timer);
    timer = undefined;
  }

  async function open(node: number): Promise<void> {
    loading = true;
    try {
      const p = await data.page(node);
      if (!game || game.current !== node) return;
      page = p;
      game.opened(pageLinks(p));
      status = game.status;
      if (status !== 'playing') stopTimer();
      window.scrollTo({ top: 0 });
    } catch (e) {
      error = String(e);
    } finally {
      loading = false;
    }
  }

  function begin(t: Task): void {
    stopTimer();
    game = new PlayerGame(t.start, t.target);
    path = [...game.path];
    status = game.status;
    page = null;
    seconds = 0;
    description = '';
    data.page(t.target).then((p) => (description = firstSentence(p))).catch(() => (description = ''));
    timer = setInterval(() => (seconds += 1), 1000);
    open(t.start);
  }

  $effect(() => {
    const t = current;
    if (t) untrack(() => begin(t));
    return stopTimer;
  });

  function follow(node: number): void {
    if (!game || !game.canClick(node) || loading) return;
    game.click(node);
    path = [...game.path];
    status = game.status;
    if (status !== 'playing') {
      stopTimer();
      window.scrollTo({ top: 0 });
      return;
    }
    open(node);
  }

  /** Loads the page behind a link the player is about to click; a failure shows only if it is really opened. */
  function prefetch(node: number): void {
    if (status === 'playing' && game?.canClick(node)) data.page(node).catch(() => {});
  }

  // The slim bar with the target and the clicks, shown while the task card is scrolled out of view.
  let taskbar: HTMLElement | undefined = $state();
  let away = $state(false);
  $effect(() => {
    if (!taskbar) return;
    const seen = new IntersectionObserver(([e]) => (away = !e.isIntersecting));
    seen.observe(taskbar);
    return () => {
      seen.disconnect();
      away = false;
    };
  });

  const visited = $derived(new Set(path));
  const time = $derived(`${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`);
</script>

{#if error}
  <p class="card error" role="alert">Veri yüklenemedi: {error}</p>
{:else if !titles || !tasks}
  <p class="loading" role="status">Yükleniyor…</p>
{:else if task === null || !current}
  {#if task !== null}<p class="card error" role="alert">#{task} numaralı görev seçim kümesinde yok.</p>{/if}
  <Intro {tasks} {titles} />
  <TaskPicker {tasks} {titles} level={2} />
{:else}
  {#if away && status === 'playing'}
    <!-- a visual reminder; screen readers already have the task card -->
    <div class="slim" aria-hidden="true"><span>Hedef</span><strong>{titles[current.target]}</strong><span class="n">{path.length - 1} / {BUDGET} tık</span></div>
  {/if}
  <section class="card taskbar" aria-label="Görev" bind:this={taskbar}>
    <div class="pair">
      <div><span class="eyebrow">Başlangıç</span><strong>{titles[current.start]}</strong></div>
      <span class="arrow" aria-hidden="true">→</span>
      <div><span class="eyebrow target">Hedef</span><strong class="target">{titles[current.target]}</strong></div>
    </div>
    <p class="desc">{description}</p>
    <div class="meters">
      <div class="meter"><span class="eyebrow">Tık</span><strong>{path.length - 1} / {BUDGET}</strong></div>
      <div class="meter"><span class="eyebrow">Süre</span><strong>{time}</strong></div>
      <button class="btn" onclick={() => current && begin(current)}>Baştan başla</button>
    </div>
  </section>

  <div class="layout">
    <div class="main">
      {#if status !== 'playing'}
        <EndCard task={current} {path} {status} {titles} {seconds} bind:opponent />
      {/if}
      {#if page}
        <Article {page} {titles} {visited} playing={status === 'playing' && !loading} onfollow={follow} onintent={prefetch} />
      {:else}
        <p class="loading" role="status">Sayfa yükleniyor…</p>
      {/if}
    </div>

    <aside class="side">
      <section class="card panel">
        <h2>Rotan</h2>
        <ol class="route">
          {#each path as v, i (i)}
            <li class={{ now: i === path.length - 1 }}><span class="i">{i}</span>{titles[v]}</li>
          {/each}
        </ol>
      </section>
      {#if status === 'playing'}
        <section class="card panel">
          <h2>Rakibin</h2>
          <select class="opponent" aria-label="Rakip ajan" bind:value={opponent}>
            {#each Object.keys(RUNS) as r (r)}<option value={r}>{runName(r as RunId)}</option>{/each}
          </select>
          <p class="hidden-note">Aynı görevi aynı kurallarla oynadı. Hamleleri oyun bitince açılır.</p>
        </section>
      {/if}
      <section class="card panel rules">
        <h2>Kurallar</h2>
        <ul>
          <li>Yalnız sayfadaki bağlantılara tıkla; geri dönüş yok.</li>
          <li>Ziyaret ettiğin sayfalara giden bağlantılar Vikipedi'deki gibi mor ve kapalı.</li>
          <li>En çok {BUDGET} tık. Bağlantısı kalmayan sayfada oyun biter.</li>
          <li>Gri bağlantılar oyun grafında yok, tıklanamaz.</li>
          <li>Oyun boyunca uzaklık, harita ya da ajan bilgisi gösterilmez.</li>
        </ul>
        <a href={href('oyna')}>Başka görev seç</a>
      </section>
    </aside>
  </div>
{/if}

<style>
  .loading { color: var(--muted); }
  .error { padding: 1rem 1.2rem; color: var(--brick); }
  .taskbar { display: grid; grid-template-columns: auto 1fr auto; gap: 1.5rem; align-items: center; padding: 0.9rem 1.4rem; margin-bottom: 1rem; }
  .pair { display: flex; align-items: center; gap: 0.9rem; }
  .pair div { display: flex; flex-direction: column; }
  .pair strong { font-family: var(--serif); font-size: 1.2rem; }
  .eyebrow.target, .target { color: var(--brick); }
  .arrow { font-size: 1.3rem; color: var(--muted); }
  .desc { margin: 0; color: var(--muted); font-size: 0.9rem; }
  .meters { display: flex; gap: 1rem; align-items: center; }
  .meter { display: flex; flex-direction: column; min-width: 4.5rem; }
  .meter strong { font-size: 1.15rem; font-variant-numeric: tabular-nums; }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 1rem; align-items: start; }
  .main { display: flex; flex-direction: column; gap: 1rem; min-width: 0; }
  .side { display: flex; flex-direction: column; gap: 1rem; position: sticky; top: 3.75rem; }
  .slim { position: fixed; inset: 0 0 auto; z-index: 5; display: flex; align-items: center; justify-content: center; gap: 0.6rem; height: 2.75rem;
    padding: 0 1rem; background: var(--navy); color: #d5e2e8; font-size: 0.88rem; }
  .slim strong { color: #fff; font-size: 1rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .slim .n { margin-left: 0.8rem; white-space: nowrap; font-variant-numeric: tabular-nums; }
  .panel { padding: 1rem 1.2rem; }
  .panel h2 { font-size: 1.1rem; margin: 0 0 0.6rem; }
  .route { list-style: none; margin: 0; padding: 0; max-height: 45vh; overflow: auto; }
  .route li { display: flex; gap: 0.5rem; padding: 0.25rem 0; border-bottom: 1px solid var(--line); font-size: 0.92rem; }
  .route li.now { font-weight: 600; color: var(--teal); }
  .route .i { color: var(--muted); min-width: 1.6rem; font-variant-numeric: tabular-nums; }
  .opponent { width: 100%; font: inherit; border: 1px solid var(--line); border-radius: 8px; padding: 0.4rem 0.6rem; background: #fff; color: var(--ink); }
  .hidden-note { margin: 0.5rem 0 0; font-size: 0.85rem; color: var(--muted); }
  .rules ul { margin: 0 0 0.6rem; padding-left: 1.1rem; font-size: 0.88rem; }
  .rules li { margin-bottom: 0.3rem; }
  @media (max-width: 1023px) {
    .taskbar { grid-template-columns: 1fr; gap: 0.6rem; }
    .layout { grid-template-columns: 1fr; }
    .side { position: static; }
  }
</style>
