<script lang="ts" module>
  import type { RunId } from '../lib/data/types';

  let chosen: RunId = 'ppo0'; // the opponent stays the same from game to game
</script>

<script lang="ts">
  import Article from '../components/Article.svelte';
  import EndCard from '../components/EndCard.svelte';
  import Intro from '../components/Intro.svelte';
  import LoadError from '../components/LoadError.svelte';
  import TaskPicker from '../components/TaskPicker.svelte';
  import { firstSentence } from '../lib/article';
  import { data } from '../lib/data';
  import { pageLinks } from '../lib/data/source';
  import type { Page, Task } from '../lib/data/types';
  import { Clock } from '../lib/clock';
  import { stepsLeft } from '../lib/graph';
  import { BUDGET, PlayerGame, type Status } from '../lib/game';
  import { runName, RUNS } from '../lib/names';
  import { href } from '../lib/router.svelte';
  import { forgetGame, savedGame, saveGame, unfinishedGame } from '../lib/saved';
  import { intent, warmTask } from '../lib/warm';
  import { untrack } from 'svelte';

  let { task }: { task: number | null } = $props();

  let titles = $state<string[] | null>(null);
  let tasks = $state<Task[] | null>(null);
  let failed = $state(false); // the task list could not be downloaded
  let attempt = $state(0);

  $effect(() => {
    void attempt;
    // The first page is asked for as soon as the task is known, before the titles are there.
    data.tasks().then((ts) => {
      const t = untrack(() => task);
      if (t !== null && ts[t]) warmTask('oyna', ts[t]);
    }).catch(() => {});
    Promise.all([data.titles(), data.tasks()])
      .then(([t, ts]) => {
        titles = t;
        tasks = ts;
      })
      .catch(() => (failed = true));
  });

  const current = $derived(tasks && task !== null ? (tasks[task] ?? null) : null);

  // The recorded agent game the player's is compared with once it is over; nothing of it is loaded before.
  let opponent = $state<RunId>(chosen);
  $effect(() => {
    chosen = opponent;
  });

  let game: PlayerGame | null = null;
  let gameTask: number | null = null;
  let path = $state<number[]>([]);
  let status = $state<Status>('playing');
  let page = $state<Page | null>(null);
  let description = $state('');
  let seconds = $state(0);
  let loading = $state(false);
  let pageFailed = $state(false); // the open page could not be downloaded; the game waits for it
  let ending = $state(false); // "Oyunu bitir" was pressed and asks to be confirmed
  const clock = new Clock(); // counts only while a page is there to be read
  let timer: ReturnType<typeof setInterval> | undefined;

  // The hint: fewest clicks left from the open page. Computed only when the player asks, for that page only.
  let hint = $state<{ node: number; left: number } | null>(null);
  let hints = $state(0);
  let hintState = $state<'idle' | 'loading' | 'failed'>('idle');
  async function askHint(): Promise<void> {
    if (!game || status !== 'playing') return;
    const [g, node] = [game, game.current];
    hintState = 'loading';
    try {
      const reverse = await data.reverseGraph();
      if (game !== g) return;
      hintState = 'idle';
      if (g.current !== node || status !== 'playing') return; // the player has moved on
      hint = { node, left: stepsLeft(reverse, node, g.target, g.path) };
      hints += 1;
      keep();
    } catch {
      if (game === g) hintState = 'failed';
    }
  }
  const hintShown = $derived(hint && hint.node === path[path.length - 1] ? hint : null);

  // The game is kept in this tab, so that the back button or another screen does not lose it.
  let resumed = $state(false); // taken up again, and no click since
  function keep(): void {
    if (game && gameTask !== null) saveGame({ task: gameTask, path: game.path, status: game.status, ms: clock.ms, hints });
  }
  let forgotten = $state(0);
  const unfinished = $derived.by(() => {
    void forgotten;
    const g = task === null && tasks ? unfinishedGame() : null;
    return g && tasks![g.task] ? { ...g, ...tasks![g.task] } : null;
  });

  function stopTimer(): void {
    clock.pause();
    seconds = clock.seconds;
    keep();
    clearInterval(timer);
    timer = undefined;
  }

  async function open(node: number): Promise<void> {
    const g = game;
    if (!g) return;
    loading = true;
    pageFailed = false;
    clock.pause();
    try {
      const p = await data.page(node);
      if (game !== g) return;
      page = p;
      g.opened(pageLinks(p));
      status = g.status;
      if (status !== 'playing') stopTimer();
      else clock.run();
      window.scrollTo({ top: 0 });
    } catch {
      if (game === g) pageFailed = true;
    } finally {
      if (game === g) loading = false;
    }
  }

  /** The saved game of the task, if there is one that can be played on. */
  function restored(t: Task): { game: PlayerGame; ms: number; hints: number } | null {
    const s = savedGame(t.id);
    if (!s || s.path[0] !== t.start) return null;
    try {
      return { game: PlayerGame.replay(t.target, s.path, s.status), ms: s.ms, hints: s.hints };
    } catch {
      return null; // not a game of these rules
    }
  }

  function begin(t: Task, anew = false): void {
    stopTimer();
    const old = anew ? null : restored(t);
    clock.reset(old?.ms);
    game = old?.game ?? new PlayerGame(t.start, t.target);
    gameTask = t.id;
    path = [...game.path];
    status = game.status;
    page = null;
    seconds = clock.seconds;
    ending = false;
    hint = null;
    hints = old?.hints ?? 0;
    resumed = status === 'playing' && path.length > 1;
    hintState = 'idle';
    description = '';
    data.page(t.target).then((p) => (description = firstSentence(p))).catch(() => (description = ''));
    if (status === 'playing') {
      timer = setInterval(() => {
        if (seconds === clock.seconds) return;
        seconds = clock.seconds;
        keep();
      }, 200);
    }
    // After a last click that ended the game the page before it stays on the screen.
    open(status === 'reached' || status === 'budget' ? path[path.length - 2] : game.current);
  }

  $effect(() => {
    const t = current;
    if (t) untrack(() => begin(t));
    return () => {
      stopTimer();
      game = null;
    };
  });

  function follow(node: number): void {
    if (!game || !game.canClick(node) || loading) return;
    game.click(node);
    path = [...game.path];
    status = game.status;
    resumed = false;
    keep();
    if (status !== 'playing') {
      stopTimer();
      window.scrollTo({ top: 0 });
      return;
    }
    open(node);
  }

  /** Stops the game before the target; the end card then offers the shortest route. */
  function finish(): void {
    if (!game) return;
    game.giveUp();
    status = game.status;
    ending = false;
    stopTimer();
    window.scrollTo({ top: 0 });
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

  const hintText = (left: number) => (left < 0 ? 'Buradan hedefe yol kalmadı' : `Buradan en az ${left} tık`);
  const visited = $derived(new Set(path));
  const clockText = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  const time = $derived(clockText(seconds));

  // The route list shows its newest step.
  let steps: HTMLOListElement | undefined = $state();
  $effect(() => {
    void path;
    if (steps) steps.scrollTop = steps.scrollHeight;
  });
</script>

{#if !titles || !tasks}
  {#if failed}<LoadError onretry={() => { failed = false; attempt += 1; }} />{:else}<p class="loading" role="status">Yükleniyor…</p>{/if}
{:else if task === null || !current}
  {#if task !== null}<p class="card error" role="alert">#{task} numaralı görev seçim kümesinde yok.</p>{/if}
  {#if unfinished}
    <section class="card unfinished" aria-label="Yarım kalan oyun">
      <p><span class="eyebrow">Yarım kalan oyunun</span>
        <strong>{titles[unfinished.start]} → <span class="target">{titles[unfinished.target]}</span></strong>
        <span class="muted">{unfinished.path.length - 1} tık · {clockText(Math.floor(unfinished.ms / 1000))}</span></p>
      <a class="btn primary" href={href('oyna', unfinished.id)}>Devam et</a>
      <button class="btn" onclick={() => { forgetGame(unfinished.id); forgotten += 1; }}>Oyunu sil</button>
    </section>
  {/if}
  <Intro {tasks} {titles} />
  <TaskPicker {tasks} {titles} level={2} />
{:else}
  {#if away && status === 'playing'}
    <div class="slim"><span>Hedef</span><strong>{titles[current.target]}</strong><span class="n">{path.length - 1} / {BUDGET} tık</span>
      {@render hintBox()}<span class="wide">{@render finishBox()}</span></div>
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
      {#if status === 'playing'}{@render hintBox()}{@render finishBox()}{/if}
      <button class="btn" onclick={() => current && begin(current, true)}>Baştan başla</button>
    </div>
  </section>
  {#if resumed}<p class="resumed" role="status">Oyuna kaldığın yerden devam ediyorsun: {path.length - 1} tık, {titles[path[path.length - 1]]} sayfasındasın.</p>{/if}
  {#if loading && page}<div class="progress" role="progressbar" aria-label="Sayfa yükleniyor"></div>{/if}
  <p class="sr-only" role="status">{hintShown ? hintText(hintShown.left) : hintState === 'failed' ? 'İpucu yüklenemedi' : ''}</p>

  <div class="layout">
    <div class="main">
      {#if status !== 'playing'}
        <EndCard task={current} {path} {status} {titles} {seconds} {hints} bind:opponent />
      {/if}
      {#if pageFailed}<LoadError onretry={() => game && open(game.current)} />{/if}
      {#if page}
        <Article {page} {titles} {visited} playing={status === 'playing' && !loading && !pageFailed} onfollow={follow} onintent={prefetch} />
      {:else if !pageFailed}
        <p class="loading" role="status">Sayfa yükleniyor…</p>
      {/if}
    </div>

    <aside class="side">
      <section class="card panel">
        <h2>Rotan</h2>
        <ol class="route" bind:this={steps}>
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
          <li>Yalnız sayfadaki bağlantılara tıkla; önceki sayfaya dönüş yok. Tarayıcının geri tuşu görev listesine götürür; oyunun saklanır.</li>
          <li>Ziyaret ettiğin sayfalara giden bağlantılar Vikipedi'deki gibi mor ve kapalı.</li>
          <li>Süre yalnız sayfa açıkken işler; sayfa yüklenirken durur.</li>
          <li>En çok {BUDGET} tık. Bağlantısı kalmayan sayfada oyun biter.</li>
          <li>Gri bağlantılar oyun grafında yok, tıklanamaz.</li>
          <li>Takılırsan <b>İpucu</b>, bulunduğun sayfadan hedefe en az kaç tık kaldığını söyler. Kaç kez kullandığın oyun sonunda yazar.</li>
          <li><b>Oyunu bitir</b> ile istediğin an bırakabilirsin; sonra en kısa yolu görebilirsin.</li>
          <li>Harita ve ajanın hamleleri oyun bitince açılır.</li>
        </ul>
        <a href={href('oyna')}>Başka görev seç</a>
      </section>
    </aside>
  </div>
{/if}

{#snippet hintBox()}
  {#if hintShown}
    <span class="hint shown">{@render bulb()}{hintText(hintShown.left)}</span>
  {:else}
    <button class="hint" onclick={askHint} {@attach intent(() => void data.reverseGraph().catch(() => {}))} disabled={hintState === 'loading' || loading} title="Bulunduğun sayfadan hedefe en az kaç tık kaldığını gösterir">
      {@render bulb()}{hintState === 'loading' ? 'Hesaplanıyor…' : hintState === 'failed' ? 'Yüklenemedi, yeniden dene' : 'İpucu: kaç tık kaldı?'}</button>
  {/if}
{/snippet}
{#snippet finishBox()}
  {#if ending}
    <span class="confirm" role="group" aria-label="Oyunu bitirme onayı">Bitirilsin mi?
      <button class="btn end" onclick={finish}>Evet, bitir</button><button class="btn" onclick={() => (ending = false)}>Vazgeç</button></span>
  {:else}
    <button class="btn end" onclick={() => (ending = true)}>Oyunu bitir</button>
  {/if}
{/snippet}
{#snippet bulb()}
  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.6 10.8c.7.6 1.1 1.3 1.1 2.2h5c0-.9.4-1.6 1.1-2.2A6 6 0 0 0 12 3z" /></svg>
{/snippet}

<style>
  /* Shown only when the next page takes longer than a moment. */
  .progress { position: fixed; inset: 0 0 auto; height: 3px; z-index: 30; overflow: hidden; opacity: 0; animation: appear 0.1s 0.25s forwards; }
  .progress::after { content: ''; position: absolute; inset: 0; width: 40%; background: var(--accent); animation: slide 1.1s ease-in-out infinite; }
  @keyframes appear { to { opacity: 1; } }
  @keyframes slide { from { left: -40%; } to { left: 100%; } }
  @media (prefers-reduced-motion: reduce) { .progress::after { width: 100%; animation: none; } }
  .loading { color: var(--muted); }
  .resumed { margin: -0.4rem 0 0.8rem; color: var(--muted); font-size: 0.9rem; }
  .unfinished { display: flex; flex-wrap: wrap; align-items: center; gap: 0.7rem; padding: 0.9rem 1.4rem; margin-bottom: 1rem; }
  .unfinished p { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.2rem 0.9rem; margin: 0 auto 0 0; }
  .muted { color: var(--muted); font-size: 0.9rem; }
  .error { padding: 1rem 1.2rem; color: var(--fail); }
  .taskbar { display: grid; grid-template-columns: auto 1fr auto; gap: 1.5rem; align-items: center; padding: 0.9rem 1.4rem; margin-bottom: 1rem; }
  .pair { display: flex; align-items: center; gap: 0.9rem; }
  .pair div { display: flex; flex-direction: column; }
  .pair strong { font-family: var(--serif); font-size: 1.2rem; }
  .eyebrow.target, .target { color: var(--goal); }
  .arrow { font-size: 1.3rem; color: var(--muted); }
  .desc { margin: 0; color: var(--muted); font-size: 0.9rem; }
  .meters { display: flex; flex-wrap: wrap; gap: 0.7rem 1rem; align-items: center; }
  .confirm { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; font-weight: 600; font-size: 0.9rem; }
  .btn.end { color: var(--fail); border-color: var(--fail); }
  .btn.end:hover { background: var(--fail-soft); border-color: var(--fail); }
  .slim .btn { padding: 0.35rem 0.8rem; font-size: 0.88rem; }
  .hint { display: inline-flex; align-items: center; gap: 0.4rem; border: 1px solid var(--hint); border-radius: 999px; padding: 0.4rem 0.85rem; font-size: 0.9rem;
    font-weight: 600; background: transparent; color: var(--hint); white-space: nowrap; }
  button.hint:hover:not(:disabled), .hint.shown { background: var(--hint-soft); }
  .hint svg { width: 17px; height: 17px; flex: none; fill: none; stroke: currentColor; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }
  .meter { display: flex; flex-direction: column; min-width: 4.5rem; }
  .meter strong { font-size: 1.15rem; font-variant-numeric: tabular-nums; }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 1rem; align-items: start; }
  .main { display: flex; flex-direction: column; gap: 1rem; min-width: 0; }
  .side { display: flex; flex-direction: column; gap: 1rem; position: sticky; top: 3.75rem; }
  .slim { position: fixed; inset: 0 0 auto; z-index: 5; display: flex; align-items: center; justify-content: center; gap: 0.6rem; height: 3.25rem;
    padding: 0 1rem; background: var(--card); color: var(--muted); font-size: 0.88rem; box-shadow: var(--shadow-high); }
  .slim strong { color: var(--goal); font-size: 1rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .slim .n { margin-left: 0.8rem; white-space: nowrap; font-variant-numeric: tabular-nums; }
  .panel { padding: 1rem 1.2rem; }
  .panel h2 { font-size: 1.1rem; margin: 0 0 0.6rem; }
  .route { list-style: none; margin: 0; padding: 0; max-height: 45vh; overflow: auto; }
  .route li { display: flex; gap: 0.5rem; padding: 0.25rem 0; border-bottom: 1px solid var(--line); font-size: 0.92rem; }
  .route li.now { font-weight: 600; color: var(--accent); }
  .route .i { color: var(--muted); min-width: 1.6rem; font-variant-numeric: tabular-nums; }
  .opponent { width: 100%; }
  .hidden-note { margin: 0.5rem 0 0; font-size: 0.85rem; color: var(--muted); }
  .rules ul { margin: 0 0 0.6rem; padding-left: 1.1rem; font-size: 0.88rem; }
  .rules li { margin-bottom: 0.3rem; }
  @media (max-width: 600px) { .slim .wide { display: none; } .slim { justify-content: flex-start; padding: 0 0.6rem; } .slim > span:first-child { display: none; } .slim .n { margin-left: auto; }
    .slim .hint { padding: 0.35rem 0.6rem; font-size: 0.8rem; } }
  @media (max-width: 1023px) {
    .taskbar { grid-template-columns: 1fr; gap: 0.6rem; }
    .layout { grid-template-columns: 1fr; }
    .side { position: static; }
  }
</style>
