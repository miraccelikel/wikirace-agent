<script lang="ts">
  // The list of all tasks. It opens in another random order every time, a page at a time.
  import type { Group, Task } from '../lib/data/types';
  import { href, type Screen } from '../lib/router.svelte';
  import { forgetFinished } from '../lib/saved';
  import { fold } from '../lib/search';
  import { taskOrder } from '../lib/starters';
  import { intent, warmTask } from '../lib/warm';

  let { tasks, titles, screen = 'oyna', params, title = 'Bir görev seç', lead, level = 1 }: {
    tasks: Task[]; titles: string[]; screen?: Screen; params?: Record<string, string>; title?: string; lead?: string; level?: 1 | 2;
  } = $props();

  const PAGE = 24;
  const groups: { id: Group | null; label: string }[] = [
    { id: null, label: 'Hepsi' },
    { id: '2', label: '2 tık' },
    { id: '3', label: '3 tık' },
    { id: '4', label: '4 tık' },
    { id: '5+', label: '5+ tık' },
  ];
  let group = $state<Group | null>(null);
  let query = $state('');
  let draw = $state(0);
  let limit = $state(PAGE);

  const list = $derived.by(() => {
    void draw;
    return taskOrder(tasks, titles);
  });
  const folded = $derived(titles.map(fold));
  const found = $derived.by(() => {
    const q = fold(query.trim());
    return list.order.filter((t) => (group === null || t.group === group) && (!q || folded[t.start].includes(q) || folded[t.target].includes(q)));
  });
  const n = (x: number) => x.toLocaleString('tr-TR');

  // Drawn before the click, so that the game can load while the pointer is on its way.
  let drawn: Task | undefined;
  function prepare(): void {
    drawn ??= list.order[Math.floor(Math.random() * list.early)];
    warmTask(screen, drawn, params);
  }
  function random(): void {
    prepare();
    const t = drawn!;
    drawn = undefined;
    if (screen === 'oyna') forgetFinished(t.id);
    location.hash = href(screen, t.id, params);
  }
</script>

<section class="card picker">
  <div class="head">
    <div>
      <svelte:element this={level === 1 ? 'h1' : 'h2'} class="title">{title}</svelte:element>
      <p class="lead">{lead ?? 'Başlangıç sayfasından yalnız bağlantılara tıklayarak hedefe ulaş.'} Görevler seçim kümesinden
        ({n(tasks.length)} görev); tık sayısı en kısa yolun uzunluğudur.</p>
    </div>
    <button class="btn primary" onclick={random} {@attach intent(prepare)}>Rastgele görev</button>
  </div>

  <div class="controls">
    <div class="groups" role="group" aria-label="En kısa yol uzunluğu">
      {#each groups as g (g.id)}
        <button aria-pressed={group === g.id} class={{ active: group === g.id }} onclick={() => { group = g.id; limit = PAGE; }}>{g.label}</button>
      {/each}
    </div>
    <label class="search">
      <span class="sr-only">Başlık ara</span>
      <input type="search" placeholder="Başlık ara" bind:value={query} oninput={() => (limit = PAGE)} />
    </label>
    <button class="btn" onclick={() => { draw += 1; limit = PAGE; }}>Karıştır</button>
    <p class="count" role="status">{n(found.length)} görev</p>
  </div>

  <ol class="list">
    {#each found.slice(0, limit) as t (t.id)}
      <li>
        <a href={href(screen, t.id, params)} onclick={() => screen === 'oyna' && forgetFinished(t.id)} {@attach intent(() => warmTask(screen, t, params))}>
          <span class="pair"><span>{titles[t.start]}</span> <span class="arrow" aria-hidden="true">→</span> <span class="target">{titles[t.target]}</span></span>
          <span class="meta">{t.group} tık<small>#{t.id}</small></span>
        </a>
      </li>
    {/each}
  </ol>
  {#if found.length > limit}
    <p class="more"><button class="btn" onclick={() => (limit += PAGE)}>{Math.min(PAGE, found.length - limit)} görev daha göster</button></p>
  {/if}
</section>

<style>
  .picker { padding: 1.6rem 2.1rem 1.8rem; }
  .head { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; flex-wrap: wrap; }
  .title { margin: 0 0 0.3rem; font-size: 1.6rem; }
  .lead { margin: 0; color: var(--muted); max-width: 66ch; }
  .controls { display: flex; gap: 0.7rem 1rem; align-items: center; margin: 1.2rem 0 0.9rem; flex-wrap: wrap; }
  .groups { display: flex; background: var(--inset); border-radius: 999px; padding: 3px; }
  .groups button { border: none; background: none; border-radius: 999px; padding: 0.35rem 0.85rem; color: var(--muted); font-weight: 600; }
  .groups button:hover { color: var(--ink); }
  .groups button.active { background: var(--accent); color: var(--on-accent); }
  .search input { width: 240px; max-width: 100%; }
  .count { color: var(--muted); font-size: 0.88rem; margin: 0 0 0 auto; }
  .list { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 370px), 1fr)); column-gap: 1.6rem; }
  .list a { display: flex; justify-content: space-between; align-items: center; gap: 1rem; height: 100%; padding: 0.6rem 0.5rem; text-decoration: none; color: var(--ink);
    border-bottom: 1px solid var(--line); font-weight: 500; }
  .list a:hover { background: var(--accent-soft); border-radius: 8px; }
  .arrow { color: var(--muted); }
  .target { color: var(--goal); font-weight: 600; }
  .meta { display: flex; flex-direction: column; align-items: flex-end; white-space: nowrap; font-size: 0.84rem; color: var(--muted); }
  .meta small { font-size: 0.74rem; font-variant-numeric: tabular-nums; }
  .more { text-align: center; margin: 1.2rem 0 0; }
  @media (max-width: 800px) { .picker { padding: 1.3rem 1.2rem; } .count { margin-left: 0; } .groups button { padding: 0.35rem 0.65rem; } }
</style>
