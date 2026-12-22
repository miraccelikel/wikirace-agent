<script lang="ts">
  import type { Group, Task } from '../lib/data/types';
  import { href, type Screen } from '../lib/router.svelte';

  let { tasks, titles, screen = 'oyna', params, title = 'Bir görev seç', lead, level = 1 }: {
    tasks: Task[]; titles: string[]; screen?: Screen; params?: Record<string, string>; title?: string; lead?: string; level?: 1 | 2;
  } = $props();

  const groups: { id: Group; label: string }[] = [
    { id: '2', label: '2 tık' },
    { id: '3', label: '3 tık' },
    { id: '4', label: '4 tık' },
    { id: '5+', label: '5+ tık' },
  ];
  let group = $state<Group>('2');
  let query = $state('');

  const norm = (s: string) => s.toLocaleLowerCase('tr-TR');
  const shown = $derived.by(() => {
    const q = norm(query.trim());
    return tasks.filter((t) => t.group === group && (!q || norm(titles[t.start]).includes(q) || norm(titles[t.target]).includes(q)));
  });

  function random(): void {
    const t = tasks[Math.floor(Math.random() * tasks.length)];
    location.hash = href(screen, t.id, params);
  }
</script>

<section class="card picker">
  <div class="head">
    <div>
      <svelte:element this={level === 1 ? 'h1' : 'h2'} class="title">{title}</svelte:element>
      <p class="lead">{lead ?? 'Başlangıç sayfasından yalnız bağlantılara tıklayarak hedefe ulaş.'} Görevler seçim kümesinden
        ({tasks.length.toLocaleString('tr-TR')} görev); gruplar en kısa yolun uzunluğunu gösterir.</p>
    </div>
    <button class="btn primary" onclick={random}>Rastgele görev</button>
  </div>

  <div class="controls">
    <div class="groups" role="group" aria-label="En kısa yol uzunluğu">
      {#each groups as g (g.id)}
        <button aria-pressed={group === g.id} class={{ active: group === g.id }} onclick={() => (group = g.id)}>
          {g.label}
        </button>
      {/each}
    </div>
    <label class="search">
      <span class="sr-only">Başlık ara</span>
      <input type="search" placeholder="Başlık ara" bind:value={query} />
    </label>
  </div>

  <p class="count" role="status">{shown.length.toLocaleString('tr-TR')} görev</p>
  <ol class="list">
    {#each shown as t (t.id)}
      <li>
        <a href={href(screen, t.id, params)}>
          <span class="num">#{t.id}</span>
          <span class="start">{titles[t.start]}</span>
          <span class="arrow" aria-hidden="true">→</span>
          <span class="target">{titles[t.target]}</span>
        </a>
      </li>
    {/each}
  </ol>
</section>

<style>
  .picker { padding: 1.5rem 1.75rem; }
  .head { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
  .title { margin: 0 0 0.3rem; font-size: 1.6rem; }
  .lead { margin: 0; color: var(--muted); max-width: 60ch; }
  .controls { display: flex; gap: 1rem; align-items: center; margin-top: 1.25rem; flex-wrap: wrap; }
  .groups { display: flex; gap: 0.35rem; }
  .groups button { border: 1px solid var(--line); background: #fff; border-radius: 999px; padding: 0.35rem 0.9rem; color: var(--ink); }
  .groups button.active { background: var(--navy); color: #fff; border-color: var(--navy); }
  .search input { border: 1px solid var(--line); border-radius: 10px; padding: 0.45rem 0.7rem; min-width: 260px; font: inherit; }
  .count { color: var(--muted); font-size: 0.85rem; margin: 0.9rem 0 0.4rem; }
  .list { list-style: none; margin: 0; padding: 0; max-height: 60vh; overflow: auto; border-top: 1px solid var(--line); }
  .list a { display: grid; grid-template-columns: 4.2rem 1fr 1.5rem 1fr; gap: 0.5rem; padding: 0.5rem 0.4rem; text-decoration: none;
    color: var(--ink); border-bottom: 1px solid var(--line); }
  .list a:hover { background: var(--teal-soft); }
  .num { color: var(--muted); font-variant-numeric: tabular-nums; font-size: 0.85rem; }
  .arrow { color: var(--muted); text-align: center; }
  .target { color: var(--brick); font-weight: 500; }
</style>
