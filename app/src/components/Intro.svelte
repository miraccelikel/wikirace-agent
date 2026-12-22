<script lang="ts">
  // First screen of the app: what the game is, three familiar tasks to start with, and the way to the other screens.
  import { data } from '../lib/data';
  import type { Task } from '../lib/data/types';
  import { href } from '../lib/router.svelte';

  let { tasks, titles }: { tasks: Task[]; titles: string[] } = $props();

  const STARTERS = [108, 52, 605]; // hand-picked selection tasks between widely known pages
  const starters = $derived(STARTERS.flatMap((id) => (tasks[id] ? [tasks[id]] : [])));

  // Success of the PPO agent in the final test, as recorded in the summary file; the sentence is left out without it.
  let agent = $state<{ success: number; tasks: number } | null>(null);
  $effect(() => {
    data.results()
      .then((s) => (agent = { success: s.final_test.policies.ppo.success, tasks: s.final_test.tasks }))
      .catch(() => (agent = null));
  });
  const percent = (x: number) => (100 * x).toLocaleString('tr-TR', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
</script>

<section class="card intro" aria-labelledby="intro-title">
  <div class="text">
    <h1 id="intro-title">Bağlantıdan bağlantıya, hedefe</h1>
    <p>Bir Vikipedi maddesinden başla, yalnız sayfadaki bağlantılara tıklayarak hedef maddeye ulaş. Aynı oyunu yapay zekâ
      ajanları da oynadı: onlar da hedefe kaç tık kaldığını görmeden karar verdi. Oyunun bitince
      rotan rakibinkiyle adım adım yan yana gelir.
      {#if agent}PPO ajanının nihai testteki başarı oranı %{percent(agent.success)} ({agent.tasks.toLocaleString('tr-TR')} görev).{/if}</p>
    <p class="ways">
      <a href={href('izle', 1522, { run: 'ppo1' })}>Bir ajanın oyununu izle</a>
      <a href={href('karsilastir', 1522, { ajanlar: 'ppo1,n4' })}>İki ajanı haritada karşılaştır</a>
    </p>
  </div>
  <div class="starters">
    <h2>Buradan başlayabilirsin</h2>
    <ul>
      {#each starters as t (t.id)}
        <li><a href={href('oyna', t.id)}><span>{titles[t.start]}</span><span class="arrow" aria-hidden="true">→</span><span class="target">{titles[t.target]}</span></a></li>
      {/each}
    </ul>
  </div>
</section>

<style>
  .intro { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr); gap: 2rem; padding: 1.5rem 1.75rem; margin-bottom: 1rem; }
  h1 { margin: 0 0 0.5rem; font-size: 1.8rem; }
  p { margin: 0 0 0.8rem; max-width: 62ch; }
  .ways { display: flex; flex-wrap: wrap; gap: 0.4rem 1.4rem; margin: 0; font-weight: 500; }
  h2 { font-family: var(--sans); font-size: 0.95rem; margin: 0.3rem 0 0.5rem; }
  ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 0.45rem; }
  li a { display: flex; flex-wrap: wrap; gap: 0 0.6rem; padding: 0.6rem 0.9rem; border-radius: 10px; background: var(--bg); color: var(--ink);
    text-decoration: none; font-weight: 500; }
  li a:hover { background: var(--teal-soft); }
  .arrow { color: var(--muted); }
  .target { color: var(--brick); }
  @media (max-width: 800px) { .intro { grid-template-columns: 1fr; gap: 1rem; padding: 1.2rem; } }
</style>
