<script lang="ts">
  // First screen of the app: what the game is, a random handful of familiar tasks, and the way to the other screens.
  import { data } from '../lib/data';
  import type { Task } from '../lib/data/types';
  import { href } from '../lib/router.svelte';
  import { drawStarters } from '../lib/starters';

  let { tasks, titles }: { tasks: Task[]; titles: string[] } = $props();

  let draw = $state(0);
  const starters = $derived.by(() => {
    void draw;
    return drawStarters(tasks);
  });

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
  <h1 id="intro-title">Bağlantıdan bağlantıya, hedefe</h1>
  <p>Bir Vikipedi maddesinden başla, yalnız sayfadaki bağlantılara tıklayarak hedef maddeye ulaş. Aynı oyunu yapay zekâ
    ajanları da oynadı: onlar da hedefe kaç tık kaldığını görmeden karar verdi. Oyunun bitince rotan rakibinkiyle adım adım
    yan yana gelir.
    {#if agent}PPO ajanının nihai testteki başarı oranı %{percent(agent.success)} ({agent.tasks.toLocaleString('tr-TR')} görev).{/if}</p>
  <p class="ways">
    <a href={href('izle', 1522, { run: 'ppo1' })}>Bir ajanın oyununu izle</a>
    <a href={href('karsilastir', 1522, { ajanlar: 'ppo1,n4' })}>İki ajanı haritada karşılaştır</a>
    <a href={href('sonuclar')}>Bütün ajanların sonuçları</a>
  </p>
  <div class="head">
    <h2>Buradan başlayabilirsin</h2>
    <button class="btn" onclick={() => (draw += 1)}>Başka görevler getir</button>
  </div>
  <ul>
    {#each starters as t (t.id)}
      <li><a href={href('oyna', t.id)}><span class="pair"><span>{titles[t.start]}</span> <span class="arrow" aria-hidden="true">→</span>
        <span class="target">{titles[t.target]}</span></span><span class="d">{t.group} tık</span></a></li>
    {/each}
  </ul>
</section>

<style>
  .intro { padding: 1.5rem 1.75rem; margin-bottom: 1rem; }
  h1 { margin: 0 0 0.5rem; font-size: 1.8rem; }
  p { margin: 0 0 0.8rem; max-width: 80ch; }
  .ways { display: flex; flex-wrap: wrap; gap: 0.4rem 1.4rem; font-weight: 500; }
  .head { display: flex; justify-content: space-between; align-items: center; gap: 1rem; margin: 1.1rem 0 0.6rem; }
  h2 { font-family: var(--sans); font-size: 0.95rem; margin: 0; }
  ul { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 290px), 1fr)); gap: 0.5rem; }
  li a { display: flex; justify-content: space-between; align-items: center; gap: 0.8rem; height: 100%; padding: 0.6rem 0.9rem; border-radius: 10px;
    background: var(--bg); color: var(--ink); text-decoration: none; font-weight: 500; }
  li a:hover { background: var(--teal-soft); }
  .arrow, .d { color: var(--muted); }
  .d { font-size: 0.82rem; font-weight: 400; white-space: nowrap; }
  .target { color: var(--brick); }
  @media (max-width: 800px) { .intro { padding: 1.2rem; } }
</style>
