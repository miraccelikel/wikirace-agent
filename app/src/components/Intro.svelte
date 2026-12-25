<script lang="ts">
  // First screen of the app: what the game is, a random handful of familiar tasks, and the way to the other screens.
  import { data } from '../lib/data';
  import type { Route, Task } from '../lib/data/types';
  import { href } from '../lib/router.svelte';
  import { forgetFinished } from '../lib/saved';
  import { drawStarters } from '../lib/starters';
  import { intent, warmPages, warmTask } from '../lib/warm';

  let { tasks, titles }: { tasks: Task[]; titles: string[] } = $props();

  let draw = $state(0);
  const starters = $derived.by(() => {
    void draw;
    return drawStarters(tasks);
  });
  $effect(() => warmPages(starters.map((t) => t.start))); // so that the game opens at once

  // Success of the PPO agent in the final test, as recorded in the summary file; the sentence is left out without it.
  let agent = $state<{ success: number; tasks: number } | null>(null);
  $effect(() => {
    data.results()
      .then((s) => (agent = { success: s.final_test.policies.ppo.success, tasks: s.final_test.tasks }))
      .catch(() => (agent = null));
  });
  // The picture: a real recorded game, drawn as a line from link to link.
  const EXAMPLE = { task: 1522, run: 'ppo1' } as const;
  let example = $state<Route | null>(null);
  $effect(() => {
    data.routes(EXAMPLE.task).then((r) => (example = r[EXAMPLE.run] ?? null)).catch(() => (example = null));
  });
  const percent = (x: number) => (100 * x).toLocaleString('tr-TR', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
</script>

<section class="card intro" aria-labelledby="intro-title">
  <div class="hero">
  <div>
  <h1 id="intro-title">Bağlantıdan bağlantıya, hedefe</h1>
  <p>Bir Vikipedi maddesinden başla, yalnız sayfadaki bağlantılara tıklayarak hedef maddeye ulaş. Aynı oyunu yapay zekâ
    ajanları da oynadı: onlar da hedefe kaç tık kaldığını görmeden karar verdi. Oyunun bitince rotan rakibinkiyle adım adım
    yan yana gelir.
    {#if agent}PPO ajanının nihai testteki başarı oranı %{percent(agent.success)} ({agent.tasks.toLocaleString('tr-TR')} görev).{/if}</p>
  <p class="ways">
    <a href={href('izle', EXAMPLE.task, { run: EXAMPLE.run })}>Bir ajanın oyununu izle</a>
    <a href={href('karsilastir', 1522, { ajanlar: 'ppo1,n4' })}>İki ajanı haritada karşılaştır</a>
    <a href={href('sonuclar')}>Bütün ajanların sonuçları</a>
    <a href={href('arastirma')}>Oyunun arkasındaki araştırma</a>
  </p>
  </div>
  {#if example}
    <figure>
      <ol class="line">
        {#each example[0] as v, i (i)}<li style:--i={i}>{titles[v]}</li>{/each}
      </ol>
      <figcaption>Kayıtlı bir oyun: PPO ajanı bu yolu {example[3]} tıkta buldu.</figcaption>
    </figure>
  {/if}
  </div>
  <div class="head">
    <h2>Buradan başlayabilirsin</h2>
    <button class="btn" onclick={() => (draw += 1)}>Başka görevler getir</button>
  </div>
  <ul>
    {#each starters as t (t.id)}
      <li><a href={href('oyna', t.id)} onclick={() => forgetFinished(t.id)} {@attach intent(() => warmTask('oyna', t))}><span class="pair"><span>{titles[t.start]}</span> <span class="arrow" aria-hidden="true">→</span>
        <span class="target">{titles[t.target]}</span></span><span class="d">{t.group} tık</span></a></li>
    {/each}
  </ul>
</section>

<style>
  .intro { padding: 2rem 2.1rem 1.7rem; margin-bottom: 1rem; }
  .hero { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 1fr); gap: 2.5rem; align-items: center; }
  h1 { margin: 0 0 0.7rem; font-size: clamp(1.9rem, 4vw, 2.7rem); line-height: 1.12; letter-spacing: -0.015em; }
  p { margin: 0 0 1rem; max-width: 66ch; }
  .ways { display: flex; flex-wrap: wrap; gap: 0.4rem 1.4rem; font-weight: 600; margin: 0; }
  figure { margin: 0; background: var(--inset); border-radius: var(--radius); padding: 1.3rem 1.5rem; }
  figcaption { font-size: 0.84rem; color: var(--muted); margin-top: 0.8rem; }
  .line { list-style: none; margin: 0; padding: 0; }
  .line li { position: relative; padding: 0.32rem 0 0.32rem 2rem; font-weight: 600; }
  .line li::before { content: ''; position: absolute; left: 0.2rem; top: 50%; width: 14px; height: 14px; margin-top: -7px; border-radius: 50%;
    background: var(--card); border: 3.5px solid var(--accent); box-sizing: border-box; z-index: 1; }
  .line li:not(:first-child)::after { content: ''; position: absolute; left: calc(0.2rem + 5.25px); top: -50%; height: 100%; width: 3.5px; background: var(--accent);
    transform-origin: top; animation: draw 0.35s ease-out both; animation-delay: calc(var(--i) * 0.3s); }
  .line li:last-child { color: var(--goal); }
  .line li:last-child::before { background: var(--goal); border-color: var(--goal); }
  @keyframes draw { from { transform: scaleY(0); } }
  @media (prefers-reduced-motion: reduce) { .line li::after { animation: none; } }
  .head { display: flex; justify-content: space-between; align-items: center; gap: 1rem; margin: 1.7rem 0 0.7rem; }
  h2 { font-family: var(--sans); font-size: 1.05rem; margin: 0; }
  ul { list-style: none; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 280px), 1fr)); gap: 0.6rem; }
  li a { display: flex; justify-content: space-between; align-items: center; gap: 0.8rem; height: 100%; padding: 0.75rem 1rem; border-radius: 12px;
    background: var(--inset); border: 1px solid transparent; color: var(--ink); text-decoration: none; font-weight: 600; }
  li a:hover { background: var(--accent-soft); border-color: var(--accent); }
  .arrow, .d { color: var(--muted); }
  .d { font-size: 0.82rem; font-weight: 500; white-space: nowrap; }
  .target { color: var(--goal); }
  @media (max-width: 900px) { .hero { grid-template-columns: 1fr; gap: 1.4rem; } }
  @media (max-width: 800px) { .intro { padding: 1.3rem 1.2rem; } }
</style>
