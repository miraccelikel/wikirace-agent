<script lang="ts">
  import { href, router, type Screen } from './lib/router.svelte';
  import Play from './screens/Play.svelte';
  import Placeholder from './screens/Placeholder.svelte';

  const tabs: { screen: Screen; label: string }[] = [
    { screen: 'oyna', label: 'Oyna' },
    { screen: 'izle', label: 'İzle' },
    { screen: 'karsilastir', label: 'Karşılaştır' },
  ];
  const route = $derived(router.current);
</script>

<header class="bar">
  <a class="brand" href={href('oyna')}>
    <span class="name">Wikirace</span>
    <span class="sub">Türkçe Vikipedi</span>
  </a>
  <nav aria-label="Ekranlar">
    {#each tabs as t (t.screen)}
      <a class={['tab', { active: route.screen === t.screen }]} aria-current={route.screen === t.screen ? 'page' : undefined}
        href={href(t.screen, t.screen === 'oyna' ? null : route.task)}>{t.label}</a>
    {/each}
  </nav>
</header>

<main>
  {#if route.screen === 'oyna'}
    <Play task={route.task} />
  {:else if route.screen === 'izle'}
    <Placeholder title="İzle" text="Ajanın baktığı yerler ekranı sonraki aşamada eklenecek." />
  {:else}
    <Placeholder title="Karşılaştır" text="Harita ve sonuç ekranı sonraki aşamada eklenecek." />
  {/if}
</main>

<style>
  .bar { background: var(--navy); color: #fff; display: flex; align-items: center; gap: 2rem; padding: 0 1.5rem; height: 56px; }
  .brand { color: #fff; text-decoration: none; display: flex; align-items: baseline; gap: 0.6rem; }
  .name { font-family: var(--serif); font-weight: 700; font-size: 1.3rem; }
  .sub { font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: #b8cad4; }
  nav { display: flex; gap: 0.25rem; height: 100%; }
  .tab { color: #d5e2e8; text-decoration: none; padding: 0 1rem; display: flex; align-items: center; font-weight: 500;
    border-bottom: 3px solid transparent; }
  .tab:hover { color: #fff; }
  .tab.active { color: #fff; border-bottom-color: #3fb8ac; }
  main { max-width: 1360px; margin: 0 auto; padding: 1.25rem 1.5rem 3rem; }
</style>
