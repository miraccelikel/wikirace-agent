<script lang="ts">
  import { href, router, type Screen } from './lib/router.svelte';
  import Play from './screens/Play.svelte';
  import Compare from './screens/Compare.svelte';
  import Results from './screens/Results.svelte';
  import Watch from './screens/Watch.svelte';

  const tabs: { screen: Screen; label: string }[] = [
    { screen: 'oyna', label: 'Oyna' },
    { screen: 'izle', label: 'İzle' },
    { screen: 'karsilastir', label: 'Karşılaştır' },
    { screen: 'sonuclar', label: 'Sonuçlar' },
  ];
  const route = $derived(router.current);
  const NAMES: Record<Screen, string> = { oyna: 'Oyna', izle: 'İzle', karsilastir: 'Karşılaştır', sonuclar: 'Sonuçlar' };
  $effect(() => {
    document.title = `${NAMES[route.screen]}${route.task === null ? '' : ` · görev #${route.task}`} · Wikirace`;
  });
</script>

<a class="skip" href="#icerik" onclick={(e) => { e.preventDefault(); document.getElementById('icerik')?.focus(); }}>İçeriğe geç</a>

<header class="bar">
  <a class="brand" href={href('oyna')}>
    <span class="name">Wikirace</span>
    <span class="sub">Türkçe Vikipedi</span>
  </a>
  <nav aria-label="Ekranlar">
    {#each tabs as t (t.screen)}
      <a class={['tab', { active: route.screen === t.screen }]} aria-current={route.screen === t.screen ? 'page' : undefined}
        href={href(t.screen, t.screen === 'oyna' || t.screen === 'sonuclar' ? null : route.task)}>{t.label}</a>
    {/each}
  </nav>
</header>

<main id="icerik" tabindex="-1">
  {#if route.screen === 'oyna'}
    <Play task={route.task} />
  {:else if route.screen === 'izle'}
    <Watch task={route.task} run={route.params.get('run')} step={route.params.get('adim')} />
  {:else if route.screen === 'sonuclar'}
    <Results />
  {:else}
    <Compare task={route.task} agents={route.params.get('ajanlar')} />
  {/if}
</main>

<style>
  .bar { background: var(--navy); color: #fff; display: flex; flex-wrap: wrap; align-items: center; column-gap: 2rem; padding: 0 1.5rem; min-height: 56px; }
  .brand { color: #fff; text-decoration: none; display: flex; align-items: baseline; gap: 0.6rem; }
  .name { font-family: var(--serif); font-weight: 700; font-size: 1.3rem; }
  .sub { font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: #b8cad4; }
  nav { display: flex; gap: 0.25rem; align-self: stretch; }
  .tab { color: #d5e2e8; text-decoration: none; padding: 0 1rem; display: flex; align-items: center; font-weight: 500;
    border-bottom: 3px solid transparent; }
  .tab:hover { color: #fff; }
  .tab.active { color: #fff; border-bottom-color: #3fb8ac; }
  .skip { position: absolute; left: 0.5rem; top: -3rem; background: #fff; color: var(--navy); padding: 0.5rem 0.9rem; border-radius: 8px;
    font-weight: 600; z-index: 10; }
  .skip:focus { top: 0.5rem; }
  .bar :focus-visible { outline-color: #fff; }
  main:focus { outline: none; }
  main { max-width: 1360px; margin: 0 auto; padding: 1.25rem 1.5rem 3rem; }
  @media (max-width: 600px) { .sub { display: none; } .bar { column-gap: 1rem; padding: 0 0.8rem; } .tab { padding: 0 0.6rem; } main { padding: 1rem 0.75rem 2rem; } }
</style>
