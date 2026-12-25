<script lang="ts">
  import { href, router, type Screen } from './lib/router.svelte';
  import Play from './screens/Play.svelte';
  import Compare from './screens/Compare.svelte';
  import Research from './screens/Research.svelte';
  import Results from './screens/Results.svelte';
  import Watch from './screens/Watch.svelte';
  import { unfinishedGame } from './lib/saved';
  import { BILGE_URL, LICENCE_URL } from './lib/source';
  import { theme } from './lib/theme.svelte';

  const tabs: { screen: Screen; label: string }[] = [
    { screen: 'oyna', label: 'Oyna' },
    { screen: 'izle', label: 'İzle' },
    { screen: 'karsilastir', label: 'Karşılaştır' },
    { screen: 'sonuclar', label: 'Sonuçlar' },
    { screen: 'arastirma', label: 'Araştırma' },
  ];
  const route = $derived(router.current);
  const NAMES: Record<Screen, string> = { oyna: 'Oyna', izle: 'İzle', karsilastir: 'Karşılaştır', sonuclar: 'Sonuçlar', arastirma: 'Araştırma' };
  // Coming back from another screen, the first tab leads to the game that was left; pressed again, to the task list.
  const tabTask = (s: Screen) => {
    if (s === 'izle' || s === 'karsilastir') return route.task;
    return s === 'oyna' && route.screen !== 'oyna' ? (unfinishedGame()?.task ?? null) : null;
  };
  $effect(() => {
    document.title = `${NAMES[route.screen]}${route.task === null ? '' : ` · görev #${route.task}`} · Wikirace`;
  });
</script>

<a class="skip" href="#icerik" onclick={(e) => { e.preventDefault(); document.getElementById('icerik')?.focus(); }}>İçeriğe geç</a>

<header class="bar">
  <a class="brand" href={href('oyna')}>
    <svg class="mark" viewBox="0 0 28 28" aria-hidden="true">
      <path d="M6 7 H15 a5 5 0 0 1 5 5 V20" /><circle cx="6" cy="7" r="4" /><circle class="goal" cx="20" cy="21" r="4.5" />
    </svg>
    <span class="name">Wikirace</span>
    <span class="sub">Türkçe Vikipedi</span>
  </a>
  <nav aria-label="Ekranlar">
    {#each tabs as t (t.screen)}
      <a class={['tab', { active: route.screen === t.screen }]} aria-current={route.screen === t.screen ? 'page' : undefined}
        href={href(t.screen, tabTask(t.screen))}>{t.label}</a>
    {/each}
  </nav>
  <button class="theme" onclick={theme.toggle} aria-label={theme.current === 'dark' ? 'Açık temaya geç' : 'Koyu temaya geç'}
    title={theme.current === 'dark' ? 'Açık tema' : 'Koyu tema'}>
    <svg viewBox="0 0 24 24" aria-hidden="true">
      {#if theme.current === 'dark'}
        <circle cx="12" cy="12" r="4.2" /><path d="M12 3v2.2M12 18.8V21M3 12h2.2M18.8 12H21M5.6 5.6l1.6 1.6M16.8 16.8l1.6 1.6M18.4 5.6l-1.6 1.6M7.2 16.8l-1.6 1.6" />
      {:else}
        <path d="M20 14.2A8.2 8.2 0 0 1 9.8 4a8.2 8.2 0 1 0 10.2 10.2z" />
      {/if}
    </svg>
  </button>
</header>

<main id="icerik" tabindex="-1">
  {#if route.screen === 'oyna'}
    <Play task={route.task} />
  {:else if route.screen === 'izle'}
    <Watch task={route.task} run={route.params.get('run')} step={route.params.get('adim')} />
  {:else if route.screen === 'sonuclar'}
    <Results />
  {:else if route.screen === 'arastirma'}
    <Research section={route.params.get('bolum')} />
  {:else}
    <Compare task={route.task} agents={route.params.get('ajanlar')} />
  {/if}
</main>

<footer class="site">
  Madde metinleri <a href="https://tr.wikipedia.org" target="_blank" rel="noopener noreferrer">Türkçe Vikipedi</a>'den,
  <a href={LICENCE_URL} target="_blank" rel="noopener noreferrer license">CC BY-SA 4.0</a> ·
  <a href={BILGE_URL} target="_blank" rel="noopener noreferrer">Bilge ile geliştirilmiştir</a>
</footer>

<style>
  .site { text-align: center; padding: 0.5rem 1rem 1.5rem; font-size: 0.8rem; color: var(--muted); }
  .bar { background: var(--card); border-bottom: 1px solid var(--line); display: flex; align-items: center; column-gap: 1.6rem; padding: 0 1.5rem; min-height: 60px; }
  .brand { color: var(--ink); text-decoration: none; display: flex; align-items: center; gap: 0.55rem; }
  .mark { width: 28px; height: 28px; fill: var(--accent); }
  .mark path { fill: none; stroke: var(--accent); stroke-width: 3; }
  .mark .goal { fill: var(--goal); }
  .name { font-family: var(--serif); font-weight: 700; font-size: 1.35rem; }
  .sub { font-size: 0.82rem; color: var(--muted); padding-top: 0.25rem; }
  nav { display: flex; gap: 0.2rem; align-self: stretch; align-items: center; }
  .tab { color: var(--muted); text-decoration: none; padding: 0.4rem 0.95rem; border-radius: 999px; font-weight: 600; }
  .tab:hover { color: var(--ink); background: var(--inset); }
  .tab.active { color: var(--accent-ink); background: var(--accent-soft); }
  .theme { margin-left: auto; width: 40px; height: 40px; border-radius: 50%; border: 1px solid var(--line); background: var(--inset); color: var(--ink);
    display: grid; place-items: center; flex: none; }
  .theme:hover { border-color: var(--accent); }
  .theme svg { width: 20px; height: 20px; fill: none; stroke: currentColor; stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }
  .skip { position: absolute; left: 0.5rem; top: -3rem; background: var(--card); color: var(--ink); padding: 0.5rem 0.9rem; border-radius: 8px;
    font-weight: 600; z-index: 10; }
  .skip:focus { top: 0.5rem; }
  main:focus { outline: none; }
  main { max-width: 1360px; margin: 0 auto; padding: 1.25rem 1.5rem 3rem; }
  @media (max-width: 760px) {
    .sub { display: none; }
    .bar { display: grid; grid-template-columns: 1fr auto; padding: 0.5rem 0.75rem 0.4rem; row-gap: 0.3rem; }
    nav { grid-row: 2; grid-column: 1 / -1; justify-content: space-between; }
    .tab { padding: 0.35rem 0.7rem; font-size: 0.93rem; }
    main { padding: 0.9rem 0.75rem 2rem; }
  }
  @media (max-width: 440px) { .tab { padding: 0.35rem 0.45rem; font-size: 0.86rem; } nav { gap: 0; } }
</style>
