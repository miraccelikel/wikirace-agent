<script lang="ts">
  // Results: what every agent did over all its recorded games, for the selection set and the final test.
  import ResultBars from '../components/ResultBars.svelte';
  import { outcome, OUTCOME_COLORS, OUTCOME_NAMES, type BarRow } from '../lib/compare';
  import { data } from '../lib/data';
  import type { Summary } from '../lib/data/types';
  import { FAMILY_NAMES, SET_NAMES, type Family } from '../lib/names';

  let summary = $state<Summary | null>(null);
  let error = $state<string | null>(null);
  $effect(() => {
    data.results().then((s) => (summary = s)).catch((e) => (error = String(e)));
  });

  const n = (x: number) => x.toLocaleString('tr-TR');
  const FAMILY_ORDER: Family[] = ['ranker', 'supervised', 'extra_label', 'tree', 'dagger', 'ppo'];
  function selectionRows(s: Summary): BarRow[] {
    const codeOf = new Map(Object.entries(s.selection.families).map(([code, fam]) => [fam, code]));
    return FAMILY_ORDER.flatMap((fam) => {
      const a = s.selection.agents[codeOf.get(fam) ?? ''];
      if (!a) return [];
      const seeds = a.games / s.selection.tasks;
      return [{ id: fam, name: FAMILY_NAMES[fam], note: seeds > 1 ? `${seeds} tohum · ${n(a.games)} oyun` : undefined,
        outcome: outcome(a.all_games.optimal, a.all_games.within1, a.win_rate), spl: a.spl }];
    });
  }
  function finalRows(s: Summary): BarRow[] {
    const { ranker, ppo } = s.final_test.policies;
    return [
      { id: 'ranker', name: FAMILY_NAMES.ranker, outcome: outcome(ranker.optimal, ranker.within1, ranker.success), spl: ranker.spl },
      { id: 'ppo', name: FAMILY_NAMES.ppo, note: `${ppo.runs} tohum ortalaması`, outcome: outcome(ppo.optimal, ppo.within1, ppo.success), spl: ppo.spl },
    ];
  }
</script>

{#if error}
  <p class="card error" role="alert">Veri yüklenemedi: {error}</p>
{:else if !summary}
  <p class="loading" role="status">Yükleniyor…</p>
{:else}
  <section class="card results">
    <h1>Her 100 görevde ne oluyor?</h1>
    <p class="lead">Ajanların bütün oyunları dört sonuca ayrılır: en kısa yolla galibiyet, bir tık fazlasıyla galibiyet, daha uzun
      galibiyet ve kayıp. SPL kazanılan oyunda en kısa yol ÷ tık sayısıdır, kayıpta 0.</p>
    <div class="legend">
      {#each Object.entries(OUTCOME_NAMES) as [k, label] (k)}
        <span><i style:background={OUTCOME_COLORS[k as keyof typeof OUTCOME_COLORS]}></i>{label}</span>
      {/each}
    </div>
    <ResultBars rows={selectionRows(summary)} setLabel={SET_NAMES.selection} caption={`${n(summary.selection.tasks)} görev`} />
    <div class="final">
      <ResultBars rows={finalRows(summary)} setLabel={SET_NAMES.final_test}
        caption={`${n(summary.final_test.tasks)} görev · yalnız iki ajan ölçüldü`} />
    </div>
  </section>
{/if}

<style>
  .loading { color: var(--muted); }
  .error { padding: 1rem 1.2rem; color: var(--brick); }
  .results { padding: 1.5rem 1.75rem; }
  h1 { margin: 0 0 0.3rem; font-size: 1.6rem; }
  .lead { margin: 0 0 0.9rem; color: var(--muted); max-width: 80ch; }
  .legend { display: flex; flex-wrap: wrap; gap: 0.4rem 1.2rem; font-size: 0.85rem; color: var(--muted); margin-bottom: 0.9rem; }
  .legend span { display: inline-flex; align-items: center; gap: 0.4rem; }
  .legend i { width: 22px; height: 12px; border-radius: 3px; }
  .final { margin-top: 1.4rem; padding-top: 1rem; border-top: 1px solid var(--line); }
</style>
