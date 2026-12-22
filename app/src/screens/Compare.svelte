<script lang="ts">
  // Compare: the single-task map of up to three agents and their routes.
  import { untrack } from 'svelte';
  import Failure from '../components/Failure.svelte';
  import RouteChain from '../components/RouteChain.svelte';
  import RouteMap from '../components/RouteMap.svelte';
  import TaskPicker from '../components/TaskPicker.svelte';
  import { data } from '../lib/data';
  import type { Route, Routes, RunId, Task, Trace } from '../lib/data/types';
  import {
    assignSlots, buildMap, HEAD, MAX_SELECTED, recordedDistances, SLOT_COLORS, TAIL,
  } from '../lib/compare';
  import { failureOf, type Failure as FailureInfo } from '../lib/failure';
  import { REASON_NAMES, RUNS, runName } from '../lib/names';
  import { href, router } from '../lib/router.svelte';

  let { task, agents }: { task: number | null; agents: string | null } = $props();

  const ALL_RUNS = Object.keys(RUNS) as RunId[];
  const DEFAULT: RunId[] = ['ppo0', 'n4'];
  const selected = $derived.by(() => {
    const asked = (agents ?? '').split(',').filter((r): r is RunId => ALL_RUNS.includes(r as RunId));
    return [...new Set(asked.length ? asked : DEFAULT)].slice(0, MAX_SELECTED);
  });

  let slots = $state<(RunId | null)[]>([]);
  $effect(() => {
    const s = selected;
    slots = assignSlots(untrack(() => slots), s);
  });
  const colors = $derived(new Map(slots.flatMap((r, i) => (r ? [[r, SLOT_COLORS[i]] as [RunId, string]] : []))));

  let titles = $state<string[] | null>(null);
  let tasks = $state<Task[] | null>(null);
  let error = $state<string | null>(null);
  $effect(() => {
    Promise.all([data.titles(), data.tasks()])
      .then(([t, ts]) => {
        titles = t;
        tasks = ts;
      })
      .catch((e) => (error = String(e)));
  });
  const current = $derived(tasks && task !== null ? (tasks[task] ?? null) : null);

  let routes = $state<Routes | null>(null);
  let d0 = $state<number | null>(null);
  let traces = $state<Partial<Record<RunId, Trace>>>({});
  $effect(() => {
    const t = current;
    routes = null;
    d0 = null;
    traces = {};
    if (!t) return;
    data.routes(t.id).then((r) => (routes = r)).catch(() => (routes = {}));
    data.startDistance(t.id).then((d) => {
      if (current === t) d0 = d;
    }).catch(() => {});
  });
  $effect(() => {
    const t = current;
    for (const r of selected) {
      if (!t || untrack(() => traces[r])) continue;
      data.trace(r, t.id).then((tr) => {
        if (current === t) traces = { ...traces, [r]: tr };
      }).catch(() => {});
    }
  });

  const shown = $derived(slots.filter((r): r is RunId => r !== null && selected.includes(r)));
  const ready = $derived(shown.length > 0 && shown.every((r) => traces[r]));
  const map = $derived.by(() => {
    if (!ready) return null;
    const inputs = shown.map((r) => ({ run: r, trace: traces[r]! }));
    return buildMap(inputs, recordedDistances(inputs.map((i) => i.trace)));
  });

  function why(r: RunId): string | null {
    if (routes && !routes[r]) return 'kayıt yok';
    if (!selected.includes(r) && selected.length >= MAX_SELECTED) return 'en çok üç ajan';
    return null;
  }
  function toggle(r: RunId): void {
    const next = selected.includes(r) ? selected.filter((x) => x !== r) : [...selected, r];
    if (next.length === 0) return;
    router.go('karsilastir', task, { ajanlar: next.join(',') });
  }

  let pointed = $state<RunId | null>(null); // the route row under the pointer, singled out on the map
</script>

{#if error}
  <p class="card error" role="alert">Veri yüklenemedi: {error}</p>
{:else if !titles || !tasks}
  <p class="loading" role="status">Yükleniyor…</p>
{:else}
  {#if task === null || !current}
    {#if task !== null}<p class="card error" role="alert">#{task} numaralı görev seçim kümesinde yok.</p>{/if}
    <p class="card example">Örnek: <a href={href('karsilastir', 1522, { ajanlar: 'ppo1,n4' })}>görev #1522 · Aile (dizi) → Golden Retriever,
      PPO ajanı ve sıralayıcıya uyan ajan</a></p>
    <TaskPicker {tasks} {titles} screen="karsilastir" params={{ ajanlar: selected.join(',') }} title="Haritada karşılaştırılacak görevi seç"
      lead="Seçtiğin ajanların aynı görevdeki rotaları, hedefe uzaklığa göre dizilmiş bir haritada." />
  {:else}
    <section class="card head" aria-label="Görev ve ajanlar">
      <div class="pair">
        <div><span class="eyebrow">Başlangıç</span><strong>{titles[current.start]}</strong></div>
        <span class="arrow" aria-hidden="true">→</span>
        <div><span class="eyebrow target">Hedef</span><strong class="target">{titles[current.target]}</strong></div>
        <span class="meta">Görev #{current.id} · seçim kümesi{d0 !== null ? ` · en kısa yol ${d0} tık` : ''}</span>
        <a class="other" href={href('karsilastir', null, { ajanlar: selected.join(',') })}>Başka görev seç</a>
      </div>
      <fieldset class="agents">
        <legend>Ajanlar <span>(en çok üç; her biri kendi renginde{selected.length >= MAX_SELECTED ? ' · üç ajan seçili, yenisi için birini kaldır' : ''})</span></legend>
        {#each ALL_RUNS as r (r)}
          {@render chip(r)}
        {/each}
      </fieldset>
    </section>

    <section class="card mapcard" aria-label="Görev haritası">
      <div class="legend">
        <span><i class="sw rej"></i>Reddedilen öneri (gri)</span>
        <span><b class="plus">+k</b>İlk 10'un dışında: sayfada hedefe bir adım yaklaştıran, ama ajanın baktığı 10 aday arasında olmayan bağlantı sayısı</span>
        <span><i class="sw gap"></i>Uzun rotada gösterilmeyen tıklar</span>
      </div>
      {#if map}
        <RouteMap {map} {titles} {colors} start={current.start} target={current.target} focus={pointed} />
      {:else}
        <p class="loading" role="status">Harita hazırlanıyor…</p>
      {/if}
      <ul class="routes">
        {#each shown as r (r)}{@render routeRow(r, routes?.[r] ?? null, current.id, titles, traces[r] ? failureOf(traces[r]) : null)}{/each}
      </ul>
    </section>
  {/if}
{/if}

{#snippet routeRow(r: RunId, route: Route | null, id: number, names: string[], failure: FailureInfo | null)}
  <li onpointerenter={() => (pointed = r)} onpointerleave={() => (pointed = null)}>
    <div class="who"><i class="dot" style:background={colors.get(r)}></i>{runName(r)}
      {#if !route}<span class="muted">kayıt yok</span>
      {:else if route[1]}<span class="win">{route[3]} tıkta ulaştı</span>
      {:else}<span class="loss">{REASON_NAMES[route[2]]}</span>{/if}
      <a class="watch" href={href('izle', id, { run: r })}>Kararlarını izle</a>
    </div>
    {#if route}<RouteChain path={route[0]} titles={names} head={HEAD + 1} tail={TAIL + 1} stuck={failure?.step} />{/if}
    {#if failure}<Failure {failure} titles={names} />{/if}
  </li>
{/snippet}

{#snippet chip(r: RunId)}
  <button class={['chip', { on: selected.includes(r) }]} aria-pressed={selected.includes(r)} disabled={why(r) !== null} onclick={() => toggle(r)}
    title={why(r) ? `Seçilemez: ${why(r)}` : undefined}>
    <i class="dot" style:background={selected.includes(r) ? colors.get(r) : 'transparent'}></i>{runName(r)}{#if why(r) === 'kayıt yok'}<small> · kayıt yok</small>{/if}
  </button>
{/snippet}

<style>
  .loading { color: var(--muted); }
  .error { padding: 1rem 1.2rem; color: var(--brick); }
  .example { padding: 0.8rem 1.2rem; margin: 0 0 1rem; }
  .head { padding: 1rem 1.4rem; margin-bottom: 1rem; }
  .pair { display: flex; align-items: center; gap: 0.9rem; flex-wrap: wrap; }
  .pair div { display: flex; flex-direction: column; }
  .pair strong { font-family: var(--serif); font-size: 1.2rem; }
  .eyebrow.target, .target { color: var(--brick); }
  .arrow { font-size: 1.3rem; color: var(--muted); }
  .meta { color: var(--muted); font-size: 0.88rem; margin-left: auto; }
  .agents { border: none; padding: 0; margin: 0.9rem 0 0; display: flex; flex-wrap: wrap; gap: 0.4rem; }
  legend { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); margin-bottom: 0.4rem; }
  legend span { text-transform: none; letter-spacing: 0; font-weight: 400; }
  .chip { display: inline-flex; align-items: center; gap: 0.4rem; border: 1px solid var(--line); background: #fff; border-radius: 999px;
    padding: 0.3rem 0.75rem; color: var(--ink); font-size: 0.86rem; }
  .chip.on { border-color: var(--navy); font-weight: 600; box-shadow: inset 0 0 0 1px var(--navy); }
  .chip:disabled { color: #7d8b93; cursor: not-allowed; background: #f6f8f9; }
  .chip small { font-size: 0.75rem; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; border: 1.5px solid #8fa6b1; flex: none; }
  .chip.on .dot, .routes .dot { border-color: transparent; }
  .mapcard { padding: 1rem 1.2rem 1.2rem; }
  .legend { display: flex; flex-wrap: wrap; gap: 1.2rem; font-size: 0.8rem; color: var(--muted); margin-bottom: 0.6rem; }
  .legend span { display: inline-flex; align-items: center; gap: 0.4rem; }
  .sw { display: inline-block; width: 22px; height: 12px; border-radius: 3px; }
  .sw.rej { background: #f4f6f7; border: 1px dashed #a9b8bf; }
  .plus { font-size: 0.78rem; }
  .sw.gap { border: 1px dashed #536570; }
  .routes { list-style: none; margin: 1rem 0 0; padding: 0; border-top: 1px solid var(--line); }
  .routes li { padding: 0.6rem 0; border-bottom: 1px solid var(--line); }
  .who { display: flex; align-items: center; gap: 0.5rem; font-weight: 600; margin-bottom: 0.25rem; flex-wrap: wrap; }
  .win { color: var(--teal); }
  .loss { color: var(--brick); }
  .muted { color: var(--muted); font-weight: 400; }
  .watch { margin-left: auto; font-weight: 500; font-size: 0.86rem; }
</style>
