<script lang="ts">
  // Compare: the single-task map of up to three agents, its replay, the distance chart and the routes.
  import { onDestroy, untrack } from 'svelte';
  import { prefersReducedMotion, Tween } from 'svelte/motion';
  import DistanceChart from '../components/DistanceChart.svelte';
  import Failure from '../components/Failure.svelte';
  import LoadError from '../components/LoadError.svelte';
  import RouteChain from '../components/RouteChain.svelte';
  import RouteMap from '../components/RouteMap.svelte';
  import TaskPicker from '../components/TaskPicker.svelte';
  import { data } from '../lib/data';
  import type { Route, Routes, RunId, Task, Trace } from '../lib/data/types';
  import {
    assignSlots, bestInput, buildMap, HEAD, type LineId, optimalRoute, MAX_SELECTED, recordedDistances, SLOT_COLORS, TAIL,
  } from '../lib/compare';
  import { shortestPath } from '../lib/graph';
  import { failureOf, type Failure as FailureInfo } from '../lib/failure';
  import { lineName, REASON_NAMES, RUNS, runName } from '../lib/names';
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
  const colors = $derived(new Map<LineId, string>([...slots.flatMap((r, i) => (r ? [[r, SLOT_COLORS[i]] as [LineId, string]] : [])), ['best', 'var(--goal)']]));

  let titles = $state<string[] | null>(null);
  let tasks = $state<Task[] | null>(null);
  // A failed download is not a missing record: it is said so and tried again (attempt counts the tries).
  let failed = $state(false);
  let attempt = $state(0);
  function retry(): void {
    failed = false;
    attempt += 1;
  }
  $effect(() => {
    void attempt;
    Promise.all([data.titles(), data.tasks()])
      .then(([t, ts]) => {
        titles = t;
        tasks = ts;
      })
      .catch(() => (failed = true));
  });
  const current = $derived(tasks && task !== null ? (tasks[task] ?? null) : null);

  let routes = $state<Routes | null>(null);
  let d0 = $state<number | null>(null);
  let traces = $state<Partial<Record<RunId, Trace>>>({});
  $effect(() => {
    void current;
    routes = null;
    d0 = null;
    traces = {};
    computed = null;
    failed = false;
  });
  $effect(() => {
    const t = current;
    void attempt;
    if (!t) return;
    data.routes(t.id).then((r) => {
      if (current === t) routes = r;
    }).catch(() => {
      if (current === t) failed = true;
    });
    data.startDistance(t.id).then((d) => {
      if (current === t) d0 = d;
    }).catch(() => {
      if (current === t) failed = true;
    });
  });
  $effect(() => {
    const t = current;
    void attempt;
    for (const r of selected) {
      if (!t || untrack(() => traces[r])) continue;
      data.trace(r, t.id).then((tr) => {
        if (current === t) traces = { ...traces, [r]: tr };
      }).catch(() => {
        if (current === t) failed = true;
      });
    }
  });

  const shown = $derived(slots.filter((r): r is RunId => r !== null && selected.includes(r)));
  const ready = $derived(shown.length > 0 && shown.every((r) => traces[r]));
  const inputs = $derived(ready ? shown.map((r) => ({ run: r, trace: traces[r]! })) : []);

  // A shortest route: the record of an agent that found one, a selected agent first; else computed on the link graph,
  // which is downloaded (2.7 MB) only then and only after the map is there.
  const found = $derived(routes && d0 !== null ? optimalRoute(routes, d0, [...selected, ...ALL_RUNS]) : null);
  let computed = $state.raw<number[] | null>(null);
  $effect(() => {
    const t = current;
    void attempt;
    if (!t || !routes || d0 === null || found || !ready || untrack(() => computed)) return;
    data.reverseGraph().then((g) => {
      if (current === t) computed = shortestPath(g, t.start, t.target);
    }).catch(() => {
      if (current === t) failed = true;
    });
  });
  const best = $derived(found?.path ?? computed);
  let withBest = $state(true); // whether it is drawn on the map

  const dist = $derived({ ...recordedDistances(inputs.map((i) => i.trace)), ...(best ? bestInput(best).dist : {}) });
  let proposals = $state(false); // whether the proposals not taken are drawn
  const map = $derived(inputs.length ? buildMap(best && withBest ? [...inputs, bestInput(best).input] : inputs, dist, proposals) : null);

  // Replay: cursor is the number of clicks played, null when the whole games are shown; at follows it smoothly.
  const longest = $derived(Math.max(0, ...inputs.map((i) => i.trace.path.length - 1)));
  let cursor = $state<number | null>(null);
  let playing = $state(false);
  const at = new Tween(0);
  let timer: ReturnType<typeof setTimeout> | undefined;
  function stop(): void {
    clearTimeout(timer);
    playing = false;
  }
  function seek(click: number | null): void {
    stop();
    cursor = click;
    at.set(click ?? 0, { duration: 0 });
  }
  function advance(): void {
    if (cursor === null || cursor >= longest) return stop();
    const from = cursor;
    // Clicks hidden in a gap box go by quickly; the ones on the map take their time.
    const moves = inputs.some(({ run }) => {
      const s = map?.stops[run];
      return s && s[from + 1] !== undefined && s[from + 1] !== s[from];
    });
    const ms = moves ? 750 : 45;
    cursor = from + 1;
    at.set(cursor, { duration: prefersReducedMotion.current ? 0 : ms * 0.8 });
    timer = setTimeout(advance, ms);
  }
  function togglePlay(): void {
    if (playing) return stop();
    if (cursor === null || cursor >= longest) seek(0);
    playing = true;
    timer = setTimeout(advance, 350);
  }
  onDestroy(stop);
  $effect(() => {
    void inputs;
    untrack(() => {
      seek(null);
      picked = null;
    });
  });

  let zoom = $state(1);
  const rescale = (by: number) => (zoom = Math.min(2, Math.max(0.5, Math.round((zoom + by) * 4) / 4)));

  let picked = $state<string | null>(null); // the box whose details are open
  const box = $derived(map?.nodes.find((n) => n.key === picked) ?? null);
  /** The clicks a gap box stands for, with their pages. */
  const hidden = $derived.by(() => {
    if (!box || box.kind !== 'gap') return [];
    const run = box.runs[0] as RunId; // a shortest route is never long enough to be shortened
    return map!.stops[run]!.flatMap((key, step) => (key === box.key ? [{ step, page: traces[run]!.path[step] }] : []));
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

  let pointed = $state<LineId | null>(null); // the route row under the pointer, singled out on the map
</script>

{#if !titles || !tasks}
  {#if failed}<LoadError onretry={retry} />{:else}<p class="loading" role="status">Yükleniyor…</p>{/if}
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
      {#if failed}<LoadError onretry={retry} />{/if}
      {#if map}
        <div class="tools">
          <button class="btn primary" onclick={togglePlay}>{playing ? 'Duraklat' : 'Yarışı oynat'}</button>
          <label class="scrub"><span class="sr-only">Tık</span>
            <input type="range" min="0" max={longest} value={cursor ?? longest} oninput={(e) => seek(Number(e.currentTarget.value))} /></label>
          <span class="clock">{cursor === null ? 'Oyunun tamamı' : `${cursor}. tık`}</span>
          {#if cursor !== null}<button class="btn" onclick={() => seek(null)}>Tamamını göster</button>{/if}
          <label class="check first"><input type="checkbox" bind:checked={withBest} disabled={!best} /> En kısa yol</label>
          <label class="check"><input type="checkbox" bind:checked={proposals} /> Seçilmeyen öneriler</label>
          <div class="zoom" role="group" aria-label="Yakınlaştırma">
            <button onclick={() => rescale(-0.25)} disabled={zoom <= 0.5} aria-label="Uzaklaştır">−</button>
            <button onclick={() => (zoom = 1)} aria-label="Özgün boyut">%{zoom * 100}</button>
            <button onclick={() => rescale(0.25)} disabled={zoom >= 2} aria-label="Yakınlaştır">+</button>
          </div>
        </div>
        <RouteMap {map} {titles} {colors} start={current.start} target={current.target} focus={pointed} at={cursor === null ? null : at.current} {zoom}
          selected={picked} onselect={(k) => (picked = k)} />
        {#if box}
          <section class="details" aria-label="Seçilen kutu">
            <div class="dhead"><h3>{box.page === null ? `${lineName(box.runs[0])}: gizlenen sayfalar` : titles[box.page]}</h3>
              <button class="btn" onclick={() => (picked = null)}>Kapat</button></div>
            {#if box.kind === 'gap'}
              <ol class="hiddenpages">
                {#each hidden as h (h.step)}<li><a href={href('izle', current.id, { run: box.runs[0] as RunId, adim: String(h.step + 1) })}>{h.step}. {titles[h.page]}</a>
                  <span>{dist[h.page] === undefined ? 'kayıt yok' : `${dist[h.page]} tık uzakta`}</span></li>{/each}
              </ol>
            {:else}
              <p>{box.d === 0 ? 'Hedef sayfa.' : `Buradan hedefe en az ${box.d} tık var.`}
                {#if box.outside}Yaklaştıran {box.outside} bağlantı, ajanın baktığı ilk 10 adayın dışındaydı.{/if}
                {#if box.kind === 'rejected'}Bir ajana önerildi ama seçilmedi; seçili ajanlardan hiçbiri buraya gitmedi.{/if}</p>
              <ul>
                {#if box.steps.best !== undefined}<li><i class="line"></i>En kısa yolun {box.steps.best === 0 ? 'başlangıcı' : `${box.steps.best}. tıkı`}</li>{/if}
                {#each box.runs.filter((r) => r !== 'best') as r (r)}<li><i class="dot" style:background={colors.get(r)}></i>{runName(r)}: {box.steps[r] === 0 ? 'buradan başladı' : `${box.steps[r]}. tıkta geldi`}{box.stuck?.includes(r) ? ', burada tıkandı' : ''}{box.ended?.includes(r) ? ', oyunu burada bitti' : ''}
                  <a href={href('izle', current.id, { run: r, adim: String(box.steps[r]! + 1) })}>Bu adımı izle</a></li>{/each}
              </ul>
            {/if}
          </section>
        {:else}
          <p class="tipline">Bir kutuya tıkla: kim, kaçıncı tıkta geldi. <b>+k ilk 10 dışında</b>: hedefe yaklaştıran ama ajanın baktığı 10 aday arasına girmeyen k bağlantı.</p>
        {/if}
        <DistanceChart {inputs} {titles} {colors} {cursor} onseek={seek} focus={pointed === 'best' ? null : pointed} />
      {:else if !failed}
        <p class="loading" role="status">Harita hazırlanıyor…</p>
      {/if}
      <ul class="routes">
        <li onpointerenter={() => (pointed = best && withBest ? 'best' : null)} onpointerleave={() => (pointed = null)}>
          <div class="who"><i class="line"></i>En kısa yol {#if d0 !== null}<span class="win">{d0} tık</span>{/if}</div>
          {#if best}
            <RouteChain path={best} {titles} head={9} tail={9} />
            <p class="how">{found ? `Bu yolu ${runName(found.run)} buldu.` : 'Kayıtlı ajanların hiçbiri bu uzunlukta bir yol bulamadı; bağlantı grafından hesaplandı.'}
              Aynı uzunlukta başka yollar da olabilir.</p>
          {:else if !failed}<p class="how" role="status">Hesaplanıyor…</p>{/if}
        </li>
        {#each shown as r (r)}{@render routeRow(r, routes?.[r] ?? null, current.id, titles, traces[r] ? failureOf(traces[r]) : null)}{/each}
      </ul>
    </section>
  {/if}
{/if}

{#snippet routeRow(r: RunId, route: Route | null, id: number, names: string[], failure: FailureInfo | null)}
  <li onpointerenter={() => (pointed = r)} onpointerleave={() => (pointed = null)}>
    <div class="who"><i class="dot" style:background={colors.get(r)}></i>{runName(r)}
      {#if !route}<span class="muted">{routes ? 'kayıt yok' : ''}</span>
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
  .error { padding: 1rem 1.2rem; color: var(--fail); }
  .example { padding: 0.8rem 1.2rem; margin: 0 0 1rem; }
  .head { padding: 1rem 1.4rem; margin-bottom: 1rem; }
  .pair { display: flex; align-items: center; gap: 0.9rem; flex-wrap: wrap; }
  .pair div { display: flex; flex-direction: column; }
  .pair strong { font-family: var(--serif); font-size: 1.2rem; }
  .eyebrow.target, .target { color: var(--goal); }
  .arrow { font-size: 1.3rem; color: var(--muted); }
  .meta { color: var(--muted); font-size: 0.88rem; margin-left: auto; }
  .agents { border: none; padding: 0; margin: 0.9rem 0 0; display: flex; flex-wrap: wrap; gap: 0.4rem; }
  legend { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); margin-bottom: 0.4rem; }
  legend span { text-transform: none; letter-spacing: 0; font-weight: 400; }
  .chip { display: inline-flex; align-items: center; gap: 0.4rem; border: 1px solid var(--control); background: var(--card); border-radius: 999px;
    padding: 0.3rem 0.75rem; color: var(--ink); font-size: 0.86rem; }
  .chip.on { border-color: var(--accent); background: var(--accent-soft); font-weight: 600; box-shadow: inset 0 0 0 1px var(--accent); }
  .chip:disabled { color: var(--muted); cursor: not-allowed; background: var(--inset); }
  .chip small { font-size: 0.75rem; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; border: 1.5px solid var(--control); flex: none; }
  .chip.on .dot, .routes .dot { border-color: transparent; }
  .mapcard { padding: 1rem 1.2rem 1.2rem; }
  .tools { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6rem 0.9rem; margin-bottom: 0.9rem; }
  .scrub { flex: 1 1 160px; max-width: 340px; display: flex; }
  .scrub input { width: 100%; accent-color: var(--accent); }
  .clock { min-width: 6.6rem; font-weight: 600; font-size: 0.9rem; font-variant-numeric: tabular-nums; }
  .check { display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.9rem; }
  .check.first { margin-left: auto; }
  .check input { width: 17px; height: 17px; accent-color: var(--accent); }
  .zoom { display: flex; border: 1px solid var(--control); border-radius: 10px; overflow: hidden; }
  .zoom button { border: none; background: var(--card); color: var(--ink); min-width: 2.3rem; height: 2.2rem; font-weight: 600; font-variant-numeric: tabular-nums; }
  .zoom button:hover:not(:disabled) { background: var(--accent-soft); }
  .zoom button:disabled { opacity: 0.45; cursor: default; }
  .zoom button:focus-visible { outline-offset: -3px; }
  .tipline { color: var(--muted); font-size: 0.84rem; margin: 0.7rem 0 0; }
  .details { background: var(--inset); border-radius: 12px; padding: 0.8rem 1rem; margin-top: 0.8rem; font-size: 0.92rem; }
  .dhead { display: flex; justify-content: space-between; align-items: center; gap: 1rem; }
  .details h3 { margin: 0; font-size: 1.1rem; }
  .details p { margin: 0.3rem 0; }
  .details ul { list-style: none; margin: 0.3rem 0 0; padding: 0; }
  .details .dot { border-color: transparent; margin-right: 0.4rem; }
  .hiddenpages { list-style: none; margin: 0.5rem 0 0; padding: 0; max-height: 15rem; overflow: auto; display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 280px), 1fr)); gap: 0 1.4rem; }
  .hiddenpages li { display: flex; justify-content: space-between; gap: 0.8rem; padding: 0.25rem 0; border-bottom: 1px solid var(--line); }
  .hiddenpages span { color: var(--muted); font-size: 0.84rem; white-space: nowrap; }
  .routes { list-style: none; margin: 1.1rem 0 0; padding: 0; border-top: 1px solid var(--line); }
  .routes li { padding: 0.6rem 0; border-bottom: 1px solid var(--line); }
  .line { display: inline-block; width: 20px; border-top: 3px dashed var(--goal); flex: none; margin-right: 0.4rem; vertical-align: middle; }
  .who .line { margin-right: 0; }
  .how { margin: 0.25rem 0 0; color: var(--muted); font-size: 0.84rem; }
  .who { display: flex; align-items: center; gap: 0.5rem; font-weight: 600; margin-bottom: 0.25rem; flex-wrap: wrap; }
  .win { color: var(--goal); }
  .loss { color: var(--fail); }
  .muted { color: var(--muted); font-weight: 400; }
  .watch { margin-left: auto; font-weight: 500; font-size: 0.86rem; }
</style>
