<script lang="ts">
  // Watch: a recorded game step by step, with the ten candidates and the agent's decision at every page.
  import { untrack } from 'svelte';
  import { prefersReducedMotion } from 'svelte/motion';
  import Failure from '../components/Failure.svelte';
  import LoadError from '../components/LoadError.svelte';
  import Mind from '../components/Mind.svelte';
  import TaskPicker from '../components/TaskPicker.svelte';
  import WatchArticle from '../components/WatchArticle.svelte';
  import { firstSentence, leadGoesOn } from '../lib/article';
  import { data } from '../lib/data';
  import type { Page, Routes, RunId, Task, Trace } from '../lib/data/types';
  import { failureOf } from '../lib/failure';
  import { BUDGET } from '../lib/game';
  import { FAMILY_NAMES, formatNumber, REASON_NAMES, RUNS, runName, type Family } from '../lib/names';
  import { href, router } from '../lib/router.svelte';
  import { warmPages } from '../lib/warm';
  import { checkTrace, EDGE_NAMES, edgeKind, routeWindow, splOf, startDistance, stepCount } from '../lib/watch';

  let { task, run: runParam, step: stepParam = null }: { task: number | null; run: string | null; step?: string | null } = $props();

  const ALL_RUNS = Object.keys(RUNS) as RunId[];
  const run = $derived<RunId>(ALL_RUNS.includes(runParam as RunId) ? (runParam as RunId) : 'ppo0');
  const family = $derived(RUNS[run].family);
  const FAMILY_ORDER: Family[] = ['ppo', 'ranker', 'supervised', 'extra_label', 'tree', 'dagger'];
  const runsOf = (f: Family) => ALL_RUNS.filter((r) => RUNS[r].family === f);

  let titles = $state<string[] | null>(null);
  let tasks = $state<Task[] | null>(null);
  let failed = $state(false); // a download failed; attempt counts the tries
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

  let trace = $state<Trace | null>(null);
  let routes = $state<Routes | null>(null);
  let description = $state('');
  let goesOn = $state(false); // the target's lead is longer than the sentence shown
  let step = $state(0);
  let showD = $state(false);
  let traceError = $state<string | null>(null);

  $effect(() => {
    void [current, run];
    trace = null;
    traceError = null;
    failed = false;
    step = 0;
    playing = false;
  });
  $effect(() => {
    const [t, r] = [current, run];
    void attempt;
    if (!t || untrack(() => trace)) return;
    data.trace(r, t.id)
      .then((tr) => {
        if (current !== t || run !== r) return;
        const bad = checkTrace(tr);
        if (bad) traceError = `Kayıt tutarsız: ${bad}`;
        else {
          trace = tr;
          const wanted = Number(untrack(() => stepParam));
          if (Number.isInteger(wanted) && wanted >= 1) step = Math.min(wanted, tr.path.length) - 1;
        }
      })
      .catch(() => {
        if (current === t && run === r) failed = true;
      });
  });
  $effect(() => {
    void current;
    routes = null;
    description = '';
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
    data.page(t.start).catch(() => {}); // the first step, while the decisions are still loading
    data.page(t.target).then((p) => {
      if (current === t) [description, goesOn] = [firstSentence(p), leadGoesOn(p)];
    }).catch(() => {});
  });

  const last = $derived(trace ? stepCount(trace) - 1 : 0);
  const done = $derived(trace !== null && step === last);
  const node = $derived(trace ? trace.path[step] : null);
  const point = $derived(trace && !done ? trace.pts[step] ?? null : null);

  let page = $state<Page | null>(null);
  $effect(() => {
    const v = node;
    void attempt;
    if (v === null) return;
    data.page(v).then((p) => {
      if (node === v) page = p;
    }).catch(() => {
      if (node === v) failed = true;
    });
  });
  // The game is recorded, so the next pages are known: they are there when the step is taken.
  $effect(() => {
    if (trace && page?.node === node) return warmPages(trace.path.slice(step + 1, step + 4));
  });

  const d0 = $derived(trace ? startDistance(trace) : null);
  const spl = $derived(trace && d0 !== null ? splOf(trace.ok, d0, trace.clicks) : null);

  function go(to: number): void {
    playing = false;
    step = Math.max(0, Math.min(last, to));
  }

  // Automatic playback: one step every STEP_MS once the page is on screen; any manual step, key or new game stops it.
  const STEP_MS = 3500;
  let playing = $state(false);
  $effect(() => {
    if (!playing || !trace || page?.node !== node) return;
    if (done) {
      playing = false;
      return;
    }
    const next = setTimeout(() => (step = Math.min(last, step + 1)), STEP_MS);
    return () => clearTimeout(next);
  });
  function togglePlay(): void {
    if (!playing && done) step = 0;
    playing = !playing;
  }
  function onkey(e: KeyboardEvent): void {
    const el = e.target as HTMLElement;
    if (!trace || ['INPUT', 'SELECT', 'TEXTAREA'].includes(el.tagName)) return;
    if (e.key === 'ArrowRight') { go(step + 1); e.preventDefault(); }
    if (e.key === 'ArrowLeft') { go(step - 1); e.preventDefault(); }
  }
  function pick(r: RunId): void {
    router.go('izle', task, { run: r });
  }

  const others = $derived.by(() => {
    if (!routes) return [];
    return ALL_RUNS.filter((r) => r !== run).map((r) => ({ run: r, route: routes![r] ?? null }));
  });
  const failure = $derived(trace ? failureOf(trace) : null);

  // On a narrow screen the route is one line that scrolls sideways; it follows the step.
  let chain: HTMLOListElement | undefined = $state();
  $effect(() => {
    void step;
    const now = chain?.querySelector<HTMLElement>('.node.now');
    if (!chain || !now || chain.scrollWidth <= chain.clientWidth) return;
    const [box, at] = [chain.getBoundingClientRect(), now.getBoundingClientRect()];
    chain.scrollTo({ left: chain.scrollLeft + at.left - box.left - (box.width - at.width) / 2, behavior: prefersReducedMotion.current ? 'auto' : 'smooth' });
  });
  const stepLabel = $derived(done
    ? `Son sayfa · ${trace?.clicks} tık`
    : `Adım ${step + 1} / ${last} · ${trace && step < trace.pts.length ? 'karar' : 'otomatik tık'}${failure?.step === step ? ' · burada tıkandı' : ''}`);
</script>

<svelte:window onkeydown={onkey} />

{#if !titles || !tasks}
  {#if failed}<LoadError onretry={retry} />{:else}<p class="loading" role="status">Yükleniyor…</p>{/if}
{:else if task === null || !current}
  {#if task !== null}<p class="card error" role="alert">#{task} numaralı görev seçim kümesinde yok.</p>{/if}
  <p class="card example">Örnek: <a href={href('izle', 1522, { run: 'ppo1' })}>görev #1522 · Aile (dizi) → Golden Retriever,
    PPO ajanı · tohum 1</a></p>
  <TaskPicker {tasks} {titles} screen="izle" params={{ run }} title="İzlenecek görevi seç"
    lead="Bir ajanın kayıtlı oyununu adım adım izle: her sayfada baktığı 10 aday ve verdiği karar." />
{:else}
  <section class="card controls" aria-label="Ajan seçimi">
    <label>
      <span class="eyebrow">Ajan</span>
      <select value={family} onchange={(e) => pick(runsOf(e.currentTarget.value as Family)[0])}>
        {#each FAMILY_ORDER as f (f)}<option value={f}>{FAMILY_NAMES[f]}</option>{/each}
      </select>
    </label>
    {#if runsOf(family).length > 1}
      <div class="seeds" role="group" aria-label="Tohum">
        <span class="eyebrow">Tohum</span>
        {#each runsOf(family) as r (r)}
          <button class={{ on: r === run }} aria-pressed={r === run} onclick={() => pick(r)}>{RUNS[r].seed}</button>
        {/each}
      </div>
    {/if}
    {#if trace}
      <span class={['result', { bad: !trace.ok }]}>{trace.ok ? `Başarılı: ${trace.clicks} tık` : REASON_NAMES[trace.why]}</span>
      {#if failure && failure.step !== step}<button class="btn" onclick={() => go(failure.step)}>Tıkandığı adıma git</button>{/if}
    {/if}
    <span class="set">Görev #{current.id} · seçim kümesi</span>
    <a class="other" href={href('izle')}>Başka görev seç</a>
  </section>

  <section class="card taskbar" aria-label="Görev">
    <div class="pair">
      <div><span class="eyebrow">Başlangıç</span><strong>{titles[current.start]}</strong></div>
      <span class="arrow" aria-hidden="true">→</span>
      <div><span class="eyebrow target">Hedef</span><strong class="target">{titles[current.target]}</strong></div>
    </div>
    <p class="desc">{#if description}{goesOn ? 'Hedefin girişinin başı' : 'Hedefin girişi'}: “{description}” Ajan hedef hakkında {goesOn
      ? 'yalnız bu cümleyi değil, girişin tamamını kullanır.' : 'yalnız bu girişi kullanır.'}{/if}</p>
    <div class="meters">
      <div class="meter"><span class="eyebrow">Tık</span><strong>{trace ? Math.min(step, trace.clicks) : 0} / {BUDGET}</strong></div>
      <div class="meter"><span class="eyebrow">En kısa yol</span>
        <strong>{showD || done ? (d0 ?? 'kayıt yok') : '?'}</strong></div>
    </div>
  </section>

  {#if failed}<LoadError onretry={retry} />{/if}
  {#if traceError}
    <p class="card error" role="alert">{traceError}</p>
  {:else if !trace || !page}
    {#if !failed}<p class="loading" role="status">Kayıt yükleniyor…</p>{/if}
  {:else}
    <div class="layout">
      <WatchArticle {page} {titles} {point} {stepLabel} ranker={family === 'ranker'}
        target={!done && !point ? current.target : null} />
      {#if point}
        <Mind {point} {run} {titles} index={step} {showD} ontoggle={() => (showD = !showD)} />
      {:else if !done}
        <aside class="card summary" aria-label="Otomatik tık">
          <div class="eyebrow">Ajanın aklı</div>
          <h2>Otomatik tık</h2>
          <p class="note">Bu sayfada hedefin bağlantısı var. Kurala göre hedef bağlantısı görülünce kendiliğinden tıklanır;
            aday sıralanmadı, karar verilmedi.</p>
        </aside>
      {:else}
        <aside class="card summary" aria-label="Oyun özeti" aria-live="polite">
          <div class={['eyebrow', { fail: !trace.ok }]}>{trace.ok ? 'Hedefe ulaşıldı' : 'Hedefe ulaşılamadı'}</div>
          <h2>{trace.ok ? `${trace.clicks} tık · en kısa yol ${d0 ?? 'kayıt yok'}` : REASON_NAMES[trace.why]}</h2>
          {#if trace.ok && trace.pts.length < trace.clicks}
            <p class="note">Son sayfada hedefin bağlantısı vardı; ajan onu kendiliğinden tıkladı.</p>
          {/if}
          {#if failure}<Failure {failure} {titles} />{/if}
          <dl class="nums">
            <div><dt>Tık</dt><dd>{trace.clicks}</dd></div>
            <div><dt>En kısa yol</dt><dd>{d0 ?? 'kayıt yok'}</dd></div>
            <div><dt>SPL</dt><dd>{spl === null ? 'kayıt yok' : formatNumber(spl, 2)}</dd></div>
          </dl>
          <h3>Aynı görevde öteki ajanlar</h3>
          <ul class="others">
            {#each others as o (o.run)}
              <li>
                <a href={href('izle', current.id, { run: o.run })}>{runName(o.run)}</a>
                {#if !o.route}<span class="muted">kayıt yok</span>
                {:else if o.route[1]}<span class="win">{o.route[3]} tık</span>
                {:else}<span class="loss">{REASON_NAMES[o.route[2]]}</span>{/if}
              </li>
            {/each}
          </ul>
          <a class="btn" href={href('karsilastir', current.id, { ajanlar: run === 'n4' ? 'n4,ppo0' : `${run},n4` })}>Haritada karşılaştır</a>
        </aside>
      {/if}
    </div>

    <section class="card strip" aria-label="Rota ve oynatma">
      <div class="nav">
        <!-- aria-disabled keeps the focus on the button at either end of the game -->
        <button class="btn" onclick={() => go(step - 1)} aria-disabled={step === 0} aria-label="Önceki adım">←</button>
        <button class="btn primary" onclick={() => go(step + 1)} aria-disabled={done}>Sonraki adım →</button>
        <button class="btn" onclick={togglePlay}>{playing ? 'Duraklat' : done ? 'Baştan oynat' : 'Oynat'}</button>
      </div>
      <ol class="chain" bind:this={chain}>
        {#each routeWindow(trace.path.length, step) as i, j (j)}
          {#if i === null}
            <li class="gap">…</li>
          {:else}
            <li>
              {#if i > 0}<span class={['edge', edgeKind(trace, i - 1)]}>→ {EDGE_NAMES[edgeKind(trace, i - 1)]}</span>{/if}
              <button class={['node', { now: i === step, past: i < step, stuck: i === failure?.step }]} onclick={() => go(i)} aria-current={i === step ? 'step' : undefined}>
                {titles[trace.path[i]]}{#if showD || done}{#if i < trace.pts.length && trace.pts[i].d !== undefined}
                  <small>d {trace.pts[i].d}</small>{:else if i === last && trace.ok}<small>d 0</small>{/if}{/if}
              </button>
            </li>
          {/if}
        {/each}
      </ol>
      {#if last > 8}
        <label class="slider"><span class="sr-only">Adım</span>
          <input type="range" min="0" max={last} value={step} oninput={(e) => go(Number(e.currentTarget.value))} />
        </label>
      {/if}
    </section>
    <p class="hint">Klavyede ← ve → ile adım değiştirilebilir; "Oynat" oyunu kendiliğinden ilerletir. Bütün sayılar kayıtlı oyundan gelir; açıklama cümleleri bu sayılardan
      şablonla üretilir.</p>
  {/if}
{/if}

<style>
  .loading { color: var(--muted); }
  .error { padding: 1rem 1.2rem; color: var(--fail); }
  .example { padding: 0.8rem 1.2rem; margin: 0 0 1rem; }
  .controls { display: flex; align-items: center; gap: 1.2rem; flex-wrap: wrap; padding: 0.7rem 1.2rem; margin-bottom: 0.8rem; }
  .controls label, .seeds { display: flex; align-items: center; gap: 0.5rem; }
  .seeds button { border: 1px solid var(--line); background: var(--card); border-radius: 8px; min-width: 2.3rem; padding: 0.3rem 0.6rem; color: var(--ink); }
  .seeds button.on { background: var(--strong); color: var(--on-strong); border-color: var(--strong); }
  .set { margin-left: auto; color: var(--muted); font-size: 0.88rem; }
  .taskbar { display: grid; grid-template-columns: auto 1fr auto; gap: 1.5rem; align-items: center; padding: 0.9rem 1.4rem; margin-bottom: 1rem; }
  .pair { display: flex; align-items: center; gap: 0.9rem; }
  .pair div { display: flex; flex-direction: column; }
  .pair strong { font-family: var(--serif); font-size: 1.2rem; }
  .eyebrow.target, .target { color: var(--goal); }
  .arrow { font-size: 1.3rem; color: var(--muted); }
  .desc { margin: 0; color: var(--muted); font-size: 0.88rem; }
  .meters { display: flex; gap: 1.2rem; }
  .meter { display: flex; flex-direction: column; }
  .meter strong { font-size: 1.15rem; font-variant-numeric: tabular-nums; }
  .layout { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 1rem; align-items: start; }
  .summary { padding: 1.3rem; }
  .summary .eyebrow { color: var(--goal); }
  .summary .eyebrow.fail { color: var(--fail); }
  .result { font-weight: 600; font-size: 0.88rem; padding: 0.25rem 0.7rem; border-radius: 999px; background: var(--goal-soft); color: var(--goal); }
  .result.bad { background: var(--fail-soft); color: var(--fail); }
  .summary h2 { margin: 0.3rem 0 0.4rem; font-size: 1.4rem; }
  .note { margin: 0 0 0.6rem; color: var(--muted); font-size: 0.9rem; }
  .summary h3 { font-family: var(--sans); font-size: 0.9rem; margin: 1.1rem 0 0.4rem; }
  .nums { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.5rem; margin: 0.6rem 0 0; }
  .nums div { background: var(--inset); border-radius: 8px; padding: 0.5rem 0.7rem; }
  dt { font-size: 0.72rem; color: var(--muted); }
  dd { margin: 0; font-size: 1.3rem; font-weight: 700; color: var(--ink); }
  .others { list-style: none; margin: 0 0 1rem; padding: 0; font-size: 0.88rem; }
  .others li { display: flex; justify-content: space-between; gap: 1rem; padding: 0.3rem 0; border-bottom: 1px solid var(--line); }
  .win { color: var(--goal); font-weight: 600; }
  .loss { color: var(--fail); font-weight: 600; }
  .muted { color: var(--muted); }
  /* stays in view, so the next step never needs scrolling */
  .strip { position: sticky; bottom: 0.6rem; z-index: 4; margin-top: 1rem; padding: 0.7rem 1.1rem; display: flex; flex-wrap: wrap; gap: 0.6rem 1rem;
    align-items: center; box-shadow: 0 0 0 1px var(--line), var(--shadow-high); }
  .nav { display: flex; gap: 0.5rem; }
  .nav button[aria-disabled='true'] { opacity: 0.45; cursor: default; }
  .chain { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; align-items: center; gap: 0.35rem; flex: 1 1 600px; }
  .chain li { display: flex; align-items: center; gap: 0.35rem; }
  .edge { font-size: 0.75rem; font-weight: 600; color: var(--muted); }
  .edge.bilge { color: var(--accent); }
  .node { border: none; border-radius: 999px; padding: 0.4rem 0.75rem; font-size: 0.86rem; font-weight: 600; background: var(--inset); color: var(--muted); }
  .node.past { background: var(--accent-soft); color: var(--accent-ink); }
  .node.now { background: var(--strong); color: var(--on-strong); }
  .node.stuck { box-shadow: 0 0 0 2px var(--fail); }
  .node small { font-size: 0.7rem; margin-left: 0.3rem; }
  .gap { color: var(--muted); }
  .slider { flex: 1 1 100%; }
  .slider input { width: 100%; accent-color: var(--accent); }
  .hint { color: var(--muted); font-size: 0.8rem; margin: 0.6rem 0 0; }
  @media (max-width: 1023px) {
    .layout { grid-template-columns: 1fr; }
    .taskbar { grid-template-columns: 1fr; gap: 0.6rem; }
    .set { margin-left: 0; }
    .chain { flex: 1 1 100%; flex-wrap: nowrap; overflow-x: auto; padding: 4px; }
    .chain li { flex: none; }
  }
</style>
