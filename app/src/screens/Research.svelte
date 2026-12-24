<script lang="ts">
  // Research: what was asked, how it was measured, what came out and where to read more.
  import EffectPlot from '../components/EffectPlot.svelte';
  import {
    DECISION_STEPS, FINAL_TABLE, GRAPH_STEPS, HERO, KEY_FIGURES, LIMITS, METHODS, PROFILE_URL, QUESTIONS, REPO_URL, REPORTS, reportUrl, SECTIONS, TEXT,
    type SectionId,
  } from '../lib/research';
  import { href } from '../lib/router.svelte';

  let { section }: { section: string | null } = $props();
  const to = (id: SectionId) => href('arastirma', null, { bolum: id });

  function show(id: string | null): void {
    const el = SECTIONS.some((s) => s.id === id) ? document.getElementById(`r-${id}`) : null;
    if (!el) return;
    el.scrollIntoView({ block: 'start' });
    el.focus({ preventScroll: true });
  }
  $effect(() => show(section));
</script>

{#snippet heading(id: SectionId)}
  <h2 id={`r-${id}`} tabindex="-1">{SECTIONS.find((s) => s.id === id)!.title}</h2>
{/snippet}
{#snippet out(url: string, text: string)}
  <a href={url} target="_blank" rel="noopener noreferrer">{text}</a>
{/snippet}

<section class="card hero">
  <div class="eyebrow">Yazılım Mühendisliği bitirme projesi</div>
  <h1>{HERO.title}</h1>
  <p>{HERO.lead}</p>
  <div class="actions">
    <a class="btn primary" href={REPO_URL} target="_blank" rel="noopener noreferrer">GitHub’da kod ve raporlar</a>
    <a class="btn" href={reportUrl('docs/proje-ozeti.md')} target="_blank" rel="noopener noreferrer">Proje özeti</a>
    <a class="btn" lang="en" href={reportUrl('docs/overview.md')} target="_blank" rel="noopener noreferrer">Overview in English</a>
  </div>
  <dl class="figures">
    {#each KEY_FIGURES as f (f.label)}<div><dt>{f.label}<span>{f.set}</span></dt><dd>{f.value}</dd></div>{/each}
  </dl>
</section>

<div class="layout">
  <nav class="card toc" aria-label="Araştırma bölümleri">
    <div class="eyebrow">Bu sayfada</div>
    <ol>
      {#each SECTIONS as s (s.id)}
        <li><a href={to(s.id)} aria-current={section === s.id ? 'location' : undefined} onclick={() => section === s.id && show(s.id)}>{s.title}</a></li>
      {/each}
    </ol>
  </nav>

  <article class="card body">
    <section>
      {@render heading('amac')}
      {#each TEXT.amac as p (p)}<p>{p}</p>{/each}
    </section>

    <section>
      {@render heading('sorular')}
      <ol class="questions">
        {#each QUESTIONS as x (x.q)}<li><b>{x.q}</b><span>{x.a} <a href={to(x.to)}>Ayrıntısı</a></span></li>{/each}
      </ol>
    </section>

    <section>
      {@render heading('graf')}
      <ol class="funnel">
        {#each GRAPH_STEPS as g (g.value)}<li><b>{g.value}</b> {g.unit}<span>{g.note}</span></li>{/each}
      </ol>
      {#each TEXT.graf as p (p)}<p>{p}</p>{/each}
    </section>

    <section>
      {@render heading('algoritmalar')}
      {#each TEXT.algoritmalar as p (p)}<p>{p}</p>{/each}
      <ol class="steps">
        {#each DECISION_STEPS as s, i (s.title)}<li><i aria-hidden="true">{i + 1}</i><b>{s.title}</b><span>{s.text}</span></li>{/each}
      </ol>
      <dl class="methods">
        {#each METHODS as m (m.name)}<div><dt>{m.name}</dt><dd>{m.text}</dd></div>{/each}
      </dl>
      <p><a href={href('izle', 1522, { run: 'ppo1' })}>Bir ajanın kararlarını adım adım izle</a></p>
    </section>

    <section>
      {@render heading('bilgi-maliyeti')}
      {#each TEXT['bilgi-maliyeti'] as p (p)}<p>{p}</p>{/each}
    </section>

    <section>
      {@render heading('navigasyon')}
      {#each TEXT.navigasyon.slice(0, 1) as p (p)}<p>{p}</p>{/each}
      <table>
        <caption>Nihai test: aynı görevlerde iki ajan</caption>
        <thead><tr><th scope="col">Ölçü</th><th scope="col">Sıralayıcı</th><th scope="col">PPO ajanı</th></tr></thead>
        <tbody>{#each FINAL_TABLE as r (r.name)}<tr><th scope="row">{r.name}</th><td>{r.ranker}</td><td>{r.ppo}</td></tr>{/each}</tbody>
      </table>
      {#each TEXT.navigasyon.slice(1) as p (p)}<p>{p}</p>{/each}
      <p><a href={href('sonuclar')}>Bütün ajanların sonuçları</a></p>
    </section>

    <section>
      {@render heading('rl')}
      {#each TEXT.rl.slice(0, 2) as p (p)}<p>{p}</p>{/each}
      <EffectPlot />
      {#each TEXT.rl.slice(2) as p (p)}<p class="conclusion">{p}</p>{/each}
    </section>

    <section>
      {@render heading('sinirlar')}
      <dl class="limits">
        {#each LIMITS as l (l.title)}<div><dt>{l.title}</dt><dd>{l.text}</dd></div>{/each}
      </dl>
    </section>

    <section>
      {@render heading('raporlar')}
      <p>Raporlar GitHub’da açılır. Asıl dilleri Türkçedir; bazılarının İngilizcesi de var.</p>
      <div class="reports">
        {#each REPORTS as g (g.group)}
          <div><h3>{g.group}</h3><ul>
            {#each g.items as r (r.file)}<li>{@render out(reportUrl(r.file), r.title)}{#if r.english}{' '}<a class="en" lang="en" href={reportUrl(r.english)}
              target="_blank" rel="noopener noreferrer" aria-label={`${r.title}, English`}>EN</a>{/if}</li>{/each}
          </ul></div>
        {/each}
      </div>
    </section>

    <section>
      {@render heading('gelistirici')}
      <p><b>Miraç Çelikel</b>, yazılım mühendisliği öğrencisi. Bu çalışma bitirme projesidir.</p>
      <ul class="plain">
        <li>{@render out(PROFILE_URL, 'GitHub profili')}</li>
        <li>{@render out(REPO_URL, 'Projenin kaynak kodu')} (MIT lisansı)</li>
        <li>Yapay zekâ desteği: {@render out('https://github.com/anthropics/claude-code', 'Claude Code')} ve {@render out('https://github.com/openai/codex', 'Codex')}</li>
      </ul>
    </section>
  </article>
</div>

<style>
  .hero { padding: 2rem 2.1rem 1.7rem; margin-bottom: 1rem; }
  h1 { margin: 0.5rem 0 0.7rem; font-size: clamp(1.7rem, 3.6vw, 2.5rem); line-height: 1.15; letter-spacing: -0.015em; max-width: 34ch; text-wrap: balance; }
  .hero p { margin: 0 0 1.2rem; max-width: 70ch; }
  .actions { display: flex; flex-wrap: wrap; gap: 0.6rem; }
  .figures { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1.2rem; margin: 1.6rem 0 0; padding-top: 1.2rem; border-top: 1px solid var(--line); }
  .figures div { display: flex; flex-direction: column-reverse; justify-content: flex-end; }
  .figures dd { margin: 0; font-family: var(--serif); font-size: 1.9rem; font-weight: 600; line-height: 1.2; }
  .figures dt { font-size: 0.9rem; }
  .figures dt span { display: block; color: var(--muted); font-size: 0.8rem; }

  .layout { display: grid; grid-template-columns: 15rem minmax(0, 1fr); gap: 1rem; align-items: start; }
  .toc { position: sticky; top: 1rem; padding: 1.1rem 1rem; }
  .toc ol { list-style: none; margin: 0.5rem 0 0; padding: 0; }
  .toc a { display: block; padding: 0.35rem 0.6rem; border-radius: 8px; color: var(--ink); text-decoration: none; font-size: 0.92rem; }
  .toc a:hover { background: var(--inset); }
  .toc a[aria-current] { background: var(--accent-soft); color: var(--accent-ink); font-weight: 600; }

  .body { padding: 0.4rem 2.1rem 1.6rem; }
  .body > section { padding: 1.5rem 0 0.9rem; }
  .body > section + section { border-top: 1px solid var(--line); }
  .body p { max-width: 72ch; margin: 0 0 0.9rem; line-height: 1.65; }
  h2 { margin: 0 0 0.7rem; font-size: 1.45rem; scroll-margin-top: 1rem; }
  h2:focus { outline: none; }
  h3 { font-family: var(--sans); font-size: 0.95rem; margin: 0 0 0.3rem; }

  .questions { margin: 0 0 0.9rem; padding: 0; list-style: none; display: grid; gap: 0.9rem; }
  .questions li { display: grid; gap: 0.1rem; max-width: 72ch; }

  .funnel, .steps { list-style: none; margin: 0 0 1.1rem; padding: 0; display: grid; gap: 1.6rem; }
  .funnel { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .steps { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .funnel li, .steps li { position: relative; background: var(--inset); border-radius: 12px; padding: 0.9rem 1rem; }
  .funnel li + li::before, .steps li + li::before { content: '→'; position: absolute; left: -1.35rem; top: 50%; transform: translateY(-50%); color: var(--muted); }
  .funnel b { font-family: var(--serif); font-size: 1.4rem; }
  .funnel span, .steps span { display: block; color: var(--muted); font-size: 0.86rem; margin-top: 0.15rem; }
  .steps i { display: inline-grid; place-items: center; width: 1.45rem; height: 1.45rem; border-radius: 50%; background: var(--accent); color: var(--on-accent);
    font-style: normal; font-size: 0.78rem; font-weight: 700; margin-right: 0.45rem; }

  .methods, .limits { margin: 0 0 1rem; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.9rem 2rem; }
  .methods dt, .limits dt { font-weight: 600; }
  .methods dd, .limits dd { margin: 0.1rem 0 0; color: var(--muted); font-size: 0.93rem; }

  table { border-collapse: collapse; margin: 0.2rem 0 1.1rem; width: 100%; max-width: 46rem; font-size: 0.93rem; }
  caption { text-align: left; color: var(--muted); font-size: 0.86rem; padding-bottom: 0.35rem; }
  th, td { text-align: left; padding: 0.5rem 0.7rem 0.5rem 0; border-bottom: 1px solid var(--line); }
  tbody th { font-weight: 400; }
  thead th { font-weight: 600; }
  td, thead th + th { text-align: right; font-variant-numeric: tabular-nums; }
  td:last-child { font-weight: 600; }
  .conclusion { font-weight: 600; }

  .reports { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1.1rem 2rem; }
  .reports ul, .plain { margin: 0; padding: 0; list-style: none; }
  .reports li, .plain li { padding: 0.2rem 0; }
  .en { font-size: 0.74rem; font-weight: 700; margin-left: 0.3rem; }

  @media (max-width: 960px) {
    .layout { grid-template-columns: minmax(0, 1fr); }
    .toc { position: static; }
    .toc ol { display: flex; flex-wrap: wrap; gap: 0.3rem; }
    .toc a { background: var(--inset); }
  }
  @media (max-width: 760px) {
    .hero { padding: 1.3rem 1.2rem; }
    .body { padding: 0.2rem 1.2rem 1rem; }
    .figures { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .funnel, .steps, .methods, .limits, .reports { grid-template-columns: minmax(0, 1fr); }
    .funnel li + li::before, .steps li + li::before { content: '↓'; left: 1.1rem; top: -0.8rem; }
  }
</style>
