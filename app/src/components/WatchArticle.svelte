<script lang="ts">
  // The page the agent is on: title and lead, the ten candidates marked in the text with their ranker rank.
  import { paragraphs } from '../lib/article';
  import type { Page, TracePoint } from '../lib/data/types';
  import { chosenIndex } from '../lib/watch';
  import Infobox from './Infobox.svelte';
  import SourceNote from './SourceNote.svelte';

  let { page, titles, point, stepLabel, ranker, target = null }: {
    page: Page; titles: string[]; point: TracePoint | null; stepLabel: string; ranker: boolean; target?: number | null;
  } = $props();

  let full = $state(false);
  $effect(() => {
    void page;
    full = false;
  });

  const rank = $derived(new Map((point?.k ?? []).map((v, i) => [v, i])));
  const chosen = $derived(point ? chosenIndex(point) : -1);
  const kind = (i: number) => (i === chosen ? 'chosen' : point && (i === 0 || i === point.a1) ? 'proposal' : 'cand');

  const lead = $derived(page.sections.findIndex((s) => s.text.trim().length > 0));
  // By default only the first paragraph of the lead; the whole article on request.
  const blocks = $derived.by(() => {
    const all = page.sections.map((s, i) => ({ i, level: s.level, title: s.title, paras: paragraphs(s.text, s.breaks, s.links) }));
    if (full) return all;
    const l = all[Math.max(lead, 0)];
    return l ? [{ ...l, paras: l.paras.slice(0, 1) }] : [];
  });
  const total = $derived(page.sections.reduce((n, s) => n + paragraphs(s.text, s.breaks, s.links).length, 0));
  const inText = $derived.by(() => {
    const seen = new Set<number>();
    for (const b of blocks) for (const para of b.paras) for (const x of para) if (x.node !== undefined && (rank.has(x.node) || x.node === target)) seen.add(x.node);
    if (full) for (const r of page.infobox?.rows ?? []) if ('links' in r) for (const [, , v] of r.links) if (rank.has(v)) seen.add(v);
    return seen;
  });
</script>

<article class="mw wa">
  <div class="eyebrow step">{stepLabel}</div>
  <h1 class="mw-title">{titles[page.node]}</h1>
  <p class="mw-sitesub">Vikipedi, özgür ansiklopedi · 1 Ekim 2026 sürümü</p>

{#snippet link(node: number, text: string)}
  {#if rank.has(node)}
    <mark class={kind(rank.get(node)!)}>{text}<sup>{rank.get(node)! + 1}</sup></mark>
  {:else if target !== null && node === target}
    <mark class="chosen">{text}<sup>hedef</sup></mark>
  {:else}<span class={node < 0 ? 'mw-nolink' : 'mw-link'}>{text}</span>{/if}
{/snippet}

  <div class="mw-content">
  {#if full && page.infobox}<Infobox box={page.infobox} title={titles[page.node]} {link} />{/if}
  {#each blocks as s (s.i)}
    {#if s.i > 0 && s.title}{#if s.level <= 2}<h2>{s.title}</h2>{:else if s.level === 3}<h3>{s.title}</h3>{:else}<h4>{s.title}</h4>{/if}{/if}
    {#each s.paras as para, pi (pi)}
      <p>
        {#each para as piece, j (j)}{#if piece.node === undefined}{piece.text}{:else}{@render link(piece.node, piece.text)}{/if}{/each}
      </p>
    {/each}
  {/each}
  </div>
  {#if total > 1 || page.infobox}
    <button class="more" onclick={() => (full = !full)} aria-expanded={full}>
      {full ? 'Yalnız ilk paragrafı göster' : page.infobox ? 'Makalenin tamamını ve bilgi kutusunu göster' : 'Makalenin tamamını göster'}
    </button>
  {/if}

  {#if point}
    <section class="looked" aria-label="Ajanın baktığı yerler">
      <div class="lh">
        <h3>Ajanın baktığı yerler</h3>
        <span>{point.n.toLocaleString('tr-TR')} ziyaret edilmemiş bağlantı · sıralayıcının ilk {point.k.length} adayı ·
          numara sıralayıcının sırası{inText.size < point.k.length ? ` · ${point.k.length - inText.size} aday bu metinde görünmüyor` : ''}</span>
      </div>
      <ol class="chips">
        {#each point.k as v, i (i)}
          <li class={kind(i)}><b>{i + 1}</b>{titles[v]}</li>
        {/each}
        {#if point.n > point.k.length}
          <li class="rest">+ {(point.n - point.k.length).toLocaleString('tr-TR')} bağlantı ilk {point.k.length} adayın dışında kaldı</li>
        {/if}
      </ol>
      <div class="boxes">
        <div class="box seen">
          <div class="eyebrow">Ajanın gördüğü</div>
          {#if ranker}
            <p>Sıralayıcının puanları: aday başlıklarının ve bulunduğu sayfanın girişinin hedefin girişine benzerliği,
              adayın bağlantı sayısı ve kaçıncı tıkta olduğu. Her zaman ilk adaya geçer.</p>
          {:else}
            <p>Sıralayıcının ilk 10 adayı ve puanları, aday başlıklarının hedefin girişine Bilge benzerliği,
              sıralayıcının önerisi için tahmini kalan uzaklık, kaçıncı tıkta olduğu ve sayfadaki bağlantı sayısı.</p>
          {/if}
        </div>
        <div class="box unseen">
          <div class="eyebrow">Ajanın görmediği</div>
          <p>Hedefe gerçek uzaklık, hangi bağlantıların hedefe yaklaştırdığı ve açılmamış sayfaların metni.
            d sütunu yalnız bu ekranda, düğmeyle açılır.</p>
        </div>
      </div>
    </section>
  {/if}
  <SourceNote title={titles[page.node]} />
</article>

<style>
  .wa { padding: 1.4rem 1.6rem; min-width: 0; container-type: inline-size; }
  .step { color: var(--accent); margin-bottom: 0.3rem; }
  mark { padding: 1px 4px; border-radius: 4px; color: var(--ink); background: var(--inset); box-shadow: inset 0 -2px 0 var(--control); }
  mark.proposal { background: var(--accent-soft); box-shadow: inset 0 -2px 0 var(--accent); }
  mark.chosen { background: var(--accent); color: var(--on-accent); box-shadow: none; }
  sup { font-family: var(--sans); font-size: 0.65rem; font-weight: 700; margin-left: 2px; }
  .mw-content p { line-height: 1.75; }
  .more { font-family: var(--sans); border: none; background: none; color: var(--accent); font-weight: 600; padding: 0; margin-bottom: 0.5rem; }
  .looked { font-family: var(--sans); color: var(--ink); border-top: 1px solid var(--line); margin-top: 0.8rem; padding-top: 1rem; }
  .lh { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap; margin-bottom: 0.7rem; }
  .lh h3 { margin: 0; font-family: var(--sans); font-size: 0.95rem; font-weight: 600; }
  .lh span { color: var(--muted); font-size: 0.84rem; }
  .chips { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 0.45rem; }
  .chips li { font-size: 0.9rem; padding: 0.35rem 0.75rem; border-radius: 999px; background: var(--inset); }
  .chips b { font-size: 0.72rem; margin-right: 0.4rem; }
  .chips li.proposal { background: var(--accent-soft); color: var(--ink); font-weight: 600; }
  .chips li.chosen { background: var(--accent); color: var(--on-accent); font-weight: 600; }
  .chips li.rest { background: none; border: 1px dashed var(--line); color: var(--muted); }
  .boxes { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.8rem; margin-top: 1.3rem; }
  .box { border: 1px solid var(--line); border-radius: 12px; padding: 0.8rem 1rem; }
  .box p { font-family: var(--sans); font-size: 0.88rem; line-height: 1.55; margin: 0.4rem 0 0; }
  .seen .eyebrow { color: var(--accent); }
  .unseen .eyebrow { color: var(--fail); }
  @media (max-width: 700px) { .boxes { grid-template-columns: 1fr; } }
</style>
