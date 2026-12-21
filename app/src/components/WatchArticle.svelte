<script lang="ts">
  // The page the agent is on: title and lead, the ten candidates marked in the text with their ranker rank.
  import { paragraphs } from '../lib/article';
  import type { Page, TracePoint } from '../lib/data/types';
  import { chosenIndex } from '../lib/watch';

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
    return seen;
  });
</script>

<article class="card wa">
  <div class="eyebrow step">{stepLabel}</div>
  <h1>{titles[page.node]}</h1>

  {#each blocks as s (s.i)}
    {#if s.i > 0 && s.title}<h2 class={`h${Math.min(s.level, 4)}`}>{s.title}</h2>{/if}
    {#each s.paras as para, pi (pi)}
      <p>
        {#each para as piece, j (j)}
          {#if piece.node !== undefined && rank.has(piece.node)}
            <mark class={kind(rank.get(piece.node)!)}>{piece.text}<sup>{rank.get(piece.node)! + 1}</sup></mark>
          {:else if target !== null && piece.node === target}
            <mark class="chosen">{piece.text}<sup>hedef</sup></mark>
          {:else}{piece.text}{/if}
        {/each}
      </p>
    {/each}
  {/each}
  {#if total > 1}
    <button class="more" onclick={() => (full = !full)} aria-expanded={full}>
      {full ? 'Yalnız ilk paragrafı göster' : 'Makalenin tamamını göster'}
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
</article>

<style>
  .wa { padding: 1.6rem 1.9rem; min-width: 0; }
  .step { color: var(--teal); }
  h1 { margin: 0.3rem 0 0.8rem; font-size: 2rem; line-height: 1.15; }
  h2 { font-size: 1.15rem; margin: 1.2rem 0 0.4rem; }
  h2.h3, h2.h4 { font-size: 1rem; }
  p { font-family: var(--serif); font-size: 1.05rem; line-height: 1.75; margin: 0 0 0.9rem; }
  mark { padding: 1px 4px; border-radius: 4px; color: var(--navy); background: #eef3f5; box-shadow: inset 0 -2px 0 #8fa6b1; }
  mark.proposal { background: var(--teal-soft); box-shadow: inset 0 -2px 0 var(--teal); }
  mark.chosen { background: var(--teal); color: #fff; box-shadow: none; }
  sup { font-family: var(--sans); font-size: 0.65rem; font-weight: 700; margin-left: 2px; }
  .more { border: none; background: none; color: var(--teal); font-weight: 600; padding: 0; margin-bottom: 0.5rem; }
  .looked { border-top: 1px solid var(--line); margin-top: 0.8rem; padding-top: 1rem; }
  .lh { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap; margin-bottom: 0.7rem; }
  .lh h3 { margin: 0; font-family: var(--sans); font-size: 0.95rem; font-weight: 600; }
  .lh span { color: var(--muted); font-size: 0.84rem; }
  .chips { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 0.45rem; }
  .chips li { font-size: 0.9rem; padding: 0.35rem 0.75rem; border-radius: 999px; background: #f1f4f6; }
  .chips b { font-size: 0.72rem; margin-right: 0.4rem; opacity: 0.75; }
  .chips li.proposal { background: var(--teal-soft); color: var(--navy); font-weight: 600; }
  .chips li.chosen { background: var(--teal); color: #fff; font-weight: 600; }
  .chips li.rest { background: none; border: 1px dashed var(--line); color: var(--muted); }
  .boxes { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.8rem; margin-top: 1.3rem; }
  .box { border: 1px solid var(--line); border-radius: 12px; padding: 0.8rem 1rem; }
  .box p { font-family: var(--sans); font-size: 0.88rem; line-height: 1.55; margin: 0.4rem 0 0; }
  .seen .eyebrow { color: var(--teal); }
  .unseen .eyebrow { color: var(--brick); }
  @media (max-width: 700px) { .boxes { grid-template-columns: 1fr; } }
</style>
