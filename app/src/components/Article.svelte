<script lang="ts">
  import { paragraphs } from '../lib/article';
  import type { Page } from '../lib/data/types';
  import { OTHER_KIND_NAMES } from '../lib/names';

  let { page, titles, visited, playing, onfollow }: {
    page: Page;
    titles: string[];
    visited: Set<number>;
    playing: boolean;
    onfollow: (node: number) => void;
  } = $props();

  const sections = $derived(page.sections.map((s) => ({ ...s, paras: paragraphs(s.text, s.breaks, s.links) })));
  const otherGroups = $derived.by(() => {
    const out: { kind: string; nodes: number[] }[] = [];
    for (const k of [1, 2, 3, 4, 0]) {
      const nodes = page.other.filter(([, kind]) => kind === k).map(([v]) => v);
      if (nodes.length) out.push({ kind: OTHER_KIND_NAMES[k], nodes });
    }
    return out;
  });
</script>

{#snippet link(node: number, text: string)}
  {#if node < 0}
    <span class="nolink" title="Oyun grafında olmayan bağlantı">{text}</span>
  {:else if visited.has(node)}
    <s class="visited" title="Ziyaret ettin: {titles[node]}">{text}</s>
  {:else}
    <button class="link" disabled={!playing} title={titles[node]}
      onclick={() => onfollow(node)}>{text}</button>
  {/if}
{/snippet}

<article class="card wiki">
  <h1>{titles[page.node]}</h1>
  <p class="source">Vikipedi, özgür ansiklopedi · 1 Ekim 2026 sürümü</p>

  {#each sections as s, i (i)}
    {#if s.level > 0}
      {#if s.level <= 2}<h2>{s.title}</h2>{:else}<h3>{s.title}</h3>{/if}
    {/if}
    {#each s.paras as para, j (j)}
      <p>{#each para as piece, k (k)}{#if piece.node === undefined}{piece.text}{:else}{@render link(piece.node, piece.text)}{/if}{/each}</p>
    {/each}
  {/each}

  {#if otherGroups.length}
    <aside class="other" aria-labelledby="other-title">
      <h2 id="other-title">Bu sayfadaki diğer bağlantılar</h2>
      <p class="note">Metinde görünmeyen ama sayfanın bağlantısı olan maddeler (şablon, tablo, kaynakça, görsel
        açıklaması; kaynağı belirlenemeyenler ayrı).</p>
      {#each otherGroups as g (g.kind)}
        <h3>{g.kind} <span class="n">({g.nodes.length})</span></h3>
        <ul>
          {#each g.nodes as v (v)}<li>{@render link(v, titles[v])}</li>{/each}
        </ul>
      {/each}
    </aside>
  {/if}

  <footer>Türkçe Vikipedi, 1 Ekim 2026 dökümü · CC BY-SA 4.0</footer>
</article>

<style>
  .wiki { padding: 1.5rem 2rem 1.25rem; min-width: 0; }
  h1 { font-size: 2rem; margin: 0; border-bottom: 1px solid var(--line); padding-bottom: 0.3rem; }
  .source { color: var(--muted); font-size: 0.82rem; margin: 0.4rem 0 1rem; }
  h2 { font-size: 1.35rem; border-bottom: 1px solid var(--line); padding-bottom: 0.2rem; margin: 1.6rem 0 0.6rem; }
  h3 { font-size: 1.1rem; margin: 1.2rem 0 0.4rem; }
  p { font-family: var(--serif); font-size: 1.04rem; line-height: 1.65; margin: 0 0 0.8rem; overflow-wrap: anywhere; }
  .link { all: unset; color: var(--link); cursor: pointer; border-radius: 3px; }
  .link:hover { text-decoration: underline; }
  .link:focus-visible { outline: 2px solid var(--teal); outline-offset: 1px; }
  .link:disabled { cursor: default; text-decoration: none; }
  .visited { color: var(--nolink); }
  .nolink { color: var(--nolink); }
  .other { margin-top: 2rem; border: 1px solid var(--line); border-radius: 12px; padding: 0.4rem 1.2rem 1rem; background: #f8fbfc; }
  .other h2 { border: none; font-size: 1.15rem; margin: 0.8rem 0 0.2rem; }
  .other .note { font-family: var(--sans); font-size: 0.85rem; color: var(--muted); }
  .other h3 { font-family: var(--sans); font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .other .n { font-weight: 400; }
  .other ul { list-style: none; padding: 0; margin: 0; columns: 3 14rem; column-gap: 1.5rem; }
  .other li { break-inside: avoid; padding: 0.1rem 0; font-size: 0.95rem; }
  footer { margin-top: 1.5rem; padding-top: 0.6rem; border-top: 1px solid var(--line); color: var(--muted); font-size: 0.8rem; }
</style>
