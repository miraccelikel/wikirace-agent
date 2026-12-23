<script lang="ts">
  // The playable article in Wikipedia's reading view: title, contents sidebar, sections and the links of the page.
  import { isEmptySection, paragraphs } from '../lib/article';
  import type { Page } from '../lib/data/types';
  import { OTHER_KIND_NAMES } from '../lib/names';
  import Infobox from './Infobox.svelte';

  let { page, titles, visited, playing, onfollow, onintent }: {
    page: Page;
    titles: string[];
    visited: Set<number>;
    playing: boolean;
    onfollow: (node: number) => void;
    onintent?: (node: number) => void; // the pointer rests on a link, or a finger touches it
  } = $props();

  const uid = $props.id();
  const sections = $derived(page.sections.map((s) => ({ ...s, paras: paragraphs(s.text, s.breaks, s.links) })));
  const toc = $derived(sections.map((s, i) => ({ i, level: s.level, title: s.title })).filter((s) => s.level > 0 && s.title));
  // Links shown in the infobox are no longer "not visible"; they leave the list of other links.
  const inBox = $derived(new Set((page.infobox?.rows ?? []).flatMap((r) => ('links' in r ? r.links.map((l) => l[2]) : []))));
  const otherGroups = $derived.by(() => {
    const out: { kind: string; nodes: number[] }[] = [];
    for (const k of [1, 2, 3, 4, 0]) {
      const nodes = page.other.filter(([v, kind]) => kind === k && !inBox.has(v)).map(([v]) => v);
      if (nodes.length) out.push({ kind: OTHER_KIND_NAMES[k], nodes });
    }
    return out;
  });

  // A followed link disappears with the old page; keyboard and screen reader users continue from the new title.
  $effect(() => {
    void page.node;
    document.getElementById(`${uid}-top`)?.focus({ preventScroll: true });
  });

  // Only a pointer that stays a moment counts, so sweeping over a paragraph asks for nothing.
  let resting: ReturnType<typeof setTimeout> | undefined;
  const rest = (node: number) => {
    clearTimeout(resting);
    resting = setTimeout(() => onintent?.(node), 80);
  };
  $effect(() => () => clearTimeout(resting));

  function jump(id: string) {
    const el = document.getElementById(id);
    el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    el?.focus({ preventScroll: true });
  }
</script>

{#snippet link(node: number, text: string)}
  {#if node < 0}
    <span class="mw-nolink" title="Oyun grafında olmayan bağlantı">{text}</span>
  {:else if visited.has(node)}
    <span class="mw-visited" title="Ziyaret ettin: {titles[node]}">{text}</span>
  {:else}
    <button class="mw-link link" disabled={!playing} title={titles[node]}
      onpointerenter={() => rest(node)} onpointerleave={() => clearTimeout(resting)} onpointerdown={() => onintent?.(node)}
      onclick={() => onfollow(node)}>{text}</button>
  {/if}
{/snippet}

<article class="mw page">
  <div class={["cols", { "with-toc": toc.length > 0 }]}>
    {#if toc.length}
      <nav class="toc" aria-label="İçindekiler">
        <div class="toc-h">İçindekiler</div>
        <ul>
          <li><button onclick={() => jump(`${uid}-top`)}>(Başa dön)</button></li>
          {#each toc as t (t.i)}
            <li class={{ sub: t.level > 2 }}><button onclick={() => jump(`${uid}-s${t.i}`)}>{t.title}</button></li>
          {/each}
        </ul>
      </nav>
    {/if}

    <div class="body">
      <h1 class="mw-title" id="{uid}-top" tabindex="-1">{titles[page.node]}</h1>
      <p class="mw-sitesub">Vikipedi, özgür ansiklopedi · 1 Ekim 2026 sürümü</p>

      <div class="mw-content">
        {#if page.infobox}<Infobox box={page.infobox} title={titles[page.node]} {link} />{/if}
        {#each sections as s, i (i)}
          {#if s.level > 0 && s.title}
            {#if s.level <= 2}<h2 id="{uid}-s{i}" tabindex="-1">{s.title}</h2>
            {:else if s.level === 3}<h3 id="{uid}-s{i}" tabindex="-1">{s.title}</h3>
            {:else}<h4 id="{uid}-s{i}" tabindex="-1">{s.title}</h4>{/if}
          {/if}
          {#if isEmptySection(page.sections, i)}<p class="mw-empty">Bu bölümde gösterilecek metin yok; tablolar ve görseller gösterilmez.</p>{/if}
          {#each s.paras as para, j (j)}
            <p>{#each para as piece, k (k)}{#if piece.node === undefined}{piece.text}{:else}{@render link(piece.node, piece.text)}{/if}{/each}</p>
          {/each}
        {/each}
      </div>

      {#if otherGroups.length}
        <aside class="navbox" aria-labelledby="{uid}-other">
          <div class="nb-title" id="{uid}-other">Bu sayfadaki diğer bağlantılar</div>
          <p class="nb-note">Metinde ve bilgi kutusunda görünmeyen ama sayfanın bağlantısı olan maddeler (şablon, tablo, kaynakça, görsel
            açıklaması; kaynağı belirlenemeyenler ayrı).</p>
          <table>
            <tbody>
              {#each otherGroups as g (g.kind)}
                <tr>
                  <th scope="row">{g.kind} <span class="n">({g.nodes.length})</span></th>
                  <td>
                    {#each g.nodes as v, i (v)}{#if i > 0}<span class="dot" aria-hidden="true">{" · "}</span>{/if}{@render link(v, titles[v])}{/each}
                  </td>
                </tr>
              {/each}
            </tbody>
          </table>
        </aside>
      {/if}

      <footer class="mw-footer">Bu metin Türkçe Vikipedi'nin 1 Ekim 2026 dökümünden alınmıştır; görseller ve tablolar
        gösterilmez, bilgi kutusu ham şablon alanlarından yeniden kurulmuştur. Metin CC BY-SA 4.0 lisansı altındadır.</footer>
    </div>
  </div>
</article>

<style>
  .page { padding: 1.25rem 1.5rem 1rem; min-width: 0; container-type: inline-size; }
  .cols { display: block; }
  .toc { display: none; }
  @container (min-width: 860px) {
    .cols.with-toc { display: grid; grid-template-columns: 11.5rem minmax(0, 1fr); gap: 1.75rem; }
    .toc { display: block; position: sticky; top: 3.75rem; align-self: start; max-height: calc(100vh - 4.75rem); overflow: auto;
      font-size: 0.875rem; }
  }
  .toc-h { font-weight: 700; padding: 0.3rem 0 0.5rem; border-bottom: 1px solid var(--mw-rule); margin-bottom: 0.3rem; }
  .toc ul { list-style: none; margin: 0; padding: 0; }
  .toc li { margin: 0; }
  .toc li.sub { padding-left: 0.75rem; }
  .toc button { all: unset; display: block; padding: 0.22rem 0; color: var(--mw-link); line-height: 1.35; cursor: pointer;
    overflow-wrap: anywhere; }
  .toc button:hover { text-decoration: underline; }
  .toc button:focus-visible { outline: 2px solid var(--mw-link); outline-offset: 1px; }
  .body { min-width: 0; container-type: inline-size; }
  h1, h2, h3, h4 { scroll-margin-top: 3.5rem; }
  h1:focus, h2:focus, h3:focus, h4:focus { outline: none; }
  .link { all: unset; color: var(--mw-link); cursor: pointer; }
  .link:hover { text-decoration: underline; }
  .link:focus-visible { outline: 2px solid var(--mw-link); outline-offset: 1px; border-radius: 2px; }
  .link:disabled { cursor: default; text-decoration: none; }
  .navbox { margin-top: 2rem; border: 1px solid var(--mw-border); padding: 2px; font-size: 0.875rem; }
  .nb-title { background: var(--mw-nav); text-align: center; font-weight: 700; padding: 0.2rem 0.5rem; }
  .nb-note { margin: 0.3rem 0.5rem; color: var(--mw-subtle); font-size: 0.8rem; text-align: center; }
  table { width: 100%; border-collapse: separate; border-spacing: 0 2px; }
  th { background: var(--mw-nav-soft); text-align: right; padding: 0.25rem 0.6rem; white-space: nowrap; vertical-align: middle; width: 1%; }
  th .n { font-weight: 400; }
  td { background: var(--mw-box); padding: 0.25rem 0.6rem; line-height: 1.6; }
  .dot { font-weight: 700; color: var(--mw-text); }
</style>
