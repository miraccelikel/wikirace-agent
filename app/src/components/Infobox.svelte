<script lang="ts">
  // The lead's infobox in Wikipedia's layout; the caller decides how a linked piece of a value is drawn.
  import type { Snippet } from 'svelte';
  import { paragraphs } from '../lib/article';
  import type { Infobox } from '../lib/data/types';

  let { box, title, link }: { box: Infobox; title: string; link: Snippet<[number, string]> } = $props();

  const rows = $derived(box.rows.map((r) => ('heading' in r ? r : { ...r, lines: paragraphs(r.text, r.breaks, r.links) })));
</script>

<table class="infobox" aria-label="Bilgi kutusu: {box.header || title}">
  <tbody>
    <tr><th colspan="2" class="above">{box.header || title}</th></tr>
    {#each rows as r, i (i)}
      {#if 'heading' in r}
        <tr><th colspan="2" class="group">{r.heading}</th></tr>
      {:else}
        <tr>
          <th scope="row">{r.label}</th>
          <td>
            {#each r.lines as line, j (j)}
              <div>{#each line as piece, k (k)}{#if piece.node === undefined}{piece.text}{:else}{@render link(piece.node, piece.text)}{/if}{/each}</div>
            {/each}
          </td>
        </tr>
      {/if}
    {/each}
  </tbody>
  <tfoot>
    <tr><td colspan="2" class="note">Dökümdeki şablon alanlarından; görseller gösterilmez, alan adları parametre adlarıdır.</td></tr>
  </tfoot>
</table>

<style>
  .infobox { float: right; clear: right; width: 22em; margin: 0.5em 0 1em 1.4em; border: 1px solid var(--mw-border);
    background: var(--mw-box); color: var(--mw-text); font-size: 0.88rem; line-height: 1.5; border-spacing: 3px; padding: 0.2em; }
  th.above { font-size: 1.25em; text-align: center; padding: 0.2em 0.3em 0.3em; }
  th, td { vertical-align: top; text-align: left; padding: 0.15em 0.3em; overflow-wrap: anywhere; }
  th[scope='row'] { font-weight: 700; width: 38%; }
  th.group { background: var(--mw-rule); text-align: center; padding: 0.25em; }
  .note { color: var(--mw-subtle); font-size: 0.78rem; text-align: center; padding-top: 0.4em; border-top: 1px solid var(--mw-rule); }
  @container (max-width: 620px) {
    .infobox { float: none; width: 100%; margin: 0.5em 0 1em; }
  }
</style>
