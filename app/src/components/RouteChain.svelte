<script lang="ts">
  // A route as a chain of titles; long routes keep the first and last steps, and the step where the agent got stuck.
  import { chainParts } from '../lib/routes';

  let { path, titles, head = 4, tail = 3, stuck = null }: {
    path: number[]; titles: string[]; head?: number; tail?: number; stuck?: number | null;
  } = $props();

  const parts = $derived(chainParts(path.length, head, tail, stuck));
</script>

<ol class="chain">
  {#each parts as p, j (j)}
    {#if 'hidden' in p}<li class="gap">… {p.hidden} sayfa daha …</li>
    {:else}<li>{#if p.step === stuck}<b class="stuck">{titles[path[p.step]]} (tıkandı)</b>{:else}{titles[path[p.step]]}{/if}</li>{/if}
  {/each}
</ol>

<style>
  .chain { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 0.2rem 0; font-size: 0.92rem; }
  .chain li + li::before { content: '→'; color: var(--muted); margin: 0 0.4rem; }
  .gap { color: var(--muted); font-style: italic; }
  .stuck { color: var(--brick); }
</style>
