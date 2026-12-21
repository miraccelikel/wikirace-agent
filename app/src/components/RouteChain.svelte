<script lang="ts">
  // A route as a chain of titles; long routes keep the first and last steps and summarise the middle.
  let { path, titles, head = 4, tail = 3 }: { path: number[]; titles: string[]; head?: number; tail?: number } = $props();

  const parts = $derived.by(() => {
    if (path.length <= head + tail + 1) return { first: path, hidden: 0, last: [] as number[] };
    return { first: path.slice(0, head), hidden: path.length - head - tail, last: path.slice(-tail) };
  });
</script>

<ol class="chain">
  {#each parts.first as v, i (i)}<li>{titles[v]}</li>{/each}
  {#if parts.hidden > 0}<li class="gap">… {parts.hidden} sayfa daha …</li>{/if}
  {#each parts.last as v, i (i)}<li>{titles[v]}</li>{/each}
</ol>

<style>
  .chain { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 0.2rem 0; font-size: 0.92rem; }
  .chain li + li::before { content: '→'; color: var(--muted); margin: 0 0.4rem; }
  .gap { color: var(--muted); font-style: italic; }
</style>
