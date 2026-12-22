<script lang="ts">
  // Where a lost agent game got stuck and, unless brief, why it could not get closer.
  import { STUCK_REASON_NAMES, stuckSentence, type Failure, type StuckReasons } from '../lib/failure';

  let { failure, titles, brief = false }: { failure: Failure; titles: string[]; brief?: boolean } = $props();

  const reasons = $derived((Object.keys(STUCK_REASON_NAMES) as (keyof StuckReasons)[])
    .filter((k) => failure.reasons[k] > 0).sort((a, b) => failure.reasons[b] - failure.reasons[a]));
</script>

<div class="failure">
  <p><b>Nerede tıkandı?</b> {stuckSentence(failure, titles[failure.page])}</p>
  {#if !brief && reasons.length}
    <p class="why">Hedefe {failure.d} tık kalan {failure.pages} sayfada neden ilerleyemedi:</p>
    <ul>
      {#each reasons as k (k)}<li><b>{failure.reasons[k]} sayfa:</b> {STUCK_REASON_NAMES[k]}.</li>{/each}
    </ul>
  {/if}
</div>

<style>
  .failure { background: var(--brick-soft); border-radius: 10px; padding: 0.6rem 0.9rem; font-size: 0.9rem; margin: 0.4rem 0; }
  p { margin: 0; }
  .why { margin-top: 0.4rem; }
  ul { margin: 0.2rem 0 0; padding-left: 1.1rem; }
</style>
