<script lang="ts">
  // Shown where data could not be downloaded. Tries again by itself, so the screen recovers when the connection does.
  let { onretry }: { onretry: () => void } = $props();

  const EVERY_S = 5;
  $effect(() => {
    const timer = setTimeout(() => onretry(), EVERY_S * 1000);
    const online = () => onretry();
    window.addEventListener('online', online);
    return () => {
      clearTimeout(timer);
      window.removeEventListener('online', online);
    };
  });
</script>

<div class="load-error" role="alert">
  <div>
    <b>Veriler indirilemedi.</b>
    <p>Bağlantı kesilmiş ya da uygulamanın sunucusu kapanmış olabilir. {EVERY_S} saniyede bir kendiliğinden yeniden denenir.</p>
  </div>
  <button class="btn" onclick={onretry}>Şimdi dene</button>
</div>

<style>
  .load-error { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.7rem 1.2rem; background: var(--fail-soft); color: var(--ink);
    border-radius: 12px; padding: 0.9rem 1.1rem; margin: 0.4rem 0; }
  p { margin: 0.15rem 0 0; font-size: 0.9rem; }
</style>
