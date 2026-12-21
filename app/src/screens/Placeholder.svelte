<script lang="ts">
  let { title, text }: { title: string; text: string } = $props();
</script>

<section class="card">
  <h1>{title}</h1>
  <p>{text}</p>
</section>

<style>
  section { padding: 2rem; }
  h1 { margin-top: 0; }
</style>
