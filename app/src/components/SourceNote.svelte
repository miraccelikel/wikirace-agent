<script lang="ts">
  // Under every article: where the text comes from, what was changed and its licence. The links open in a new tab, so a
  // game in progress is not lost.
  import { LICENCE_URL, wikipediaUrl } from '../lib/source';

  let { title }: { title: string } = $props();
</script>

<footer class="mw-footer">Kaynak: Türkçe Vikipedi,
  <a href={wikipediaUrl(title)} target="_blank" rel="noopener noreferrer">“{title}”</a> maddesi ve yazarları, 1 Ekim 2026 dökümü.
  Metin <a href={LICENCE_URL} target="_blank" rel="noopener noreferrer license">CC BY-SA 4.0</a> lisansı altındadır. Değiştirildi: görseller ve
  tablolar çıkarıldı, bilgi kutusu ham şablon alanlarından yeniden kuruldu. Bu uygulamanın Vikipedi ya da Wikimedia Vakfı ile
  bağlantısı yoktur.</footer>
