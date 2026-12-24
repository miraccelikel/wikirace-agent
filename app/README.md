# Wikirace sunum uygulaması

[English below](#wikirace-presentation-app)

Türkçe Vikipedi'de bağlantıdan bağlantıya hedefe ulaşma oyunu ve projedeki ajanların kayıtlı kararları. Dört ekran:

- **Oyna:** seçim kümesinden bir görev seç, yalnız sayfadaki bağlantılara tıklayarak hedefe ulaş. Oyun bitince rotan
  en kısa yolun uzunluğuyla ve ajanların aynı görevdeki rotalarıyla karşılaştırılır; istersen bir en kısa yol gösterilir. Seçtiğin rakip ajanın hamleleri de
  yalnız o zaman açılır ve seninkilerle adım adım yan yana gelir. "İpucu" düğmesi, istenince, bulunduğun sayfadan hedefe
  (ziyaret edilmiş sayfalara dönmeden) en az kaç tık kaldığını söyler; kaç kez kullanıldığı sonuç kartında yazar.
  "Oyunu bitir" ile oyun hedefe varmadan bırakılabilir; kart hem baştan hem kalınan sayfadan bir en kısa yol gösterir. Görev
  listesi her açılışta karışık gelir; cinsellik, şiddet ve uyuşturucuyla ilgili görevler listenin sonundadır.
- **İzle:** bir ajanın kayıtlı oyunu adım adım; her sayfada sıralayıcının 10 adayı, Bilge benzerliği ve verilen karar.
  "Oynat" düğmesi oyunu kendiliğinden ilerletir.
- **Karşılaştır:** en çok üç ajanın aynı görevdeki rotası, hedefe uzaklığa göre dizilmiş bir haritada. Kaybeden ajanın
  hedefe en çok yaklaştığı ve bir daha geçemediği sayfa işaretlenir; oradan neden ilerleyemediği kayıttan sayılır.
  Bir en kısa yol listede ve haritada (yeşil kesikli çizgi) gösterilir.
  "Yarışı oynat" rotaları tık tık ilerletir, bir kutuya tıklayınca ayrıntısı açılır; altındaki grafik haritada gizlenen
  tıklar dahil bütün oyunda hedefe uzaklığı gösterir.
- **Sonuçlar:** bütün ajanların kayıtlı sonuçları (seçim kümesi ve nihai test). Kaynak dosyaların yolu ve karması
  `public/data/results/summary.json.gz` içindedir.
- **Araştırma:** projenin amacı, soruları, verisi, yöntemleri, sonuçları, sınırlılıkları ve rapor bağlantıları. Metin
  `src/lib/research.ts` içindedir; bir test, ekrandaki sayıların raporlarda aynen geçtiğini denetler.

Uygulama sunucusuzdur. Tarayıcı yalnız `public/data` altındaki gzip'li dosyaları okur; canlı Vikipedi, analitik, çerez
ya da sunucuya gönderilen oyun kaydı yoktur. Açık/koyu tema sisteme uyar; üst çubuktaki düğmeyle seçilen farklı tema
yalnız tarayıcının kendi belleğinde tutulur. Ekrandaki her sayı bu dosyalardan gelir; dosyalar mevcut kayıtlardan
üretilir ve `public/data/manifest.json` her birinin SHA-256 karmasını listeler.

### Gereksinimler

- Node.js 22 ve npm
- Yalnız veriyi yeniden üretmek için: Python 3.11+, depo kökünde `pip install -e ".[dev]"` ve yerel veri klasörü
  (`data/interim/trwiki/20261001`, Vikipedi dökümü ve seçim kayıtları)

### Yerelde çalıştırma

Veri depoda hazır geldiği için Python adımı gerekmez.

```powershell
cd app
npm ci
npm run dev        # http://localhost:5173
```

| Komut | Ne yapar |
|---|---|
| `npm run dev` | Geliştirme sunucusu; kaydettiğin değişiklik sayfaya hemen yansır |
| `npm test` | Birim testleri (Vitest): tarayıcı BFS'i Python BFS'iyle aynı mı, oyun dosyalarında uzaklık yok mu |
| `npm run check` | Tip denetimi (svelte-check) |
| `npm run build` | Üretim derlemesi `dist/` klasörüne |
| `npm run preview` | Derlenmiş sürümü `http://localhost:4173` adresinde sunar |

`dist/` göreli yollarla derlenir (`base: './'`); herhangi bir statik sunucuda ya da alt klasörde çalışır.

### Veriyi yeniden üretme (dışa aktarma)

Depo kökünde, `PYTHONPATH=src` ile, aşamalar şu sırayla çalışır:

```powershell
$env:PYTHONPATH = "src"
python -m wikirace.export graph      # ileri/geri graf (CSR) ve başlıklar
python -m wikirace.export tasks      # seçim kümesi görevleri
python -m wikirace.export content    # makale metni ve bağlantı aralıkları, yerel dökümden
python -m wikirace.export infobox    # girişteki bilgi kutusu, yerel dökümden
python -m wikirace.export replay n4  # ayrıca: b, ppo0, ppo1, ppo2 (Navigator ile yeniden oynatma, önbellekli)
python -m wikirace.export validate   # yeniden oynatılan oyunlar mevcut kayıtlarla birebir aynı mı; uyuşmazlık durdurur
python -m wikirace.export agents     # ajanların görev başına kararları ve rotaları
python -m wikirace.export results    # özet sonuçlar, kaynak yolu ve karmasıyla
python -m wikirace.export manifest   # public/data/manifest.json
```

Aynı girdiden bayt düzeyinde aynı dosyalar çıkar. Bütün görevler seçim kümesinden gelir; teyit, nihai test ve arşiv
kümeleri açılmaz. Nihai test sayıları mevcut özet kaydından aynen kopyalanır. Oyna ekranının yüklediği dosyalarda
gerçek uzaklık yoktur; ipucu, oyuncu isterse indirilen bağlantı grafından hesaplanır.

### Yayınlama

`.github/workflows/pages.yml` uygulamayı GitHub Pages'e yayınlar. Yalnız elle çalışır (Actions → Pages → Run
workflow); push onu tetiklemez. İlk çalıştırmadan önce Settings → Pages → Source "GitHub Actions" seçilmeli. Özel
depolarda Pages ücretli plan ister.

### Erişilebilirlik ve performans

- Klavye: bütün düğmeler, bağlantılar ve harita kaydırması Tab ile ulaşılır; "İçeriğe geç" bağlantısı ilk Tab'da
  görünür. Oyna'da tıklanan bağlantıdan sonra odak yeni sayfanın başlığına, oyun bitince sonuç kartına geçer.
  İzle'de ← ve → adım değiştirir.
- Metin karşıtlığı etkin öğelerde en az 4,5:1, grafik öğeleri en az 3:1. Sonuç çubuklarının tablo görünümü, haritanın metin karşılığı
  vardır. Renkler `src/app.css` içindedir; `tests/theme.test.ts` karşıtlığı iki temada da denetler.
- İlk açılış yaklaşık 550 KB (JS, CSS, yazı tipleri, başlıklar, görev listesi). Sayfa geçişi bir içerik
  parçası (ortalama ~100 KB, en çok ~400 KB) ve bir bilgi kutusu parçası (~10 KB) indirir; aynı parçadaki sayfalar
  bellekten gelir. İmleç bir bağlantının üstünde durunca o sayfa önden yüklenir.
- İndirme başarısız olursa iki kez daha denenir; yine olmazsa ekran bunu söyler ve 5 saniyede bir yeniden dener. "Kayıt
  yok" yalnız kayıt gerçekten yoksa yazar.
- Karşılaştırma haritası uzaklıkları ajan kayıtlarından okur. 2,7 MB'lık graf yalnız "İpucu", "En kısa yolu göster" ya da
  "Her adımda kaç tık kaldığını göster" düğmesine basılınca iner;
  Karşılaştır'da ise yalnız hiçbir ajan en kısa yolu bulamadıysa, harita çizildikten sonra.
- Boş önbellekle, `npm run preview` üzerinde ölçülen süreler (ilk açılış / sayfa geçişi / harita): 9 Mbps'te
  0,9 sn / 0,2-0,5 sn / 1,2 sn; 1,6 Mbps'te 3,3 sn / 0,6-1,9 sn / 4,7 sn.

### Lisans ve kaynaklar

Makale metni Türkçe Vikipedi'nin 1 Ekim 2026 dökümündendir ve [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.tr) lisansı
altındadır; her maddenin altında aslına ve lisansa bağlantı vardır. Görseller ve tablolar gösterilmez;
bilgi kutuları dökümdeki ham şablon alanlarından yeniden kurulur. Yazı tipleri (Inter, Source Serif 4) SIL Open Font
License 1.1 ile yerel olarak gelir; lisansları `src/assets/fonts/` altındadır.

---

# Wikirace presentation app

The Wikirace game on Turkish Wikipedia (reach the target page by following links) and the recorded decisions of the
project's agents. Four screens:

- **Oyna (Play):** pick a selection-set task and reach the target by clicking links on the page only. When the game
  ends, your route is compared with the shortest path length and the agents' routes on the same task; one shortest route
  is shown on request. The moves of the opponent you picked are revealed only then, step by step next to yours. The "İpucu"
  (hint) button tells, when asked, the fewest clicks left from the current page without re-entering visited pages; the
  result card shows how often it was used. "Oyunu bitir" (end the game) stops before the target; the card then shows a
  shortest route from the start and from the last page. The task list opens in a new random order every time, with tasks about sex,
  violence or drugs at its end.
- **İzle (Watch):** a recorded agent game step by step: on every page the ranker's ten candidates, the Bilge similarity
  and the decision. The "Oynat" (play) button advances the game by itself.
- **Karşılaştır (Compare):** the routes of up to three agents on the same task, on a map ordered by distance to the
  target. For a lost game the page where the agent came closest and never got past is marked, with the reasons counted
  from the record. A shortest route is shown in the list and on the map (dashed green line). "Yarışı oynat" replays the routes click by click, a box opens its details when clicked, and the chart
  below shows the distance over the whole game, including the clicks the map hides.
- **Sonuçlar (Results):** the recorded results of every agent (selection set and final test). The paths and hashes of
  the source files are in `public/data/results/summary.json.gz`.
- **Araştırma (Research):** the aim, questions, data, methods, findings and limits of the project, with links to the
  reports. The text is in `src/lib/research.ts`; a test checks that the numbers on the screen stand in the reports.

The app has no server. The browser reads only the gzipped files under `public/data`. There is no live Wikipedia, no
analytics, no cookies and no game data sent anywhere. The light or dark theme follows the system; a different
choice made with the header button is kept only in the browser's own storage. Every number on screen comes from these files, which are
generated from the existing records. `public/data/manifest.json` lists the SHA-256 of each one.

### Requirements

- Node.js 22 and npm
- Only to regenerate the data: Python 3.11+, `pip install -e ".[dev]"` at the repository root, and the local data
  folder (`data/interim/trwiki/20261001`, the Wikipedia dump and the selection records)

### Run locally

The data is committed, so no Python step is needed.

```powershell
cd app
npm ci
npm run dev        # http://localhost:5173
```

| Command | What it does |
|---|---|
| `npm run dev` | Development server with hot reload |
| `npm test` | Unit tests (Vitest): the browser BFS matches the Python BFS, the play files carry no distance |
| `npm run check` | Type check (svelte-check) |
| `npm run build` | Production build into `dist/` |
| `npm run preview` | Serves the build at `http://localhost:4173` |

`dist/` uses relative paths (`base: './'`), so it works on any static server or under a sub-path.

### Regenerate the data (export)

From the repository root, with `PYTHONPATH=src`, run the stages in this order:

```powershell
$env:PYTHONPATH = "src"
python -m wikirace.export graph      # forward/reverse graph (CSR) and titles
python -m wikirace.export tasks      # selection-set tasks
python -m wikirace.export content    # article text with link spans, from the local dump
python -m wikirace.export infobox    # the lead's infobox, from the local dump
python -m wikirace.export replay n4  # also: b, ppo0, ppo1, ppo2 (replay with Navigator, cached)
python -m wikirace.export validate   # replayed games must equal the existing records; any mismatch stops
python -m wikirace.export agents     # per-task decisions and routes of the agents
python -m wikirace.export results    # result summaries, with source path and hash
python -m wikirace.export manifest   # public/data/manifest.json
```

The same inputs give byte-identical files. Every task comes from the selection set; the confirmation, final test and
archive sets are never opened. Final test numbers are copied verbatim from the existing summary record. The files the
Play screen loads contain no true distance; the hint is computed from the link graph, downloaded only if the player asks.

### Publishing

`.github/workflows/pages.yml` publishes the app to GitHub Pages. It runs only by hand (Actions → Pages → Run
workflow); a push does not trigger it. Before the first run set Settings → Pages → Source to "GitHub Actions". Pages
on a private repository needs a paid plan.

### Accessibility and performance

- Keyboard: every button, link and the map scroll area is reachable with Tab; a "skip to content" link appears on the
  first Tab. In Play, focus moves to the new page's title after a link and to the result card when the game ends. In
  Watch, ← and → change the step.
- Text contrast of enabled elements is at least 4.5:1, graphical marks at least 3:1. The result bars have a table view and the map a text
  equivalent. The colours are in `src/app.css`; `tests/theme.test.ts` checks their contrast in both themes.
- First load is about 550 KB (JS, CSS, fonts, titles, task list). A page change downloads one content
  shard (about 100 KB on average, at most about 400 KB) and one infobox shard (about 10 KB); pages in the same shard
  come from memory. Resting the pointer on a link loads its page ahead of the click.
- A failed download is tried twice more; after that the screen says so and tries again every 5 seconds. "Kayıt yok" (no
  record) appears only when there really is no record.
- The comparison map reads distances from the agents' records. The 2.7 MB graph is downloaded only when "İpucu" (hint), "En kısa
  yolu göster" (show a shortest route) or "Her adımda kaç tık kaldığını göster" (show the distance at every step) is
  pressed; in Compare only when no agent found a shortest route, after the map is drawn.
- Times measured with an empty cache on `npm run preview` (first load / page change / map): 0.9 s / 0.2-0.5 s / 1.2 s at
  9 Mbps; 3.3 s / 0.6-1.9 s / 4.7 s at 1.6 Mbps.

### Licence and sources

The article text comes from the 1 October 2026 dump of Turkish Wikipedia and is licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); every article links to its original and to the licence. Images and tables are not shown; infoboxes are rebuilt from the raw template fields in the dump. The fonts (Inter, Source Serif 4) are
bundled locally under the SIL Open Font License 1.1; their licences are in `src/assets/fonts/`.
