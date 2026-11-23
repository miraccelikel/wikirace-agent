# Wikirace Ajanı (Bilgi Maliyetli)

Türkçe Vikipedi'de bir başlangıç maddesinden hedef maddeye en düşük toplam maliyetle ulaşmayı öğrenen
ajan (bitirme projesi). Ajan sayfadaki linklerin yalnızca başlıklarını bedavaya görür; bir adayın giriş
metnini öğrenmek için ona göz atar ve bunun bedeli c'dir. Toplam maliyet = tıklama + c × göz atma.
Sistem önce Wikispeedia veri setinde kurulup doğrulanır, ardından Türkçe Vikipedi'ye taşınır.

Gerçek dünyadaki karşılığı: Vikipedi'de göz atma, sayfa önizlemelerinin de dayandığı hafif özet
isteğine; tıklama ise tam sayfa isteğine karşılık gelir. Ajan dökümde eğitilir. Ardından canlı Türkçe
Vikipedi'de, her sayfayı okuyan saf bir ajana göre kaç istek ve bayt tasarruf ettiği ölçülür (AS5).
Proje üç ekranlı bir uygulamayla teslim edilir: Oyna (insan ajana karşı aynı kurallarla oynar), İzle
(ajanın oyunları adım adım) ve Canlı (canlı Vikipedi'de okuma tasarrufu).

Dayanak belgeler: *Wikirace Agent (Bilgi Maliyetli)* ve *Wikirace Ajanı — Geliştirme Planı (Bilgi
Maliyetli)*, 21 Ekim 2026; 24 Ekim güncellemesi ve 4 Kasım birleşik sürümü. Göz atma maliyetleri 4.
aşamadaki danışman onaylı kararla c = 0,005 / 0,01 / 0,02 / 0,03'tür. Aşamaların durumu:
[docs/README.md](docs/README.md).

## Kurulum

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

`src` kaynak köküdür; modüller doğrudan içe aktarılır (`from graph import Graph`,
`from data import wikispeedia`).

## Veri

```bash
python src/data/download.py wikispeedia
python -m data.extract
python -m data.wikispeedia
```

Türkçe Vikipedi dökümü (2026-10-01 anlık görüntüsü: graf tabloları yaklaşık 567 MB, madde metinleri
yaklaşık 1.058 MB) `data/raw/trwiki/20261001/` altına iner ve resmî SHA-1 özetleriyle doğrulanır.

```bash
python src/data/download.py trwiki --date 20261001
python -m data.inspect_trwiki
python -m data.trwiki_feasibility
```

Veriler `data/` altına iner ve depoya girmez.

Wikimedia'ya giden bütün istekler kendini tanıtan bir User-Agent ile, düşük hızla yapılır ve hız
sınırına (429) takılınca söylenen süre kadar beklenir. User-Agent'taki iletişim bilgisi
`WIKIRACE_CONTACT` ortam değişkeniyle verilir; Wikimedia'nın User-Agent politikası bunu ister.

### Türkçe alt graf ve metin özellikleri (3. aşama)

```bash
python -m data.pageviews
python -m data.trwiki_graph
python -m data.trwiki_texts
.venv/Scripts/python -m pip install -e ".[embeddings]"
python -m data.embeddings
```

- `data.pageviews`: Eylül 2026 görüntülenmeleri. 6 GB'lık aylık dosyanın yalnızca tr.wikipedia
  aralığı (~36 MB) indirilir ve Wikimedia'nın en çok okunan 1000 sayfa listesiyle doğrulanır.
  Ana sunucu yavaşsa `WIKIRACE_OTHER_MIRROR=https://ftp.acc.umu.se/mirror/wikimedia.org/other`.
- `data.trwiki_graph`: tam link grafı ve en çok okunan 30.000 maddenin en büyük güçlü bağlı
  bileşeni (29.178 madde).
- `data.trwiki_texts`: madde metni dökümünden giriş bölümleri; başlık ve giriş TF-IDF'i.
- `data.embeddings`: çok dilli ve BERTurk tabanlı modellerle başlık ve giriş gömmeleri.

Canlı sayfayla karşılaştırılacak 20 rastgele madde:

```bash
python -m data.trwiki_samples
python -m data.compare_live data/interim/trwiki/20261001/samples
```

## Değerlendirme

```bash
wikirace eval --graph wikispeedia --agents random,title-greedy,intro-greedy,bfs --cost 0.005,0.01,0.02,0.03
```

Ajanlar: `random`, `title-greedy` (hiç göz atmaz), `intro-greedy` (10 adayın hepsine göz atar),
`threshold` (eşik kuralı), `bfs` (tıklama için alt sınır) ve `oracle` (yalnızca analiz: hep göz atan ajanın
tıklamalarını sayfa başına en fazla bir göz atmayla yapar; gerçekte oynanamaz). Test setleri: `random` (en büyük güçlü bağlı bileşenden rastgele çiftler),
`stratified` (her en kısa yol uzunluğundan eşit sayıda çift), `human` (insanların en az 4 kez oynadığı
görevler; insanlarla yalnızca tıklama karşılaştırılır). Aynı tohum (`--seed`) aynı sonucu verir.
Bütün seçenekler: `wikirace eval --help`.

Türkçe alt graf için `--graph trwiki`; başlık ve giriş puanlarının metin temsili `--text tfidf`,
`--text multilingual` ya da `--text berturk`. Başlık ve giriş açgözlüsü birlikte çalıştırıldığında
ikisinin de kazandığı oyunlardaki tıklama farkı ve her şeye göz atmanın kendini amorti ettiği c*
de yazdırılır.

### Mesafe modelleri (4. aşama)

```bash
wikirace train --graph trwiki
wikirace eval --graph trwiki --text models --pairs 2000 --agents random,title-greedy,intro-greedy,threshold,bfs
```

`train` hedef maddeleri eğitim, doğrulama ve test olarak böler. Ardından başlık ve giriş LightGBM mesafe
modellerini eğitir, test hedeflerinde ölçer (MAE, recall@10) ve eşik kuralının τ'sunu her c için
doğrulama setinde ayarlar. `--text models` ajanları bu modellerle ve yalnızca test hedefli çiftlerde oynatır.

West ve Leskovec (2012) ile karşılaştırma `--rules west-leskovec` ile yapılır (makalenin Algoritma 1'i,
göz atma maliyeti olmadan). Kapı ölçümleri: [docs/asama2-kapi.md](docs/asama2-kapi.md),
[docs/asama3-kapi.md](docs/asama3-kapi.md),
[docs/asama4-kapi.md](docs/asama4-kapi.md).

## Testler

```bash
pytest
pytest -m "not slow"
ruff check src tests
```

Veri gerektiren testler, veri indirilmemişse atlanır.
