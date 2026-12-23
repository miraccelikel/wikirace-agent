# Wikirace Ajanı · Türkçe Vikipedi

*[English](README.md)*

Türkçe Vikipedi'de bir maddeden hedef maddeye yalnız bağlantılara tıklayarak ulaşan bir ajan (Yazılım Mühendisliği
bitirme projesi). Proje, pekiştirmeli öğrenmenin (RL) bu oyuna gerçekte ne kattığını önceden kayıtlı deneylerle
ölçüyor.

**Ana sonuçlar**

- **Nihai test (12.000 görev, bir kez):** PPO-Full v1 ajanı, en iyi denetimli sıralayıcı N4'ü SPL'de +0,060
  [+0,054, +0,067], başarıda +3,4 puan geçti.
- **Ajan ne yapıyor?** Oyunların %81'ini kazanıyor; kazandıklarının yaklaşık yarısında en kısa yolu ya da bir tık
  uzununu buluyor. Kayıpların çoğunda hedefe iki tık yaklaşıyor ama doğru bağlantı seçeneklerine girmiyor.
- **İkinci nesil:** aynı seçeneklerde basit bir denetimli seçici SPL'de PPO'ya yetişiyor. Darboğaz karar algoritması
  değil, aday üretimi ve yerel bilgi.

Proje bilgi maliyetli bir ajanla başladı (bir bağlantının giriş metnine göz atmanın bedeli olan oyun, 1.–5. aşama)
ve navigasyon sorusuna evrildi. Hikâyenin tamamı: [proje özeti](docs/proje-ozeti.md) · bütün belgeler:
[okuma rehberi](docs/README.tr.md).

## Uygulama

Bir görevi kendin oyna, bir ajanın kararlarını adım adım izle ya da birkaç ajanı aynı haritada karşılaştır
([nasıl çalıştırılır](app/README.md)).

**Oyna:** yalnız bağlantılara tıklayarak "Işık" maddesinden "Buğday" maddesine ulaş.

![Oyna ekranı: Vikipedi görünümünde madde, hedef, tık sayacı, ipucu ve rakip](docs/images/app-play.png)

**Karşılaştır:** aynı görevi iki ajan oynuyor. Her sütun hedefe bir tık daha yakın; yeşil kesikli çizgi bir en kısa yol.

![Karşılaştır ekranı: iki ajanın rotası ve bir en kısa yol haritada, altında her tıktan sonraki uzaklık](docs/images/app-compare.png)

İlk görseldeki madde metni: Türkçe Vikipedi, ["Işık"](https://tr.wikipedia.org/wiki/I%C5%9F%C4%B1k), CC BY-SA 4.0.

## Depo düzeni

| Klasör | İçerik |
|---|---|
| `src/` | Veri hattı, oyunlar, sıralayıcılar, RL ajanları ve her deneyin çalıştırıcısı |
| `src/wikirace/` | [Uygulama arayüzü ve mimari](docs/architecture/README.md) · N4, B ve PPO v1 |
| `tests/` | Birim, entegrasyon ve deney testleri |
| `docs/` | Aşama raporları, protokoller, ön kayıtlar ve karar raporları |
| `app/` | Sunum uygulaması: görevleri oynama, ajanların oyunlarını izleme ve karşılaştırma ([kılavuz](app/README.md)) |

Veriler ve modeller `data/` altında yerelde tutulur, depoya girmez.

## Kurulum

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

Deneyleri yapıldıkları sürümlerle yeniden çalıştırmak için [requirements.txt](requirements.txt) dosyasını kullan.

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
göz atma maliyeti olmadan). 2.–4. aşamaların kapı ölçümleri: [docs/1-bilgi-maliyetli/asama2-kapi.md](docs/1-bilgi-maliyetli/asama2-kapi.md),
[docs/1-bilgi-maliyetli/asama3-kapi.md](docs/1-bilgi-maliyetli/asama3-kapi.md),
[docs/1-bilgi-maliyetli/asama4-kapi.md](docs/1-bilgi-maliyetli/asama4-kapi.md).

## Navigasyon sonuçları

RL bileşenleri için `rl` ek paketleri gerekir:

```bash
.venv/Scripts/python -m pip install -e ".[rl]"
```

Navigasyon deneylerinin her biri `src/` içindeki kendi modülüyle çalışır; komutlar, karmalar ve süreler ilgili
raporun "yeniden üretim" bölümündedir. Örneğin (`src/` içinden):

```bash
python -m nav_ppo_final report      # nihai test kararını kayıtlardan yeniden hesaplar
python nav_v1_behaviour.py          # ajan davranışı dökümü (yalnız mevcut kayıtları okur)
```

Korumalı teyit ve test kümeleri yalnız kayıtlı karma ile eşleşirse ve bir kez açılır; ayrıntı
[nihai test raporunda](docs/2-navigasyon-v1/navigasyon-ppo-nihai-test.md).

## Testler

```bash
pytest
pytest -m "not slow"
ruff check src tests
```

Veri gerektiren testler, veri indirilmemişse atlanır.

## Kaynaklar ve lisanslar

Kod [MIT lisansı](LICENSE) altındadır. Bu lisans Vikipedi metinlerini ve uygulamayla gelen yazı tiplerini kapsamaz; onlar
kendi lisanslarındadır ([yazı tipleri](app/src/assets/fonts)).

`app/public/data` altındaki madde metinleri ve bilgi kutuları
[Türkçe Vikipedi'nin](https://tr.wikipedia.org) 1 Ekim 2026 dökümünden alındı ve Vikipedi yazarlarına aittir.
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.tr) lisansıyla paylaşılır; görseller ve tablolar çıkarıldı, bilgi
kutuları yeniden kuruldu. Uygulama her maddenin aslına bağlantı verir. Projenin Vikipedi ya da Wikimedia Vakfı ile
bağlantısı yoktur.

[Bilge ile geliştirilmiştir](https://bilge.gov.tr/license): ajanlar TÜBİTAK BİLGEM'in Bilge-embedding-1B modeliyle
hesaplanan puanları kullanır. Modelin kendisi depoda yoktur.

## Yapay zekâ desteği

- Assisted-by: [Claude Code](https://github.com/anthropics/claude-code)
- Assisted-by: [Codex](https://github.com/openai/codex)
