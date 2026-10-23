# Aşama 3 kapısı: Türkçe veri hattı

Geliştirme Planı (Bilgi Maliyetli) 3. aşama kapısı:

> Rastgele 20 maddenin linkleri canlı sayfayla elle doğrulanmış; başlık ve giriş açgözlü ajanları
> Türkçe grafta ölçülmüş.

Döküm: trwiki 2026-10-01 (SHA-1 doğrulanmış). Görüntülenme dönemi: Eylül 2026.

## 1. Alt graf

| adım | sonuç |
|---|---|
| Tam graf (ana ad alanı, yönlendirmeler çözülmüş) | 701.619 madde, 55,2 milyon link, 336.450 yönlendirme |
| Görüntülenme verisi | 1.392.353 sayfa; Wikimedia'nın Eylül 2026 en çok okunan 1000 sayfa listesiyle 1000/1000 birebir aynı |
| En çok okunan 30.000 madde (ana sayfa hariç) | en az 462 görüntülenme |
| En büyük güçlü bağlı bileşen (alt graf) | **29.178 madde, 1.660.743 link** (madde başına ortalama 56,9, medyan 36) |

- **Görüntülenme verisi** (`src/data/pageviews.py`): Wikimedia'nın aylık "pageview complete"
  dosyası bütün vikileri içerir (6,3 GB). Satırlar viki koduna göre sıralı olduğu için tr.wikipedia
  satırları bitişiktir. bzip2 bloklarının 48 bitlik başlangıç işareti bit düzeyinde aranarak dosyanın
  ortasından okunabilir. Bununla Türkçe aralık ikili aramayla bulunur ve yalnızca 36 MB indirilir.
  Verideki sayfa numarası sunulan sayfanındır; bu yüzden bir maddenin görüntülenmesi, yönlendirmeleri
  üzerinden gelenleri de içerir.
- **Ana sayfa hariç:** "Anasayfa" ana ad alanında durur ama içerik maddesi değildir.
- **Şablon sayfaları:** Otorite kontrolü (14.378 gelen link), Wayback Machine (13.105), ISBN (5.030)
  ve IMDb (4.400), şablonlardan link aldıkları için hem çok okunuyor hem çok link alıyor. Oyun kuralı
  "sayfadaki tüm linkler" olduğu için alt grafta bırakıldılar. Çıkan linkleri çok az olduğu için
  (4, 7, 12, 23) kestirme yaratmazlar; geri dönüş olmayan oyunda daha çok tuzak işlevi görürler.
  Gerçek merkezler içerik maddeleridir: Türkiye (1.081 çıkan link), İstanbul (760).

## 2. Canlı sayfayla karşılaştırma (20 rastgele madde)

`python -m data.trwiki_samples` alt graftan 20 rastgele madde seçip (tohum 2026) tam graftaki bütün
linklerini `data/interim/trwiki/20261001/samples/` altına yazar. `python -m data.compare_live` aynı
karşılaştırmayı Wikimedia API'siyle otomatik yapar (yönlendirmeler çözülmüş, kırmızı linkler hariç).

- 20 maddenin 14'ü birebir aynı. Dökümde 2.404, canlıda 2.406 link var; 2.400'ü ortak (%99,8).
- Farkların hepsi dökümden sonraki değişikliklerden:
  - Taşıma kayıtlarıyla doğrulanan üç taşıma: Lüzinyanlı Guy → Guy de Lusignan (7 Ekim),
    Türkiye'de LGBT hakları → Türkiye'de LGBTİ+ hakları (16 Ekim), Alphabet (şirket) → Alphabet
    (4 Ekim).
  - Dizi (televizyon): 2 Ekim'de başka maddeye yönlendirmeye çevrilmiş.
  - A Spor: sayfanın kendine verdiği link (bilerek atılıyor).
  - Hazal Subaşı: dökümden sonra eklenmiş bir link.
- Plan bu kontrolün **elle** yapılmasını ister. Otomatik karşılaştırma tamam; dosyalardaki
  linklerin canlı sayfalara bakılarak elle onaylanması bekleniyor.

## 3. Metin özellikleri

- **Giriş bölümü** (`src/data/wikitext.py`, sıfırdan): ilk bölüm başlığından önceki vikimetin.
  Şablonlar (iç içe), tablolar, dipnotlar, yorumlar, dosya ve kategori linkleri atılır; linkler görünen
  metne çevrilir. 29.178 maddenin 29.152'sinde boş olmayan giriş var (medyan 65 sözcük; %5–%95:
  12–341). Boş kalan 26 madde, girişi yalnızca tablo olan liste sayfalarıdır.
- **TF-IDF** (sıfırdan): sözlük ve IDF girişlerden öğrenilir (199.556 terim); başlıklar aynı uzaya
  taşınır. Türkçe kurallar: I/İ → ı/i ve şapkalı harflerin düzleştirilmesi. Başlığındaki sözcükler
  girişlerde geçmediği için vektörü boş kalan başlık 43 (ör. "Ahilleus" girişte "Akhilleus").
- **Gömmeler** (hazır, ince ayarsız): paraphrase-multilingual-MiniLM-L12-v2 (384 boyut, en fazla 128
  token) ve bert-base-turkish-cased-mean-nli-stsb-tr (768 boyut, en fazla 75 token). Modeller kendi
  token sınırlarıyla olduğu gibi kullanıldı; BERTurk modeli uzun girişlerin ilk ~50 sözcüğünü görür.
  İşlemcide hesaplama toplam ~24 dakika sürdü.

## 4. Başlık ve giriş açgözlü ajanları Türkçe grafta

En büyük güçlü bağlı bileşenden 10.000 rastgele çift (tohum 0), bilgi maliyetli kurallar (10 aday,
geri dönüş yok, 100 tıklama sınırı). En kısa yol ortalaması 3,43 (BFS). Başarı her ajanın kendi
oyunlarında; tıklama farkı ve c\* iki ajanın da kazandığı ortak oyunlarda (eşleştirilmiş).

| metin temsili | başlık açgözlüsü başarı | giriş açgözlüsü başarı | medyan ek yük başlık / giriş | ortak oyunlarda tıklama farkı | ortak oyunlarda göz atma | c\* |
|---|---|---|---|---|---|---|
| TF-IDF | %69,4 | %77,3 | 2,67 / 2,33 | 3,23 ± 0,45 (16,18 → 12,95) | 118,2 | 0,027 |
| çok dilli | %66,3 | %71,3 | 3,33 / 3,25 | 2,02 ± 0,54 (18,69 → 16,68) | 154,5 | 0,013 |
| BERTurk | %70,2 | %75,9 | 4,00 / 3,67 | 3,68 ± 0,54 (21,13 → 17,45) | 161,9 | 0,023 |

Rastgele ajanın başarısı aynı çiftlerde %47–54 arasında; BFS %100.

**Yorum.**

- Üç temsilde de giriş metni başlıktan fazla bilgi taşıyor: başarı 5–8 puan artıyor, ortak oyunlarda
  tıklama azalıyor. Yani göz atmanın değeri Türkçe grafta da var (Wikispeedia'daki ilk sinyalle aynı
  yönde).
- Her şeye göz atmak ancak c\* ≈ 0,013–0,027'nin altında kendini amorti ediyor; planın denediği
  c = 0,05 / 0,2 / 0,5'in hepsinde hiç göz atmamak daha ucuz. Bilginin değeri var ama seçerek göz
  atmak gerekiyor: 4. aşamadaki eşik kuralının ve 5. aşamadaki RL ajanının çözmesi gereken takas bu.
- AS3 için ilk sinyal: Türkçe gezinmede sıfırdan TF-IDF, hazır çok dilli modelden belirgin şekilde
  iyi; BERTurk tabanlı model başlıkta en iyi başarıyı veriyor ama daha uzun yollar izliyor.
  Kesin karşılaştırma 4. aşamadaki mesafe modelleri ve 7. aşamada yapılacak.

## 5. Yeniden üretmek için

```bash
python -m data.pageviews
python -m data.trwiki_graph
python -m data.trwiki_texts
python -m data.embeddings
python -m data.trwiki_samples
python -m data.compare_live data/interim/trwiki/20261001/samples
wikirace eval --graph trwiki --pairs 10000 --text tfidf
wikirace eval --graph trwiki --pairs 10000 --text multilingual --agents random,title-greedy,intro-greedy
wikirace eval --graph trwiki --pairs 10000 --text berturk --agents random,title-greedy,intro-greedy
```
