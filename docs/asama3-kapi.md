# Aşama 3 kapısı: Türkçe veri hattı

Geliştirme Planı (Bilgi Maliyetli) 3. aşama kapısı:

> Rastgele 20 maddenin linkleri canlı sayfayla elle doğrulanmış; başlık ve giriş açgözlü ajanları
> Türkçe grafta ölçülmüş.

| Kapı koşulu | Durum | Kanıt |
|---|---|---|
| Rastgele 20 maddenin linkleri canlı sayfayla elle doğrulanmış | **Açık:** otomatik karşılaştırma tamam (%99,8), elle onay bekliyor | 2. bölüm |
| Başlık ve giriş açgözlü ajanları Türkçe grafta ölçülmüş | Sağlandı | 4. bölüm |

Döküm: trwiki 2026-10-01 (SHA-1 doğrulanmış). Görüntülenme dönemi: Eylül 2026.

## 1. Alt graf

| Adım | Sonuç |
|---|---|
| Tam graf (ana ad alanı, yönlendirmeler çözülmüş) | 701.619 madde, 55,2 milyon link, 336.450 çözülen yönlendirme |
| Görüntülenme verisi | 1.392.353 sayfa; Wikimedia'nın Eylül 2026 en çok okunan 1.000 sayfa listesiyle 1.000/1.000 aynı |
| En çok okunan 30.000 madde (ana sayfa hariç) | En az 462 görüntülenme |
| En büyük güçlü bağlı bileşen | **29.178 madde, 1.660.743 link** (madde başına ortalama 56,9, medyan 36 çıkan link) |

**Görüntülenme verisi** (`src/data/pageviews.py`). Wikimedia'nın aylık "pageview complete" dosyası
bütün vikileri içerir (Eylül 2026: 6,3 GB). Satırlar viki koduna göre sıralı olduğu için tr.wikipedia
satırları bitişiktir. Dosyanın tamamı yerine yalnızca bu aralık indirildi:

1. bzip2 her bloğu 48 bitlik sabit bir işaretle (0x314159265359) başlatır. Dosyanın herhangi bir
   yerinden alınan bir parçada bu işaret bit düzeyinde aranır; parça işarete hizalanıp bağımsız bir
   akış gibi çözülür ve ilk tam satırın viki kodu okunur.
2. Bu okumayla tr.wikipedia aralığının başı ve sonu ikili aramayla bulunur (5,446–5,482 GB).
3. Yalnızca bu aralık (36 MB) indirilir; 2.685.937 satır okunur.

Verideki sayfa numarası istenen başlığın değil, sunulan sayfanındır. Bu yüzden bir maddenin
görüntülenmesi yönlendirmeleri üzerinden gelenleri de içerir. İlk denemede doğrulama sayfa numarasıyla
yapıldığı için 92/1.000 çıkmıştı; başlıkla yapılınca 1.000/1.000 oldu. Seçimde sayfa başına toplam
kullanılır.

**Ana sayfa hariç.** "Anasayfa" ana ad alanında durur ama içerik maddesi değildir; oyunda yapay bir
kestirme olurdu.

**Şablon kaynaklı sayfalar.** Bazı sayfalar şablonlardan link aldıkları için hem çok okunuyor hem çok
link alıyor. Oyun kuralı "sayfadaki tüm linkler" olduğu için alt grafta bırakıldılar. Çıkan linkleri
az olduğundan kestirme yaratmazlar; geri dönüş olmayan oyunda daha çok tuzak işlevi görürler.

| Madde | Gelen link | Çıkan link | Tür |
|---|---|---|---|
| Otorite kontrolü | 14.378 | 4 | Şablondan link alır |
| Wayback Machine | 13.105 | 7 | Şablondan link alır |
| ISBN | 5.030 | 12 | Şablondan link alır |
| IMDb | 4.400 | 23 | Şablondan link alır |
| Türkiye | 14.065 | 1.081 | İçerik merkezi |
| İstanbul | 6.411 | 760 | İçerik merkezi |

## 2. Canlı sayfayla karşılaştırma (20 rastgele madde)

`python -m data.trwiki_samples` alt graftan 20 rastgele madde seçer (tohum 2026) ve her birinin tam
graftaki bütün linklerini `data/interim/trwiki/20261001/samples/` altına yazar. `python -m
data.compare_live` aynı karşılaştırmayı Wikimedia API'siyle otomatik yapar (yönlendirmeler çözülmüş,
kırmızı linkler hariç).

- 20 maddenin 14'ü birebir aynı. Dökümde 2.404, canlıda 2.406 link var; 2.400'ü ortak (%99,8).
- Farkların hepsi dökümden sonraki değişikliklerden:
  - Taşıma kayıtlarıyla doğrulanan üç taşıma: Lüzinyanlı Guy → Guy de Lusignan (7 Ekim), Türkiye'de
    LGBT hakları → Türkiye'de LGBTİ+ hakları (16 Ekim), Alphabet (şirket) → Alphabet (4 Ekim).
  - Dizi (televizyon): 2 Ekim'de başka bir maddeye yönlendirmeye çevrilmiş.
  - A Spor: sayfanın kendine verdiği link (bilerek atılır).
  - Hazal Subaşı: dökümden sonra eklenmiş bir link.

**Açık iş:** plan bu kontrolün elle yapılmasını ister. Dosyalardaki linklerin canlı sayfalara bakılarak
onaylanması bekleniyor. Bu farklar 6. aşamadaki canlı mod için de önemlidir: canlı sayfalar dökümden
farklı olabilir.

## 3. Metin özellikleri

- **Giriş bölümü** (`src/data/wikitext.py`, sıfırdan): ilk bölüm başlığından önceki vikimetin. İç içe
  şablonlar, tablolar, dipnotlar, yorumlar, dosya ve kategori linkleri atılır; iç linkler görünen
  metne, dış linkler etiketlerine çevrilir. 29.178 maddenin 29.152'sinde boş olmayan giriş var (medyan
  65 sözcük; %5–%95 aralığı 12–341). Boş kalan 26 madde, girişi yalnızca tablodan oluşan liste
  sayfalarıdır.
- **TF-IDF** (sıfırdan): 199.556 terimlik sözlük ve IDF girişlerden öğrenilir, başlıklar aynı uzaya
  taşınır. İki Türkçe kural uygulanır: I/İ harflerinin küçüğü ı/i'dir ve şapkalı harfler
  düzleştirilir. Sözcükleri girişlerde geçmediği için vektörü boş kalan başlık sayısı 43 (ör.
  "Ahilleus"; girişlerde "Akhilleus" yazılıyor).
- **Gömmeler** (`src/data/embeddings.py`, hazır ve ince ayarsız modeller): birim uzunlukta saklanır,
  böylece kosinüs benzerliği iç çarpımdır.

| Model | Boyut | Token sınırı | Başlık | Giriş |
|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 (çok dilli) | 384 | 128 | 50 sn | 414 sn |
| emrecan/bert-base-turkish-cased-mean-nli-stsb-tr (BERTurk tabanlı) | 768 | 75 | 128 sn | 860 sn |

Modeller kendi token sınırlarıyla olduğu gibi kullanıldı; BERTurk tabanlı model uzun girişlerin ilk ~50
sözcüğünü görür. İşlemcide hesaplama toplam ~24 dakika sürdü.

## 4. Başlık ve giriş açgözlü ajanları Türkçe grafta

En büyük güçlü bağlı bileşenden 10.000 rastgele çift (tohum 0), bilgi maliyetli kurallar (10 aday,
geri dönüş yok, 100 tıklama sınırı). En kısa yol ortalaması 3,43 (BFS). Başarı her ajanın kendi
oyunlarında; tıklama farkı ve c\* iki ajanın da kazandığı ortak oyunlarda (eşleştirilmiş).

| Metin temsili | Başarı başlık / giriş | Yalnız başlık / yalnız giriş kazandı | Medyan ek yük başlık / giriş | Ortak oyunlarda tıklama | Göz atma | c\* |
|---|---|---|---|---|---|---|
| TF-IDF | %69,4 / %77,3 | 232 / 1.019 | 2,67 / 2,33 | 16,18 → 12,95 (3,23 ± 0,45) | 118,2 | 0,027 |
| Çok dilli | %66,3 / %71,3 | 502 / 1.005 | 3,33 / 3,25 | 18,69 → 16,68 (2,02 ± 0,54) | 154,5 | 0,013 |
| BERTurk | %70,2 / %75,9 | 426 / 992 | 4,00 / 3,67 | 21,13 → 17,45 (3,68 ± 0,54) | 161,9 | 0,023 |

Rastgele ajanın başarısı aynı çiftlerde %47,1–53,5; BFS %100.

**Yorum.**

- Üç temsilde de giriş metni başlıktan fazla bilgi taşıyor: başarı 5–8 puan artıyor, ortak oyunlarda
  tıklama azalıyor. Wikispeedia'daki ilk sinyal Türkçe grafta da geçerli.
- Her şeye göz atmak ancak c\* ≈ 0,013–0,027'nin altında kendini amorti ediyor. Wikispeedia'da bu sınır
  0,056 idi. Planın ilk c değerlerinin (0,05 / 0,2 / 0,5) hepsinde hiç göz atmamak daha ucuz; bu, 4.
  aşamadaki karar noktasının ilk işaretiydi. Onaylı c aralığı (0,005–0,03) bu sınırları kapsar.
- **AS3 için ilk sinyal:** Türkçe gezinmede sıfırdan TF-IDF, hazır çok dilli modelden belirgin şekilde
  iyi. BERTurk tabanlı model başlıkta en iyi başarıyı veriyor ama daha uzun yollar izliyor. 4.
  aşamadaki mesafe modellerinde de en büyük metin katkısı TF-IDF giriş benzerliğinden geldi (%26;
  [asama4-kapi.md](asama4-kapi.md), 2. bölüm). Kesin karşılaştırma 7. aşamada yapılacak.

## 5. Testler

```bash
pytest tests/test_trwiki_pipeline.py tests/test_tfidf.py
```

**`tests/test_trwiki_pipeline.py`**, 10 test. Gerçek verinin biçimini taklit eden küçük örneklerle;
veri gerektirmez.

| Test | Doğruladığı |
|---|---|
| `test_lead_section_stops_at_first_heading` | Giriş bölümü ilk bölüm başlığında bitiyor. |
| `test_intro_text_is_clean_prose` | Gerçekçi bir vikimetinden (iç içe şablonlu bilgi kutusu, dipnotlar, HTML yorumu, dosya linki, tablo, dış link, kategori) yalnızca düzyazı kalıyor; iç linkler görünen metne çevriliyor. |
| `test_template_leftovers_are_cleaned` | Silinen şablonlardan kalan boş parantez ve noktalamadan önceki boşluk temizleniyor. |
| `test_intro_falls_back_to_first_section` | Madde doğrudan bir başlıkla başlıyorsa ilk bölüm giriş sayılıyor. |
| `test_unclosed_link_is_kept` | Kapanmayan link metni bozmuyor. |
| `test_decode_from_the_middle_of_a_bz2_file` | Çok bloklu bir bzip2 dosyasının üç farklı yerinden alınan parça çözülüyor ve satırlar dosyadaki sırayla çıkıyor. |
| `test_block_offsets_find_every_block` | Blok işaretleri bit düzeyinde bulunuyor; ilki başlıktan hemen sonra (32. bit). |
| `test_wiki_lines_keep_only_the_wiki` | Aralıktan yalnızca istenen vikinin satırları alınıyor; önceki ve sonraki vikilerin satırları sayılıyor; sayfa numarası olmayan ("null") satırlar korunuyor. |
| `test_article_views_moves_redirects_and_drops_other_pages` | Yönlendirme görüntülenmeleri hedef maddeye ekleniyor, madde olmayan sayfalar atılıyor. |
| `test_select_subgraph_takes_top_views_then_largest_scc` | Ana sayfa hariç en çok okunan maddeler seçiliyor, ardından en büyük güçlü bağlı bileşen alınıyor; düğüm sırası, başlıklar ve görüntülenmeler hizalı. |

**`tests/test_tfidf.py`**, 3. aşamaya ait 4 test (dosyanın geri kalanı 2. aşamadadır).

| Test | Doğruladığı |
|---|---|
| `test_tokenize_turkish_dotted_and_dotless_i` | Türkçe kuralla "IĞDIR" → "ığdır", "İstanbul" → "istanbul"; kural kapalıyken standart küçük harf. |
| `test_tokenize_turkish_folds_circumflex` | Şapkalı harfler düzleştiriliyor ("Melâmîlik" → "melamilik"), "ğ" korunuyor. |
| `test_save_and_load_roundtrip` | TF-IDF modeli ve matrisi diske yazılıp okununca sözlük, Türkçe ayarı ve benzerlikler korunuyor. |
| `test_embedding_information_uses_cosine_to_target_intro` | Gömme temsilinde başlık ve giriş puanları, adayın vektörünün hedefin giriş vektörüyle iç çarpımı. |

**Testlerin kapsamadıkları:**

- Görüntülenme verisinin Wikimedia listesiyle doğrulanması birim testi değil; `python -m data.pageviews`
  her çalıştığında yapılan bir kontroldür (1.000/1.000).
- Gömme modellerinin çalıştırılması model indirmeyi gerektirdiği için testte yok; testler gömmelerin
  nasıl kullanıldığını doğrular.
- Gerçek dökümden tam grafın kurulması testte küçük sahte dökümle yapılır (1. aşama,
  `test_feasibility_builds_the_expected_graph`; aynı okuma fonksiyonlarını kullanır).
- Canlı karşılaştırma ağa bağlıdır ve elle çalıştırılır.

## 6. Yeniden üretmek için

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
