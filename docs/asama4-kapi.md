# Aşama 4 kapısı: Mesafe modelleri ve karar noktası

Geliştirme Planı (Bilgi Maliyetli) 4. aşama kapısı:

> Recall@10 test hedeflerinde ölçülmüş; giriş modelinin başlık modeline göre hata farkı raporlanmış;
> üç sabit kurallı ajan her c için karşılaştırma tablosunda.

| Kapı koşulu | Durum | Kanıt |
|---|---|---|
| Recall@10 test hedeflerinde ölçülmüş | Sağlandı: %83,9 | 2. bölüm |
| Giriş modelinin başlık modeline göre hata farkı raporlanmış | Sağlandı: 0,013 (%2,3) | 2. bölüm |
| Üç sabit kurallı ajan her c için karşılaştırma tablosunda | Sağlandı | 3. ve 6. bölüm |
| Karar noktası | **Karar verildi** (danışman onaylı, 23 Ekim 2026): c = 0,005 / 0,01 / 0,02 / 0,03 | 4–6. bölüm |

Kapı aynı zamanda planın **karar noktasıdır**:

> Giriş modeli başlık modelinden belirgin şekilde iyi değilse göz atmanın değeri yoktur ve RL
> öğrenecek bir takas bulamaz. Bu durumda proje, 14 Ekim planındaki tıklama odaklı tanıma döner ve
> bu bulgu raporda bir sonuç olarak yer alır.

Graf: Türkçe alt graf (29.178 madde).

## 1. Kurulum

**Hedefe göre bölme** (`src/splits.py`, tohum 0). En büyük güçlü bağlı bileşenin hedefleri %70 / %15 /
%15 ayrıldı: 20.425 eğitim, 4.376 doğrulama, 4.377 test hedefi. Test hedefleri eğitimde hiç görülmez,
böylece modeller belirli hedefleri ezberleyerek iyi görünemez. Başlangıç sayfaları ve yol üzerindeki
sayfalar her bölümde görülebilir; yalnızca hedef yenidir.

**Örnekler** (`src/distance.py`). Her bölümde hedefi o bölümden seçilen çiftlerde bilgi maliyetli
kurallarla oyunlar oynanır. Ajan başlık benzerliğiyle ilerler ve %30 olasılıkla 10 aday arasından
rastgele birini seçer; böylece hem iyi hem kötü yollardaki durumlar görülür. Her karar durumundaki her
aday bir satırdır; etiket adaydan hedefe BFS uzaklığıdır. BFS uzaklıkları yalnızca etikettir, ajanın
gözlemine girmez.

| Bölüm | Çift | Karar durumu | Satır (aday) | Not |
|---|---|---|---|---|
| Eğitim | 4.000 | 74.561 | 5.566.452 | Sayfa başına en fazla 100 aday |
| Doğrulama | 1.000 | 18.392 | 3.061.206 | |
| Test | 2.000 | 37.912 | 6.223.716 | Adaylar kırpılmadı |

**Özellikler** (`src/features.py`). Plandaki gibi her metin temsili (TF-IDF, çok dilli, BERTurk) için
ayrı ayrı:

- aday–hedef benzerliği: başlık modelinde adayın başlığı, giriş modelinde ayrıca adayın girişi;
- sayfa–hedef benzerliği;

ve temsilden bağımsız olarak aday derecesi (log) ve adım sayısı. Başlık modeli yalnızca bedava bilgiyi,
giriş modeli ayrıca göz atınca açılan giriş benzerliklerini kullanır. İki model de aynı şeyi tahmin
eder: adaya tıklanırsa hedefe kalan en kısa yol. Bu yüzden tahminleri doğrudan karşılaştırılabilir.

**Modeller.** LightGBM regresyonu; doğrulama hatası iyileşmeyi bırakınca eğitim durur. Başlık modeli
130, giriş modeli 165 ağaçla durdu.

**Eşik kuralı** (`src/agents.py`). Öneri belgesindeki "ilk iki adayın puan farkı küçükse göz atan" kuralı:

- En iyi iki aday arasındaki tahmini uzaklık farkı τ'dan küçükse, en iyiye τ'dan yakın bütün adaylara
  göz atılır.
- Göz atılanlar arasında giriş modelinin, diğerlerinde başlık modelinin tahmini kullanılır.
- τ = 0 hiç göz atmayan, τ = ∞ hep göz atan ajana denktir.
- τ, 11 değer (0; 0,05; 0,1; 0,2; 0,3; 0,5; 0,75; 1; 1,5; 2; ∞) arasından her c için doğrulama
  çiftlerinde **cezalı maliyeti** en aza indirecek şekilde seçilir. Cezalı maliyette bütün oyunlar
  sayılır ve kazanılamayan oyun 100 tıklama sayılır.
- Her τ için ajanın davranışı c'den bağımsızdır, maliyet c ile doğrusal değişir. Bu yüzden her τ bir
  kez oynanır; herhangi bir c'nin en iyi τ'su aynı sonuçlardan, yeniden eğitim olmadan hesaplanır.

Eğitim, ölçüm ve eşik ayarı işlemcide yaklaşık 28 dakika sürer; eşik ayarı (11 τ × 1.000 doğrulama
oyunu) bunun ~19 dakikasıdır.

## 2. Model ölçümleri (test hedefleri, 37.218 karar durumu)

| | Başlık modeli | Giriş modeli |
|---|---|---|
| Mesafe tahmin hatası (MAE) | 0,579 | 0,565 |
| RMSE | 0,722 | 0,707 |
| En iyi aday iyi link (hedefe uzaklığı azaltan) | %54,2 | %54,4 (başlık modelinin 10 adayı içinde) |
| **Recall@10** (en iyi 10 aday en az bir iyi link içeriyor) | **%83,9** | — |
| Recall@10, yalnızca TF-IDF başlık benzerliğiyle sıralama | %66,2 | — |

**Giriş modelinin başlık modeline göre hata farkı:** 0,013, yani %2,3. Hedeflere göre küme
önyüklemesiyle %95 güven aralığı 0,012–0,016. Fark istatistiksel olarak anlamlı ama küçük.

**Özelliklerin katkısı** (kazanç payı):

- Başlık modeli: aday derecesi %38; sayfa–hedef benzerlikleri %42 (TF-IDF %17, BERTurk %15, çok dilli
  %10); adım %8; başlık benzerlikleri %10.
- Giriş modeli: aday derecesi %28; TF-IDF giriş benzerliği %26; çok dilli giriş benzerliği %15; BERTurk
  giriş benzerliği %5.

**Ek kontrol.** 300 test çiftindeki 5.708 durumda, başlık modelinin 10 adayı içinde en iyi seçilen
adayın iyi link olma oranı:

| Seçim yöntemi | İyi link |
|---|---|
| Başlık modeli | %51,8 |
| Giriş modeli | %51,8 |
| Ham TF-IDF giriş benzerliği | %39,4 |
| Ham çok dilli giriş benzerliği | %41,1 |
| Ham BERTurk giriş benzerliği | %35,8 |
| (10 aday içinde en az bir iyi link var) | %83,4 |

2. ve 3. aşamada giriş metni ham başlık benzerliğine karşı belirgin bir avantaj sağlıyordu. Bedava
bilgiyi (aday derecesi, sayfa–hedef benzerliği) kullanan başlık modeli bu avantajı büyük ölçüde
kapatıyor.

## 3. Üç sabit kurallı ajan, planın c değerleriyle (test hedefli 2.000 çift)

Doğrulama setinde seçilen eşik c = 0,05, 0,2 ve 0,5'in üçünde de τ = 0, yani hiç göz atmamak en ucuzu.

| Ajan | Başarı | Tıklama | Göz atma | c = 0,05 | c = 0,2 | c = 0,5 | Medyan ek yük |
|---|---|---|---|---|---|---|---|
| random | %61,7 | 20,46 | 0 | 20,46 | 20,46 | 20,46 | 4,00 |
| Hiç göz atmayan (başlık modeli) | %75,6 | 14,24 | 0 | **14,24** | **14,24** | **14,24** | 1,67 |
| Hep göz atan (giriş modeli) | %80,2 | 13,08 | 120,4 | 19,10 | 37,17 | 73,30 | 1,50 |
| Eşik kuralı (τ = 0) | %75,6 | 14,24 | 0 | 14,24 | 14,24 | 14,24 | 1,67 |
| bfs (tıklama alt sınırı) | %100 | 3,42 | 0 | 3,42 | 3,42 | 3,42 | 1,00 |

Maliyet = tıklama + c × göz atma; kazanılan oyunların ortalaması.

Eşleştirilmiş karşılaştırmada (ikisinin de kazandığı 1.471 oyun):

- Giriş modeli tıklamayı 13,18'den 10,36'ya düşürüyor: −2,82 ± 0,81, yani %21.
- Bunun için oyun başına 93 göz atma yapılıyor; hep göz atmanın kendini amorti ettiği maliyet
  c\* = 0,030.
- Başarıda giriş modelinin kazanıp başlık modelinin kaybettiği 132 oyun var, tersi 41.

## 4. Karar noktası: bulgular

- **Model düzeyinde** giriş modeli istatistiksel olarak daha iyi, ama fark küçük (MAE'de %2,3). Karar
  kalitesi, yani en iyi adayın iyi link olma oranı, iki modelde aynı.
- **Oyun düzeyinde** her şeye göz atmak başarıyı 4,6 puan artırıyor ve ortak oyunlarda tıklamayı %21
  azaltıyor. Ama bu kazanç ancak c ≲ 0,03'te göz atma bedelini karşılıyor.
- **Planın c değerlerinde** (0,05 / 0,2 / 0,5) ayarlanan eşik kuralı hiçbirinde göz atmayı seçmiyor.
  Sabit kurallarla kârlı bir seçici göz atma bulunamadı.

Bulgular planın "giriş modeli başlık modelinden belirgin şekilde iyi değil" durumuna karşılık geliyordu:
göz atmanın bir değeri var, ama planın denediği maliyetlerde bedelini ödemiyor.

## 5. Seçenekler

1. **Planın öngördüğü yol:** 14 Ekim planındaki tıklama odaklı tanıma dönmek ve bulguyu raporda sonuç
   olarak vermek. Mevcut çekirdeğin büyük kısmı yeniden kullanılırdı: graf, bölmeler, başlık mesafe
   modeli, oyun motoru.
2. **Bilgi maliyetli tanımı daha düşük c'lerle sürdürmek:** takasın var olduğu aralıkta, örneğin c =
   0,005 / 0,01 / 0,02 / 0,03. AS2 (c'ye göre strateji değişimi) bu aralıkta anlamlı kalır. Planın c
   değerlerini değiştirdiği için danışman onayı gerekir.
3. **Planın c değerleriyle RL aşamasına geçmek:** RL kapısı "en az bir c'de eşik kuralından düşük toplam
   maliyet" ister. Eşik kuralı burada hiç göz atmadığı için RL'in kazancı göz atmadan değil tıklama
   seçiminden gelirdi. Bu, karar noktası kuralıyla çelişir.

## 6. Karar (danışman onaylı, 23 Ekim 2026)

**Seçenek 2 seçildi:** bilgi maliyetli tanım korunuyor ve göz atma maliyetleri takasın var olduğu
aralığa çekiliyor: **c = 0,005 / 0,01 / 0,02 / 0,03.** Bu değerler planın 0,05 / 0,2 / 0,5 değerlerinin
yerini alır; RL ajanı (5. aşama) her c için ayrı eğitilir ve AS2'deki c taraması bu değerlerle yapılır.
24 Ekim plan güncellemesi bu kararı destekleyen bir gerçek dünya karşılığı getirdi: göz atma, tam sayfa
isteğinin küçük bir kesri olan özet isteğine karşılık gelir.

**Değerlerin gerekçesi**, eşik kuralının doğrulama oyunlarındaki davranışıdır:

| c | En iyi τ | Davranış | Hiç göz atmayana göre kazanç (doğrulama, tıklama) |
|---|---|---|---|
| ≤ 0,015 | 0,5 | Bolca göz atar | 2,4–5,1 |
| 0,02 | 0,2 | Seçerek göz atar | 1,1 |
| 0,025 | 0,05 | Çok seyrek göz atar | 0,1 |
| ≥ 0,03 | 0 | Hiç göz atmaz | — |

Seçilen dört değer, stratejinin bolca göz atmaktan hiç göz atmamaya geçtiği aralığın tamamını kapsar.
c = 0,03, sabit kuralın artık göz atmadığı sınırdır.

### Yeni c değerleriyle üç sabit kurallı ajan (test hedefli 2.000 çift)

Seçilen eşikler: c = 0,005 ve 0,01'de τ = 0,5; c = 0,02'de τ = 0,2; c = 0,03'te τ = 0.

| Ajan | Başarı | Tıklama | Göz atma |
|---|---|---|---|
| Hiç göz atmayan | %75,6 | 14,24 | 0 |
| Hep göz atan | %80,2 | 13,08 | 120,4 |
| Eşik kuralı, c = 0,005 ve 0,01 (τ = 0,5) | %80,0 | 12,86 | 112,7 |
| Eşik kuralı, c = 0,02 (τ = 0,2) | %79,9 | 13,29 | 87,4 |
| Eşik kuralı, c = 0,03 (τ = 0) | %75,6 | 14,24 | 0 |

Tıklama ve göz atma kazanılan oyunların ortalamasıdır. Başarı oranları farklı olduğundan karşılaştırma
**cezalı maliyetle** yapılır:

| Ajan | c = 0,005 | c = 0,01 | c = 0,02 | c = 0,03 |
|---|---|---|---|---|
| random | 50,93 | 50,93 | 50,93 | 50,93 |
| Hiç göz atmayan | 35,16 | 35,16 | 35,16 | 35,16 |
| Hep göz atan | 31,81 | 33,28 | 36,23 | 39,18 |
| Eşik kuralı (o c için ayarlanmış) | **31,73** | **33,17** | 35,50 | 35,16 |
| bfs | 3,42 | 3,42 | 3,42 | 3,42 |

Hep göz atan ajanın cezalı maliyeti 30,33 + 295,0 · c doğrusudur (kaybedilen oyunlardaki göz atmalar
dahil); hiç göz atmayan ajanın maliyetine c ≈ 0,016'da ulaşır.

Aynı çiftlerde eşik kuralı ile hiç göz atmayan ajan arasındaki cezalı maliyet farkı (%95 güven aralığı):

| c | Fark (tıklama) | Yorum |
|---|---|---|
| 0,005 | −3,43 ± 0,99 | Kazanç |
| 0,01 | −1,99 ± 1,02 | Kazanç |
| 0,02 | +0,34 ± 1,00 | Fark yok; doğrulamadaki küçük kazanç teste taşınmadı |
| 0,03 | 0 | Kural göz atmıyor |

**Sonuç.** Göz atmanın değeri bu aralıkta ölçülebilir ve c'ye göre değişiyor: küçük c'de seçici göz
atma toplam maliyeti düşürüyor, c = 0,02–0,03'te sabit kural kârlı bir strateji bulamıyor. 5. aşamada
RL ajanının eşik kuralını geçip geçemeyeceği (kapı: en az bir c'de daha düşük toplam maliyet) en çok
bu aralıkta anlam taşır. Referans değerler yukarıdaki cezalı maliyet tablosundadır.

## 7. RL öncesi pay ölçümü: kâhin ajan (23 Kasım 2026)

Plana sonradan eklenen bir analiz; yeni eğitim gerektirmez. Soru şu: RL ajanının eşik kuralını geçmesi
için ne kadar pay var? Bunu ölçmek için **kâhin** ajan kullanıldı (`OracleAgent`, `src/agents.py`):

- Her durumda, hep göz atan ajanın tıklayacağı adaya tıklar. Bunun için giriş modelinin puanlarını
  bedavaya okur.
- Bu aday başlık sıralamasının ilk adayıysa göz atma ödemez. Değilse yalnızca o aday için tek bir göz
  atma öder.

Kâhin gerçekte oynanamaz, çünkü hangi sayfada göz atmanın kararı değiştireceğini göz atmadan biliyor.
Sonucu, hep göz atan ajanın tıklamalarını yapan her stratejinin ulaşabileceği **en düşük maliyettir**.
Farklı tıklamalar öğrenen bir RL ajanını sınırlamaz.

Test hedefli 2.000 çift, 6. bölümle aynı çiftler. Kâhin, hep göz atan ajanla 2.000 oyunun hepsinde aynı
tıklamaları yaptı ve aynı sonucu aldı; 6. bölümün sayıları da birebir yeniden çıktı.

| Ajan | c = 0,005 | c = 0,01 | c = 0,02 | c = 0,03 | Başarı | Göz atma / oyun |
|---|---|---|---|---|---|---|
| Hiç göz atmayan | 35,16 | 35,16 | 35,16 | 35,16 | %75,6 | 0 |
| Hep göz atan | 31,81 | 33,28 | 36,23 | 39,18 | %80,2 | 295,0 |
| Eşik kuralı (o c için ayarlanmış) | 31,73 | 33,17 | 35,50 | 35,16 | %80,0 / %79,9 / %75,6 | 288,4 / 238,8 / 0 |
| **Kâhin** | **30,45** | **30,57** | **30,81** | **31,04** | %80,2 | 23,7 |

Değerler cezalı maliyettir. Göz atma sayıları bütün oyunların ortalamasıdır (kaybedilen oyunlar dahil).
Eşik kuralının başarı ve göz atması sırasıyla c = 0,005 ve 0,01 (aynı τ), 0,02 ve 0,03 içindir.

Aynı çiftlerde kâhin ile eşik kuralı arasındaki cezalı maliyet farkı (%95 güven aralığı):

| c | Kâhin − eşik kuralı | Farkın kaynağı |
|---|---|---|
| 0,005 | −1,28 ± 0,19 | Neredeyse tamamı gereksiz göz atmaların bedeli (−1,32); tıklamalar zaten aynı |
| 0,01 | −2,61 ± 0,23 | Neredeyse tamamı gereksiz göz atmaların bedeli (−2,65) |
| 0,02 | −4,69 ± 0,71 | Göz atma bedeli (−4,30) ve daha az tıklama (−0,41) |
| 0,03 | −4,12 ± 0,99 | Eşik kuralı göz atmıyor; fark daha az tıklama (−2,07), daha yüksek başarı (−2,76) ve göz atma bedelinden (+0,71) |

**Bulgular.**

- **Göz atmanın değeri birkaç karara sıkışmış.** Hep göz atan ajanın hiç göz atmayana göre kazancı
  yaklaşık 4,8 cezalı tıklama: 2,07'si ortak kazanılan oyunlarda daha az tıklamadan, 2,76'sı daha fazla
  oyun kazanmaktan. Kâhin bu kazancın neredeyse tamamını, hep göz atan ajanın göz atmalarının %8'iyle
  alıyor. Geri kalan göz atmalar kararı değiştirmiyor.
- **RL için pay var.** Pay c = 0,005'te küçük ama anlamlı (1,28), c = 0,02 ve 0,03'te büyük (4–4,7).
  Eşik kuralı bu aralıkta ya fazla göz atıyor ya da hiç göz atmayıp kazancın tamamını kaçırıyor.
- **Asıl soru öğrenilebilirlik.** Gerçek bir ajan, göz atmanın kararı değiştireceği sayfaları bedava
  bilgiden (başlık puanları, adaylar arası farklar, adım sayısı) tahmin etmek zorunda. Eşik kuralı
  yalnızca en iyi iki aday arasındaki farka bakıyor; kâhine ne kadar yaklaşılabileceği bu tahminin
  kalitesine bağlı.
- **Sınırlar.** Ölçüm rastgele çiftlerde yapıldı; 5. aşama kapısı kısa yollu oyunları ister. Kâhin
  yalnızca göz atma zamanlamasının değerini ölçer, tıklama seçiminden gelebilecek kazancı ölçmez.

## 8. Testler

```bash
pytest tests/test_distance_models.py
```

**`tests/test_distance_models.py`**, 11 test. Rastgele graflarda ve elle kurulan durumlarda; veri
gerektirmez.

| Test | Doğruladığı |
|---|---|
| `test_split_is_a_disjoint_cover_with_requested_sizes` | Bölme her düğümü tam bir bölüme koyuyor ve %70 / %15 / %15 boyutlarına uyuyor. |
| `test_split_is_reproducible_and_depends_on_seed` | Aynı tohum aynı bölmeyi veriyor, farklı tohum farklı; düğümlerin sırası sonucu değiştirmiyor. |
| `test_split_rejects_bad_fractions` | Geçersiz bölme oranları hata veriyor. |
| `test_pairs_never_leak_test_targets_into_training` | Eğitim çiftlerinin hedefleri yalnızca eğitim bölümünden, test çiftlerininki yalnızca test bölümünden; iki küme kesişmiyor (veri sızıntısı yok). |
| `test_feature_sets` | Başlık ve giriş modellerinin özellik adları doğru; başlık özellikleri giriş özelliklerinin alt kümesi; giriş benzerliği giriş puanıyla aynı; adım sütunu doğru. |
| `test_distance_pipeline_learns_and_uses_intro_information` | Uçtan uca hat: örnek toplama, iki modelin eğitimi ve ölçümü. Başlığın gürültülü, girişin tam uzaklık taşıdığı sentetik bir sinyalde başlık modeli sabit tahminden iyi, giriş modeli neredeyse hatasız, hata farkının güven aralığı sıfırdan büyük ve giriş modelinin en iyi adayı daha isabetli. Modellerle oynayan hep göz atan ajan en kısa yolu buluyor. |
| `test_threshold_zero_never_peeks` | τ = 0 hiç göz atmıyor. |
| `test_threshold_peeks_only_close_candidates` | τ = 0,5 yalnızca en iyiye yakın adaylara göz atıyor ve göz atılanlar arasında giriş puanına göre seçiyor. |
| `test_threshold_infinite_peeks_everything` | τ = ∞ bütün adaylara göz atıyor. |
| `test_thresholds_are_chosen_per_cost_from_cost_free_quantities` | Her c için en iyi τ, c'den bağımsız büyüklüklerden (cezalı tıklama, göz atma) doğru seçiliyor; c\* sınırında daha az göz atan τ tercih ediliyor; eski tablo biçimi aynı büyüklüklere çevriliyor. |
| `test_evaluate_counts_recall_and_precision_per_state` | Cevabı elle bilinen üç durumda recall@10, yalnızca TF-IDF ile sıralamanın recall@10'u ve iki modelin en iyi aday isabeti doğru hesaplanıyor; iyi linki olmayan durum ölçüme girmiyor. |

**`tests/test_cli.py`** dosyasındaki `test_train_then_eval_with_models` (yavaş) aynı süreci komut
satırından uçtan uca çalıştırır: küçük sentetik bir grafta `wikirace train` modelleri eğitip kaydediyor,
ardından `wikirace eval --text models` bu modelleri yükleyip eşik kuralını her c için ayarlanmış τ ile
oynatıyor.

**Kâhin ajan ve eşleştirilmiş cezalı maliyet farkı** (7. bölüm) için testler:

| Test | Doğruladığı |
|---|---|
| `test_game.py::test_oracle_clicks_like_intro_greedy_and_pays_only_when_it_disagrees` | Kâhin hep göz atan ajanla aynı yolu izliyor ve yalnızca seçimi başlık sıralamasından farklı olduğunda bir göz atma ödüyor. |
| `test_game.py::test_oracle_never_peeks_when_titles_and_intros_agree` | Başlık ve giriş aynı adayı seçtiğinde kâhin hiç göz atmıyor. |
| `test_game.py::test_oracle_needs_an_information_source` | Kâhin, giriş puanlarını okuyacağı bilgi kaynağı olmadan oluşturulamıyor. |
| `test_pairs_and_evaluate.py::test_oracle_follows_intro_greedy_with_fewer_peeks` | Rastgele grafta 150 oyunda kâhinin yolları hep göz atan ajanınkiyle aynı, göz atması her oyunda daha az ya da eşit. |
| `test_pairs_and_evaluate.py::test_paired_penalized_cost_counts_lost_games_and_their_peeks` | Eşleştirilmiş cezalı maliyet farkı ve güven aralığı elle hesaplanan örnekle aynı; kaybedilen oyunun cezası ve göz atmaları sayılıyor. |

**Testlerin kapsamadıkları:** gerçek Türkçe veriyle eğitim ve değerlendirme. Bunlar bu belgedeki sayıları
üreten çalıştırmalardır; aynı kod yolu testte sentetik veriyle çalışır.

## 9. Yeniden üretmek için

```bash
wikirace train --graph trwiki
wikirace eval --graph trwiki --text models --pairs 2000 --agents random,title-greedy,intro-greedy,threshold,bfs
wikirace eval --graph trwiki --text models --pairs 2000 --agents random,title-greedy,intro-greedy,threshold,bfs --cost 0.05,0.2,0.5
wikirace eval --graph trwiki --text models --pairs 2000 --agents title-greedy,intro-greedy,threshold,oracle
```

İlk değerlendirme komutu varsayılan (onaylı) c değerleriyle 6. bölümü, ikincisi planın ilk c
değerleriyle 3. bölümü, üçüncüsü 7. bölümü üretir (yaklaşık 22 dakika). Değerlendirme çıktısındaki
"Cezalı maliyet farkı, eşleştirilmiş" tablosu 6. ve 7. bölümdeki güven aralıklarını verir. Eşikler her c için doğrulama oyunlarının tablosundan seçilir; yeniden
eğitim gerekmez.
