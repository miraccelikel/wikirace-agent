# Aşama 4 kapısı: Mesafe modelleri ve karar noktası

Geliştirme Planı (Bilgi Maliyetli) 4. aşama kapısı:

> Recall@10 test hedeflerinde ölçülmüş; giriş modelinin başlık modeline göre hata farkı raporlanmış;
> üç sabit kurallı ajan her c için karşılaştırma tablosunda.

Kapı aynı zamanda planın **karar noktasıdır**:

> Giriş modeli başlık modelinden belirgin şekilde iyi değilse göz atmanın değeri yoktur ve RL
> öğrenecek bir takas bulamaz. Bu durumda proje, 14 Ekim planındaki tıklama odaklı tanıma döner ve
> bu bulgu raporda bir sonuç olarak yer alır.

Graf: Türkçe alt graf (29.178 madde). Komutlar: `wikirace train --graph trwiki` ve
`wikirace eval --graph trwiki --text models --pairs 2000 --agents random,title-greedy,intro-greedy,threshold,bfs`.

## 1. Kurulum

- **Hedefe göre bölme** (`src/splits.py`, tohum 0): en büyük güçlü bağlı bileşenin hedefleri %70 / %15 /
  %15 ayrılır: 20.425 eğitim, 4.376 doğrulama, 4.377 test hedefi. Test hedefleri eğitimde hiç görülmez.
  Bölmenin kapsayıcılığı, tekrarlanabilirliği ve hedef sızıntısı olmadığı birim testleriyle korunur
  (`tests/test_distance_models.py`).
- **Örnekler** (`src/distance.py`): her bölümde hedefi o bölümden seçilen çiftlerde (4.000 / 1.000 /
  2.000) bilgi maliyetli kurallarla oyunlar oynanır. Ajan başlık benzerliğiyle ilerler ve %30
  olasılıkla 10 aday arasından rastgele birini seçer. Her karar durumundaki her aday bir satırdır;
  etiket, adaydan hedefe BFS uzaklığıdır. Eğitimde 74.561 durum ve 5,6 milyon satır vardı (çok
  linkli sayfalarda en fazla 100 aday). Testte 37.912 durum ve 6,2 milyon satır (adaylar kırpılmadı).
- **Özellikler** (`src/features.py`), plandaki gibi her metin temsili (TF-IDF, çok dilli, BERTurk) için:
  - aday–hedef benzerliği: başlık modelinde adayın başlığı, giriş modelinde ayrıca adayın girişi;
  - sayfa–hedef benzerliği;
  - aday derecesi (log);
  - adım sayısı.
- **Modeller:** LightGBM regresyonu, doğrulama hatası iyileşmeyi bırakınca durur. Başlık modeli 130,
  giriş modeli 165 ağaç.
- **Eşik kuralı** (`src/agents.py`): en iyi adaylar arasındaki tahmini uzaklık farkı τ'dan küçükse
  onlara göz atılır. τ = 0 hiç göz atmayan, τ = ∞ hep göz atan ajandır. τ her c için doğrulama
  çiftlerinde cezalı maliyeti en aza indirecek şekilde seçilir. Cezalı maliyette kazanılamayan oyun
  100 tıklama sayılır.

## 2. Model ölçümleri (test hedefleri, 37.218 karar durumu)

| | başlık modeli | giriş modeli |
|---|---|---|
| Mesafe tahmin hatası (MAE) | 0,579 | 0,565 |
| RMSE | 0,722 | 0,707 |
| En iyi aday iyi link (hedefe uzaklığı azaltan) | %54,2 | %54,4 (başlık modelinin 10 adayı içinde) |
| Recall@10 (en iyi 10 aday en az bir iyi link içeriyor) | **%83,9** | — |
| Recall@10, yalnızca TF-IDF başlık benzerliğiyle sıralama | %66,2 | — |

**Giriş modelinin başlık modeline göre hata farkı:** 0,013, yani %2,3. Hedeflere göre küme önyüklemesiyle
%95 güven aralığı 0,012 – 0,016: istatistiksel olarak anlamlı, ama küçük.

Özelliklerin katkısı (kazanç payı):

- Başlık modeli: aday derecesi %38, sayfa–hedef benzerlikleri %42 (TF-IDF %17, BERTurk %15, çok dilli
  %10), adım %8, başlık benzerlikleri %10.
- Giriş modeli: aday derecesi %28, TF-IDF giriş benzerliği %26, çok dilli giriş benzerliği %15, BERTurk
  giriş benzerliği %5.

Ek kontrol: 300 test çiftindeki 5.708 durumda, başlık modelinin 10 adayı içinde en iyi adayı iyi link
olma oranları şöyle:

| seçim yöntemi | iyi link |
|---|---|
| başlık modeli | %51,8 |
| giriş modeli | %51,8 |
| ham TF-IDF giriş benzerliği | %39,4 |
| ham çok dilli giriş benzerliği | %41,1 |
| ham BERTurk giriş benzerliği | %35,8 |
| (10 aday içinde iyi link var) | %83,4 |

2. ve 3. aşamada giriş metni ham başlık benzerliğine karşı belirgin bir avantaj sağlıyordu. Bedava
bilgiyi (aday derecesi, sayfa–hedef benzerliği) kullanan başlık modeli ise bu avantajı zaten kapatıyor.

## 3. Üç sabit kurallı ajan, her c için (test hedefli 2.000 çift)

Doğrulama setinde seçilen eşikler: **c = 0,05, 0,2 ve 0,5'in üçünde de τ = 0**, yani hiç göz atmamak en ucuzu.

| ajan | başarı | tıklama | göz atma | maliyet c=0,05 | c=0,2 | c=0,5 | medyan ek yük |
|---|---|---|---|---|---|---|---|
| random | %61,7 | 20,46 | 0 | 20,46 | 20,46 | 20,46 | 4,00 |
| hiç göz atmayan (başlık modeli) | %75,6 | 14,24 | 0 | **14,24** | **14,24** | **14,24** | 1,67 |
| hep göz atan (giriş modeli) | %80,2 | 13,08 | 120,4 | 19,10 | 37,17 | 73,30 | 1,50 |
| eşik kuralı (c=0,05 / 0,2 / 0,5; τ = 0) | %75,6 | 14,24 | 0 | 14,24 | 14,24 | 14,24 | 1,67 |
| bfs (tıklama alt sınırı) | %100 | 3,42 | 0 | 3,42 | 3,42 | 3,42 | 1,00 |

Eşleştirilmiş karşılaştırma, ikisinin de kazandığı 1.471 oyunda:

- Giriş modeli tıklamayı 13,18'den 10,36'ya düşürüyor: −2,82 ± 0,81, yani %21.
- Bunun için oyun başına 93 göz atma yapılıyor.
- Hep göz atmanın kendini amorti ettiği maliyet c\* = 0,030. Başarıda ise giriş modelinin kazanıp başlık
  modelinin kaybettiği 132 oyun var, tersi 41.

## 4. Karar noktası: bulgular

- **Model düzeyinde:** giriş modeli istatistiksel olarak daha iyi, ama fark küçük (MAE'de %2,3). Karar
  kalitesi, yani en iyi adayın iyi link olma oranı, iki modelde aynı.
- **Oyun düzeyinde:** her şeye göz atmak başarıyı 4,6 puan artırıyor, ortak oyunlarda tıklamayı %21
  azaltıyor. Ama bu kazanç ancak c ≲ 0,03'te göz atma bedelini karşılıyor.
- **Planın c değerlerinde** (0,05 / 0,2 / 0,5): ayarlanan eşik kuralı hiçbirinde göz atmayı seçmiyor.
  Sabit kurallarla kârlı bir seçici göz atma bulunamadı.

Bu bulgular, planın "giriş modeli başlık modelinden belirgin şekilde iyi değil" durumuna karşılık
geliyor. Göz atmanın bir değeri var, ama planın denediği maliyetlerde bedelini ödemiyor.

## 5. Seçenekler (karar danışmanla birlikte verilir; seçilen: 2, bkz. 6. bölüm)

1. **Planın öngördüğü yol:** 14 Ekim planındaki tıklama odaklı tanıma dönmek ve bu bulguyu raporda
   sonuç olarak vermek. Mevcut çekirdeğin büyük kısmı yeniden kullanılır: graf, bölmeler, başlık
   mesafe modeli (ML aday seçici), oyun motoru. RL ajanı 10 tıklama eylemiyle eğitilir ve ML-açgözlü
   ajanla karşılaştırılır.
2. **Bilgi maliyetli tanımı daha düşük c'lerle sürdürmek:** takasın var olduğu aralıkta, örneğin
   c = 0,005 / 0,01 / 0,02 / 0,03. AS2 (c'ye göre strateji değişimi) bu aralıkta anlamlı kalır. Planın
   c değerlerini değiştirdiği için danışman onayı gerekir.
3. **Planın c değerleriyle RL aşamasına geçmek:** RL kapısı "en az bir c'de eşik kuralından düşük
   toplam maliyet" ister. Eşik kuralı burada hiç göz atmadığı için, RL'in kazancı göz atmadan değil
   tıklama seçiminden gelebilir. Bu, planın karar noktası kuralıyla çelişir.

## 6. Karar (danışman onaylı, 23 Ekim 2026)

**Seçenek 2 seçildi:** bilgi maliyetli tanım korunuyor ve göz atma maliyetleri takasın var olduğu
aralığa çekiliyor: **c = 0,005 / 0,01 / 0,02 / 0,03.** Planın 0,05 / 0,2 / 0,5 değerlerinin yerini
alır; RL ajanı (5. aşama) her c için ayrı eğitilir ve AS2'deki c taraması bu değerlerle yapılır.

Değerlerin gerekçesi, eşik kuralının doğrulama oyunlarındaki davranışıdır. Her τ için ajanın davranışı
c'den bağımsızdır; maliyet c ile doğrusal değiştiği için herhangi bir c'nin en iyi τ'su aynı sonuçlardan
hesaplanır:

| c | en iyi τ | davranış | hiç göz atmayana göre kazanç (doğrulama, tıklama) |
|---|---|---|---|
| ≤ 0,015 | 0,5 | bolca göz atar | 2,4 – 5,1 |
| 0,02 | 0,2 | seçerek göz atar | 1,1 |
| 0,025 | 0,05 | çok seyrek göz atar | 0,1 |
| ≥ 0,03 | 0 | hiç göz atmaz | — |

Seçilen dört değer, stratejinin bolca göz atmaktan hiç göz atmamaya geçtiği aralığın tamamını kapsar.
c = 0,03 sabit kuralın artık göz atmadığı sınırdır.

### Yeni c değerleriyle üç sabit kurallı ajan (test hedefli 2.000 çift)

Seçilen eşikler: c = 0,005 ve 0,01'de τ = 0,5; c = 0,02'de τ = 0,2; c = 0,03'te τ = 0.

| ajan | başarı | tıklama | göz atma |
|---|---|---|---|
| hiç göz atmayan | %75,6 | 14,24 | 0 |
| hep göz atan | %80,2 | 13,08 | 120,4 |
| eşik kuralı, c = 0,005 ve 0,01 (τ = 0,5) | %80,0 | 12,86 | 112,7 |
| eşik kuralı, c = 0,02 (τ = 0,2) | %79,9 | 13,29 | 87,4 |
| eşik kuralı, c = 0,03 (τ = 0) | %75,6 | 14,24 | 0 |

Tıklama ve göz atma, kazanılan oyunların ortalamasıdır.

Başarı oranları farklı olduğundan karşılaştırma **cezalı maliyetle** yapılır: bütün oyunlar sayılır ve
kazanılamayan oyun 100 tıklama sayılır. Eşik kuralı da bu ölçütle ayarlanır.

| ajan | c = 0,005 | c = 0,01 | c = 0,02 | c = 0,03 |
|---|---|---|---|---|
| random | 50,93 | 50,93 | 50,93 | 50,93 |
| hiç göz atmayan | 35,16 | 35,16 | 35,16 | 35,16 |
| hep göz atan | 31,81 | 33,28 | 36,23 | 39,18 |
| eşik kuralı (o c için ayarlanmış) | **31,73** | **33,17** | 35,50 | 35,16 |
| bfs | 3,42 | 3,42 | 3,42 | 3,42 |

Aynı çiftlerde eşik kuralı ile hiç göz atmayan ajan arasındaki cezalı maliyet farkı (%95 güven aralığı):

| c | fark | yorum |
|---|---|---|
| 0,005 | −3,43 ± 0,99 | kazanç |
| 0,01 | −1,99 ± 1,02 | kazanç |
| 0,02 | +0,34 ± 1,00 | fark yok; doğrulamadaki küçük kazanç teste taşınmadı |
| 0,03 | 0 | kural göz atmıyor |

**Sonuç.** Göz atmanın değeri bu aralıkta ölçülebilir ve c'ye göre değişiyor: küçük c'de seçici göz
atma toplam maliyeti düşürüyor. c = 0,02–0,03'te sabit kural kârlı bir strateji bulamıyor. 5. aşamada
RL ajanının eşik kuralını geçip geçemeyeceği (kapı: en az bir c'de daha düşük toplam maliyet) en çok
bu aralıkta anlam taşır.

## 7. Yeniden üretmek için

```bash
wikirace train --graph trwiki
wikirace eval --graph trwiki --text models --pairs 2000 --agents random,title-greedy,intro-greedy,threshold,bfs
wikirace eval --graph trwiki --text models --pairs 2000 --agents random,title-greedy,intro-greedy,threshold,bfs --cost 0.05,0.2,0.5
```

İlk değerlendirme komutu varsayılan (yeni) c değerleriyle 6. bölümü, sonuncusu planın ilk c değerleriyle
3. bölümü üretir. Eşikler her c için doğrulama oyunlarının tablosundan seçilir; yeniden eğitim gerekmez.

Eğitim, ölçüm ve eşik ayarı işlemcide yaklaşık 28 dakika sürer; eşik ayarı (11 τ × 1.000 doğrulama oyunu)
bunun ~19 dakikasıdır.
