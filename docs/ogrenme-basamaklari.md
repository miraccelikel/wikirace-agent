# RL öğrenme basamakları

Geliştirme Planı (Bilgi Maliyetli), RL ilk kez uygulanacağı için 1–7. haftalarda, 1–4. aşamalarla paralel
dört öğrenme basamağı öngörür. Her basamak 5. aşamaya doğrudan katkı yapar. Basamaklar bir kapıyla bitmez;
bu belge her basamakta ne yapıldığını, ne ölçüldüğünü ve 5. aşama için ne öğrenildiğini kaydeder. Kod
`src/learning_steps/` altındadır.

| Basamak | Durum | Sonuç |
|---|---|---|
| 1. Stable-Baselines3 ile CartPole | Tamamlandı (7 Aralık 2026) | PPO üç tohumda da çözdü (500/500) |
| 2. 50 maddelik grafta sıfırdan Q-learning | Tamamlandı (7 Aralık 2026) | c arttıkça göz atma azalıyor; tablo yönteminin sınırları görüldü |
| 3. West–Leskovec doğrusal SARSA ajanının yeniden üretimi | Tamamlandı (7 Aralık 2026) | SBN'den iyi (insan setinde 1,67–1,71 ile 1,89); makaledeki en iyi ajanların gerisinde (≈ 1,5) |
| 4. Wikispeedia'da eylem maskeli PPO | Tamamlandı (8 Aralık 2026) | Aday ağıyla giriş metnini kullanmayı öğreniyor ve hiç bakmayanı c = 0,01'de üç tohumda da geçiyor; en iyi sabit kuralı hiçbir c'de güvenilir biçimde geçmiyor; tohumlar arası oynaklık büyük |

RL paketleri (Gymnasium, Stable-Baselines3, sb3-contrib, TensorBoard) `pyproject.toml`'daki isteğe bağlı
`rl` grubundadır: `pip install -e ".[rl]"`.

## 1. CartPole (`src/learning_steps/cartpole.py`)

**Problem.** Bir arabanın üstünde dik duran bir çubuk var. Ajan her adımda arabayı sola ya da sağa iter ve
çubuk ayakta kaldığı her adım için 1 ödül alır. Bölüm çubuk düşünce ya da 500 adımda biter; en yüksek getiri
500, Gymnasium'un çözüm eşiği 475'tir.

| Parça | CartPole | Projedeki karşılığı |
|---|---|---|
| Gözlem | 4 sayı: araba konumu ve hızı, çubuk açısı ve açısal hızı | Sayfa, hedef, 10 adayın puanları, göz atma maskesi |
| Eylem | 2: sola it, sağa it | 20: 10 tıklama, 10 göz atma |
| Ödül | Çubuk ayaktaysa her adım +1 | Tıklama −1, göz atma −c, hedefte ödül |
| Bölüm sonu | Çubuk düşerse ya da 500 adımda | Hedefe varınca, çıkmazda ya da 100 tıklamada |

**Yöntem.** Stable-Baselines3'ün varsayılan ayarlarıyla PPO, 50.000 adım. Eğitilen ajan eğitimde görmediği
20 bölümle değerlendirilir (başlangıç durumları ayrı tohumlardan); değerlendirmede ajan olasılıklı değil, en
iyi bildiği eylemi seçer.

| Tohum | Rastgele politika | PPO (50.000 adım) | Süre |
|---|---|---|---|
| 0 | 18,1 ± 5,3 | **500,0 ± 0,0** | 40 sn |
| 1 | 21,8 ± 7,7 | **500,0 ± 0,0** | 38 sn |
| 2 | 23,0 ± 10,5 | **500,0 ± 0,0** | 40 sn |

**5. aşama için.** Gymnasium arayüzü, PPO eğitimi, ayrı bölümlerle değerlendirme ve TensorBoard kayıtları
hazır bir problemde çalıştı. 5. aşamada aynı iskelet bilgi maliyetli ortamla, eylem maskeli PPO
(MaskablePPO) ile kullanılacak.

## 2. Küçük grafta Q-learning (`src/learning_steps/tiny_env.py`, `q_learning.py`)

**Ortam.** Wikispeedia'nın en çok link alan maddelerinden çıkarılan, güçlü bağlı 50 maddelik bir graf (811
link). Kurallar `game.py` ile aynıdır, yalnızca aday sayısı 3 ve tıklama sınırı 20'dir. Başlık ve giriş
puanları Wikispeedia'nın TF-IDF temsilinden gelir.

- **Eylemler:** 3 tıklama ve 3 göz atma. Eylem maskesi olmayan adayları ve aynı adaya ikinci kez göz atmayı
  engeller.
- **Ödül:** tıklama −1, göz atma −c; kaybedilen oyunda tıklama sınırına kalan tıklama sayısı kadar ceza.
  Böylece her oyunun toplam ödülü tam olarak eksi cezalı maliyettir; ajan doğrudan projenin ölçütünü küçültür.
- **Durum:** yalnızca ajanın gördüğü şeyden kurulur: en iyi iki başlık puanı arasındaki farkın dilimi (3
  dilim) ve her aday için "göz atılmadı" ya da açılan giriş puanının dilimi (düşük, orta, yüksek). Toplam
  3 × 4³ = 192 durum. Sayfa ve hedefin kimliği bilerek durumda yoktur: olsaydı ajan her çift için doğru
  tıklamayı ezberler ve göz atmaya hiç gerek duymazdı.

**Yöntem.** Sıfırdan tablo tabanlı Q-learning: `Q[s,a] ← Q[s,a] + α · (r + max Q[s',a'] − Q[s,a])`, α = 0,1,
γ = 1. Keşif ε-açgözlü: ε bölümlerin ilk %80'inde 1'den 0,05'e iner. Her c için ayrı ajan, 150.000 bölüm ×
3 tohum. Eğitilen ajan, 2.450 çiftin hepsinde keşifsiz oynatılır.

**Sonuç** (cezalı maliyet, düşük olan iyi; Q-learning üç tohumun ortalaması ± standart sapması):

| c | Hiç bakmayan | Hep bakan | Q-learning | Q'nun göz atması / oyun |
|---|---|---|---|---|
| 0 | 3,88 | **3,48** | 3,66 ± 0,10 | 6,6 |
| 0,005 | 3,88 | **3,51** | 3,62 ± 0,07 | 6,6 |
| 0,01 | 3,88 | **3,55** | **3,56 ± 0,13** | 5,2 |
| 0,02 | 3,88 | **3,62** | 3,75 ± 0,11 | 5,9 |
| 0,03 | 3,88 | 3,69 | **3,58 ± 0,10** | 5,6 |
| 0,05 | 3,88 | 3,84 | 3,84 ± 0,23 | 5,3 |
| 0,1 | **3,88** | 4,19 | 3,98 ± 0,05 | 2,5 |
| 0,2 | **3,88** | 4,91 | 4,36 ± 0,41 | 3,9 |
| 0,5 | **3,88** | 7,06 | 4,73 ± 0,28 | 2,0 |
| 1 | 3,88 | 10,64 | **3,85 ± 0,20** | 0,0 |

**Bulgular.**

- **Basamağın hedefi kısmen sağlandı.** c arttıkça ajanın göz atması genel olarak azalıyor: küçük c'de oyun
  başına yaklaşık 6,6, c = 1'de sıfır. Ajan göz atmanın bedelini ve bedel büyüyünce vazgeçmesi gerektiğini
  yalnızca ödüllerden öğreniyor.
- **Öğrenme temiz değil.** Azalma tekdüze değil (c = 0,2'de c = 0,1'dekinden çok göz atıyor). c = 0,1–0,5
  aralığında öğrenilen politika hiç bakmayan ajandan kötü (3,98–4,73 ile 3,88). Tohumlar arası oynaklık
  büyük (c = 0,2'de ±0,41).
- **Sabit kuralları geçtiği tek yer c = 0,03** (3,58; hep bakan 3,69, hiç bakmayan 3,88). c = 0,01'de hep
  bakanla aynı. Bu farklar tohumlar arası sapmayla aynı büyüklükte olduğu için kesin üstünlük sayılmamalı.
- **Eğitim uzunluğu belirleyici.** 30.000 bölümle seyrek denenen göz atma eylemlerinin değeri sıfıra yakın
  başlangıç değerinde kalıyor ve iyi görünüyor; c = 1'de bile ajan göz atmayı sürdürüyordu (4,39 ± 0,66).
  150.000 bölüm bunun çoğunu giderdi. Ziyaret sayısıyla azalan öğrenme hızı ek fayda getirmedi.

**5. aşama için.** 192 durumluk kaba durum, farklı durumları aynı sayıya düşürüyor ve ajan bunları ayırt
edemiyor. Göz atma kararının inceliğini taşımak için sürekli özelliklerle çalışan bir sinir ağı gerekiyor;
planın 5. aşamada öngördüğü eylem maskeli PPO bunu sağlar.

## 3. West ve Leskovec'in doğrusal SARSA ajanı (`src/learning_steps/sarsa.py`)

**Amaç.** Makalenin RL ajanını Wikispeedia'da sıfırdan yeniden üretmek ve sonuçlarını makaleyle ve 2. aşamada
yeniden üretilen benzerlik tabanlı ajanla (SBN) karşılaştırmak. Bu ajan AS4 için yayımlanmış bir referanstır ve
fonksiyon yaklaşımlı RL'e geçiş alıştırmasıdır. Göz atma maliyeti yoktur; protokol 2. aşamadaki West–Leskovec
protokolüyle aynıdır (Algoritma 1, aynı iki test seti, rastgele sette ρ = 0,005).

**Ajan.** Algoritma 1'in yığın tabanlı araması üzerinde doğrusal bir değer fonksiyonu:
`V_i(u'|u,t) = w_i · f(u'|u,t)`. Her yol konumunun (1.–6. tıklama; sonrası 6.'yı paylaşır) kendi ağırlık
vektörü var. Komşular bu değere göre yığına konur.

**Özellikler** (makaledeki liste ve sabit terim; ilk altı grubun logaritması alınır, sonra hepsi ortalama 0,
varyans 1 olacak şekilde ölçeklenir):

| Özellik | Anlamı |
|---|---|
| deg(u'), deg(u) | Adayın ve bulunulan sayfanın derecesi |
| tfidf(u',t), tfidf(u,t), tfidf(u,u') | Tam metinlerin TF-IDF kosinüsü |
| linkcos(u',t), linkcos(u,t), linkcos(u,u') | IDF ağırlıklı çıkan link vektörlerinin kosinüsü |
| taxdist(u',t) | Kategori ağacında aday ile hedef arasındaki kenar sayısı (`categories.tsv`) |

**Öğrenme.** Makalenin TD güncellemesi (denklem 2), aramanın her adımında komşular yığına konduktan sonra:
`w_i ← w_i + α · (r(u_i) + V_{i+1}(u_{i+1}|u_i,t) − V_i(u_i|u_{i−1},t)) · f(u_i|u_{i−1},t)`. Burada u_{i+1}
yığının tepesindeki sayfadır. Eğitim rastgele çiftlerle yapılır; her görev bir öncekinin ağırlıklarıyla başlar.
Değerlendirmede ağırlıklar sabittir.

**Makalenin belirtmediği ve bizim seçtiğimiz ayrıntılar:**

| Ayrıntı | Seçim | Gerekçe |
|---|---|---|
| Ödül büyüklüğü | Hedef dışı sayfa −1, hedef +1 | Makale yalnızca "negatif" ve "pozitif" der |
| Öğrenme hızı α | 0,01 | 0,001 / 0,003 / 0,01 / 0,03 denendi (aşağıda) |
| Eğitim görevi sayısı | 20.000 | 5.000 ve 20.000 denendi |
| Kendi ağırlığı olan yol konumu | 6 | Makalenin ağırlık şekli 6 konum gösterir |
| Eğitimde görev başına en fazla adım | 300 | Başlangıçtaki rastgele ağırlıklarla aramaların bütün grafı dolaşmasını önler |
| Başlangıç ağırlıkları | Ortalama 0, standart sapma 0,01 | "Rastgele ağırlıklar" |
| log(0) | log(0,01 + kosinüs) | Kosinüs 0 olabilir |

**Öğrenme hızı denemesi** (rastgele set 2.000 çiftle):

| α, görev | İnsan seti: ek yük / uzun yol | Rastgele set: ek yük / uzun yol |
|---|---|---|
| 0,001, 2.000 | 3,15 / %78,0 | 4,06 / %77,9 |
| 0,003, 5.000 | 11,29 / %10,4 | 2,47 / %17,2 |
| 0,003, 20.000 | 2,33 / %8,6 | 2,75 / %16,1 |
| 0,01, 5.000 | 2,38 / %11,9 | 2,48 / %16,8 |
| **0,01, 20.000** | **1,67 / %10,0** | **2,50 / %17,0** |

α = 0,001'de yalnızca çok güncelleme alan 6. konum bir şey öğrendi; ilk konumlar görev başına bir güncelleme
alıyor. α = 0,03 denemesi 10 dakikayı geçince durduruldu; aramaların çok uzaması kararsızlığa işaret ediyor
ama doğrulanmadı. İnsan setinde oyun bırakılmadığı için ortalama ek yük birkaç çok uzun aramadan kolayca
etkilenir (α = 0,003, 5.000 görevde 11,29, uzun yol oranı ise yalnızca %10,4).

**Sınırlılık:** öğrenme hızı ayrı bir doğrulama setinde değil, aşağıdaki sonuçların ölçüldüğü insan setinde ve
rastgele setin ilk 2.000 çiftinde seçildi. Bu, sonuçları biraz iyimser gösterebilir. 5. aşamada
hiperparametreler yalnızca doğrulama hedefleriyle seçilecek.

**Sonuç** (α = 0,01, 20.000 görev; rastgele set 100.000 çift, ρ = 0,005):

| | İnsan seti (1.949 görev): ek yük / uzun yol | Rastgele set: ek yük / uzun yol / bırakılan |
|---|---|---|
| SARSA, tohum 0 | 1,67 / %10,0 | 2,62 / %18,0 / %7,7 |
| SARSA, tohum 1 | 1,71 / %11,0 | 2,69 / %18,2 / %8,0 |
| SARSA, tohum 2 | 1,70 / %10,0 | 2,66 / %17,3 / %7,7 |
| SBN (2. aşamadaki yeniden üretim) | 1,89 / %14,4 | 2,90 / %22,9 / %8,2 |
| İnsanlar | 1,97 / %30,9 | — |
| Makalenin en iyi ajanları (RL ve SVM-MAP, metinden) | ≈ 1,5 / ≈ %7 | metinde yok |

Uzun yol, en kısa yolun iki katından uzun yoldur. Tohum 0'ın rastgele çiftleri SBN ölçümündekilerle aynıdır.

**Bulgular.**

- **Makalenin ana sonucu yeniden üretildi:** öğrenen ajan, benzerlik tabanlı SBN'den iki test setinde de iyi
  (insan setinde ek yük 1,67–1,71 ile 1,89; uzun yol %10–11 ile %14,4). Üç tohum birbirine çok yakın.
- **Makaledeki RL ajanının gerisindeyiz.** Makale en iyi ajanlar için insan setinde ≈ 1,5 ek yük ve ≈ %7 uzun
  yol veriyor; biz 1,67–1,71 ve %10–11'deyiz. Olası nedenler: makalenin belirtmediği ayrıntılar (öğrenme hızı,
  görev sayısı, ödül), bugünkü veri setinin 2012'dekinden farklı olması (insan seti 1.949 ile 1.200 görev) ve
  makale değerlerinin şekilden değil metinden alınması. Makalenin 1. şekli bu ortamda görüntü olarak
  okunamadığı için RL çubuğunun kesin değeri doğrulanamadı.
- **Öğrenilen ağırlıklar makaleyle tutarlı.** En büyük ağırlık adayın hedefe metin benzerliğinde
  (tfidf(u',t): 11–25), ardından link kosinüsünde. Adayın derecesinin ağırlığı ilk konumlarda pozitif, son
  konumda negatif: makale de derecenin yolun başında önemli olduğunu, sonra azaldığını bulmuştu.

**5. aşama için.** Doğrusal fonksiyon yaklaşımı tablo yöntemine göre çok daha iyi çalışıyor, ama öğrenme hızına
ve eğitim uzunluğuna duyarlı. Ölçeklenmiş özellikler, birkaç öğrenme hızının doğrulama setinde denenmesi ve
birden çok tohum 5. aşamada da gerekli.

## 4. Wikispeedia'da eylem maskeli PPO (`src/peek_env.py`, `src/candidate_policy.py`, `src/learning_steps/wikispeedia_ppo.py`)

**Ortam (`peek_env.PeekEnv`).** 5. aşamada Türkçe grafa taşınacak olan Gymnasium ortamı. Kurallar `game.py`
ile birebir aynıdır: her sayfada başlık puanı en yüksek 10 ziyaret edilmemiş link adaydır, hedefin linki
sayfadaysa otomatik tıklanır, geri dönüş yoktur, oyun çıkmazda ya da 100 tıklamada biter.

- **Eylemler (20):** 0–9 aday i'ye tıkla (ödül −1), 10–19 aday i'ye göz at (ödül −c). Eylem maskesi olmayan
  adaya tıklamayı ve aynı adaya ikinci kez göz atmayı engeller.
- **Ödül:** kaybedilen oyuna tıklama sınırına kalan tıklama sayısı kadar ceza. Q-learning basamağındaki gibi
  her oyunun toplam ödülü tam olarak eksi cezalı maliyettir.
- **Gözlem (53 sayı):** her aday yuvası için başlık puanı, log derece, aday var mı, göz atıldı mı, göz
  atıldıysa giriş puanı; ayrıca bulunulan sayfanın hedefe giriş puanı, tıklama sayısı ve bu sayfadaki göz
  atma sayısı. Sayfa ve hedefin kimliği ve BFS mesafesi gözlemde yoktur.
- **Ödül şekillendirme (isteğe bağlı):** Φ(sayfa, hedef) potansiyeliyle her tıklamaya Φ(yeni) − Φ(eski)
  eklenir (Ng, Harada ve Russell 1999). Bir oyunun şekillendirme terimleri toplamda −Φ(başlangıç) eder,
  yani en iyi politika değişmez. Bu basamakta kullanılmadı: şekillendirmede kullanılacak giriş metni mesafe
  modeli yalnızca Türkçe graf için var.

Başlık ve giriş puanları 2. aşamadaki TF-IDF temsilidir. Eğitim çiftleri 4.051 maddelik güçlü bağlı
bileşenden rastgele çekilir. Değerlendirme, eğitim tohumundan bağımsız bir tohumla (10.000) seçilmiş
1.000 rastgele çifttir; bütün eğitim tohumları aynı çiftlerde ölçülür. Sabit kurallı ajanlar aynı çiftlerde oynatılır. Wikispeedia'da hep bakmanın başa
baş maliyeti c* ≈ 0,056'dır (2. aşama). Bu yüzden c = 0,01 göz atmayı, c = 0,2 hiç bakmamayı kayırır;
c = 0,05 ise başa baş noktasına yakındır.

**Yöntem.** sb3-contrib'in MaskablePPO'su: maskenin yasakladığı eylemi hiçbir zaman seçmeyen PPO. Her c için
ayrı ajan eğitilir. Stable-Baselines3 varsayılanları kullanıldı; yalnızca γ = 0,999 seçildi. Kaybedilen
oyunun cezası kararı veren tıklamadan 100 tıklama sonra gelebilir ve γ = 0,99 bu cezayı üçte bire indirirdi.

**Deneyler.** İlk deneme başarısız oldu. Nedeni üç adımda bulundu. Tablodaki değerler c = 0,01, 300.000 adım,
tohum 0, 1.000 çiftte cezalı maliyettir (düşük olan iyi). Bu denemeler iş parçacığı sayısı sabitlenmeden,
bütün çekirdeklerle yapıldı; aşağıdaki sonuç tablosuyla birebir aynı sayıları vermezler (bkz. bulgular):

| Deneme | PPO | Başarı | Göz atma/oyun | Ne öğrenildi |
|---|---|---|---|---|
| Hiç bakmayan / hep bakan / kâhin | 33,88 / 24,91 / 22,97 | — | 0 / ≈ 295 / — | Karşılaştırma noktaları |
| 1. Düz MLP, ödüller olduğu gibi | 35,81 | %77,5 | 194 | Tıklamaları başlık-açgözlüyle birebir aynı; göz atıyor ama bilgiyi kullanmıyor (35,81 = 33,88 + 0,01 × 194) |
| 2. Düz MLP, ödüller 1/100 ölçekli | 34,09 | %77,7 | 7 | Ödül ölçeği tek başına çözmüyor |
| 3. Aday ağı, ödüller 1/100 ölçekli | 32,03 | %80,7 | 193 | Hiç bakmayanı ilk kez geçiyor, ama az |
| 4. Aday ağı, ölçekli girdiler, ödüller 1/100 ölçekli | **26,03** | %86,2 | 162 | Giriş metnini kullanmayı öğreniyor |

1. denemede c = 0,05 ve c = 0,2'de de PPO hiç göz atmadı ve maliyeti hiç bakmayan ajanınkiyle tam aynıydı
(33,88).

- **Aday ağı (`candidate_policy.CandidatePolicy`).** Düz MLP, "giriş puanı en yüksek açılmış adaya tıkla"
  kuralını 10 yuvanın her biri için ayrı ayrı öğrenmek zorundadır. Aday ağı her adayı aynı küçük ağla işler
  (Deep Sets, Zaheer vd. 2017):
  - Her adayın kendi özellikleri, başlık sırası ve sayfa özellikleri ortak bir ağdan geçer.
  - Var olan adayların gömmelerinin öğe öğe en büyüğü, her adaya diğerlerinin en iyisinin neye benzediğini
    söyler.
  - Ortak bir baş, her aday için bir tıklama logiti ve bir göz atma logiti üretir.

  Bir yuva için öğrenilen her şey bütün yuvalar için geçerli olur. Değer ağı bütün gözlem üstünde bir MLP'dir.
- **Girdi ölçeği asıl engeldi.** TF-IDF giriş puanları yaklaşık 0,02'dir ve en iyi adayın ikinciye farkı
  medyanda 0,006'dır. Log dereceler ise yaklaşık 3,7'dir. Bu kadar küçük farklar başlangıç ağırlıklarıyla ağa
  görünmez; ağın kolayca öğrenebildiği tek kural sıra özelliğiyle verilen "en iyi başlığa tıkla" oldu.
  `peek_env.feature_scaling` sürekli özelliklerin ortalamasını ve sapmasını eğitimden önce rastgele
  eylemlerle oynanan 50 oyundan ölçer. Ağ girdileri bu değerlerle standartlaştırır.
  - Her özellik için tek bir ölçek bütün yuvalara uygulanır. Stable-Baselines3'ün `VecNormalize`'ı her
    yuvayı ayrı ölçeklerdi; bu da yuvalar arası karşılaştırmayı bozardı.
  - Boş yuvalar ve açılmamış giriş puanları ölçeklemeden sonra da sıfır kalır.
  - Ölçek Türkçe grafta farklı olacağı için sabit yazılmadı, veriden ölçülüyor.
- **Ödüller eğitimde 100'e bölünür.** Kaybedilen oyunun cezası 100'e varır; bu büyüklükteki getiriler değer
  ağının hatalarını ve onlarla birlikte politika güncellemelerini büyütür. Değerlendirme ölçeksiz cezalı
  maliyetle yapılır.

**Sonuç.** Ayarlar: aday ağı, ölçekli girdiler, c başına 300.000 adım, tohumlar 0, 1, 2, 4 PyTorch iş
parçacığı. Bütün tohumlar aynı 1.000 değerlendirme çiftinde (değerlendirme tohumu 10.000) ölçüldü. Sabit
kurallar bu çiftlerde: c = 0,01'de hiç bakmayan 33,88, hep bakan 24,91, kâhin 22,97; c = 0,05'te 33,88,
33,34, 23,64; c = 0,2'de 33,88, 64,96, 26,15.

Tablodaki farklar aynı çiftlerde eşleştirilmiştir; ± %95 güven aralığıdır ve eksi değer PPO'nun daha ucuz
olduğunu gösterir. Kalın farkların güven aralığı sıfırı içermez.

| c | Tohum | PPO | PPO − hiç bakmayan | PPO − hep bakan | Başarı | Göz atma/oyun |
|---|---|---|---|---|---|---|
| 0,01 | 0 | 28,80 | **−5,08 ± 1,51** | **+3,89 ± 1,55** | %82,7 | 55,1 |
| 0,01 | 1 | 25,17 | **−8,70 ± 1,61** | +0,27 ± 1,22 | %86,7 | 146,0 |
| 0,01 | 2 | 30,96 | **−2,91 ± 1,76** | **+6,06 ± 1,56** | %86,2 | 229,2 |
| 0,05 | 0 | 32,86 | −1,01 ± 1,49 | −0,48 ± 1,88 | %83,6 | 112,3 |
| 0,05 | 1 | 31,77 | **−2,11 ± 1,52** | −1,57 ± 1,92 | %84,4 | 106,0 |
| 0,05 | 2 | 34,56 | +0,69 ± 2,04 | +1,22 ± 1,83 | %85,3 | 175,3 |
| 0,2 | 0 | 29,99 | **−3,89 ± 1,35** | **−34,97 ± 4,28** | %82,8 | 7,7 |
| 0,2 | 1 | 37,33 | **+3,46 ± 1,74** | **−27,63 ± 4,02** | %82,8 | 51,1 |
| 0,2 | 2 | 42,26 | **+8,38 ± 2,29** | **−22,70 ± 3,70** | %83,8 | 73,8 |

Üç tohumun ortalaması ± standart sapması:

| c | PPO | Başarı | Göz atma/oyun | En iyi sabit kural |
|---|---|---|---|---|
| 0,01 | 28,31 ± 2,93 | %85,2 | 143,4 | Hep bakan, 24,91 |
| 0,05 | 33,06 ± 1,41 | %84,4 | 131,2 | Hep bakan, 33,34 (hiç bakmayan 33,88) |
| 0,2 | 36,53 ± 6,17 | %83,1 | 44,2 | Hiç bakmayan, 33,88 |

Daha uzun eğitim yalnızca tohum 0'da denendi (1 milyon adım, aynı 4 iş parçacığıyla):

| c | PPO | PPO − hiç bakmayan | PPO − hep bakan | Göz atma/oyun |
|---|---|---|---|---|
| 0,01 | 27,07 | −6,81 ± 1,59 | +2,16 ± 1,40 | 98,9 |
| 0,05 | 33,62 | −0,26 ± 1,66 | +0,28 ± 1,81 | 146,0 |
| 0,2 | 31,78 | −2,10 ± 1,36 | −33,18 ± 4,26 | 15,6 |

**Bulgular.**

- **PPO giriş metnini kullanmayı öğreniyor.** c = 0,01'de üç tohumda da hiç bakmayan ajanı açıkça geçiyor:
  ortalamada yaklaşık 5,6 tıklama daha ucuz ve başarı oranı %77,5'ten %85'e çıkıyor. Bu, ilk denemenin hiç
  yapamadığı şeydi.
- **En iyi sabit kuralı güvenilir biçimde geçmiyor.**
  - c = 0,01'de hep bakan ajanın ortalamada 3,4 tıklama gerisinde.
  - c = 0,05'te sabit kurallarla aynı düzeyde; tek bir tohumda bile fark anlamlı değil.
  - c = 0,2'de tohum 0 hiç bakmayan ajanı az ve seçici göz atarak geçiyor (−3,89 ± 1,35; oyun başına 7,7
    göz atma). Öteki iki tohum ise fazla göz atıyor (51 ve 74) ve hiç bakmayandan kötü.
  - Tek tohumluk bir çalıştırmaya bakılsaydı "c = 0,2'de PPO kazanıyor" sonucu çıkardı. Üç tohum bunun bir
    tohumun şansı olduğunu gösteriyor.
- **Göz atma ortalamada c ile azalıyor:** 143 → 131 → 44. Tohum 1 ve 2'de azalma tekdüze; tohum 0'da değil.
  Kâhin ajan oyun başına yaklaşık 24 göz atmayla bütün c'lerde en iyisi. Yani doğru yere bakmanın getirisi
  büyük, PPO bunun yalnızca bir kısmını alabiliyor.
- **Tohumlar arası oynaklık, eşleştirilmiş güven aralıklarından büyük.** c = 0,2'de tohumların maliyeti
  29,99 ile 42,26 arasında. Eğitim sırasındaki ödül eğrileri de 100.000. adımdan sonra düzleşip gürültülü
  biçimde dalgalanıyor. Politikanın hangi göz atma alışkanlığına yerleşeceği büyük ölçüde rastlantısal.
- **Daha uzun eğitimin etkisi karışık.** 1 milyon adım tohum 0'da c = 0,01'de biraz iyileştirdi (28,80 →
  27,07), c = 0,2'de kötüleştirdi (29,99 → 31,78). Süre tek başına çözüm değil.
- **Tekrarlanabilirlik PyTorch iş parçacığı sayısına bağlı.** Aynı tohum, aynı iş parçacığı sayısıyla birebir
  aynı sonucu veriyor: tohum 0 iki ayrı çalıştırmada 28,80 / 32,86 / 29,99. Bütün çekirdeklerle eğitilen ilk
  denemeler ise aynı tohumla başka politikalara vardı (26,03 / 29,47 / 33,87). İş parçacığı sayısı kayan
  noktalı toplamların sırasını değiştiriyor ve eğitim bu farkı büyütüyor. Betik bu yüzden sayıyı `--threads`
  ile sabitler (varsayılan 4).

**5. aşama için.**

1. **Mimari ve girdiler.**
   - Ortam, aday ağı ve özellik ölçekleme hazır; Türkçe grafa taşınacak.
   - Düz MLP ile ölçeksiz girdiler bu problemde çalışmıyor. Bu, jüriye anlatılacak bir tasarım gerekçesi.
2. **En az 3 tohum ve sabit iş parçacığı sayısı.** Tek tohumla verilen her karar yanıltıcı olabilir.
   Hiperparametreler yalnızca doğrulama hedefleriyle seçilmeli.
3. **Oynaklığı azaltmak için öncelikli denemeler:**
   - Mesafe modeliyle potansiyel tabanlı ödül şekillendirme: seyrek ödülü sıklaştırır ve ortamda hazır.
   - Rollout başına daha çok oyun (birden çok paralel ortam ya da daha büyük `n_steps`).
   - Planın öngördüğü müfredat (kısa yollardan uzun yollara).
4. **Kapı koşulu ulaşılabilir ama garanti değil.** 5. aşama kapısı, en az bir c'de sabit eşik kuralından
   daha düşük toplam maliyet istiyor. Wikispeedia'da en iyi sabit kural bu basamakta geçilemedi.

## Testler

```bash
pytest tests/test_learning_steps.py tests/test_peek_env.py
```

**`tests/test_learning_steps.py`**, 16 test. `rl` paketleri kurulu değilse atlanır (CI'de atlanır).

| Test | Doğruladığı |
|---|---|
| `test_cartpole_evaluation_is_reproducible_and_random_policy_is_weak` | Aynı tohumla değerlendirme aynı getirileri veriyor; rastgele politika zayıf. |
| `test_cartpole_short_training_runs_and_is_reproducible` | Aynı tohumla iki kısa PPO eğitimi aynı sonucu veriyor. |
| `test_tiny_subgraph_is_strongly_connected_and_large_enough` | Küçük graf istenen boyutta, güçlü bağlı ve kenarları ana grafta var. |
| `test_environment_follows_the_game_rules` | Hiç bakmayan ve hep bakan politikalar bu ortamda `game.play` ile birebir aynı oyunları oynuyor; toplam ödül eksi cezalı maliyet. |
| `test_masks_forbid_peeking_twice` | Eylem maskesi aynı adaya ikinci kez göz atmayı engelliyor. |
| `test_q_update_moves_towards_the_target_value` | Q güncellemesi elle hesaplanan değeri veriyor; bölüm sonunda sonraki durum hesaba katılmıyor. |
| `test_q_learning_peeks_less_as_peeking_gets_expensive` | Göz atma bedavayken ajan göz atıyor, çok pahalıyken atmıyor. |
| `test_sarsa_search_is_algorithm_1` | Sabit ağırlıklarla SARSA ajanı, `westleskovec.play_algorithm1` ile birebir aynı sayfaları ziyaret ediyor. |
| `test_sarsa_update_is_the_td_rule` | TD güncellemesi elle hesaplanan değeri veriyor; son konumdan sonrakiler son ağırlık vektörünü paylaşıyor. |
| `test_sarsa_learns_to_follow_a_good_feature` | Hedefe gerçek uzaklığı taşıyan bir özellikte ajan, yanlış yönde başlasa da bu özelliği izlemeyi öğreniyor ve aramaları kısalıyor. |
| `test_taxonomic_distance_counts_tree_edges` | Kategori ağacında uzaklık doğru sayılıyor; birden çok kategorili maddede en yakın çift alınıyor. |
| `test_link_cosine_uses_idf_weighted_out_links` | Link kosinüsü IDF ağırlıklı çıkan linklerden hesaplanıyor; aynı linkler 1, linksiz sayfa 0. |
| `test_ppo_evaluation_matches_run_agent` | Ortamda oynatılan bir politikanın değerlendirmesi, `evaluate.run_agent` ile oynatılan aynı ajanla aynı cezalı maliyeti veriyor. |
| `test_ppo_short_training_runs_and_is_reproducible` | Aday ağıyla kısa bir MaskablePPO eğitimi çalışıyor; aynı tohumla iki eğitim aynı sonucu veriyor. |
| `test_candidate_network_ignores_empty_slots_and_gives_one_logit_per_action` | Aday ağı 20 eylemin her birine bir logit veriyor; boş yuvaların içeriği var olan adayların logitlerini değiştirmiyor. |
| `test_candidate_network_scales_known_features_only` | Girdiler elle hesaplanan değerlere standartlaştırılıyor; boş yuvalar ve açılmamış giriş puanları sıfır kalıyor. |

**`tests/test_peek_env.py`**, 5 test. `rl` paketleri kurulu değilse atlanır.

| Test | Doğruladığı |
|---|---|
| `test_environment_plays_the_games_of_game_play` | Hiç bakmayan ve hep bakan politikalar ortamda `game.play` ile birebir aynı oyunları oynuyor; toplam ödül eksi cezalı maliyet. |
| `test_shaping_adds_minus_the_start_potential` | Potansiyel tabanlı şekillendirme bir oyunun getirisine tam olarak −Φ(başlangıç) ekliyor. |
| `test_masks_and_observation` | Eylem maskesi ve gözlem doğru; göz atma −c ödül veriyor, açılan puan gözleme yazılıyor, aynı adaya ikinci göz atma reddediliyor. |
| `test_sampled_pairs_come_from_the_sampler` | Eğitim çiftleri verilen örnekleyiciden geliyor. |
| `test_feature_scaling_measures_the_continuous_features_only` | Ölçekleme yalnızca sürekli özellikleri ölçüyor; bayraklar ve oranlar olduğu gibi kalıyor. |

## Yeniden üretmek için

```bash
pip install -e ".[rl]"
python -m learning_steps.cartpole --timesteps 50000 --seed 0 --tensorboard runs/cartpole
python -m learning_steps.q_learning --episodes 150000 --seeds 0,1,2
python -m learning_steps.sarsa --tasks 20000 --random-pairs 100000 --seed 0
python -m learning_steps.wikispeedia_ppo --seed 0 --tensorboard runs/ppo   # tohum 1 ve 2 için de
python -m learning_steps.wikispeedia_ppo --costs 0.2 --timesteps 1000000 --seed 0   # 0.01 ve 0.05 için de
python -m learning_steps.wikispeedia_ppo --policy mlp --reward-scale 1 --costs 0.01 --threads 20   # ilk deneme
```

CartPole tohum başına yaklaşık 40 saniye sürer. Q-learning taraması (10 c değeri × 3 tohum) işlemcide yaklaşık
45 dakika sürdü. SARSA'nın ilk çalıştırması iki benzerlik matrisini hesaplayıp `data/interim/` altına yazar (yaklaşık
2 dakika, 170 MB); sonra eğitim ve değerlendirme tohum başına yaklaşık 4,5 dakika sürer. Wikispeedia verisi gerekir.

Maskeli PPO'da 300.000 adımlık bir eğitim 4 iş parçacığıyla yaklaşık 7–8 dakika sürer; c başına bir eğitim ve
1.000 çiftlik değerlendirmeyle bir tohum (3 c) yaklaşık 25 dakikadır. Üç tohum paralel çalıştırıldığında da
yaklaşık 25 dakika sürdü. 1 milyon adımlık bir eğitim, dört eğitim paralel çalışırken yaklaşık 34 dakika
sürdü. Sonuçlar `--threads` değerine bağlıdır: belgedeki sayılar 4 iş parçacığıyla alındı. İlk denemenin
sayıları bütün çekirdeklerle alındığı için o komut birebir aynı sonucu vermeyebilir.
