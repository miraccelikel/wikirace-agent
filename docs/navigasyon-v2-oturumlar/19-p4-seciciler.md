# 19 · P4.1 · 18B düzeltmesi ve B, B′, C seçicileri · devir raporu

18 Aralık 2026 · Oturum 20:57–21:07 · Dal `nav/v2`, HEAD `e965728` · Yalnız CPU

**Oturum durumu: TAMAMLANDI.**

**Ana sonuçlar:**

- **19A: 18B raporu iki noktada düzeltildi.** Hiçbir şey yeniden oynatılmadı, hiçbir puan yeniden hesaplanmadı.
  - Bütün ziyaretlerde görevler eşit ağırlıklandırılınca d = 3'teki giriş avantajı kayboluyor: ilk 2'de −1,51 /
    −1,53 puan, aralıklar sıfırı içeriyor.
  - d = 2'de giriş kolu açıkça geride kalıyor: ilk 2'de −6,50 puan.
  - "Aynı bağlantının ilk sıraya çıkması" yorumu kaldırıldı. İki kolun da ilk 10'da optimum bulduğu d = 3 bütün
    ziyaret satırlarının 27.196 / 28.865'inde birden çok optimum aday var.
- **19B: beş seçici, ön kayıt ayarlarıyla bir kez eğitildi.**
  - Modeller: B, B′ ve her PPO tohumu için bir C ağacı.
  - Veri: 13'ün eğitim hedefleri ve yalnız R0 gözlemleri.
  - 13'ün kimlikleri, bölmesi ve sayıları birebir doğrulandı: 277.201 durum, 55.235 B etiketi, B′ için +31.809 ek
    etiket.
  - Kaydedilip diskten yeniden yüklenen beş model, bellekteki modelle aynı kararları veriyor.
- **İç doğrulama, sabit durumlarda.** Bu bir oyun performansı değildir.
  - **B satırlarında B, her zaman a0'dan görev ağırlıklı olarak +12,5 puan daha doğru** [+7,3, +18,0]: 0,710'a
    karşı 0,585.
  - **Ham doğrulukta ise B, her zaman a0'nın biraz altında:** 0,673'e karşı 0,678 (7.143 / 10.606). Ham
    satırların çoğu d ≥ 3 durumlarında ve orada a0 daha sık doğru. Çok ziyaretli uzun oyunların ham sonuca katkısı
    olası bir açıklama; sınanmadı. *20A notu, 18 Aralık 2026:* ham doğruluk 0,674'ten 0,673'e düzeltildi (dört ondalıklı
    değerin yeniden yuvarlanmasından kalan hata).
  - **B′ ek etiketlerle B'yi geçmiyor.** B satırlarında görev ağırlıklı doğruluk 0,699 (B 0,710).
  - B′'ye özgü ek satırlarda iki model de her zaman a0'nın altında: B′ −5,9, B −3,9 puan; aralıklar sıfırı içeriyor.
  - **C ağaçları kendi öğretmenlerini görev ağırlıklı %88–91 oranında taklit ediyor.** Çoğunluk sınıfı (her zaman
    a1) %58–60'ta kalıyor; fark +30 puan civarında. Üç ağacın ilk bölmesi aynı özellikte: N4 puan farkı
    `lr_gap_a0_a1`.
- **Yapılmayanlar:** 3.200 seçim oyunu oynanmadı; seçim verisi ve R2 kayıtları 19B'de açılmadı. GPU, yeni RL
  eğitimi, teyit ve nihai test yok. 20 için hiçbir şey başlatılmadı.

## 1. Başlangıç

- Dal `nav/v2`, HEAD `e965728` (18B'nin commit'i).
- **Önceden kalan değişiklikler, bu oturuma ait değil:**
  - `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md` (değişik);
  - kullanıcının izlenmeyen iki dosyası: `docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`.
- **18B'den kalan izlenmeyen dosyalar:** `docs/navigasyon-v2-oturumlar/18B-p3-as6.md` ve `tests/test_nav_as6.py`.
  `e965728` commit'ine girmemişler. 18B raporu bu oturumda 19A için düzenlendi (aşağıda).

## 2. 19A · 18B raporunun düzeltilmesi

**Kurallar.** 18B yeniden çalıştırılmadı, puan yeniden hesaplanmadı. Yalnız 18B'nin kayıtlı parçaları okundu:

- parça karmaları ve anahtar tekliği denetlendi;
- 17 denetim zinciri ve dondurulmuş 18B yöntemi `nav_as6._check_settings` ile doğrulandı.

Görev → hedef eşlemesi için seçim kümesi `load_development_set("selection")` üzerinden açıldı; bu yalnız 19A'da yapıldı.
Bu sonuçlar 19B'nin hiçbir modeline ya da ayarına aktarılmadı.

### 2.1 Görev ağırlıklı keşifsel duyarlılık

Kapsam: bütün ziyaretler (`exclude == 0`). Yöntem:

- her görevin satır farklarının ortalaması alınır;
- hedef içinde görevler eşit ağırlıklıdır;
- hedef bootstrap'i 18B'nin çekimleriyle yapılır: 2.000 tekrar, tohum 0, payda çekilen görev sayısı.

Değerler puan; parantez içi %95 GA.

| Hücre | Hedef | Görev | Satır | İlk 2: görev ağırlıklı | İlk 2: ziyaret ağırlıklı (18B) | İlk 10: görev ağırlıklı | İlk 10: ziyaret ağırlıklı (18B) |
|---|---:|---:|---:|---|---:|---|---:|
| d = 2 | 799 | 3.110 | 40.967 | −6,50 [−8,61, −4,24] | +1,06 | −3,25 [−4,98, −1,38] | +1,39 |
| d = 3, eşleşen tüm satırlar | 799 | 2.727 | 136.884 | −1,53 [−3,10, +0,05] | +3,21 | −0,66 [−2,17, +0,86] | +1,93 |
| d = 3, optimum içeren | 799 | 2.724 | 124.667 | −1,51 [−3,11, +0,09] | +3,52 | −0,69 [−2,26, +0,87] | +2,12 |

- Boş bootstrap tekrarı yok.
- **Yuvarlama notu.** d = 3 / optimum içeren / ilk 2 hücresinin kesin değeri −1,514687569; doğru yuvarlaması
  −1,51. Hedef, görev, satır ve aralık önceki kontrolle birebir eşleşti; ölçüm farkı yok. *20A notu, 18 Aralık 2026:* önceki
  "tutarsızlık" ifadesi kaldırıldı; −1,52 aynı değerin farklı yuvarlanmış biçimi.
- **Yorum.** 18B'nin "bütün ziyaretlerde d = 3'te giriş kolu daha iyi" sonucu görevler eşit sayılınca
  belirsizleşiyor. Çok ziyaretli uzun oyunların ziyaret ağırlıklı sonuca katkısı olası bir açıklama; sınanmadı ve
  nedensel bir iddia değil.

### 2.2 İlk sıra yorumu

18B raporundaki "aynı bağlantı ilk sıraya çıkıyor" izlenimi düzeltildi. İki kol aynı durumda farklı optimum
bağlantılar bulabiliyor. Doğrulanmış sayılar aşağıda; her hücre "iki kolun da ilk 10'da optimum bulduğu satır /
bunlardan birden çok optimum aday içerenler".

| Kapsam | d = 2 | d = 3 |
|---|---|---|
| Başlangıç | 446 / 165 | 463 / 335 |
| Önek | 3.576 / 2.186 | 3.417 / 2.912 |
| Bütün ziyaretler | 13.186 / 8.722 | 28.865 / 27.196 |

### 2.3 18B raporundaki değişiklikler

Bütün eklemeler "19A" diye işaretlendi:

- özet maddeleri;
- 7. bölümün "Aynı satırlar" tanımı ve "Kapsama etkisi ile sıralama etkisinin ayrımı" paragrafı;
- "H8 ile ilgili sonuç" öncesindeki not;
- 8. bölümdeki uyarı;
- sona eklenen "Düzeltme eki (19A, 18 Aralık 2026)".

Ekte görev ağırlıklı tablo, tutarsızlık notu, yeniden üretme komutu ve çoklu optimum tablosu var.

## 3. 19B · Doğrulama ve ön kayıt (`verify`, `register`)

**Veri kimlikleri.** 13'ün manifest'i ile ön kayıt karşılaştırıldı; 48 parçanın karmaları yeniden hesaplandı.

| Kontrol | Sonuç |
|---|---|
| PPO-Full tohum 0 / 1 / 2 | `3bcf3f77…` / `9d5f88dd…` / `ba03b7c1…`; 13 ve ön kayıtla aynı |
| N4 | `f02cecbb…` |
| Bölme | 560 / 80 / 160 hedef; her hedef tek bölümde; durumların bölümü hedefinkiyle aynı; yeniden çekilmedi |
| Durum sayısı | 277.201 (194.243 eğitim, 34.021 durdurma, 48.937 iç doğrulama) |
| B etiketli | 55.235 (18.069 a1, 37.166 a0) |
| B′ etiketli / fazlası | 87.044 / +31.809; B etiketli olup B′'de etiketsiz satır 0 |
| Anlaşmazlıklarda erişilemez uzaklık | a0'da 0, a1'de 0 |

**Erişilemezlik kuralı:**

- 13'ün `b_prime_label` fonksiyonu −1 uzaklığını +∞ sayıyor: en uzak, hiçbir zaman sayıca en yakın değil.
- Doldurma kodu (−2) hiçbir öneriye denk gelmiyor; a1 her zaman aday sayısının içinde.
- Testte sentetik durumlarla sınandı (bkz. 7. bölüm).

**İki öneri.** H1 içinde:

- a0 = N4 sıralamasının birincisi;
- a1 = N4'ün ilk 10'unda Bilge benzerliği en yüksek aday, eşitlikte sıralamadaki ilk aday;
- anlaşma, a1 indeksinin 0 olmasıyla eşdeğer.

Doğrulama:

- 277.201 durumun hepsinde kayıtlı a1, yeniden hesaplanan a1 ile aynı.
- N4 puanları azalmayan sırada.
- Bilge en yüksek değerinde eşitlik 0 durumda var.
- N4'ün ilk iki puanı 44 durumda eşit. Bu a0'ı değiştirmiyor (a0 kayıtlı sıralamanın ilki), yalnız `lr_gap12` = 0.
- H6 ve H8 havuz referansları bu eylemlere girmiyor.

**Gözlem: v1'in sıralı 12 alanı** (`nav_env.FEATURES`, ham değerler):

1. `estimate`: 4. aşama başlık modelinin a0 için tahmini kalan uzaklığı; model tahmini, BFS değil
2. `lr_gap12`
3. `lr_gap_a0_a1`
4. `bilge_a0`
5. `bilge_a1`
6. `bilge_gap`
7. `a1_lr_rank`
8. `a0_bilge_rank`
9. `first_click`
10. `clicks`
11. `n_links`
12. `n_candidates`

- Her alan 13'ün N4, Bilge ve anahtar sütunlarından yeniden kuruldu. En büyük fark 3,7·10⁻⁷ (float32); sıra ve
  sayım alanları birebir aynı.
- Ölçeklenmemiş değerler kullanıldı. PPO'nun ölçeklemesi pozitif bölme ve log1p, ikisi de monoton; ağaç bölmelerini
  değiştirmez.
- **Gözleme girmeyenler:** kimlik, tohum, öğretmen eylemi, BFS uzaklığı, etiket, R1 ve R2.

**Ön kayıt** (`v2_local/19/settings.json`, `76d00176…`, 21:03:12). Eğitimden önce yazıldı; sonradan değişirse kod
çalışmayı reddediyor.

| Ayar | Değer |
|---|---|
| B ve B′ | LightGBM ikili sınıflandırıcı, aynı ayarlar. Faz 4 / N4 / 14 temel parametreleri: öğrenme oranı 0,05, 63 yaprak, yaprakta en az 100 satır, özellik oranı 0,9, bagging 0,8 / 1, L2 1,0, `seed = 0`, `deterministic`, 8 iş parçacığı |
| B ve B′ durdurma | En çok 3.000 tur; durdurma hedeflerinin ağırlıklı log kaybında 50 turluk erken durdurma |
| C | Her PPO tohumu için ayrı `DecisionTreeClassifier`: `max_depth = 3`, `random_state = 0`, gini, en iyi bölme, yaprakta en az 1 satır, sınıf ağırlığı yok. Derinlik dışında durdurma yok; durdurma bölümü kullanılmadı |
| Karar | a1 yalnız p > 0,5 ise; eşitlik ve altı a0 (beş model için) |
| İç doğrulama | Hiçbir ayar, eşik veya model seçimi iç doğrulamaya bakılarak yapılmadı |

**Ön kaydın açık bıraktığı ve burada sabitlenen noktalar:**

- LightGBM parametreleri (14 ile aynı aile);
- C'nin derinlik dışındaki ayarları;
- ağırlık ölçeği;
- C'nin saklama biçimi: pickle yok, taşınabilir JSON, kendi yükleyicisiyle okunuyor.

scikit-learn 1.9.1 proje ortamında kurulu ama `pyproject.toml`'da bildirilmiş bir bağımlılık değil. Bu yüzden testler
`importorskip` kullanıyor.

## 4. Etiketler ve ağırlıklar

**Etiket tanımları:**

- **B:** iki öneri farklı ve yalnız biri uzaklığı bir azaltıyorsa etiketli (a1 → 1, a0 → 0).
- **B′:** iki önerinin uzaklıkları farklıysa yakın olan etiketli; eşit uzaklık etiketsiz.
- **C_s:** tohum s'nin kendi anlaşmazlıklarındaki kendi eylemi.

| Bölüm | Anlaşmazlık | B etiketli (1 / 0) | B′ etiketli (1 / 0) | B′ fazlası | İkisi optimum | İkisi de optimum değil | Bunlardan eşit uzaklık | B′ eşit uzaklık |
|---|---:|---|---|---:|---:|---:|---:|---:|
| Eğitim | 172.773 | 38.420 (12.554 / 25.866) | 60.901 (20.813 / 40.088) | 22.481 | 13.453 | 120.900 | 98.419 | 111.872 (%64,8) |
| Durdurma | 30.663 | 6.209 | 9.990 | 3.781 | 2.246 | 22.208 | 18.427 | 20.673 |
| İç doğrulama | 42.933 | 10.606 (3.416 / 7.190) | 16.153 (5.333 / 10.820) | 5.547 | 3.590 | 28.737 | 23.190 | 26.780 |

**Eğitim kapsamı farkı.** B′, B'ye göre %58,5 daha fazla eğitim satırına sahip (60.901 / 38.420). Görev farkı küçük:
1.922 / 1.900.

- B′'nin fazlası, ikisi de optimum olmayan ama uzaklıkları farklı durumlar.
- "İkisi de optimum değil" durumların %81,4'ü (98.419 / 120.900) eşit uzaklıklı ve B′'de de etiketsiz.

**Ağırlıklar.** Her model ve bölüm için:

- önce o modelin geçerli etiketli satırları belirlendi;
- bir görevin bu satırları, toplam ağırlığı ölçeğe (SCALE) eşit olacak biçimde eşit paylaştırıldı;
- B ve B′'de görev, aynı başlangıç ve hedefin üç tohumdaki satırları birlikte; C_s'de yalnız o tohumun satırları;
- SCALE = modelin eğitim satırı / eğitim görevi. Eğitimde ortalama ağırlık 1; aynı ölçek durdurma bölümünde de
  kullanıldı.

Görev toplamlarının ölçekten en büyük sapması 1,1·10⁻¹³.

| Model | Ölçek | Etiketli görev: eğitim / durdurma / iç | Etiketsiz görev: eğitim / durdurma / iç | Eğitimde a1 payı: ham / ağırlıklı |
|---|---:|---|---|---|
| B | 20,22 | 1.900 / 287 / 528 | 340 / 33 / 112 | %32,7 / %42,1 |
| B′ | 31,69 | 1.922 / 294 / 534 | 318 / 26 / 106 | %34,2 / %41,4 |
| C0 | 26,77 | 2.129 / 305 / 601 | 111 / 15 / 39 | %74,3 / %62,1 |
| C1 | 27,14 | 2.129 / 305 / 601 | 111 / 15 / 39 | %70,7 / %60,5 |
| C2 | 27,24 | 2.129 / 305 / 601 | 111 / 15 / 39 | %61,7 / %58,9 |

- Bölümlerde toplam görev: 2.240 / 320 / 640.
- C'nin etiketsiz görevleri, her tohumda aynı olan "hiç anlaşmazlık yok" oyunları (13: 165 oyun).

## 5. Eğitim (`train`)

Tek eğitim koşusu 21:03:32'de yapıldı, toplam 2,0 sn.

| Model | Sonuç | Dosya | SHA-256 |
|---|---|---|---|
| B | 54 tur, durdurma log kaybı 0,5559 | `models/B.txt` | `1e57afb9…` |
| B′ | 49 tur, durdurma log kaybı 0,5565 | `models/B_prime.txt` | `dd3ee5b5…` |
| C0 | derinlik 3, 8 yaprak | `models/C0.json` | `c103bd40…` |
| C1 | derinlik 3, 8 yaprak | `models/C1.json` | `5405ff23…` |
| C2 | derinlik 3, 8 yaprak | `models/C2.json` | `ca4d013a…` |

**Özellik önemi:**

- B ve B′'de kazanca göre ilk sıralarda `lr_gap_a0_a1`, `bilge_a1`, `bilge_gap`, `estimate` ve `clicks` var.
- `n_candidates` hiç kullanılmadı.
- C ağaçlarının hepsi önce `lr_gap_a0_a1` ile bölünüyor; eşik 0,91–1,04. Küçük N4 farkı → a1. Sonra `clicks`
  (30–60 tık sonrası → a0), `n_links`, `bilge_gap` veya `lr_gap12`.
- Ağaç kuralları `training.json`'da.

**Yeniden yükleme denetimi:**

- Örnek satırlar: 48.937 iç doğrulama durumu ve 20.000 eğitim durumu (`default_rng(0)`).
- Her model diskten yüklendi; kararları bellekteki modelin kararlarıyla karşılaştırıldı. Beşinde de aynı.
- Olasılık farkı en çok: B ve B′'de 0; C'de 5·10⁻¹⁴.

## 6. İç doğrulama (`evaluate`)

**Kapsam ve ölçüler:**

- 160 iç doğrulama hedefi, 640 görev.
- Görev ağırlıklı oranda her görevin toplam ağırlığı 1.
- Bootstrap: iç doğrulama hedeflerinde 2.000 tekrar, tohum 0; modeller arasında aynı çekimler.
- Fark = model − en iyi sabit seçici, görev ağırlıklı.

**Bunlar sabit durumlarda ölçülen doğruluklardır, oyun performansı değildir.** Bir seçicinin kararları sonraki
durumları değiştirir. Bu tablolar oyundaki başarıyı veya SPL'yi göstermez.

### 6.1 B satırları (10.606 satır, 528 görev)

Bu satırlarda iki öneriden tam olarak biri optimum.

| Seçici | Doğruluk: ham | Doğruluk: görev ağırlıklı | Gerçek a0'da: ham / ağırlıklı | Gerçek a1'de: ham / ağırlıklı | a1 tahmin payı: ham / ağırlıklı | Her zaman a0'a göre (ağırlıklı) |
|---|---:|---:|---|---|---|---|
| B | 0,673 | **0,710** | 0,862 / 0,817 | 0,277 / 0,559 | %18,3 / %33,9 | **+12,46 [+7,32, +18,01]** |
| B′ | 0,673 | 0,699 | 0,894 / 0,842 | 0,208 / 0,496 | %13,9 / %29,8 | +11,37 [+6,39, +16,61] |
| Her zaman a0 | **0,678** | 0,585 | | | | |
| Her zaman a1 | 0,322 | 0,415 | | | | |

- a1'in doğru olduğu satır payı: ham %32,2, ağırlıklı %41,5.
- Görev ağırlıklı ölçüde en iyi sabit seçici a0.

**Karışıklık matrisleri** (satır = gerçek a0 / a1, sütun = tahmin a0 / a1):

- B ham: [[6.196, 994], [2.469, 947]]
- B görev ağırlıklı: [[252,2, 56,7], [96,6, 122,5]]
- B′ ham: [[6.426, 764], [2.707, 709]]
- B′ görev ağırlıklı: [[260,2, 48,7], [110,3, 108,8]]

**Kalan uzaklığa göre** (yalnız ham):

| d | Satır | B | B′ | Her zaman a0 | Her zaman a1 |
|---|---:|---:|---:|---:|---:|
| 2 | 1.089 | 0,635 | 0,600 | 0,387 | 0,613 |
| 3 | 3.778 | 0,616 | 0,613 | 0,633 | 0,367 |
| 4+ | 5.739 | 0,719 | 0,726 | 0,763 | 0,237 |

**Okuma.** Ham ve görev ağırlıklı sonuçlar ters yönde:

- Ham satırların çoğu (%54) d ≥ 4 durumlarında. Orada a0 daha sık doğru ve B her zaman a0'ın altında. Bu
  satırların büyük ölçüde kaybedilen, 100 tık süren oyunlardan gelmesi olası bir açıklama; bu alt kümede
  sınanmadı (*20A notu, 18 Aralık 2026:* nedensel ifade yumuşatıldı).
- Görev eşit sayıldığında az durumlu, kısa görevler ağırlık kazanıyor. B bu durumlarda a1'i çok daha sık doğru
  seçiyor: gerçek a1'de ağırlıklı isabet 0,559.
- Modeller ön kayıt gereği görev ağırlıklı eğitildi. Bu yüzden ağırlıklı ölçüde iyi, ham ölçüde zayıf olmaları
  beklenen bir durum.
- Hangisinin oyunda önemli olduğu ancak oyunla görülür.

### 6.2 B′ satırları ve B′'ye özgü ek satırlar

| Satırlar | Seçici | Ham | Görev ağırlıklı | Her zaman a0: ham / ağırlıklı | Her zaman a0'a göre (ağırlıklı) |
|---|---|---:|---:|---|---|
| B′ satırları (16.153, 534 görev) | B | 0,655 | 0,708 | 0,670 / 0,597 | +11,09 [+6,11, +16,39] |
| | B′ | 0,657 | 0,698 | | +10,08 [+5,35, +15,18] |
| Yalnız B′'nin etiketlediği (5.547) | B | 0,620 | 0,614 | 0,654 / 0,653 | −3,90 [−12,47, +4,80] |
| | B′ | 0,626 | 0,594 | | −5,90 [−13,56, +2,53] |

Ek satırlardaki karışıklık matrisleri:

- B′ ham: [[3.160, 470], [1.603, 314]]
- B ham: [[3.034, 596], [1.514, 403]]

**Okuma:**

- Ek etiketler B′'yi kendi satırlarında da B'nin önüne geçirmedi.
- "İkisi de optimum değil ama uzaklıklar farklı" satırlarında iki model de her zaman a0'ı geçemiyor.
- Bu etiket türü sabit gözlemlerden zor öğreniliyor; ya da a0 bu durumlarda yapısal olarak daha sık yakın. 19'da
  ayrılmadı.
- Plan gereği B′ − B farkı yalnız etiket kalitesine bağlanmamalı: eğitim kapsamı da değişti (+%58,5 satır).

### 6.3 C ağaçları (her ağaç kendi tohumunun iç doğrulama anlaşmazlıklarında)

| Ağaç | Satır | Öğretmenle uyum: ham / ağırlıklı | Çoğunluk sınıfı | Çoğunluk: ham / ağırlıklı | Çoğunluğa göre (ağırlıklı) | Öğretmen a0'da uyum: ham / ağırlıklı | Öğretmen a1'de uyum: ham / ağırlıklı |
|---|---:|---|---|---|---|---|---|
| C0 | 14.180 | 0,867 / **0,912** | a1 | 0,741 / 0,603 | +30,94 [+27,08, +35,20] | 0,528 / 0,840 | 0,985 / 0,960 |
| C1 | 14.315 | 0,861 / **0,910** | a1 | 0,717 / 0,598 | +31,24 [+27,49, +35,18] | 0,728 / 0,881 | 0,914 / 0,930 |
| C2 | 14.438 | 0,804 / **0,876** | a1 | 0,618 / 0,578 | +29,84 [+26,50, +33,47] | 0,590 / 0,773 | 0,936 / 0,952 |

**Karışıklık matrisleri** (ham; satır = öğretmen a0 / a1):

- C0: [[1.942, 1.733], [160, 10.345]]
- C1: [[2.951, 1.103], [888, 9.373]]
- C2: [[3.254, 2.259], [574, 8.351]]

- Çoğunluk sınıfı, eğitimin ağırlıklı çoğunluğu: üç tohumda da a1.
- **Çapraz uyum** (ham, tohum ayrımı denetimi):
  - C0, öğretmen 1 ile 0,831, öğretmen 2 ile 0,723;
  - C1, öğretmen 0 ile 0,878, öğretmen 2 ile 0,785;
  - C2, öğretmen 0 ile 0,829, öğretmen 1 ile 0,808.

  Her ağaç kendi öğretmenine en yakın.
- **Zayıf nokta:** öğretmenin a0 seçtiği satırlar, özellikle ham ölçüde. Örneğin C0'da 0,528. Bunların uzun oyunların
  geç tıkları olması olası; sınanmadı (*20A notu, 18 Aralık 2026:* nedensel ifade yumuşatıldı).

## 7. Testler ve statik denetim

`tests/test_nav_selectors.py`, 10 yeni test:

| Test | Sınanan |
|---|---|
| Etiket maskeleri, eşit uzaklık ve erişilemezlik | Tek optimum, iki optimum, ikisi de değil, eşit uzaklık, a0 / a1 / ikisi erişilemez, anlaşma satırı; B ⊆ B′ |
| Tohum ayrımı | Her C maskesi yalnız kendi tohumu; anlaşma (−1) yok |
| Görev ağırlıkları | Görev toplamları eşit; ölçek = eğitim satırı / görev; etiketsiz satır ağırlığı 0; diğer bölümde aynı ölçek |
| Hedef ayrıklığı | Her hedef tek bölüm; karışık bölüm yakalanıyor |
| Gözlem sırası | 12 alan v1 sırasında; başka genişlik reddediliyor |
| Öneri kuralı | Bilge eşitliğinde sıralamadaki ilk aday; aday sayısı dışı yok sayılıyor |
| Karar eşiği | p = 0,5 → a0; p > 0,5 → a1 |
| Taşınabilir ağaç | JSON'dan yüklenen ağaç sklearn ile aynı olasılık ve kararı veriyor |
| LightGBM kaydetme ve yükleme | Aynı kararlar |
| Kayıtlı beş model | Diskten tekrar yüklemede aynı kararlar. Yerel veri yoksa atlanır |

**Komutlar ve sonuçlar:**

```
.venv\Scripts\python.exe -m pytest -q tests/test_nav_selectors.py tests/test_nav_as6_task.py tests/test_nav_as6.py tests/test_nav_training_states.py
.venv\Scripts\python.exe -m ruff check src/nav_selectors.py src/nav_as6_task.py tests/test_nav_selectors.py tests/test_nav_as6_task.py
```

- **31 test geçti:** 10'u 19B, 2'si 19A (`tests/test_nav_as6_task.py`), gerisi 18B ve 13'ün testleri.
- Ruff temiz.
- Geniş test komutu çalıştırılmadı.

## 8. Komutlar, süreler ve kimlikler

```
cd src
..\.venv\Scripts\python.exe -m nav_as6_task               # 19A
..\.venv\Scripts\python.exe -m nav_selectors verify
..\.venv\Scripts\python.exe -m nav_selectors register
..\.venv\Scripts\python.exe -m nav_selectors train
..\.venv\Scripts\python.exe -m nav_selectors evaluate
```

**Süreler:** `verify` 2,3 sn, `train` 2,0 sn, `evaluate` 2,1 sn. 1 süreç, CPU; 2,9 GB boş bellekle başlandı.

**Koşu geçmişi:**

- `verify` üç kez çalıştı:
  - ilki bir indeksleme hatasıyla bellek ayıramadı ve hiçbir şey yazmadı;
  - ikincisi `verify.json`'u yazdı;
  - üçüncüsü son kodla, dosyayı ezmeden kayıtlı içeriği zaman dışında birebir üretti.
- `train` ve `evaluate` birer kez çalıştı.

**Kod sürümleri.** `nav_selectors.py` oturum içinde iki kez değişti; `plan()` içeriği hiç değişmedi.

| Kayıt | Kod karması | Sonraki değişiklik |
|---|---|---|
| `settings.json` | `b6115103…` | Yeniden yükleme denetimi, bellekteki ve diskteki modeli karşılaştıracak biçimde yeniden yazıldı. Eğitimden önce |
| `training.json`, `inner_validation.json` | `d004f7ea…` | `target_parts` yardımcısı ayrıldı; `verify` artık kayıtlı dosyayı ezmiyor |
| Son dosya | `4f1c9b40…` | — |

**Çıktılar** (`data/interim/trwiki/20261001/nav/v2_local/19/`):

| Dosya | SHA-256 |
|---|---|
| `as6_task_weighted.json` (19A) | `e1ce8b85…` |
| `verify.json` | `369a05d0…` |
| `settings.json` | `76d00176…` |
| `training.json` | `7eda18c8…` |
| `inner_validation.json` | `f6f1e93c…` |
| `models/B.txt`, `B_prime.txt`, `C0.json`, `C1.json`, `C2.json` | 5. bölümde |
| `train_log.txt`, `evaluate_log.txt` | Konsol çıktıları |

**Girdiler:** 13'ün `manifest.json` ve `sample.npz` dosyaları ve karması manifest'le eşleşen 48 parça.

**Kod dosyaları:**

| Dosya | SHA-256 |
|---|---|
| `src/nav_selectors.py` | `4f1c9b40…` |
| `src/nav_as6_task.py` | `f6f66e1a…` |
| `tests/test_nav_selectors.py` | `48e12508…` |
| `tests/test_nav_as6_task.py` | `a2d16391…` |

## 9. Dosyalar

**Bu oturumda yeni:**

- `src/nav_as6_task.py`
- `tests/test_nav_as6_task.py`
- `src/nav_selectors.py`
- `tests/test_nav_selectors.py`
- `docs/navigasyon-v2-oturumlar/19-p4-seciciler.md`

**Bu oturumda düzenlenen:** `docs/navigasyon-v2-oturumlar/18B-p3-as6.md`. 18B'nin kendi raporu, hâlâ izlenmiyor;
yalnız "19A" diye işaretli kısımlar bu oturumun.

**Önceden kalan, bu oturuma ait olmayan:**

- `tests/test_nav_as6.py` (18B'den, izlenmiyor);
- `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md` (değişik);
- `docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf` (kullanıcının, commit edilmeyecek).

## 10. Commit önerisi (yalnız öneri)

```
Correct the 18B report with a task-weighted check and train the B, B' and C selectors (P4.1, session 19)
```

**Önerilen dosyalar:**

- `src/nav_as6_task.py`
- `tests/test_nav_as6_task.py`
- `src/nav_selectors.py`
- `tests/test_nav_selectors.py`
- `docs/navigasyon-v2-oturumlar/19-p4-seciciler.md`
- `docs/navigasyon-v2-oturumlar/18B-p3-as6.md` (18B raporu ve 19A düzeltmeleri; `e965728`'e girmemişti)
- `tests/test_nav_as6.py` (18B testi; `e965728`'e girmemişti)

Veri ve model önerilmiyor. 10 raporundaki değişiklik ve kullanıcının iki dosyası dışarıda kalmalı.

## 11. Codex incelemesi

**İncelenecek:** bu rapor, `src/nav_selectors.py` ve `docs/navigasyon-v2-oturumlar/18B-p3-as6.md`'deki 19A
düzeltme eki.

**En önemli bulgu: B'nin sabit durum doğruluğu ölçüye göre yön değiştiriyor.**

- Görev ağırlıklı ölçüde her zaman a0'dan +12,5 puan iyi [+7,3, +18,0].
- Ham ölçüde biraz kötü: 0,673'e karşı 0,678. d = 3 ve 4+ katmanlarında ham olarak her zaman a0'ın altında.
- B′'nin ek etiketleri B'yi geçmiyor; ek satırlarda iki model de her zaman a0'ın altında.
- 20'nin seçim oyunları bu sabit durum sonuçlarının oyuna taşınıp taşınmadığını gösterecek.

**Codex şunlara bakmalı:**

- **Ağırlık birimi.** Görev: B / B′'de üç tohum birlikte, C'de tek tohum. Ölçeğin iç doğrulamada değil, eğitimde
  belirlenmesi.
- **Öneri kuralı.** `proposals` fonksiyonunun motorun Bilge eşitlik kuralıyla aynı olması.
- **Gözlem.** Ham (ölçeklenmemiş) 12 alanın kullanımı; `estimate`'in BFS değil model tahmini olması.
- **C'nin taşınabilir yükleyicisi.** `tree_proba` fonksiyonunun sklearn'deki "≤ eşik → sol" kuralı ve NaN
  reddi. Eğitim durumlarında NaN yok; oyun sırasında da beklenmiyor.
- **scikit-learn.** Proje bağımlılıklarına eklenmeli mi? Kullanıcı kararı.

**Kullanıcı kararı gerekenler:**

- B′'nin zayıf ek satır sonucu raporda yalnız bulgu olarak duruyor. Ön kayıt gereği B′ seçim oyunlarına yine
  girecek.
- 19A'daki −1,52 / −1,51 farkı yalnız yuvarlama: kesin değer −1,514687569 (*20A notu, 18 Aralık 2026:* düzeltildi).

**19 burada bitti.** 20 için kod, veri hazırlığı, deneme oyunu veya toplu değerlendirme başlatılmadı. 20 yalnız
kullanıcının açık onayı ve ayrı 20 promptuyla başlar.
