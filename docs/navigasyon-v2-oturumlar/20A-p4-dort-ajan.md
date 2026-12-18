# 20A · P4 · Dört ajan ve B′ oyun karşılaştırması · devir raporu

18 Aralık 2026 · Oturum 21:15–21:47 · Dal `nav/v2`, HEAD `2f88e7a` · Yalnız CPU

**Oturum durumu: TAMAMLANDI.**

**Ana sonuçlar:**

- **19 kapatıldı.** B'nin ham doğruluğu 0,673'e düzeltildi, 19A yuvarlaması (−1,51) ve uzun oyun açıklaması
  düzeltildi. scikit-learn `rl` grubuna eklendi. 19 kayıtları, 13 bölmesi, N4, Bilge, G1, A ve üç D kaydının
  kimlikleri doğrulandı; A ve D'den 100'er oyunluk örnek kayıtla birebir aynı oynandı.
- **Ortak durumlar (13 iç doğrulama).** B, D'nin kendi rotalarındaki tek doğru öneri satırlarında D'den görev
  ağırlıklı +6,42 puan daha doğru [+2,27, +10,32]. Fark katmana göre yön değiştiriyor: d = 2'de −8,65, d ≥ 4'te
  +19,27 puan.
- **Seçim oyunları.** B, B′, C0, C1 ve C2 3.200'er görev oynadı: 16.000 yeni oyun, 28.800 kayıt.
  - **Ana karşılaştırma D − B, SPL: +0,0014 [−0,0061, +0,0088].** Aralık sıfırı içeriyor. Fark çıkmaması
    eşdeğerlik kanıtı değildir.
  - **Başarıda D önde: +1,94 puan [+1,01, +2,92].** Optimal@0'da −0,69 [−1,63, +0,21], Optimal@1'de −0,11; ağır
    sapmada fark yok.
  - B'nin ortak durumlardaki +6,42 puanlık tek adım avantajı oyunlarda SPL üstünlüğüne dönüşmedi. D'nin başarı
    farkı daha çok optimumdan saptıktan sonra kazanılan oyunlarda görülüyor (betimsel).
  - **C, D'yi yakından izliyor:** SPL +0,0019 [−0,0010, +0,0048], başarı +0,31 [−0,31, +0,93].
  - **B′ ek etiketlerden kazanç sağlamadı:** B′ − B SPL −0,0017 [−0,0065, +0,0029], başarı +0,41 [−0,56, +1,31].
  - **v1 sonucu aynı ölçüm koduyla yeniden elde edildi:** D − A SPL +0,0644 [+0,0513, +0,0777].
- Seçim sonuçları betimseldir. Yeni eğitim, RL, teyit veya test yok; 20B, 20C, 20D ve 21 başlatılmadı.

## 1. Başlangıç

- Dal `nav/v2`, HEAD `2f88e7a`. Kullanıcı 19'u bu commit'le kaydetti; 18B'nin eksik iki dosyası da içinde.
- **Önceden kalan, bu oturuma ait olmayan değişiklikler:**
  - `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md` (değişik);
  - kullanıcının izlenmeyen iki dosyası: `docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`.
- Kullanıcı süre sınırı koymadı ("Oturum süresi sorunumuz yok").

## 2. 19'un kapatılması

### 2.1 Rapor düzeltmeleri

Her düzeltme "*20A notu, 18 Aralık 2026*" diye işaretlendi; yalnız gereken cümleler değişti. R2 açılmadı.

- **B'nin ham doğruluğu.** Karışıklık matrisinden 7.143 / 10.606 = 0,6734867; üç ondalıkta **0,673**. 19 raporunda
  özet, 6.1 tablosu ve son inceleme bölümünde 0,674 yazıyordu. Bu, dört ondalıklı 0,6735'in yeniden yuvarlanmasından
  kalan bir hataydı. Üç yer de düzeltildi. Diğer ham değerler matrislerden yeniden hesaplandı, hepsi doğru.
- **19A yuvarlaması.** Kesin değer −1,514687569, doğru yuvarlaması −1,51. Önceki kontrol değeri −1,52 aynı değerin
  farklı yuvarlanmış biçimi; ölçüm farkı yok. 19 ve 18B raporlarındaki "tutarsızlık / çözülmemiş" ifadeleri
  kaldırıldı.
- **Uzun oyunlar.** Çok ziyaretli uzun oyunların sonuca katkısı 19 ve 18B raporlarında artık "olası açıklama,
  sınanmadı" olarak yazıyor. 19'daki iki nedensel ifade ("geliyor", "geç tıkları") yumuşatıldı.

### 2.2 scikit-learn bağımlılığı

- `pyproject.toml`'daki isteğe bağlı `rl` (eğitim) grubuna `scikit-learn>=1.9.1` eklendi; açıklama satırı C
  ağaçlarının bu sürümle eğitildiğini ve oyunların JSON kopyasını kullandığını söylüyor.
- Kurulu sürüm paket üst verisinden doğrulandı: `scikit_learn-1.9.1.dist-info`, `importlib.metadata` 1.9.1.
- TOML `tomllib` ile okundu, 15 bağımlılığın hepsi `packaging.requirements` ile ayrıştırıldı ve kurulu 1.9.1 yeni
  koşulu sağlıyor. Paket kurulmadı ve güncellenmedi.

### 2.3 Kayıt ve kimlik denetimi (`check`, 65 sn)

| Denetim | Sonuç |
|---|---|
| 19 `settings.json` / `training.json` / `inner_validation.json` / `verify.json` | `76d00176…` / `7eda18c8…` / `f6f1e93c…` / `369a05d0…`; rapordakiyle aynı |
| 19 zinciri | `training.json` ayar karmasını, `inner_validation.json` eğitim karmasını doğru gösteriyor |
| 19 modelleri (5) | Dosya karmaları `training.json` kayıtlarıyla aynı |
| 19 kod sürümleri | Ayar `b6115103…`, eğitim ve iç doğrulama `d004f7ea…`, güncel `nav_selectors.py` `4f1c9b40…`; 19 raporundaki üç sürümle aynı |
| 13 bölmesi | `sample.npz` `eb60c004…`, `manifest.json` `5f129a65…`; 560 / 80 / 160 hedef, her hedef tek bölümde |
| N4 ve PPO-Full | `f02cecbb…`; `3bcf3f77…` / `9d5f88dd…` / `ba03b7c1…`; `checkpoint_choice.json` `4b691647…` |
| Bilge vektörleri | Başlık `8e36f893…`, giriş `b7e88815…`; 18B kaydıyla aynı |
| 4. aşama modeli (`estimate`) | `title.txt` `824569a8…`, `intro.txt` `4d414015…`, `meta.json` `d2957614…`. Önceki kayıtlarda karması yok; ilk kez kaydedildi, davranışı aşağıdaki yeniden oynatmayla doğrulandı |
| Seçim kümesi | `sets_v1/selection.npz` `5cfd7ce3…`; 3.200 görev, 800 hedef, her hedefte her katmandan bir görev |
| G1 | k = 10, bütçe 100, geri dönüş ve göz atma yok |

**A ve D kayıtları.** Önceki oturumlarda bu dosyaların karması kaydedilmemişti; ilk kez kaydedildi:

| Kayıt | SHA-256 | İçerik denetimi |
|---|---|---|
| `pre_rl_v1/selection/a0_games.npz` | `75f3d665…` | Görev kimlikleri, hedefler ve d₀ seçim kümesi sırasıyla aynı |
| `pre_rl_v1/selection/a0_decisions.npz` | `64aa4af7…` | 105.722 durum = tıklar − otomatik hedef tıkları = karar toplamı |
| `ppo_pilot_v1/selection/seed0_full.npz` | `118cac6e…` | 92.804 durum; 82.187 politika satırı = anlaşmazlık = politika adımı |
| `ppo_pilot_v1/selection/seed1_full.npz` | `5bd4d7ef…` | 90.894 durum; 80.943 |
| `ppo_pilot_v1/selection/seed2_full.npz` | `6b62bbc6…` | 90.519 durum; 80.274 |
| `route_audit_v1/replay.npz` | `431fbd2e…` | D'nin bütün durumları (274.217) |

**Yeniden oynatma örneği.** İlk 25 seçim hedefinin 100 görevi oynatıldı.

- A: 20A motoru (NavCore ve 13'ün kaydedicisi) ile her zaman a0. Sonuç, tık ve bütün durumlar (oyun, tık,
  anlaşma) eski kayıtla aynı. Eski A kaydı başka bir motorla (`nav_game.play`) üretilmişti; iki motor bu örnekte aynı.
- D: üç tohumun her biri `nav_ppo._eval_chunk` ile. Oyun satırları ve bütün karar satırları bit düzeyinde aynı.

**Model yükleyici.** 20A'da her işçi modelleri bir kez yüklüyor. 13'ün iç doğrulama anlaşmazlıklarından sabit
2.000 satırda (`default_rng([20261218, 20])`) beş modelin olasılıkları 19 yükleyicisiyle (`nav_selectors.predict`)
karşılaştırıldı: karar farkı 0, olasılık farkı 0.

## 3. Ortak durumlarda B ile PPO (`common`)

**Kapsam.** 13'ün iç doğrulama bölümü ve 19 modelleri; seçim oyunlarına dokunulmadı, yeni oyun yok.

- Satırlar: iki öneri farklı ve tam biri kalan uzaklığı bir azaltıyor (19'un B satırları).
- D: satırın kendi tohumunun kayıtlı kararı. Öğretmen eylemi, gerçek uzaklık ve rota yalnız etiket ve tanı.
- Görev ağırlıklı: aynı görevin üç tohumdaki satırları birlikte, her görev 1.
- Bootstrap: 160 iç doğrulama hedefinin hepsi çekiliyor, 2.000 tekrar, tohum 0; görev paydası her çekilişte yeniden
  kuruluyor. Boş tekrar hiçbir alt kümede yok.

**Bu sabit durumlar D'nin rotalarından geliyor.** Tek adım doğruluğundan oyun üstünlüğü veya uzun vadeli planlama
sonucu çıkarılmaz. Fark yönü burada önceki incelemeyle uyum için B − D; seçim oyunlarının ana karşılaştırması
D − B.

| Alt küme | Hedef | Görev | Satır | a0 | a1 | B | B′ | D | B − D [%95 GA] | B − a0 [%95 GA] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Genel | 153 | 528 | 10.606 | 0,585 | 0,415 | **0,710** | 0,699 | 0,645 | **+6,42 [+2,27, +10,32]** | +12,46 [+7,32, +18,01] |
| Kalan d = 2 | 97 | 313 | 1.089 | 0,347 | 0,653 | 0,643 | 0,621 | **0,730** | −8,65 [−16,53, −0,13] | +29,56 [+17,86, +41,32] |
| Kalan d = 3 | 136 | 378 | 3.778 | 0,610 | 0,390 | 0,651 | 0,631 | 0,637 | +1,39 [−4,39, +7,04] | +4,04 [−2,18, +10,28] |
| Kalan d ≥ 4 | 104 | 233 | 5.739 | **0,799** | 0,201 | 0,756 | 0,757 | 0,563 | +19,27 [+12,82, +25,67] | −4,32 [−8,33, −0,90] |
| İlk tık | 102 | 149 | 447 | 0,745 | 0,255 | 0,832 | 0,846 | 0,770 | +6,26 [+0,23, +12,10] | +8,72 [+2,04, +15,53] |
| Optimum önek | 139 | 285 | 1.012 | 0,674 | 0,326 | 0,781 | 0,791 | 0,709 | +7,20 [+2,76, +11,73] | +10,68 [+3,80, +17,70] |

Doğruluklar görev ağırlıklı; farklar yüzde puan. Kapsamlar örtüşüyor.

- **İlk tık:** tık sayacı 0 olan karar.
- **Optimum önek:** karar öncesinde tık + kalan d = d₀.

**Ham doğruluklar ve a1 tercihi** (aynı satırlar):

| Alt küme | a0 | B | B′ | D | Ham B − D | a1 tercihi: B / B′ / D |
|---|---:|---:|---:|---:|---:|---|
| Genel | 0,678 | 0,673 | 0,673 | 0,487 | +18,63 | %18,30 / %13,89 / %67,57 |
| d = 2 | 0,387 | 0,635 | 0,600 | 0,676 | −4,04 | %51,7 / %47,2 / %72,5 |
| d = 3 | 0,633 | 0,616 | 0,613 | 0,512 | +10,40 | %21,2 / %14,5 / %67,2 |
| d ≥ 4 | 0,763 | 0,719 | 0,726 | 0,435 | +28,35 | %10,1 / %7,2 / %66,9 |
| İlk tık | 0,745 | 0,832 | 0,846 | 0,770 | +6,26 | %20,8 / %19,5 / %25,3 |
| Optimum önek | 0,693 | 0,781 | 0,794 | 0,717 | +6,32 | %28,6 / %27,3 / %38,4 |

**Görev ağırlıklı diğer farklar:**

| Alt küme | B′ − D | B′ − B | D − a0 |
|---|---|---|---|
| Genel | +5,34 [+0,94, +9,56] | −1,08 [−3,54, +1,39] | +6,04 [−1,07, +13,16] |
| d = 2 | −10,85 [−19,85, −1,66] | −2,20 [−8,35, +3,83] | +38,21 [+23,71, +51,92] |
| d = 3 | −0,58 [−7,09, +6,05] | −1,97 [−5,61, +1,47] | +2,66 [−6,66, +12,20] |
| d ≥ 4 | +19,41 [+12,64, +25,95] | +0,14 [−1,55, +1,74] | −23,60 [−31,36, −15,99] |
| İlk tık | +7,61 [+2,14, +13,38] | +1,34 [−2,24, +5,22] | +2,46 [−5,37, +9,66] |
| Optimum önek | +8,18 [+3,42, +12,85] | +0,98 [−2,13, +3,96] | +3,48 [−4,43, +11,48] |

**Kontrol değerleriyle karşılaştırma.** Satır ve görev sayıları ile şu değerler önceki incelemeyle aynı:
B − a0 +12,46; B − D +6,42 [+2,27, +10,32]; d = 2 / 4+ −8,65 / +19,27; ilk tık / önek +6,26 / +7,20; a1 tercihi
%18,30 / %67,57.

Tek fark d = 3 hücresinde: kesin değer +1,3854, iki ondalıkla +1,39; kontrolde +1,38 yazıyordu. Bu yuvarlama dışı
bir fark değil; sonuç kontrole uydurulmadı.

**Okuma.**

- B, D'nin kendi rotalarındaki tek doğru öneri satırlarında D'den görev ağırlıklı olarak daha doğru.
- Fark katmana göre yön değiştiriyor:
  - d = 2'de D daha iyi (−8,65). D bu satırlarda a1'i %72 seçiyor ve d = 2'de a1 daha sık doğru.
  - d ≥ 4'te B çok daha iyi (+19,27). Orada a0 daha sık doğru, ama D yine %67 a1 seçiyor.
- D'nin a1 tercihi kalan uzaklıktan neredeyse bağımsız (%67–72). B'ninki uzaklık arttıkça düşüyor (%52 → %10).
- Bu bir tek adım doğruluğudur. D'nin d ≥ 4'teki "yanlış" seçimlerinin oyundaki sonucu ancak oyunla görülür.

## 4. Oyun motoru ve kayıt güvenliği

**Ön kayıt.** `v2_local/20A/plan.json` (`716cd8d1…`, 21:25), denetim kaydı ve kod karmasıyla birlikte oyunlardan
önce yazıldı. Ajanlar, motor, gözlem, eşik, 19 model karmaları, parça planı, sürdürme kuralı, ölçütler ve bootstrap
bu dosyada sabit; plan değişirse `play` ve `report` çalışmıyor.

**Motor.**

- `nav_env.NavCore`, D'nin değerlendirmesiyle (`nav_ppo._eval_chunk`) aynı: R0, G1, H1, k = 10, bütçe 100.
- Ziyaret edilmiş bağlantılar eleniyor, hedef görününce otomatik tıklanıyor.
- a0 = N4 birincisi; a1 = aynı ilk 10'da en yüksek Bilge başlık benzerliği, eşitlikte N4 sırasında ilk olan.
- Öneriler aynıysa karar sayılmadan ilerleniyor. H6 ve H8 bu kıyasta yok.
- Gözlem: `nav_env.FEATURES` sırasıyla 12 ham R0 alanı. `estimate` 4. aşamanın tahmini.
- Sonlu olmayan bir alan oyunu durduruyor; hiçbir alan sessizce doldurulmadı. 409.724 kararın hiçbirinde böyle bir
  alan çıkmadı.
- Gerçek uzaklık yalnız 13'ün kaydedicisinde etiket olarak hesaplanıyor; kararda, alt küme filtresinde veya erken
  durdurmada kullanılmıyor. Kaydedicinin R1 alanları için boş bir giriş dizini verildi; R1 verisi okunmadı.
- B ve B′: p(a1) > 0,5 → a1. C_s: kendi tohumunun JSON ağacı. Her işçi modelleri bir kez yüklüyor (işçi başına
  0,015 sn); iç döngüde yükleme yok.
- Her parçada denetlenenler: görev ve sürüm anahtarları; politika adımı = anlaşmazlık satırı = olasılık sayısı;
  her kararın p > 0,5 kuralına uyması.

**A ve D yeniden oynatılmadı.** Ana kıyas ve rota analizi eski kayıtlardan kuruldu:

- A için `a0_games` ve `a0_decisions` (bütün durumlar, etiketleriyle);
- D için `seed*_full` ve `route_audit_v1/replay.npz` (bütün durumlar, öneri doğruluğu ve ilk 10 göstergesiyle).

Eksik alan yok.

**Parçalar:**

- Parça = 50 hedef × 4 görev; ajan başına 16, toplam 80.
- Her parça önce geçici dosyaya yazıldı, sonra atomik olarak yerine taşındı; ardından manifest güncellendi.
- Sürdürme kuralı:
  - manifest'te karması tutan parça tekrar oynanmaz;
  - manifest'te olmayan bir dosya denetlenip "adopted" olarak eklenir;
  - karması değişmiş bir parça koşuyu durdurur.
- Kural sahte bir yürütücüyle test edildi. Gerçek koşuda kesinti olmadı; benimsenen parça yok.
- Rapor aşaması 80 parçanın hepsini ve 16.000 oyunun her görevde bir kez bulunmasını denetledi.

**Testler** (`tests/test_nav_four_agents.py`, 13 test):

- kayıp ölçütleri ve ağır sapma;
- görev içi sürüm ortalaması ve eşit katman ağırlığı;
- ortak bootstrap çekilişleri;
- hedef eşlemesi ve sıfır payda (boş tekrar);
- ortak galibiyet;
- optimumun ilk kaybı: sınıflar, önek, otomatik kararlar;
- parça planı ve anahtar denetimi;
- eşik ve sonlu olmayan alan;
- küçük grafta motor: karar, tek aday ile otomatik hedef, Bilge eşitliğinin anlaşma sayılması, 100. tıkta kazanma
  ve 101. tıkta bütçe kaybı;
- kesintiden sürdürme.

## 5. Ana oyun karşılaştırması (seçim, betimsel)

**Ölçütler.** Her oyunda:

- S: hedefe ulaşma;
- d₀: başlangıç uzaklığı;
- L: otomatik hedef tıkı dahil tık sayısı.

Tanımlar:

- SPL = S × d₀ / max(d₀, L);
- Optimal@0 = S ve L = d₀;
- Optimal@1 = S ve L ≤ d₀ + 1;
- ağır sapma = kayıp ya da 10'dan fazla ek tıkla galibiyet.

Kayıplar ilk dört ölçütte 0.

**Toplama ve bootstrap:**

- Üç sürümlü ajanlarda (C, D) önce görev içinde ortalama alındı.
- d₀ = 2, 3, 4, 5+ katmanları eşit ağırlıklı.
- 800 hedef, dört görevi ve bütün ajanlarıyla birlikte yeniden örneklendi: ortak çekilişler, 2.000 tekrar, tohum 0,
  yüzdelik %95 aralık.

### 5.1 Ajanlar

| Ajan | Başarı | SPL | Optimal@0 | Optimal@1 | Ağır sapma |
|---|---|---|---|---|---|
| A (N4) | 0,780 [0,751, 0,808] | 0,4406 [0,4151, 0,4657] | 0,212 | 0,348 | 0,438 |
| B | 0,793 [0,766, 0,822] | 0,5035 [0,4786, 0,5279] | **0,268** | **0,411** | 0,364 |
| B′ | 0,797 [0,770, 0,825] | 0,5018 [0,4772, 0,5255] | 0,263 | 0,408 | 0,364 |
| C (3 tohum) | 0,809 [0,783, 0,835] | 0,5030 [0,4780, 0,5271] | 0,258 | 0,407 | 0,365 |
| D (3 tohum) | **0,813** [0,788, 0,839] | **0,5049** [0,4795, 0,5290] | 0,262 | 0,410 | 0,363 |

**Tek tek tohumlar:**

| Sürüm | Başarı | SPL | Optimal@0 | Optimal@1 | Ağır sapma |
|---|---:|---:|---:|---:|---:|
| C0 | 0,807 | 0,5025 | 0,258 | 0,405 | 0,367 |
| C1 | 0,814 | 0,5052 | 0,264 | 0,412 | 0,362 |
| C2 | 0,807 | 0,5013 | 0,252 | 0,404 | 0,365 |
| D0 | 0,807 | 0,5022 | 0,258 | 0,404 | 0,368 |
| D1 | 0,816 | 0,5082 | 0,265 | 0,415 | 0,358 |
| D2 | 0,815 | 0,5044 | 0,261 | 0,410 | 0,364 |

**Başlangıç katmanına göre SPL** (d₀ = 2 / 3 / 4 / 5+):

| Ajan | SPL |
|---|---|
| A | 0,416 / 0,425 / 0,453 / 0,469 |
| B | 0,515 / 0,487 / 0,500 / 0,512 |
| B′ | 0,510 / 0,481 / 0,502 / 0,514 |
| C | 0,506 / 0,489 / 0,503 / 0,514 |
| D | 0,509 / 0,492 / 0,502 / 0,516 |

Diğer ölçütlerin katman değerleri `results.json`'da.

### 5.2 Farklar

Değerler yüzde puan (SPL × 100); parantez içi %95 GA, sonra katman değerleri (d₀ = 2 / 3 / 4 / 5+).

| Fark | Başarı | SPL | Optimal@0 | Optimal@1 | Ağır sapma |
|---|---|---|---|---|---|
| **D − B** | **+1,94 [+1,01, +2,92]**; +1,0 / +2,2 / +2,3 / +2,3 | **+0,14 [−0,61, +0,88]**; −0,5 / +0,5 / +0,2 / +0,4 | −0,69 [−1,63, +0,21] | −0,11 [−1,19, +0,96] | −0,07 [−1,51, +1,40] |
| D − C (aynı tohum) | +0,31 [−0,31, +0,93] | +0,19 [−0,10, +0,48] | +0,35 [−0,09, +0,81] | +0,27 [−0,24, +0,78] | −0,14 [−0,64, +0,35] |
| D − A | +3,28 [+1,88, +4,70] | +6,44 [+5,13, +7,77] | +4,94 [+3,35, +6,52] | +6,17 [+4,22, +8,18] | −7,42 [−9,60, −5,30] |
| B − A | +1,34 [+0,03, +2,63] | +6,29 [+5,06, +7,57] | +5,62 [+4,06, +7,25] | +6,28 [+4,38, +8,25] | −7,34 [−9,16, −5,50] |
| C − A | +2,97 [+1,60, +4,32] | +6,24 [+4,98, +7,57] | +4,58 [+3,04, +6,13] | +5,90 [+3,98, +7,95] | −7,28 [−9,45, −5,20] |
| B′ − B | +0,41 [−0,56, +1,31] | −0,17 [−0,65, +0,29] | −0,50 [−1,09, +0,03] | −0,31 [−1,00, +0,38] | +0,00 [−0,84, +0,81] |

**Tohum bazında:**

| Fark | Başarı | SPL | Optimal@0 |
|---|---|---|---|
| D0 − B | +1,38 [+0,22, +2,41] | −0,13 [−0,91, +0,64] | −1,00 [−1,94, −0,06] |
| D1 − B | +2,25 [+1,19, +3,34] | +0,47 [−0,30, +1,20] | −0,31 [−1,28, +0,62] |
| D2 − B | +2,19 [+1,16, +3,31] | +0,09 [−0,70, +0,87] | −0,75 [−1,75, +0,19] |
| D0 − C0 | −0,03 [−0,97, +0,84] | −0,03 [−0,42, +0,35] | +0,06 [−0,50, +0,62] |
| D1 − C1 | +0,16 [−0,78, +1,13] | +0,30 [−0,06, +0,65] | +0,13 [−0,44, +0,66] |
| D2 − C2 | +0,81 [−0,12, +1,84] | +0,31 [−0,12, +0,75] | **+0,88 [+0,25, +1,56]** |

D − A'nın SPL farkı (+0,0644), 09'da v1 seçim kayıtlarından yeniden hesaplanan +0,064360 ile aynı. Ölçüm kodu
v1 sonucunu yeniden üretiyor.

### 5.3 Galibiyetler ve ek tıklar

| Ajan | Oyun | Kazanılan | Kazanılanlarda ek tık: medyan / p90 / ortalama | 0 ek tık | > 10 ek tık |
|---|---:|---:|---|---:|---:|
| A | 3.200 | 2.495 | 2 / 39 / 11,62 | 679 | 695 |
| B | 3.200 | 2.538 | 1 / 33 / 9,43 | 859 | 503 |
| B′ | 3.200 | 2.551 | 1 / 34 / 9,56 | 843 | 516 |
| C (3 tohum) | 9.600 | 7.770 | 1 / 35 / 9,77 | 2.477 | 1.671 |
| D (3 tohum) | 9.600 | 7.800 | 1 / 36 / 9,59 | 2.511 | 1.688 |

Her ajanın ek tık dağılımı kendi galibiyetleri üzerinde; ajanlar farklı oyunları kazanıyor.

**Eşleştirilmiş oyunlar.**

| Eşleşme | Çift | Ortak galibiyet | Yalnız ilki | Yalnız ikincisi | İkisi de kayıp | Ortak galibiyette tık farkı: ortalama / medyan |
|---|---:|---:|---:|---:|---:|---|
| D − B | 9.600 | 7.501 | 299 | 113 | 1.687 | −0,65 / 0 |
| D − C (aynı tohum) | 9.600 | 7.635 | 165 | 135 | 1.665 | −0,28 / 0 |
| D − A | 9.600 | 7.335 | 465 | 150 | 1.650 | −2,95 / 0 |
| B − A | 3.200 | 2.436 | 102 | 59 | 603 | −2,47 / 0 |
| C − A | 9.600 | 7.335 | 435 | 150 | 1.680 | −2,66 / 0 |
| B′ − B | 3.200 | 2.492 | 59 | 46 | 603 | +0,03 / 0 |

D − B'de her tohum B'nin aynı göreviyle eşleşiyor. Bu yüzden 9.600 çift bağımsız görev sayılmamalı; aralıklar
800 hedef üzerinden.

### 5.4 Süre, bellek ve yükleme

| Ajan | Oyun başına süre: ortalama / p95 (sn) | Karar gecikmesi: ortalama / p95 (ms) | Politika adımı |
|---|---|---|---:|
| B | 0,148 / 0,491 | 0,070 / 0,090 | 82.342 |
| B′ | 0,149 / 0,493 | 0,069 / 0,089 | 81.546 |
| C0 | 0,123 / 0,426 | 0,059 / 0,074 | 82.671 |
| C1 | 0,123 / 0,432 | 0,058 / 0,072 | 81.667 |
| C2 | 0,127 / 0,456 | 0,060 / 0,074 | 81.498 |

- **Koşu:** 2 işçi, 21:25:54'te başladı, 1.081,8 sn duvar saati sürdü. Parça sürelerinin toplamı 2.142 sn.
- **Bellek:** işçi başına en çok 1.072 MB çalışma kümesi. Başlangıçta 5,2 GB boş bellek vardı.
- **Yükleme:** model yükleme işçi başına 0,015 sn. Dünya yükleme (graf, N4, Bilge, 4. aşama) ayrıca ölçülmedi.
  Duvar saati ile parça süresi / 2 farkından yaklaşık 10 sn olduğu tahmin ediliyor.
- **Eski A ve D süreleriyle karşılaştırma koşulları farklı.**
  - A kaydı: oyun başına 0,261 / 0,778 sn; 8 işçi, `nav_game.play`.
  - D kaydı: oyun başına süre yok; seçim aşamasının toplamı 787,9 sn, 4 işçi, ilk tık kolu dahil 6 koşu.
  - 20A oyunları 13'ün kaydedicisiyle oynandı. Kaydedici her hedef için BFS etiketi ve anlaşmalarda `estimate`
    hesaplıyor; süreler bu ek yükü içeriyor.

## 6. Keşifsel rota analizi

Bu analizler ana ölçütleri değiştirmez. BFS etiketleri politika girdilerinden ayrı hesaplandı. Her ajan kendi
rotalarında ölçüldü; rota dağılımları farklı olduğu için bu tablolar ortak durum kıyası değildir.

### 6.1 Kalan uzaklık ve Bilge tercihi

Değerler "ham / görev ağırlıklı". Görev ağırlıklı ölçüde C ve D'nin üç tohumu görev içinde birlikte.

| Ajan | d | Durum | Anlaşma | Anlaşmazlık | İkisi optimum | Hiçbiri optimum | Tek optimum satır (görev) | a1 oranı | Tek optimumda doğruluk | Hep a0 | Hep a1 |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| A | 2 | 15.893 | 3.559 | 12.334 | 421 | 9.689 | 2.224 (1.396) | 0 | 0,330 / 0,450 | 0,330 / 0,450 | 0,670 / 0,550 |
| A | 3 | 54.055 | 8.745 | 45.310 | 1.593 | 36.020 | 7.697 (1.907) | 0 | 0,566 / 0,684 | = | 0,434 / 0,316 |
| A | 4+ | 35.774 | 5.938 | 29.836 | 3.571 | 18.633 | 7.632 (1.181) | 0 | 0,623 / 0,723 | = | 0,377 / 0,277 |
| B | 2 | 13.925 | 2.649 | 11.276 | 376 | 9.069 | 1.831 (1.388) | 0,364 / 0,514 | 0,616 / 0,715 | 0,358 / 0,359 | 0,642 / 0,641 |
| B | 3 | 48.739 | 6.504 | 42.235 | 1.534 | 33.661 | 7.040 (1.806) | 0,200 / 0,244 | 0,583 / 0,696 | 0,637 / 0,690 | 0,363 / 0,310 |
| B | 4+ | 33.793 | 4.962 | 28.831 | 3.633 | 17.812 | 7.386 (1.119) | 0,145 / 0,105 | 0,605 / 0,716 | 0,653 / 0,742 | 0,347 / 0,258 |
| B′ | 2 | 14.071 | 2.741 | 11.330 | 373 | 9.062 | 1.895 (1.405) | 0,279 / 0,463 | 0,578 / 0,694 | 0,365 / 0,380 | 0,635 / 0,620 |
| B′ | 3 | 47.836 | 6.406 | 41.430 | 1.440 | 32.908 | 7.082 (1.835) | 0,119 / 0,193 | 0,598 / 0,699 | 0,620 / 0,690 | 0,380 / 0,310 |
| B′ | 4+ | 33.741 | 4.955 | 28.786 | 3.478 | 18.027 | 7.281 (1.115) | 0,080 / 0,078 | 0,614 / 0,724 | 0,642 / 0,746 | 0,358 / 0,254 |
| C0 | 2 | 13.885 | 2.405 | 11.480 | 370 | 9.158 | 1.952 (1.414) | 0,830 / 0,752 | 0,584 / 0,718 | 0,427 / 0,313 | 0,573 / 0,687 |
| C0 | 3 | 46.809 | 4.854 | 41.955 | 1.778 | 32.027 | 8.150 (1.834) | 0,860 / 0,620 | 0,435 / 0,659 | 0,684 / 0,624 | 0,316 / 0,376 |
| C0 | 4+ | 32.843 | 3.607 | 29.236 | 4.499 | 15.553 | 9.184 (1.136) | 0,845 / 0,545 | 0,370 / 0,535 | 0,761 / 0,806 | 0,239 / 0,194 |
| C1 | 2 | 13.721 | 2.286 | 11.435 | 353 | 9.172 | 1.910 (1.435) | 0,760 / 0,701 | 0,640 / 0,751 | 0,404 / 0,318 | 0,596 / 0,682 |
| C1 | 3 | 46.690 | 4.775 | 41.915 | 1.682 | 32.217 | 8.016 (1.832) | 0,760 / 0,573 | 0,462 / 0,659 | 0,688 / 0,643 | 0,312 / 0,357 |
| C1 | 4+ | 31.874 | 3.557 | 28.317 | 4.314 | 15.631 | 8.372 (1.113) | 0,726 / 0,473 | 0,422 / 0,572 | 0,751 / 0,798 | 0,249 / 0,202 |
| C2 | 2 | 13.762 | 2.401 | 11.361 | 372 | 9.005 | 1.984 (1.422) | 0,781 / 0,741 | 0,583 / 0,719 | 0,424 / 0,302 | 0,576 / 0,698 |
| C2 | 3 | 46.504 | 4.896 | 41.608 | 1.742 | 31.988 | 7.878 (1.832) | 0,737 / 0,592 | 0,458 / 0,651 | 0,676 / 0,638 | 0,324 / 0,362 |
| C2 | 4+ | 32.152 | 3.623 | 28.529 | 4.185 | 15.649 | 8.695 (1.113) | 0,684 / 0,512 | 0,413 / 0,553 | 0,755 / 0,798 | 0,245 / 0,202 |
| D (3 tohum) | 2 | 41.078 | 6.958 | 34.120 | 1.081 | 27.219 | 5.820 (1.554) | 0,754 / 0,714 | 0,619 / 0,719 | 0,416 / 0,328 | 0,584 / 0,672 |
| D (3 tohum) | 3 | 137.748 | 13.618 | 124.130 | 5.083 | 95.349 | 23.698 (1.914) | 0,708 / 0,550 | 0,473 / 0,657 | 0,691 / 0,649 | 0,309 / 0,351 |
| D (3 tohum) | 4+ | 95.391 | 10.237 | 85.154 | 12.247 | 48.159 | 24.748 (1.160) | 0,662 / 0,445 | 0,446 / 0,585 | 0,751 / 0,798 | 0,249 / 0,202 |

"=" A'da ajan doğruluğunun hep-a0 ile aynı olduğunu gösteriyor (A her zaman a0 seçer).

**Okuma:**

- **D ve C'nin a1 tercihi uzaklıkla az değişiyor.** Ham ölçüde %66–86. B ve B′'ninki uzaklık arttıkça düşüyor:
  B'de %36 → %15.
- **d = 2'de dört öğrenen ajan benzer doğrulukta.** Tek optimum satırlarda görev ağırlıklı 0,69–0,75. D 0,719,
  B 0,715.
- **d ≥ 4'te ayrışma var.** B, B′ ve A görev ağırlıklı 0,716–0,724; D ve C 0,54–0,59.
- Bu satırlar her ajanın kendi rotasından geliyor. Aynı uzaklıktaki durumlar ajanlar arasında aynı değil.

### 6.2 Optimumun ilk kaybı

**Tanım:**

- Karar öncesi tık + kalan d = d₀ olan durumlarda (optimum önek), seçilen öneri optimum değilse optimum kaybedilir.
  Bütün optimum dallar kabul ediliyor.
- Otomatik hedef tıkı her zaman optimum olduğundan bir durum sayılmıyor.

**Sınıflar:**

- Tek doğru öneri varken yanlış seçim (yalnız anlaşmazlıkta; politika hatası).
- Doğru aday ilk 10'da ama önerilerin dışında. Anlaşmalar ayrı tutuldu: otomatik karar, politika hatası değil.
- Doğru aday ilk 10'un dışında.
- Ziyaret edilmemiş optimum bağlantı yok.

**Daha önceki ziyaretler.** Aday kümesi ziyaret edilmiş sayfaları zaten dışlıyor. Son sınıfın 0 çıkması, ilk
kaybın hiçbir zaman yalnız eski ziyaretler yüzünden olmadığını gösteriyor. Bu yapısal olarak beklenir: optimum önekte
önceki sayfaların uzaklığı mevcut sayfadan büyüktür.

**Bilgi kaynakları:**

- D'nin sınıfları rota denetiminin kayıtlı `first_error` kodlarıyla birebir aynı: 2.942 / 2.796 / 1.351.
- 09'daki "1.063 / 909 / 391" satırı tohum ortalamasıyla başka bir gruplamadır; toplamı (2.363 × 3 = 7.089) aynı.
- A'da "ziyaret edilmemiş optimum yok" sınıfı için alan kayıtta yok. Yukarıdaki yapısal nedenle bu sınıf boş
  kabul edildi.

| Ajan | Oyun | Hiç sapmadan optimum galibiyet | İlk kayıp | Yanlış seçim | Öneri dışı (anlaşma) | Öneri dışı (anlaşmazlık) | İlk 10 dışı | Sınıflanamayan | İlk tıkta kayıp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 3.200 | 679 | 2.521 | 559 | 192 | 752 | 1.018 | 0 | 1.107 |
| B | 3.200 | 859 | 2.341 | 412 | 181 | 752 | 996 | 0 | 1.039 |
| B′ | 3.200 | 843 | 2.357 | 431 | 183 | 749 | 994 | 0 | 1.048 |
| C0 | 3.200 | 825 | 2.375 | 478 | 176 | 744 | 977 | 0 | 1.062 |
| C1 | 3.200 | 845 | 2.355 | 437 | 179 | 750 | 989 | 0 | 1.055 |
| C2 | 3.200 | 807 | 2.393 | 506 | 176 | 741 | 970 | 0 | 1.070 |
| D (3 tohum) | 9.600 | 2.511 | 7.089 | 1.351 | 529 | 2.267 | 2.942 | 0 | 3.195 |

**Kalan uzaklığa göre ilk kayıp ve risk altındakiler.** Hücre: "yanlış seçim / öneri dışı (anlaşma + anlaşmazlık) /
ilk 10 dışı; o uzaklığa optimum önekte ulaşan oyun".

| Ajan | d = 2 | d = 3 | d = 4 |
|---|---|---|---|
| A | 358 / 411 / 632; 2.080 | 141 / 403 / 334; 2.158 | 56 / 121 / 48; 1.583 |
| B | 168 / 406 / 609; 2.042 | 171 / 398 / 334; 2.145 | 66 / 120 / 49; 1.580 |
| B′ | 180 / 404 / 614; 2.041 | 175 / 399 / 329; 2.144 | 65 / 120 / 48; 1.577 |
| C0 | 186 / 408 / 590; 2.009 | 182 / 378 / 336; 2.105 | 97 / 125 / 47; 1.574 |
| C1 | 165 / 412 / 597; 2.019 | 175 / 382 / 339; 2.115 | 84 / 126 / 49; 1.574 |
| C2 | 194 / 405 / 586; 1.992 | 186 / 379 / 334; 2.091 | 111 / 124 / 46; 1.572 |
| D (3 tohum) | 498 / 1.238 / 1.792; 6.039 | 543 / 1.160 / 998; 6.340 | 262 / 371 / 140; 4.713 |

Kalan 5+ satırları küçük; değerleri `results.json`'da.

**Okuma:**

- Yanlış seçim sayısı B'de en düşük: 412; D'de tohum başına ortalama 450, A'da 559.
- B hiç sapmadan en çok optimum galibiyeti alıyor: 859; D'de tohum başına 837.
- İlk kayıpların %78–82'si iki önerinin de optimum olmadığı durumlarda. Bu kayıp seçicinin değil H1'in
  sınırı.
- d = 2'de tohum başına yanlış seçim D'de 166, B'de 168. D'nin son yaklaşma avantajı bu ölçüde görülmüyor; ama iki
  ajan o uzaklığa farklı rotalarla ulaşıyor.

### 6.3 Sapma sonrası sonuç

D_s ve B'nin aynı görevde ikisinin de optimumdan saptığı oyunlar:

| Tohum | Görev | D başarı | B başarı | Ortak galibiyet | Yalnız D | Yalnız B | İkisi de kayıp | Ortak galibiyette tık farkı D − B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2.266 | 0,728 | 0,709 | 1.561 | 89 | 46 | 570 | −0,84 |
| 1 | 2.254 | 0,738 | 0,708 | 1.560 | 104 | 36 | 554 | −1,43 |
| 2 | 2.256 | 0,738 | 0,708 | 1.569 | 95 | 29 | 563 | −1,34 |

- Bu alt kümede D daha sık kazanıyor (+1,9 ile +3,0 puan) ve ortak galibiyetlerde biraz daha az tık kullanıyor.
- Bu, ana tablodaki başarı farkıyla aynı yönde.
- İlk sapmadan sonra kazanmak başlangıçtaki optimumu geri getirmez. Alt küme politikalara bağlı; bu nedensel bir
  toparlanma kanıtı değildir.

### 6.4 Değerlendirme

- **D − B, SPL.** Ayırt edilemiyor (+0,0014 [−0,0061, +0,0088]). PPO, aynı iki öneri ve aynı 12 gözlemle doğrudan
  denetimli seçime göre SPL'de belirgin bir şey katmıyor. Bu eşdeğerlik kanıtı değil.
- **D − B, başarı.** D önde (+1,94 puan). Fark d₀ ≥ 3 katmanlarında ve her tohumda görülüyor. Kaynağı daha çok
  sapma sonrası kazanılan oyunlar gibi görünüyor (betimsel).
- **D − B, Optimal@0/1.** B biraz önde ya da eşit; aralıklar sıfırı içeriyor. Tohum 0'da Optimal@0 farkı −1,00 ve
  aralık sıfırın altında.
- **B'nin ortak durum avantajı oyunlara taşındı mı?** Kısmen. B daha az yanlış seçim yapıyor ve daha çok hiç
  sapmayan galibiyet alıyor. Ama başarıda geride; SPL toplamda eşit.
- **D'nin son yaklaşma avantajı korunuyor mu?** Ortak durumlarda d = 2'de D daha doğruydu (−8,65). Kendi
  rotalarında d = 2'deki koşullu doğruluk ve yanlış seçim sayısı D ile B'de benzer. Veri, rota dağılımı farkını
  bundan ayıramıyor.
- **C taklit uyumunu oyunlara taşıyor mu?** Büyük ölçüde evet. D − C SPL +0,19 [−0,10, +0,48], başarı
  +0,31 [−0,31, +0,93]; yalnız D2 − C2'de Optimal@0 farkı sıfırdan büyük (+0,88). C'nin başarısı PPO'ya bağlı; C
  PPO olmadan elde edilmiş bir kural değil.
- **B′ ek etiketleri işe yarıyor mu?** Hayır. B′ − B bütün ölçütlerde sıfır civarında. B′ 19'da %58,5 daha çok
  eğitim satırı gördü; etiket ve kapsam farkı birlikte değişti, ayrılmadı.
- **Açık kalanlar:**
  - D'nin başarı farkının kaynağı: uzak durumlarda a1 tercihi mi, başka bir şey mi?
  - B ile D'nin aynı durumlarda oyun boyu farkı.

  Bunlar 20A'da sınanmadı. Yeni mimari, hibrit politika, eğitim veya hiperparametre araması başlatılmadı.

## 7. Komutlar, testler ve çıktılar

```
cd src
..\.venv\Scripts\python.exe -m nav_four_agents check
..\.venv\Scripts\python.exe -m nav_four_agents common
..\.venv\Scripts\python.exe -m nav_four_agents register
..\.venv\Scripts\python.exe -m nav_four_agents play --workers 2
..\.venv\Scripts\python.exe -m nav_four_agents report
cd ..
.venv\Scripts\python.exe -m pytest -q tests/test_nav_four_agents.py tests/test_nav_selectors.py tests/test_nav_as6_task.py tests/test_nav_training_states.py
.venv\Scripts\python.exe -m ruff check src/nav_four_agents.py tests/test_nav_four_agents.py
```

- **34 test geçti:** 13'ü yeni (20A), gerisi 19, 19A ve 13'ün testleri. Ruff temiz.
- Geniş test komutu çalıştırılmadı.
- **Süreler:** `check` 65 sn, `common` birkaç saniye, `play` 1.082 sn (2 işçi), `report` 2,4 sn.
- **Kod:** `src/nav_four_agents.py` `7b945434…`. Denetim, ön kayıt, oyun ve rapor aynı kodla yapıldı; kod oturum
  içinde oyunlardan sonra değişmedi.

**Çıktılar** (`data/interim/trwiki/20261001/nav/v2_local/20A/`, 34 MB):

| Dosya | SHA-256 |
|---|---|
| `check.json` | `a2cd9802…` |
| `common_states.json` | `13589ef2…` |
| `plan.json` | `716cd8d1…` |
| `manifest.json` (80 parçanın karmaları, süreleri ve belleği) | `204feafc…` |
| `results.json` | `e408eebc…` |
| `chunks/{B,B_prime,C0,C1,C2}_chunk{00..15}.npz` | Manifest'te |
| `play_log.txt` | `d56358c5…` |

## 8. Dosyalar

**Bu oturumda yeni:**

- `src/nav_four_agents.py`
- `tests/test_nav_four_agents.py`
- `docs/navigasyon-v2-oturumlar/20A-p4-dort-ajan.md`

**Bu oturumda değişen:**

- `pyproject.toml` (`rl` grubuna scikit-learn);
- `docs/navigasyon-v2-oturumlar/19-p4-seciciler.md`;
- `docs/navigasyon-v2-oturumlar/18B-p3-as6.md`.

İki raporda yalnız "20A notu" ile işaretli cümleler bu oturumun.

**Önceden kalan, bu oturuma ait olmayan:**

- `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`;
- `docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`.

## 9. Commit önerisi (yalnız öneri)

```
Compare the four agents on the selection games and close the 19 report (P4.1, session 20A)
```

**Önerilen dosyalar:**

- `src/nav_four_agents.py`
- `tests/test_nav_four_agents.py`
- `docs/navigasyon-v2-oturumlar/20A-p4-dort-ajan.md`
- `docs/navigasyon-v2-oturumlar/19-p4-seciciler.md`
- `docs/navigasyon-v2-oturumlar/18B-p3-as6.md`
- `pyproject.toml`

Veri ve model önerilmiyor. 10 raporundaki değişiklik ve kullanıcının iki dosyası dışarıda kalmalı.

## 10. Codex incelemesi

**İncelenecek:** bu rapor ve `src/nav_four_agents.py`.

**En önemli bulgu: D − B'nin yönü ölçüte göre ayrılıyor.**

- SPL'de fark yok: +0,0014 [−0,0061, +0,0088].
- Başarıda D önde: +1,94 puan [+1,01, +2,92].
- Optimal@0'da B hafif önde: −0,69 [−1,63, +0,21].

**Codex şunlara bakmalı:**

- **Ana kıyasın toplama yolu:** görev içi tohum ortalaması, eşit katman, hedef bootstrap'i.
- **A ve D'nin eski kayıtlardan kurulması:** `load_a`, `load_d`, özellikle `route_audit_v1/replay.npz` alanlarının
  eşlenmesi.
- **İlk kayıp sınıflaması** (`first_loss`) ve D'de `first_error` kodlarıyla eşleşmesi.
- **Yeni oyunlarda R1 alanlarının boş dizinle kapatılması.**

**Kullanıcı kararı gerekenler** (20B ve sonrasından önce):

- Seçim sonucunun betimsel olarak nasıl okunacağı: SPL'de fark yok, başarıda D önde.
- Plan ana karşılaştırma için önceden bir karar kuralı koymuyor; kararı kullanıcı verecek.

**20A burada bitti.** 20B, 20C, 20D ve 21 için kod, veri hazırlığı, deneme veya koşu başlatılmadı. Her yeni aşama
için kullanıcı değerlendirmesi, ayrı açık onay ve ilgili prompt bekleniyor.

