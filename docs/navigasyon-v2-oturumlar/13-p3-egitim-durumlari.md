# 13 · P3/P4 · Ortak eğitim durumu kayıtları · devir raporu

18 Aralık 2026 · Oturum 13:19–13:52 (12 raporundaki düzeltmeler dahil; süre sınırı yok) · Dal `nav/v2`, HEAD `73bfb51`

**Durum: TAMAMLANDI.** Eğitim örneklemi onaylı ön kayda göre çekildi:

- ön kaydın B seçeneği;
- 800 hedef × 4 katman = 3.200 görev;
- %70 / %10 / %20 hedef ayrımı.

Dondurulmuş üç PPO-Full v1 politikası bu görevleri deterministik CPU çıkarımıyla oynadı: 9.600 oyun ve 277.201 karar
durumu. R0 gözlemleri, iki öneri, öğretmen eylemi, etiketler ve R1 alanları birbirinden ayrı ve sürümlü kaydedildi.

Bütün eşleşme testleri geçti. Denetimli model eğitilmedi. GPU, yeni RL eğitimi, teyit ve nihai test yok. Seçim kümesi
yalnız hedef ayrıklığı denetimi için açıldı; seçim oyunu oynanmadı.

## 1. Başlangıç ve 12 düzeltmeleri

**Başlangıç durumu:**

- dal `nav/v2`, HEAD `73bfb51` (12'nin commit'i);
- 10 raporunda önceden kalan değişiklik duruyor;
- kullanıcının iki izlenmeyen dosyası değişmedi.

**12 raporu kullanıcının kararlarına göre düzeltildi.** 12 yeniden çalıştırılmadı; mevcut parçalardan doğrulandı.

- **Optimum bağlantısı kalmayan ziyaretler.** 15.675 ziyaretin 12.787'si kayıplarda, 2.888'i sonradan kazanılan
  oyunlarda. "Yalnız kayıplarda" ifadesi kaldırıldı.
- **Kısa liste paydaları:** başlangıç 869 / 869, optimum korunurken 3.251 / 3.251, tüm ziyaretler 3.339 / 3.296.
  İkinci sayı en az bir optimum bağlantısı kalanlar.
- **Dönüşümlü seçim.** İkinci aday, Bilge'nin henüz seçilmemiş en yüksek adayı (`round_robin` ile uyumlu).
- **Kullanıcı kararları 12 raporunun 10. bölümüne yazıldı:**
  - H6 ön kayıtlı kazanan, H5 daha ucuz alternatif;
  - H6'nın H5'e üstünlüğü gösterilemedi, eşdeğerlik iddiası yok;
  - P4'te H1 ve N4 tabanlı iki eylem korunuyor;
  - N4+ geçişinde N4 referansı korunuyor.

## 2. Örneklem (ön kayıt 4. bölüm, B seçeneği)

**Uygun hedefler:**

- Faz 4 eğitim bölümünde 20.425 hedef var.
- Bunlardan şu hedefler çıkarıldı:
  - PPO eğitim havuzu: 5.000;
  - N4 eğitim çiftlerinin hedefleri: 3.633. Bu çiftler `nav_rankers.stage_train` ile aynı biçimde bellekte yeniden
    üretildi; yalnız eğitim çekimi yapıldı.
  - kalibrasyon kümesi: 200.
- PPO ile N4 kümelerinin kesişimi 887. Kalibrasyon hedeflerinin 32'si zaten bu iki kümedeydi.
- **Kalan uygun hedef: 12.511.** Ön kayıttaki "yaklaşık 12.500" ile tutarlı: 20.425 − 5.000 − 3.633 + 887 − 168.

**Çekim:**

- `stratified_draw`, başlangıç havuzu en büyük güçlü bağlı bileşen, `default_rng([20261218, 1])`.
- 830 hedef denendi. 30'u 5+ katmanında başlangıç bulunamadığı için reddedildi.
- 5+ katmanının uzaklıkları: 786 tane 5, 11 tane 6, 2 tane 7, 1 tane 8.

**Bölme:**

- Sıralı hedefler `default_rng([20261218, 2])` ile karıştırıldı.
- Eğitim 560, durdurma 80, iç doğrulama 160 hedef.
- Her bölümde her katmandan hedef sayısı kadar görev var: 560 / 80 / 160.
- Bir hedefin bütün görevleri, adımları ve tohumları aynı bölümde. Denetlendi: 277.201 durumda 0 hata.

**Ayrıklık.** Örneklem hedeflerinin izinli geliştirme kayıtlarıyla kesişimi **0**:

- PPO havuzu, N4 eğitim çiftleri, kalibrasyon;
- PPO denetim noktası kümesi;
- sıralayıcı durdurma çiftleri (bellekte yeniden üretildi);
- pilot;
- seçim kümesi.

Bütün hedefler eğitim bölümünde, 3.200 çiftin hepsi benzersiz. Teyit, test ve arşiv dosyaları açılmadı. Doğrulama /
test bölümleriyle ayrıklık, bölmenin kendisinden geliyor.

## 3. Oyunlar

**Politikalar:** pilotta seçilen dondurulmuş modeller.

| Tohum | Model | SHA-256 |
|---|---|---|
| 0 | `seed0/checkpoint_200k` | `3bcf3f77…` |
| 1 | `seed1/checkpoint_300k` | `9d5f88dd…` |
| 2 | `seed2/checkpoint_300k` | `ba03b7c1…` |

Bu karmalar `checkpoint_choice.json` ve teyitteki kimliklerle eşleşti. N4 `f02cecbb…`.

**Oyun ayarları:**

- G1, k = 10, bütçe 100;
- `predict(deterministic=True)`, CPU, torch tek iş parçacığı;
- `nav_ppo._eval_chunk` ile aynı motor.

PPO güncellemesi, yeni tohum ve ara kayıt arama yok.

| Kapsam | Oyun | Hedefe ulaşan | Kararsız oyun | Ort. tık | Durum | Anlaşma | Anlaşmazlık |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tümü | 9.600 | 7.752 (%80,8) | 495 | 29,7 | 277.201 | 30.832 (%11,1) | 246.369 |
| Eğitim | 6.720 | 5.429 | 333 | 29,7 | 194.243 | 21.470 | 172.773 |
| Durdurma | 960 | 737 | 45 | 36,2 | 34.021 | 3.358 | 30.663 |
| İç doğrulama | 1.920 | 1.586 | 117 | 26,3 | 48.937 | 6.004 | 42.933 |
| Tohum 0 / 1 / 2 | 3.200'er | 2.585 / 2.591 / 2.576 | 165'er | 29,5 / 29,7 / 29,9 | 91.920 / 92.330 / 92.951 | | 81.389 / 82.259 / 82.721 |

- **Kararsız oyun:** hiç anlaşmazlığın olmadığı, bu yüzden politikanın hiç karar vermediği oyun. Her tohumda aynı 165
  oyun; politika devreye girmeden N4 ve Bilge her adımda anlaşıyor.
- Bütün kayıplar bütçe nedeniyle. Çıkmaz sayfa veya seçeneksiz başlangıç yok.
- Hedefe ulaşma oranı eğitim hedeflerinde ve yalnız veri tanımı olarak verildi. Seçim performansı incelenmedi.
- **Uzun oyunlar:** oyun başına durum sayısının ortancası 6, p95'i 100. **Durumların %66,7'si (184.800) kaybedilen
  %19'luk oyunlardan geliyor.** Anlaşmazlıklarda bu oran %68,2. Ön kayıttaki "görev başına eşit toplam ağırlık"
  kuralı, 14 ve 19'da sonucu belirleyici biçimde etkileyecek.

**Kalan uzaklığa göre durumlar:**

| d | Durum |
|---|---:|
| 2 | 39.723 |
| 3 | 131.997 |
| 4 | 89.383 |
| 5+ | 16.098 |
| Erişilemez | 0 |

## 4. Etiket sınıfları

**B ve B′** (anlaşmazlıklarda; a0 = N4 birincisi, a1 = ilk 10'da Bilge birincisi):

| Kapsam | Anlaşmazlık | B: yalnız a1 optimum (1) | B: yalnız a0 optimum (0) | İkisi optimum | İkisi de değil | B etiketli | B pozitif payı |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tümü | 246.369 | 18.069 | 37.166 | 19.289 | 171.845 | 55.235 (%22,4) | %32,7 |
| Eğitim | 172.773 | 12.554 | 25.866 | 13.453 | 120.900 | 38.420 (%22,2) | %32,7 |
| Durdurma | 30.663 | 2.099 | 4.110 | 2.246 | 22.208 | 6.209 (%20,2) | %33,8 |
| İç doğrulama | 42.933 | 3.416 | 7.190 | 3.590 | 28.737 | 10.606 (%24,7) | %32,2 |

| Kapsam | B′: a1 yakın | B′: a0 yakın | **Eşit uzaklık** | B′ etiketli | B′'nün B'ye göre fazlası | B′ pozitif payı |
|---|---:|---:|---:|---:|---:|---:|
| Tümü | 29.396 | 57.648 | 159.325 (**%64,7**) | 87.044 (%35,3) | +31.809 | %33,8 |
| Eğitim | 20.813 | 40.088 | 111.872 (%64,8) | 60.901 | +22.481 | %34,2 |
| Durdurma | 3.250 | 6.740 | 20.673 (%67,4) | 9.990 | +3.781 | %32,5 |
| İç doğrulama | 5.333 | 10.820 | 26.780 (%62,4) | 16.153 | +5.547 | %33,0 |

**B′ hakkında:**

- B′'nün fazlası tam olarak "ikisi de optimum değil ama uzaklıkları farklı" durumlar: 31.809.
- Eşit uzaklıklı durumlar eğitimden çıkar.
- "İkisi de optimum" durumlar da eşit uzaklıklı olduğu için B′'de de etiketsiz.

**C** (öğretmenin a1 seçme payı, anlaşmazlıklarda):

| Tohum | Tümü | Eğitim | Durdurma | İç doğrulama |
|---|---:|---:|---:|---:|
| 0 | %74,2 | %74,3 | %74,4 | %74,1 |
| 1 | %70,9 | %70,7 | %70,6 | %71,7 |
| 2 | %61,7 | %61,7 | %61,5 | %61,8 |

Her tohumun etiketi yalnız kendi kararları.

**H7** (bütün geçerli adaylarda pozitif sınıf `1[d(v, t) = 1]`):

| Kapsam | Geçerli aday | Pozitif | Pozitif payı | d = 2 durumlarında pozitif payı |
|---|---:|---:|---:|---:|
| Tümü | 93.167.918 | 122.083 | %0,131 | %0,835 (39.723 durum) |
| Eğitim | 65.691.029 | 85.232 | %0,130 | %0,795 |
| Durdurma | 11.497.403 | 12.858 | %0,112 | %0,867 |
| İç doğrulama | 15.979.486 | 23.993 | %0,150 | %0,996 |

- **Pozitifler yalnız d = 2 durumlarında var**, ve her d = 2 durumunda en az bir pozitif bulunuyor. Bu yapısal bir
  sonuç: geçerli bir aday hedefe doğrudan bağlıysa mevcut sayfanın uzaklığı en çok 2 olur.
- Bu yüzden 237.478 durumda (d ≥ 3) pozitif yok.
- Bu sınıf dengesizliği ve "pozitifsiz durumlar" 14'teki ağırlık ve değerlendirme kararlarına girdi.

**R1 t → v** (hedefin kendi girişindeki düz metin bağlantıları, şablon içi bağlantılar hariç):

- geçerli adayların %0,126'sı (117.584 bağlantı);
- en az bir t → v adayı olan durum: 64.163 (%23,1);
- ilk 10 içinde 42.014 t → v adayı.

## 5. Kayıt düzeni

Kayıtlar `data/interim/trwiki/20261001/nav/v2_local/13/` altında, toplam 25 MB:

| Dosya | İçerik |
|---|---|
| `sample.npz` | 3.200 görev (başlangıç, hedef, d₀, katman, bölüm) ve bölümlerin hedef listeleri |
| `labels/distances.npz` | 800 hedefin bütün düğümlere gerçek uzaklığı (int8). **Yalnız etiket**, gözlemden ayrı |
| `chunks/seed{0,1,2}_chunk{00..15}.npz` | 48 parça. Parça = 50 hedef × 4 katman × bir tohum |
| `draw.json`, `manifest.json`, `verify.json`, `training_states.json` | Çekim, kimlikler, parça karmaları ve süreleri, eşleşme testleri, özet |

**Parça alanları:**

- **R0:**
  - `keys`: tohum, görev, tık, mevcut sayfa, hedef, geçerli bağlantı sayısı, aday sayısı, anlaşma, a1 indeksi,
    öğretmen eylemi;
  - `top_nodes`, `top_n4`, `top_bilge`: N4 ilk 10, N4 puanı, Bilge benzerliği;
  - `raw`: nav_env'in 12 serbest özelliği, ölçeklenmemiş;
  - `games`, `path_*`: oyun satırları ve rotalar.
- **Öğretmen:** `keys.action`. PPO eylemi yalnız anlaşmazlıklarda, anlaşmada −1.
- **Etiketler** (`label_*`):
  - mevcut sayfanın ve ilk 10'un gerçek uzaklığı;
  - bütün geçerli adaylar arasında optimum (d − 1) ve doğrudan (d = 1) aday sayısı.
- **R1** (`r1_*`): geçerli adaylardan hedef girişinde geçenler (durum başına CSR) ve ilk 10 göstergesi.

**H7/H8 adayları için paylaşılan anahtarlar.** Durum başına ortalama 336, toplam 93,2 milyon aday var. Bunlar tam
matris olarak yazılmadı. Bir durumun adayları şöyle kurulur:

- `valid_links(graph, path[:clicks + 1])`: mevcut sayfanın bağlantıları, rotanın önekindeki sayfalar çıkarılmış;
- etiketleri `labels/distances.npz` dosyasından;
- t → v göstergesi 10'un `intro_links.npz` dosyasından;
- bağlam özellikleri 10'un kenar dizininden, (mevcut sayfa, aday) anahtarıyla.

N4'ün 10 özelliği aynı anahtarlarla `FeatureBuilder` üzerinden yeniden üretilir. H8 bağlam özelliklerinin birleştirme
kuralları (ilk konum, tekrar sayımı vb.) ön kayıt gereği 14'ün başında sabitlenecek. Bu yüzden 13'te seçilmedi.

**Gözlemde olmayanlar:** gerçek uzaklık, v → t, ters bağlantı ve görev kimliği. Etiketler ve R1 ayrı alanlarda.

## 6. Eşleşme testleri (`verify.json`, hepsi geçti)

| Test | Sonuç |
|---|---|
| Her (tohum, görev) bir kez | 9.600 / 9.600 |
| Oyun başına durum = ileri tık; anlaşmazlık = politika adımı | Eşit |
| Rota başlangıcı, uzunluğu ve sonucu oyun satırlarıyla | 0 hata |
| 277.201 durumun hepsinde anahtarlardan kurulan aday kümesi: geçerli bağlantı sayısı, ilk 10'un alt küme olması, mevcut sayfa rotada | 0 hata |
| Aynı durumlarda etiketler (d, ilk 10'un d'si, optimum ve doğrudan sayısı), R1 t → v, ilk durumun d₀'ı, öğretmen alanı, bölüm | 0 hata |
| 2.000 sabit örnek durumda (`default_rng([20261218, 3])`) N4 ilk 10 ve Bilge benzerliği yeniden hesaplandı | 0 / 0 fark |
| Kilitli değerlendirme yolu `nav_ppo._eval_chunk`, her tohumun ilk parçasında (3 × 200 oyun) | Oyun satırları ve bütün kararlar (oyun, tık, eylem) aynı |
| Belirlenimcilik: tohum 0, parça 00 aynı süreçte yeniden oynandı | 15 dizinin hepsi bit düzeyinde aynı |

## 7. Süre, bellek ve kimlikler

- **Süreler:**
  - çekim 2 dk 46 sn, çoğu eğitim verilerinin yüklenmesi;
  - oyunlar 684 sn duvar saati (2 işçi; parça süreleri toplamı 1.344 sn);
  - doğrulama 173 sn;
  - rapor birkaç saniye.
- **Bellek:** işçi başına en çok 1.600 MB çalışma kümesi. Başlangıçta 4,7 GiB boş bellek vardı.
- **Kod kimliği:**
  - Oyunları `nav_training_states.py` `d8df5c20…` üretti; bu değer manifest'te.
  - Doğrulama, JSON yazımı hatası yüzünden ilk denemede sonuç dosyasını yazamadı (numpy tamsayısı).
  - Yalnız `stage_verify` sonuna iki satır eklendi; oyun kodu değişmedi. Güncel dosya `28032bb5…`, `verify.json`'da
    kayıtlı.
- `nav_training_states_report.py` `287af94a…`.
- **Çıktı karmaları:**

  | Dosya | SHA-256 |
  |---|---|
  | `sample.npz` | `eb60c004…` |
  | `labels/distances.npz` | `3a9f1ab2…` |
  | `manifest.json` | `5f129a65…` |
  | `verify.json` | `950368de…` |
  | `training_states.json` | `4a6bffa8…` |

  Parça karmaları manifest'te.

## 8. Komutlar ve testler

```
cd src
..\.venv\Scripts\python.exe -m nav_training_states draw
..\.venv\Scripts\python.exe -m nav_training_states play
..\.venv\Scripts\python.exe -m nav_training_states verify
..\.venv\Scripts\python.exe -m nav_training_states report
cd ..
.venv\Scripts\python.exe -m pytest -q tests/test_nav_training_states.py tests/test_nav_r0_pools.py
.venv\Scripts\python.exe -m ruff check src/nav_training_states.py src/nav_training_states_report.py tests/test_nav_training_states.py
```

**55 test geçti** (9 yeni, 46'sı 12'nin). Ruff temiz. Geniş test komutu çalıştırılmadı.

Yeni testlerin kapsadığı durumlar:

- B seçeneği dışlamaları;
- bölmenin tohumlu, ayrık ve 560 / 80 / 160 olması;
- hedef → bölüm eşlemesi;
- B ve B′ etiketleri (erişilemez dahil);
- parçalama;
- sentetik grafta kayıt: anahtardan aday kurma, etiket, R1 ve öğretmen alanı;
- parça birleştirmede kayma (ofset) düzeltmesi.

## 9. Commit önerisi (yalnız öneri)

```
Shared training-state records on option B training targets (P3/P4, session 13)
```

Önerilen dosyalar:

- `src/nav_training_states.py`
- `src/nav_training_states_report.py`
- `tests/test_nav_training_states.py`
- `docs/navigasyon-v2-oturumlar/13-p3-egitim-durumlari.md`
- `docs/navigasyon-v2-oturumlar/12-p3-r0-havuzlari.md` (bu oturumdaki düzeltmeler ve kullanıcı kararları)

10 raporundaki önceden kalan değişiklik bu oturuma ait değil. Veri ve model önerilmiyor.

## 10. Codex incelemesi ve kullanıcı kararları

İncelenecek: bu rapor ve `src/nav_training_states.py`.

**En önemli bulgu: durumların üçte ikisi kaybedilen oyunlardan geliyor.**

- Kaybedilen oyunlar 100 tık sürüyor. Görev başına eşit ağırlık uygulanmazsa B, C ve H7 bu oyunlara aşırı uyar.
- H7'nin pozitifleri yalnız d = 2 durumlarında var (%0,13 pozitif).
- B′, anlaşmazlıkların %64,7'sini eşit uzaklık nedeniyle dışlıyor.

Codex şunlara bakmalı:

- B seçeneği dışlamalarının ve N4 eğitim çiftlerinin yeniden üretiminin doğruluğu (3.633 hedef ön kayıtla aynı);
- `Recorder`'ın etiket ve R1 alanlarını gözlemden ayrı tutması;
- paylaşılan anahtarlarla aday kurmanın (`valid_links`) motorla aynı sonucu vermesi.

**Kullanıcı kararı gerekmiyor.** 14'ün başında şu kayıtlar sabitlenmeli:

- görev ağırlığı;
- H7'nin d ≥ 3 durumlarındaki pozitifsiz grupları nasıl ele alacağı (ön kayıt 6. bölüm: görev içinde her durum eşit);
- H8 bağlam birleştirme kuralları.

**13 burada bitti.** 14 yalnız kullanıcı promptu verdiğinde başlar.
