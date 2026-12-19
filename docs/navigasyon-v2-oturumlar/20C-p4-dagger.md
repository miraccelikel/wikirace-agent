# 20C · P4 · İsteğe bağlı DAgger seçicisi G · devir raporu

19 Aralık 2026 · Oturum 09:46–10:21 · Dal `nav/v2`, HEAD `f8463f5` · Yalnız CPU

**Oturum durumu: TAMAMLANDI.**

**Ana sonuçlar:**

- **20B eki (2→10 doğrudan duyarlılık).** Promptun bütün kontrol değerleri yeniden üretildi.
  - Tüm durumlarda isabet farkı +0,64 puan [+0,11, +1,17]. 12.867 yeni kapsam durumundan 1.333'ü (%10,36) seçildi.
    Buna 291 düzelme eklenip 1.075 bozulma çıkınca net 549 durum kalıyor. Bu kimlik her alt kümede satır düzeyinde
    tutuyor.
  - Tek fark yuvarlamada: d = 2'de kapsam farkı +12,7746 puan. Prompt bunu +12,78 yazmış; doğrusu +12,77.
- **G (DAgger, β = 0, 3 tur).** Etiketlenebilen anlaşmazlık payı her turda yalnız %19,2–19,6.
  - Anlaşmazlıkların %74'ünde iki öneriden hiçbiri optimum değil, bu yüzden etiket yok.
  - Seçicinin kendi gezdiği durumlardaki hatası G₀'da %35,2. Sonraki turlarda %31,5 ve %32,2.
  - Sürüm seçimi kuralına göre **G₃** seçildi. İç SPL farkları (0,5118 / 0,5127 / 0,5169) güven aralıklarının
    yanında çok küçük; seçim pratikte gürültüyle belirlendi.
- **Seçim oyunları (3.200 görev, keşifsel).**
  - **G − B SPL −0,0002 [−0,0049, +0,0044].**
  - Başarı +0,97 puan [+0,00, +1,97]; aralığın alt sınırı sıfıra değiyor.
  - Optimal@1 −0,56 [−1,31, +0,19].
  - Kazanılan başarı uzun galibiyetlerden geliyor:
    - Kazanma eğrisi farkı k ≤ 20'de sıfır civarında, k = 50'de +0,97.
    - Yalnız G'nin kazandığı 74 oyunda ek tık medyanı 77. Yalnız B'nin kazandığı 43 oyunda 83.
  - **D − G.** SPL +0,0017 [−0,0057, +0,0088], başarı +0,97 [−0,09, +2,02].
  - D − G + G − B = D − B her ölçüde ve her bootstrap tekrarında tutuyor (en büyük sapma 7·10⁻¹⁸).
  - 20A'nın D − B değeri değişmedi: SPL +0,0014, başarı +1,94.
- **Optimum rotayı korumada fark yok.** İlk optimum kaybı G'de 2.344, B'de 2.341.
  - Yanlış ikili seçim: 404 / 412.
  - Doğru aday H1'in başka sıralarında: 941 / 933.
  - H1'in dışında: 999 / 996.
  - Aday sınırı sürüyor.
- **Yorum.** Bu kısmi uzmanla yapılan DAgger optimum öneki korumayı iyileştirmedi. Etkisi, D'nin 20A'daki
  kazancına benzer biçimde, sapmadan sonra geç gelen galibiyetlerde görünüyor.
  - Tek deney; RL'nin gerekli ya da gereksiz olduğu sonucu çıkarılamaz.
  - Seçim, iç sonuçlara göre yapıldı; bu sonuçlar iyimser olabilir.
- 20D ve 21 başlatılmadı.

## 1. Başlangıç

- 09:46:07'de başladı. Dal `nav/v2`, HEAD `f8463f5`.
- **Önceden kalan, bu oturuma ait olmayan değişiklikler:**
  - `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`;
  - 20A'dan kalan `18B-p3-as6.md` ve `pyproject.toml`;
  - 20B'nin commit edilmemiş üç dosyası;
  - kullanıcının iki dosyası (`docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`).
- **Süre.** Kullanıcı "Oturum süresi sorunumuz yok" dedi. Bunu promptun 60 dakikalık önceden bütçesinin
  kaldırılması olarak yorumladım. Süre yine de ölçüldü; hız denetimi ve tahmin ağır işlerden önce kaydedildi
  (§4).
- **Bellek.** Başta 2,9 GB boş bellek vardı; 1 işçiyle başlandı. Hız denetiminden önce 5,0 GB boş görüldü. İşçi
  tepe belleği 0,82–1,01 GB olduğu için, hız denetiminden sonraki bütün oyunlar 2 işçiyle oynandı. Yöntem
  değişmedi.
- GPU kullanılmadı. Ağ, bulut veya indirme yok. Arka planda kalan iş yok.

## 2. Denetim (`check.json`)

- **13'ün bölünmesi.** 560 eğitim hedefi (2.240 görev), 80 durdurma hedefi (320), 160 iç hedef (640).
  - Hedef kesişimleri sıfır: eğitim, durdurma, iç ve seçim kümeleri arasında hiç ortak hedef yok.
  - Yeniden çekim yapılmadı. `sample.npz` `eb60c004…`; 48 parça karması tutuyor.
- **G₀ = 19'un B'si.** `models/B.txt` `1e57afb9…`, 19'un `training.json` kaydıyla aynı. En iyi iterasyon 54,
  ölçek 20,22.
- **20A ve D kayıtları.** 20A `manifest.json` 20B'nin denetimindeki karmayla aynı. B parçalarının hepsi tutuyor.
- **D kayıtları.** Üç PPO tohumu ve `route_audit_v1/replay.npz` 20B ile aynı.
- **20B.** Puanlayıcı `9199a97d…`, 20B `training.json` ile aynı. 48 özellik parçasının karması ve kaynak 13 parça
  karmaları tutuyor.
- Seçim kayıtlarının yalnız karmaları denetlendi; içerikleri G dondurulduktan sonra açıldı (§6).

## 3. 20B'nin keşifsel eki: doğrudan 2→10 duyarlılığı (`appendix_20B.json`)

- Bu ek G'den tamamen ayrı. Aday puanları ve TF-IDF G'ye girmiyor.
- **Kullanılan kayıtlar.** 20B puanlayıcısı yeniden eğitilmeden kullanıldı. 13'ün iç doğrulaması: 48.937 durum,
  160 hedef, 640 görev.
- **Karşılaştırma.** Aynı durumlarda, aynı N4 sırasıyla iki küme karşılaştırıldı:
  - ikili maske: {N4 ilk, ilk on içinde Bilge ilk};
  - geçerli H1'in tamamı.
- **Kurallar.**
  - Tekrarlar ayıklandı. Dolgu ve ulaşılamaz adaylar hiçbir zaman doğru sayılmadı.
  - Doğru adayı olmayan durumlar genel paydada kaldı.
  - Ara kümeler toplanmadı; 2 ile 10 doğrudan eşleştirildi.
- **Toplama.** Önce görev içinde ortalama alındı (üç tohum birlikte), sonra geçerli görevler eşit ağırlıkla
  toplandı. Bootstrap 160 iç hedef üzerinde, 2.000 ortak çekim, tohum 0. Boş çekim olmadı.

| Alt küme | Satır | Görev | Hedef | Kapsam farkı | İsabet farkı [%95] |
|---|---:|---:|---:|---:|---|
| Tümü | 48.937 | 640 | 160 | +17,94 | +0,64 [+0,11, +1,17] |
| Optimum önek | 3.864 | 640 | 160 | +21,55 | +0,67 [−0,02, +1,47] |
| d = 2 | 6.564 | 623 | 160 | +12,77 | +0,07 [−0,88, +0,93] |
| Önek ve d = 2 | 1.178 | 404 | 160 | +20,96 | +1,65 [−0,08, +3,72] |
| İlk tık | 1.920 | 640 | 160 | +16,56 | +0,31 [−0,31, +0,94] |

Ham sayılar. "Yeni kapsam" ve "seçilen", net hesabına giren satırlar:

| Alt küme | Yeni kapsam | Seçilen | Düzelen | Bozulan | Net | Kimlik |
|---|---:|---:|---:|---:|---:|---|
| Tümü | 12.867 | 1.333 | 291 | 1.075 | 549 | tutuyor |
| Optimum önek | 559 | 14 | 24 | 19 | 19 | tutuyor |
| d = 2 | 1.219 | 40 | 22 | 44 | 18 | tutuyor |
| Önek ve d = 2 | 249 | 9 | 15 | 4 | 20 | tutuyor |
| İlk tık | 318 | 6 | 3 | 3 | 6 | tutuyor |

- **Kontrol değerleri.** Promptun tablosu ve ham sayıları aynen çıktı. Tek fark d = 2 kapsam hücresi: kesin değer
  +12,7746, prompt +12,78 yazmış.
- **Kimlik.** "Seçilen + düzelen − bozulan = net" her alt kümede satır düzeyinde ve toplamda tutuyor. Net değer,
  2 ve 10 kümelerindeki isabet sayılarının farkına eşit.
- **Görev ağırlıklı düzeyler** (tüm durumlar):
  - kapsam %62,32 → %80,26;
  - isabet %54,56 → %55,20.
- **Yorum.**
  - Ham net 549 ile görev ağırlıklı +0,64 puan farklı ölçüler; birbirine çevrilmemeli.
  - 20B'deki 96 / 7.876 yalnız 4→10 adımının yeni kapsam seçim payıydı. Doğrudan 2→10'da bu pay %10,36.
  - Bu değerler galibiyete ya da tam rota kazancına çevrilemez.
  - Tanı tek bir puanlayıcı ve yalnız R0 için geçerli.

## 4. DAgger yönteminin kaydı (`plan.json`)

**Bu ayrıntılar daha önce ön kayda alınmadı; 20C promptunda seçildi.** Plan, ilk yeni oyundan önce 09:51:39'da
yazıldı.

**Bölünme.** 13'ünkü aynen kullanıldı. G deterministik olduğu için her turda görev başına tek rota oynandı.

**Motor ve gözlem.**

- 20A ile aynı motor: R0, G1 oyun kuralı, H1, k = 10, bütçe 100.
- a0 = N4 ilki; a1 = ilk ondaki en yüksek Bilge başlığı (eşitlikte ilk N4 sırası).
- Uzlaşma kendiliğinden ilerler; hedef görünürse kendiliğinden tıklanır.
- Model yalnız 12 ham R0 alanını görür (`nav_env.FEATURES` sırası). Anlaşmazlıkta p > 0,5 ise a1, değilse a0.
- Sonlu olmayan bir alan oyunu durdurur.
- R1, R2, görev kimliği, öğretmen eylemi ve gelecek adımlar gözleme girmez.
- BFS uzaklıkları yalnız etiket ve tanı içindir.
- Model adı G₁ ile oyun kuralı G1 ayrı tutuldu.

**Turlar.** 3 tur, β = 0: uzman hiçbir zaman eylemi seçmez.

- Her turda bir önceki donmuş seçici G(r−1), 2.240 eğitim görevini kendi kararlarıyla oynar.
- Parçalar 16 hedef × 4 görevden oluşur, hedefler sabit sırada. Hız denetimi 1. turun 0. parçasıdır ve yeniden
  oynanmadı.

**Uzman.** B'nin kısmi uzmanı aynen kullanıldı.

- Etiket yalnız iki öneri farklıysa ve tam biri uzaklığı bir azaltıyorsa verilir (1 = a1).
- Hiç etiket yok: ikisi de optimumsa, ikisi de değilse veya öneriler aynıysa. Bu durumlar ayrı sayıldı.
- Ulaşılamaz aday (−1) hiçbir zaman optimum sayılmaz.
- B′ etiketi yok.
- Etiketsiz anlaşmazlıklarda da karar seçicinindir.

**Eğitim.** Her tur LightGBM sıfırdan eğitildi.

- **Satırlar:** 13'ün B eğitim satırları (üç PPO tohumu) artı o tura kadarki bütün etiketli G satırları.
  - Eski satırlar kaldı; turlar arasındaki gerçek tekrarlar da kaldı.
  - Bir parça yalnız bir kez eklendi.
- **Ağırlık:** satırı olan her eğitim görevi, ölçek kadar ağırlık alır ve bu ağırlık görevin satırlarına eşit
  bölünür. Ölçek = o anki eğitim satırları / satırı olan görevler.
- **Durdurma:** 13'ün durdurma satırları aynı ölçekle kullanıldı.
- **Ayarlar:** 19'un `PARAMS`, 3.000 tur, 50 erken durdurma, tohum 0, eşik 0,5.
- İç ve seçim etiketleri eğitime girmez.

**Sürüm seçimi.**

- G₁–G₃ her biri 640 iç görevi sonuna kadar kendi kararlarıyla oynar.
- Kural: dört katmanın eşit ağırlıklı iç SPL'si en yüksek olan; tam eşitlikte erken tur.
- G₀ kontroldür, aday değil.
- Hiperparametre araması, ek tur veya sonuca göre yeniden seçim yok.

**Yenilik tanımı.** Durum = (görev, o karara kadarki ziyaret öneki). Aynı sayfa farklı geçmişle farklı durumdur.
Bir durum, aynı görevin 13'teki PPO rotalarında ve önceki turlarda yoksa yenidir.

## 5. Hız denetimi, turlar ve sürüm seçimi

### Hız denetimi (`speed.json`)

**Ölçüm.** 1. tur, ilk 16 eğitim hedefinin 64 görevi, G₀, 1 işçi.

| Ölçü | Değer |
|---|---:|
| Parça süresi | 12,2 sn (oyun başına 0,19 sn) |
| Toplam duvar süresi | 15,3 sn |
| İşçi yükleme | 2,6 sn |
| Tepe bellek | 818 MB |
| Boş bellek (önce) | 5,0 GB |

**Tahmin.** Kalan 11.776 oyun için 1 işçiyle 37,4 dk, 2 işçiyle 18,7 dk. Üç eğitim birer dakikadan kısa;
denetimler ve rapor 15–30 dk.

**Gerçekleşen.** 2 işçiyle oyunların duvar süresi:

| İş | Süre |
|---|---:|
| 1. tur (kalan 34 parça) | 169 sn |
| 2. tur | 193 sn |
| 3. tur | 200 sn |
| İç oyunlar | 3 × 60 sn |
| Seçim oyunları | 281 sn |
| **Toplam** | **≈17,3 dk** |

- Her eğitim yaklaşık 1,1 sn sürdü.
- İşçi tepe belleği en çok 1.012 MB.
- Hiçbir parça sahiplenilmedi ya da yeniden oynanmadı.

### Turlar (`training_G*.json`, `results.json` › `rounds`)

Her sütun, o turda oynayan seçicinin (G₀, G₁, G₂) 2.240 eğitim görevindeki kendi rotalarını gösterir.

| | 1. tur (G₀ oynar) | 2. tur (G₁) | 3. tur (G₂) |
|---|---:|---:|---:|
| Başarı / eşit katman SPL | %78,97 / 0,5205 | %80,04 / 0,5313 | %79,55 / 0,5307 |
| Durum / anlaşmazlık | 65.965 / 56.430 | 63.853 / 54.588 | 65.256 / 55.708 |
| Etiketli (anlaşmazlık payı) | 11.039 (%19,56) | 10.532 (%19,29) | 10.716 (%19,24) |
| Yalnız a1 / yalnız a0 doğru | 4.407 / 6.632 | 4.186 / 6.346 | 4.288 / 6.428 |
| İkisi de doğru / hiçbiri | 3.727 / 41.664 | 3.497 / 40.559 | 3.582 / 41.410 |
| Uzlaşma (etiketsiz) | 9.535 | 9.265 | 9.548 |
| Etiketlerde a1 payı | %39,9 | %39,7 | %40,0 |
| Seçicinin a1 tercihi (anlaşmazlıkta) | %19,9 | %19,0 | %16,2 |
| Etiketli durumlarda seçici hatası | %35,2 | %31,5 | %32,2 |
| Etiketli görev | 1.888 | 1.888 | 1.887 |
| Yeni durum (pay) | 57.674 (%87,4) | 50.440 (%79,0) | 48.084 (%73,7) |
| Yeni etiketli durum | 9.029 | 7.545 | 7.095 |
| Önceki turla aynı rota | — | 1.237 (%55,2) | 1.322 (%59,0) |

Seçici hatası, o turda oynayan modelin henüz eğitilmediği kendi durumlarında ölçüldü; yani örneklem dışı.

| Eğitilen model | G₀ (19 B) | G₁ | G₂ | G₃ |
|---|---:|---:|---:|---:|
| Eğitim satırı | 38.420 | 49.459 | 59.991 | 70.707 |
| Satırı olan görev | 1.900 | 1.920 | 1.925 | 1.927 |
| Ölçek | 20,22 | 25,76 | 31,16 | 36,69 |
| Görev ağırlık sapması (en çok) | — | 8·10⁻¹⁴ | 1·10⁻¹³ | 1·10⁻¹³ |
| Pozitif pay | %32,7 | %34,3 | %35,3 | %36,0 |
| En iyi iterasyon | 54 | 73 | 68 | 70 |
| Durdurma logloss | 0,5559 | 0,5502 | 0,5514 | 0,5500 |

**Model karmaları.**

- G₁ `fdd5c8ec…`
- G₂ `f467e741…`
- G₃ `1b7dfa8b…`

Her modelin bellekteki ve diskten yüklenen hâli, 13'ün 10.606 iç durumunda aynı kararları verdi.

**Turların yorumu.**

- **Etiketlenebilirlik düşük ve sabit.** Anlaşmazlıkların yalnız beşte biri etiket alıyor.
  - %74'ünde iki öneriden hiçbiri optimum değil.
  - Özellikle optimumdan sapıldıktan sonra kısmi uzman çoğunlukla susuyor, çünkü düzeltme iki önerinin dışında.
  - Bu, DAgger'ın sapmadan sonra toparlanmayı öğretme gücünü baştan sınırlıyor.
- **Seçici hatası azalıyor ama yavaş.** G₀'ın kendi durumlarında %35,2 olan hata %31,5'e iniyor, sonra %32,2'de
  duruyor.
- **a1 tercihi düşüyor.** Seçicinin a1 tercihi düşerken etiketlerdeki a1 payı %40'ta sabit. Yani etiketsiz
  anlaşmazlıkların büyük kütlesi seçicinin genel eğilimini belirliyor.
- **Ziyaret dağılımı oturmadı.** Üç turda yeni durum payı %87 → %79 → %74; rotaların yalnız %55–59'u önceki turla
  aynı.

### Sürüm seçimi (`selection_choice.json`)

Eşit katman iç SPL'si; 640 görev, 160 hedef, 2.000 çekim.

| Model | İç SPL [%95] | Başarı | Optimal@0 | Optimal@1 | Ağır sapma |
|---|---|---:|---:|---:|---:|
| G₁ | 0,5118 [0,4568, 0,5640] | %81,72 | %27,03 | %41,72 | %33,91 |
| G₂ | 0,5127 [0,4587, 0,5658] | %80,47 | %27,81 | %42,19 | %35,47 |
| **G₃** | **0,5169 [0,4635, 0,5687]** | %80,16 | %27,34 | %41,56 | %34,22 |

- Kurala göre **G₃** seçildi.
- Farklar güven aralığının çok altında; seçim pratikte gürültüyle belirlendi. Bu iç sonuçlar seçim için
  kullanıldığından iyimser olabilir.
- G₃ donduruldu:
  - model `1b7dfa8b…`, eğitim kaydındaki karmayla aynı;
  - tek iş parçacığıyla ve varsayılan iş parçacığıyla aynı kararları veriyor.
- Seçim oyunları bu adımdan sonra açıldı.

## 6. Seçim karşılaştırması (`results.json`, keşifsel)

**Kapsam.**

- G₃ yalnız bir kez, 3.200 seçim görevinde oynandı.
- B (20A parçaları) ve D0–D2 (v1 kayıtları) yeniden oynanmadan eşleştirildi. Eksik eş veya kimlik uyuşmazlığı
  yok.

**Yöntem.**

- D'nin üç tohumu görev içinde ortalandı. Dört katman eşit ağırlıklı.
- 800 hedef, 2.000 ortak çekim, tohum 0, eşli %95 aralık.

### Düzeyler ve farklar

| Ölçü | G | B | D | G − B | D − G | D − B (20A) |
|---|---:|---:|---:|---|---|---|
| Başarı | %80,28 | %79,31 | %81,25 | +0,97 [+0,00, +1,97] | +0,97 [−0,09, +2,02] | +1,94 [+1,01, +2,92] |
| SPL | 0,5033 | 0,5035 | 0,5049 | −0,0002 [−0,0049, +0,0044] | +0,0017 [−0,0057, +0,0088] | +0,0014 [−0,0061, +0,0088] |
| Optimal@0 | %26,75 | %26,84 | %26,16 | −0,09 [−0,66, +0,47] | −0,59 [−1,43, +0,25] | −0,69 [−1,63, +0,21] |
| Optimal@1 | %40,53 | %41,09 | %40,98 | −0,56 [−1,31, +0,19] | +0,45 [−0,64, +1,55] | −0,11 [−1,19, +0,96] |
| Ağır sapma | %36,31 | %36,41 | %36,33 | −0,09 [−0,91, +0,75] | +0,02 [−1,46, +1,53] | −0,07 [−1,51, +1,40] |

- **Toplam denetimi.** D − G + G − B = D − B beş ölçünün hepsinde noktada tam, tekrarlarda en çok 7·10⁻¹⁸ sapmayla
  tutuyor.
- **Başarı farkı payı.** D − B'nin +1,94 puanlık başarı farkı, nokta tahmininde G − B ve D − G arasında eşit
  bölünüyor (+0,97 / +0,97). Bu bir "kapatılan pay" yüzdesi değil. SPL'de farklar sıfıra çok yakın olduğu için
  oran verilmedi.
- **G − B başarı aralığı.** Alt sınır 1·10⁻¹⁹, yani sıfırda. Bazı çekimlerde fark tam sıfır çıkıyor.
- **D tohumları − G.**

  | Ölçü | D0 | D1 | D2 |
  |---|---|---|---|
  | Başarı | +0,41 [−0,78, +1,50] | +1,28 [+0,16, +2,47] | +1,22 [+0,09, +2,38] |
  | SPL | −0,0011 | +0,0049 | +0,0011 |

  Bütün SPL aralıkları sıfırı içeriyor.

**d₀ katmanlarına göre G − B** (nokta):

| Ölçü | d₀ = 2 | 3 | 4 | 5+ |
|---|---:|---:|---:|---:|
| Başarı | +0,25 | +1,12 | +1,75 | +0,75 |
| SPL | +0,0011 | −0,0023 | +0,0014 | −0,0011 |
| Optimal@1 | −0,13 | −0,37 | −0,75 | −1,00 |

**d₀ katmanlarına göre D − G** (nokta):

| Ölçü | d₀ = 2 | 3 | 4 | 5+ |
|---|---:|---:|---:|---:|
| Başarı | +0,75 | +1,04 | +0,54 | +1,54 |
| SPL | −0,0064 | +0,0074 | +0,0004 | +0,0054 |

### Galibiyetler, eğri ve SPL ayrışması

**Ek tık (galibiyetlerde).**

| | Galibiyet | Medyan | p90 | Ek tık 0 | ≤ 1 | > 10 |
|---|---:|---:|---:|---:|---:|---:|
| G | 2.569 | 1 | 34 | 856 | 1.297 | 531 |
| B | 2.538 | 1 | 33 | 859 | 1.315 | 503 |
| D (3 tohum) | 7.800 | 1 | 36 | 2.511 | 3.934 | 1.688 |

**Eşler.**

- G − B (3.200 eş):
  - ikisi de kazandı 2.495; yalnız G 74; yalnız B 43; ikisi de kaybetti 588;
  - ortak galibiyetlerde tık farkı ortalama −0,24, medyan 0.
- D − G (9.600 eş):
  - ikisi de kazandı 7.532; yalnız D 268; yalnız G 175; ikisi de kaybetti 1.625;
  - ortak galibiyetlerde tık farkı −0,39.
- **Tek tarafın kazandığı oyunlarda ek tık:**
  - yalnız G: ortalama 62,1, medyan 77;
  - yalnız B: 64,9, medyan 83.

  İkisinde de çoğu galibiyet 10'dan fazla ek tıkla geliyor (64 / 39).

**Kazanma eğrisi** (d₀ + k içinde kazanma, eşit katman):

| k | G | B | D | G − B | D − G |
|---|---:|---:|---:|---|---|
| 0 | %26,75 | %26,84 | %26,16 | −0,09 [−0,66, +0,47] | −0,59 [−1,43, +0,25] |
| 1 | %40,53 | %41,09 | %40,98 | −0,56 [−1,31, +0,19] | +0,45 [−0,64, +1,55] |
| 3 | %52,37 | %52,66 | %52,57 | −0,28 [−1,13, +0,56] | +0,20 [−0,98, +1,40] |
| 5 | %58,69 | %58,41 | %58,04 | +0,28 [−0,66, +1,22] | −0,65 [−2,01, +0,75] |
| 10 | %63,69 | %63,59 | %63,67 | +0,09 [−0,75, +0,91] | −0,02 [−1,53, +1,46] |
| 20 | %67,63 | %67,63 | %69,11 | +0,00 [−1,03, +1,06] | +1,49 [+0,05, +2,91] |
| 50 | %75,12 | %74,16 | %76,44 | +0,97 [+0,03, +1,97] | +1,31 [−0,00, +2,63] |
| Tüm bütçe | %80,28 | %79,31 | %81,25 | +0,97 [+0,00, +1,97] | +0,97 [−0,09, +2,02] |

**G − B SPL ayrışması.**

- Ortak galibiyetler −0,0019 [−0,0061, +0,0021].
- Yalnız G'nin kazandıkları +0,0031 [+0,0016, +0,0050].
- Yalnız B'nin kazandıkları −0,0014 [−0,0028, −0,0005].
- Toplam −0,0002.

Kısa rotalarda küçük bir kayıp, geç galibiyetlerdeki kazancı siliyor.

### İlk optimum kaybı (20A tanımı)

Her hücrede G / B:

| Katman | Risk altındaki oyun | Kayıp | Yanlış ikili seçim | H1'in başka sırası (uzlaşma + anlaşmazlık) | H1 dışı |
|---|---:|---:|---:|---:|---:|
| d = 2 | 2.046 / 2.042 | 1.190 / 1.183 | 167 / 168 | 409 / 406 | 614 / 609 |
| d = 3 | 2.148 / 2.145 | 902 / 903 | 169 / 171 | 400 / 398 | 333 / 334 |
| d = 4+ | 1.600 / 1.600 | 252 / 255 | 68 / 73 | 132 / 129 | 52 / 53 |
| İlk tık | 3.200 / 3.200 | 1.036 / 1.039 | 167 / 170 | 474 / 474 | 395 / 395 |
| **Tümü** | 3.200 / 3.200 | **2.344 / 2.341** | **404 / 412** | 941 (186 + 755) / 933 (181 + 752) | **999 / 996** |

- B'nin satırı 20A ve 20B ile aynı. Geçerli optimumu olmayan kayıp yok.
- **G optimum rotayı B'den daha iyi korumuyor.** Yanlış ikili seçim 8 azalmış, öbür sınıflar birkaç oyun artmış.
  Kayıpların yalnız %17'si iki öneri arasındaki seçimden kaynaklanıyor; aday sınırı sürüyor.
- **İkisinin de saptığı 2.309 görev.**
  - Başarı: G %72,67, B %71,42.
  - Yalnız G 72 kez kazandı, yalnız B 43 kez.
  - Ortak galibiyetlerde tık farkı −0,37.
  - Yalnız G'nin optimumu kaybettiği görev 35, yalnız B'nin 32.

  Nedensel sonuç çıkarılmıyor.
- **Zamanlama (G, seçim).**
  - Oyun başına ortalama 0,17 sn, p95 0,56 sn.
  - Karar gecikmesi 0,09 ms, p95 0,14 ms.
  - 80.899 politika adımı; anlaşmazlıkta a1 payı %17,0.

## 7. Yorum soruları

1. **Etiketlenebilirlik ve seçici hatası turlarda nasıl değişti?**
   - Etiketlenebilirlik %19,6 → %19,3 → %19,2; neredeyse sabit.
   - Seçici hatası %35,2 → %31,5 → %32,2. Biraz azaldı ama turdan tura istikrarlı değil.
   - Yeni durum payı yüksek kaldı, yani ziyaret dağılımı üç turda oturmadı.
2. **G optimum rotayı B'den daha iyi koruyor mu?** Hayır.
   - İlk optimum kaybı 2.344'e 2.341.
   - Optimal@0 −0,09, Optimal@1 −0,56 puan; ikisi de sıfırı içeriyor.
3. **D'nin başarı farkı azaldı mı, kazanç nereden geliyor?**
   - Nokta tahmininde D − G başarı farkı +0,97; D − B'de +1,94.
   - G'nin kazancı kısa rotalarda değil, 20 ek tıktan sonraki galibiyetlerde.
   - SPL'de G ile B ayırt edilemiyor.
4. **Olası açıklamalar ayrılamıyor.** Ek veri, değişen ziyaret dağılımı ve tur seçimi birlikte etkili olabilir.
   - G₃'ün seçimi iç SPL'de gürültü düzeyindeki bir farka dayanıyor.
   - Tek deneyden RL'nin gerekli ya da gereksiz olduğu sonucu çıkmaz.
5. **Aday sınırı sürüyor.** Kayıpların %83'ünde iki öneride doğru aday yok.
   - Kısmi uzman bu durumları hiç etiketleyemiyor; DAgger bu sınırı aşamaz.
   - 20A ve 20B'nin tabloları ve kararları değişmedi.

## 8. Komutlar, testler ve çıktılar

**Ortam.** Python `.venv`, CPU. Modüller `src/` içinden çalıştırıldı.

```
python -m nav_dagger check
python -m nav_dagger appendix
python -m nav_dagger register
python -m nav_dagger speed --workers 1
python -m nav_dagger rollout --round 1 --workers 2   # speed chunk kept, 34 chunks played
python -m nav_dagger train --round 1                 # 1st attempt stopped by a wrong guard, nothing written
python -m nav_dagger rollout --round 2 --workers 2 ; python -m nav_dagger train --round 2
python -m nav_dagger rollout --round 3 --workers 2 ; python -m nav_dagger train --round 3
python -m nav_dagger inner --round 1|2|3 --workers 2
python -m nav_dagger select
python -m nav_dagger selection --workers 2
python -m nav_dagger report
```

**Hata ve düzeltme.** İlk `train --round 1` denemesi bir korumada durdu. Koruma, rollout görevlerinin bölümünü 13'ün
durum dizisiyle (`part`) sorguluyordu; doğrusu görev dizisi (`sample["part"]`). Düzeltildi, hiçbir çıktı
yazılmamıştı ve aynı komut yeniden çalıştırıldı.

**Kod sürümleri.** Kod, oturum içinde üç kez yalnız oyun dışı kısımlarda değişti:

| Değişiklik | Sonraki kod karması | Bu kodla üretilen kayıtlar |
|---|---|---|
| — (denetim) | `1d2f60dc` | `check.json` |
| Ekteki düzey hesabı | `066c2fa9` | ek, plan, hız, 1. tur oyunları |
| Eğitim koruması | `2eb91984` | eğitimler, 2–3. tur ve iç oyunlar, seçim kararı |
| Rapora sınıf dökümü eklendi | `ce0d2ed7` | seçim oyunları, `results.json` |

Oyun, etiket ve eğitim mantığı bu değişikliklerden etkilenmedi. Plan sözlüğü her aşamada `plan.json` ile
karşılaştırıldı ve hep aynıydı.

**Testler.** Yalnız ilgili dosyalar çalıştırıldı:

```
python -m pytest -q tests/test_nav_dagger.py tests/test_nav_action_space.py tests/test_nav_four_agents.py tests/test_nav_selectors.py
```

- Sonuç: 45 geçti (11'i yeni).
- Ruff: `src/nav_dagger.py` ve `tests/test_nav_dagger.py` temiz.
- Yeni testlerin kapsadığı alanlar:
  - etiket maskesi ve ulaşılamaz aday;
  - bilgi sızıntısı ve β = 0 (bozuk uzaklıklarla rota, eylem ve gözlem aynı kalıyor);
  - görev ağırlıkları;
  - parça sürdürme, sahiplenme ve değişen modelde durma;
  - hedef bölünmesi;
  - eşik ve eşitlik;
  - sürüm seçimi;
  - ortak bootstrap ve fark toplamı;
  - doğrudan 2→10 net kimliği.

**Çıktılar.** `data/interim/trwiki/20261001/nav/v2_local/20C/` (29 MB):

| Dosya | SHA-256 |
|---|---|
| `check.json` | `94b9d2d0…` |
| `appendix_20B.json` | `2e8c95a6…` |
| `plan.json` | `8dba81c5…` |
| `speed.json` | `b76cf813…` |
| `training_G1.json` | `2841dca7…` |
| `training_G2.json` | `e493e7ea…` |
| `training_G3.json` | `ef55ac80…` |
| `models/G1.txt` | `fdd5c8ec…` |
| `models/G2.txt` | `f467e741…` |
| `models/G3.txt` | `1b7dfa8b…` |
| `selection_choice.json` | `5e9fc26a…` |
| `results.json` | `75fabe17…` |
| `manifest.json` | `625c82ee…` (205 parça) |
| `run_log.txt` | `e9d7b28c…` |
| `selection_log.txt` | `c75e7c20…` |

**Son kod karmaları.**

- `src/nav_dagger.py`: `ce0d2ed7e4b37a448f84c161bd0131001a951a3483db17de8ed42de965623351`
- `tests/test_nav_dagger.py`: `324d3239…`

## 9. Dosyalar

**Bu oturumda yeni:**

- `src/nav_dagger.py`
- `tests/test_nav_dagger.py`
- `docs/navigasyon-v2-oturumlar/20C-p4-dagger.md`

Bu oturumda değiştirilen başka dosya yok.

**Önceden kalan, bu oturuma ait olmayan:**

- 20B'nin commit edilmemiş dosyaları:
  - `src/nav_action_space.py`
  - `tests/test_nav_action_space.py`
  - `docs/navigasyon-v2-oturumlar/20B-p4-eylem-alani.md`
- 20A'dan kalan `docs/navigasyon-v2-oturumlar/18B-p3-as6.md` ve `pyproject.toml`.
- `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`.
- Kullanıcının dosyaları: `docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`.

## 10. Commit önerisi (yalnız öneri)

```
Train the optional DAgger selector G over three beta-0 rounds and compare it with B and D (P4.3, session 20C)
```

**Önerilen dosyalar:**

- `src/nav_dagger.py`
- `tests/test_nav_dagger.py`
- `docs/navigasyon-v2-oturumlar/20C-p4-dagger.md`

Veri ve model önerilmiyor.

- 20C modülü 20B'nin `nav_action_space.py` dosyasını içe aktarıyor. Bu yüzden 20B commit'i önce, ya da birlikte
  atılmalı.
- 10 raporundaki değişiklik ve kullanıcının iki dosyası dışarıda kalmalı.

## 11. Codex incelemesi

**İncelenecek:** bu rapor ve `src/nav_dagger.py`.

**En önemli bulgu.** Üç turluk DAgger (β = 0, B'nin kısmi uzmanı) SPL'yi değiştirmedi:

- G − B −0,0002 [−0,0049, +0,0044].
- İlk optimum kaybı 2.344'e 2.341.
- Başarıyı yalnız geç galibiyetlerde +0,97 [+0,00, +1,97] puan artırdı.

Kısmi uzman anlaşmazlıkların yalnız beşte birini etiketleyebiliyor. Kayıpların çoğu iki önerinin dışında kalıyor.

**Codex şunlara bakmalı:**

- `b_rows` ile 19'un `labels(...)["B"]` eşdeğerliği.
- `stage_train` içindeki satır birleştirme ve ölçek.
- `run_chunks` içindeki sürdürme ve sahiplenme.
- Yenilik anahtarı (`prefix_keys` ve 13 öneki).
- `stage_report` içindeki fark toplamı ve ilk kayıp tabloları.

**Kullanıcı kararları:**

1. G'nin sonucu (SPL farkı yok, geç galibiyette küçük artış) P4 kararına nasıl girsin?
2. 20D (CMA-ES) ayrı bütçeyle başlatılsın mı?

**20C burada bitti.** 20D ve 21 için kod, veri, hız denemesi veya koşu başlatılmadı. Kullanıcı değerlendirmesi, ayrı
açık onay ve ilgili prompt bekleniyor.
