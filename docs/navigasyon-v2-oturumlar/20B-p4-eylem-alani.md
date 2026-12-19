# 20B · P4 · Eylem alanı ve öğrenilebilirlik · devir raporu

18 Aralık 2026 · Oturum 23:05–23:26 · Dal `nav/v2`, HEAD `f8463f5` · Yalnız CPU

**Oturum durumu: TAMAMLANDI.**

**Ana sonuçlar:**

- **20A kayıtlardan kapatıldı.** Promptun bütün kontrol değerleri kayıtlardan aynen yeniden hesaplandı; fark
  çıkmadı.
  - D − B SPL +0,0014 [−0,0061, +0,0088]. Kazanma eşiği konmadı; üstünlük veya eşdeğerlik ilan edilmedi.
  - SPL farkı üç parçaya ayrıldı:
    - ortak galibiyetler −0,002574 [−0,009760, +0,004163];
    - yalnız D'nin kazandıkları +0,005142 [+0,002953, +0,007776];
    - yalnız B'nin kazandıkları −0,001132 [−0,001671, −0,000702].

    Toplam her bootstrap tekrarında ana farka eşit.
  - D'nin başarı farkı uzun rotalı galibiyetlerden geliyor:
    - Fark ek tık sınırı 10 olana kadar sıfır civarında kalıyor, ancak k ≥ 20'de ortaya çıkıyor (+1,49 / +2,28 /
      +1,94 puan).
    - Yalnız D'nin kazandığı oyunlarda ek tık ortalaması 49,1, medyanı 52.
- **İlk optimum kaybı.** B'de 2.341, D'de 7.089 kayıp var. Kayıpların yalnız %17,6'sı (B) ve %19,1'i (D) iki öneri
  arasında yanlış seçim. Gerisinde iki öneride hiç doğru aday yok.
  - Bu durumlarda doğru adayı ilk kez sunan genişleme:
    - 2→3: B'de 264, D'de 784;
    - 3→4: B'de 49, D'de 135;
    - 4→10: B'de 620, D'de 1.877;
    - H1'in de dışında kalan: B'de 996, D'de 2.942.
  - D'nin durumları PPO çalıştırılmadan, kayıtlı eylemlerden yeniden kuruldu. Kayıtla 0 fark var.
- **Tam rota erişilebilirliği** (seçim, 3.200 görev).
  - Erişilebilir görev sayısı: ikili 1.228, üçlü 1.468, dörtlü 1.494, H1 2.137.
  - Genişlemelerin eklediği görev sayısı (yüzde puan):
    - 2→3: +240 (+7,50 [+6,50, +8,56]);
    - 3→4: +26 (+0,81 [+0,47, +1,22]);
    - 4→10: +643 (+20,09 [+18,34, +21,81]).
  - Bir durumda yerel olarak doğru ek aday bulunması, rotanın tamamının açılması anlamına gelmiyor. Örneğin 2→3
    fırsatlarının yalnız %42–43'ü, rotası tam olarak üçlüde açılan görevlerde.
- **Öğrenilebilirlik** (13'ün iç doğrulaması, 48.937 durum, tek aday puanlayıcısı).
  - Kusursuz seçim kapsamı genişledikçe büyüyor (görev ağırlıklı): %62,3 → 67,8 → 70,0 → 80,3.
  - Puanlayıcının ilk seçim isabeti ise neredeyse sabit: %54,6 → 54,9 → 55,1 → 55,2.
  - Yeni kapsamın isabete dönüşen kısmı küçük:
    - 2→3: 3.243 yeni durumun 800'ü seçildi, ama düzelen 218'e karşı bozulan 864 seçim var. Net
      +0,32 [−0,05, +0,72].
    - 3→4: net +0,19 [+0,03, +0,37].
    - 4→10: 7.876 yeni durumun yalnız 96'sı seçildi. Net +0,13 [−0,13, +0,41].
- **Karar.** Hiçbir genişleme için bu verilerle kontrollü oyun deneyi önermiyorum; karar açık bırakıldı.
  - Rota kapsamı en çok 4→10'da, yerel fırsat en çok 2→3'te artıyor.
  - Ama ücretsiz R0 özellikleriyle eğitilen puanlayıcı ek seçenekleri isabete çeviremiyor.
- Yeni oyun, RL, teyit veya test yok. 20C, 20D ve 21 başlatılmadı.

## 1. Başlangıç

- **Git:** dal `nav/v2`, HEAD `f8463f5`. Kullanıcı 20A'yı bu commit'le kaydetti; `nav_four_agents.py`, testleri, 20A
  ve 19 raporları içinde.
- **Önceden kalan, bu oturuma ait olmayan değişiklikler:**
  - `docs/navigasyon-v2-oturumlar/18B-p3-as6.md` ve `pyproject.toml`. Bunlar 20A'nın değişiklikleri ama
    `f8463f5`'e girmemiş; içerikleri 20A raporunda anlatılıyor.
  - `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`.
  - Kullanıcının izlenmeyen iki dosyası: `docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`.
- **Okunan önkoşullar:**
  - ön kayıt, plan P4.2, v1 rota tanısı;
  - 12, 13, 18A, 19 ve 20A raporları;
  - `src/nav_route_limits.py`.
- Kullanıcı süre sınırı koymadı ("oturum süresi sorunumuz yok").
- Kod `src/nav_action_space.py`, çıktılar `data/interim/trwiki/20261001/nav/v2_local/20B/`.

## 2. Denetim ve ön kayıt

**`check`** (1,5 sn, hata yok):

- **20A:**
  - `plan.json`, `manifest.json`, `results.json`, `check.json`, `common_states.json` ve `play_log.txt` karmaları
    kaydedildi (20A raporundakilerle aynı);
  - 80 / 80 parçanın karması manifest'le aynı;
  - `nav_four_agents.py` karması (`7b945434…`) 20A planınınkiyle aynı.
- **Seçim kümesi:** 800 hedef × 4 katman, 3.200 görev, her hedefte katman başına bir görev. 28.800 oyun kaydı:
  A 3.200, B 3.200, B′ 3.200, C 9.600, D 9.600.
- **A ve D kayıtları:** altı karma 20A'dakilerle aynı.
- **`limits.npz`:**
  - `b5164a66…`, düzeyler 2 / 3 / 4 / 10 / 20 / 50 / 100;
  - erişilebilir görev sayısı 1.228 / 1.468 / 1.494 / 2.137.
- **12 ve 18A parçaları:**
  - manifest karmaları tutuyor, oyun sırası ve hedefler seçim kümesiyle aynı;
  - 12'nin H1'i görev bazında `limit ≤ 10` ile aynı;
  - H1 2.137, H6 2.296, H8 2.353; çözülemeyen görev yok.
- **Sıralayıcılar:** N4 `f02cecbb…`, A LambdaRank (TF-IDF) `25d6e446…`. İkincisi 12'nin kaydettiği kimlikle aynı.
  `nav_route_limits.py` `204c45c5…`.
- **13:** `sample.npz` `eb60c004…`, `distances.npz` `3a9f1ab2…`, `manifest.json` `5f129a65…`; 48 parçanın hepsi
  manifest'le aynı.

**`nav_route_limits.py` kodlaması gözden geçirildi.** `proposal_costs`, her bağlantıya o bağlantıyı içeren en dar
kümeyi atıyor:

- N4 birincisi ve Bilge birincisi 2;
- N4 ikincisi 3;
- TF-IDF birincisi 4;
- ilk 10 için 10.

Atamalar sırayla yapıldığından aynı öneri daha dar kümede kalıyor ve yerine yedek eklenmiyor. Ziyaret geçmişi dal
başına tutuluyor, uzaklığı 1 olan sayfada hedefe otomatik tıklanıyor. Bu tanım 20B'nin `membership` işleviyle aynı.
İç içelik görev düzeyinde de doğrulandı: hiçbir görev dar kümede erişilebilir olup geniş kümede erişilemez değil.

**Ön kayıt.** `plan.json` (`5c45fefc…`, 23:18:34), yeni sonuçlardan önce yazıldı. Hepsi bu dosyada sabit:

- bütün tanımlar ve kümeler;
- eğitim / durdurma / iç doğrulama ayrımı;
- R0 özellik listesi, etiket ve ağırlık kuralı;
- pozitifsiz durumların işlenişi;
- LightGBM ayarları (19'un `PARAMS`'ı, arama yok);
- eşitlik kuralı, ölçütler ve bootstrap.

Sonraki bütün aşamalar planı koddakiyle karşılaştırıyor. Bütün çıktılar aynı kod sürümünden (`0dafefcb…`).

## 3. 20A'nın kapatılması (keşifsel ek)

**Yöntem.** Her D tohumu, aynı görevdeki B oyunuyla eşleştirildi: 9.600 eşleşme. Bu eşleşmeler bağımsız görev
sayılmadı; çünkü:

- tohumlar görev içinde ortalandı;
- d₀ = 2 / 3 / 4 / 5+ katmanları eşit ağırlıklı;
- bootstrap 20A'nın ortak çekilişleriyle yapıldı: 800 hedef, dört görevi ve tohumlarıyla birlikte, 2.000 tekrar,
  tohum 0, yüzdelik %95 aralık.

Ana farklar 20A `results.json`'daki değerlerle 1e-12 içinde aynı. Bu değerlendirmede önceden belirlenmiş bir kazanan
eşiği yok ve sonradan da konmadı.

### 3.1 Galibiyetler ve ek tıklar

Eşleşmeler (D tohumu × B): ikisi de kazandı 7.501, yalnız D 299, yalnız B 113, ikisi de kaybetti 1.687.

| Grup | Oyun | Ek tık: ortalama / medyan / p90 | 0 ek tık | ≤ 1 ek tık | > 10 ek tık |
|---|---:|---|---:|---:|---:|
| D'nin kendi galibiyetleri | 7.800 | 9,59 / 1 / 36 | 2.511 | 3.934 | 1.688 |
| B'nin kendi galibiyetleri | 2.538 | 9,43 / 1 / 33 | 859 | 1.315 | 503 |
| Ortak galibiyetler, D | 7.501 | 8,01 / 1 / 27 | 2.500 | 3.920 | 1.436 |
| Ortak galibiyetler, B | 7.501 | 8,66 / 1 / 30 | 2.575 | 3.943 | 1.402 |
| Yalnız D kazandı | 299 | **49,12 / 52** / 85 | 11 | **14** | **252** |
| Yalnız B kazandı | 113 | **60,65 / 62** / 95 | 2 | **2** | **107** |

Ortak galibiyetlerde D − B tık farkı ortalama −0,65, medyan 0. D'nin ortalaması daha düşük, ama tam optimum
galibiyeti B'de daha çok (2.575'e karşı 2.500).

### 3.2 Başarı ve L ≤ d₀ + k

Payda bütün görevler; kayıplar her eşikte 0. Değerler yüzde puan.

| k | D | B | D − B [%95 GA] | d₀ = 2 / 3 / 4 / 5+ |
|---|---:|---:|---|---|
| 0 | 26,16 | 26,84 | −0,69 [−1,63, +0,21] | −0,88 / +0,04 / −0,83 / −1,08 |
| 1 | 40,98 | 41,09 | −0,11 [−1,19, +0,96] | −0,83 / +0,83 / +0,04 / −0,50 |
| 3 | 52,57 | 52,66 | −0,08 [−1,39, +1,21] | −1,00 / +0,04 / +0,17 / +0,46 |
| 5 | 58,04 | 58,41 | −0,36 [−1,88, +1,07] | −0,33 / −0,58 / −0,79 / +0,25 |
| 10 | 63,67 | 63,59 | +0,07 [−1,40, +1,51] | −0,13 / +0,33 / −0,29 / +0,37 |
| 20 | 69,11 | 67,63 | +1,49 [+0,16, +2,80] | +1,17 / +2,08 / +0,96 / +1,75 |
| 50 | 76,44 | 74,16 | +2,28 [+1,04, +3,56] | +1,88 / +2,37 / +2,12 / +2,75 |
| Sınırsız (bütçe 100) | 81,25 | 79,31 | +1,94 [+1,01, +2,92] | +1,00 / +2,17 / +2,29 / +2,29 |

Kontroller: k = 0 Optimal@0'a, k = 1 Optimal@1'e, k = 10 ağır sapmanın tümleyenine, sınırsız satır başarıya eşit. Bu
eğriden yeni bir başarı eşiği seçilmedi.

### 3.3 SPL ayrıştırması

Her eşleşmede ΔSPL = SPL(D) − SPL(B) şu göstergelerle ayrı ayrı çarpıldı:

- ortak galibiyet;
- yalnız D'nin galibiyeti;
- yalnız B'nin galibiyeti.

Her katkı bütün eşleşmeler üzerinden, ana farkla aynı ağırlıkla hesaplandı. Ortak kayıpların katkısı 0.

| Katkı | Değer [%95 GA] | d₀ = 2 / 3 / 4 / 5+ |
|---|---|---|
| Ortak galibiyetler | −0,002574 [−0,009760, +0,004163] | −0,00693 / −0,00033 / −0,00194 / −0,00110 |
| Yalnız D | +0,005142 [+0,002953, +0,007776] | +0,00294 / +0,00592 / +0,00476 / +0,00694 |
| Yalnız B | −0,001132 [−0,001671, −0,000702] | −0,00132 / −0,00055 / −0,00109 / −0,00156 |
| **Toplam = D − B** | **+0,001437 [−0,006074, +0,008815]** | −0,00531 / +0,00505 / +0,00173 / +0,00428 |

- Toplam nokta tahmininde ana farka eşit. Her bootstrap tekrarında en büyük mutlak fark 8,7·10⁻¹⁸. Aralık uçları
  toplanmadı.
- **Tek tohumlar** (ortak / yalnız D / yalnız B / toplam):
  - tohum 0: −0,0040 / +0,0046 / −0,0019 / −0,0013;
  - tohum 1: +0,0003 / +0,0052 / −0,0007 / +0,0047;
  - tohum 2: −0,0040 / +0,0056 / −0,0007 / +0,0009.

**Okuma (betimsel):**

- **Uzun rotayla kazanma.** D'nin başarı farkı yalnız D'nin kazandığı oyunlardan geliyor. Bu oyunların 252 / 299'u
  10'dan fazla ek tıkla, yalnız 14'ü en çok bir ek tıkla kazanıldı. Her biri SPL'ye küçük katkı veriyor; toplamı
  +0,0051.
- **Kısa rota bulma.** Ortak galibiyetlerde D ortalamada daha az tık kullanıyor. Ama SPL, bir iki fazla tıkı büyük
  sapmalardan daha çok cezalandırıyor. B'nin daha çok tam optimum galibiyeti olduğundan bu katkı B lehine: −0,0026.
  Aralığı sıfırı içeriyor.
- **Nedensel toparlanma iddiası yok.** "Yalnız D kazandı" kümesi iki politikanın kendi rotalarına bağlı. Veriler,
  D'nin saptıktan sonra hedefe daha iyi döndüğünü değil, bu oyunların sonunda kazanıldığını gösteriyor.

## 4. İlk optimum kaybı ve yerel fırsat

**Tanım:**

- Kaydedilmiş adımlarda karar öncesi tık + kalan d = d₀ iken seçilen öneri optimum değilse, optimum ilk kez
  kaybedilir. Her optimum dal kabul edilir.
- Otomatik anlaşma politika hatası sayılmaz; ayrı sınıfta tutulur.
- Her (tohum, görev) için ya tek bir ilk kayıp var ya da optimum galibiyet:
  - B: 2.341 + 859 = 3.200;
  - D: 7.089 + 2.511 = 9.600.

  Optimum galibiyet sayıları oyun kayıtlarındaki L = d₀ galibiyetlerine eşit.

**D'nin yeniden kurulması.**

- Kayıtlarda D'nin rotası yok. İlk kayba kadarki durumlar grafla ve D'nin kayıtlı eylemleriyle yeniden kuruldu:
  N4 sıralaması, Bilge, kayıtlı politika eylemi.
- PPO çalıştırılmadı, yeni rota oynanmadı.
- 9.600 oyunun hepsi `replay.npz` ile karşılaştırıldı:
  - ilk kaybın adımı ve kalan d;
  - a0 / a1'in doğruluğu;
  - en iyi optimum N4 sırası;
  - anlaşma;
  - `first_error` kodu.

  **Fark: 0.**
- B'nin durumları 20A parçalarında kayıtlı. Yalnız ilk kayıp durumlarında TF-IDF birincisi hesaplandı.

### 4.1 Sınıflar ve genişleme

"Yerel fırsat", ilk kayıp durumunda ikilide doğru öneri yokken doğru adayı ilk kez sunan en küçük genişleme.

| | B | D (3 tohum) |
|---|---:|---:|
| İlk kayıp | 2.341 | 7.089 |
| Yanlış seçim (ikilide doğru öneri vardı) | 412 | 1.351 |
| İlk 10'da, iki önerinin dışında: anlaşma / anlaşmazlık | 181 / 752 | 529 / 2.267 |
| İlk 10'un dışında | 996 | 2.942 |
| **Aday sınırlaması payı** (payda: ilk kayıplar) | **%82,4** | **%80,9** |
| Yerel fırsat 2→3 (N4 ikincisi) | 264 | 784 |
| Yerel fırsat 3→4 (TF-IDF birincisi) | 49 | 135 |
| Yerel fırsat 4→10 (ilk 10'un geri kalanı) | 620 | 1.877 |
| H1 dışında | 996 | 2.942 |

- D'nin sınıfları `first_error` kodlarıyla birebir aynı: 2.942 / 2.796 / 1.351.
- Aday sınırlaması payı yalnız ilk kayıpların oranı. Görevlerin kurtarılabilir yüzdesi olarak okunmamalı.
- **Yanlış seçimler yeni kapsam sayılmadı.** Bu durumların bazılarında geniş kümelere de doğru aday giriyordu:
  - B'nin 412 yanlış seçiminden 74'ünde üçlü, 80'inde dörtlü, 235'inde ilk 10 ek doğru aday ekliyordu;
  - D'de bu sayılar 1.351'de 283 / 304 / 772.
- **İlk kayıp durumlarında fiilî benzersiz aday sayısı:**

  | Küme | B | D |
  |---|---|---|
  | İkili | 1 aday: 375, 2 aday: 1.966 | 1 aday: 1.098, 2 aday: 5.991 |
  | Üçlü | 2 aday: 782, 3 aday: 1.559 | 2 aday: 2.330, 3 aday: 4.759 |
  | Dörtlü | 2 / 3 / 4 aday: 570 / 1.514 / 257 | 2 / 3 / 4 aday: 1.693 / 4.670 / 726 |
  | İlk 10 | 10'dan kısa liste: 46 | 10'dan kısa liste: 153 |

### 4.2 Kalan uzaklığa ve ilk tıka göre

Hücre: ilk kayıp / o duruma optimumu bozmadan ulaşan oyun. Ardından yanlış seçim; yerel fırsat 2→3 / 3→4 / 4→10;
H1 dışında.

| | B | D (3 tohum) |
|---|---|---|
| d = 2 | 1.183 / 2.042; 168; 85 / 25 / 296; 609 | 3.528 / 6.039; 498; 271 / 70 / 897; 1.792 |
| d = 3 | 903 / 2.145; 171; 118 / 19 / 261; 334 | 2.701 / 6.340; 543; 336 / 50 / 774; 998 |
| d ≥ 4 | 255 / 1.600; 73; 61 / 5 / 63; 53 | 860 / 4.800; 310; 177 / 15 / 206; 152 |
| İlk tık | 1.039 / 3.200; 170; 105 / 10 / 359; 395 | 3.195 / 9.600; 588; 315 / 30 / 1.077; 1.185 |

- d ≥ 4 satırındaki risk sayısı, o aralıktaki bir duruma optimum önekte ulaşan farklı oyun sayısı.
- d = 2'deki kayıpların yarısından fazlası (B %51, D %51) ilk 10'un tamamen dışında.
- 3→4 genişlemesi her uzaklıkta en küçük yerel fırsat.

## 5. Bütün optimum dallarda görev düzeyi

**Kaynak:** v1'in `limits.npz` kaydı (yeniden hesaplanmadı). Bir görev, kümedeki önerilerle en az bir tam optimum
rota kurulabiliyorsa o kümede erişilebilir. Aralıklar 800 seçim hedefinde ortak bootstrap ile hesaplandı.

| Yapı | Görev | Oran [%95 GA] | d₀ = 2 / 3 / 4 / 5+ |
|---|---:|---|---|
| 2 (ikili) | 1.228 | %38,38 [35,81, 40,88] | 334 / 259 / 316 / 319 |
| 3 (üçlü) | 1.468 | %45,88 [43,22, 48,53] | 374 / 302 / 383 / 409 |
| 4 (dörtlü) | 1.494 | %46,69 [44,00, 49,38] | 376 / 312 / 389 / 417 |
| 10 (H1) | 2.137 | %66,78 [64,28, 69,13] | 543 / 484 / 534 / 576 |
| H6 (12, R0, referans) | 2.296 | %71,75 [69,31, 73,97] | 559 / 512 / 576 / 649 |
| H8 (18A, R1, referans) | 2.353 | %73,53 [71,37, 75,69] | 571 / 518 / 598 / 666 |

**Eşleştirilmiş farklar** (yüzde puan):

| Fark | Değer [%95 GA] | Kazanılan / kaybedilen görev | d₀ = 2 / 3 / 4 / 5+ |
|---|---|---|---|
| 3 − 2 | +7,50 [+6,50, +8,56] | 240 / 0 | +5,00 / +5,38 / +8,38 / +11,25 |
| 4 − 3 | +0,81 [+0,47, +1,22] | 26 / 0 | +0,25 / +1,25 / +0,75 / +1,00 |
| 10 − 4 | +20,09 [+18,34, +21,81] | 643 / 0 | +20,88 / +21,50 / +18,12 / +19,88 |
| H6 − H1 | +4,97 [+3,69, +6,44] | 256 / 97 | +2,00 / +3,50 / +5,25 / +9,12 |
| H8 − H1 | +6,75 [+5,22, +8,41] | 346 / 130 | +3,50 / +4,25 / +8,00 / +11,25 |
| H8 − H6 | +1,78 [+0,31, +3,19] | 220 / 163 | +1,50 / +0,75 / +2,75 / +2,12 |

- 2 ⊆ 3 ⊆ 4 ⊆ 10 her görevde sağlanıyor (genişlemede kaybedilen görev 0).
- **H6 ve H8 iç içe genişleme değil.** İki yönde de değişim var:
  - H6 ile H1'in ikisinde de erişilebilir 2.040 görev, yalnız H1'de 97, yalnız H6'da 256;
  - H8 ile H1'de 2.007 / 130 / 346;
  - dörtlüye göre: yalnız dörtlüde erişilebilir görev H6'ya karşı 7, H8'e karşı 30.
- R1 özellikleri R0'a taşınmadı; havuzlar yeniden seçilmedi.

**Yerel fırsat ile tam rotanın kesişimi.** Satır: ilk kayıptaki sınıf. Sütun: görevin tam rotasının ilk açıldığı
küme. Sayılar B / D (D'de üç tohum).

| İlk kayıptaki sınıf | 2 | 3 | 4 | 10 | > 10 |
|---|---|---|---|---|---|
| Yanlış seçim | 245 / 777 | 24 / 86 | 2 / 3 | 55 / 174 | 86 / 311 |
| Yerel fırsat 2→3 | 33 / 105 | **112 / 338** | 1 / 3 | 40 / 110 | 78 / 228 |
| Yerel fırsat 3→4 | 6 / 16 | 9 / 21 | **18 / 54** | 4 / 9 | 12 / 35 |
| Yerel fırsat 4→10 | 44 / 126 | 44 / 140 | 3 / 3 | **383 / 1.170** | 146 / 438 |
| H1 dışında | 41 / 149 | 51 / 135 | 2 / 15 | 161 / 466 | 741 / 2.177 |
| Hiç kaybetmedi | 859 / 2.511 | 0 | 0 | 0 | 0 |

- Bir durumda doğru ek öneri bulunması, rotanın devamının da erişilebilir olduğunu kanıtlamıyor. 2→3 yerel
  fırsatlarının yalnız %42 (B) / %43 (D)'ü, tam rotası üçlüde açılan görevlerde. %30'u ilk 10 ile bile tam rotaya
  ulaşamıyor.
- Tersi de geçerli:
  - Yerel fırsat 2→3 ve 4→10 satırlarında, rotası zaten ikiliyle erişilebilir görevler var (33 ve 44, D'de 105 ve
    126). Bu görevlerde başka bir dal kullanılabilirdi.
  - Yanlış seçimlerin 245'i (D'de 777) ikiliyle erişilebilir görevlerde.

## 6. Ek seçeneklerin öğrenilebilirliği

### 6.1 Veri, model ve kurallar (ön kayıtlı)

- **Veri:** 13'ün kayıtları (karmaları denetlendi). Ayrım 560 / 80 / 160 hedef; bir hedefin bütün görevleri ve
  tohumları aynı bölümde. İç doğrulama hedefleri diğer bölümlerle kesişmiyor (denetlendi). Seçim durumları, R2, H6 ve
  H8 kullanılmadı.
- **Adaylar:** her durumun ilk 10'undaki geçerli konumlar; kısa listeler kayıtlı olduğu gibi.
- **Etiket:** adayın gerçek uzaklığı d − 1 ise 1. Erişilemez (−1) ve dolgu asla pozitif değil.
- **İlk 10'da hiç doğru adayı olmayan durumlar:**
  - eğitim 84.752 / 194.243, durdurma 16.172 / 34.021, iç doğrulama 19.821 / 48.937;
  - eğitimden ve erken durdurmadan çıkarıldı, bütün değerlendirme paydalarında tutuldu.
- **Özellikler (14):**
  - N4 sırası, puanı ve birinciye göre marjı;
  - Bilge benzerliği, ilk 10 içindeki sırası ve en iyiye marjı;
  - A LambdaRank (TF-IDF) puanı, sırası ve marjı. Bu puan aynı ilk 10'da, dondurulmuş modelle hesaplandı:
    277.201 durum, 52 sn hesap.
  - durum alanları: tahmin, ilk tık, tık, bağlantı sayısı, aday sayısı.

  Kimlik, BFS, öğretmen eylemi, gelecek rota, sonuç veya gerçek d kullanılmadı. Sonlu olmayan değer bulunmadı;
  hiçbir değer doldurulmadı.
- **Ağırlık:**
  - Her görev (hedef × katman, üç tohum birlikte) SCALE = 483,30 toplam ağırlık taşıyor.
  - Bu ağırlık önce görevin uygun durumlarına, sonra durumdaki adaylara eşit bölündü.
  - Görev toplamlarındaki en büyük sapma 3·10⁻¹².
- **Model:** LightGBM ikili sınıflandırıcı, 19'un ayarları. Ayar taraması yok.
  - Durdurma bölümünde 143. turda durdu; durdurma logloss 0,5262.
  - Eğitim 1.082.584, durdurma 176.756 aday satırı. Eğitim 3,4 sn sürdü.
  - Diske yazılıp yeniden yüklenen model aynı olasılıkları veriyor. Model `scorer.txt` `9199a97d…`.
- **Pozitif aday oranı** (doğru adayı olan durumlarda): eğitim %28,5, durdurma %29,0, iç doğrulama %29,3.
- **Karar:** izinli kümede en yüksek puan; eşitlikte N4 sırası.
- **Sıralayıcı denetimi:**
  - kayıtlı a1, ilk 10'daki ilk Bilge maksimumuyla 277.201 durumun hepsinde aynı;
  - 2.000 iç doğrulama durumunda N4 ilk 10, Bilge, TF-IDF ve tahmin sıfırdan yeniden hesaplandı: 0 fark.

### 6.2 İç doğrulama: kapsam ve isabet

**Veri:** 48.937 durum, 160 hedef, 640 görev. Bütün durumlar dahil; anlaşmalar da var, çünkü geniş kümede orada da
seçim yapılıyor.

Değerler "ham / görev ağırlıklı". "Koşullu" sütunu, kümede en az bir doğru aday olan durumlar içinde.

| Küme | Benzersiz aday (durum) | Doğru aday sıklığı | Kusursuz seçim kapsamı | N4 birincisi | Bilge birincisi | Rastgele (beklenen) | Sıra kontrolü | Puanlayıcı |
|---|---|---:|---|---|---|---|---|---|
| 2 | 1: 6.004, 2: 42.933 | %21,6 | 0,332 / 0,623 | 0,262 / 0,499 | 0,185 / 0,458 | 0,224 / 0,478 | 0,258 / 0,521 | 0,262 / **0,546** |
| 3 | 1: 147, 2: 10.288, 3: 38.502 | %21,3 | 0,398 / 0,678 | 0,262 / 0,499 | 0,185 / 0,458 | 0,218 / 0,414 | 0,250 / 0,511 | 0,265 / **0,549** |
| 4 | 1 / 2 / 3 / 4: 147 / 5.498 / 27.770 / 15.522 | %21,1 | 0,434 / 0,700 | 0,262 / 0,499 | 0,185 / 0,458 | 0,222 / 0,406 | 0,252 / 0,516 | 0,272 / **0,551** |
| 10 | 10: 48.355, daha kısa: 582 | %17,4 | 0,595 / 0,803 | 0,262 / 0,499 | 0,185 / 0,458 | 0,179 / 0,269 | 0,249 / 0,511 | 0,273 / **0,552** |

**Koşullu isabet** (puanlayıcı / N4 / Bilge / rastgele, görev ağırlıklı):

| Küme | Puanlayıcı | N4 | Bilge | Rastgele | Durum (görev) |
|---|---:|---:|---:|---:|---|
| 2 | 0,847 | 0,778 | 0,698 | 0,738 | 16.249 (640) |
| 3 | 0,775 | 0,703 | 0,641 | 0,592 | 19.492 (640) |
| 4 | 0,751 | 0,678 | 0,619 | 0,561 | 21.240 (640) |
| 10 | 0,659 | 0,592 | 0,542 | 0,328 | 29.116 (640) |

**Puanlayıcı − N4 birincisi** (bütün durumlar, görev ağırlıklı yüzde puan):

| Küme | Değer [%95 GA] |
|---|---|
| 2 | +4,70 [+2,85, +6,69] |
| 3 | +5,02 [+3,08, +7,01] |
| 4 | +5,21 [+3,24, +7,24] |
| 10 | +5,35 [+3,41, +7,31] |

**Kalan uzaklığa göre görev ağırlıklı ilk seçim isabeti** (puanlayıcı; parantezde N4 / Bilge):

| Küme | d = 2 (6.564 durum) | d = 3 (22.179) | d ≥ 4 (20.194) |
|---|---|---|---|
| 2 | 0,515 (0,419 / 0,492) | 0,543 (0,528 / 0,406) | 0,769 (0,778 / 0,596) |
| 3 | 0,515 | 0,542 | 0,773 |
| 4 | 0,515 | 0,543 | 0,775 |
| 10 | 0,516 | 0,544 | 0,775 |

**Kalan uzaklığa göre kusursuz seçim kapsamı** (kümeler 2 / 3 / 4 / 10):

| d | Kapsam |
|---|---|
| 2 | 0,586 / 0,625 / 0,642 / 0,714 |
| 3 | 0,613 / 0,655 / 0,670 / 0,756 |
| ≥ 4 | 0,814 / 0,857 / 0,874 / 0,939 |

**Okuma:**

- Puanlayıcının N4'e üstünlüğünün neredeyse tamamı ikili içinde, yani a0 ile a1 arasındaki seçimde (+4,70). Kümeyi
  10'a genişletmek bu farkı yalnız +5,35'e çıkarıyor.
- d ≥ 4'te N4 birincisi puanlayıcıyla aynı düzeyde ya da biraz önde: ikilide −0,89 [−1,88, −0,12].
- Sıra kontrolü (üç uzmanın sıra toplamı) her kümede puanlayıcının 2,4–4,1 puan gerisinde.
- Aday düzeyi sınıflandırma doğruluğu raporlanmadı. Bütün ölçüler karar isabeti.

### 6.3 Net katkı tablosu (puanlayıcı)

Her ardışık genişlemede, aynı paydada: düzelenler − bozulanlar + yeni kapsamda seçilenler = isabet farkı. Bu eşitlik
her satırda denetlendi.

| Genişleme | Katman | Yeni kapsam | Seçilen | İki kümede de kapsam | Düzelen | Bozulan | Doğru kalan | Net (durum) | Net isabet, görev ağırlıklı [%95 GA] | Kapsam artışı, görev ağırlıklı |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2→3 | Genel | 3.243 | 800 | 16.249 | 218 | 864 | 11.961 | +154 | +0,32 [−0,05, +0,72] | +5,43 [+4,48, +6,44] |
| 2→3 | d = 2 | 286 | 30 | 1.941 | 3 | 23 | 1.517 | +10 | −0,02 [−0,57, +0,50] | +3,90 |
| 2→3 | d = 3 | 1.240 | 195 | 5.186 | 49 | 336 | 3.407 | −92 | −0,06 [−0,63, +0,50] | +4,15 |
| 2→3 | d ≥ 4 | 1.717 | 575 | 9.122 | 166 | 505 | 7.037 | +236 | +0,37 [−0,39, +1,03] | +4,30 |
| 3→4 | Genel | 1.748 | 421 | 19.492 | 127 | 235 | 12.744 | +313 | +0,19 [+0,03, +0,37] | +2,29 [+1,58, +3,12] |
| 3→4 | d = 2 | 212 | 5 | 2.227 | 4 | 10 | 1.540 | −1 | −0,01 [−0,09, +0,06] | +1,72 |
| 3→4 | d = 3 | 543 | 90 | 6.426 | 17 | 59 | 3.592 | +48 | +0,13 [−0,05, +0,35] | +1,48 |
| 3→4 | d ≥ 4 | 993 | 326 | 10.839 | 106 | 166 | 7.612 | +266 | +0,19 [−0,24, +0,55] | +1,70 |
| 4→10 | Genel | 7.876 | 96 | 21.240 | 101 | 115 | 13.177 | +82 | +0,13 [−0,13, +0,41] | +10,22 [+8,70, +11,73] |
| 4→10 | d = 2 | 721 | 2 | 2.439 | 20 | 13 | 1.536 | +9 | +0,11 [−0,70, +0,78] | +7,15 |
| 4→10 | d = 3 | 3.447 | 25 | 6.969 | 35 | 36 | 3.663 | +24 | +0,04 [−0,02, +0,11] | +8,67 |
| 4→10 | d ≥ 4 | 3.708 | 69 | 11.832 | 46 | 66 | 7.978 | +49 | +0,04 [−0,15, +0,18] | +6,51 |

- **Karşılaştırma:**
  - Rastgele seçimin beklenen net katkısı her genişlemede negatif: −6,44 / −0,75 / −13,72.
  - Sıra kontrolününki −1,09 / +0,56 / −0,48.
- Bootstrap: 160 iç hedef, 2.000 tekrar, tohum 0; boş tekrar yok. Bu sonuçlar seçim oyunlarıyla birleştirilmedi.
- **Okuma:**
  - Bu puanlayıcı yeni kapsamı büyük ölçüde kullanamıyor. 4→10'da yeni kapsamlı durumların yalnız %1,2'sinde
    doğru adayı seçiyor.
  - 2→3'te N4 ikincisini seçerek 800 yeni durumu kazanıyor, ama ikilide doğru olan 864 seçimi bozuyor.
  - Bu kontrol, her genişliğe özel en iyi politikayı ölçmüyor; tek bir H1 puanlayıcısının alt kümelerdeki
    davranışını ölçüyor.

### 6.4 Maliyet

**Ölçüm:** 2.000 sabit iç doğrulama durumu (`default_rng([20261218, 31])`), tek süreç, durum başına sıfırdan hesap.

| Adım | Ortalama / p95 (ms) | Not |
|---|---|---|
| Geçerli bağlantılar | 0,09 / 0,16 | Ortak |
| N4, bütün bağlantılar (ilk 10'u üretir) | **4,95 / 12,16** | Ortak: ikili de ilk 10'u üretiyor |
| Bilge, ilk 10 | 0,035 / 0,066 | Ortak (a1 için) |
| 4. aşama tahmini | 0,60 / 2,85 | Ortak (gözlem alanı) |
| A LambdaRank (TF-IDF), ilk 10 | 0,26 / 0,45 | Yalnız dörtlü ve puanlayıcı için ek |
| Özellik derleme | 0,20 / 0,37 | Puanlayıcı |
| Puanlayıcı çıkarımı (≤ 10 satır, 1 iş parçacığı) | 0,18 / 0,31 | Puanlayıcı |
| Önbellekten okuma | 0,002 / 0,004 | Ayrı ölçüldü; hesap sayılmadı |

- **Genişlemelere göre ek maliyet:**
  - Üçlünün ek uzman maliyeti yok: N4 ikincisi zaten sıralı listede.
  - Dörtlü, durum başına yaklaşık 0,26 ms TF-IDF ekliyor.
  - İlk 10, yeni uzman puanı gerektirmiyor; ama 10 adaylı bir seçici çıkarım maliyeti getiriyor.

  Ek maliyetler, ortak N4 maliyetinin %10'undan az.
- **Toplu TF-IDF hesabı:** 277.201 durumda ortalama 0,19 ms, p95 0,27 ms, toplam 52 sn.
- **Bellek** (çalışma kümesi): işçi başına en çok 628 MB (TF-IDF aşaması), ana süreç en çok 1.014 MB.
- **Ölçülmeyenler:**
  - Dünya yükleme süresi 1,6 sn olarak ölçüldü. Bu değer işletim sistemi dosya önbelleğinin sıcak olduğu
    koşuldandır; soğuk yükleme ölçülmedi.
  - Rota aşamasındaki işçi belleği ayrıca ölçülmedi.

## 7. Karar tablosu

Her sütunun veri kümesi ve paydası farklıdır; sütunlar birbirine çevrilemez.

| Genişleme | Tam rota artışı (seçim, 3.200 görev, v1 `limits.npz`) | İlk kayıplardaki yerel fırsat (seçim; B 2.341 / D 7.089 ilk kayıp) | Rotası o kümede açılan görevlerde | İç doğrulamada net isabet (13, 48.937 durum, görev ağırlıklı) | Kapsam artışı (aynı paydada) | Ek maliyet (durum başına) |
|---|---|---|---|---|---|---|
| 2→3 | +240 görev, +7,50 [+6,50, +8,56] puan | B 264 (%11,3), D 784 (%11,1) | B 112, D 338 | +0,32 [−0,05, +0,72] | +5,43 | Ek uzman yok |
| 3→4 | +26 görev, +0,81 [+0,47, +1,22] | B 49 (%2,1), D 135 (%1,9) | B 18, D 54 | +0,19 [+0,03, +0,37] | +2,29 | TF-IDF ≈ 0,26 ms |
| 4→10 | +643 görev, +20,09 [+18,34, +21,81] | B 620 (%26,5), D 1.877 (%26,5) | B 383, D 1.170 | +0,13 [−0,13, +0,41] | +10,22 | Uzman yok; 10 adaylı seçici ≈ 0,4 ms |

**Hangi genişleme kontrollü bir oyun deneyini hak ediyor?** Bu verilerle hiçbiri. Karar açık bırakıldı.

- **2→3** en ucuz genişleme ve yerel fırsatı az değil. Ama ücretsiz R0 özellikleriyle eğitilen puanlayıcıda bozulan
  seçimler düzelenlerden fazla; net isabet sıfırdan ayrılmıyor.
- **3→4** her sütunda küçük. Ek TF-IDF maliyetine değecek bir kanıt yok.
- **4→10** tam rota kapsamını en çok artıran genişleme. Ama yeni kapsamın yalnız %1,2'si seçiliyor. Seçici bu
  adayları ayırt edemedikçe oyun kazancı beklemek için dayanak yok.
- Ek aday sayısından SPL veya Optimal@0 kazancı çıkarılmadı.
- Bu tanı tek bir puanlayıcıya bağlı. Daha güçlü bir seçicinin, örneğin R1 bilgisiyle, sonucu değiştirip
  değiştirmeyeceği sınanmadı.
- **P5'in iki eylemli v2 tasarımı ve 17'nin N4+ kararı korunuyor.** Bu tanı P5'i açmıyor.

## 8. 20C ve 20D için gerekçe, öncelik ve süre (yalnız öneri)

Hiçbirinin kodu, verisi veya deneme koşusu hazırlanmadı.

**1. öncelik: 20C, BFS uzmanlı DAgger.** Aynı iki eylem, yalnız eğitim hedefleri.

- **Gerekçe:**
  - B, PPO rotalarından gelen durumlarla eğitildi; kendi rotalarında farklı bir durum dağılımı görüyor.
  - Bu oturumda B'nin ilk kayıplarının %17,6'sı ikili içinde yanlış seçim çıktı.
  - D'nin başarı farkı, saptıktan sonraki uzun galibiyetlerde.

  DAgger, seçicinin kendi durumlarında uzman etiketi toplayarak bu iki noktaya doğrudan dokunuyor. Aday sınırlamasını
  (ilk kayıpların ~%80'i) çözemez.
- **Süre tahmini (ölçülmedi):**
  - Tur başına 2.240 eğitim oyunu ≈ 5 dk (20A'nın 0,15 sn / oyun ölçümünden, 1 işçi) + eğitim < 1 dk.
  - 3–5 tur, iç doğrulama ve 3.200 seçim oyunu ≈ 4 dk (2 işçi).
  - Ön kayıt, test ve raporla birlikte toplam **60–120 dk**.

**2. öncelik: 20D, CMA-ES karar kuralı.** Birkaç parametreli bir eşik kuralı, eğitim hedeflerinde SPL için
ayarlanacak.

- **Gerekçe:** SPL'yi doğrudan hedefler ve yorumlanabilir bir kural verir. Ama oyun başına değerlendirme pahalı ve
  gürültülü.
- **Süre tahmini (ölçülmedi):** örneğin 20 kuşak × 8 aday × 400 görev = 64.000 oyun ≈ 2–2,5 sa (1 işçi) veya
  ≈ 1–1,3 sa (2 işçi). Daha büyük bütçe orantılı olarak artar. Ön kayıt ve raporla **2–5 sa**.
- Bu iş ayrı bir bütçe onayı ister.

## 9. Komutlar, testler ve çıktılar

```
cd src
..\.venv\Scripts\python.exe -m nav_action_space check
..\.venv\Scripts\python.exe -m nav_action_space register
..\.venv\Scripts\python.exe -m nav_action_space close
..\.venv\Scripts\python.exe -m nav_action_space routes --workers 2
..\.venv\Scripts\python.exe -m nav_action_space features --workers 2
..\.venv\Scripts\python.exe -m nav_action_space train
..\.venv\Scripts\python.exe -m nav_action_space evaluate
..\.venv\Scripts\python.exe -m nav_action_space cost
cd ..
.venv\Scripts\python.exe -m pytest -q tests/test_nav_action_space.py tests/test_nav_four_agents.py tests/test_nav_selectors.py tests/test_nav_training_states.py
.venv\Scripts\python.exe -m ruff check src/nav_action_space.py tests/test_nav_action_space.py
```

**Süreler ve işçiler:**

| Aşama | Süre | İşçi |
|---|---|---|
| `check` | 1,5 sn | |
| `close` | 0,4 sn | |
| `routes` | 63 sn | 2 (D önekleri 55 sn, B'nin TF-IDF'i 7 sn) |
| `features` | ≈ 1 dk duvar saati | 2 (48 parça, hesap toplamı 52 sn) |
| `train` | 10 sn | |
| `evaluate` | 6 sn | |
| `cost` | < 1 dk (ayrıca ölçülmedi) | |

- 2 işçi kullanıldı; başlangıçta 5,0 GB boş bellek vardı.
- **Testler:**
  - 43 test geçti: 11'i yeni (`tests/test_nav_action_space.py`), gerisi 20A, 19 ve 13'ün testleri.
  - Yeni testlerin kapsadıkları: birden çok optimum dal, aynı öneri, kısa liste, eşit puan, tekilleştirme, ilk kayıp
    ile tam rota ayrımı (`route_limit` ile küçük graf), erişilemez aday, pozitifsiz durum, görev ağırlıkları, hedef
    ayrıklığı, net katkı, SPL ayrıştırması ve eşik eğrisi, risk altındaki oyun sayımı.
  - Ruff temiz. Geniş test komutu çalıştırılmadı.
- **Kod:** `src/nav_action_space.py` `0dafefcb…`, `tests/test_nav_action_space.py` `bfaebd97…`. Bütün çıktılar
  aynı kod sürümünden.

**Çıktılar** (`data/interim/trwiki/20261001/nav/v2_local/20B/`, 6,7 MB):

| Dosya | SHA-256 |
|---|---|
| `check.json` | `ef4b7df8…` |
| `plan.json` | `5c45fefc…` |
| `close_20A.json` | `cf08f30a…` |
| `routes.json` | `fbb8800c…` |
| `features/seed{0,1,2}_chunk{00..15}.npz` | Karmaları `features/manifest.json`'da (`6ffbbe62…`), kaynak 13 parça karmalarıyla |
| `features_log.txt` | `cda69740…` |
| `training.json` | `53f7a3fe…` |
| `models/scorer.txt` | `9199a97d…` |
| `learnability.json` | `aa943da2…` |
| `cost.json` | `5dbf5772…` |

**Sürdürme.** Her aşama kendi çıktısının üzerine yazmayı reddediyor. `features` parça manifest'inden devam ediyor;
değişmiş parça ya da kaynak koşuyu durduruyor.

## 10. Dosyalar

**Bu oturumda yeni:**

- `src/nav_action_space.py`
- `tests/test_nav_action_space.py`
- `docs/navigasyon-v2-oturumlar/20B-p4-eylem-alani.md`

Bu oturumda değiştirilen başka dosya yok.

**Önceden kalan, bu oturuma ait olmayan:**

- 20A'dan kalan, `f8463f5`'e girmemiş değişiklikler: `docs/navigasyon-v2-oturumlar/18B-p3-as6.md`,
  `pyproject.toml`;
- `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`;
- `docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`.

## 11. Commit önerisi (yalnız öneri)

```
Diagnose the action space: first losses, nested proposal reach and candidate scorer learnability (P4.2, session 20B)
```

**Önerilen dosyalar:**

- `src/nav_action_space.py`
- `tests/test_nav_action_space.py`
- `docs/navigasyon-v2-oturumlar/20B-p4-eylem-alani.md`

Veri ve model önerilmiyor.

20A'dan kalan `18B-p3-as6.md` ve `pyproject.toml` değişiklikleri ayrı bir commit olabilir. Örnek mesaj:

```
Add scikit-learn to the rl extras and soften the 18B rounding note (session 20A follow-up)
```

10 raporundaki değişiklik ve kullanıcının iki dosyası dışarıda kalmalı.

## 12. Codex incelemesi

**İncelenecek:** bu rapor ve `src/nav_action_space.py`.

**En önemli bulgu.** Genişleme tam rota kapsamını artırıyor; 4→10'da +643 görev. Ama ücretsiz R0 özellikleriyle
eğitilen tek aday puanlayıcı bu kapsamı isabete çeviremiyor: 4→10'da net +0,13 [−0,13, +0,41], yeni kapsamın %1,2'si.

**Codex şunlara bakmalı:**

- `stage_evaluate` içindeki küme maskeleri ve `net_table` kimliği.
- Puanlayıcının pozitifsiz durumları eğitimden çıkarması (ön kayıtlı).
- D önekinin yeniden kurulması (`_d_prefix`) ve `replay.npz` ile 0 farklı karşılaştırma.

**Kullanıcı kararları:**

1. Bu kanıtla genişletilmiş eylem alanında kontrollü oyun deneyi açılsın mı? Önerim: hayır, açık bırakılsın.
2. 20C (DAgger, 60–120 dk) ve 20D (CMA-ES, 2–5 sa, ayrı bütçe) başlatılsın mı?

**20B burada bitti.** 20C, 20D veya 21 için kod, veri hazırlığı, deneme veya koşu başlatılmadı. Kullanıcı
değerlendirmesi, ayrı açık onay ve ilgili prompt bekleniyor.
