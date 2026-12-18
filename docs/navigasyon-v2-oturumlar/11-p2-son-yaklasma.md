# 11 · P2 · Son yaklaşma hata analizi · devir raporu

18 Aralık 2026 · Oturum 12:20–12:45 (yaklaşık 25 dakika; varsayılan 60 dakika sınırı) · Dal `nav/v2`, HEAD
`8a6c5fe` → `83c12e8`

**Durum: TAMAMLANDI.** Analiz seçim kümesindeki 3.200 görevi ve üç dondurulmuş PPO-Full tohumunu (9.600 oyun)
kapsıyor. Bulgular keşif niteliğinde. H7, H8, N4+ ayarları, eşikler ve havuz tanımları bu sonuçlara göre
değiştirilmedi. Oturumda model eğitimi ve GPU kullanımı yok. Sonraki inceleme: Codex (11 kapısı). **Engel yok.**

## 1. Başlangıç denetimi ve önkoşullar

- Dal `nav/v2`, HEAD `8a6c5fe` (10'un commit'i).
- Oturum başında bir commit edilmemiş değişiklik vardı: `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`.
  Bu, 10 sonrasındaki kullanıcı kararlarının (eski koşuların silinmesi, gömme bütçesi) kaydı. Kullanıcı commit
  etmeden 11'e geçilmesini istedi. Bu oturum o dosyaya dokunmadı.
- Kullanıcının iki izlenmeyen dosyası (`docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`)
  olduğu gibi duruyor.
- Önkoşullar sağlanıyor. 09 ön kayıt kararları onaylı. 10 dizini tamam: 29.178 / 29.178 madde ve manifest
  karmaları rapor adımında yeniden doğrulandı.
- Oturum boyunca Git'te yazma işlemi yapılmadı.
- Oturum sırasında, 12:39'da dalın geçmişi oturum dışında yeniden yazıldı. HEAD `8a6c5fe` → `83c12e8` oldu
  ve önceki commit'ler de yeni karmalar aldı. İki HEAD arasında içerik farkı yok (`git diff 8a6c5fe 83c12e8`
  boş). Bu oturumun girdileri etkilenmedi.

## 2. Girdiler ve yeniden kurma (P2.1)

| Girdi | Kimlik |
|---|---|
| Seçim kümesi | `load_development_set("selection")`: 3.200 görev, 800 hedef |
| PPO-Full kayıtları | `ppo_pilot_v1/selection/seed{0,1,2}_full.npz` (`nav_route_audit.originals` ile başlangıç, hedef ve uzaklık denetimiyle) |
| Rota kayıtları | `route_audit_v1/replay.npz` (274.217 satır; SHA-256 `manifest.json`'da) |
| N4 | `rankers_v1/C_lambdarank.txt` (`f02cecbb…`); Bilge önerisi kayıtlı indeksle izlendi ve yeniden hesaplanıp karşılaştırıldı |
| Metin dizini | `v2_local/10/` (10'daki son koşu; parça karmaları doğrulandı) |

Kayıtlarda durumların düğüm kimlikleri yoktu. Bu kimlikler yalnız gereken rotalarda yeniden kuruldu:

- **Kaybedilen oyunlar:** tamamı (1.800 oyun × 100 tık).
- **Kazanılan oyunlar:** yalnız ilk hataya kadar olan kısım.

Kurma yöntemi:

- Her adımda N4 sıralaması yeniden hesaplandı. Eşitlikte grafın sırası korundu (v1 ile aynı kararlı sıralama).
- Kayıtlı eylem ve Bilge öneri indeksi izlendi.
- Her satırda kayıtla birebir karşılaştırılan alanlar: tık, kalan uzaklık, iki önerinin doğruluğu, ilk 10'da doğru
  aday, en iyi doğru sıra, Bilge indeksi.

Doğrulama sonuçları:

- **196.535 / 196.535 durum** kayıtla eşleşti. Beklenen satır sayısı `replay.npz`'den bağımsız olarak
  hesaplandı ve aynı çıktı.
- 9.600 oyunun sonucu tutarlı: kayıplar 100 tık ve hedefe hiç ulaşmama, hatasız galibiyetler kayıtlı rota
  uzunluğu.
- 3.200 görev kimliği seçim kümesiyle aynı (`task_id`).

Süre ve kaynaklar:

- `python -m nav_last_approach paths` (src içinden): 8 parça (100'er hedef), 975 sn, 1 işçi. Bellek uygundu
  (başlangıçta 2,7 GiB boş).
- `python -m nav_last_approach report`: 13 sn.

## 3. İlk hata, kalan uzaklığa göre

İlk hata, gerçek uzaklığın bir azalmadığı ilk tıktır. Rakamlar rota tanısı ve 09 ile birebir aynı. Üç tohum
birleştirildi.

| Kalan uzaklık | Riskteki adım | İlk hata | Oran | İlk 10 dışında | İlk 10'da, iki öneri dışında | Politika hatası |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 6.039 | 3.528 | %58,42 | 1.792 | 1.238 | 498 |
| 3 | 6.340 | 2.701 | %42,60 | 998 | 1.160 | 543 |
| 4 | 4.713 | 773 | %16,40 | 140 | 371 | 262 |
| 5+ | 2.433 | 87 | %3,58 | 12 | 27 | 48 |

**İki tıklık başlangıçlar ile sonradan iki tık kalan oyunlar ayrı:**

| d = 2'de | Riskteki | İlk hata | Oran | İlk 10 dışında | Öneri dışında | Politika |
|---|---:|---:|---:|---:|---:|---:|
| Başlangıçta iki tık | 2.400 | 1.644 | %68,50 | 771 | 627 | 246 |
| Sonradan iki tık kalan | 3.639 | 1.884 | %51,77 | 1.021 | 611 | 252 |

İki tık kalan durumda en büyük neden adayın ilk 10'a hiç girmemesi: 3.528 hatanın 1.792'si (%50,8).

## 4. Sonuç gruplarına göre

Üç grup: kısa galibiyet (en kısa rotadan en çok 10 ek tık), uzun galibiyet (10'dan fazla ek tık) ve kayıp. Kayıplara
rota uzunluğu atanmadı.

| Grup | Oyun (3 tohum) | Tohum başına |
|---|---:|---|
| Kısa galibiyet | 6.112 | 2.023 / 2.054 / 2.035 |
| Uzun galibiyet | 1.688 | 559 / 556 / 573 |
| Kayıp | 1.800 | 618 / 590 / 592 |

İlk hatanın kalan uzaklığa ve nedene göre dağılımı (ilk 10 dışında / öneri dışında / politika):

| Grup | d = 2 | d = 3 | d = 4 | d = 5+ | Hatasız |
|---|---|---|---|---|---:|
| Kısa galibiyet | 816 / 875 / 407 | 294 / 573 / 345 | 20 / 137 / 128 | 0 / 0 / 6 | 2.511 |
| Uzun galibiyet | 464 / 247 / 71 | 280 / 321 / 114 | 23 / 90 / 64 | 0 / 9 / 5 | 0 |
| Kayıp | 512 / 116 / 20 | 424 / 266 / 84 | 97 / 144 / 70 | 12 / 18 / 37 | 0 |

- Kayıplarda d = 2'deki ilk hataların %79'u (512 / 648) ilk 10 dışında.
- Kısa galibiyetlerde politika ve öneri hataları daha büyük pay tutuyor. Bunlar sonradan telafi edilebilmiş.

**Kayıplarda, en az iki tık bütçe kalmışken:**

- 1.800 kaybın 1.475'i (%81,9) d = 2'ye ulaştı. Ulaşılan en yakın uzaklık: 2 → 1.475; 3 → 295; 4 → 27; 5 → 2;
  6 → 1.
- Doğru bağlantının en az bir kez sunulması:

  | Ölçü | d = 2'ye ulaşan 1.475 oyunda | d = 3'e ulaşan 1.763 oyunda |
  |---|---:|---:|
  | İlk 10'da | 457 (%31,0) | 1.544 (%87,6) |
  | İki öneride | 119 (%8,1) | 1.409 (%79,9) |
  | N4'ün ilk adayı olarak | 40 (%2,7) | 1.265 (%71,7) |

Kayıpların çoğu hedefin iki tık yakınına geliyor. Ama orada doğru bağlantı çoğunlukla ilk 10'a bile girmiyor.

## 5. Önceki dal etkisi

Bu bölüm, sonradan iki veya üç tık kalan ilk hataları kapsıyor (en az bir önceki tık var). Önceki tık her zaman
optimumdu, çünkü ilk hata daha önce olmamış. Önceki durumdaki diğer optimum dallar sınandı. Soru, iki önerinin
(N4 ilk adayı ve Bilge seçimi) ya da ilk 10'un, ziyaret geçmişi korunarak hedefe kadar tamamlayabileceği bir dalın
var olup olmadığıydı.

| İlk hata | Sayı | Önceki durumda bu dalı iki öneri tamamlayabilen diğer optimum öneri | İlk 10'daki diğer optimum dal | Herhangi bir diğer optimum dal (iki öneriyle) | Herhangi bir diğer optimum dal (ilk 10 ile) | Başka optimum bağlantı yok |
|---|---:|---:|---:|---:|---:|---:|
| d = 2, ilk 10 dışında | 1.021 | 62 | 231 | 418 | 565 | 185 |
| d = 2, öneri dışında | 611 | 57 | 249 | 378 | 527 | 66 |
| d = 2, politika | 252 | 62 | 146 | 193 | 217 | 26 |
| d = 3, ilk 10 dışında | 659 | 37 | 83 | 133 | 271 | 61 |
| d = 3, öneri dışında | 566 | 91 | 202 | 251 | 390 | 21 |
| d = 3, politika | 376 | 44 | 167 | 198 | 299 | 11 |

**Üç nedenin ayrımı (d = 2'deki 1.884 ilk hata, sonradan gelenler):**

- **İlk 10 sınırı:** 1.021. Seçilen dalda doğru bağlantı ilk 10'da yok (iki öneri ve ilk 10 tamamlayamıyor:
  0 / 0).
- **İki öneri sınırı:** 611. Doğru bağlantı ilk 10'da var, ama iki öneride yok (ilk 10 hepsini tamamlayabiliyor).
- **Politika hatası:** 252. Doğru öneri vardı ama seçilmedi.
- **Geçmiş dal etkisi:** ilk 10 ve öneri sınırına takılan 1.632 durumun 796'sında (%48,8), önceki adımda iki
  önerinin tamamlayabileceği başka bir optimum dal vardı. Ancak bu dal yalnız 119 durumda (%7,3) o adımın iki
  önerisi arasındaydı.

  Yani dalı mevcut önerilerle değiştirmek nadiren mümkündü. Farkı yaratan, d = 3'teki sıralamanın tamamlanabilir
  dalı öne çıkarmasıydı. 251 durumda (%15,4) önceki adımda başka optimum bağlantı hiç yoktu.

## 6. d = 2'de doğru ve yanlış adayların bağlamı (P2.1)

**Kapsam:** kaybedilen oyunlar; gerçek kalan uzaklık 2 ve kalan bütçe en az iki tık.

- 12.827 durum (1.475 oyun, 964 farklı sayfa).
- **4.309.229 durum–benzersiz aday çifti:** 17.688 doğru ve 4.291.541 yanlış. Durum başına ortalama 336 geçerli
  bağlantı ve 1,38 doğru aday.
- Benzersiz sayfa–bağlantı çifti 192.915, benzersiz aday 21.636.
- Her durumda en az bir doğru ve en az bir yanlış aday var (eksik durum 0).
- Tekrarlı bağlantı tek aday sayıldı.
- Durum ağırlıklı oranlarda her durum tek oy. Fark yalnız iki grubu da olan durumlarda alındı.

Tümü (başlangıçta iki tık: 3.501 durum ve sonradan: 9.326 durum ayrı hesaplandı, aynı yönde):

| Ölçü | Doğru (havuzlu) | Yanlış (havuzlu) | Doğru (durum ağırlıklı) | Yanlış (durum ağırlıklı) | Fark (durum ağırlıklı) |
|---|---:|---:|---:|---:|---:|
| Hedef girişinde t → v bağlantısı (karşılıklılık, R1) | %5,98 | %0,22 | %5,89 | %0,29 | +5,60 puan |
| Görünür bağlam (`prose`) | %41,09 | %43,66 | %43,80 | %38,37 | +5,42 puan |
| Doğrulanmış yalnız şablon | %2,86 | %3,07 | %3,08 | %3,54 | −0,46 puan |
| Diğer doğrulanmış (tablo, dipnot, altyazı) | %8,66 | %10,33 | %7,49 | %8,64 | −1,15 puan |
| Belirsiz: şablon kaynağında | %46,13 | %38,78 | %44,27 | %45,71 | −1,44 puan |
| Belirsiz: yalnız parametre | %0,72 | %1,15 | %0,79 | %1,01 | −0,22 puan |
| Belirsiz: iz yok | %0,54 | %3,01 | %0,57 | %2,72 | −2,15 puan |
| Birden çok kaynak | %14,90 | %14,76 | %15,45 | %13,29 | +2,16 puan |
| `[[…]]` geçiş sayısı | 1,00 | 0,99 | 0,99 | 0,85 | +0,14 |
| Görünür metindeki geçiş sayısı | 0,62 | 0,66 | 0,66 | 0,56 | +0,10 |
| N4 sırası | 114,7 | 244,1 | 108,6 | 168,7 | −60,0 |
| log(1 + giriş derecesi), **yalnız tanı** | 4,64 | 4,85 | 4,73 | 4,83 | −0,10 |

Konum ve bölüm yalnız görünür bağlamı olan adaylarda tanımlı. Kapsam: doğrularda 7.268 / 17.688, yanlışlarda
1.873.651 / 4.291.541; iki grubu da olan 5.972 durum.

| Ölçü | Doğru (havuzlu) | Yanlış (havuzlu) | Fark (durum ağırlıklı) |
|---|---:|---:|---:|
| İlk göreli konum | 0,511 | 0,440 | +0,061 |
| Giriş bölümünde | %12,47 | %12,73 | −1,22 puan |
| Gövde bölümünde | %85,57 | %86,71 | −0,19 puan |
| Son bölümlerde (Kaynakça, Ayrıca bakınız…) | %1,97 | %0,56 | +1,41 puan |

**Okuma:**

- **En ayırt edici sinyal karşılıklılık.** Doğru adaylar hedefin girişinde yaklaşık 20–27 kat daha sık bağlantı
  olarak geçiyor. Kapsamı ise dar: doğru adayların yalnız yaklaşık %6'sı.
- **Bağlam sınıfları ve konum farkları küçük.** Görünür bağlam +5 puan, iz yok −2 puan.
- **Şablonla gelen bağlantılar kanıtlanamıyor.** "Yalnız şablon" için doğrulanmış alt sınır yaklaşık %3. Doğru
  adayların yaklaşık %47'sinin kaynağı belirsiz; bunun büyük kısmı şablon kaynağında geçiyor.
- **Doğru aday ortalama yaklaşık 110. sırada.** Bu, ilk 10 sınırının neden belirleyici olduğunu açıklıyor.
- Bu ilişkiler yalnız kayıp durumlarından geliyor. Nedensel sonuç çıkarılmadı.

## 7. Keşif olarak kaydedilen fikirler

Seçimden türetildiler; H7, H8, N4+ ve eşikler değiştirilmedi.

1. **İlk 10 sınırı d = 2'de belirleyici.** Kayıplarda doğru aday çoğu zaman ilk 10'a hiç girmiyor. H7 gibi "hedefe
   doğrudan bağlantı olasılığı" sıralaması asıl bu boşluğu hedefliyor.
2. **t → v göstergesi seçici ama kapsamı dar** (doğru adayların yaklaşık %6'sı). H7'nin kazancı bu kapsamla sınırlı
   kalabilir. Tam sayfa t → v (girişin dışı) R1'e girmiyor ve bu oturumda ölçülmedi.
3. **Görünür bağlam ve konum zayıf sinyal.** H8'den büyük bir ayrım beklemek için bu tablo destek vermiyor. Yine de
   H8 kayıp durumlarından bağımsız eğitim verisinde ölçülmeli.
4. **Dal seçimi:** d = 2 çıkmazlarının yaklaşık yarısında önceki adımda tamamlanabilir başka optimum dal vardı.
   d = 3'te "çocuğunun hedefe bağlantısı olan" dalı öne alan bir ileri bakış fikri keşif olarak kaydedildi.

## 8. Çıktılar (`data/interim/trwiki/20261001/nav/v2_local/11/`, 9,1 MB)

| Dosya | İçerik | SHA-256 |
|---|---|---|
| `manifest.json` | Girdi ve kod kimlikleri, parça karmaları, parça süreleri | `55163a5f…` |
| `paths/paths_00–07.npz` | Durum düğümleri, d = 2 kayıp durumlarında tüm geçerli bağlantılar, dal sınamaları, görev kimlikleri | manifest'te |
| `last_approach.json` | Bütün tablolar | `7a37826e…` |

**Kod kimliği:**

- Parçaları üreten kod `nav_last_approach.py` `39c99684…` (manifest'te kayıtlı).
- Koşudan sonra yalnız ruff düzeltmesi yapıldı: kullanılmayan iki içe aktarma kaldırıldı, bir döngü değişkeni
  yeniden adlandırıldı. Davranış değişmedi.
- Güncel SHA-256 `8e725cc0…`. Aşama tamam olduğu için devam koşusu gerekmiyor. Yeniden koşulursa manifest farkı
  bildirip durur.
- `nav_last_approach_report.py` `b621c95e…` (raporu üreten sürüm).

## 9. Değişen dosyalar, komutlar ve testler

Bu oturumda yeni eklenenler:

- `src/nav_last_approach.py`
- `src/nav_last_approach_report.py`
- `tests/test_nav_last_approach.py`
- `docs/navigasyon-v2-oturumlar/11-p2-son-yaklasma.md`

Önceden var olan, bu oturuma ait olmayan değişiklik: `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`
(10 sonrası kararlar).

```
cd src
..\.venv\Scripts\python.exe -m nav_last_approach paths
..\.venv\Scripts\python.exe -m nav_last_approach report
cd ..
.venv\Scripts\python.exe -m pytest -q tests/test_nav_last_approach.py tests/test_nav_text_index.py tests/test_nav_route_audit.py
.venv\Scripts\python.exe -m ruff check src/nav_last_approach.py src/nav_last_approach_report.py tests/test_nav_last_approach.py
```

**32 test geçti** (6 yeni; 15 dizin ve 11 rota tanısı testi). Ruff temiz. Geniş test komutu ve kapalı verileri
okuyan denetimler çalıştırılmadı.

Yeni testlerin kapsadığı durumlar:

- eşitlikte kararlı sıralama;
- ziyaret geçmişini koruyan tamamlanabilirlik;
- sonuç grupları;
- durum ağırlıklı oran (eksik değerler dahil);
- beklenen yeniden kurma satır sayısı;
- bölüm türleri.

## 10. Commit önerisi (yalnız öneri)

```
Last-approach error analysis on the selection routes (P2)
```

Önerilen dosyalar:

- `src/nav_last_approach.py`
- `src/nav_last_approach_report.py`
- `tests/test_nav_last_approach.py`
- `docs/navigasyon-v2-oturumlar/11-p2-son-yaklasma.md`
- `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`: ayrı bir commit olarak da atılabilir (10 sonrası
  kararlar).

Veri ve model önerilmiyor.

## 11. Codex incelemesi

İncelenecek: bu rapor ve `src/nav_last_approach.py`.

**En önemli kontrol: dal etkisi sınaması (`branch_test`).**

- Hesaplanan şey, önceki durumun diğer optimum çocuklarından iki önerinin (veya ilk 10'un) ziyaret geçmişi
  korunarak tamamlayabileceği bir dalın varlığı.
- Tanım, "geçmiş dal etkisi" sayısını (796 / 1.632) doğrudan belirliyor.
- Kontrol edilmeli:
  - tamamlanabilirlik özyinelemesi (`completable`);
  - önerilerin her adımda yeniden sıralanması;
  - bu sayının yalnız seçim keşfi olarak kalması.

**İkincil kontrol:** P2.1'de havuzlu oranlar çok bağlantılı sayfaların ağırlığını taşıyor. Yorum durum ağırlıklı
sütunlara dayanmalı.

**Kullanıcı kararı:** Gerekmiyor. Bitiş tarihi (ön kayıt, madde 6) hâlâ açık.

**11 burada bitti.** Sonraki aşama yalnız kullanıcı 12 numaralı promptu verdiğinde başlar.
