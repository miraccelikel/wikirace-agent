# 12 · P3 · R0 aday havuzları · devir raporu

18 Aralık 2026 · Oturum 12:43–13:10 (yaklaşık 27 dakika; süre sınırı yok) · Dal `nav/v2`, HEAD `3135407`

**Durum: TAMAMLANDI.** H1–H6 bütün kayıtlı seçim durumlarında ölçüldü. Kapsam:

- 274.217 ziyaret, 212.837 benzersiz durum;
- 3.200 görevde tam optimum rota erişilebilirliği;
- çözülemeyen görev yok.

**Ön kayıttaki kurala göre en iyi R0 havuzu H6.** H6'nın H5'e istatistiksel üstünlüğü gösterilemedi (5. bölüm).
Bu bir eşdeğerlik iddiası değildir. Model eğitimi, GPU, R1 ve R2 ölçümü yapılmadı. Seçim sonuçları keşif niteliğinde. Sonraki
inceleme: Codex (12 kapısı). **Engel yok.**

## 1. Başlangıç denetimi ve önkoşullar

- Dal `nav/v2`, HEAD `3135407` (11'in commit'i).
- Kullanıcının iki izlenmeyen dosyası oturum öncesinden duruyor.
- Önceden var olan bir değişiklik var: `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`. Bu, 10 sonrası
  kararlar ve hâlâ commit edilmemiş. Bu oturum ona dokunmadı.
- **Önkoşullar sağlanıyor:**
  - 11 tamam ve commit'li.
  - Ön kayıt kuralları kesinleşmiş: 5. bölüm (aday kuralları), 8. bölüm (havuz seçim kuralı), 18 Aralık onayı.
- Oturum boyunca Git'te yazma işlemi yapılmadı.

## 2. Havuzlar ve kimlikler

| Kaynak | Tanım | Kimlik |
|---|---|---|
| N4 | `rankers_v1/C_lambdarank.txt` | SHA-256 `f02cecbb…` (manifest'te) |
| Bilge | Aday başlığı ile hedef girişinin kosinüsü, **bütün** geçerli bağlantılar | Yerel Bilge gömmeleri (aşama 3) |
| TF-IDF | `rankers_v1/A_lambdarank.txt` (v1 rota sınırı hesabındaki ile aynı) | SHA-256 manifest'te |

Havuzlar ön kayıttaki 5. bölümle aynı:

- **H1, H2, H3:** N4'ün ilk 10, 20 ve 50 adayı.
- **H4:** Bilge'nin ilk 10'u.
- **H5:** N4 ve Bilge sıralarından sırayla, her kaynağın henüz seçilmemiş en yüksek adayı; 10 benzersiz.
- **H6:** N4, Bilge ve TF-IDF sıralarından aynı kuralla sırayla; 10 benzersiz.

Uygulama kuralları:

- Ziyaret edilmiş sayfalar elendi.
- Eşitlikte `argsort(-puan, kind="stable")` kullanıldı, yani bağlantı listesindeki sıra korundu.
- Bağlantılar tükenirse dönüşüm durur.

**Durumların yeniden kurulması:**

- Kayıtlı eylemler izlenerek bütün `route_audit_v1` satırları (3 tohum, 9.600 oyun) yeniden kuruldu.
- Her satır kayıtla birebir eşleşti: tık, kalan uzaklık, iki önerinin doğruluğu, ilk 10, en iyi sıra, Bilge
  indeksi.
- Oyun sonuçları da tutuyor: galibiyetler mesafesi bir olan sayfada bitiyor, kayıplar 100 tık.
- 274.217 satırın tamamı ölçüldü.

## 3. Aynı durumlarda kapsam

Kapsamın üç tanımı:

- **En az bir uygun bağlantı:** havuzda optimum bağlantı (gerçek uzaklığı bir azaltan) en az bir tane var.
- **Kapsanan pay:** bütün optimum geçerli bağlantıların havuza giren oranı.
- **İlk doğru sıra:** havuz içindeki sırası.

Optimum bağlantısı kalmamış durumlar paydaya girmiyor ve ayrıca sayılıyor. Bu durumlar sayfanın bütün optimum
bağlantıları daha önce ziyaret edildiğinde oluşuyor. Tüm ziyaretlerde 15.675 tane var:

- 12.787'si kaybedilen oyunlarda;
- 2.888'i sonradan kazanılan oyunlarda.

Başlangıçta ve optimum korunurken bu tür durum yok.

Üç kapsam türü:

- **Başlangıç:** görev başına 1 durum, 3.200.
- **Optimum korunurken:** bozulmamış optimum önek, 19.525.
- **Tüm ziyaretler:** 274.217.

**En az bir uygun bağlantı içeren havuz oranı:**

| Kapsam | Durum | H1 | H2 | H3 | H4 | H5 | H6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Başlangıç | 3.200 | %87,66 | %92,72 | %97,06 | %80,81 | %87,31 | %87,81 |
| Başlangıç, d = 2 | 800 | %67,88 | %79,00 | %90,63 | %64,50 | %69,63 | %69,88 |
| Başlangıç, d = 3 | 800 | %85,88 | %92,88 | %97,75 | %69,38 | %83,75 | %84,63 |
| Optimum korunurken | 19.525 | %84,93 | %89,72 | %94,16 | %76,24 | %85,72 | %86,04 |
| Optimum korunurken, d = 2 | 6.039 | %70,33 | %78,75 | %87,48 | %69,00 | %74,43 | %74,00 |
| Optimum korunurken, d = 3 | 6.340 | %84,26 | %89,68 | %94,46 | %65,55 | %83,28 | %84,12 |
| Tüm ziyaretler | 258.542 | %60,02 | %70,70 | %82,29 | %40,00 | %56,83 | %60,02 |
| Tüm ziyaretler, d = 2 | 41.078 | %42,86 | %55,19 | %71,89 | %41,10 | %46,83 | %47,02 |
| Tüm ziyaretler, d = 3 | 125.471 | %55,82 | %67,54 | %80,27 | %33,33 | %51,29 | %54,54 |

**Kapsanan optimum bağlantı payı** (ortalama):

| Kapsam | H1 | H2 | H3 | H4 | H5 | H6 |
|---|---:|---:|---:|---:|---:|---:|
| Optimum korunurken, d = 2 | 0,498 | 0,604 | 0,734 | 0,482 | 0,535 | 0,531 |
| Optimum korunurken, d = 3 | 0,492 | 0,611 | 0,748 | 0,288 | 0,451 | 0,474 |
| Tüm ziyaretler | 0,204 | 0,303 | 0,485 | 0,118 | 0,184 | 0,204 |

**İlk doğru sıra** (optimum korunurken, d = 2, 6.039 durum):

| Havuz | 1 | 2 | 3–5 | 6–10 | 11–20 | 21–50 | Yok |
|---|---:|---:|---:|---:|---:|---:|---:|
| H1 / H2 / H3 | 1.988 | 727 | 960 | 572 | — / 509 / 509 | — / — / 527 | 1.792 / 1.283 / 756 |
| H4 | 2.400 | 537 | 756 | 474 | — | — | 1.872 |
| H5 | 1.988 | 1.120 | 843 | 544 | — | — | 1.544 |
| H6 | 1.988 | 1.120 | 807 | 554 | — | — | 1.570 |

Okuma:

- **d = 2'de Bilge (H4) birinci sırada N4'ten daha sık doğru** (2.400'e karşı 1.988). Ama genel kapsamı daha düşük.
- **Dönüşümlü havuzlarda ikinci aday Bilge'nin henüz seçilmemiş en yüksek adayı.** Bilge'nin birincisi N4'ün
  birincisiyle aynıysa, Bilge'nin sıradaki adayı alınır. Bu havuzlar d = 2 kapsamını H1'e göre 3,7–4,1 puan
  artırıyor.
- d = 3'te ve tüm ziyaretlerde H4 belirgin biçimde zayıf. H5 ve H6 bu düzeyde H1'e yakın ya da biraz altında.

**Kısa aday listeleri** (en çok 10 geçerli bağlantı; bütün 10'luk havuzlar aynı). İlk sayı en çok 10 geçerli
bağlantılı bütün ziyaretler, ikinci sayı bunlardan en az bir optimum bağlantısı kalanlar (kapsam tablolarının
paydası):

- başlangıçta 869 / 869 (3.200 başlangıç durumundan);
- optimum korunurken 3.251 / 3.251 (19.525 durumdan);
- tüm ziyaretlerde 3.339 / 3.296 (274.217 ziyaretten; 258.542'sinde optimum bağlantı kalıyor).

Bu durumlar çıkarılınca sıralama değişmiyor. Örneğin başlangıçta H1 %83,05, H6 %83,27, H4 %73,66
(`any_long_lists`).

## 4. Tam optimum rota erişilebilirliği

**Hesaplama yöntemi:**

- Her havuz kendi dallarında hesaplandı.
- Ziyaret geçmişi ve adım sayısı korundu, çünkü bunlar sıralamayı değiştiriyor.
- Mesafesi bir olan sayfa otomatik bitiyor.
- Havuzlar iç içe olmadığı için v1'in "en küçük düzey" kısayolu kullanılmadı.
- Görev başına 20.000 açılım sınırı kondu. Hiçbir görev bu sınıra ulaşmadı; en çok 173 açılım.
- **H2 ve H3 v1 rota sınırı kayıtlarından alındı** (`limits.npz`: H2 sınır ≤ 20, H3 sınır ≤ 50; aynı tanım).
  Yeniden hesaplanan H1 bu kayıtlarla **3.200 / 3.200 görevde aynı.**

| Havuz | Erişilebilir | Oran | d₀ = 2 | 3 | 4 | 5+ | Çözülemeyen |
|---|---:|---:|---:|---:|---:|---:|---:|
| **H1** (N4 ilk 10) | 2.137 | %66,78 | 543 | 484 | 534 | 576 | 0 |
| H4 (Bilge ilk 10) | 2.019 | %63,09 | 516 | 413 | 481 | 609 | 0 |
| H5 (N4 + Bilge) | 2.286 | %71,44 | 557 | 515 | 570 | 644 | 0 |
| **H6** (N4 + Bilge + TF-IDF) | 2.296 | %71,75 | 559 | 512 | 576 | 649 | 0 |
| H2 (N4 ilk 20, ayrı bütçe) | 2.491 | %77,84 | 632 | 578 | 608 | 673 | — |
| H3 (N4 ilk 50, ayrı bütçe) | 2.855 | %89,22 | 725 | 681 | 704 | 745 | — |

**Hedef bazında eşleştirilmiş fark** (800 hedef; 2.000 tekrarlı hedef bootstrap'ı, tohum 0):

| Karşılaştırma | Görev farkı | Yüzde puan | %95 aralık (görev) | Daha iyi / daha kötü hedef |
|---|---:|---:|---|---|
| H6 − H1 | +159 | +4,97 | [+118, +206] | 168 / 73 |
| H5 − H1 | +149 | +4,66 | [+105, +198] | 173 / 93 |
| H4 − H1 | −118 | −3,69 | [−181, −53] | 167 / 254 |
| H2 − H1 | +354 | +11,06 | [+318, +395] | 265 / 0 |
| H3 − H1 | +718 | +22,44 | [+661, +779] | 405 / 0 |
| H6 − H5 | +10 | +0,31 | [−17, +39] | 70 / 69 |
| H6 − H4 | +277 | +8,66 | [+225, +332] | 294 / 99 |

- H6'ya göre görev bazında: H6'nın erişip H1'in erişemediği 256 görev var, tersi 97.
- Son iki satır ve bu görev sayısı, `pools.json`'dan sonra aynı parçalardan hesaplandı (komut 8. bölümde).

## 5. En iyi R0 adayı ve maliyet

**Ön kayıt kuralı (8. bölüm):** önce tam rota erişilebilirliği, eşitlikte d = 2 ve 3'te eşit ağırlıklı kapsama,
sonra düşük işlem süresi. Aynı bütçedeki H1, H4, H5 ve H6 karşılaştırıldı.

- Sıralama: **H6 (2.296) > H5 (2.286) > H1 (2.137) > H4 (2.019).**
- **En iyi R0: H6.**
- Uyarı: H6 − H5 farkı yalnız 10 görev ve %95 aralığı sıfırı içeriyor (−17 ile +39). Kural H6'yı seçiyor, ama
  H6'nın H5'e istatistiksel üstünlüğü gösterilemedi. Eşdeğerlik iddiası da kurulmuyor. H5, daha düşük maliyetli
  alternatif olarak raporda kalıyor.
- Eşitlik bozucunun (d = 2 ve 3 tüm ziyaret kapsamı) bilgi için değerleri: H6 0,508, H1 0,493, H5 0,491, H4 0,372.

**Durum başına aday üretim süresi** (212.837 benzersiz durum; 2 işçi; TF-IDF benzerliği hedef başına önbellekte):

| Havuz | Ortalama | p50 | p95 |
|---|---:|---:|---:|
| H1 / H2 / H3 (N4) | 4,85 ms | 4,16 ms | 10,96 ms |
| H4 (Bilge) | 1,14 ms | 1,02 ms | 2,55 ms |
| H5 | 6,02 ms | 5,25 ms | 13,46 ms |
| H6 | 9,33 ms | 8,14 ms | 20,71 ms |

- Kaynak başına ortalama: TF-IDF A sıralayıcısı 3,32 ms (p95 7,47), dönüşüm 0,03 ms.
- **Bellek:** işçi başına en çok 937 MB çalışma kümesi. İki işçi kullanıldı; başlangıçta 2,8 GiB boş bellek ölçüldü.
- Süreler yerel CPU'da, iki işçi birlikte çalışırken ölçüldü. Mutlak değerler makineye bağlı.

## 6. Süre ve çıktılar

`python -m nav_r0_pools run`:

- 16 parça (50'şer hedef), 2 işçi;
- parça süreleri toplamı 1.208 sn (12:47–13:07);
- yükleme 4 sn.

`report` 1 sn sürdü.

Çıktılar `data/interim/trwiki/20261001/nav/v2_local/12/` altında (8,6 MB):

| Dosya | İçerik | SHA-256 |
|---|---|---|
| `manifest.json` | Girdi, model ve kod kimlikleri; parça karmaları ve süreleri; bellek | `dee24d75…` |
| `chunks/chunk_00–15.npz` | Satır bazında havuz ölçüleri, durum süreleri, görev başına erişilebilirlik | manifest'te |
| `pools.json` | Bütün tablolar ve seçim kuralı | `39535ac1…` |

Kod kimlikleri:

- `nav_r0_pools.py` `3645a7c4…` (manifest'teki ile aynı);
- `nav_r0_pools_report.py` `607dd095…`.

## 7. Testler

**63 test geçti.** Ruff temiz. Geniş test komutu ve kapalı verileri okuyan denetimler çalıştırılmadı.

- 46 yeni test, bunların 40'ı rastgele küçük graflar. Bu testler erişilebilirlik aramasının geçmişe bağlı ve iç içe
  olmayan havuzlarda tam taramayla aynı sonucu verdiğini gösteriyor.
- 6 test (11) ve 11 test (rota tanısı) yeniden çalıştırıldı.

Yeni testlerin kapsadığı durumlar:

- eşitlikte kararlı sıralama;
- dönüşümlü seçim (tekrar atlama, kısa liste);
- havuz boyları;
- kapsam ölçüleri;
- açılım sınırının "çözülemedi" vermesi;
- sıra dilimleri;
- hedef bootstrap'ı.

## 8. Komutlar

```
cd src
..\.venv\Scripts\python.exe -m nav_r0_pools run
..\.venv\Scripts\python.exe -m nav_r0_pools report
cd ..
.venv\Scripts\python.exe -m pytest -q tests/test_nav_r0_pools.py tests/test_nav_last_approach.py tests/test_nav_route_audit.py
.venv\Scripts\python.exe -m ruff check src/nav_r0_pools.py src/nav_r0_pools_report.py tests/test_nav_r0_pools.py
```

Ek eşleştirilmiş farklar (H6 − H5, H6 − H4, H5 − H4) aynı parçalardan `bootstrap_total` ile tek satırlık bir komutla
hesaplandı. Dosyaya yazılmadı, sayılar bu raporda.

## 9. Commit önerisi (yalnız öneri)

```
R0 candidate pools H1-H6 on the recorded selection states (P3)
```

Önerilen dosyalar:

- `src/nav_r0_pools.py`
- `src/nav_r0_pools_report.py`
- `tests/test_nav_r0_pools.py`
- `docs/navigasyon-v2-oturumlar/12-p3-r0-havuzlari.md`

Ayrıca, bu oturuma ait olmayan ve hâlâ commit'lenmemiş `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md` var.
Veri ve model önerilmiyor.

## 10. Codex incelemesi ve kullanıcı kararı

İncelenecek: bu rapor ve `src/nav_r0_pools.py`.

**En önemli kontrol: en iyi R0'nın H6 olarak seçilmesi.**

- Kural ön kayıttaki gibi uygulandı. H6 − H5 = +10 görev ve aralığı [−17, +39]. H6'nın üstünlüğü gösterilemedi.
- Codex şunlara bakmalı:
  - `round_robin` uygulamasının ön kayıttaki dönüşüm tanımına uyması;
  - erişilebilirlik aramasının (`reachable`) her adımda havuzu geçmişle yeniden kurması;
  - H2/H3'ün v1 kayıtlarından alınmasının H1 eşleşmesiyle (3.200 / 3.200) doğrulanmış olması.

**Kullanıcı kararı (18 Aralık 2026, Codex değerlendirmesinden sonra).** Aşama onaylandı.

- Ön kayıt değiştirilmeden korunuyor.
- **H6, aynı bütçeli R0 havuzlarının ön kayıtlı kazananı olarak kabul edildi.**
- H5 daha düşük maliyetli alternatif olarak raporda kalıyor.
- H6'nın H5'e istatistiksel üstünlüğü gösterilemedi. Eşdeğerlik iddiası kurulmuyor.
- P4 dört ajan karşılaştırmasında mevcut H1 ve N4 tabanlı iki eylem korunuyor. H6 bu karşılaştırmanın yerine
  geçmiyor.
- N4+ geçiş değerlendirmesinde mevcut N4 referansı korunuyor.

**Düzeltmeler (aynı gün, 12 yeniden çalıştırılmadan, mevcut parçalarla doğrulandı):**

1. Optimum bağlantısı kalmayan 15.675 ziyaret yalnız kayıplarda değil. 2.888'i sonradan kazanılan oyunlarda,
   12.787'si kayıplarda (3. bölüm).
2. Kısa liste paydaları açık yazıldı. Tüm ziyaretlerde en çok 10 geçerli bağlantılı 3.339 ziyaret var; bunların
   3.296'sında en az bir optimum bağlantı kalıyor (3. bölüm).
3. Dönüşümlü seçimde ikinci aday, Bilge'nin henüz seçilmemiş en yüksek adayı (`round_robin` ile uyumlu; 2. ve 3.
   bölüm).

**12 burada bitti.** Sonraki aşama yalnız kullanıcı 13 numaralı promptu verdiğinde başlar.
