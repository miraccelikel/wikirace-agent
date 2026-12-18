# 18A · P3 · R1 havuzlarının (H7, H8) kayıtlı seçim durumlarında ölçümü · devir raporu

18 Aralık 2026 · Oturum 17:13–17:36 · Dal `nav/v2`, HEAD `790113a` · Yalnız CPU

**Oturum durumu: TAMAMLANDI.**

**Ana sonuçlar:**

- Önce iki kod düzeltmesi yapıldı. Ardından 17'nin kayıtları salt okunur denetlendi. İkisi de seçim verisine
  dokunmadan bitti. 17'nin üç dosyasının karmaları denetimden önce ve sonra aynı.
- Tam optimal rota erişilebilirliği:
  - H8: 2.353 / 3.200 (%73,53);
  - H7: 2.323 (%72,59);
  - H6: 2.296;
  - H5: 2.286;
  - H1: 2.137.
- Hiçbir görev çözümsüz kalmadı. En büyük arama 132 genişletme; bütçe 20.000.
- Ön kayıt §8 sırasına göre aynı 10 aday bütçesinde ilk sırada **H8**. Erişilebilirlikte tam eşitlik olmadığından
  kapsama ve süre sıralamayı belirlemedi.
- Eşli farklar (görev sayısı; 95% aralık, hedef bootstrap):

  | Fark | Görev | Aralık |
  |---|---:|---|
  | H8 − H1 | +216 | [+167, +269] |
  | H7 − H1 | +186 | [+136, +239] |
  | H8 − H6 | +57 | [+10, +102] |
  | H7 − H6 | +27 | [−17, +71] |
  | H8 − H7 | +30 | [+6, +55] |

- **Tek adım kapsamada d = 2 kazancı d = 3'e taşınmıyor.**
  - Bütün ziyaretlerde kalan uzaklık d = 2'de H7 ve H8, H1'den yaklaşık +4,6 puan yukarıda.
  - Kalan d = 3'te ise H1'in 7,5–7,7 puan, H6'nın 6,2–6,4 puan altında.
- Buna karşın tam rotada kazanç sürüyor. Kazanç en çok d₀ = 4 ve 5+ başlangıçlarında.
- Bu sonuçlar seçim kümesinde bir geliştirme bulgusu. Oyun kazanımı, Optimal@0, SPL veya RL için bir iddia
  taşımıyor (8. bölüm).

## 1. Başlangıç

- 17:13:16'da şunlar gözden geçirildi:
  - dal `nav/v2`, HEAD `790113a` (kullanıcının 17 commit'i);
  - izlenen ve izlenmeyen dosyalar.
- **Önceden kalan, bu oturuma ait olmayan değişiklikler:**
  - `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md` (değiştirilmiş);
  - kullanıcının iki izlenmeyen dosyası: `docs/literatur-incelemesi.md` ve `docs/yapilanlar-ve-kod-rehberi.pdf`.

  Üçüne de dokunulmadı.
- Git yalnız okundu: `status`, `log`, `diff`. Commit, stage, stash veya dal değişikliği yapılmadı.
- **Kapsam dışı kalanlar:**
  - GPU, gömme, eğitim ve ayar araması;
  - PPO çıkarımı ve yeni oyun;
  - 18B hazırlığı ve R2 aday girişleri;
  - teyit, test ve arşiv dosyaları.

## 2. İki kod düzeltmesi (seçimden önce)

Düzeltmeler `src/nav_n4_plus_decision.py` dosyasında. Bu dosya 17'de yazıldı ve `790113a` ile commit edildi; 18A
değişiklikleri commit edilmedi.

### 2.1 Bağımsız doğrulama uyuşmazlığında durma

- **`check_decision`** H7 ve H8 için şunları denetler:
  - kayıtlı birleşik farkı ve aralığın iki ucunu bağımsız hesapla karşılaştırır (yuvarlanmamış sayılarla, atol
    1·10⁻¹², rtol 0);
  - katmanlardan kurulan farkın dosyadaki farkla aynı olmasını;
  - kayıtlı aralığın farkı içermesini.
- Ayrıca 13'ün `sample.npz` dosyasındaki 160 iç hedef ile 14'ün iç görev kimliklerinden d = 2 ve d = 3 katmanlarının
  hedef kimliklerini kurar. Her katmanın sıralı hedef kümesinin bu 160 hedefle birebir aynı olduğunu denetler; yalnız
  sayının tutması yetmez.
- **Herhangi bir hata durumu DOĞRULANAMADI yapar.** Hata türleri:
  - eksik alan;
  - sonlu olmayan değer;
  - yanlış hedef kümesi;
  - bağımsız uyuşmazlık;
  - çelişkili kayıt.
- Bu durumda `fail()` şunları yapar:
  - kırılan denetimleri İngilizce konsol iletisinde adlarıyla yazar;
  - `VerificationFailed` (kod 2) ile çıkar.
- Yazım `publish()` üzerinden yapılır ve hata varken hiçbir dosya yazılmaz. Ne karar ne model listesi yayımlanır;
  önceki geçerli dosyalar silinmez ve üzerine yazılmaz.
- Geçerli bir olumsuz karar ("KOŞUL SAĞLANMADI") ayrı bir sonuçtur ve normal biçimde yayımlanır.

### 2.2 15'in örneklem ve eşleşme denetimlerinin zorunlu olması

`check_pilot` şunları denetler:

- Üç kol (`h8_112`, `h8_112_minilm`, `h8_112_bilge`) bulunmalı. Her kolun etiket ve ağırlık karması geçerli ve boş
  olmayan bir SHA-256 olmalı.
- Etiket karmaları kollar arasında tek bir değer olmalı. Ağırlık karmaları da öyle; iki denetim ayrı yapılır.
- 15'in `inner_validation.json` dosyasında `2`, `3`, `4+` ve `all` katmanlarının her biri 160 hedef taşımalı.
- Eksik kol veya katman boş bir döngüden geçip onay almaz. Örneğin boş bir sözlük üç ayrı hata verir.
- Önceki denetimler korundu:
  - kimlik ve ayarlar;
  - pilot eşiğinin yeniden hesaplanması;
  - `check.ok`.

`same_labels_and_weights` ve katman hedefleri artık nihai `ok` değerine girer.

### 2.3 Regresyon testleri

`tests/test_nav_n4_plus_decision.py` dosyasında 17'den kalan 6 testin yanına 12 yeni test fonksiyonu eklendi.
Parametreli durumlarla birlikte toplam 20 test var ve 20'si de geçti.

Yalnız sentetik girdilerle şu durumlar sınandı:

- normal başarı ve geçerli eşik altı karar;
- bağımsız farkta, alt uçta ve üst uçta uyuşmazlık;
- katman ile dosya arasında çelişki;
- NaN;
- aynı sayıda ama farklı hedefler;
- eksik katman ve 159 hedefli katman;
- pilotta eksik kol ve boş kol sözlüğü;
- yalnız etiket ve yalnız ağırlık uyuşmazlığı;
- pilotta eksik katman ve 159 hedef.

Geçici dizinde ayrıca şu iki şey gösterildi:

- hata varken hiçbir geçerli dosya yazılmıyor;
- var olan dosyanın baytları değişmiyor.

### 2.4 Mevcut 17 kayıtlarının denetimi (salt okunur)

- `python -m nav_r1_pools audit` komutu `audit_existing()` işlevini çağırdı.
- 17'nin yazan `verify` ve `decide` aşamaları özgün dizinde çalıştırılmadı. Onaylı bağımsız hesap yeniden puanlanmadı;
  denetim, `decision.json` içinde saklanan bağımsız değerleri yeni denetimlerden geçirdi.
- Kayıt `18A/audit_17.json` (`dae38530…`), tarih 17:18:42. Sonuçlar:

| Denetim | Sonuç |
|---|---|
| H7: katmanlardan fark / dosyadaki fark / bağımsız fark | 0,0058011699 (üçü de 1·10⁻¹² içinde) |
| H7 aralığı: kayıtlı / bağımsız | [−0,0138835290, +0,0251765634] (aynı) |
| H8: fark | 0,0004189299 (aynı) |
| H8 aralığı | [−0,0213350158, +0,0211932378] (aynı) |
| d = 2 ve d = 3 hedef kümeleri | 13'ün 160 iç hedefiyle birebir aynı |
| 15 pilotu | üç kol var; etiket ve ağırlık karmaları ortak; dört katmanın her biri 160 hedef; `check.ok` doğru; iki kol da geçmiyor |
| Model kilidi | aşağıdaki listede |
| N4+ kararı | KOŞUL SAĞLANMADI (geçerli olumsuz karar; engel değil) |
| N4+ | yolu boş, eğitilmedi |

Model kilidinde denetlenenler:

- N4 = `rankers_v1/C_lambdarank.txt`, `f02cecbb…`;
- H7 = `14/models/h7.txt`, `83a441c2…`;
- H8 = `14/models/h8.txt`, `8d32225d…`; kategorik alanlar `first_kind` ve `first_section_type`;
- özellik sırası, bağlam kuralları ve 14–15 kaynak kimlikleri.

17'nin dosya karmaları denetimden önce ve sonra aynı:

| Dosya | SHA-256 |
|---|---|
| `17/verify.json` | `ed33bb2fa22221c4b049ade996be8e6cd46d244568ffeb8f556f4dd78bb52ab9` |
| `17/decision.json` | `9f76d39586ee25619d2ebba14334383f9cf371ae5fd41824cef8d442b8a3f40a` |
| `17/models.json` | `c8a7ad3355b77ca4ec4634826397f2c68c48eb0956e3fa8d0d7982a22ddcf316` |

### 2.5 Seçim öncesi test ve statik denetim

- `pytest -q tests/test_nav_n4_plus_decision.py tests/test_nav_r1_pools.py`: 30 geçti.
- `ruff check` (iki modül, iki test dosyası): temiz.
- **Kurulum sırasında yakalanıp düzeltilen iki hata:**
  - Sentetik bir test kurulumu H8'in N4 değerini H7'ninkinden farklı veriyordu. Bu yüzden yeni denetim haklı olarak
    hata verdi; test, katman başına tek N4 kullanacak biçimde düzeltildi.
  - Ruff E501 (satır uzunluğu) uyarısı giderildi.

Seçim verisine ancak bu adımlar geçtikten sonra erişildi.

## 3. Ölçüm planının kaydı (seçim sonucundan önce)

- `python -m nav_r1_pools register` planı `18A/settings.json` dosyasına yazdı (`4e1a8b6a…`).
- Kayıt, seçim verisi açılmadan önce yapıldı. `run` ve `report` aşamaları planın değişmediğini denetler.
- **Plan:**
  - **Kapsam:** 800 hedef × 4 başlangıç uzaklığı = 3.200 görev ve üç PPO-Full tohumunun kayıtlı durumları.
  - **Modeller:** N4, H7 ve H8, karmalarıyla.
  - **Havuz tanımları:**
    - R0, 10 aday: H1, H4, H5, H6;
    - R0 referansı: H2 (20 aday) ve H3 (50 aday);
    - R1: H7 ve H8.
  - **Eşli karşılaştırmalar:** H7−H1, H8−H1, H7−H6, H8−H6, H8−H7.
  - **Paydalar:** 12'nin kuralı.
  - **Sıralama:** kararlı azalan sıra; eşitlikte bağlantı sırası korunur.
  - **Genişletme bütçesi:** 20.000.
  - **Süre ölçümü:** bileşen bileşen.
  - **Bootstrap:** 2.000 tekrar, tohum 0. Birim, 4 görevli seçim hedefi; çekilişler bütün çiftlerde ortak.
  - **§8 seçim kuralı.**
- **Uygulanmayanlar** plana açıkça yazıldı:
  - N4+ iki öneri erişilebilirlik testi;
  - 1.228 / 3.200 denetimi;
  - +64 görev kuralı;
  - açgözlü N4+ oyunları.

  Bunlar H7 ve H8'e de taşınmadı.

## 4. Yöntem

- **Durumlar.**
  - 12'nin `evaluate_target` akışı aynen kullanıldı: her kayıtlı durum `route_audit_v1/replay.npz` ile kaydedilmiş
    eylemlerden yeniden kuruldu.
  - Her satırda 7 kayıtlı alan yeniden hesaplanıp karşılaştırıldı: tık, kalan uzaklık, a0/a1 doğruluğu, havuz,
    N4 en iyi sırası, a1 sırası.
  - Her oyunun sonucu da kazanç/kayıp ve tık sayısı üzerinden denetlendi.
  - Hiç uyuşmazlık çıkmadı.
- **Adaylar ve sıralama.**
  - Mevcut sayfanın bütün geçerli bağlantılarından ziyaret edilmiş önek çıkarıldı. Kalan adayların hepsi
    puanlandı.
  - Kararlı azalan sıranın ilk 10'u alındı; eşitlikte grafikteki bağlantı sırası korundu.
  - Uzaklığı 1 olan sayfada son tık otomatik; böyle durumlar satır üretmez.
  - H7 ve H8 her adımda kendi başına uygulandı; uzaklığa göre geçiş yok.
- **Özellikler (14'ün üretimi aynen).**
  - N4'ün 10 özelliği: `FeatureBuilder` C, adım = o ana kadarki tık sayısı.
  - `t_to_v_intro`: hedefin kendi giriş metnindeki bağlantı (t → v).
  - u → v kenarının 8 bağlam sütunu (`14/edge_context.npy`). Bağlamı eksik adaylar NaN ile korundu.
  - Hepsi float32.
  - **Modele girmeyenler:** v → t, aday metni, gerçek uzaklık, öğretmen eylemi ve görev kimliği. Gerçek uzaklık
    yalnız etiket olarak kullanıldı.
- **R0 havuzları yeniden hesaplanmadı.**
  - 12'nin parçalarındaki H1–H6 satırları `(tohum, oyun, tık)` anahtarıyla eşlendi; satır sırasına güvenilmedi.
  - Anahtarlar tekil ve iki tarafta aynı.
  - `remaining`, `on_path`, `links` ve `optimal` alanları birebir aynı.
  - Bu çalışmada yeniden hesaplanan H1 de 12'nin H1'iyle birebir aynı: `any`, `covered` ve `rank`.
- **Erişilebilirlik.**
  - `nav_r0_pools.reachable` her havuzun kendi dallarında çalıştırıldı: kesin azalan rota, ve her tık o sayfanın
    havuzunda olmalı.
  - Havuz, ziyaret geçmişi, mevcut sayfa, hedef ve adımdan yeniden kurulur. Bellek tam yol anahtarıyla tutulur:
    aynı sayfaya farklı geçmişlerle gelen dallar birleştirilmez.
  - Görev başına ve havuz başına 20.000 genişletme sınırı var. Sınırı aşan görev "çözümsüz" sayılır, erişilemez
    sayılmaz.
  - İlk tam optimal yolda durulur. "Erişilemez" kararı ancak bütün uygun dallar tükenince verilir.
  - BFS yalnız etiket için kullanıldı. H2 ve H3 değerleri 12'den (v1 rota sınırları) alındı.

## 5. Tutarlılık

| | 12'nin değeri | 18A |
|---|---:|---:|
| Başlangıç | 3.200 | 3.200 |
| Optimal önek durumu | 19.525 | 19.525 |
| Bütün ziyaretler | 274.217 | 274.217 |
| Optimal geçerli bağlantısı olmayan durum | 15.675 | 15.675 |
| Paydaya giren ziyaret | 258.542 | 258.542 |
| Erişilebilirlik: H1 / H5 / H6 | 2.137 / 2.286 / 2.296 | 2.137 / 2.286 / 2.296 (12'nin parçalarından) |

Hiçbir sayı uydurularak eşitlenmedi. Rapor aşaması bu değerlerden biri tutmasaydı dururdu.

## 6. Havuz kapsaması

**Paydalar.**

- 12'nin kuralı geçerli: optimal geçerli bağlantısı olmayan durumlar paydaya girmez ve ayrı sayılır.
- Bu durumlar yalnız bütün ziyaretlerde var: tümünde 15.675, kalan d = 3'te 12.277.
- Durumlar eşit ağırlıklı.
- Kısa listeler (≤ 10 geçerli bağlantı) her tabloda ayrı sayıldı. "Uzun" sütunu, kısa listeler çıkarılınca kalan
  oranı verir.
- d₀ başlangıç uzaklığıdır; tablolardaki d, durumun **kalan** uzaklığıdır.

### 6.1 İlk tık (başlangıç durumları, tohum 0)

Değerler: en az bir optimal aday içeren durumların payı, %.

| Katman | Durum | Kısa | H1 | H4 | H5 | H6 | H7 | H8 | H2 (20) | H3 (50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tümü | 3.200 | 869 | 87,66 | 80,81 | 87,31 | 87,81 | 87,41 | 87,97 | 92,72 | 97,06 |
| Kalan d = 2 | 800 | 17 | 67,88 | 64,50 | 69,62 | 69,88 | 70,25 | 71,38 | 79,00 | 90,62 |
| Kalan d = 3 | 800 | 55 | 85,88 | 69,38 | 83,75 | 84,62 | 83,25 | 84,62 | 92,88 | 97,75 |

Kapsanan optimal bağlantı payı, %:

| Katman | H1 | H6 | H7 | H8 |
|---|---:|---:|---:|---:|
| Tümü | 71,11 | 70,35 | 69,42 | 69,99 |
| d = 2 | 59,01 | 61,58 | 62,27 | 62,98 |
| d = 3 | 66,16 | 63,22 | 61,30 | 62,37 |

### 6.2 Optimal önekler (19.525 durum, 3.251 kısa liste)

| Katman | Durum | H1 | H4 | H5 | H6 | H7 | H8 | H2 | H3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tümü: en az bir optimal | 19.525 | 84,93 | 76,24 | 85,72 | 86,04 | 84,72 | 84,76 | 89,72 | 94,16 |
| Tümü: kapsanan pay | | 57,49 | 46,46 | 55,99 | 57,36 | 56,35 | 56,63 | 68,79 | 80,62 |
| d = 2: en az bir | 6.039 | 70,33 | 69,00 | 74,43 | 74,00 | 73,82 | 73,92 | 78,75 | 87,48 |
| d = 2: kapsanan pay | | 49,82 | 48,24 | 53,53 | 53,12 | 54,70 | 54,90 | 60,37 | 73,40 |
| d = 3: en az bir | 6.340 | 84,26 | 65,55 | 83,28 | 84,12 | 81,72 | 81,80 | 89,68 | 94,46 |
| d = 3: kapsanan pay | | 49,17 | 28,80 | 45,14 | 47,44 | 45,00 | 45,41 | 61,09 | 74,78 |

### 6.3 Bütün ziyaretler (274.217 durum; 258.542 paydada; 3.296 kısa liste)

| Katman | Paydada | H1 | H4 | H5 | H6 | H7 | H8 | H2 | H3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tümü: en az bir optimal | 258.542 | 60,02 | 40,00 | 56,83 | 60,02 | 53,99 | 54,15 | 70,70 | 82,29 |
| Tümü: kapsanan pay | | 20,42 | 11,80 | 18,43 | 20,38 | 17,58 | 17,69 | 30,31 | 48,45 |
| d = 2: en az bir | 41.078 | 42,86 | 41,10 | 46,83 | 47,02 | 47,54 | 47,45 | 55,19 | 71,89 |
| d = 2: kapsanan pay | | 27,16 | 26,22 | 30,87 | 31,22 | 32,42 | 32,23 | 38,68 | 57,46 |
| d = 3: en az bir | 125.471 | 55,82 | 33,33 | 51,29 | 54,54 | 48,13 | 48,33 | 67,54 | 80,27 |
| d = 3: kapsanan pay | | 19,16 | 8,77 | 16,34 | 18,37 | 15,20 | 15,46 | 29,10 | 47,60 |

Kısa listeler çıkarılınca oranlar en fazla 0,6 puan değişiyor; sıralama değişmiyor. Kalan d = 3'te 137.748 durumun
12.277'sinde optimal geçerli bağlantı yok; paydada 125.471 durum kalıyor.

**İlk doğru adayın sırası** (bütün ziyaretler, paydadaki 258.542 durum):

| Havuz | 1 | 2 | 3–5 | 6–10 | 11–20 | 21–50 | Havuzda doğru aday yok |
|---|---:|---:|---:|---:|---:|---:|---:|
| H1 | 66.086 | 25.258 | 35.695 | 28.133 | – | – | 103.370 |
| H4 | 30.443 | 15.704 | 29.503 | 27.760 | – | – | 155.132 |
| H5 | 66.086 | 13.188 | 41.224 | 26.440 | – | – | 111.604 |
| H6 | 66.086 | 13.188 | 43.168 | 32.727 | – | – | 103.373 |
| H7 | 47.218 | 23.257 | 37.816 | 31.306 | – | – | 118.945 |
| H8 | 46.314 | 23.102 | 38.797 | 31.796 | – | – | 118.533 |
| H2 | 66.086 | 25.258 | 35.695 | 28.133 | 27.613 | – | 75.757 |
| H3 | 66.086 | 25.258 | 35.695 | 28.133 | 27.613 | 29.959 | 45.798 |

H7 ve H8'de doğru adayın ilk sırada olduğu durum sayısı, H1'e göre yaklaşık 19.000–20.000 eksik. R1'in kazancı
ilk sıradan değil, havuzun derinliğinden geliyor.

### 6.4 R0 ile R1 arasındaki fark (kapsama)

Bütün ziyaretlerde, en az bir optimal aday payı, puan:

| | d = 2 | d = 3 | d2/d3 eşit ağırlıklı ortalama |
|---|---:|---:|---:|
| H7 − H1 | +4,68 | −7,69 | −1,51 |
| H8 − H1 | +4,59 | −7,49 | −1,45 |
| H7 − H6 | +0,52 | −6,41 | −2,95 |
| H8 − H6 | +0,43 | −6,21 | −2,89 |

d2/d3 ortalamaları: H1 49,34; H4 37,22; H5 49,06; H6 50,78; H7 47,83; H8 47,89.

## 7. Tam optimal rota erişilebilirliği

| Havuz | Erişilir | Oran | Erişilemez | Çözümsüz | d₀ = 2 | d₀ = 3 | d₀ = 4 | d₀ = 5+ | Genişletme: medyan / p95 / en çok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H1 | 2.137 | %66,78 | 1.063 | 0 | 543 | 484 | 534 | 576 | 3 / 23 / 173 |
| H4 | 2.019 | %63,09 | 1.181 | 0 | 516 | 413 | 481 | 609 | 2 / 11 / 71 |
| H5 | 2.286 | %71,44 | 914 | 0 | 557 | 515 | 570 | 644 | 3 / 13 / 122 |
| H6 | 2.296 | %71,75 | 904 | 0 | 559 | 512 | 576 | 649 | 3 / 14 / 160 |
| **H7** | 2.323 | %72,59 | 877 | 0 | 562 | 508 | 592 | 661 | 3 / 11 / 123 |
| **H8** | 2.353 | %73,53 | 847 | 0 | 571 | 518 | 598 | 666 | 3 / 12 / 132 |
| H2 (20, 12'den) | 2.491 | %77,84 | | | | | | | |
| H3 (50, 12'den) | 2.855 | %89,22 | | | | | | | |

Her katmanda 800 görev var.

### 7.1 Eşli karşılaştırmalar

- 3.200 görevin hepsi karşılaştırıldı; çözümsüz görev olmadığından hiçbiri dışarıda kalmadı.
- 95% aralık yüzdelik yöntemle hesaplandı: 800 hedef 4 göreviyle birlikte yeniden örneklendi, 2.000 tekrar, tohum 0.
  Aynı çekiliş matrisi beş çiftte ortak.

| Çift | Net görev | Puan | 95% aralık (görev) | 95% aralık (puan) | Yalnız ilkinde | Yalnız ikincisinde | Hedef: iyi / eşit / kötü |
|---|---:|---:|---|---|---:|---:|---|
| H7 − H1 | +186 | +5,81 | [+136, +239] | [+4,25, +7,47] | 330 | 144 | 214 / 482 / 104 |
| H8 − H1 | +216 | +6,75 | [+167, +269] | [+5,22, +8,41] | 346 | 130 | 226 / 477 / 97 |
| H7 − H6 | +27 | +0,84 | [−17, +71] | [−0,53, +2,22] | 202 | 175 | 146 / 531 / 123 |
| H8 − H6 | +57 | +1,78 | [+10, +102] | [+0,31, +3,19] | 220 | 163 | 157 / 525 / 118 |
| H8 − H7 | +30 | +0,94 | [+6, +55] | [+0,19, +1,72] | 94 | 64 | 77 / 669 / 54 |

Başlangıç katmanına göre net görev farkı [95% aralık]:

| Çift | d₀ = 2 | d₀ = 3 | d₀ = 4 | d₀ = 5+ |
|---|---|---|---|---|
| H7 − H1 | +19 [−2, +41] | +24 [+2, +47] | +58 [+37, +79] | +85 [+66, +103] |
| H8 − H1 | +28 [+6, +51] | +34 [+13, +56] | +64 [+43, +84] | +90 [+71, +110] |
| H7 − H6 | +3 [−17, +23] | −4 [−26, +17] | +16 [−2, +35] | +12 [−4, +27] |
| H8 − H6 | +12 [−10, +34] | +6 [−13, +25] | +22 [+4, +42] | +17 [0, +33] |
| H8 − H7 | +9 [−5, +23] | +10 [−4, +25] | +6 [−5, +17] | +5 [−5, +15] |

Katman aralıkları yalnız betimleyici; çoklu karşılaştırma için düzeltilmedi.

### 7.2 Ön kayıt §8 sıralaması

Aynı 10 aday bütçesinde sıra: **H8 > H7 > H6 > H5 > H1 > H4**.

- Bütün komşu çiftler tam erişilebilirlikte ayrışıyor. Bu yüzden d2/d3 kapsaması ve süre kuralı devreye girmedi.
- R1 içinde ilk sırada H8. H8 − H7 = +30 görev [+6, +55].
- R0 ile karşılaştırma: H8, 12'de seçilen H6'yı +57 görev [+10, +102] geçiyor. H7'nin H6'ya üstünlüğü ise aralıkta
  sıfırı içeriyor.

## 8. Yorum

- **d = 2 kazancı d = 3'te tek adımda sürmüyor.**
  - 14'ün iç doğrulaması aynı örüntüyü göstermişti: H7 d = 2'de N4'ten +3,95 puan iyi, d = 3'te 2,79 puan kötü.
  - Seçim durumlarında da kalan d = 2'de H7 ve H8, H1'den ve H6'dan iyi.
  - Kalan d = 3'te 6–8 puan geride kalıyorlar. Bu, ilk tıkta, optimal öneklerde ve bütün ziyaretlerde aynı yönde.
- **Tam rotada ise kazanç sürüyor ve d₀ büyüdükçe artıyor.** Olası açıklama şu:
  - Tam rota tek bir optimal dalın her adımda havuzda kalmasını ister.
  - R1 havuzu son yaklaşma adımında (kalan d = 2) daha çok doğru aday tutuyor. Uzak başlangıçlarda bu fark birçok
    dalda tekrarlanıyor.
  - Kalan d = 3'teki tek adım kaybı ise başka dallarla telafi edilebiliyor.
- **Bu yalnız bir açıklama; ayrıca sınanmadı.** Bütün ziyaretler PPO-Full'un kendi yollarından geliyor; bu durumlar
  tam rota aramasının dallarıyla aynı kitle değil.
- **İlk sıra zayıflığı.** H7 ve H8'in avantajı ilk sıradan gelmiyor: ilk doğru adayın 1. sırada olduğu durumlar
  H1'den yaklaşık 19–20 bin eksik. Açgözlü bir politikada bu zayıflık önemli olabilir. Bu oturumda oyun oynanmadığı
  için oyun kazanımı, Optimal@0, SPL veya RL hakkında bir sonuç çıkarılmadı.
- **H8'in H7'ye katkısı küçük ama aralığı sıfırın üstünde:** +30 görev [+6, +55]. 14'te, iç doğrulamanın R@10
  değerinde H8, H7'den kötüydü. Erişilebilirlikteki bu küçük fark, o sonuçla çelişmiyor ama onu da tersine çevirmiyor.

## 9. Maliyet

Çalışma:

- 16 parça × 50 hedef, toplam 757,7 s (12,6 dk).
- 2 işçi; işçi başına çalışma kümesi en çok 1.075 MB. Başlangıçta boş bellek 4.180 MB'tı.
- Yeniden kurulan benzersiz durum: 212.837 (274.217 satır).
- Önbellek hedef başına tutuldu ve anahtarı tam yol. Erişilebilirlik araması, yeniden kurulumda sıralanmış yolları
  tekrar kullandı.

**Aday üretim süresi** (benzersiz durum başına, bu çalışma, ms):

| | Ortalama | p50 | p95 |
|---|---:|---:|---:|
| N4 (özellik + tahmin) | 3,75 | 3,27 | 8,50 |
| H7 (N4 özellikleri + t → v + tahmin + sıralama) | 2,66 | 2,25 | 6,29 |
| H8 (H7'ninkiler + bağlam + tahmin + sıralama) | 2,90 | 2,45 | 6,90 |

**Bileşenler** (ortalama, ms):

| Bileşen | Süre |
|---|---:|
| N4 özellik kurma | 1,54 |
| N4 tahmini | 2,22 |
| t → v | 0,04 |
| bağlam okuma | 0,01 |
| H7 tahmini | 1,02 |
| H8 tahmini | 1,25 |
| sıralama (dört sıralamanın toplamı; üst sınır) | 0,07 |

**Okuma notları:**

- H7 ve H8, N4'ün özelliklerini kullanıyor ama N4 tahminine ihtiyaç duymuyor.
- 12'nin R0 süreleri ayrı ve daha önceki bir çalışmadan: H1 4,85, H4 1,14, H5 6,02, H6 9,33 ms. Bu tabloyla
  birleştirilmedi. Sıralamada süre kullanılmadı.

**Tam rota aramasının maliyeti:**

- Genişletme sayıları 7. bölümde. Duvar saati süresi H7 için 54,1 s, H8 için 16,7 s.
- Bu iki süre karşılaştırılamaz. Önbellek üç havuzu birlikte tuttuğu için önce çalışan H7 araması yeni yolların
  özelliklerini hesapladı, H8 de onları kullandı. Sıradan bağımsız maliyet ölçüsü genişletme sayısıdır.

## 10. Dosyalar, çıktılar, komutlar ve testler

**Bu oturumda değişen dosyalar:**

| Dosya | Değişiklik |
|---|---|
| `src/nav_n4_plus_decision.py` | 2. bölümdeki düzeltmeler (17'nin dosyası; 18A kısmı: doğrulama ayrımı, `fail` / `publish`, `check_decision`, `check_pilot`, `check_models`, `audit_existing`) |
| `tests/test_nav_n4_plus_decision.py` | 12 yeni test fonksiyonu (20 test); 17'nin 6 testi değişmedi |
| `src/nav_r1_pools.py` | yeni |
| `tests/test_nav_r1_pools.py` | yeni |
| `docs/navigasyon-v2-oturumlar/18A-p3-r1-olcum.md` | yeni (bu rapor) |

`tests/test_nav_r1_pools.py` dosyasında 10 sentetik test var:

- bilgi yönü (yalnız t → v);
- ziyaret süzgeci;
- kısa liste ve optimal adayı olmayan durumların paydası;
- eşitlikler ve ilk 10;
- eksik bağlam;
- ilk dal başarısız olup başka optimal dalın başarması;
- aynı sayfaya farklı geçmişlerle gelinmesi;
- genişletme sınırı;
- eşli bootstrap: ortak çekiliş, çözümsüzlerin dışlanması, simetri;
- §8 sıralaması.

**Önceden kalan değişiklikler (bu oturuma ait değil):**

- `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`;
- `docs/literatur-incelemesi.md`;
- `docs/yapilanlar-ve-kod-rehberi.pdf`.

**Çıktılar** (`data/interim/trwiki/20261001/nav/v2_local/18A/`, depoya girmez):

| Dosya | SHA-256 |
|---|---|
| `audit_17.json` | `dae3853081117481ab5f55cfc979a67ff8f9cfd486807e6483ab0bc1a4acfe8e` |
| `settings.json` | `4e1a8b6ab658d256f78b0e7341c0882db513b0994bdac6985551954bc35435e4` |
| `manifest.json` (16 parça; karmaları içinde) | `48ef4329ead15ffbf3a04f0737e44e7a0be39b0babf8e8e59b30097255bd574d` |
| `chunks/chunk_00.npz` … `chunk_15.npz` | `manifest.json` içinde |
| `pools.json` | `40dc621fec73bfa3024dd9c77709089028a0e063acab13417417f6783f094fd5` |
| `run_log.txt` | `5c7429f4733b3ce363fb26b846c68c91d4abd210c3286d306ab1518d3bcbd582` |

**Girdi karmaları** (`manifest.json` içinde, çalışmanın başında yeniden denetlenir):

| Girdi | SHA-256 |
|---|---|
| `replay.npz` | `431fbd2e…` |
| N4 | `f02cecbb…` |
| H7 | `83a441c2…` |
| H8 | `8d32225d…` |
| `edge_context.npy` | `a99e51b2…` |
| `intro_links.npz` | `97d15d1d…` |
| `nav_r1_pools.py` | `35c40d51…` |
| `nav_h7_h8.py` | `fdeb93bd…` |

**Kod dosyalarının son karmaları:**

| Dosya | SHA-256 |
|---|---|
| `nav_n4_plus_decision.py` | `a817b664…` (denetim kaydındaki kodla aynı) |
| `nav_r1_pools.py` | `35c40d51…` (çalışmadaki kodla aynı) |
| `test_nav_r1_pools.py` | `1965bda4…` |
| `test_nav_n4_plus_decision.py` | `3bd1cc18…` |

Komutlar, sırayla (`src/` içinden, `PYTHONIOENCODING=utf-8`):

```
../.venv/Scripts/python.exe -m nav_r1_pools audit      # 17:18, 0.2 s
../.venv/Scripts/python.exe -m nav_r1_pools register   # 17:19
../.venv/Scripts/python.exe -m nav_r1_pools run        # 17:19-17:32, 2 workers, 757.7 s
../.venv/Scripts/python.exe -m nav_r1_pools report     # 17:32
```

Testler (tam paket çalıştırılmadı):

```
.venv/Scripts/python.exe -m pytest -q tests/test_nav_r1_pools.py tests/test_nav_n4_plus_decision.py \
    tests/test_nav_h7_h8.py tests/test_nav_embed_pilot.py tests/test_nav_r0_pools.py   # 96 passed
.venv/Scripts/python.exe -m ruff check src/nav_r1_pools.py src/nav_n4_plus_decision.py \
    tests/test_nav_r1_pools.py tests/test_nav_n4_plus_decision.py                      # clean
```

## 11. Commit önerisi (yalnız öneri)

```
Stop N4+ decision on unverifiable records and measure R1 pools H7/H8 on the selection states (P3, session 18A)
```

Önerilen dosyalar:

- `src/nav_n4_plus_decision.py`
- `tests/test_nav_n4_plus_decision.py`
- `src/nav_r1_pools.py`
- `tests/test_nav_r1_pools.py`
- `docs/navigasyon-v2-oturumlar/18A-p3-r1-olcum.md`

Veri ve model önerilmiyor.

## 12. Codex incelemesi ve kullanıcı kararı

**İncelenecekler:**

- bu rapor;
- `src/nav_n4_plus_decision.py` (2. bölüm);
- `src/nav_r1_pools.py`;
- `18A/audit_17.json`, `settings.json` ve `pools.json`.

**En önemli bulgu:**

- Tam rota erişilebilirliğinde H8, 12'de seçilen R0 havuzu H6'yı +57 görev [+10, +102] geçiyor.
- H7'nin H6'ya farkı ise belirsiz: +27 [−17, +71].
- Tek adım kapsamada R1'in d = 2 kazancı d = 3'te 6–8 puanlık kayba dönüyor. Ayrıca ilk sıradaki doğru aday sayısı
  H1'den belirgin biçimde düşük.

**Kullanıcı kararı gereken konular:**

- **H8, 18B'ye R1 havuzu olarak taşınsın mı?** §8 kuralına göre ilk sırada H8.
- **İlk sıra zayıflığı 18B'nin tanısında ayrıca ele alınsın mı?** Bu zayıflık açgözlü bir politikada önem
  kazanabilir.

**18A burada bitti.** 18B kodu yazılmadı, R2 aday girişleri açılmadı, tanı başlatılmadı. Kullanıcı değerlendirmesi,
açık onayı ve 18B promptu bekleniyor.

## İnceleme eki (18B, 18 Aralık 2026)

Bu ek 18B oturumunda eklendi. Yukarıdaki ana metin ve özgün sonuçlar değiştirilmedi. Sayılar yalnız 12'nin ve 18A'nın
kayıtlı parçalarındaki sıralardan yeniden hesaplandı; aday girişleri kullanılmadı.

- Parçaların karmaları manifest kayıtlarıyla denetlendi.
- Satırlar `(tohum, oyun, tık)` anahtarıyla eşlendi.
- Kayıt: `v2_local/18B/verify_18A.json` (`23c8d2c5…`).

**Kabul edilen kararlar:**

- H8, R1 referansı olarak kabul edildi.
- H8 − H6 = +57 görev [+10, +102]. Bu, seçim kümesinde tam optimum rota erişilebilirliği sonucudur. Oyun kazanımı veya
  yeni bir eşik anlamı taşımaz.

**Başlangıç uzaklığına göre fark.**

| Fark | d₀ = 2 | d₀ = 3 | d₀ = 4 | d₀ = 5+ |
|---|---:|---:|---:|---:|
| H8 − H1 (görev) | +28 | +34 | +64 | +90 |
| H8 − H6 (görev) | +12 | +6 | +22 | +17 |

- Uzaklıkla düzenli artış yalnız H1 karşılaştırmasında görülüyor ve yalnız betimseldir. Bundan uzaklıkla artan
  nedensel bir etki çıkarılmamalı.
- 8. bölümdeki "alternatif optimum dallar tek adım kaybını telafi ediyor" açıklaması sınanmamış bir hipotezdir.

**İlk sıra başarısı, kalan uzaklığa göre.**

- Tabloya yalnız en az bir geçerli optimum adayı olan durumlar girer.
- "Ortak" sütunları, H1 ile H8'in ikisinin de ilk 10'da optimum aday bulduğu satırlardır.
- d = 4+ katmanı yalnız bu tarihsel R0/R1 kontrolü içindir; 18B bu katmanda aday girişi puanlamaz.

| Kapsam | Kalan d | Payda | H1 ilk sıra doğru | H8 ilk sıra doğru | Ortak satır | Ortakta H1 ilk sıra | Ortakta H8 ilk sıra |
|---|---|---:|---:|---:|---:|---:|---:|
| Başlangıç | 2 | 800 | 179 (%22,38) | 267 (%33,38) | 495 | 174 (%35,15) | 257 (%51,92) |
| Başlangıç | 3 | 800 | 440 (%55,00) | 332 (%41,50) | 649 | 437 (%67,33) | 331 (%51,00) |
| Başlangıç | 4+ | 1.600 | 1.474 (%92,12) | 1.353 (%84,56) | 1.560 | 1.468 (%94,10) | 1.352 (%86,67) |
| Optimum önek | 2 | 6.039 | 1.988 (%32,92) | 2.407 (%39,86) | 3.881 | 1.957 (%50,43) | 2.279 (%58,72) |
| Optimum önek | 3 | 6.340 | 3.765 (%59,38) | 2.717 (%42,85) | 4.923 | 3.601 (%73,15) | 2.679 (%54,42) |
| Optimum önek | 4+ | 7.146 | 6.417 (%89,80) | 5.640 (%78,93) | 6.865 | 6.352 (%92,53) | 5.637 (%82,11) |
| Bütün ziyaretler | 2 | 41.078 | 6.623 (%16,12) | 8.930 (%21,74) | 14.080 | 6.272 (%44,55) | 7.125 (%50,60) |
| Bütün ziyaretler | 3 | 125.471 | 24.589 (%19,60) | 16.088 (%12,82) | 50.048 | 21.624 (%43,21) | 14.289 (%28,55) |
| Bütün ziyaretler | 4+ | 91.993 | 34.874 (%37,91) | 21.296 (%23,15) | 55.212 | 32.061 (%58,07) | 20.615 (%37,34) |

- Bütün ziyaretlerdeki payda ve ilk sıra sayıları, 18B promptundaki kontrol değerleriyle birebir aynı. Uyuşmazlık
  yok.
- H6'nın ilk sırası her satırda H1'inkiyle aynı (dönüşümlü seçimde ilk aday N4'ün birincisi).
- H8'in ilk sıra avantajı kalan d = 2'de görülüyor; zayıflığı d ≥ 3'te. Bu örüntü üç kapsamda da ve ortak satırlarda
  da aynı yönde. Yani fark yalnız payda farkından gelmiyor.
