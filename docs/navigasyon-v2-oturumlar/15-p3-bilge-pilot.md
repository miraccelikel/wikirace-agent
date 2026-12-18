# 15 · P3.1 · Yerel MiniLM ve Bilge pilotu, eşleştirilmiş H8 kontrolü · devir raporu

18 Aralık 2026 · Oturum 15:58–16:40 (süre sınırı yok) · Dal `nav/v2`, HEAD `aad34ba`

**Durum: TAMAMLANDI.** Pilotun üç kolu da ölçüldü.

**Sonuç: iki gömme modeli de ön kayıtlı gömme fayda eşiğini geçmedi.**

- **MiniLM:** d = 2'de ΔMRR −0,0009 [−0,027, +0,024].
- **Bilge:** d = 2'de ΔMRR −0,0068 [−0,030, +0,016].
- Öneri (yalnız öneri): 16 atlanır ve gömmesiz H8 ile devam edilir. 17'nin N4+ kararı burada verilmedi.

**Kaynaklar:** Bilge toplam 16,3 dakika GPU kullandı; sınır 60 dakika.

## 1. Başlangıç ve önkoşullar

- Dal `nav/v2`, HEAD `aad34ba`: kullanıcının 14 commit'i. 13 ve 14 commit'li.
- Önceden kalan değişiklikler bu oturuma ait değil: 10 raporu ve kullanıcının iki izlenmeyen dosyası.
- 13 ve 14 yeniden çalıştırılmadı. Kayıtları yalnız okundu.
- Seçim kümesi, seçim oyunları, teyit ve test dosyaları açılmadı.
- Yerel girdiler:
  - MiniLM: Hugging Face önbelleği.
  - Bilge-embedding-1B: `data/raw/models`.
  - Aşama 3 hedef giriş vektörleri: `intro_multilingual.npy`, `intro_bilge.npy`.
- İndirme ve ağ erişimi yok: `HF_HUB_OFFLINE=1`, `local_files_only`.

## 2. 14 raporunun düzeltilmesi

`14-p3-h7-h8.md` içinde yalnız özet, yorum ve devir maddeleri düzeltildi. Her düzeltme "*(15'te düzeltildi, 18 Aralık 2026)*"
notuyla işaretli. İlk sonuçlar, tablolar ve süreler aynı kaldı. 14'ün kodu, ayarları, modelleri ve verileri değişmedi.
Rapora "11. Sonradan düzeltmeler" bölümü eklendi.

1. **SCALE gerekçesi.** Ortalama satır ağırlığı 1 olur; bu, Hessian toplamlarını ve düzenlileştirmeyi makul ölçekte
   tutmaya yardım eder. Yaprak kısıtlarının ağırlıksız eğitimle birebir aynı kaldığı iddiası kaldırıldı.
2. **Bağlam yorumu.** "Bağlam sinyalleri katkı vermiyor" yerine şu yazıldı: gömmesiz yapısal bağlamın H7'ye ek
   sıralama katkısı bu örneklemde gösterilemedi; anlamsal bağlam 14'te sınanmadı.
3. **Model sıralamaları.** İki ortalamada sıralamaların aynı olduğu iddiası kaldırıldı. Kayıtlı sonuçlardan yeniden
   hesaplanan değerler:
   - d = 3 Recall@2'de H7 ve göstergesiz H7'nin sırası değişiyor: görev ortalamasında 0,522 / 0,518, durum
     ortalamasında 0,175 / 0,180. d = 3 Recall@10'da ve d ≥ 4'ün üç ölçütünde de değişim var.
   - d2 + d3 eşit ağırlıklı Recall@10 farkı:

     | Fark | Görev ortalaması | Durum ortalaması |
     |---|---:|---:|
     | H7 − N4 | +0,58 puan | +0,99 puan |
     | H8 − N4 | +0,04 puan | +0,20 puan |

4. **0,581 değeri.** 560 hedefli H8'in yuvarlanmış tarihsel sonucu olarak işaretlendi. 15'te sabit eşik ya da fark
   tabanı olarak kullanılmadı.

## 3. Örneklem doğrulaması ve kayıtlı ayarlar

**Doğrulama:** `check.json`, `7621a773…`; eğitim ve sonuçlardan önce yapıldı.

- `proposal.train_sample_targets` listesi, 560 sıralı eğitim hedefinden `default_rng([20261218, 4]).choice(…, 112,
  replace=False)` ile yeniden çekilen listeyle aynı.
- Üç hedef kümesi (112 / 80 / 160) birbirinden ayrık.
- Kayıtlardan sayılan değerler beklenenle tam aynı:

| Bölüm | Hedef | Görev | Durum | Aday satırı |
|---|---:|---:|---:|---:|
| Küçük eğitim | 112 | 448 | 37.744 | 12.919.048 |
| Erken durdurma | 80 | 320 | 34.021 | 11.497.403 |
| İç doğrulama | 160 | 640 | 48.937 | 15.979.486 |

- **Aday anahtarları:** 120.702 durumun her birinde aday listesi, 13'ün yolundan yeniden hesaplanan geçerli bağlantılarla
  aynı sırada eşleşti (0 uyuşmazlık).
- **Özet karmalar:** her bölüm için hedef, görev, tohum, durum, aday sırası, etiket ve ağırlık karmaları `check.json`'da.
- **Pilot ağırlığı:**
  - SCALE = 12.919.048 / 448 = 28.837,1607. 14'ün tam veri ölçeği kopyalanmadı.
  - Görev toplamlarının SCALE'den en büyük sapması 1,5·10⁻¹⁰; ortalama satır ağırlığı 1,0.

**Kayıtlı ayarlar:** `settings.json`, `2d0f09ad…`, eğitimden ve iç doğrulamadan önce. Kayıtta şunlar var:

- örneklem, beklenen sayılar ve SCALE;
- kolların özellik sırası: 14'ün 19 özelliği + `sentence_sim`, `section_title_sim`;
- 14'ün bağlam kuralları; metin ve gömme kuralları;
- 14'ün LightGBM parametreleri, kategorik sütunları, tohumu ve erken durdurma kuralı;
- etiketler, toplama, ortak bootstrap çekilişi, eşik, eşitlik kuralı ve GPU kuralı.

Kayıttan sonra kodda iki değişiklik oldu; ayarlar değişmedi:

- değerlendirmeye boş bootstrap tekrarına karşı bir koruma eklendi (tetiklenmedi);
- iki satır kısaltıldı.

Kayıt anındaki kod `056d8fdd…`, güncel kod `e58d8ec0…`.

**Gömme kuralları** (eğitimden önce sabit):

- **Metinler:** 3 bölümde ziyaret edilen 4.469 mevcut sayfa (u) için, 10 dizinindeki (u → v) geçişleri kullanıldı.
- **`sentence_sim`:** v'ye düz metin bağlantısı taşıyan cümlelerin hedef girişiyle kosinüs benzerliği. Birden çok
  geçişte en yüksek değer alındı.
- **`section_title_sim`:** v'nin geçtiği bölümlerin başlıkları için aynı hesap. Geçiş türleri: düz metin, şablon,
  tablo, dipnot, altyazı.
- **Eksik metin:** NaN; sıfırla doldurulmadı. Giriş bölümünün başlığı yok, bu yüzden giriş geçişinde başlık sütunu
  eksik. Aday satırı hiçbir durumda silinmedi.
- İki model için aynı kural.
- Kullanılmayanlar: aday sayfanın girişi veya metni, hedefe gelen bağlantılar, gerçek uzaklık, etiket, öğretmen
  eylemi, kimlikler.

## 4. Metinler, gömme ve kaynaklar

| Ölçü | Cümle | Bölüm başlığı |
|---|---:|---:|
| Geçiş (graf kenarı olan) | 280.772 | 382.107 |
| Benzersiz (kenar, metin) çifti | 274.757 | 302.729 |
| Tekrar nedeniyle birleşen | 6.015 | 79.378 |
| Metni olan kenar | 185.342 | 221.722 |
| **Benzersiz metin (bir kez gömüldü)** | **160.117** | **19.001** |

- Graf kenarı olmayan 726 geçiş kullanılmadı.
- 14'teki 186.064 metin tahmini, bağlantısız başlıkları da sayıyordu. Gerçek sayı 179.118.
- **Önbellek:** her benzersiz metin model başına bir kez gömüldü. Anahtar = metnin blake2b karması + model kimliği;
  önbellekte etiket yok. 16.384 metinlik parçalar halinde, float16 saklandı. Benzerlikler float32 hesaplandı.
- **Hedef girişleri yeniden kullanıldı.** Aynı ayarlarla yeniden kodlanan 64 tohumlu girişin saklı vektörlerle
  kosinüs benzerliği: MiniLM en düşük 0,99999988, Bilge en düşük 0,99992. Eşik 0,99 idi. Bu yüzden hedef girişi
  için ek GPU maliyeti olmadı.

| | MiniLM | Bilge |
|---|---|---|
| Model kimliği | `paraphrase-multilingual-MiniLM-L12-v2`, önbellek `model.safetensors` | `Bilge-embedding-1B`, `model.safetensors` `897be564…` |
| Ayar | Bilgi isteği yok, 128 token, ortalama havuzlama, iki kez L2 normalizasyonu, float32, 384 boyut | Her metinde `sts` isteği, 512 token, ortalama havuzlama, iki kez L2 normalizasyonu, bfloat16, 2.048 boyut |
| Küçük ölçüm (2.000 rastgele metin) | 1.967 metin/sn, 723 MB VRAM | 191 metin/sn, 2.947 MB VRAM |
| Ölçüme göre öngörü (tümü / üst sınır) | 1,5 / 1,9 dk | 15,6 / 19,6 dk |
| Gerçek kodlama süresi | 88 sn | 963 sn (16,1 dk) |
| Kesilen girdi | 432 cümle (%0,27), 0 başlık | 4 cümle, 0 başlık |
| Tepe VRAM / süreç RAM | 748 MB / 1.796 MB | 2.947 MB / 3.339 MB |
| Vektör diski | 131 MB | 700 MB |

**GPU bütçesi:**

- Her Bilge işinden önce birikimli kullanım + öngörü × 1,25 ≤ 60 dk koşulu denetlendi.
- Tam kodlamadan önce: kullanılan 0,2 dk + üst öngörü 19,6 dk.
- **Bilge toplam GPU:** 16,3 dk (giriş denetimi + ölçüm + tam kodlama). MiniLM 1,5 dk.

**Olası tam gömmenin ek maliyeti (16, tahmin):** 10'daki bütün metinler 487.750 cümle ve 79.808 başlık. Bunlardan
179.118 metin zaten önbellekte. Kalan yaklaşık 390 bin metin, ölçülen 186 metin/sn ile yaklaşık 35 dakika ek Bilge
süresi demek. Bu bir tahmin.

**Benzerlik sütunları** (iki model için aynı kapsam):

| Bölüm | Aday satırı | Cümle benzerliği var | Başlık benzerliği var |
|---|---:|---:|---:|
| Küçük eğitim | 12.919.048 | %42,8 | %51,7 |
| Durdurma | 11.497.403 | %42,8 | %52,5 |
| İç doğrulama | 15.979.486 | %41,9 | %51,5 |

- Süre: MiniLM 59 sn, Bilge 275 sn.
- **Elle denetim:** 6 rastgele iç doğrulama satırı, 10'un ham dosyalarından ve bağımsız bir CPU MiniLM kodlamasıyla
  yeniden hesaplandı. Değerler 1·10⁻⁴ içinde eşleşti; eksik durumlar da aynı.

## 5. Eğitim (yerel CPU)

Bellek tahmini, 14'teki ölçüme dayanıyordu: satır başına 116 bayt, yani 12,9 M satır için yaklaşık 1,5 GB + durdurma
kümesi. Ölçülen süreç tepesi 2,83 GB oldu.

| Kol | En iyi tur | Koşulan tur | Durdurma log kaybı | Süre | Model |
|---|---:|---:|---:|---:|---|
| H8-112 | 72 | 122 | 0,035435 | 51 sn | `dc25a535…` |
| H8-112 + MiniLM | 77 | 127 | 0,034816 | 58 sn | `13052b4f…` |
| H8-112 + Bilge | 73 | 123 | 0,034575 | 56 sn | `d84c82d7…` |

- Kollarda ortak olanlar: 12.919.048 satır, 18.229 pozitif, 448 görev.
- Etiket ve ağırlık karmaları üç kolda aynı: `5a7f2e4c…` / `5c243857…`.
- Parametreler 14'ün kayıtlı ayarları.
- İç doğrulama eğitimde ve tur seçiminde kullanılmadı.
- **Özellik kazançları:** `sentence_sim` MiniLM'de 413 bin, Bilge'de 199 bin; `section_title_sim` 193 bin ve 226 bin.
  `t_to_v_intro` gömmeli kollarda 1,14 milyondan yaklaşık 0,13 milyona düştü; benzerlikler bu sinyalle kısmen
  örtüşüyor.

## 6. İç doğrulama ve karar

160 hedef, 640 görev, 48.937 durum. Doğru aday `1[d(v,t) = d(s,t) − 1]`; eğitim etiketinden ayrı uygulandı.

- **Toplama:** katman içinde görev eşit, görev içinde durum eşit. Durum ortalaması `inner_validation.json`'da.
- **Bootstrap:** 160 hedef, bütün görevleriyle birlikte yeniden örneklendi. 2.000 tekrar, tohum 0. Aynı çekiliş
  bütün kollarda ve katmanlarda kullanıldı.
- **Doğrulama:** N4 ve H8-560 satırları 14'teki değerlerle aynı çıktı.

**d = 2** (6.564 durum, 623 görev, 160 hedef; optimum adaysız durum yok):

| Kol | MRR | Recall@2 | Recall@10 |
|---|---:|---:|---:|
| N4 (referans) | 0,519 | 0,511 | 0,714 |
| H8-560 (tarihsel, 14) | 0,581 | 0,582 | 0,751 |
| **H8-112 (kontrol)** | **0,558** | **0,558** | **0,742** |
| H8-112 + MiniLM | 0,557 | 0,574 | 0,731 |
| H8-112 + Bilge | 0,551 | 0,544 | 0,739 |

**Ön kayıt §7 gömme fayda eşiği**, d = 2'de, yuvarlanmamış değerlerle; köşeli parantez içinde %95 aralık:

| Ölçüt | Koşul | MiniLM − H8-112 | Geçti mi | Bilge − H8-112 | Geçti mi |
|---|---|---|:-:|---|:-:|
| ΔMRR | ≥ +0,020 | −0,0009 | hayır | −0,0068 | hayır |
| ΔMRR aralığının alt sınırı | > 0 | −0,0269 [üst +0,0242] | hayır | −0,0297 [üst +0,0162] | hayır |
| ΔRecall@10 aralığının alt sınırı | ≥ −0,010 | −0,0324 (Δ −0,0104) | hayır | −0,0233 (Δ −0,0027) | hayır |
| **Sonuç** | | | **geçmedi** | | **geçmedi** |

- Bilge − MiniLM, d = 2 ΔMRR: −0,0059 [−0,031, +0,019].
- d = 2 Recall@2'de MiniLM +1,6 puan [−1,7, +5,0], Bilge −1,4 puan [−4,5, +1,9]. İkisi de anlamlı değil.

**Diğer katmanlar** (görev ağırlıklı fark, gömmeli kol − H8-112):

| Katman | MiniLM ΔMRR | Bilge ΔMRR | MiniLM ΔR@10 | Bilge ΔR@10 |
|---|---|---|---|---|
| d = 3 (22.179 durum; 1.388 optimum adaysız) | +0,013 [−0,006, +0,033] | +0,012 [−0,010, +0,033] | −0,9 [−2,1, +0,2] | +0,3 [−0,8, +1,5] |
| d ≥ 4 (20.194; 590) | −0,014 [−0,029, +0,002] | +0,001 [−0,012, +0,015] | −0,6 [−1,4, +0,1] | −0,0 [−0,9, +0,8] |
| Tümü (48.937; 1.978) | −0,004 [−0,017, +0,009] | −0,000 [−0,014, +0,013] | −1,0 [−2,2, +0,0] | +0,3 [−1,0, +1,4] |

**Örneklem büyüklüğünün etkisi (betimsel):** H8-112, H8-560'ın gerisinde. d = 2 ΔMRR −0,022 [−0,047, +0,000];
tüm durumlarda −0,021 [−0,035, −0,007]. 112 hedeflik eğitim daha zayıf bir kontrol veriyor. Gömme kolları da aynı
112 hedefle eğitildiği için karşılaştırma eşleşik kalıyor.

**İşlem maliyeti:** tek iş parçacığında model tahmini durum başına H8-112 0,84 ms, MiniLM kolu 0,98 ms, Bilge kolu
0,88 ms. Benzerlik sütunlarının üretimi bunun dışında; 15.979.486 iç doğrulama satırında MiniLM yaklaşık 22 sn,
Bilge yaklaşık 107 sn.

**Öneri (yalnız öneri):** iki model de ölçüldü ve geçemedi. Ön kayıt §7'ye göre 16 (tam gömme) atlanır ve gömmesiz
H8 ile devam edilir. 17'nin N4+ kararı burada verilmedi. Bu sonuçlar oyun başarısı, SPL veya optimum rota artışı
olarak okunmamalı.

## 7. Dosyalar, çıktılar, komutlar ve testler

**Bu oturumun dosyaları:**

- `src/nav_embed_pilot.py` (yeni)
- `tests/test_nav_embed_pilot.py` (yeni, 10 test)
- `docs/navigasyon-v2-oturumlar/15-p3-bilge-pilot.md` (yeni)
- `docs/navigasyon-v2-oturumlar/14-p3-h7-h8.md`: yalnız 2. bölümdeki düzeltmeler ve eklenen 11. bölüm.

**Önceden kalan, bu oturuma ait olmayanlar:** `10-p2-metin-dizini.md` değişikliği, `docs/literatur-incelemesi.md`,
`docs/yapilanlar-ve-kod-rehberi.pdf`.

**Yerel çıktılar:** `data/interim/trwiki/20261001/nav/v2_local/15/`, 1,6 GB.

| Dosya | İçerik | SHA-256 |
|---|---|---|
| `check.json` | Girdi karmaları, örneklem, sayılar, ayrıklık, anahtar eşleşmesi, özet karmalar | `7621a773…` |
| `settings.json` | Sonuçlardan önce kayıtlı ayarlar | `2d0f09ad…` |
| `texts.json`, `texts/sentences.npz`, `texts/titles.npz` | Benzersiz metinler, kenar → metin eşlemesi | `e7282f8c…`, `2785274b…`, `0b3112f6…` |
| `embed_minilm.json`, `embed_bilge.json`, `emb/{model}/*.npy` | Model kimliği, giriş denetimi, ölçüm, parça karmaları, kesilme, VRAM | `3a021d0b…`, `35dfbf84…` |
| `gpu_ledger.json` | Her GPU işinin süresi | `75e0713d…` |
| `features/{part}/*_{model}.npy`, `*_rows.npy`, `features_{model}.json` | Benzerlik sütunları, pilot satır dizinleri, kapsam | `fce89b44…`, `62285772…` |
| `training.json`, `models/*.txt` | Üç kol | `b940db70…` |
| `inner_validation.json` | Bütün katmanlar, eşleştirilmiş farklar, eşik ve öneri | `ee7c7443…` |
| `*_log.txt` | Gömme, eğitim ve değerlendirme günlükleri | — |

**Komutlar:**

```
cd src
..\.venv\Scripts\python.exe -m nav_embed_pilot check
..\.venv\Scripts\python.exe -m nav_embed_pilot register
..\.venv\Scripts\python.exe -m nav_embed_pilot texts
..\.venv\Scripts\python.exe -m nav_embed_pilot embed --model minilm --timing 2000
..\.venv\Scripts\python.exe -m nav_embed_pilot embed --model minilm
..\.venv\Scripts\python.exe -m nav_embed_pilot embed --model bilge --timing 2000
..\.venv\Scripts\python.exe -m nav_embed_pilot embed --model bilge
..\.venv\Scripts\python.exe -m nav_embed_pilot features --model minilm
..\.venv\Scripts\python.exe -m nav_embed_pilot features --model bilge
..\.venv\Scripts\python.exe -m nav_embed_pilot train --arms h8_112 h8_112_minilm h8_112_bilge
..\.venv\Scripts\python.exe -m nav_embed_pilot evaluate
cd ..
.venv\Scripts\python.exe -m pytest -q tests/test_nav_embed_pilot.py tests/test_nav_h7_h8.py
.venv\Scripts\python.exe -m ruff check src/nav_embed_pilot.py tests/test_nav_embed_pilot.py
```

**20 test geçti** (10 yeni). Ruff temiz. Geniş test komutu çalıştırılmadı.

Yeni testlerin kapsadığı durumlar:

- örneklem çekilişi ve ayrıklık;
- kolların ortak 19 özelliği ve yasaklı alanların olmaması;
- SCALE;
- en yüksek benzerlik birleştirmesi ve eksik metinde NaN, satır silinmeden;
- kenar yönü (u → v);
- eğitim ve değerlendirme etiketlerinin farkı;
- ortak bootstrap çekilişi;
- eşik sınırları;
- öneri kuralı;
- pilot satır seçiminin bütün durumları sırasıyla koruması.

## 8. Commit önerisi (yalnız öneri)

```
Local MiniLM and Bilge pilot against a paired embedding-free H8 control (P3.1, session 15)
```

Önerilen dosyalar:

- `src/nav_embed_pilot.py`
- `tests/test_nav_embed_pilot.py`
- `docs/navigasyon-v2-oturumlar/15-p3-bilge-pilot.md`
- `docs/navigasyon-v2-oturumlar/14-p3-h7-h8.md` (yalnız 15'in düzeltmeleri)

10 raporundaki önceden kalan değişiklik bu oturuma ait değil. Veri, vektör ve model önerilmiyor.

## 9. Codex incelemesi ve kullanıcı kararı

İncelenecek: bu rapor, `src/nav_embed_pilot.py`, 15'in `settings.json` ve `check.json` dosyaları.

**En önemli bulgu:**

- İki gömme kolunun d = 2 ΔMRR değeri sıfıra yakın ve hafif negatif: MiniLM −0,001, Bilge −0,007.
- Aralıklar ±0,025 genişliğinde.
- Eşik +0,02 olduğu için iki model de üç koşulun hiçbirini sağlamıyor.

Codex şunlara bakmalı:

- `edge_max` birleştirmesi ve `section_title_sim` kapsamı: başlık, bağlantının bulunduğu en alt bölümün başlığı;
  giriş geçişinde başlık eksik;
- ortak bootstrap çekilişi;
- pilot satır seçiminin 14'ün satır sırasını koruması.

**Kullanıcı kararı:** 16 atlansın mı? Önerim, ön kayda uygun olarak 16'yı atlayıp gömmesiz H8 ile 17'ye geçmek.

**15 burada bitti.** 16 için ayrı onay ve prompt gerekir. 16 atlanacaksa da 17'ye kullanıcı promptu olmadan
geçilmez.

## İnceleme eki (17 oturumu, 18 Aralık 2026)

Bu ek, Codex'in 15'ten sonra yaptığı kontrolleri ve 17'de yerel kayıtlardan yapılan sayımları ayırır. Yukarıdaki
metin, tablolar ve süreler değişmedi. Ek için gömme, oyun veya model çıkarımı çalıştırılmadı.

**1. Başlık puanının kapsamı.**

- Başlık puanı, bağlantının geçtiği başlıklı bölümler üzerinden hesaplanır. Başlıksız girişteki bir geçiş tek
  başına başlık puanı üretmez.
- Aynı u → v bağlantısı başka bir başlıklı bölümde de geçiyorsa puanını oradan alabilir.
- Codex fiziksel giriş bölümünü (bölüm 0) denetledi; 17'deki sayım aynı sonucu verdi:

  | Ölçü | Sayı |
  |---|---:|
  | Başlıksız giriş **geçişi** | 92.532 |
  | Bu geçişlerin **benzersiz kenarı** | 68.790 |
  | Başka bir bölümden başlık alabilen kenar | 30.734 |
  | Hiç başlığı olmayan kenar | 38.056 |

- Ayrı durum: giriş metni boşken ilk başlıklı bölüm giriş olarak kullanılabiliyor. Pilotun 4.469 sayfasının 14'ünde
  giriş bölümü 0 değil.

**2. Metin sayıları.**

- 160.117 cümle ve 19.001 başlık, her biri kendi havuzunda tekilleştirildi.
- 179.118, iki havuzun toplam kayıt sayısıdır; havuzlar arası tekilleştirilmiş sayı değildir.
- 639 metin iki havuzda da bulunuyor. Havuzlar arasında benzersiz metin sayısı 178.479.

**3. Bootstrap.**

- Ortak çekiliş bütün kolları ve katmanları kapsıyor.
- Boş çekiliş uyarısı yalnız sentetik birim testinde oluştu.
- Gerçek iç doğrulamada her katmanda (d = 2, 3, 4+) 160 hedefin hepsi temsil ediliyor; kayıtlı `targets` alanları
  bunu gösteriyor. Koruma hiç tetiklenmedi.

d = 2 aralıkları, alt ve üst uçlarıyla:

| Fark | ΔMRR [%95] | ΔRecall@10 [%95] |
|---|---|---|
| MiniLM − H8-112 | −0,0009 [−0,0269, +0,0242] | −0,0104 [−0,0324, +0,0078] |
| Bilge − H8-112 | −0,0068 [−0,0297, +0,0162] | −0,0027 [−0,0233, +0,0145] |

**4. Yorum.**

- Bu eşleştirilmiş pilotta ek bağlam gömmeleri ön kayıtlı faydayı göstermedi.
- İki modelin zararlı veya eşdeğer olduğu ileri sürülmez.
- MiniLM'in ΔMRR aralığı +0,020'yi içeriyor; Bilge'ninki bu değerin altında kalıyor. Bu gözlem kullanıcı kararını
  değiştirmez.
- **16, kullanıcı kararıyla atlandı.**
