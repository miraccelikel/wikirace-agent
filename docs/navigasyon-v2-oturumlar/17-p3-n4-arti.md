# 17 · P3.1 · H7 ve H8 sürümlerinin sabitlenmesi ve N4+ kurulum kararı · devir raporu

18 Aralık 2026 · Oturum 16:56–17:04 · Dal `nav/v2`, HEAD `c9dba31` · Yalnız CPU

**Oturum durumu: TAMAMLANDI.**

**N4+ kurulum kararı: KOŞUL SAĞLANMADI.**

- H7: Δ = +0,58 puan [−1,39, +2,52].
- H8: Δ = +0,04 puan [−2,13, +2,12].
- İki model de +2,0 puan ve "alt sınır > 0" koşullarının ikisini de sağlamadı.
- N4+ eğitilmedi.

**Sabitlenen sürümler:** H7 ve gömmesiz H8, 14'ün 560 hedefle eğitilmiş modelleri. İkisi de kendi adlarıyla 18A'nın
R1 karşılaştırmasına hazır.

**16, kullanıcı kararıyla atlandı.** 16 çalıştırılmadı, aranmadı ve 16 için tamamlanma kaydı oluşturulmadı.

## 1. Başlangıç

- Dal `nav/v2`, HEAD `c9dba31`: kullanıcının 15 commit'i.
- Önceden kalan değişiklikler bu oturuma ait değil: `10-p2-metin-dizini.md` ve kullanıcının iki izlenmeyen dosyası.
- **Okunanlar:**
  - ön kayıt §6–8 ve §10;
  - çalışma planı P3.1;
  - 12, 14 ve 15 raporları;
  - `v2_local/13`, `14` ve `15` altındaki ilgili kayıtlar.
- **Açılmayanlar:** seçim kümesi, seçim oyunları, ham seçim sonuçları, teyit ve test dosyaları.
  `load_development_set("selection")` çağrılmadı.
- GPU, gömme ve eğitim yok. 14'ün modelleriyle iç doğrulama satırları üzerinde yalnız CPU'da puan hesaplandı (bağımsız
  denetim, 4. bölüm).

## 2. Girdi doğrulaması

`verify.json` (`ed33bb2f…`) şunları denetledi; hepsi geçti:

| Denetim | Sonuç |
|---|---|
| 14 `settings.json`, koddaki ayarlarla | aynı |
| `h7_no_tv`, `h7`, `h8` SHA-256, `training.json` ile | aynı (`4d19592e…`, `83a441c2…`, `8d32225d…`) |
| Model dosyalarındaki özellik sırası, ayarlarla | aynı; H7 11 özellik, H8 19 özellik |
| Kategorik sütunlar | H8'de `first_kind` ve `first_section_type` (sütun 14, 15); H7'de yok; ayarlarla aynı |
| N4 `rankers_v1/C_lambdarank.txt` | `f02cecbb…`; `nav_ppo_confirm.N4_MODEL` ve ön kayıttaki değerle aynı; 10 özellik, H7'nin ilk 10 sütunuyla aynı sırada |
| 14 `features.json` | tamam; denetimler 0 / 0 / 0; ayar karması tutuyor |
| 14 `edges.json` | `edge_context.npy` karmasıyla aynı |
| 15 kayıtları (`settings`, `check`, `training`, `inner_validation`) | `check.ok`; üç kolda etiket ve ağırlık karması aynı; her katmanda 160 hedef |

**15'in eşleştirilmiş eşiği.** 15 yeniden çalıştırılmadı. Kayıtlardan yeniden okunan değerler, yuvarlanmadan, d = 2'de
ve taban H8-112:

| Kol | ΔMRR (≥ 0,020) | ΔMRR %95 (alt > 0) | ΔRecall@10 | ΔRecall@10 %95 (alt ≥ −0,010) | Sonuç |
|---|---|---|---|---|---|
| MiniLM | −0,000899923 | [−0,026919785, +0,024194547] | −0,010400487 | [−0,032408410, +0,007801336] | geçmedi (üç koşul da) |
| Bilge | −0,006833586 | [−0,029738084, +0,016195495] | −0,002689776 | [−0,023307351, +0,014492702] | geçmedi (üç koşul da) |

- Kayıttaki geçme sonuçları da aynı.
- 15'in kontrol ve gömmeli modelleri yalnız pilot içindi. 17 ve sonrası için 14'ün 560 hedefli modelleri geçerli.

## 3. 15 raporuna eklenen inceleme eki

15 raporunun sonuna tek bir tarihli ek kondu: "İnceleme eki (17 oturumu, 18 Aralık 2026)". Mevcut metin, tablolar ve
süreler değişmedi. Ek, Codex'in kontrollerini ayrı tutuyor. Ek için gömme, oyun veya çıkarım yapılmadı; aşağıdaki
sayılar 10 ve 15 kayıtlarından yalnız sayıldı.

1. **Başlık puanı.**
   - Başlık puanı yalnız başlıklı bölümlerdeki geçişlerden gelir.
   - Bölüm 0'da 92.532 başlıksız geçiş var. Bunlar 68.790 benzersiz kenara düşüyor: 30.734'ü başka bir bölümden
     başlık alabiliyor, 38.056'sının başlığı yok.
   - Pilotun 4.469 sayfasının 14'ünde giriş bölümü 0 değil.
2. **Metin sayıları.** 179.118, iki havuzun toplam kaydı. 639 metin iki havuzda da var. Havuzlar arasında benzersiz
   metin sayısı 178.479.
3. **Bootstrap.**
   - Ortak çekiliş bütün kolları ve katmanları kapsıyor.
   - Boş çekiliş yalnız sentetik testte oluştu.
   - Gerçek veride her katmanda 160 hedef var.
   - d = 2 aralıkları alt ve üst uçlarıyla verildi.
4. **Yorum.** Ek gömmeler ön kayıtlı faydayı göstermedi. Zarar veya eşdeğerlik iddiası yok. MiniLM'in ΔMRR aralığı
   +0,020'yi içeriyor; Bilge'ninki bu değerin altında kalıyor. 16, kullanıcı kararıyla atlandı.

## 4. N4+ kurulum kararı

**Kaynak:** `14/inner_validation.json` (`7007d6d0…`). 160 hedef, 640 görev, 48.937 durum.

| Katman | Görev | Durum | Optimum adaysız durum |
|---|---:|---:|---:|
| d = 2 | 623 | 6.564 | 0 |
| d = 3 | 544 | 22.179 | 1.388 |

**Ölçüt:**

- Doğru aday, mevcut uzaklığı bir azaltan geçerli bağlantı. İlk 10'da en az bir doğru aday varsa durum puanı 1.
- Optimum adayı olmayan durumlar da paydaya girer ve 0 sayılır.
- Bu ölçüt, H7/H8'in eğitim etiketinden (`1[d(v,t) = 1]`) ayrı.
- **Toplama:** görev içinde üç tohumun durumları birlikte ortalandı; sonra katmandaki görevler eşit ağırlıklı.

**Katman değerleri** (görev ağırlıklı `recall_at_10`, yuvarlanmamış):

| | R@10 d = 2 | N4 d = 2 | Fark d = 2 | R@10 d = 3 | N4 d = 3 | Fark d = 3 |
|---|---:|---:|---:|---:|---:|---:|
| H7 | 0,7533352634 | 0,7138023052 | +0,0395329581 | 0,7284740841 | 0,7564047024 | −0,0279306183 |
| H8 | 0,7510715856 | 0,7138023052 | +0,0372692804 | 0,7199732818 | 0,7564047024 | −0,0364314206 |

**Karar kuralı:** Δ(M) = 0,5 × [(fark d = 2) + (fark d = 3)]. Koşul: Δ ≥ 0,020 ve kayıtlı birleşik %95 aralığın alt
ucu > 0, ikisi aynı modelde.

| Model | Δ (katmanlardan) | Δ (dosyadaki birleşik fark) | Kayıtlı %95 aralık | Δ ≥ 0,020 | Alt > 0 | Sonuç |
|---|---:|---:|---|:-:|:-:|:-:|
| H7 | +0,0058011699 | +0,0058011699 | [−0,0138835290, +0,0251765634] | hayır | hayır | geçmedi |
| H8 | +0,0004189299 | +0,0004189299 | [−0,0213350158, +0,0211932378] | hayır | hayır | geçmedi |

- Katmanlardan hesaplanan Δ ile dosyadaki birleşik fark 1·10⁻¹² içinde aynı.
- Aralıklar dosyanın birleşik `recall_at_10.ci95` alanından alındı. Katman aralıklarından aralık üretilmedi.
- MRR, Recall@2, yalnız d = 2 kazancı ve 18A'nın +64 görev kuralı kararda kullanılmadı.

**Duyarlılık** (karar değil): durum ortalamasıyla Δ, H7 için +0,99 puan, H8 için +0,20 puan. İkisi de 2 puanın
altında.

**Bootstrap denetimi.** Kayıtlı aralık ile bağımsız hesaplama burada ayrı veriliyor.

- **Kod denetimi.** 14'ün `stage_evaluate` fonksiyonu iki katman için `bootstrap_targets` işlevini ayrı çağırıyor.
  Her çağrı katmandaki hedeflerin sıralı listesini ve her tekrarda `default_rng(0).integers(0, n, n)` çekilişini
  kullanıyor. Bu yüzden iki katmandaki hedef listesi aynıysa çekilişler de aynı.
- **Kayıtlarla denetim.** d = 2 ve d = 3'te 160 hedefin hepsi var; sıralı hedef listesi aynı. Çekiliş ortak.
- **Bağımsız yeniden hesaplama.** 14'ün kodundan ayrı yazılmış bir yol kullanıldı. Dondurulmuş H7 ve H8 iç doğrulama
  satırlarını CPU'da yeniden puanladı. Ardından kararlı ilk 10, görev ortalaması ve 160 hedefin ortak çekilişi (2.000
  tekrar, tohum 0) hesaplandı.

| Model | Bağımsız Δ | Bağımsız %95 aralık | Kayıtla fark |
|---|---:|---|---|
| H7 | +0,0058011699 | [−0,0138835290, +0,0251765634] | < 1·10⁻¹² |
| H8 | +0,0004189299 | [−0,0213350158, +0,0211932378] | < 1·10⁻¹² |

**Sonuç: N4+ kurulum koşulu sağlanmadı.** Şunlar yapılmadı: N4+ eğitimi, eğitim verisi hazırlama, LambdaRank
denemesi, eşik gevşetme ve alternatif model araması. `models.json` içinde N4+ model yolu boş.

## 5. Sabitlenen modeller

`models.json` (`c8a7ad33…`):

| Rol | Bilgi rejimi | Dosya | SHA-256 | Girdiler | Çıktı |
|---|---|---|---|---|---|
| N4 | R0 referansı | `nav/rankers_v1/C_lambdarank.txt` | `f02cecbb…` | 10 başlık/sayfa özelliği | LambdaRank sıralama puanı |
| H7 | R1 | `nav/v2_local/14/models/h7.txt` | `83a441c2…` | N4'ün 10 özelliği + `t_to_v_intro` (yalnız t → v) | Adayın hedefe doğrudan bağlı olma olasılığı |
| H8 | R1 | `nav/v2_local/14/models/h8.txt` | `8d32225d…` | H7 + 14'ün 8 yapısal bağlam özelliği (toplam 19; 2 kategorik) | Aynı |
| N4+ | — | boş | — | — | Kurulmadı |

**Kapsam dışı bırakılanlar:**

- `h7_no_tv`: yalnız 14'ün katkı kontrolü.
- H8-112, MiniLM ve Bilge kolları: yalnız 15 pilotu.
- 12'deki H6'nın R0 havuzu rolü ayrı.

**Kurallar:**

- Her adımda bütün geçerli adaylar puanlanır.
- Sıralama puana göre azalan; eşitlikte grafın bağlantı sırası korunur. İlk 10 alınır.
- Gerçek uzaklığa göre uzman değiştirme veya "iki tık kala" anahtarı yok.
- Bağlam birleştirme, tekrarlar, eksik değerler (NaN, aday silinmez), kategorik sütunlar ve t → v yönü 14'teki gibi.
- Girdilerde aday sayfa metni, v → t, BFS uzaklığı, etiket, öğretmen eylemi ve görev kimliği yok.
- H7/H8 çıktısı kalan tık tahmini olarak yorumlanmaz.

## 6. 18A için bekleyen işler (yalnız liste)

- Seçim kümesinde R0 (N4, H1–H6) ve R1 (H7, H8) havuz karşılaştırması. H7 ve H8 kendi adlarıyla raporlanır.
- **N4+ kurulmadığı için yalnız N4+'ya özgü olanlar uygulanmaz:** iki önerili tam rota erişilebilirliği geçiş sınaması
  (+2 puan, +64 görev) ve açgözlü N4+ oyunları.
- H7 ve H8'in R1 karşılaştırması planda kalıyor.
- 18A ancak kullanıcı değerlendirmesi, açık onayı ve 18A promptuyla başlar.

## 7. Dosyalar, çıktılar, komutlar ve testler

**Bu oturumun dosyaları:**

- `src/nav_n4_plus_decision.py` (yeni, `bf09e8ae…`)
- `tests/test_nav_n4_plus_decision.py` (yeni, 6 test)
- `docs/navigasyon-v2-oturumlar/17-p3-n4-arti.md` (yeni)
- `docs/navigasyon-v2-oturumlar/15-p3-bilge-pilot.md`: yalnız sondaki inceleme eki.

**Önceden kalan, bu oturuma ait olmayanlar:** `10-p2-metin-dizini.md` değişikliği, `docs/literatur-incelemesi.md`,
`docs/yapilanlar-ve-kod-rehberi.pdf`.

**Yerel çıktılar** (`data/interim/trwiki/20261001/nav/v2_local/17/`):

| Dosya | İçerik | SHA-256 |
|---|---|---|
| `verify.json` | 14, 15 ve N4 kimlikleri; 15 eşiğinin yeniden okunması | `ed33bb2f…` |
| `decision.json` | 16'nın atlanması; kaynak ve paydalar; katman değerleri; birleşik farklar ve aralıklar; iki koşulun ayrı sonuçları; bootstrap denetimi; N4+ durumu | `9f76d395…` |
| `models.json` | Sabitlenen modeller, yollar, karmalar, özellik sırası ve türleri, rejimler, kurallar | `c8a7ad33…` |
| `decide_log.txt` | Konsol çıktısı | — |

**Kaynaklar:**

- `decide` 112 sn sürdü; bunun çoğu iç doğrulamanın bağımsız yeniden puanlanması.
- GPU kullanılmadı.

**Sapma:** `verify.json` ilk yazımında 15'in eşik alanları, aynı adlı sayısal alanların üzerine yazıyordu. Alan adları
ayrıldı (`*_ok`) ve `decide` yeniden çalıştırıldı. Karar etkilenmedi; kayıtlı dosyalar ikinci çalıştırmanın çıktısı.

**Komutlar:**

```
cd src
..\.venv\Scripts\python.exe -m nav_n4_plus_decision decide   # verify'ı da çalıştırır
cd ..
.venv\Scripts\python.exe -m pytest -q tests/test_nav_n4_plus_decision.py tests/test_nav_h7_h8.py tests/test_nav_embed_pilot.py
.venv\Scripts\python.exe -m ruff check src/nav_n4_plus_decision.py tests/test_nav_n4_plus_decision.py
```

**26 test geçti** (6 yeni). Ruff temiz. Geniş test komutu çalıştırılmadı.

Yeni testlerin kapsadığı durumlar:

- Δ = 0,020'nin kabul edilmesi; 0,0199999999 ve 0,01995'in reddedilmesi (yuvarlama yok);
- alt sınır = 0'ın geçmemesi;
- iki koşulun aynı modelde aranması (modeller arası birleştirme yok);
- katmanların eşit ağırlığı;
- kararlı eşitlikle ilk 10 ve optimum adaysız durumun 0 sayılması;
- model dosyasından özellik ve kategorik sütun okuma.

## 8. Commit önerisi (yalnız öneri)

```
Freeze H7 and embedding-free H8 and record the N4+ setup decision (P3.1, session 17)
```

Önerilen dosyalar:

- `src/nav_n4_plus_decision.py`
- `tests/test_nav_n4_plus_decision.py`
- `docs/navigasyon-v2-oturumlar/17-p3-n4-arti.md`
- `docs/navigasyon-v2-oturumlar/15-p3-bilge-pilot.md` (yalnız inceleme eki)

Veri ve model önerilmiyor.

## 9. Codex incelemesi ve kullanıcı kararı

İncelenecek: bu rapor, `src/nav_n4_plus_decision.py`, 17'nin `decision.json` ve `models.json` dosyaları.

**En önemli bulgu:**

- N4+ kurulum koşulu sağlanmadı.
- H7'nin d = 2'deki kazancı (+3,95 puan), d = 3'teki kaybıyla (−2,79 puan) büyük ölçüde dengeleniyor. Birleşik Δ
  +0,58 puan, alt sınırı −1,39.
- Kayıtlı aralık bağımsız yeniden hesaplamayla 1·10⁻¹² içinde aynı. İki katmanın bootstrap çekilişi ortak.

**Kullanıcı kararı:** 18A'ya geçiş. N4+ olmadığından 18A'da yalnız R0/R1 havuz karşılaştırması (H7, H8) yapılır.

**17 burada bitti.** 18A, kullanıcı değerlendirmesi, açık onayı ve 18A promptu olmadan başlamaz. Seçim kümesi
açılmadı.
