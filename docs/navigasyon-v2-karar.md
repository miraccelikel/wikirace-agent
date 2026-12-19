# İkinci nesil navigasyon çalışması · Karar raporu (P5)

19 Aralık 2026 · Oturum 21 · Dal `nav/v2`, HEAD `d3c8b33`

[Çalışma planı](navigasyon-v2-calisma-plani.md) · [Ön kayıt](navigasyon-v2-onkayit.md) ·
[Oturum raporları](navigasyon-v2-oturumlar/) · [21 devir raporu](navigasyon-v2-oturumlar/21-p5-karar.md)

## Karar

**Yeni v2 PPO eğitimi önerilmiyor.**

- **Gerekçe.**
  - Ön kayıttaki N4+ kurulum eşiği sağlanmadı (17): d = 2 ve 3'te ilk 10 kapsamı farkı H7 için +0,58 puan
    [−1,39, +2,52], H8 için +0,04 puan [−2,13, +2,12]. Eşik +2 puan ve alt sınır > 0.
  - N4+ kurulmadığı için güçlü sıralayıcı satırı yok. Bu yüzden I = G(N4+) − G(N4) ölçülemez.
  - Planın kuralı açık: "N4+ üretilemezse veya koşulu sağlamazsa v2 PPO eğitimi önerilmez."
- **Dört ajan sonucu da yeni bir PPO gerektirmiyor.**
  - Aynı iki öneride denetimli seçici B, PPO-Full v1 (D) ile SPL'de ayırt edilemiyor: D − B +0,0014
    [−0,0061, +0,0088].
  - D'nin üstünlüğü yalnız başarıda: +1,94 puan [+1,01, +2,92]. Bu da uzun, optimumdan sapmış galibiyetlerden
    geliyor.
  - Derinliği 3 olan taklit ağacı C, D'yi yakından izliyor: SPL +0,0019 [−0,0010, +0,0048].
- **Kullanıcı kararları.** 16 (tam gömme) ve 20D (CMA-ES) kullanıcı kararıyla atlandı. 20C'deki DAgger seçicisi G
  ek kanıt olarak kayda girdi.

**Planın karar dallarından geçerli olanlar:**

1. **B, D'ye SPL'de yakın.** B güçlü referans olarak korunur. Yeni PPO'nun çözmesi beklenen ek sorun somut değil.
2. **C, D'nin performansını koruyor.** Uygulamada küçük model değerlendirilebilir. Ancak C, PPO'yu taklit ederek
   öğrendi; PPO'suz bir yöntem değil.
3. **Aday kaynağı baskın sorun.**
   - İlk optimum kayıplarının yaklaşık %80–83'ünde iki önerinin hiçbiri doğru değil.
   - Erişilebilirliği en çok yükselten kaynaklar H8 (R1, yeni bilgi gerektiriyor) ve H6 (R0).
   - Ancak tek adım kapsamı d = 3'e taşınmıyor. Ücretsiz R0 özellikleriyle eğitilen tek aday puanlayıcı da ek
     adayları isabete çeviremiyor (20B).

**Önerilen tek sonraki karar** (yalnız öneri, kullanıcı verir).

- İkinci nesil "sıralayıcı güçlenince RL katkısı" hattı bu verilerle kapatılsın.
- v1 PPO-Full, uygulama referansı olarak dondurulmuş kalsın.
- Aday üretimi ancak ayrı, yeni bir plan ve ön kayıtla ele alınsın (R1'de H8 tabanlı öneri). Bu bir RL deneyi
  değil.
- Kararın kendisi hesaplama gerektirmez. Uygulama yolu seçilirse belge ve paketleme için tahminen 30–60 dk.
- Seçim kümesindeki bütün sonuçlar keşifsel. Bağımsız üstünlük ya da eşdeğerlik iddiası kurulmuyor.

## 1. Bütünlük denetimi (yalnız rapor ve geliştirme kayıtları)

| Aşama | Durum | Ana çıktı | Kaynak |
|---|---|---|---|
| 09 · P1 | TAMAMLANDI | v1 kimlikleri, ön kayıt; eşikler 18 Aralık'ta onaylandı | [09](navigasyon-v2-oturumlar/09-p1-v1-kapanis.md) |
| 10 · P2 | TAMAMLANDI | 29.178 maddelik metin ve bağlantı dizini | [10](navigasyon-v2-oturumlar/10-p2-metin-dizini.md) |
| 11 · P2 | TAMAMLANDI | Son yaklaşma hata tanısı | [11](navigasyon-v2-oturumlar/11-p2-son-yaklasma.md) |
| 12 · P3 | TAMAMLANDI | R0 havuzları; en iyi H6 | [12](navigasyon-v2-oturumlar/12-p3-r0-havuzlari.md) |
| 13 · P3 | TAMAMLANDI | Eğitim örneklemi; 9.600 PPO oyunu, 277.201 durum | [13](navigasyon-v2-oturumlar/13-p3-egitim-durumlari.md) |
| 14 · P3.1 | TAMAMLANDI | H7, gömmesiz H8 | [14](navigasyon-v2-oturumlar/14-p3-h7-h8.md) |
| 15 · P3.1 | TAMAMLANDI | Gömme eşiği geçilmedi | [15](navigasyon-v2-oturumlar/15-p3-bilge-pilot.md) |
| 16 | **ATLANDI** (kullanıcı) | — | 17 raporu |
| 17 · P3.1 | TAMAMLANDI; **N4+ KOŞUL SAĞLANMADI** | H7 / H8 donduruldu | [17](navigasyon-v2-oturumlar/17-p3-n4-arti.md) |
| 18A · P3 | TAMAMLANDI | R1 havuzları; en iyi H8 | [18A](navigasyon-v2-oturumlar/18A-p3-r1-olcum.md) |
| 18B · P3.2 | TAMAMLANDI | AS6 tanısı | [18B](navigasyon-v2-oturumlar/18B-p3-as6.md) |
| 19 · P4.1 | TAMAMLANDI | B, B′, C0–C2 eğitildi | [19](navigasyon-v2-oturumlar/19-p4-seciciler.md) |
| 20A · P4.1 | TAMAMLANDI | 16.000 seçim oyunu, dört ajan | [20A](navigasyon-v2-oturumlar/20A-p4-dort-ajan.md) |
| 20B · P4.2 | TAMAMLANDI | Eylem alanı ve öğrenilebilirlik | [20B](navigasyon-v2-oturumlar/20B-p4-eylem-alani.md) |
| 20C · P4.3 | TAMAMLANDI | DAgger seçicisi G (ek kanıt) | [20C](navigasyon-v2-oturumlar/20C-p4-dagger.md) |
| 20D · P4.3 | **ATLANDI** (kullanıcı, 19 Aralık) | — | bu belge |

**Bu oturumdaki denetim.** Yalnız 21'in kullandığı kayıtların karmaları denetlendi (`v2_local/21/power.json` ›
`inputs`):

- 20A ve 20C bildirimleri;
- 20C sürüm seçimi;
- üç D kaydı.

Bu kayıtlardan yeniden hesaplanan kontrol değerleri raporlarla aynı:

- D − B: SPL +0,0014, başarı +1,94;
- G − B: SPL −0,0002, başarı +0,97;
- D − C: SPL +0,0019;
- D − A: SPL +0,0644.

Korumalı teyit, test ve arşiv dosyaları açılmadı.

## 2. Etkilerin ayrımı

### 2.1 Erişilebilirlik (seçim, 3.200 görev, tam optimum rota)

| Kapsam | Erişilebilir görev | Oran | Kaynak |
|---|---:|---:|---|
| İki öneri (N4 ilki + Bilge ilki) | 1.228 | %38,38 | v1 rota tanısı, 20B |
| Üçlü / dörtlü öneri | 1.468 / 1.494 | %45,9 / %46,7 | 20B |
| H1 (N4 ilk 10) | 2.137 | %66,78 | 12 |
| H2 / H3 (ilk 20 / 50, ayrı bütçe) | 2.491 / 2.855 | %77,84 / %89,22 | 12 |

İki eylemli bütün ajanlar en çok 1.228 görevde optimum rotayı tamamlayabilir. Seçici ne kadar iyi olursa olsun bu
üst sınır değişmez.

### 2.2 Aday üretimi (aynı 10 aday bütçesi)

| Havuz | Rejim | Erişilebilir | H1'e göre (görev, %95) | Kaynak |
|---|---|---:|---|---|
| H4 (Bilge ilk 10) | R0 | 2.019 | −118 [−181, −53] | 12 |
| H5 (N4 + Bilge) | R0 | 2.286 | +149 [+105, +198] | 12 |
| **H6** (N4 + Bilge + TF-IDF) | R0 | 2.296 | +159 [+118, +206] | 12 |
| H7 (P(v → t)) | R1 | 2.323 | +186 [+136, +239] | 18A |
| **H8** (H7 + yapısal bağlam) | R1 | 2.353 | +216 [+167, +269] | 18A |

- **Tek adım ile tam rota ayrışıyor.** İç doğrulamada H7, d = 2'de N4'ü geçiyor: MRR +0,073, Recall@2 +9,1 puan.
  Ama d = 3 ve d ≥ 4'te açıkça geride: MRR −0,10 ve −0,13 (14).
- **Seçim durumlarında da aynı tablo** (18A): d = 2'de yaklaşık +4,6 puan, d = 3'te 7,5–7,7 puan geride. Buna
  rağmen tam rotada erişilebilirlik kazancı sürüyor; kazanç en çok d₀ = 4 ve 5+ başlangıçlarında.
- **Anlamsal bağlam sinyal katmadı** (15). MiniLM ve Bilge gömmeleri ön kayıtlı fayda eşiğini geçmedi:
  - MiniLM d = 2 ΔMRR −0,0009 [−0,027, +0,024];
  - Bilge −0,0068 [−0,030, +0,016].
- **Aday girişleri (R2, AS6, 18B ve 19A).** Yalnız tanı amaçlı.
  - Optimum öneklerde başlıktan kötü: ilk 2'de −4,55 / −3,44 puan.
  - Görev ağırlıklı duyarlılıkta d = 3 avantajı kayboluyor.
  - R2 bilgisi hiçbir oyuna ya da seçime girmedi.

### 2.3 Bilgi rejimi (R0 → R1)

- R1'de en iyi havuz H8, R0'da en iyi havuz H6. Aradaki fark +57 görev [+10, +102].
- Ek bilgi iki parçalı:
  - açılmış sayfanın bağlamı;
  - hedef girişindeki giden bağlantılar (t → v).
- t → v göstergesi d = 2'de ilk iki sıraya anlamlı katkı veriyor: Recall@2 +3,7 puan [+0,8, +6,6] (14).
- Rejim farkı, sıralayıcı ve bilginin birlikte etkisidir; yalnız model mimarisine atfedilmez.
- R1 hiçbir oyunda kullanılmadı. Bütün P4 oyunları R0'da.

### 2.4 Seçici (aynı iki öneri, R0, seçim oyunları)

| Ajan | Başarı | SPL | Optimal@0 | Optimal@1 | Ağır sapma |
|---|---:|---:|---:|---:|---:|
| A (N4) | %78,0 | 0,4406 | %21,2 | %34,8 | %43,8 |
| B (denetimli) | %79,3 | 0,5035 | %26,8 | %41,1 | %36,4 |
| B′ (ek etiket) | %79,7 | 0,5018 | %26,3 | %40,8 | %36,4 |
| C (taklit ağacı, 3 tohum) | %80,9 | 0,5030 | %25,8 | %40,7 | %36,5 |
| G (DAgger, 20C) | %80,3 | 0,5033 | %26,8 | %40,5 | %36,3 |
| D (PPO-Full v1, 3 tohum) | %81,3 | 0,5049 | %26,2 | %41,0 | %36,3 |

**Farklar** (SPL yüzde puan olarak, SPL × 100; köşeli parantez içinde %95 aralık):

| Fark | SPL | Başarı |
|---|---|---|
| **D − B (ana)** | +0,14 [−0,61, +0,88] | **+1,94 [+1,01, +2,92]** |
| D − C (aynı tohum) | +0,19 [−0,10, +0,48] | +0,31 [−0,31, +0,93] |
| B′ − B | −0,17 [−0,65, +0,29] | +0,41 [−0,56, +1,31] |
| G − B | −0,02 [−0,49, +0,44] | +0,97 [+0,00, +1,97] |
| D − G | +0,17 [−0,57, +0,88] | +0,97 [−0,09, +2,02] |
| D − A (v1 yeniden üretimi) | +6,44 [+5,13, +7,77] | +3,28 [+1,88, +4,70] |
| B − A | +6,29 [+5,06, +7,57] | +1,34 [+0,03, +2,63] |

**Okuma:**

- **Seçicinin katkısı, N4'ün açgözlü kuralına karşı büyük.** D − A ile B − A neredeyse aynı (SPL'de yaklaşık
  +6,3–6,4 puan). Bu katkının neredeyse tamamı tek adımlı denetimli seçimle de elde ediliyor.
- **RL'nin denetimli seçime ek katkısı SPL'de görünmüyor.** Başarıda +1,94 puan var. Bu fark ek tık sınırı 10'a
  kadar sıfır civarında, k ≥ 20'de ortaya çıkıyor (20A, 20B).
- **G (B + kendi durumlarında uzman etiketi) bu başarı farkının yarısını kapatıyor** (nokta tahmini +0,97 / +0,97).
  - SPL ve optimum rota korumasında B'den farkı yok: ilk optimum kaybı 2.344'e karşı 2.341.
  - Kısmi uzman anlaşmazlıkların yalnız %19'unu etiketleyebiliyor (20C).
- **B′'nin ek etiketleri yarar sağlamadı.**

### 2.5 İlk optimum kaybının kaynağı (seçim, 20B ve 20C)

| | B | G | D (3 tohum) |
|---|---:|---:|---:|
| İlk optimum kaybı | 2.341 | 2.344 | 7.089 |
| Yanlış ikili seçim | 412 (%17,6) | 404 (%17,2) | 1.351 (%19,1) |
| Doğru aday H1'in başka sıralarında | 933 | 941 | 2.796 |
| H1 dışı | 996 | 999 | 2.942 |

Seçici yalnız ilk satırdaki kayıpları etkileyebilir. Geri kalan kayıpların hepsinde iki önerinin dışında doğru aday
var ya da hiç yok.

**Eylem alanını genişletmek** (20B):

- Erişilebilir görevler: 2→3 +240, 3→4 +26, 4→10 +643.
- R0'da eğitilen aday puanlayıcı ise isabeti neredeyse artırmıyor (görev ağırlıklı %54,6 → %55,2). Doğrudan 2→10
  isabet farkı +0,64 puan [+0,11, +1,17] (20C eki).

## 3. Hipotezler, koşullar, belirsizlikler ve iptal edilen kollar

**Hipotezler ve sonuçlar:**

| Hipotez (plan) | Sonuç | Durum |
|---|---|---|
| Kaynak birleştirme aynı bütçede doğru bağlantıyı daha sık havuza sokar | Tam rotada evet (H6 +159, H8 +216 görev). Tek adımda yalnız d = 2'de. | Keşifsel, destekleniyor |
| Hedef girişindeki t → v ve bağlam N4'ü güçlendirir (N4+) | d2 + d3 ilk 10 kapsamı +0,58 / +0,04 puan | **Eşik sağlanmadı** |
| Anlamsal bağlam gömmesi gömmesiz H8'i geçer | Bilge ve MiniLM geçmedi | **Eşik sağlanmadı** |
| Aynı iki öneride PPO, denetimli seçiciyi SPL'de geçer | D − B +0,0014 [−0,0061, +0,0088] | Gösterilemedi (eşdeğerlik iddiası yok) |
| PPO davranışı basit bir kurala indirgenebilir | D − C +0,0019 [−0,0010, +0,0048] | Büyük ölçüde evet; C PPO'ya bağımlı |
| Daha geniş etiket (B′) yardımcı olur | B′ − B −0,0017 | Gösterilemedi |
| Kendi durumlarında etiket (DAgger) yardımcı olur | G − B SPL −0,0002; başarı +0,97 [+0,00, +1,97] | SPL'de hayır; başarıda sınırda |
| Eylem genişlemesi öğrenilebilir | Kapsam büyüyor, isabet sabit | Bu özelliklerle hayır |

**Koşullar:**

- Bütün P4 sonuçları R0'a, iki öneriye ve PPO rotalarından gelen eğitim durumlarına koşullu.
- B, C ve G'nin öğretim durumları PPO'nun gezdiği durumlardan geldi.
- Seçim kümesi birçok oturumda kullanıldı; bütün sonuçlar keşifsel.
- Eğitim tohumları bağımsız görev sayılmadı.

**Belirsizlikler:**

- **Tohum.** D'nin tek tohum farkları dağınık: D0 − B −0,13, D1 − B +0,47, D2 − B +0,09 SPL puanı. Üç tohumla
  tohumlar arası varyans kaba tahmin.
- **Örneklem büyüklüğü.** 15'teki 112 hedeflik kontrol, 560 hedeflik H8'in gerisinde kaldı. Gömme kararı küçük
  örnekleme dayanıyor.
- **Kısmi uzman.** B ve G'nin etiketleri yalnız "tam biri optimum" durumlarını kapsıyor. Bu, sapmadan sonra
  toparlanmayı öğretemez.

**İptal edilen veya atlanan kollar:**

| Kol | Neden |
|---|---|
| 16 · tam Bilge bağlam gömmesi | Kullanıcı kararıyla atlandı; 15'te iki gömme de eşiği geçmedi |
| N4+ eğitimi ve eşlenmiş N4 kontrolü | 17'de kurulum eşiği sağlanmadı |
| 18A · N4+ geçiş eşiği, açgözlü N4+ oyunları | N4+ olmadığı için uygulanamadı |
| 20D · CMA-ES | Kullanıcı kararı (19 Aralık): C, basit bir kuralın PPO'ya yetişebildiğini zaten gösterdi |
| P5 · iki sıralayıcı × üç karar yöntemi tasarımı | N4+ yok; plan gereği yazılmadı (bkz. 4. bölüm) |

## 4. v2 PPO tasarımı neden yazılmadı ve daha basit seçenek

Plan, N4+ koşulu sağlanırsa 2 × 3 tasarımı istiyordu: N4 / N4+ × açgözlü / B / PPO. İki satırda aynı ödül, γ = 1,
tohumlar, 12 gözlem, iki eylem ve 100 tık bütçesi olacaktı. Koşul sağlanmadığı için tasarım yazılmadı.

**Bilgi rejimi değişikliğinin anlamı.** N4+ R1 bilgisi taşıyacaktı. Bu yüzden aynı durumlarda bile satırlar arası
fark iki şeyin birlikte etkisi olurdu:

- daha iyi sıralayıcı;
- daha fazla gözlenen bilgi.

I bu ikisini ayıramazdı. Bu not ileride N4+ kurulursa geçerli.

**Daha basit seçenek** (tartışma, öneri değil).

- **2 × 2 tasarım.** PPO olmadan, N4 / N4+ × açgözlü / B. "Sıralayıcı güçlenince öğrenilmiş seçimin katkısı
  değişiyor mu?" sorusunu yeni RL eğitimi olmadan sorar.
  - B saniyeler içinde eğitiliyor. 20A'da B, D'nin SPL'ine yetişti.
  - Ancak RL katkısı sorusunu yanıtlamaz; yalnız seçici katkısını ölçer.
- **Tek satırlı yeniden ölçüm.** Mevcut N4 ile yeni tohumlar ve yeni görevlerde G(N4) = D − B'yi daha kesin ölçmek.
  20A'daki +0,0014'ün tohum ve görev belirsizliğini daraltır. Etkileşim sorusunu yanıtlamaz.

## 5. Güç senaryoları (eşleştirilmiş, hedef düzeyinde)

**Kaynak:** `v2_local/21/power.json`, kod `src/nav_v2_decision.py`.

**Hesaplanan şey.** Etkileşim I = G(N4+) − G(N4), burada G(R) = SPL(PPO, R) − SPL(B, R). Bu yalnız
senaryodur:

- N4+ ve yeni PPO eğitilmedi.
- Hiçbir G(N4+) değeri tahmin edilmiyor.
- Hesap yalnız, belli bir tasarımın hangi etki büyüklüğünü yakalayabileceğini gösteriyor.

**Vekil varyans.**

- 20A'nın D − B karşıtlığı kullanıldı: hedef bootstrap SE'si SPL 0,384 puan, başarı 0,498 puan. Ölçüm 800 hedef,
  görev içi ortalama, eşit katman ağırlığı, 2.000 ortak çekim ile yapıldı.
- İki satırın G tahminleri aynı görevlerde ölçülür. Aralarındaki korelasyon ρ bilinmiyor.
- **Gerçek veriyle bir dayanak.** Sıralayıcı değişmeden kurulan "plasebo" etkileşim (D − B) − (C − B′):
  - SPL +0,03 puan, SE 0,274 [−0,52, +0,57];
  - başarı +0,72 [−0,30, +1,70];
  - iki karşıtlığın bootstrap tekrarları arasında ρ = 0,75.

  C ile B′, D ile B'ye çok benzer ajanlar. N4+ satırı farklı rotalar üreteceği için gerçek ρ büyük olasılıkla
  daha düşük. Bu yüzden 0,75 iyimser üst dayanaktır.
- **Tohum bileşeni.** D_s − B nokta tahminlerinin tohumlar arası SD'si SPL 0,30 puan, başarı 0,49 puan; yalnız üç
  değerden kaba tahmin.
  - Yeni tohumlara genelleme isteniyorsa her PPO kolu için 2σ²/k eklenir.
  - B deterministik, ek tohum varyansı yok.

**SPL etkileşimi için en küçük saptanabilir etki** (iki yönlü %5, güç %80; SPL × 100):

| ρ | 800 hedef | 1.600 hedef | 3.000 hedef |
|---:|---|---|---|
| 0 | 1,52 / 1,67 / 1,61 | 1,08 / 1,28 / 1,20 | 0,79 / 1,05 / 0,95 |
| 0,25 | 1,32 / 1,49 / 1,42 | 0,93 / 1,16 / 1,08 | 0,68 / 0,97 / 0,87 |
| 0,5 | 1,08 / 1,28 / 1,20 | 0,76 / 1,03 / 0,93 | 0,56 / 0,89 / 0,77 |
| 0,75 | 0,76 / 1,03 / 0,93 | 0,54 / 0,88 / 0,76 | 0,39 / 0,79 / 0,66 |

Her hücrede üç değer:

1. yalnız görev belirsizliği;
2. yeni tohumlar dahil, kol başına 3 tohum;
3. yeni tohumlar dahil, kol başına 5 tohum.

**Güç için gereken hedef sayısı** (yalnız görev belirsizliği, güç %80):

| ρ | I = 0,5 puan | 1 puan | 2 puan | 3 puan |
|---:|---:|---:|---:|---:|
| 0 | 7.424 | 1.856 | 464 | 207 |
| 0,25 | 5.568 | 1.392 | 348 | 155 |
| 0,5 | 3.712 | 928 | 232 | 104 |
| 0,75 | 1.856 | 464 | 116 | 52 |

**Güç** (3.000 hedef, kol başına 5 tohum): I = 1 puan için ρ = 0'da %84, ρ = 0,5'te %95.

**Başarı etkileşimi.** Başarıda belirsizlik daha büyük. 800 hedef, ρ = 0,25 ve 3 tohumla MDE 2,04 puan; I = 1
puanın gücü %28. Ayrıntı `power.json` › `scenarios.success`.

**Bağlam.** Ölçülen G(N4) yalnız +0,14 SPL puanı.

- I'yı yakalamak için RL katkısının SPL'de en az yaklaşık 1 puan değişmesi gerekir. Bu, bugünkü katkının yaklaşık
  yedi katı.
- 800 hedefte bu bile tohum belirsizliğiyle sınırda kalır.
- Yarım puanlık bir değişim pratikte saptanamaz: ρ = 0,5'te bile 3.712 hedef gerekir.

**Başarı koruması** (yeni sistem − v1 ≥ −2 puan, alt sınırla). Vekil SE 0,50 puan (800 hedef). Gerçek fark sıfırsa
alt sınırın −2 puanın üstünde kalma olasılığı:

- 800 hedefte %98;
- 1.600 hedefte %99,99.

Mutlak SPL koşulu (alt sınır > 0) için MDE: 800 hedefte 1,08, 3.000 hedefte 0,56 puan.

**İkincil sınamalar** (öneri).

- Başarı, Optimal@0 ve Optimal@1 farkları için Holm düzeltmesi.
- I yalnız SPL'de birincil.
- Açgözlüye karşı G (PPO − açgözlü) yalnız betimsel.

**Tohum koşulluluğu.** Üç tohumla sonuç seçilen tohumlara koşulludur. Tohum varyansı 3 değerden tahmin edildiği için
senaryolardaki tohum bileşeni de belirsiz.

**Yeni bağımsız görev planı** (yalnız yayımlanmış sayılarla; korumalı dosyalar açılmadı).

- 4. aşama bölmesi: 20.425 eğitim, 4.376 doğrulama, 4.377 test hedefi.
- Yayımlanmış protokole göre 5. aşamanın üç testi bile test hedeflerinin en az 3.958'ini kullandı. Doğrulama
  hedeflerinin iki yarısı seçim, teyit ve önceki turlarda kullanıldı.
- Hiç kullanılmamış değerlendirme hedeflerinin sayısı yayımlanmış raporlardan kesinleşmiyor; test için en çok 419.
  Senaryoların gerektirdiği 900–1.900 hedefe yetmiyor.
- Kesin sayım korumalı küme dosyalarını açmayı gerektirir; bu oturumda yapılmadı.
- **Seçenekler:**
  - yeni bir graf veya döküm sürümü;
  - eski hedeflerin yeni başlangıçlarla kullanılması (hedef maruziyeti açıkça raporlanır);
  - daha sınırlı bir genelleme iddiası.

**Yeterlilik belirsizliği.** Korumalı verileri kullanmadan, yeterli bağımsız hedef olduğu gösterilemiyor.

## 6. Kaynak kullanımı (ikinci nesil, 09–21)

**Oturum süreleri** (raporlardaki duvar saatleri, yaklaşık):

| | Süre |
|---|---|
| 09 · 10 · 11 · 12 · 13 | 20 · 55 · 25 · 27 · 33 dk |
| 14 · 15 · 17 | 56 · 42 · 8 dk |
| 18A · 18B · 19 | 23 · 20 · 10 dk |
| 20A · 20B · 20C | 32 · 21 · 35 dk |
| **Toplam (09–20C)** | **≈407 dk ≈ 6 sa 47 dk** |

Planın tahmini 5,5–11,5 saatti. 21 bu toplama dahil değil.

**GPU.** Yalnız 15'te kullanıldı:

- Bilge 16,3 dk;
- MiniLM 1,5 dk.

Toplam bir saatin çok altında. 16 atlandı.

**Yeni oyunlar:**

| Aşama | Oyun |
|---|---|
| 13 (PPO, eğitim hedefleri) | 9.600 |
| 20A (seçim) | 16.000 |
| 20C: eğitim / iç / seçim | 6.720 / 1.920 / 3.200 |

20C'nin 11.840 oyunu 2 işçiyle yaklaşık 17 dk sürdü.

**Disk.** `v2_local` toplamı yaklaşık 10,0 GB:

| Klasör | Boyut |
|---|---|
| 14 (aday özellikleri) | 8,5 GB |
| 15 | 1,6 GB |
| 10 | 41 MB |
| 20A | 34 MB |
| 20C | 29 MB |
| Diğerleri | < 30 MB |

**Bellek.** İşçi başına tepe yaklaşık 0,8–1,0 GB.

**Bilinçli olarak yapılmayanlar.** Ağ, bulut, indirme, yeni RL eğitimi, teyit ve nihai test.

## 7. Eksikler

- **N4+ yok.** Bu yüzden I ve 2 × 3 tasarımı ölçülemez.
- **Tohum varyansı** yalnız üç D tohumundan tahmin edildi.
- **Bağımsız hedef yeterliliği** korumalı veri açılmadan doğrulanamadı.
- **R1 oyun ölçümü yok.** H8 yalnız erişilebilirlik ve kapsamla değerlendirildi; R1 ile hiç oyun oynanmadı.
- **Seçim kümesi** tekrar tekrar kullanıldı; seçim sonuçları üstünlük iddiası taşımaz.
