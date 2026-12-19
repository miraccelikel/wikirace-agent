# Navigasyon: RL öncesi son hazırlık (rl_prep_v1)

Tarih: 16 Aralık 2026. Bu bir hazırlık raporudur.
- Protokol v2'yi, N4 referansını ve dondurulmuş eşik kuralını değiştirmez.
- Eğitim, PPO, taklit, yeni sınıflandırıcı, yeni gömme ve yeni küme yok. Teyit ve test kümeleri açılmadı.
- Seçim kümesi daha önce model seçimi ve keşif analizlerinde kullanıldı. Buradaki bütün seçim sonuçları
  **keşif amaçlıdır**.

## Karar özeti

| Karar | Sonuç | Gerekçe |
|---|---|---|
| **Teknik hazırlık** | **HAZIR** | Eşleştirme tam; sızıntı yok; sıfır kararlı oyunlar ve indirim düzeltildi (ayrıntı aşağıda) |
| **Bilimsel gerekçe** | **KOŞULLU HAZIR** | Basit kurallar fırsatın büyük kısmını alıyor; sonraki kararlarda zayıf ama sıfır olmayan sinyal var (ayrıntı aşağıda) |

**Teknik hazırlık gerekçesi.**
- Yeni adım adım çekirdek, kalibrasyonun 800 çiftinde üç sabit politikanın 2.400 oyununu birebir yeniden üretti.
  Yol kimliği 120/120 oyunda tam.
- Gymnasium bağdaştırıcısı sabit eylemlerle 1.600 oyunda çekirdekle aynı.
- d₀ sızıntı testi geçti. Sıfır kararlı oyunlar ve indirim tanımı düzeltildi.

**Bilimsel gerekçe.**
- **Fırsatın büyük kısmı basit kurallarda.**
  - Yalnız ilk tıkta karar veren kontrol, tam eşik kuralının N4'e göre SPL kazancının %55'ini alıyor:
    +0,0107 / +0,0193.
  - Rastgele kontrol N4'ten zaten +0,011 iyi.
- **Sonraki kararlarda sinyal zayıf ama sıfır değil.**
  - Kalibrasyonda en iyi özellik (`lr_gap_a0_a1`) karar ağırlıklı AUC 0,590 ve oyun ağırlıklı 0,657 veriyor.
  - Tam eşiğin ilk tıktan sonraki geçişleri +0,0086 SPL ekliyor; aralık sıfırı içeriyor: [−0,0017; +0,0191].
- RL için savunulabilir bir sıralı problem kalıyor. Ancak +0,03 hedefi için RL'nin eşik kuralını yaklaşık +0,011
  geçmesi gerekiyor. Bu iddialı bir hedef ("Sorulara yanıtlar", 5. soru).

## 0. Başlangıç denetimi

**Git**
- Dal `nav/protocol`, HEAD `7510f3b` (beklenen).
- Çalışma ağacında yalnız izlenmeyen `docs/literatur-incelemesi.md` ve `docs/yapilanlar-ve-kod-rehberi.pdf`
  vardı. Bunlara dokunulmadı.

**Kimlikler (pre_rl_v1, salt okunur doğrulandı)**
- Ön kayıt sha256 `a17329fe…` (dosyası eşleşiyor).
- `threshold.json` sha256 `837ca785…`: τ = 2,6295814988250727; p = 0,16069817788201335.
- Kalibrasyon manifesti 4/4 dosya ve seçim manifesti 5/5 dosya sha256 eşleşiyor.
- Hep a0 seçim kayıtları, `rankers_v1`'deki C_lambdarank oyunlarıyla birebir aynı.

**Seçim kümesindeki kayıtlı değerler (beklenenlerle aynı)**

| Politika | SPL | Galibiyet / 3.200 |
|---|---:|---:|
| N4 = a0 | 0,440578 | 2.495 |
| Hep a1 | 0,443123 | 2.624 |
| Eşik | 0,459918 | 2.527 |
| Rastgele tohum 0 / 1 / 2 | 0,453022 / 0,448775 / 0,452945 | 2.525 / 2.508 / 2.518 |

**Analiz planı.** `nav/rl_prep_v1/analysis_plan.md`, ilk yeni oyundan önce yazıldı.
- Sha256 `43ec07d0…f710f`, kayıt 22:11; `analysis_plan.json` içinde.
- Plan şunları sabitler: özellik yönleri, alt gruplar, tek yeni kontrol, metrikler, bootstrap tohumları (0, 11,
  12) ve kaynaklar.
- Planda daha önce görülmüş sonuçlar işaretli:
  - Codex'in keşif AUC'leri ve rastgele ilk tık farkları;
  - önceki raporun eşik/uzak/H değerleri;
  - yönleri önceden görülmüş özellikler: `estimate`, `a1_lr_rank`, `first_click`.
- Her koşu planın özetini yeniden doğrular.

**Codex'in yardımcı betiği.** `05-ek-kayit-denetimi.py` okundu ve ayrıca çalıştırıldı (yalnız okuma).
- İstemdeki bütün değerleri verdi.
- Bu rapordaki A1 sayıları kendi bağımsız kodumla (`nav_rl_prep_report`) üretildi ve betikle dört ondalığa
  kadar aynı.

## A. Sinyal ve oyun sonucu

### A1. Mevcut kayıtların bağımsız denetimi

**Tek adımlık etiket.** Hep a0'ın kendi rotalarındaki anlaşmazlıklarda yalnız biri gerçek uzaklığı bir azaltıyorsa
etiket konur.
- Pozitif: yalnız a1 doğru. Negatif: yalnız a0 doğru.
- Uzaklıklar sonlu olmalı.
- Ayrı sayılanlar, kalibrasyon / seçim:
  - aynı aday (anlaşma): 4.799 / 18.242;
  - ikisi doğru: 1.531 / 5.585;
  - ikisi yanlış: 16.607 / 64.342;
  - havuzda optimum yok: 10.913 / 41.729. Bunlar "ikisi yanlış"ın alt kümesidir.

AUC'lerde eşitlikler yarım sayılır. Aralık: 2.000 tekrarlı hedef kümeli %95 bootstrap, tohum 12.

| Küme, dilim | n (a1+ / a0−) | Oyun | Hedef | −tahmin AUC | −a1_index AUC |
|---|---|---:|---:|---|---|
| Kalibrasyon, tümü | 4.590 (1.916 / 2.674) | 666 | 194 | 0,5225 [0,487; 0,562] | 0,5616 [0,530; 0,593] |
| Kalibrasyon, ilk tık | 196 (58 / 138) | 196 | 137 | 0,6669 [0,576; 0,745] | 0,6962 [0,614; 0,771] |
| Kalibrasyon, sonrası | 4.394 (1.858 / 2.536) | 616 | 188 | 0,5219 [0,485; 0,560] | 0,5568 [0,524; 0,589] |
| Seçim, tümü | 17.553 (7.706 / 9.847) | 2.655 | 792 | 0,5252 [0,506; 0,545] | 0,5454 [0,529; 0,562] |
| Seçim, ilk tık | 797 (238 / 559) | 797 | 564 | 0,6470 [0,608; 0,687] | 0,7089 [0,668; 0,745] |
| Seçim, sonrası | 16.756 (7.468 / 9.288) | 2.435 | 760 | 0,5276 [0,508; 0,547] | 0,5402 [0,524; 0,557] |

**İlk tık sinyalinin kapsamı.**
- Seçimdeki 3.200 oyunun 2.364'ünde başlangıç sayfası bir anlaşmazlıktır.
- Bunların yalnız 797'si etiketlenebilir: tam olarak biri optimum. Bu, etiketli kararların %4,5'i.
- Sinyal ilk tıkta güçlü (a1 sırası 0,709), sonraki kararlarda zayıf (0,540).

0,709 bir doğruluk oranı ya da SPL kazancı değildir. Yalnız "a1 doğruysa a1'in sırası daha önde" olasılığıdır.

**Rastgele kontrolün ilk tıkı (oyun sonu SPL).**
- random_seed0/1/2'nin ilk karar satırları görev numarasıyla eşlendi.
- İlk durum üç tohumda birebir aynı: d, aday sayısı, anlaşma, a1_index, tahmin, d_a0, d_a1, havuzdaki optimum.
- Fark tanımı: ilk tıkı a1 olan tohumların ortalama SPL'si eksi ilk tıkı a0 olanlarınki. Sonraki eylemler iki
  tarafta da rastgele.
- Aralık: 800 seçim hedefinden 4.000 yeniden örnekleme (`default_rng(11)`). Her tekrarda o alt grubun görev
  sayısına bölündü.

| Alt grup | Görev (hedef) | Ortalama SPL farkı | %95 aralık |
|---|---|---:|---|
| Eşleşen tümü | 922 (587) | +0,00446 | [−0,0109; +0,0202] |
| a1 ikinci sırada | 175 (162) | +0,04211 | [+0,0034; +0,0847] |
| a1 3.–10. sırada | 747 (521) | −0,00436 | [−0,0219; +0,0133] |
| İkinci sıra − kalan (aynı örneklemeler) | — | +0,04648 | [+0,0032; +0,0941] |
| d₀ = 2 (tanısal) | 223 (223) | +0,12047 | [+0,0729; +0,1710] |
| d₀ ≥ 3 (tanısal) | 699 (507) | −0,03255 | [−0,0462; −0,0184] |

Bu sonuçlar üç sabit rastgele akışa koşullu; çoklu karşılaştırma düzeltmesi yok. d₀ ajan tarafından
görülemez, bu yüzden d₀ ayrımı yalnız tanısaldır.

### A2. Yeni özellikler (yalnız kalibrasyonun 800 çifti)

**Kaynak.** Özellikler, yeni çekirdekle oynatılan hep a0 koşusundan tek fonksiyonla (`nav_env.decision_features`)
kaydedildi. Gelecekteki ortamın gözlemini aynı fonksiyon üretir.
- Kayıtlı a0 rotalarıyla satır satır aynı: tahmin, a1 sırası, d, d_a0, d_a1, anlaşma (27.527 satır).
- Seçimden hiçbir şey öğrenilmedi; seçimde yeni özellik taraması yapılmadı.

**Yönler.** Plandan alındı:
- −: `estimate`, `lr_gap12`, `lr_gap_a0_a1`, `a1_lr_rank`;
- +: `bilge_a1`, `bilge_gap`, `a0_bilge_rank`, `first_click`;
- ham (yönü belirsiz): `bilge_a0`, `clicks`, `n_links`, `n_candidates`.

**Eylem etiketi (yalnız a1 doğru = pozitif).** AUC [%95 hedef bootstrap]. "Oyun" sütununda her oyunun toplam
ağırlığı eşit.

| Özellik | Tümü, karar | Tümü, oyun | İlk tık (n = 196) | Sonrası, karar | Sonrası, oyun |
|---|---|---|---|---|---|
| estimate (−) | 0,523 [0,487; 0,562] | 0,536 | 0,667 [0,576; 0,745] | 0,522 | 0,532 |
| lr_gap12 (−) | 0,571 [0,538; 0,602] | 0,611 | 0,624 | 0,565 | 0,601 |
| **lr_gap_a0_a1 (−)** | **0,598 [0,569; 0,627]** | **0,677** | **0,769 [0,691; 0,838]** | **0,590 [0,558; 0,620]** | **0,657 [0,610; 0,701]** |
| bilge_a0 (ham) | 0,506 | 0,518 | 0,587 | 0,500 | 0,499 |
| bilge_a1 (+) | 0,531 | 0,582 | 0,672 | 0,522 | 0,558 |
| bilge_gap (+) | 0,536 | 0,603 | 0,639 | 0,532 | 0,599 |
| a1_lr_rank (−) | 0,562 [0,530; 0,593] | 0,612 | 0,696 [0,614; 0,771] | 0,557 | 0,593 |
| a0_bilge_rank (+) | 0,479 | 0,504 | 0,519 | 0,477 | 0,502 |
| first_click (+) | 0,489 | 0,471 | sabit: AUC tanımsız | sabit: tanımsız | — |
| clicks (ham) | 0,481 | 0,537 | sabit: tanımsız | 0,468 | 0,509 |
| n_links (ham) | 0,588 [0,554; 0,622] | 0,626 | 0,655 | 0,583 | 0,615 |
| n_candidates (ham) | 0,505 | 0,512 | 0,550 | 0,503 | 0,506 |

Sınıf dengesi:
- tümü 1.916 / 2.674 (666 oyun, 194 hedef);
- ilk tık 58 / 138 (196 oyun, 137 hedef);
- sonrası 1.858 / 2.536 (616 oyun, 188 hedef).

Bütün aralıklar `report.json`'da.

**Yakınlık etiketi.** a0 rotalarının bütün kararları, d = 2'ye karşı d ≥ 3; 27.527 satır, %15,6'sı d = 2. Yalnız
nokta değerleri verildi.

| Özellik | Karar ağırlıklı AUC | Oyun ağırlıklı AUC |
|---|---:|---:|
| −estimate | 0,700 | 0,822 |
| bilge_a1 | 0,644 | 0,740 |
| bilge_a0 | 0,624 | 0,737 |
| clicks (ham) | 0,352 | 0,348 |

Yakınlık ile eylem doğruluğu farklı sorulardır:
- tahmin yakınlığı iyi ayırıyor (0,70–0,82);
- ama hangi eylemin doğru olduğunu zayıf ayırıyor (0,52).

**Gözlemler.**
- **Ayıran özellikler.** En güçlü yeni özellik `lr_gap_a0_a1`: LambdaRank'in a0 ile a1 arasındaki puan farkı.
  Sonraki kararlarda da en güçlüsü bu.
- **first_click özelliği.** Yönü +, AUC 0,489. a1, ilk tıkta daha sık doğru değil: ilk tıkta %30, genelde %42.
  İlk tıkın farkı a1'in daha sık doğru olması değil; sinyalin orada daha iyi ayırmasıdır.
- **Tekrarlı özellikler.** Anlaşmazlıklarda |Spearman| ≥ 0,7 iki çift:
  - `bilge_a0`–`bilge_a1` 0,857;
  - `bilge_gap`–`a0_bilge_rank` 0,734.
- **Gözlem boyutu.** Gözlem 12 boyutlu. Yaklaşık 10 bağımsız bilgi içeriyor. Her bölüm ~27 politika adımı sürüyor
  (300.000 adımda ~11.000 bölüm). Küçük bir MLP için bu boyut sorun değil. Bilgi boyutunu kısmak için seçimden
  bir şey öğrenilmedi.
- **Sınırlar.** AUC ≤ 0,55 öğrenilebilirliği reddetmez; > 0,55 de PPO başarısını kanıtlamaz. Hiçbir model ya da
  özellik kombinasyonu aranmadı.

### A3. Tek yeni eğitimsiz kontrol: yalnız ilk tıkta eşik

**Tanım.**
1. İlk sayfada hedef görünüyorsa otomatik tık uygulanır.
2. a1 yalnız `clicks == 0`, a0 ≠ a1 ve tahmin ≤ τ iken seçilir.
3. Geri kalan her yerde a0 seçilir. İlk tıkta anlaşma varsa hak sonraya taşınmaz.

**Kalibrasyonda kod doğrulaması.**
- SPL 0,4325, başarı 0,7538.
- 194 geçişin hepsi tam eşiğin başlangıç geçişleriyle aynı.
- Geçiş yapılmayan 606 oyun hep a0 ile birebir aynı.
- Tam eşiğin sonradan geçiş yapmadığı 220 oyun bu kontrolle aynı.

Doğrulamadan sonra seçimde 3.200 görevde **bir kez** oynatıldı. Tohum ya da parametre denemesi yapılmadı. Diğer
politikalar kayıtlı oyunlardan alındı. Görev, hedef ve katman sıraları doğrulandı.

**Seçim kümesi.** Katman eşit değerler. Optimum = kazanıp L = d.

| Politika | SPL | Başarı | Optimum | a1: ilk tık / sonra | Politika adımı | Geçiş oranı |
|---|---:|---:|---:|---|---:|---:|
| N4 (a0) | 0,4406 | 0,7797 | 0,2122 | 0 / 0 | 87.480 | 0 |
| Hep a1 | 0,4431 | 0,8200 | 0,1703 | 2.364 / 80.922 | 83.286 | 1 |
| Tam eşik | 0,4599 | 0,7897 | 0,2131 | 879 / 13.316 | 84.223 | 0,169 |
| Rastgele (3 tohum ort.) | 0,4516 | 0,7866 | 0,2062 | 369 / 13.566 | 86.513 | 0,161 |
| **İlk tık kontrolü** | **0,4513** | **0,7834** | **0,2175** | **879 / 0** | 86.066 | 0,010 |

| SPL, katman (2 / 3 / 4 / 5+) | d = 2 | d = 3 | d = 4 | d = 5+ |
|---|---:|---:|---:|---:|
| N4 | 0,4155 | 0,4249 | 0,4533 | 0,4685 |
| Tam eşik | 0,4948 | 0,4174 | 0,4493 | 0,4782 |
| Rastgele | 0,4390 | 0,4354 | 0,4581 | 0,4739 |
| İlk tık kontrolü | 0,4831 | 0,4022 | 0,4514 | 0,4685 |
| İlk tık geçişleri | 447 | 337 | 82 | 13 |

**Farklar.** 2.000 tekrarlı hedef kümeli bootstrap (tohum 0). Başarı yüzde puanı.
- Uzak = (Δ4 + Δ5+)/2.
- H = uzak − (Δ2 + Δ3)/2.

| Karşılaştırma | ΔSPL | Δbaşarı (pp) | Uzak | H |
|---|---|---|---|---|
| **Tam eşik − ilk tık (birincil tanısal)** | **+0,0086 [−0,0017; +0,0191]** | +0,63 [−0,38; +1,56] | +0,0038 [−0,0102; +0,0174] | −0,0097 [−0,0220; +0,0016] |
| İlk tık − N4 | +0,0107 [+0,0055; +0,0161] | +0,38 [+0,09; +0,69] | −0,0010 [−0,0018; −0,0003] | −0,0234 [−0,0343; −0,0131] |
| İlk tık − rastgele | −0,0003 [−0,0058; +0,0054] | −0,31 [−1,11; +0,48] | −0,0060 [−0,0113; −0,0006] | −0,0115 [−0,0228; −0,0002] |
| Tam eşik − N4 (yeniden doğrulandı) | +0,01934 [+0,0069; +0,0325] | +1,00 [−0,00; +2,00] | +0,00282 [−0,0110; +0,0165] | −0,03304 [−0,0480; −0,0190] |
| Tam eşik − rastgele | +0,00834 [−0,0025; +0,0194] | +0,31 | −0,0022 | −0,0211 [−0,0357; −0,0066] |
| Rastgele − N4 | +0,0110 [+0,0069; +0,0154] | +0,69 | +0,0051 | −0,0119 |
| Hep a1 − N4 | +0,0025 [−0,0138; +0,0194] | +4,03 [+2,28; +5,72] | −0,0404 | −0,0859 |

Katman farkları:
- Tam eşik − ilk tık: Δ2 +0,0117 [+0,0017; +0,0215], Δ3 +0,0152 [+0,0006; +0,0316], Δ4 −0,0020, Δ5+ +0,0096.
- İlk tık − N4: Δ2 +0,0676, Δ3 −0,0228, Δ4 −0,0019, Δ5+ 0.

Codex'in betiği aynı nokta tahminlerini verdi. Aralıkları farklı bir bootstrap uygulamasıyla biraz farklı:
[+0,00645; +0,03206] ve [−0,00224; +0,01901].

**Ortak kazanılanlarda tık farkı.** Satırdaki ilk politika eksi ikincisi. "Koşullu" = ikisinin de kazandığı
oyunlarda ortalama fark. "Katkı" = aynı toplamın bütün 800 oyuna bölümü.

| Karşılaştırma | d = 2 | d = 3 | d = 4 | d = 5+ |
|---|---|---|---|---|
| İlk tık − N4 | −1,16 (631 oyun; katkı −0,91) | +0,12 (617) | +0,06 (619) | 0 (623) |
| Tam eşik − ilk tık | −1,05 (631; −0,83) | −0,93 (610; −0,71) | −0,82 (612; −0,63) | −0,77 (615; −0,59) |
| Tam eşik − N4 | −2,31 (619; −1,79) | −0,82 (609) | −0,76 (612) | −0,77 (615) |

**Rota ayrışması.** Tam eşik ile ilk tık kontrolü ilk tıkta aynı kararı verir: 879 geçişin hepsi ortak.
- Tam eşiğin ilk tıktan sonra hiç geçiş yapmadığı 875 oyunda iki politika birebir aynı sonucu verir: başarı,
  tık ve neden.
- Bütün fark, tam eşiğin sonradan geçiş yaptığı 2.325 oyundan gelir: 13.316 geçiş. Bu oyunların SPL farkı 3.200'e
  bölününce +0,00862; genel farkın tamamı.
- Sonraki geçişler d = 2–3'te SPL'yi, bütün katmanlarda ortak kazanılan tıkları iyileştiriyor. Uzak katmanlarda
  SPL kazancı belirsiz (Δ4 −0,002).
- Hiçbir fark için eşdeğerlik iddiası yoktur. Aralığın sıfırı içermesi "fark yok" demek değildir.

## B. Ortam ve iki düzeltme

### B1. İndirim (γ) düzeltmesi

- Hata: `nav_pre_rl_report.gamma_0999_on_a0`, `NavResult.decisions` ile iskonto yaptı. Bu alan anlaşmalar dahil
  bütün ileri seçimleri sayar.
- Düzeltme: politika adımı m = oyundaki anlaşmazlık satırı sayısı (agree == 0).
  - Bütün 3.200 oyun kullanıldı; satırı olmayan oyunlar m = 0.
  - Getiri = R2 · γ^max(m − 1, 0). m = 0'da ödül korunur.
- Yeni ortak işlev: `nav_reward.terminal_return`; regresyon testi `test_terminal_return_counts_policy_steps_only`.

| Tanım | Değer (N4, seçim, katman eşit) |
|---|---:|
| γ = 1 (R2 = SPL) | 0,440578 |
| γ = 0,999, politika adımı = anlaşmazlık (doğru) | **0,439329** |
| γ = 0,999, eski "ileri seçim" tanımı | 0,438750 |

- Eski çıktı (`pre_rl_v1/report.json`) değiştirilmedi.
- `nav_pre_rl_report` sonraki çalıştırmalarda ayrı bir alan da yazar: `r2_gamma0999_policy_steps`.
- `navigasyon-rl-oncesi.md` §3.4'e tarihli bir düzeltme notu eklendi.
- Eğitim önerisi değişmez: **γ = 1.**

### B2. Kararsız oyunlar

N4 seçim kayıtları:
- Anlaşmazlığı olmayan 145 oyun var; hepsi kazanılmış.
- Katmanlar: d = 2 108, d = 3 28, d = 4 8, d = 5+ 1 (beklenenle aynı).
- İlk tık kontrolünde de aynı 145 oyunda politika adımı yok.
- Kalibrasyonda 41 oyun.

Ortam kuralları:
- **Çekirdek.** `NavCore.reset` ilk karardan önce biten oyunda `None` döndürür. Sonuç çekirdekte durur (başarı,
  neden, tık; politika adımı 0). Otomatik biten kayıplar da aynı yoldan kaydedilir (`dead_end`, `no_options`).
- **Bağdaştırıcı.** `BinaryNavEnv.reset` uç bir geçiş döndürmez. Böyle görevleri `decisionless` listesine yazar
  ve sonraki göreve geçer:
  - sahte eylem, sıfır etkili örnek ya da bölümler arası ödül aktarımı yok;
  - sonlu görev listesi bitince `TasksExhausted` verir, hiçbir görevin kararı olmasa da;
  - örnekleyicide art arda kararsız görev sayısı `max_skips` ile sınırlı; sonsuz döngü yok.
- **Raporlama.** Her görev bir kez sayılır. Sıfır adımlı oyunlar bütün SPL paydalarında kalır. Toplam görev,
  kararı olan görev ve politika adımı ayrı sayılır: seçimde N4 için 3.200 / 3.055 / 87.480.
- **Katman ağırlığı.** Eğitimde kararsız görevler örnekten düşer. d = 2 görevlerinin %13,5'i (108/800) kararsız.
  Eğitim akışında d = 2'nin politika adımı payı biraz azalır.
  - Bu, politika adımında bir ağırlık kaymasıdır; görev akışı katmanlarda eşit kalır.
  - Değerlendirmede sorun yok: sıfır adımlı oyunlar paydada.
  - Görev akışını yeniden ağırlıklandırmayı önermiyorum.

### B3. G1 ortamı

**Dosyalar**
- `src/nav_env.py`: adım adım çekirdek, gymnasium gerektirmez.
  - İçinde `NavCore`, `DecisionPoint`, `decision_features`, `observation` ve `fixed_policy`.
- `src/nav_gym.py`: `BinaryNavEnv`, `Discrete(2)`. Yalnız rl ekiyle yüklenir; temel modüller onsuz yüklenir.
- PPO modeli yok.

**Kurallar** (`nav_game.play` G1 ile aynı)
- Döngü sırası: hedef → bütçe → ziyaret edilmemiş bağlantılar → hedef bağlantısı varsa otomatik tık → boş sayfa
  → sırala, ilk 10 → a0/a1.
- Anlaşma sayfaları ve otomatik hedef tıkı çekirdekte işlenir. Her gerçek tık bir kez sayılır.
- Başarı bütçeden önce denetlenir. 100. tıkta hedef = başarı.
- Bütçe, çıkmaz sokak ve `no_options` gerçek uçtur: `terminated=True`, `truncated=False`.

**Ödül.** Yalnız bölüm sonunda R2 = S·d₀/max(d₀, L); L otomatik tıklar dahil. Ara ödüller 0.

**Gözlem.** 12 boyut, float32, sabit sabitlerle ölçeklenir; veriden hiçbir şey öğrenilmedi.

| Özellik | Tanım | Ölçek |
|---|---|---|
| estimate | Aşama 4: a0 için tahmini kalan mesafe | /5 |
| lr_gap12 | LambdaRank 1. − 2. aday puanı | /1 |
| lr_gap_a0_a1 | LambdaRank a0 − a1 puanı (≥ 0) | /1 |
| bilge_a0, bilge_a1 | Hedef girişiyle Bilge benzerliği | /1 |
| bilge_gap | bilge_a1 − bilge_a0 (≥ 0) | /1 |
| a1_lr_rank | a1'in sıfır tabanlı LambdaRank sırası (kararda 1–9; küçük = önde) | /9 |
| a0_bilge_rank | a0'ın sıfır tabanlı Bilge sırası; eşitlikte LambdaRank sırası (kararda ≥ 1) | /9 |
| first_click | Tık sayısı 0 mı | 0/1 |
| clicks | Yapılan tık; kalan bütçe = 100 − clicks | /100 |
| n_links | Ziyaret edilmemiş bağlantı sayısı | log(1+n)/log(1001) |
| n_candidates | Filtre sonrası aday sayısı | /10 |

Kararda eksik değer yok:
- Tek aday her zaman anlaşmadır, bu yüzden 1.–2. farkı kararda hep tanımlı.
- Tahmin her anlaşmazlıkta hesaplanır.

**Bilgi sınırı.** Gözlemde, maskede ve `info` sözlüğünde şunlar yok:
- d₀, gerçek uzaklık, BFS etiketleri, optimum sayıları;
- hedefin gelen bağlantıları, görev kimliği;
- ziyaret edilmemiş adayların girişleri.

Hedef yalnız ücretsiz puanları hesaplamak için kullanılır. Tanı verileri (BFS) çekirdeğin dışında, bir kanca ile
hesaplanır. Bağdaştırıcının `decisionless`/`finished` listeleri d₀ içerir; bunlar tanı kayıtlarıdır, gözlem
değil.

**Birim testleri** (`tests/test_nav_env.py`, 12 test, sentetik graflar)
- Doğrudan hedef, tek aday, eşit puanlar.
- Baştan yalnız anlaşmalarla kazanç ve kayıp (`dead_end`, `no_options`).
- Anlaşmalardan sonra ilk karar; iki karar arasında otomatik zincir.
- Geçersiz eylem, ziyaret edilmiş aday.
- 99., 100. ve 101. tıkta hedef: 100'de başarı, 101'de bütçe kaybı.
- Tekrarlı reset.
- Hepsi kararsız sonlu görev listesi; örnekleyicide atlama sınırı.
- **d₀ sızıntısı:** d₀ değişince gözlemler aynı, yalnız uç ödül değişir.
- Eski motorla rastgele grafta 60 oyunda yol eşliği.
- Koşucu ve bağdaştırıcı parçaları.

**Gerçek veride eşleştirme** (kalibrasyonun 800 çifti, `calibration/match.json`)

| Politika | Görev, başarı, neden, tık | İleri seçim = eski `decisions` | Politika adımı = eski anlaşmazlık | Geçiş = eski sapma | SPL, γ = 1 R2 | Doğrudan yol (ilk 40 çift) |
|---|---|---|---|---|---|---|
| Hep a0 | 800/800 | 800/800 | 800/800 | 800/800 | eşit | 40/40 |
| Hep a1 | 800/800 | 800/800 | 800/800 | 800/800 | eşit | 40/40 |
| Tam eşik (τ) | 800/800 | 800/800 | 800/800 | 800/800 | eşit | 40/40 |

- Eski kayıtlarda yol saklanmadığı için yol kimliği yalnız ilk 40 çiftte, eski motor canlı oynatılarak
  karşılaştırıldı.
- Eşleştirme ilk tık kontrolünün seçim koşusundan önce bitti. Seçim koşusu `match.json`'daki `all_ok` olmadan
  başlamaz.

**Bağdaştırıcı denetimi** (`calibration/adapter_check.json`, 81 s). `BinaryNavEnv` sabit eylemlerle (a0 ve tam
eşik) 2 × 800 görevde oynatıldı. Çekirdeğin oyunlarıyla karşılaştırma:
- başarı, tık ve politika adımı eşit;
- 41 kararsız oyun doğru ayrıldı;
- uç ödül = SPL;
- ara ödüllerin mutlak toplamı 0;
- `truncated` hiç oluşmadı.

## C. Eğitim taslağı (onaylanmamış; hiçbiri başlatılmadı)

**Kurulum**
- PPO, taklit yok. Ödül R2, γ = 1. G1, göz atma yok, k = 10, 2 eylem, §B3'teki gözlem.
- Tohumlar 0, 1, 2. Her biri en çok 300.000 **politika adımı**.
- Ara kayıtlar 50k / 100k / 200k / 300k.

**Ölçek**
- N4 rotalarında bölüm başına ~27,3 politika adımı ve adım başına 1,24 tık var.
- 300.000 adım yaklaşık 11.000 bölüm ve ~370.000 tık eder. Öğrenen politikanın oyun uzunluğu değişirse sayı da
  değişir.

**Süre tahmini**
- Kalibrasyon koşusu, BFS tanısı dahil, 8 işçide 800 bölümü ~35–50 s'de oynadı. Bu, tek süreçte bölüm başına
  ~0,3–0,5 s demek.
- Tek ortamla tohum başına yalnız ortam süresi ~1–1,5 saat; 8 paralel ortamla ~10–20 dakika.
- Üstüne ağ güncellemesi gelir.
- Üç tohum sırayla yaklaşık 1–4 saat. Ölçülmedi; tahmindir.

**PPO riskleri**
- **GAE ve uç durumlar.** Bütün uçlar `terminated`. GAE'de son adımın değeri 0 alınmalı.
  - `truncated` kullanılmamalı; aksi hâlde bütçe sonunda önyükleme olur.
  - Vektör ortamında kararsız görev atlamaları adım sayılmamalı.
- **Seyrek ödül.** Tek uç ödül ve ~27 adımlık bölümler: kredi ataması zor.
  - γ = 1 ve λ ≈ 0,95–1 ile varyans yüksek olacaktır.
  - d₀ = 2 görevleri kısa ve yüksek ödüllü olduğundan gradyanı baskılayabilir.
  - Ödül şekillendirme önerilmiyor.
- **Başlangıç politikası.** Eğitilmemiş bir politika ~%50 geçiş yapar. Bu, eşiğin %17'sinden çok hep a1'e
  yakındır: başarı yüksek, uzak SPL düşük. İlk ara kayıtlar bu yüzden kötü görünebilir.

**Veri ayrımı**
- **Eğitim.** Eğitim bölümü hedefleri; 200 kalibrasyon hedefi ve ara kayıt hedefleri hariç. Katman eşit görev
  akışı.
- **Ara kayıt kümesi** (taslak; çekilmedi). Doğrulama yarısı A'dan 200 hedef × 4 katman; üreteç `[0, 61]`.
  - Dışlananlar: seçim (800), pilot hedefleri ve sıralayıcıların erken durdurma havuzunun hedefleri.
  - Risk: erken durdurma havuzu (1.000 çift) aynı yarıdan, seçim ve pilot dışından çekildi. Çakışırsa N4'ün
    erken durdurmasında görülen hedeflerde RL − N4 karşılaştırması N4 lehine kayar.
  - Engelleme: havuzun hedefleri kayıtlı üreteciyle yeniden üretilir (`nav_rankers audit` bunu zaten yapıyor) ve
    çekimden önce hedef düzeyinde dışlanır. Çakışma sayısı 0 olarak kaydedilir; kalan hedef sayısı çekimden önce
    raporlanır.
  - Yarı A'da yeterli hedef kalmazsa yedek: eğitim bölümünden, sıralayıcıların 4.000 eğitim çiftinin hedefleri
    dışında bir çekim. O zaman eğitim akışından da çıkarılır.
- **Seçim kümesi.** Ara kayıt seçimi için kullanılmaz; bağımsız değil.

**Ara kayıt seçimi ve başarı koruması**
- **Kural.** Her tohumda, başarı farkı nokta tahmini ≥ −0,02 olan ara kayıtlar arasından en yüksek katman eşit
  SPL'li olan seçilir. Referans dondurulmuş N4; aynı 800 ara kayıt görevi.
- **Neden nokta tahmini.** 200 hedefte başarı farkının standart hatası ~1,0 pp. "Alt sınır ≥ −0,02" kuralı ancak
  başarı farkı ≥ 0 iken ~%50 geçer. SPL için kesin "alt sınır > 0" kuralının gücü: +0,03'te ~%62, +0,015'te ~%21.
  Bu güçler, eşik − N4 farkının hedef başına standart sapmasından (0,187) hesaplandı. Bu yüzden kesin sınır bu
  kümede karar kuralı olamaz.
- **Hiçbir ara kayıt uymazsa.** O tohum "başarısız" yazılır ve 300k ara kaydı değerlendirmeye taşınır. Hiçbir
  tohum gizlenmez ya da yenisiyle değiştirilmez.
- **Erken durdurma.** İlk koşuda yok; 300k sabit bütçe. Önceki taslaktaki "kuralın 0,02 altına iki kez düşerse
  dur" kuralını kaldırmayı öneriyorum. Ara kayıt sayısı az ve kural seçici yanlılık katar.
- **Tohumlar.** Değerlendirmede görev başına üç tohumun ortalaması alınır. Tohum bazlı sonuçlar ayrıca
  raporlanır.

**Onaylı v2 kuralları (aynen)**
- **Teyit (800 hedef).** Genel ΔSPL nokta tahmini > 0 ve başarı farkı nokta tahmini ≥ −0,02. Yalnız yön
  kontrolüdür.
- **Yeni nihai test (3.000 hedef).** Tek doğrulayıcı karar: RL − N4 SPL farkının %95 alt sınırı > 0 ve başarı
  farkının alt sınırı ≥ −0,02.
- **+0,03.** Pratik önem ve güç hedefi. "En az +0,03" iddiası yalnız alt sınır +0,03'ü aşarsa kurulur.
- **İkincil.** Uzak etki ve H, v2 sırasıyla ve Holm düzeltmesiyle.
- Bunların hiçbiri açılmadı.

**Ek bilimsel soru: RL basit kontrollerden fazlasını öğreniyor mu?** Birleşik geliştirme taslağı:

| İddia | Destekleyen karşılaştırma | Küme | Kural (taslak) |
|---|---|---|---|
| RL N4'ü geçer (birincil) | RL − N4 | Nihai test | v2 kuralı, aynen |
| RL eşik kuralından fazlasını öğrenir | RL − tam eşik | Ara kayıt (geliştirme); nihai testte betimsel | Geliştirme eşiği: ΔSPL nokta ≥ +0,015. Nihai testte yalnız aralıkla raporlanır, doğrulayıcı iddia yok |
| Kazanç ilk tıkla sınırlı değil | RL − ilk tık kontrolü | Aynı | Betimsel. Bu kontrol seçimdeki keşiften türedi (§A1–A3); doğrulayıcı karşılaştırma olamaz |
| Kazanç geçiş oranından gelmiyor | RL − rastgele (RL'nin kendi geçiş oranıyla, aynı tohum akışı) | Aynı | Betimsel |
| Hiçbir katman belirgin kaybetmiyor | Katman bazlı RL − N4 | Ara kayıt | Her katmanda nokta ≥ −0,01. Uyarı işaretidir, karar kuralı değil |
| Uzak görevlerde fayda | Uzak etki, H | Nihai test | v2 ikincil, Holm |

**Seçenekler**
- **Karıştırılmış özellikli PPO kontrolü.** Yalnız ayrı izinle eklenebilecek bir seçenek. Sinyalin politikaya
  gerçekten girip girmediğini ayırır; maliyeti bir PPO koşusu daha.
- **Tek karar kuralı ya da bağlamsal haydut.** Fırsat ilk tıkla sınırlı görünüyorsa daha ucuz bir alternatif:
  yalnız başlangıç sayfasında a0/a1 seçen bir model. İlk tıkta `lr_gap_a0_a1` AUC 0,769. Yeni kol başlatılmadı.

## Sorulara yanıtlar

**1. İlk tık sinyalinin kapsamı ve kalıcılığı.**
- Kapsam:
  - Seçimde oyunların %74'ü (2.364/3.200) başlangıçta anlaşmazlıkla başlıyor.
  - Bunların 797'si etiketlenebilir: etiketli kararların %4,5'i.
- İlk tıkta sinyal, seçim (n = 797):
  - a1 sırası AUC 0,709 [0,668; 0,745];
  - tahmin 0,647 [0,608; 0,687].
- Kalibrasyonda ilk tık (n = 196): 0,696 ve 0,667.
- Sinyal sonrasında hızla zayıflıyor:
  - seçim, n = 16.756: a1 sırası 0,540, tahmin 0,528;
  - kalibrasyonun yeni özelliklerinde en iyisi `lr_gap_a0_a1`: 0,590 (oyun ağırlıklı 0,657).

**2. Bilge'nin LambdaRank sırası oyun sonu SPL için de yararlı mı?**
- Tek adım doğruluğu için ilk tıkta açıkça yararlı: 0,709.
- Oyun sonu SPL'de yalnız a1 ikinci sıradayken:
  - rastgele kontrolün ilk tıkında +0,042 [+0,003; +0,085] (175 görev);
  - 3.–10. sırada −0,004 [−0,022; +0,013];
  - eşleşen tümünde +0,004 [−0,011; +0,020].
- d₀ = 2 (+0,120) ile d₀ ≥ 3 (−0,033) ayrımı yalnız tanısal.
- Yani tek adım sinyalinin çoğu oyun sonuna taşınmıyor. Taşınan kısım ikinci sıra ve yakın görevlerle sınırlı.

**3. Tam eşik, ilk tık kontrolüne ne ekliyor; uzak ve başarı maliyeti ne?**
- Ek kazanç:
  - SPL +0,0086 [−0,0017; +0,0191];
  - başarı +0,63 pp [−0,38; +1,56].
- Uzak etki +0,0038 [−0,010; +0,017]; H −0,0097 [−0,022; +0,002].
- Ek kazancın kaynağı d = 2–3 (+0,012 ve +0,015) ile her katmanda ortak kazanılan oyunlarda ~0,8–1,0 daha az
  tık.
- İlk tık kontrolünün kendisi:
  - N4'e göre +0,0107 [+0,0055; +0,0161];
  - rastgeleye göre −0,0003, yani rastgeleden ayırt edilemiyor;
  - uzak etkisi küçük ama negatif (−0,0010), H −0,023.
- Bütün geçiş kuralları H < 0 veriyor. Kazanç yakın görevlerde, uzak görevlerde yok.

**4. Yeni ortam eski oyunları üretiyor mu; testler yapıldı mı?**
- Evet:
  - kalibrasyonda üç politika × 800 görev, bütün alanlarda birebir; 120 doğrudan yolun 120'si aynı;
  - bağdaştırıcı sabit eylemlerle 1.600 oyunda aynı.
- Sıfır kararlı sayım (145; 108/28/8/1), indirim düzeltmesi (0,439329) ve d₀ bilgi sınırı ayrı testlerle
  doğrulandı.

**5. PPO için savunulabilir bir sıralı problem kalıyor mu?**
- **Evet, ama dar.**
- Destekleyen bulgular:
  - Sonraki kararlarda ölçülebilir sinyal var (0,59–0,66). Eşik kuralı bunu kullanmıyor: yalnız tahmin ve
    LambdaRank sırasını kullanıyor.
  - Tam eşiğin sonraki geçişleri ilk tıka ek +0,009 getiriyor.
  - Her görev için a0 ile a1'den iyisini seçen iyimser tavan 0,549. Bu, N4'e +0,108 alan bırakıyor.
- Beklenen katkı:
  - +0,03 hedefi için RL'nin 0,4706'ya ulaşması, yani eşik kuralını ~+0,011 geçmesi gerekir.
  - Basit kontroller N4'ten zaten +0,011 ile +0,019 kazanıyor.
- Zayıflatan bulgular:
  - İlk tık kontrolü kazancın yarısından fazlasını alıyor ve rastgeleden ayırt edilemiyor.
  - Tam eşik − ilk tık farkının aralığı sıfırı içeriyor.
  - Bütün geçiş politikaları uzak katmanlarda kazanç göstermiyor (H < 0). PPO'nun uzak görevlerde bir şey
    bulacağına dair kanıt yok.
  - Sonraki kararlardaki AUC'ler 0,52–0,60 düzeyinde.

## Dosyalar, komutlar ve kimlikler

**Kod ve testler**

| Dosya | Durum |
|---|---|
| `src/nav_env.py` | yeni |
| `src/nav_gym.py` | yeni |
| `src/nav_rl_prep.py` | yeni |
| `src/nav_rl_prep_report.py` | yeni |
| `src/nav_reward.py` | `terminal_return` eklendi |
| `src/nav_pre_rl_report.py` | ayrı düzeltilmiş alan ve yorum eklendi; eski alan aynen |
| `tests/test_nav_env.py` | yeni, 12 test |
| `tests/test_nav_rl_prep_report.py` | yeni, 3 test |
| `tests/test_nav_reward.py` | +1 regresyon testi |

**Belgeler**
- Bu rapor (yeni).
- `docs/2-navigasyon-v1/navigasyon-rl-oncesi.md` §3.4: düzeltme notu.
- `docs/README.md`: bağlantı.

**Çıktılar** (`data/interim/trwiki/20261001/nav/rl_prep_v1/`; hiçbir şeyin üzerine yazılmadı)

| Dosya | sha256 / not |
|---|---|
| `analysis_plan.md` / `.json` | `43ec07d0…` |
| `calibration/a0.npz` | `b76f95cf08844569` |
| `calibration/a1.npz` | `5e021f6c28156f04` |
| `calibration/threshold.npz` | `554e2698cd2e3098` |
| `calibration/first_click.npz` | `0c69d0fd82b4b61e` |
| `calibration/match.json` | `ec706c03f8145f7a` |
| `calibration/adapter_check.json` | — |
| `calibration/manifest.json` | — |
| `selection/first_click.npz` | `e2b476987e6f93ee` |
| `selection/manifest.json` | — |
| `report.json` | `1d9017ac938e2826` |
| `report_log.txt` | — |

`report_draft_run.json`, aynı raporun son kod düzenlemesinden önceki koşusudur. `meta` alanı dışında birebir aynı
olduğu doğrulandı.

**Komutlar** (`src/` içinden; 8 işçi; aynı anda tek ağır iş)

| Komut | Süre |
|---|---:|
| `python -m nav_rl_prep calibration` | 147 s |
| `python -m nav_rl_prep selection` | 136 s; ilk tık kontrolü, bir kez |
| `python -m nav_rl_prep_report` | 92 s |
| `python -m nav_rl_prep adapter` | 81 s |

**Kod kimliği**
- HEAD `7510f3b`; yeni dosyalar commit'lenmedi.
- Oyun koşularındaki sha256'lar:
  - `nav_rl_prep.py` `474eba5d`; `adapter` aşaması sonra eklendi, bu koşuda `1e0d6937`;
  - `nav_env.py` `f4e81d1a`, `nav_gym.py` `77c559f1`, `nav_game.py` `8d7bf47b`, `nav_pre_rl.py` `c963ab08`.
- Oyun kodu koşulardan sonra değişmedi. `nav_reward.py`'ye yalnız `terminal_return` eklendi (`43905639`);
  oyunlar onu kullanmaz.

**Sürümler ve tohumlar**
- Python 3.13.7, NumPy 2.5.4, SciPy 1.18.1, LightGBM 4.7.0, Gymnasium 1.4.0.
- Bootstrap: 0 (kontrastlar, 2.000), 11 (rastgele ilk tık, 4.000), 12 (AUC, 2.000).
- Yeni oyunlarda rastgelelik yok.

**Eğitimsiz ölçümler: 7 koşu, 8.000 oyun**
- Kalibrasyonda 4 politika × 800 = 3.200 (a0, a1 ve tam eşik eşleştirme için; ilk tık kontrolü).
- Bağdaştırıcı ile 2 × 800 = 1.600.
- Seçimde ilk tık kontrolü 3.200.
- Ayrıca 120 oyun eski motorla, yol karşılaştırması için.

> **Düzeltme (16 Aralık 2026).** İlk sürüm burada "6 koşu, 6.400 oyun" yazıyordu; toplam yanlış toplanmıştı.
> Doğrusu 4 × 800 + 2 × 800 + 3.200 = 8.000 oyun ve 120 eski motor yol kontrolü. Bu yalnız bir muhasebe
> düzeltmesidir; hiçbir analizin örneklem büyüklüğü değişmez.

> **Denetim düzeltmeleri (16 Aralık 2026, istem 07).** Kayıtlar yeniden oynatılmadan denetlendi
> (`nav/ppo_pilot_v1/audit_rl_prep_v1.json`; 6.400 kayıtlı oyun):
> - Eşleştirmedeki "R2 = SPL" alanı sabit `True` idi. Artık oyun bazında `nav_reward.r2` ve `nav_metrics.spl`
>   ile hesaplanıyor: sonluluk, boyut ve sayısal eşitlik.
> - Görev kimliği artık oyun numarasından değil, gerçek başlangıç ve hedeften (`task_id`) denetleniyor. Hedef,
>   d₀, benzersizlik ve sıra da karşılaştırılıyor.
> - Karar satırlarında `clicks` iki kez yazılmıştı. Yeni şemada bir kez var. Eski dosyalarda iki kopyanın aynı
>   olduğu doğrulandı.
>
> Sonuç: kalibrasyonda a0, a1 ve tam eşik (3 × 800), ilk tık kontrolü (800 kalibrasyon, 3.200 seçim) bütün
> alanlarda tutarlı. Yukarıdaki sonuçların hiçbiri değişmedi.

**Çalıştırılan testler** (filtreli değil, dosya listesiyle):
`tests/test_nav_env.py`, `test_nav_rl_prep_report.py`, `test_nav_reward.py`, `test_nav_pre_rl.py`,
`test_nav_pre_rl_report.py`, `test_nav_rankers_report.py`, `test_game.py`.
- Sonuç: 48 geçti.
- `ruff check src tests` temiz.
- Bu dosyalarda eğitim, model uydurma ya da veri dizini erişimi yok (önceden denetlendi).
- Tam takım ve `not slow` çalıştırılmadı. Eğitim testleri, örneğin `test_learning_steps.py`,
  `test_distance_models.py` ve `test_navigation_protocol.py::test_ranker_labels_…`, bilinçli olarak dışarıda.

**Atlanan ya da yapılmayanlar**
- Çoklu karşılaştırma düzeltmesi (keşif).
- Seçimde yeni özellik AUC'leri (yasak).
- Yakınlık tablosunda aralıklar (yalnız nokta).
- Ara kayıt kümesi çekimi ve erken durdurma havuzunun yeniden üretimi.
- Karıştırılmış özellikli kontrol.
- Vektör ortamı.
- Eğitim süresinin ölçümü (yalnız tahmin).

**Korunan dosyalar.** `pre_rl_v1/` altındaki bütün dosyalar ve manifest sha256'ları doğrulandı; değişmedi.
İzlenmeyen literatür belgesi ve PDF'e dokunulmadı.

## Senden beklenen kararlar

1. **Eğitime geçiş.** Teknik hazırlık HAZIR, bilimsel gerekçe KOŞULLU HAZIR. PPO pilotu (3 tohum × 300k)
   başlatılsın mı, yoksa önce tek karar / bağlamsal haydut alternatifi mi değerlendirilsin?
2. **Ara kayıt kümesi.** Doğrulama yarısı A'dan, erken durdurma hedefleri dışlanarak `[0, 61]` ile çekim
   onaylanıyor mu? Yarı A yetmezse eğitim bölümü yedeği kabul ediliyor mu?
3. **Ara kayıt kuralları.** Nokta tahminine dayalı başarı koruması, erken durdurmanın kaldırılması ve başarısız
   tohum kuralı onaylanıyor mu?
4. **Ek karşılaştırmalar.** RL − eşik ve RL − ilk tık karşılaştırmaları nihai testte yalnız betimsel mi kalsın,
   yoksa önceden kayıtlı ikincil hipotez olarak mı eklensin? v2'de değişiklik gerekir.
5. **Karıştırılmış özellikli PPO kontrolü** eklensin mi?
6. **Commit.** Yeni dosyalar yerel olarak commit'lensin mi?
