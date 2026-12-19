# Navigasyon: RL öncesi üç çalışma (pre_rl_v1)

Tarih: 16 Aralık 2026. Bu bir deney notudur. Protokol v2'nin (`navigasyon-protokolu.md`) kararlarını ve N4
referansını değiştirmez.

**Kapsam.**
- Seçim kümesinde (800 hedef × 4 katman = 3.200 oyun) alınan geliştirme bulguları.
- Eşik için ayrıca eğitim hedeflerinde bir kalibrasyon örneklemi.

**Yapılmayanlar.**
- Teyit kümesi, yeni test kümesi, arşiv testi ve 5. aşama nihai testi açılmadı.
- RL eğitimi, pilot, taklit, ince ayar, hiperparametre araması, eğitilen kontrol ya da yeni model yok.

**Oyun.** G1, geri dönüş yok, 100 tık, k = 10, göz atma yok. Sıralayıcı dondurulmuş N4 referansı `C_lambdarank`.

**Eylemler.**
- a0: listenin ilk adayı (N4).
- a1: aynı 10 aday içinde Bilge benzerliği en yüksek aday; eşitlikte C_lambdarank sırası korunur.

**Bilgi sınırı.** Politikalar yalnız ücretsiz bilgiyi görür. Gerçek BFS uzaklığı yalnız politika dışındaki tanı
kaydında kullanıldı.

**Belirsizlik.** Aralıklar keşif amaçlıdır: hedefler dört katmanlarıyla birlikte 2.000 kez yeniden örneklendi.
Başarı farkı yüzde puan (yp), SPL farkı mutlak birimdir.

## Karar tablosu

| Soru | Ölçüm ve belirsizlik | Sonuç |
|---|---|---|
| Bilge'nin yakın mesafe üstünlüğü k = 10 içinde korunuyor mu? | Aynı 800 d = 2 başlangıcında optimum ilk tık a1 279, a0 179: +0,125 [+0,090; +0,161]. Havuzda optimum bulunan durum 543/800; iki politikada aynı. d = 2 oyun SPL'si a1 − a0: +0,112 [+0,087; +0,139]. | **Evet.** Saf Bilge'nin bütün bağlantılardaki değeri (258/800) bile aşılıyor. Uzak katmanlarda tersine dönüyor: a1 − a0 SPL d = 4'te −0,045, d = 5+'da −0,036. |
| Tek eşik kuralı N4'ü ve rastgele geçişi geçiyor mu? | Kural − N4: SPL +0,019 [+0,007; +0,033], başarı +1,0 yp [−0,0; +2,0]. Kural − rastgele geçiş: SPL +0,008 [−0,003; +0,019], başarı +0,3 yp [−0,6; +1,2]. | **N4'ü geçiyor; rastgele geçişi belirgin biçimde geçmiyor.** Kazancın yarıdan fazlası anlaşmazlıkların yaklaşık %16'sında a1'e geçmekten geliyor (rastgele − N4: +0,011). Doğru anı seçmenin payı belirsiz. |
| Uzak görevlerde ve başarı oranında ne kaybediyoruz? | Kural − N4 SPL: d = 2 +0,079; d = 3 −0,008; d = 4 −0,004; d = 5+ +0,010. Uzak etki (Δ4 + Δ5+)/2 ≈ +0,003; H ≈ −0,033 (nokta tahmini). Başarıda kayıp yok (+1,0 yp). | **Kural uzak görevlerde neredeyse nötr; kazancı yakın görevlerde.** Hep a1'de başarı +4,0 yp [+2,3; +5,7] ama uzak katmanlarda SPL kaybı var. |
| Önerilen ödül SPL hedefiyle ne kadar uyumlu? | 14 kayıtlı politikanın sırası SPL sırasıyla karşılaştırıldı (Kendall τ). R1: 0,66; R3: 0,99; R2 = SPL. R1 hep a1'i en üste koyuyor, SPL kuralı. Elle örnek: R1 A için 0,89, B için 0,95; SPL A için 0,55, B için 0,40. | **R1 (mevcut öneri) uyumsuz;** başarıyı SPL'den çok ödüllendiriyor. Ana öneri R2 (uç SPL) ve bir başarı korumasıdır. d₀ kullanımı senin kararın. |
| RL'nin basit kuralın ötesinde öğrenebileceği somut karar ne? | d = 2 anlaşmazlıklarında yalnız a1 doğru 1.485, yalnız a0 doğru 733. Hangisinin doğru olduğunu tahmin göstergesi ayıramıyor (AUC 0,525). Görev başına geriye dönük en iyisini seçmek SPL'yi 0,549'a çıkarırdı; bu ulaşılamaz bir tanıdır. | **Anlaşmazlıkta a1'in ne zaman doğru olduğu.** Bunu ayıran gözlenebilir bir sinyal henüz gösterilmedi. |

**Son karar: KOŞULLU HAZIR** (§6). Yeni RL eğitimi, pilot, teyit ya da nihai test başlatılmadı.

## 0. Ön denetim ve kayıt sırası

- **Git.** Başlangıçta `074c41a` üzerinde temizdi. Yalnız kullanıcının iki izlenmeyen belgesi vardı; onlara
  dokunulmadı.
- **Referans.** `selection_eval.json`'dan doğrulandı:
  - `C_lambdarank`, SPL 0,4405784, başarı 2.495/3.200;
  - 800 hedef, her katmanda 800 oyun;
  - model sha256 `f02cecbb…cb094`;
  - değerlendirme manifestindeki 10 dosyanın özeti eşleşiyor.
- **Aşama 4 başlık modelinin özellik sırası** `FeatureBuilder` ile aynı: TF-IDF, çok dilli ve BERTurk başlık ve
  sayfa benzerlikleri, log derece, adım. Adım "o ana kadarki tık"tır; oyun motorunun sıralayıcılara verdiği değer.
- **Kayıt sırası.**
  1. Ön kayıt (`nav/pre_rl_v1/preregistration_2026-12-16.md`, sha256 `a17329fe…9e1f`) hiçbir yeni oyundan önce
     yazıldı ve özeti `preregistration.json`'a alındı (15:29). İçeriği: eylemler, eşik yöntemi, veri sınırları,
     ölçütler, eşitlik kuralları, karar mantığı.
  2. Kalibrasyon yalnız eğitim hedeflerinde yapıldı.
  3. Eşik ayrı bir kayıtla donduruldu (`threshold.json`, sha256 `837ca785…3da3`).
  4. Seçim kümesi ondan sonra oynatıldı.
- **Uyum denetimi.** Hep a0, `rankers_v1` değerlendirmesini birebir yeniden üretti: görev, başarı, tık, karar
  sayısı ve her kararın d'si.
- **Yükleyici.** Seçim kümesi yalnız `load_development_set("selection")` ile yüklendi.
- **Yan etkiler.** Model yükleyicileri (`training.load_trained`, `load_texts`) dosya yazmıyor.
- **Açılmayan dosyalar.** Kalibrasyonun ayrıklık denetiminde 5. aşamanın değerlendirme ve test çift dosyaları
  açılmadı; yalnız RL eğitim havuzuyla karşılaştırıldı.

## 1. Aynı ilk 10 içinde Bilge yeniden sıralaması

### 1.1 Aynı başlangıç durumları

Her politikanın ilk kararı aynı durumda. Optimum: bir tık yaklaştıran aday; birden çok olabilir.

| Başlangıç d | a0 doğru | a1 doğru | İkisi | Yalnız a0 | Yalnız a1 | İkisi de yanlış | Havuzda optimum | a1 − a0 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 179 | **279** | 124 | 55 | 155 | 466 | 543 | **+0,125 [+0,090; +0,161]** |
| 3 | **440** | 252 | 203 | 237 | 49 | 311 | 687 | −0,235 [−0,273; −0,196] |
| 4 | **685** | 512 | 481 | 204 | 31 | 84 | 776 | −0,216 [−0,250; −0,183] |
| 5+ | **789** | 729 | 726 | 63 | 3 | 8 | 799 | −0,075 [−0,095; −0,056] |

- Havuz (Recall@10) iki politikada birebir aynı (`same_first_pool_a0_a1`). Beklenen değerler tuttu: a0 179/800,
  optimumlu havuz 543/800.
- Saf Bilge, bütün bağlantıları sıralayan ikinci paket kaydında d = 2'de 258/800 idi. C_lambdarank'in ilk 10'u
  içindeki Bilge sıralaması 279 ile bunu aşıyor. İlk 10 süzgeci Bilge'nin yakın mesafe üstünlüğünü bozmuyor, biraz
  artırıyor.
- d ≥ 3'te ilk hamlede yaklaştırma oranında a0 açıkça önde.

### 1.2 Tam oyunlar

| Politika | Katman eşit SPL | Başarı | 4/4 kayıp hedef | Bütçe kaybı |
|---|---:|---:|---:|---:|
| Hep a0 (N4) | 0,4406 | 0,7797 | 163 | 705 |
| Hep a1 | 0,4431 | **0,8200** | **119** | **576** |
| Eşik kuralı (τ = 2,630) | **0,4599** | 0,7897 | 142 | 673 |
| Rastgele geçiş (3 tohum) | 0,4530 / 0,4488 / 0,4529 | 0,789 / 0,784 / 0,787 | — | — |

Katmanlara göre ayrıntı (başarı / SPL / en kısa yol oranı / kazanılanlarda ≤ 1 fazla tık):

| d | Hep a0 | Hep a1 | Eşik kuralı |
|---|---|---|---|
| 2 | 0,792 / 0,416 / 0,224 / 0,467 | 0,835 / **0,528** / 0,349 / 0,566 | 0,802 / 0,495 / 0,316 / 0,551 |
| 3 | 0,774 / **0,425** / 0,211 / 0,444 | 0,823 / 0,404 / 0,136 / 0,296 | 0,790 / 0,417 / 0,171 / 0,372 |
| 4 | 0,774 / **0,453** / 0,229 / 0,431 | 0,804 / 0,409 / 0,101 / 0,272 | 0,781 / 0,449 / 0,184 / 0,397 |
| 5+ | 0,779 / 0,469 / 0,185 / 0,443 | 0,819 / 0,432 / 0,095 / 0,241 | 0,785 / **0,478** / 0,181 / 0,420 |

Eşleştirilmiş farklar (aynı görevler):

| Fark | SPL | Başarı (yp) | SPL d=2 / 3 / 4 / 5+ |
|---|---|---|---|
| a1 − a0 | +0,003 [−0,014; +0,019] | **+4,03 [+2,28; +5,72]** | +0,112 / −0,021 / −0,045 / −0,036 |
| Kural − a0 | **+0,019 [+0,007; +0,033]** | +1,00 [−0,00; +2,00] | +0,079 / −0,008 / −0,004 / +0,010 |
| Kural − a1 | +0,017 [+0,006; +0,027] | −3,03 [−4,62; −1,50] | −0,033 / +0,014 / +0,041 / +0,046 |
| Rastgele − a0 | +0,011 [+0,007; +0,015] | +0,69 [−0,15; +1,51] | +0,023 / +0,011 / +0,005 / +0,005 |
| Kural − rastgele | +0,008 [−0,003; +0,019] | +0,31 [−0,59; +1,19] | +0,056 / −0,018 / −0,009 / +0,004 |

Ortak kazanılan oyunlarda tık farkı (d = 2 / 3 / 4 / 5+):
- a1 − a0: −4,27 / −1,83 / −1,02 / −0,85;
- kural − a0: −2,31 / −0,82 / −0,76 / −0,77.

**Ölçütler farklı yönleri gösteriyor.**
- Son yaklaşmada doğru seçim (d = 2, en az iki tık kalmışken, oyun ağırlıklı):
  - a1 0,526, kural 0,494, rastgele 0,466–0,471, a0 0,455.
- Başarıda en iyisi a1 (0,820).
- SPL'de en iyisi kural (0,460); a1 SPL'de N4'ten ayırt edilemiyor.
- a1 daha çok oyunu kazanıyor ama uzak oyunları uzatıyor: kazanılanlarda en kısa yol oranı d = 5+'da 0,116.

### 1.3 Aynı karar durumlarında a0 ve a1 (N4'ün kendi rotaları)

Kapsam: 105.722 karar, 3.200 oyun. Başlangıç d'si ile karar anındaki d ayrı tutuldu. Örneğin d = 5+ başlayan
oyunlarda 3.893 karar d = 2'de verildi; d = 2 başlayanlarda 12.174 karar d = 3'te.

| Kararlar | Durum | Anlaşmazlık oranı (durum / oyun ağ.) | Anlaşmazlıkta yalnız a0 / yalnız a1 / ikisi / hiçbiri | Havuzda optimum yok |
|---|---:|---|---|---:|
| d = 2, ilk hamle | 800 | 0,780 / 0,780 | 55 / 155 / 27 / 387 | 216 |
| d = 2, sonraki | 15.093 | 0,776 / 0,640 | 680 / 1.334 / 394 / 9.302 | 7.341 |
| Son yaklaşma (d = 2, ≥ 2 tık kalmış) | 15.847 | 0,776 / 0,649 | 733 / 1.485 / 421 / 9.660 | 7.535 |
| d ≥ 3, ilk hamle | 2.400 | 0,725 / 0,725 | 504 / 83 / 814 / 339 | 110 |
| d ≥ 3, sonraki | 87.429 | 0,840 / 0,809 | 8.608 / 6.134 / 4.350 / 54.314 | 34.062 |

Doğruluk oranları:

| Kararlar | Ağırlık | a0 doğru | a1 doğru | En az biri doğru |
|---|---|---:|---:|---:|
| d = 2 | Durum | 0,157 | 0,205 | 0,251 |
| d = 2 | Oyun | 0,455 | 0,442 | 0,550 |
| d ≥ 3 | Durum | 0,195 | 0,162 | 0,264 |
| d ≥ 3 | Oyun | 0,550 | 0,407 | 0,610 |

- Anlaşmazlıkların çoğunda iki eylem de yanlış: 87.480 anlaşmazlığın 64.342'si.
- 41.729 anlaşmazlıkta havuzda optimum bağlantı hiç yok. Bunu hiçbir a0/a1 politikası çözemez; aday üretimi
  sorunudur.
- Durum ağırlıklı sonuçlar uzun kayıp oyunların çok sayıdaki kararından etkileniyor. Oyun ağırlıklı oranlar bu
  yüzden yüksek.

### 1.4 İyimser tanılar (politika değildir)

- **Görev başına geriye dönük en iyi sabit politika** (a0 ya da a1): SPL 0,549, başarı 0,840.
- **Aynı durumda iki eylemden en az birinin doğru olma oranı:** durum ağırlıklı 0,262, oyun ağırlıklı 0,565.
- Bunlar uygulanabilir değildir ve durum bazlı geçiş politikaları için kanıtlanmış üst sınır da değildir. Tek
  adımda yaklaşma uzun vadeli kazancın kanıtı değildir.

## 2. Basit bir geçiş kuralı yeterli mi?

### 2.1 Gösterge

**AUC 0,741'in kaynağı doğrulandı.**
- Model: Aşama 4 başlık regresyon modeli (`models/title.txt`, `ModelInformation`).
- Kararlar: ikinci paketteki hiç göz atmayan ajanın d ≥ 2 olan 112.634 kararı.
- Puan: ilk adayın `title_scores` değeri, yani −tahmini kalan mesafe.
- Pozitif sınıf: d = 2. AUC > 0,5, d = 2 sayfalarında ilk aday için tahmin edilen kalan mesafenin daha küçük
  olduğu anlamına gelir.
- Bu değer başka bir ajanın rotalarına aitti. Yeni rotalarda yeniden ölçüldü.

**Kuralın göstergesi.** Aynı modelin C_lambdarank listesindeki a0 adayına verdiği tahmini kalan mesafe; işaret bir
kez çevrildi. Kural: a0 ≠ a1 ve tahmin ≤ τ ise a1.

### 2.2 Eşik, yalnız eğitim hedeflerinde

**Kalibrasyon örneklemi.**
- 200 eğitim hedefi × 4 katman × 1 çift, üreteç `[0, 60]`, sha256 `7d9947cd…13b7`.
- Seçim, doğrulama ve test hedefleriyle kesişim 0. 5. aşamanın RL eğitim havuzuyla ortak çift 0.
- C_lambdarank'in eğitim çiftleri de eğitim hedeflerinden geldiği için bu örneklem bağımsız doğrulama değildir.
- Gelecekteki RL eğitim çiftleri bu 800 çifti dışlamalı. Ara kayıt seçimi başka hedeflerde yapılmalı (§6).

**Aday eşikler.** Hep a0'ın 22.728 anlaşmazlık kararındaki tahminin %10–90 yüzdelikleri: 2,630 / 2,864 / 3,079 /
3,209 / 3,294.

| Kalibrasyon politikası | Katman eşit SPL | Başarı | Geçiş / anlaşmazlık |
|---|---:|---:|---|
| Hep a0 | 0,4244 | 0,751 | 0 |
| Hep a1 | 0,4221 | 0,825 | 21.909 / 21.909 |
| τ = 2,630 (%10) | **0,4434** | 0,760 | 3.563 / 22.172 (0,161) |
| τ = 2,864 (%25) | 0,4403 | 0,774 | 8.994 / 22.442 |
| τ = 3,079 (%50) | 0,4323 | 0,796 | 17.028 / 22.297 |
| τ = 3,209 (%75) | 0,4290 | 0,819 | 20.490 / 21.695 |
| τ = 3,294 (%90) | 0,4277 | 0,820 | 21.288 / 21.803 |

- Beş eşiğin hepsi başarı koşulunu sağladı: hiçbiri a0'ın altında kalmadı.
- En yüksek SPL τ = 2,630'da. Eşitlik yok. **τ = 2,630 donduruldu.**
- Rastgele kontrolün olasılığı bu kuralın kalibrasyondaki geçiş oranı: p = 0,161.
- Bulgu: τ büyüdükçe başarı artıyor, SPL düşüyor. Aynı ödünleşim seçim kümesinde de görüldü.

### 2.3 Seçimde dondurulmuş kural

- Kural − N4: SPL **+0,019 [+0,007; +0,033]**, başarı +1,0 yp [−0,0; +2,0].
- Protokol §6'daki birincil kuralın biçimi bu geliştirme sonucuna uygulanırsa: SPL alt sınırı > 0 ve başarı alt
  sınırı ≥ −2 yp sağlanıyor. Ancak bu bir teyit değildir. Kural iki sıralayıcı kullandığı için N4 adayı da
  değildir; N4 referansı değişmiyor.
- +0,03 pratik önem hedefinin altında kalıyor.
- Kural seçimde anlaşmazlıkların %16,9'unda geçti (14.195 / 84.223); kalibrasyondaki %16,1'e yakın. Rastgele kontrol
  %16'da geçti.

### 2.4 Geçiş gerçekten doğru anda mı?

**Kural ile rastgele geçiş farkı belirsiz:** SPL +0,008 [−0,003; +0,019]. Rastgele geçişin kendisi N4'ü +0,011
[+0,007; +0,015] geçiyor.
- Kazancın büyük kısmı, ara sıra Bilge'nin seçimine geçmekten geliyor.
- Zamanlamanın katkısı d = 2'de belirgin: kural − rastgele +0,056 [+0,036; +0,076].
- Ama d = 3'te zarar veriyor: −0,018 [−0,034; −0,001].

**Yakınlık gücü** (N4'ün seçim rotaları; puan = −tahmin; pozitif = d = 2):

| Kararlar | Sayı | d = 2 payı | AUC |
|---|---:|---:|---:|
| Hepsi | 105.722 | 0,150 | 0,750 |
| Anlaşmazlıklar | 87.480 | 0,141 | 0,741 |
| Hepsi, oyun ağırlıklı | — | — | 0,846 |
| İlk 20 adım | 35.400 | 0,262 | 0,751 |
| Kazanılan oyunlar | 35.222 | 0,302 | 0,760 |
| Kaybedilen oyunlar | 70.500 | 0,074 | 0,655 |

Uzun kayıp oyunların çok sayıdaki kararı durum ağırlıklı AUC'yi düşürüyor: oyun ağırlıklı değer 0,846, kayıp
oyunlarda 0,655.

**a1'in daha iyi olduğu kararları tanıma gücü.** Yalnız birinin doğru olduğu 17.553 anlaşmazlıkta "yalnız a1 doğru"
ile "yalnız a0 doğru" ayrımının AUC'si **0,525**.
- Gösterge, sayfanın hedefe yakın olduğunu orta düzeyde kestiriyor.
- Ama o anda hangi eylemin doğru olduğunu neredeyse hiç kestiremiyor.
- Bu, kuralın neden rastgele geçişi belirgin biçimde geçemediğini açıklıyor.

## 3. Ödül fonksiyonunun matematiksel denetimi

Kod: `src/nav_reward.py`, testler `tests/test_nav_reward.py`. Eğitim, ortam bağlantısı ya da ağ güncellemesi yok.

**Gösterim.** S başarı, d₀ başlangıç çiftinin gerçek uzaklığı, L otomatik hedef tıkı dahil bütün tıklar.
γ = 1 için bölüm getirileri:

- **R1 = S − 0,01·L.** Her tık −0,01; başarı +1, son tıkla aynı geçişte. Otomatik hedef tıkı da −0,01 öder; o geçiş
  +0,99 alır.
  - Erken çıkmaz yalnız tık bedelini öder. Örnek: 4 tıkta çıkmaz −0,04; bütçe kaybı −1,00. R1 erken bitirmeyi
    uzun kayba tercih ettirir.
  - Kayıpları bütçe kaybı gibi saymak (S − 0,01·(S·L + (1−S)·100)) eski bilgi maliyeti ortamının kuralıydı. Bu,
    ayrı bir ödüldür ve fark ettirmeden taşınmamalı.
  - G1 seçim oyunlarında çıkmaz kaybı olmadığı için iki biçim aynı sonucu veriyor. İkinci paketin saf Bilge
    ajanında küçük bir fark var (0,4414 / 0,4393).
  - Her kazanç her kayıptan üstündür: en kötü kazanç 0,00, en iyi kayıp −0,01.
- **R2 = S·d₀ / max(d₀, L)** (uç SPL). Seyrek ödüldür; d₀'ı ödül hesabında gerektirir.
- **R3 = S / max(1, L).** d₀ kullanmaz.
  - Tek bir görevde R2 = d₀·R3. İki ödül bir görevin sonuçlarını aynı sıraya koyar; yalnız görevleri farklı
    ağırlıklandırır.
  - R3 kısa görevleri fazla ağırlıklandırır: optimum d₀ = 2 oyunu 0,5, d₀ = 5 oyunu 0,2 alır.
  - Başarısızlıkta R2 ve R3 sıfırdır; uzun kayıp ile erken kayıp arasında ayrım yapmazlar.

### 3.1 R1 ile SPL farklı politika seçebilir

Örnek: iki görev, d₀ = 2; iki politika da iki görevi kazanıyor.

| Politika | Yollar | Ortalama R1 | Ortalama SPL |
|---|---|---:|---:|
| A | 2 ve 20 | (0,98 + 0,80)/2 = **0,89** | (1 + 0,1)/2 = **0,55** |
| B | 5 ve 5 | **0,95** | **0,40** |

R1 B'yi, SPL A'yı seçer. R1 uzunlukta doğrusal; SPL 1/L ile dışbükey. Bu yüzden risk tutumları farklı.

**Başarı ödünleşimi.** d₀ = 2'de iki politika:
- P: %60 optimum kazanç, gerisi bütçe kaybı. SPL 0,60; R1 0,188.
- Q: her oyunu 4 tıkta kazanıyor. SPL 0,50; R1 0,96.

SPL başarıdan vazgeçebilir; R1 burada vazgeçmez. **R2 tek başına başarı kaybı sınırını garanti etmez.**

### 3.2 Elle doğrulanabilir oyunlar (d₀ = 3)

| Oyun | R1 | R1, kayıp = bütçe | R2 (SPL) | R3 |
|---|---:|---:|---:|---:|
| Optimum (3 tık) | 0,97 | 0,97 | 1,000 | 0,333 |
| Uzun kazanç (40 tık) | 0,60 | 0,60 | 0,075 | 0,025 |
| Son izinli tıkta kazanç (100) | 0,00 | 0,00 | 0,030 | 0,010 |
| Erken çıkmaz (4 tık) | −0,04 | −1,00 | 0 | 0 |
| 100 tıkta kayıp | −1,00 | −1,00 | 0 | 0 |

### 3.3 Kayıtlı politikaların yeniden puanlanması (seçim kümesi, katman eşit)

14 politika: ikinci paketin 3 ajanı, 9 sıralayıcı, hep a1 ve eşik kuralı.

| Ödül | En iyi üç | Kendall τ (SPL sırasına göre) |
|---|---|---:|
| R2 (SPL) | kural 0,460, a1 0,443, C_lambdarank 0,441 | 1,00 |
| R3 | kural, a1, C_lambdarank | 0,99 |
| R1 | **a1 0,526**, kural 0,469, C_lambdarank 0,442 | 0,66 |
| Başarı | a1, kural, saf Bilge | 0,62 |

- R1 saf Bilge'yi (SPL 0,363) dördüncü sıraya, B ve C regresyonlarının üstüne koyuyor.
- Katmanlara göre R1, d = 2'de 0,483 (C_lambdarank) ile 0,597 (a1) arasında. Hep a1 R1'de her katmanda önde, SPL'de
  yalnız d = 2'de.
- Bu analiz ödül hedeflerini karşılaştırır. Hangi ödülle daha iyi öğrenileceğini kanıtlamaz.

### 3.4 γ, otomatik tıklar ve bütçe sonu

**Geçişler.** Politika yalnız anlaşmazlıkta karar verir. Anlaşmalar ve otomatik hedef tıkı politika adımı
oluşturmaz; tıkları içinde bulundukları geçişe yazılır.
- γ = 1'de getiri gruplamadan bağımsız (test edildi).
- γ < 1'de iskonto tıkları değil politika adımlarını sayar. Aynı oyun farklı gruplanırsa farklı getiri alır
  (test edildi).

**γ = 0,999 ile örnekler.**
- 100 tıkta kayıp: R1 −1,00 yerine −0,952.
- Son izinli tıkta kazanç: R1 0,00 yerine −0,045.
- N4 oyunlarında R2: 0,4406 yerine 0,4387.

> **Düzeltme (16 Aralık 2026).** Yukarıdaki 0,4387, iskontoyu `NavResult.decisions` ile hesapladı. Bu alan bütün
> ileri seçimleri sayar, anlaşmalar dahil; yani "ileri seçim sayısı" tanımına aittir.
> - Bu bölümün kendi tanımına göre politika adımı yalnız anlaşmazlıklardır. O tanımla değer **0,439329**
>   (γ = 1'de 0,440578).
> - `pre_rl_v1/report.json` değiştirilmedi; eski değer orada `r2_gamma0999` adıyla duruyor.
> - Düzeltilmiş değerin yerleri:
>   - `rl_prep_v1/report.json` → `B1_gamma.r2_gamma0999_policy_steps`;
>   - `nav_pre_rl_report`'un sonraki çalıştırmaları için ayrı alan `r2_gamma0999_policy_steps`;
>   - [navigasyon-rl-son-hazirlik.md](navigasyon-rl-son-hazirlik.md) §B1.
> - Öneri değişmez: γ = 1.

Fark küçük ama kuralları gruplamaya bağlıyor ve bütçeyle zaten sınırlı bir oyunda ek bir uzunluk cezası getiriyor.
**Öneri γ = 1.**

**Gelecekteki uygulama için test planı.**
1. Bütçe bitişi `terminated` sayılmalı, `truncated` değil. 100. tıktan sonra değer önyüklemesi yapılmamalı. Test:
   son geçişin hedef değeri yalnız ödüldür.
2. Gözlem kalan bütçeyi içermeli. Bütçe bir durum değişkenidir, zaman sınırı değil.
3. Anlaşma ve otomatik hedef tıkı için ek politika adımı ve ek ödül oluşmamalı. Test: bir oyunun geçiş ödülleri
   toplamı formüle eşit; politika adımı sayısı anlaşmazlık sayısına eşit.
4. d₀ yalnız uç ödül hesabında bulunmalı. Test: gözlem, eylem maskesi ve politika girdisi d₀ değişince birebir
   aynı kalır.
5. Son izinli tıkta kazanç başarı sayılmalı. Kayıpta R2/R3 sıfır, R1 −0,01·L olmalı.

### 3.5 Ödül önerisi

- **Ana ödül: R2 (uç SPL), γ = 1.**
  - Eğitim görevleri dört katmandan eşit sayıda çekilir. Böylece beklenen getiri katman eşit SPL ile aynı hedefe
    gider.
  - Başarı ayrıca korunur: ara kayıt seçiminde ve nihai değerlendirmede, protokol §6'daki başarı koşulu aynen
    uygulanır (başarı farkının alt sınırı ≥ −2 yp).
- **Alternatif: R3**, d₀ kullanılmasına izin verilmezse.
  - SPL sırasıyla neredeyse aynı (τ 0,99), ama d = 2 görevlerini d = 5'e göre 2,5 kat ağırlıklandırır.
  - Bunun için katman ağırlıkları ödüle değil örneklemeye konmalı.
- **R1 önerilmiyor.** SPL ile sırası en çok ayrışan ödül (τ 0,66); başarıyı SPL'den çok ödüllendiriyor.
- **Senin kararın.** R2, d₀'ın (başlangıç çiftinin önceden hesaplanmış BFS uzaklığı) **yalnız eğitim sırasında
  uç ödülü hesaplamak için** kullanılmasını gerektirir.
  - d₀ hiçbir gözleme, maskeye, model girdisine ya da karar mekanizmasına girmez.
  - Bu, gerçek uzaklığın yalnız değerlendirmede kullanıldığı önceki öneriden farklı bir eğitim varsayımıdır.
  - Bilimsel karşılaştırılabilirlik: N4 ve kural d₀ görmeden kuruldu; RL politikası da d₀ görmez. Yalnız eğitim
    sinyali onu kullanır.
  - Uygulama maliyeti düşüktür: çift dosyalarında d₀ zaten var.

## 4. Karar mantığı

Ön kayıttaki iki koşul (navigasyon-karar.md §8) sağlandı:
1. a1, d = 2 başlangıçlarında optimum ilk tercihte a0'ı geçiyor: 279'a karşı 179, aralık sıfırı dışlıyor.
2. Dondurulmuş kural seçimde SPL'de N4'ü geçiyor: +0,019, aralık sıfırı dışlıyor.

Ama:
- **Basit bir kural yeterli olabilir.** Kural, rastgele geçişi belirgin biçimde geçemiyor. Göstergesi a1'in doğru
  olduğu anları tanıyamıyor (AUC 0,525).
- Kazanç yalnız yakın görevlerde. Uzak etki ≈ 0, H ≈ −0,033. +0,03 pratik önem hedefinin altında.
- **Başarı ile SPL ödünleşimi gerçek.** a1 başarıyı +4 yp artırıyor, uzak SPL'yi düşürüyor. RL'nin hangi yöne
  gideceğini ödül belirler.
- **Havuz sınırı.** Anlaşmazlıkların yarısına yakınında optimum bağlantı ilk 10'da hiç yok. İkili eylem bu kayıpları
  çözemez.

**Gelecekteki karşılaştırma.** Bir RL politikası iki şeyle ayrı ayrı karşılaştırılmalı:
- dondurulmuş N4 (protokol §6 birincil kuralı aynen);
- dondurulmuş eşik kuralı ve aynı geçiş oranındaki rastgele kontrol.

"RL'nin katkısı" ancak kuralı da geçerse kurulabilir. N4 referansı geriye dönük değiştirilmez.

Bu sonuç, bütün RL yaklaşımları için bir imkânsızlık kanıtı değildir. Yalnız bu ikili eylem ve tek göstergeyle
ölçülen fırsatı tanımlar.

## 5. Gelecekteki deney taslağı (onaylanmamış)

- **Eylem ve gözlem.** İkili a0/a1; anlaşmada politika adımı yok. Gözlem yalnız ücretsiz bilgi:
  - Aşama 4 kalan mesafe tahmini;
  - C_lambdarank puan farkları; a0 ile a1'in Bilge benzerlikleri ve farkları;
  - a0'ın Bilge sırası, a1'in C_lambdarank sırası;
  - adım ve kalan bütçe; bağlantı sayısı.
- **Ödül.** R2, γ = 1 (onayına bağlı; alternatif R3). Başarı koruması ara kayıt seçiminde.
- **Veri ayrımı.**
  - Eğitim: eğitim hedefleri, kalibrasyonun 200 hedefi hariç; katmanlardan eşit örnekleme.
  - Ara kayıt seçimi: doğrulama yarısı A'nın seçim ve pilot dışındaki hedeflerinden yeni bir 200 × 4 çekim
    (üreteç `[0, 61]`). Sıralayıcıların erken durdurma havuzu buradan çekilmişti; bu belgelenmeli.
  - Seçim kümesi yalnız son geliştirme ölçümü içindir. Teyit ancak ayrı onayla.
- **Tohumlar.** 3 eğitim tohumu (0, 1, 2); değerlendirmede görev başına önce tohum ortalaması.
- **Erken durdurma.**
  - En çok 300.000 adım; ara kayıtlar 50k / 100k / 200k / 300k.
  - Ara kayıt, başarı koşulunu sağlayanlar içinde katman eşit SPL'ye göre seçilir.
  - İki ardışık ara kayıtta SPL dondurulmuş kuralın 0,02 altına düşerse o tohum durdurulur.
- **Kontroller.**
  - Dondurulmuş kural ve rastgele geçiş: eğitimsiz, hazır.
  - Özellikleri karıştırılmış PPO kontrolü: eğitim gerektirir; ayrıca onaylanmalı. Bu çalışmada çalıştırılmadı.
- **Başarı ölçütü taslağı** (+0,015, katman başına −0,01 ve negatif kontrol maddeleri onaylanmamış taslaktır):
  - RL − N4 için protokol §6 birincil kuralı;
  - ek olarak RL − kural SPL farkının alt sınırı > 0 ve RL − rastgele farkının alt sınırı > 0.
- **Tahmini süre** (bu çalışmanın ölçümlerine dayanan bir tahmin):
  - Seçimde eşik kuralı 100.115 kararı 98 saniyede oynadı (8 işçi); işçi başına yaklaşık 128 karar/s.
  - 300k adım, 4 ortamla yaklaşık 10 dakika ortam süresi. 5. aşamadaki PPO yüküyle (300k adım 18–22 dakika)
    birlikte tohum başına yaklaşık 25–35 dakika.
  - 3 tohum, ikişer paralel: yaklaşık 1–1,5 saat.
  - Ara kayıt ölçümleri yaklaşık 5 dakika, seçim ölçümleri yaklaşık 5 dakika. **Toplam yaklaşık 1,5–2 saat.**

## 6. Son karar: **KOŞULLU HAZIR**

Ön kayıtlı iki geçit sağlandı, bu yüzden HAZIR DEĞİL değil. Ama RL'nin kuralın ötesinde öğrenebileceği tek somut
karar şu: "anlaşmazlıkta a1 ne zaman doğru". Bunu ayıran bir gözlenebilir sinyal henüz gösterilmedi (AUC 0,525). Bu
yüzden HAZIR değil.

Eğitimden önce gereken koşullar; her biri senin onayını bekliyor:

1. **Ödül bilgisi kararı.** R2 için d₀'ın yalnız eğitimdeki uç ödülde kullanılmasına izin verilmesi. Verilmezse
   alternatif R3.
2. **Karşılaştırma kuralı.** RL'nin N4'e ek olarak dondurulmuş kurala ve rastgele kontrole karşı önceden kayıtlı
   ölçütlerle sınanması (§5).
3. **Eğitimsiz bir sinyal denetimi** (önerilir, ayrı onay ister). §5'teki gözlem özellikleri kalibrasyon rotalarında
   kaydedilir. "Yalnız a1 doğru / yalnız a0 doğru" ayrımı için AUC'leri ölçülür.
   - Hiçbiri anlamlı ölçüde 0,5'in üstüne çıkmazsa (örneğin 0,55'i geçmezse) PPO deneyi için karar **HAZIR
     DEĞİL**'e döner. Sonuç "denetimli sıralayıcı + basit kural yeterli" olur.
   - Bu denetim yeni model eğitmez. Kalibrasyon rotalarında ek kayıtla yaklaşık 3 dakika sürer.

## 7. Yeniden üretme, dosyalar ve eksikler

```
cd src
python -m nav_pre_rl register      # ön kayıt özeti (bir kez)
python -m nav_pre_rl calibrate     # 182 s: eğitim hedeflerinde a0, a1, 5 eşik; τ dondurulur
python -m nav_pre_rl selection     # 591 s: a0 (uyum denetimi), a1, kural, rastgele × 3
python -m nav_pre_rl_report        # 20 s: report.json (analizler ve ödül denetimi)
```

**Çıktılar** (`data/interim/trwiki/20261001/nav/pre_rl_v1/`):
- `preregistration_2026-12-16.md` ve `preregistration.json` (sha256 `a17329fe…9e1f`; git `074c41a`; kod özetleri).
- `calibration/`: çiftler (`7d9947cd…`), oyunlar, kararlar, `draw_report.json`, `manifest.json`.
- `threshold.json` (sha256 `837ca785…3da3`).
- `selection/`: 6 koşunun oyun ve karar kayıtları, `manifest.json`.
- `report.json` (sha256 `e03386bc…7a27`).
- Manifestler girdi dosyalarının SHA-256'sını, parametreleri, sürümleri, komutu, süreyi, git başını ve commit
  edilmemiş kod dosyalarının özetlerini içerir.

**Kod ve testler.**
- `src/nav_pre_rl.py`: politikalar, kayıt, kalibrasyon, seçim.
- `src/nav_pre_rl_report.py`: analizler.
- `src/nav_reward.py`: ödül denetimi.
- `tests/test_nav_pre_rl.py` (4), `tests/test_nav_pre_rl_report.py` (4), `tests/test_nav_reward.py` (5).

**Eksik kalan kanıtlar.**
- Kural ile rastgele kontrol arasındaki fark belirsiz.
- a1'in doğru olduğu anları tanıyan sinyal ölçülmedi; §6, koşul 3.
- Uzak etki ve H için yalnız nokta tahmini verildi.
- Kalibrasyon bağımsız doğrulama değildir.
- Ödül analizi öğrenilebilirliği kanıtlamaz.

## 8. Onay bekleyen maddeler

1. R2 ödülü için d₀'ın yalnız eğitimdeki uç ödülde kullanılması (ya da R3).
2. RL'nin N4'e ek olarak dondurulmuş kural ve rastgele kontrolle karşılaştırılması ve §5'teki ölçüt taslağı.
3. Eğitimsiz sinyal denetimi (§6, koşul 3).
4. Özellikleri karıştırılmış PPO kontrolünün bir eğitim olarak yapılması.
5. Veri ayrımı ve ara kayıt seçimi için yeni çekim (üreteç `[0, 61]`).
6. Erken durdurma ve tohum planı.
7. Herhangi bir RL eğitimi, pilot, teyit ya da nihai test. Hiçbiri başlatılmadı.
