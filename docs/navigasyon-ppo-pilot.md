# Navigasyon PPO pilotu (istem 07): seçim kümesi sonuçları

17 Aralık 2026. Ön kayıt: `nav/ppo_pilot_v1/preregistration.md` (SHA-256 `43c476f4…`, 16 Aralık 2026 22:58).
Protokol eki: [navigasyon-protokolu.md](navigasyon-protokolu.md), Ek v2.1.

Bu belgedeki tüm sayılar **seçim kümesinde geliştirme ölçümüdür** (800 hedef × 4 katman = 3.200 görev). Teyit,
nihai test, arşiv testleri ve 5. aşamanın test kümeleri açılmadı, yüklenmedi, değerlendirilmedi. Bu sonuçlar teyit
ya da test iddiası değildir.

## Ana sonuç

Seçim kümesi, 3.200 görev. PPO satırlarında her görevde önce üç tohumun SPL ve başarısının ortalaması alındı. SPL,
başarı, optimal ve "≤ 1 fazla tık" dört katmanın eşit ağırlıklı ortalamasıdır.

| Politika | SPL | Başarı | Optimal | ≤ 1 fazla tık | Kazanılanda medyan ek tık | 4/4 kaybedilen hedef |
|---|---|---|---|---|---|---|
| N4 (hep a0, birincil referans) | 0,4406 | 0,780 | 0,212 | 0,348 | 2 | 163 |
| Hep a1 | 0,4431 | 0,820 | 0,170 | 0,283 | 3 | 119 |
| Dondurulmuş tam eşik (τ = 2,630) | 0,4599 | 0,790 | 0,213 | 0,344 | 2 | 142 |
| Rastgele geçiş (p = 0,161; 3 tohum) | 0,4516 | 0,787 | 0,206 | 0,352 | 2 | 133 / 135 / 133 |
| Yalnız ilk tıkta eşik | 0,4513 | 0,783 | 0,218 | 0,357 | 2 | 149 |
| PPO-First (3 tohum) | 0,4575 | 0,784 | 0,234 | 0,367 | 2 | 151 / 149 / 149 |
| **PPO-Full (3 tohum)** | **0,5049** | **0,813** | **0,262** | **0,410** | **1** | 131 / 125 / 129 |

PPO-Full eksi kontrol. Aralıklar hedef kümeli bootstrap ile alındı: hedefin dört katmanı birlikte, 2.000 tekrar,
tohum 0, iki taraflı %95. Aralıklar eğitilmiş üç tohuma koşulludur; tohum değişkenliğini içermez.

| Karşılaştırma | ΔSPL [%95] | Başarı farkı, yp [%95] | Uzak etki [%95] | H [%95] |
|---|---|---|---|---|
| − N4 | **+0,0644** [+0,0513; +0,0777] | +3,28 [+1,88; +4,70] | +0,0482 [+0,0339; +0,0622] | −0,0323 [−0,0455; −0,0199] |
| − tam eşik | **+0,0450** [+0,0350; +0,0550] | +2,28 [+1,03; +3,56] | +0,0454 [+0,0337; +0,0573] | +0,0007 [−0,0136; +0,0149] |
| − ilk tık eşiği | +0,0536 [+0,0416; +0,0658] | +2,91 [+1,52; +4,31] | +0,0492 [+0,0349; +0,0631] | −0,0089 [−0,0234; +0,0042] |
| − rastgele geçiş | +0,0534 [+0,0426; +0,0643] | +2,59 [+1,44; +3,68] | +0,0432 [+0,0315; +0,0549] | −0,0204 [−0,0326; −0,0091] |
| − hep a1 | +0,0618 [+0,0504; +0,0733] | −0,75 [−1,88; +0,31] | +0,0886 [+0,0746; +0,1029] | +0,0536 [+0,0392; +0,0681] |
| − PPO-First | +0,0474 [+0,0360; +0,0593] | +2,84 [+1,45; +4,20] | +0,0492 [+0,0353; +0,0630] | +0,0036 [−0,0061; +0,0128] |

Uzak etki (d = 4 ve 5+ ortalaması) ve H (uzak etki eksi yakın katmanların ortalaması) v2'deki tanımlarıyla
hesaplandı.

**Karar.** Pilot teknik olarak tamamlandı. Üç tohumun her biri 300.000 politika adımına ulaştı ve başarı koruması
geçti. Seçim kümesinde PPO-Full, N4'ü SPL ve başarıda üç tohumun her birinde açık farkla geçiyor. Dondurulmuş tam
eşik kuralına karşı fark +0,045; bu, betimsel "güçlü geliştirme" eşiği olan +0,015'in üzerinde. Hiçbir katmanda N4'e
göre gerileme yok. **Teyide geçmeyi öneriyorum**, ancak bunun için ayrı onayınızı bekliyorum. Bu öneri iki çekince
taşıyor:

1. N4'e göre H negatif çıktı: kazanç yakın görevlerde daha büyük. v2.1 ikincil ailesindeki H etkisinin seçim
   kümesindeki yönü hipotezin tersi.
2. Kazancın özelliklerden mi yoksa yüksek oranlı a0/a1 karışımından mı geldiği henüz ayrıştırılmadı (bölüm 6).

Teyit ya da nihai test başlatılmadı.

## 1. Eğitim: üç tohum, ara kayıtlar ve seçilen model

**Ölçülen.** Üç tohum sırayla, tek süreçte çalıştı (paralel tohum yok). Her biri tam 300.000 politika adımına ulaştı:
150 optimizasyon ve SB3 `_n_updates` = 750. Son kayıt, son güncellemeden sonraki ağırlıklarla birebir aynı.
Tekrar başlatma ya da yeniden eğitim olmadı.

| Tohum | Süre | Adım/s | Biten oyun | Kararsız oyun | Havuzda oynanan görev | Toplam oynatma | Görev başına en çok |
|---|---|---|---|---|---|---|---|
| 0 | 45,2 dk | 111 | 11.792 | 599 | 9.291 | 12.395 | 6 |
| 1 | 47,7 dk | 105 | 11.531 | 575 | 9.065 | 12.110 | 6 |
| 2 | 42,4 dk | 118 | 11.508 | 597 | 9.147 | 12.109 | 6 |

Eğitim eğrisi (`episodes.jsonl`): eğitim oyunlarında örneklenen eylemlerle, 50.000 adımlık pencerelerde katman eşit
SPL. Bu değerler eğitim havuzundan gelir ve seçim kümesiyle karşılaştırılamaz.

| Adım | Tohum 0 | Tohum 1 | Tohum 2 |
|---|---|---|---|
| 0–50k | 0,456 | 0,467 | 0,474 |
| 50–100k | 0,483 | 0,487 | 0,487 |
| 100–150k | 0,503 | 0,511 | 0,515 |
| 150–200k | 0,509 | 0,497 | 0,500 |
| 200–250k | 0,508 | 0,508 | 0,501 |
| 250–300k | 0,506 | 0,500 | 0,508 |

- Eğri 150k civarında düzleşiyor.
- Politika entropisi başlangıçtaki −0,69'dan son pencerede −0,30 ile −0,47 arasına indi; politika deterministik
  hale gelmedi.
- Ortalama yaklaşık KL 0,0003–0,009, kırpma oranı ≤ 0,09.
- Değer kaybı 0,012–0,018; açıklanan varyans 0,43–0,54.
- NaN, sızıntı, ödül uyuşmazlığı ya da sürüm uyuşmazlığı görülmedi. Kilit dosyasındaki kod özetleri her tohumda
  denetlendi.

**Ara kayıt kümesi** (doğrulama yarısı A, 200 hedef × 4 = 800 görev; deterministik, öğrenmesiz değerlendirme).
N4: SPL 0,4164, başarı 0,7675.

| Tohum | 50k | 100k | 200k | 300k | Seçilen |
|---|---|---|---|---|---|
| 0 | 0,4102 (+6,1 yp) | 0,4683 (+5,9) | **0,4707** (+3,5) | 0,4694 (+3,9) | 200k |
| 1 | 0,4358 (+5,1) | 0,4662 (+6,4) | 0,4749 (+4,6) | **0,4784** (+4,1) | 300k |
| 2 | 0,4739 (+6,0) | 0,4736 (+6,6) | 0,4664 (+3,4) | **0,4740** (+3,0) | 300k |

Hücrelerde SPL ve parantez içinde N4'e göre başarı farkı var. Kayıtların on ikisi de başarı korumasını
(≥ −0,02) geçti. Seçim kuralı en yüksek SPL'dir; başarısız tohum yok. Tohum 2'de 300k ile 50k arasındaki fark
yalnız 0,0001.

## 2. PPO-Full ile N4, eşik, rastgele ve ilk tık kontrolleri

**Ölçülen (tohum ortalaması).**

| Katman | N4 SPL | Tam eşik SPL | PPO-Full SPL | − N4 | − eşik | PPO-Full başarı | N4 başarı |
|---|---|---|---|---|---|---|---|
| 2 | 0,4155 | 0,4948 | 0,5093 | +0,0938 | +0,0145 | 0,823 | 0,792 |
| 3 | 0,4249 | 0,4174 | 0,4922 | +0,0672 | +0,0748 | 0,815 | 0,774 |
| 4 | 0,4533 | 0,4493 | 0,5022 | +0,0489 | +0,0529 | 0,805 | 0,774 |
| 5+ | 0,4685 | 0,4782 | 0,5161 | +0,0475 | +0,0379 | 0,807 | 0,779 |

**Tohum düzeyi.** Nokta tahminleri:

| Tohum (seçilen kayıt) | SPL | Başarı | − N4 | − eşik | − ilk tık | − rastgele | Başarı − N4 (yp) |
|---|---|---|---|---|---|---|---|
| 0 (200k) | 0,5022 | 0,807 | +0,0616 | +0,0423 | +0,0509 | +0,0506 | +2,72 |
| 1 (300k) | 0,5082 | 0,816 | +0,0676 | +0,0483 | +0,0569 | +0,0566 | +3,59 |
| 2 (300k) | 0,5044 | 0,815 | +0,0638 | +0,0445 | +0,0531 | +0,0528 | +3,53 |

- **Optimal oran ve başarı aynı yönde.** N4'e göre optimal oran 0,212'den 0,262'ye, "≤ 1 fazla tık" 0,348'den
  0,410'a, başarı 0,780'den 0,813'e çıktı. Kazanılan oyunlarda medyan ek tık 2'den 1'e düştü.
- **Hep a1'e karşı istisna.** Hep a1 en yüksek başarıya sahip (0,820). PPO-Full'un başarısı ondan 0,75 yp düşük;
  aralık sıfırı içeriyor. SPL'de ise PPO-Full +0,062 önde.
- **Ortak kazanılan oyunlarda tık farkı** (PPO-Full − N4). Her katmanda ~606–621 ortak kazanılan oyun var.

  | Katman | Tohum 0 | Tohum 1 | Tohum 2 |
  |---|---|---|---|
  | 2 | −3,35 | −3,87 | −3,54 |
  | 3 | −2,96 | −2,86 | −2,85 |
  | 4 | −2,52 | −2,87 | −2,72 |
  | 5+ | −2,45 | −2,64 | −2,70 |

  Kendi kazandığı oyunlarda ortalama tık: PPO 9,4–15,7, N4 12,9–17,0. Bu iki değer farklı oyun kümelerine
  dayanır.
- **Kayıp nedenleri.** Tüm politikalarda yalnız bütçe (100 tık). PPO-Full'da tohum başına ortalama 600 kayıp,
  N4'te 705. Çıkmaz sayfa ya da seçeneksiz kayıp hiç yok.
- **Betimsel ölçütler** (karar kuralı değil):
  - PPO-Full − tam eşik = +0,045 ≥ +0,015, yani güçlü geliştirme sonucu olarak işaretlenebilir;
  - katmanlarda N4'e göre en küçük fark +0,0475; −0,01'den çok gerileme yok.

## 3. PPO-Full − PPO-First: ilk tıktan sonraki kararlar

PPO-First aynı modeli yalnız ilk tıkta kullanır, sonra hep a0 oynar. Tutarlılık denetimleri üç tohumda da geçti:
- başlangıç kararları birebir aynı;
- ilk tıktan sonra a1 seçmeyen 667 / 743 / 702 oyunda Full ve First sonuçları birebir aynı.

| Tohum | Full daha iyi | Aynı | Full daha kötü | Yalnız Full kazandı | Yalnız First kazandı |
|---|---|---|---|---|---|
| 0 | 1.046 | 1.535 | 619 | 132 | 57 |
| 1 | 1.036 | 1.583 | 581 | 149 | 49 |
| 2 | 1.045 | 1.552 | 603 | 141 | 43 |

- Tohum ortalamasında Full − First = +0,0474 [+0,0360; +0,0593]; başarıda +2,84 yp.
- Katmanlara göre: d = 2'de +0,028, d = 3'te +0,063, d = 4'te +0,051, d = 5+'da +0,047.
- Üç tohumun hepsinde, dört katmanın hepsinde pozitif. En büyük kazanç d = 3'te.
- **PPO-Full kazancının büyük kısmı ilk tıktan sonraki kararlardan geliyor.**
- İlk tık kararının katkısı küçük. PPO-First − N4 = +0,0170, ama bunun neredeyse tamamı d = 2'den gelir (+0,066);
  uzak etki −0,001. PPO-First − ilk tık eşiği = +0,0062 [+0,0013; +0,0111].

## 4. Davranış: sıralayıcıya çöküş var mı?

Çöküş yok. Politika ne hep a0'a ne hep a1'e indirgendi.

| Tohum | Karar | a1 oranı | İlk tıkta | Sonraki kararlarda | Tümü a0 oyun | Tümü a1 oyun |
|---|---|---|---|---|---|---|
| 0 | 82.187 | 0,748 | 0,275 | 0,762 | 334 | 324 |
| 1 | 80.943 | 0,713 | 0,363 | 0,724 | 344 | 353 |
| 2 | 80.274 | 0,631 | 0,328 | 0,641 | 335 | 347 |

Karar alınan oyun sayısı tohum başına 3.055'tir; karar gerektirmeyen oyun 145.

- **`lr_gap_a0_a1` ile ilişki.** Çeyrek sınırları PPO-Full'un kendi kararlarından alındı; betimseldir, yeni eşik
  değildir. İlişki tekdüze ve güçlü:
  - ilk tıkta en küçük çeyrekte a1 oranı 0,92–0,98, iki üst çeyrekte 0,00–0,01;
  - sonraki kararlarda en küçük çeyrekte 0,80–0,99, en büyük çeyrekte 0,33–0,41.
- Yani N4'ün a0'ı a1'den açıkça daha iyi bulduğu durumlarda PPO a0'da kalıyor, fark küçükse Bilge'nin adayına
  geçiyor.
- **`estimate` ile ilişki** zayıf: çeyrekler arasında a1 oranı en çok ~0,15 oynuyor ve yönü tohumdan tohuma değişiyor. Dondurulmuş eşik kuralı bu
  özelliğe dayanır. PPO'nun davranışı onun yerine sıralama farkına bağlı.
- **Katmanlara göre a1 oranı** neredeyse sabit; tohum içinde 2'den 5+'ya yalnız ~0,01–0,02 düşüyor.
- **Tam eşikle ayrışan görevler** (tohum ortalaması SPL'de):

  | Katman | PPO daha iyi | Eşit | PPO daha kötü |
  |---|---|---|---|
  | 2 | 230 | 409 | 161 |
  | 3 | 319 | 324 | 157 |
  | 4 | 376 | 259 | 165 |
  | 5+ | 310 | 293 | 197 |

**Uzak görevler.**
- N4'e göre uzak etki +0,048 [+0,034; +0,062], eşiğe göre +0,045 [+0,034; +0,057].
- Ama H, N4'e göre −0,032 [−0,046; −0,020]: kazanç yakın görevlerde (özellikle d = 2) daha büyük. Bunun nedeni,
  N4'ün d = 2'de görece zayıf olması (0,416); Bilge adayı orada güçlü (hep a1: 0,528).
- Eşiğe göre H sıfıra yakın (+0,001).
- Sonuç: PPO uzak görevlerde de belirgin kazanç sağlıyor, ama "kazanç uzaklıkla büyür" deseni yok.

## 5. Teyide geçmeyi öneriyor musun?

**Evet, ayrı onayınızla.** Gerekçe ve riskler:

- **N4 farkı.** +0,064 ve aralığın alt sınırı +0,051. v2 teyit ölçütü, 800 hedefte yalnız yön kontrolüdür
  (ΔSPL > 0, başarı farkı ≥ −0,02). Seçim kümesindeki fark bu ölçütün çok üzerinde. Üç tohumun en küçüğü bile
  +0,062.
- **Başarı kaybı riski.** Yok denecek kadar düşük: başarı N4'e göre +3,3 yp ve alt sınır +1,9 yp. Tek dikkat noktası
  hep a1'e göre −0,75 yp; aralık sıfırı içeriyor ve hep a1 bir karar kriteri değil.
- **Eşik karşılaştırması.** +0,045 [+0,035; +0,055]. Seçim kümesinde üç tohumda da +0,042 ile +0,048 arasında.
  Betimsel +0,015 eşiğinin üzerinde.
- **Tohum tutarlılığı.** Üç tohum birbirine çok yakın (SPL 0,502–0,508). Ara kayıt seçimi her tohumda farklı
  noktaya düştü (200k, 300k, 300k), ama ara kayıt kümesinde 100k–300k kayıtları birbirinden en çok ~0,012 ayrılıyor.
- **Belirsizlik ve iyimserlik kaynakları.**
  - Aralıklar üç tohuma koşullu.
  - Seçim kümesi daha önce N4'ün seçiminde kullanıldı (paket 3). Bu N4 lehine bir iyimserlik yaratabilir, yani
    PPO − N4 farkını küçültme yönünde.
  - Ara kayıt seçimi ayrı bir kümede yapıldı, bu yüzden seçim kümesi PPO lehine kullanılmadı.
- **İkincil aile için uyarı.** Nihai testte birincil karar sağlanır ve dağılım seçim kümesine benzerse:
  - uzak etki ve eşik farkının reddedilmesi beklenebilir;
  - H'nin reddedilmesi beklenmez, çünkü seçim kümesindeki yönü negatif.

  Holm sırası nedeniyle H'nin başarısızlığı diğer iki etkiyi geçersiz kılmaz. Ama raporda "uzaklıkla artan kazanç"
  iddiası kurulamaz. Bu bir keşif gözlemidir, v2 ölçütü değildir.

## 6. Karıştırılmış özellik kontrolü gerekli mi?

Önerim: **teyit kararı için gerekli değil, bilimsel yorum için ileride yararlı.**

- Teyidin sorusu yalnız PPO − N4'tür. Bunun için bu kontrole gerek yok.
- Ancak rastgele geçiş kontrolü p = 0,161 ile oynuyor (eşik kuralının geçiş oranı). PPO ise kararların ~%63–75'inde
  a1 seçiyor. Rastgele karışım düşük oranda bile hem hep a0'ı hem hep a1'i geçiyor (0,4516). Bu yüzden ~0,7 oranlı
  sabit bir karışımın ne vereceği bilinmiyor.
- `lr_gap_a0_a1` ile güçlü ve tekdüze ilişki, PPO'nun özellikleri kullandığını gösteriyor. Ama kazancın ne kadarının
  özelliklerden, ne kadarının yalnız yüksek geçiş oranından geldiği ayrıştırılmadı.
- "Kazanç özelliklerden gelir" iddiası kurulacaksa, karıştırılmış özellikli PPO kontrolü ayrı onayla
  değerlendirilmeli (yalnız seçim kümesinde). Bu çalıştırılmadı.

## Kayıtlar ve yeniden üretim

**Komutlar** (`src/` içinden, `.venv` Python 3.13.7):

```
python -m nav_rl_prep audit --out …/ppo_pilot_v1/audit_rl_prep_v1.json
python -m nav_ppo draw          # ara kayıt kümesi ve eğitim havuzu, tek çekim
python -m nav_ppo check         # vektör ortam ve tek ortam eşitliği, hız
python -m nav_ppo lock          # train_lock.json
for s in 0 1 2: python -m nav_ppo train --seed $s   # sırayla, tek süreç
python -m nav_ppo checkpoints --workers 4
python -m nav_ppo selection --workers 4
python -m nav_ppo_report        # report.json; analiz, oyun oynamaz
```

**Süre ve kaynaklar.**
- Makine: i7-12700H, 15,7 GB RAM, yalnız CPU, torch 4 iş parçacığı.
- Eğitim 135,3 dk (45,2 + 47,7 + 42,4).
- Ara kayıt değerlendirmesi 391 s (4 süreç).
- Seçim ölçümü 6 × 113–143 s (4 süreç, eğitimden sonra).
- Rapor hesabı 25 s.
- Eğitim süreci ~0,6–1,3 GB çalışma belleği kullandı.

**Sürümler.** Stable-Baselines3 2.9.2, sb3_contrib 2.9.2, torch 2.14.1+cu132 (CPU), Gymnasium 1.4.0, NumPy 2.5.4.

**Tohumlar.**
- SB3 tohumu 0 / 1 / 2.
- Görev akışları `[tohum, 63, ortam]`.
- Ara kayıt çekimi `[200, 61, 1]`, eğitim havuzu `[5000, 62, 1]`.
- Bootstrap tohumu 0.

**Seçilen modeller** (yerel, Git dışında):

| Tohum | Yol | SHA-256 |
|---|---|---|
| 0 | `nav/ppo_pilot_v1/seeds/seed0/checkpoint_200k.zip` | `3bcf3f77cd992998a3bc3097a6e26b8862e6147db4f8ec5839308b0cf8e224e6` |
| 1 | `nav/ppo_pilot_v1/seeds/seed1/checkpoint_300k.zip` | `9d5f88dd726d4d68cfd6d858d28de7613cfe5077509eae4fadb1f26473e86d17` |
| 2 | `nav/ppo_pilot_v1/seeds/seed2/checkpoint_300k.zip` | `ba03b7c1ac3ca77216772ff56012ba2c567e09a4e2f2962192dad10be1e1d517` |

**Diğer özetler.**
- `checkpoint_set.npz`: `49c733be…`
- `train_pool.npz`: `a20973d2…`
- `train_lock.json`: `14f0a91c…`
- `checkpoint_choice.json`: `4b691647…`
- `sets_v1/selection.npz`: `5cfd7ce3…`
- `report.json`: `82825358…`
- Kod: `nav_ppo.py` `05a07bca…`, `nav_ppo_report.py` `e290a1ed…`, `nav_env.py` `f4e81d1a…`, `nav_gym.py` `898d668a…`.

Seçim sonuçları `nav/ppo_pilot_v1/selection/seed{0,1,2}_{full,first}.npz` dosyalarında. Her görev için şunlar
saklandı:
- oyun satırı: ulaşma, neden, tık, ileri seçimler, politika adımı, model çağrısı, ilk/sonraki a1, ilk eylem;
- her karar: tık, eylem, model çağrısı, `estimate`, `lr_gap_a0_a1`, `a1_lr_rank`.

SPL, optimal ve "≤ 1 fazla tık" `report.json`'da bu satırlardan türetilir.

**Kontrol kimlikleri.** Kayıtlardan yeniden hesaplanan SPL'ler beklenenle aynı:
- N4 0,440578;
- tam eşik 0,459918;
- ilk tık 0,451300;
- hep a1 0,443123;
- rastgele 0,451581 (beklenen 0,4516).

Görev sırası ve d₀ her kayıtta denetlendi.

**Testler.**
- `ruff check src tests` temiz.
- `pytest tests/test_nav_ppo.py tests/test_nav_ppo_report.py tests/test_nav_env.py tests/test_nav_rl_prep_report.py
  tests/test_nav_reward.py tests/test_nav_pre_rl.py tests/test_nav_pre_rl_report.py tests/test_game.py`: 56 geçti.
- Eski eğitim testleri ve kapalı veri kullanan testler çalıştırılmadı.

**Yerel commit'ler** (push yok):
- `d10cf1d`: istem 06;
- `81d7cda`: denetim düzeltmeleri;
- `ada6b4d`: Ek v2.1 ve PPO kodu, eğitimden önce;
- `9b8c194`: bu rapor, `nav_ppo_report.py` ve testleri.

**Sapmalar.**
- Eğitim sırasında, önceki bir izleme komutumdan kalan boşta bir `python -` süreci (yaklaşık 23:37–00:04) CPU
  harcıyordu. Fark edilince durduruldu. Eğitim tek süreçti; `DummyVecEnv` sıralı ve tohumlu olduğu için sonuçlar
  zamanlamadan etkilenmez. Süreç tohum 0'ın son ve tohum 1'in ilk ~14 dakikasıyla çakıştı ve yalnız hızı düşürdü
  (tohum 1: 47,7 dk).
- Bunun dışında ön kayıttan sapma yok. Yeniden çalıştırma, ek tohum, ikinci eğitim turu ya da hiperparametre
  değişikliği yapılmadı.
