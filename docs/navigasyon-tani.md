# Navigasyon tanısı (protokol v2, ikinci paket)

*16 Aralık 2026. Yalnız seçim kümesi kullanıldı (`sets_v1/selection.npz`; 800 hedef × 4 katman = 3.200 çift). Teyit
ve test kümeleri açılmadı. Yeni model eğitilmedi; `nav_rankers evaluate` çalıştırılmadı; sekiz yeni sıralayıcıyla
oyun oynanmadı.*

Amaç: mevcut ajanların tıklamaları nerede kaybettiğini bulmak ve üçüncü paket için karar önerisi hazırlamak. Önce
özet ve üç karar, ardından ayrıntılar geliyor.

## Özet

1. **Kayıplar hedefe bağlı.** Her ajan oyunların yaklaşık %20'sini kaybediyor. Bu oran uzaklık katmanından
   neredeyse bağımsız: en iyi ajanlarda d = 2'de %18, d = 5+'da %20. Kayıpların hepsi bütçenin (100 tık)
   bitmesinden; 3.200 oyunda hiç çıkmaz yok. Kayıp, hedefin bir özelliği:
   - Hiç göz atmayan ajan 800 hedefin 181'inde dört oyunun dördünü de kaybediyor. Bu sayı en iyi ajanlarda
     120–146.
   - Giriş derecesi 1 olan hedeflerde kayıp oranı %55–84. Giriş derecesi 30'u aşan hedeflerde %3–8.
2. **Kaybedilen oyunlar hedefe yaklaşıyor ama son kapıyı bulamıyor.** Hiç göz atmayan ajanın 785 kayıp oyunundan
   649'u d = 2 olan bir sayfaya ulaşıyor. O sayfalarda hedefe bağlanan bağlantı genellikle tek (medyan 1). Bu
   bağlantı ilk 10 adayın arasında yalnız %10'unda; tam sıralamadaki medyan sırası yaklaşık 220–255 bağlantı
   arasında 61 (ilk aday = 1).
3. **Aday sınırından çok sıralama kalitesi belirleyici.** Aynı ilk 10 aday içinde gerçek BFS uzaklığıyla seçen
   kâhinin eşit katmanlı SPL'si 0,704, başarısı 0,889. Aynı adaylarla açgözlü LightGBM'de bunlar 0,418 ve 0,755.
   Kâhin k = 20'de 0,782 / 0,940, k = 50'de 0,871 / 0,988, bütün bağlantılarla 1 / 1.
4. **Geri dönüş kuralları bu ajanlarda etkisiz.** G2a, G1 ile birebir aynı oynuyor (çıkmaz yok). Önceden sabitlenen
   G2b kuralı 109.160 kararın hiçbirinde tetiklenmedi.
5. **Hub hipotezi desteklenmiyor; RL'nin sapmaları yine de küçük bir kazanç sağlıyor.** B2 ajanlarının göz atmadığı
   sayfalardaki sapmaları ilk adaydan daha düşük dereceli ve daha düşük PageRank'li sayfalara gidiyor.
   Karşıolgusal dallanmada RL'nin kendi seçimi, zorlanan ilk adaya göre küçük ama tutarlı bir kazanç sağlıyor:
   c = 0,02'de SPL +0,012…+0,022, c = 0,03'te +0,034…+0,041. Kazanç oyunun ilk adımlarında yoğun.

## Üç karar

### Karar 1: Öncelikli darboğaz

**Önerim: bağlantı sıralaması, özellikle hedefe son yaklaşma (d = 2 → 1).** Bilgi edinme (göz atma), geri dönüş ve
aday sayısı ikinci planda.

Dayanaklar:

| Bulgu | Değer | Bölüm |
|---|---|---|
| İlk 10 aday içinde en iyi seçimle kazanılabilecek SPL (açgözlü → kâhin k = 10) | 0,418 → 0,704 | §4.2 |
| Aday sınırının kaldırılmasıyla kalan SPL (kâhin k = 10 → bütün bağlantılar) | 0,704 → 1,000 | §4.2 |
| Hiç göz atmayandan en iyi göz atan ve RL ajanlarına SPL kazancı | 0,418 → 0,476–0,501 | §2.1 |
| Kayıpların hedefte toplanması (dört oyunun dördü kaybedilen hedefler) | 120–181 / 800 hedef | §2.3 |
| Kayıp oyunlarda d = 2'de hedefe bağlanan bağlantının adaylar arasında olması | %9–12 (LightGBM) | §2.3 |
| Göz atma ile RL'nin birlikte kapattığı fark | Açgözlü ile kâhin k = 10 arasındaki farkın yaklaşık %20–30'u | §2.1, §4.2 |

Göz atma ve RL, açgözlü sıralayıcının hatalarının yalnız bir kısmını düzeltiyor. Bu hatalar da büyük ölçüde,
sıralayıcının hedefe bağlanan sayfaları tanıyamamasından geliyor.

### Karar 2: Üçüncü paket için oyun kuralı, k ve bilgi rejimi

**Önerim:**

- **Oyun: G1** birincil oyun olarak kalsın. G2a bu ajanlarla G1'den ayırt edilemiyor; G2b önceden sabit kuralıyla
  hiç tetiklenmiyor (§4.1).
  - G2b ancak ileri ve geri tahminleri kalibre eden yeni bir kuralla anlamlı olur. Bunun için bir eşik ya da yeni
    bir tahminci seçim kümesinde ayarlanmalı; protokolde bu sonuç "ayarlanmış" diye işaretlenir.
  - G2b'nin üçüncü paketten çıkarılmasını ya da yalnız tanı olarak tutulmasını öneriyorum.
- **k = 10** korunsun. Sıralayıcı karşılaştırması aynı k'de yapılmalı, çünkü iyi bir sıralayıcı hem ilk adayı hem
  aday havuzunu iyileştirir.
  - Kâhin k = 20 ve k = 50 yalnız tanı olarak raporlansın.
  - k'yi büyütmek ancak seçimi yapan politika (RL ya da göz atma) havuzdan yararlanabiliyorsa anlamlıdır. Açgözlü
    seçim için k'nin önemi yok.
- **Bilgi rejimi:** Sıralayıcı karşılaştırması (N1, N2, N4) **yalnız başlıkla, hiç göz atmadan** yapılsın. Böylece
  sıralayıcının etkisi göz atma ve RL'den ayrı ölçülür. Göz atmalı ve RL'li rejim, sıralayıcı seçildikten sonra
  ayrı bir adımda ele alınmalı.

### Karar 3: En küçük anlamlı Bilge / LambdaRank karşılaştırması

**Önerim:** G1, k = 10, hiç göz atmayan açgözlü ajan, seçim kümesi. 2 × 2 düzen:

- Temsil: Bilge'siz B ve Bilge'li C.
- Amaç: regresyon ve LambdaRank.

| | Regresyon | LambdaRank |
|---|---|---|
| B (tfidf + multilingual + berturk) | `B_regression` | `B_lambdarank` |
| C (B + bilge) | `C_regression` | `C_lambdarank` |

Ek referans: mevcut 4. aşama modeli (`phase4_B_regression`).

Bu düzen Bilge'nin ve LambdaRank'in etkisini ayrı ayrı ve birlikte verir. Sonuçlar katman başına SPL, başarı,
hedef giriş derecesine göre kayıp ve d = 2'deki kapsamayla raporlanmalı.

Bu karşılaştırma protokolün N4 referans adımıyla (`nav_rankers evaluate`) aynı oyunları gerektirir. O adım dokuz
adayın hepsini seçim kümesinde oynatır; 2 × 2 tablo bu çıktıdan okunabilir. Bu pakette, isteğiniz üzerine,
çalıştırılmadı.

**Bilinmeyenler:**

- **Çevrim dışı kazanç oyuna yansıyor mu?** Çevrim dışı Recall@k farkları küçük: C_lambdarank ile 4. aşama arasında
  Recall@1'de +0,034, Recall@10'da +0,014. Bunların oyun SPL'sine ve kayıplara yansıyıp yansımadığı bilinmiyor.
- **Bilge son yaklaşmada yardımcı oluyor mu?** Tanıda bir işaret var. Bilge başlık puanıyla oynayan açgözlü
  ajan, kayıp oyunlarda d = 2 sayfalarında hedefe bağlanan bağlantıyı daha sık aday yapıyor (%23'e karşı %9–12;
  medyan sırası 28'e karşı 61; ilk aday = 1). Giriş derecesi 1 olan hedeflerde de daha az kaybediyor (%55'e karşı %67–84).
  Ancak bunlar farklı ajanların farklı durumlarında ölçüldü. Bilge'nin uzak katmanlarda zayıf olması (SPL 0,31–0,34)
  birleştirilmiş modelde de sürer mi, belli değil.
- **RL yeniden eğitilmeli mi?** RL ajanları 4. aşama sıralayıcısıyla eğitildi. Yeni bir sıralayıcıyla çalışmaları
  için yeniden eğitim gerekebilir; bu üçüncü paketin dışında.

### Sekiz denetimli modelin durumu

| Model | Durum |
|---|---|
| A, B, C, D × regresyon, LambdaRank (`nav/rankers_v1/*.txt`) | Eğitildi (1.208 s). Bugünkü SHA-256'lar, eğitim sonunda yazılan manifestoyla aynı (`rankers_v1/audit_v2.json`). Özellik adları ve ağaç sayıları kayıtla uyumlu. Seçim örneklerinin eğitime ya da erken durdurmaya sızmadığı koddan ve hedef kesişimlerinden doğrulandı |
| Çevrim dışı sonuç (seçim çiftlerinde ε-açgözlü TF-IDF rotalarından üretilen durumlar) | Recall@1 0,493–0,555; Recall@10 0,795–0,833; Recall@50 0,917–0,933. 4. aşama modeli: 0,521 / 0,819 / 0,928. Tam ajan oyunu **değil** |
| Oyunda değerlendirme | Yapılmadı. `nav_rankers evaluate` ve N4 referans seçimi üçüncü paketin onayını bekliyor. Referans seçim hatası düzeltildi ve test edildi |

## 1. Düzen

- **Ajanlar.** Hepsi eğitildikleri ya da ayarlandıkları oyun ve göz atma kipinde oynandı; k = 10, bütçe 100 tık.
  - Hiç göz atmayan, hep göz atan ve τ = 0,2 eşikli ajanlar. τ = 0,2, c = 0,02'nin referansı ve iki c'nin
    öğretmenidir.
  - c = 0,02 ve 0,03 için sınıflandırıcı kapılı ajanlar.
  - 2. tur RL ve 3. tur RL (B2): her c için üç tohum. B2 sayfa düzeyinde göz atar.
  - Referans olarak, hiç göz atmayan TF-IDF ve Bilge başlık puanlı açgözlü ajanlar.
- **RL ajanlarının dağılım dışı katmanları.** RL ajanları d ≤ 3 çiftlerinde eğitildi; d = 4 ve 5+ katmanlarındaki
  sonuçları **dağılım dışıdır**. Hiçbiri geri dönüş eylemi bilmiyor; yalnız G1'de (`PeekEnv` oyunu) oynandılar.
  G2b ajanı olarak sunulmadılar.
- **Teknik katman.** Seçim kümesinde d = 1 çifti yok; teknik katman bu yüzden raporlanmadı. d = 1'de oyun, hedef
  bağlantısının otomatik tıklanmasıyla biter.
- **Tanı bilgisinin yeri.** BFS uzaklıkları, PageRank, dereceler ve bütün bağlantıların tam sıralaması oyunun
  yanında hesaplandı. Bunlar hiçbir politikaya girmedi.
- **Komutlar.** Çıktılar `nav/diagnosis_v1/` altında:

  ```
  cd src
  python -m nav_diagnosis agents --workers 8          # 1.898 s
  python -m nav_diagnosis counterfactual --workers 8  # 849 s
  python -m nav_diagnosis rules --workers 8           # 237 s
  python -m nav_diagnosis_report                      # yaklaşık 10 s; report.json
  ```

- **Kayıt.** Her aşamanın manifestosu seçim dosyasının ve 4. aşama başlık modelinin SHA-256'sını, parametreleri ve
  sürümleri içeriyor (`manifest_*.json`). RL model dosyalarının ve kapı sınıflandırıcısının özetleri
  `model_hashes.json`'da. Bu özetler 16 Aralık 2026'da hesaplandı; eğitim anındaki özetler değildir.
- **Karar kayıtları.** Her tıklama kararı için tanı satırı tutuldu (`agents/*.npz`). Oyun kimliği, seçim
  kümesindeki çift sırasıdır; bu yüzden yeniden üretilebilir.
- **Testler.** `tests/test_nav_diagnosis.py` (10 test). Bunlar şunları doğruluyor:
  - kayıtlı oyunların ortamla aynı olması;
  - karar türlerinin ayrışması;
  - karşıolgusal dallanmanın oyunun başarı, tık ve göz atma toplamlarını yeniden üretmesi;
  - bütün bağlantıları gören kâhinin en kısa yolu bulması.

## 2. Mevcut ajanların dökümü

### 2.1 Katman başına sonuçlar

Eşit katman ağırlıklı SPL ve başarı. RL satırlarında üç tohumun ortalaması ve [en küçük, en büyük] aralığı var.

| Ajan | SPL | Başarı | Süre (ms/oyun) |
|---|---:|---:|---:|
| Hiç göz atmayan (LightGBM) | 0,418 | 0,755 | 163 |
| Eşik τ = 0,2 | 0,485 | 0,804 | 187 |
| Hep göz atan | 0,501 | 0,809 | 203 |
| Kapılı c = 0,02 / 0,03 | 0,478 / 0,467 | 0,797 / 0,782 | 210 / 169 |
| 2. tur RL c = 0,02 | 0,485 [0,481, 0,487] | 0,806 [0,803, 0,808] | 416–485 |
| 2. tur RL c = 0,03 | 0,484 [0,477, 0,487] | 0,802 [0,798, 0,805] | 406–448 |
| B2 c = 0,02 | 0,495 [0,488, 0,499] | 0,799 [0,790, 0,806] | 137–154 |
| B2 c = 0,03 | 0,476 [0,464, 0,497] | 0,792 [0,782, 0,809] | 139–145 |
| TF-IDF açgözlü | 0,343 | 0,714 | 19 |
| Bilge açgözlü | 0,363 | 0,787 | 40 |

```mermaid
xychart-beta
    title "Eşit katmanlı SPL (seçim kümesi; kâhin aynı ilk 10 adayda)"
    x-axis ["TF-IDF", "Bilge", "Göz atmayan", "Kapılı .02", "τ=0,2", "RL2 .02", "B2 .02", "B2 .03", "Hep göz atan", "Kâhin k=10"]
    y-axis "SPL" 0 --> 1
    bar [0.343, 0.363, 0.418, 0.478, 0.485, 0.485, 0.495, 0.476, 0.501, 0.704]
```

**Katman ayrıntısı.** Biçim başarı / SPL / optimum oranı; optimum oranının paydası bütün oyunlar. Ardından,
yalnız kazanılan oyunlarda optimum ve "en çok bir fazla tık" oranları ile L/d'nin medyanı ve P90'ı geliyor.

| Ajan | d | Başarı | SPL | Optimum (tüm) | Optimum (kazanılan) | ≤ 1 fazla (kazanılan) | L/d medyan | L/d P90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Hiç göz atmayan | 2 | 0,761 | 0,405 | 0,230 | 0,302 | 0,473 | 2,0 | 18,0 |
| | 3 | 0,754 | 0,403 | 0,199 | 0,264 | 0,421 | 2,0 | 15,0 |
| | 4 | 0,752 | 0,422 | 0,185 | 0,246 | 0,402 | 1,75 | 11,2 |
| | 5+ | 0,751 | 0,441 | 0,169 | 0,225 | 0,401 | 1,6 | 8,6 |
| Eşik τ = 0,2 | 2 | 0,81 | 0,49 | 0,306 | 0,380 | 0,555 | 1,5 | 12,3 |
| | 5+ | 0,80 | 0,50 | 0,214 | 0,267 | 0,437 | 1,4 | 7,4 |
| B2 c = 0,02, tohum 1 | 2 | 0,82 | 0,52 | 0,319 | 0,389 | 0,595 | 1,5 | 10,0 |
| | 5+ | 0,79 | 0,51 | 0,231 | 0,293 | 0,453 | 1,4 | 6,2 |
| Bilge açgözlü | 2 | 0,81 | 0,49 | 0,323 | 0,398 | 0,515 | 1,5 | 12,0 |
| | 3 | 0,79 | 0,32 | 0,084 | 0,106 | 0,205 | 3,0 | 14,3 |
| | 5+ | 0,77 | 0,34 | 0,066 | 0,086 | 0,160 | 2,6 | 10,6 |

Bütün ajanların ve katmanların tam tablosu `report.json`'da (`agents.*.by_stratum`).

**Ortak kazanılan oyunlarda eşleştirilmiş tık farkı** (ajan − referans; yalnız ikisinin de kazandığı oyunlar):

- **c = 0,02, referans τ = 0,2.**
  - B2: −1,8 ile +0,8 arasında. d = 2'de üç tohumda da −1,2 ile −1,8 arası.
  - 2. tur RL: −0,6 ile +0,6 arasında.
- **c = 0,03, referans hiç göz atmayan.**
  - B2: −1,5 ile −5,2 arasında.
  - 2. tur RL: −3,0 ile −4,5 arasında.

Her hücrede 583–640 ortak kazanılan oyun var (`report.json`, `paired`).

### 2.2 Kayıp nedenleri

3.200 oyunda, bütün ajanlarda kayıp nedeni yalnız bütçe. Çıkmaz da (hiç ziyaret edilmemiş bağlantı kalmaması) "hiç
seçenek yok" da hiç görülmedi.

### 2.3 Kayıplar hedefe bağlı

| Ajan | Dört oyunun dördü kaybedilen hedef | Kayıp oranı, hedefin giriş derecesine göre: 1 / 2 / 3–5 / 6–10 / 11–30 / > 30 |
|---|---:|---|
| Hiç göz atmayan | 181 | 0,84 / 0,67 / 0,46 / 0,47 / 0,23 / 0,05 |
| Eşik τ = 0,2 | 138 | 0,70 / 0,64 / 0,37 / 0,40 / 0,16 / 0,03 |
| B2 c = 0,02 (3 tohum ortalaması) | 120, 127, 131 | 0,71 / 0,51 / 0,41 / 0,38 / 0,17 / 0,05 |
| B2 c = 0,03 (3 tohum ortalaması) | 130, 144, 146 | 0,72 / 0,55 / 0,41 / 0,39 / 0,18 / 0,05 |
| Bilge açgözlü | 131 | 0,55 / 0,45 / 0,34 / 0,38 / 0,22 / 0,08 |

Giriş derecesi sınıflarındaki oyun ve hedef sayıları: 128 / 92 / 292 / 420 / 984 / 1.284 oyun; 32 / 23 / 73 / 105 / 246 / 321 hedef. Giriş derecesi 1 olan grup yalnız 32 hedeften oluşuyor.

```mermaid
xychart-beta
    title "Kayıp oranı ve hedefin giriş derecesi (çizgiler: göz atmayan, τ=0,2, B2 .02, Bilge)"
    x-axis ["1", "2", "3-5", "6-10", "11-30", ">30"]
    y-axis "Kayıp oranı" 0 --> 1
    line [0.836, 0.674, 0.459, 0.471, 0.227, 0.048]
    line [0.703, 0.641, 0.370, 0.395, 0.164, 0.034]
    line [0.708, 0.511, 0.406, 0.378, 0.169, 0.047]
    line [0.547, 0.446, 0.339, 0.381, 0.215, 0.077]
```

**Kaybedilen oyunların ulaştığı en yakın uzaklık.**

- Hiç göz atmayan ajan: 785 kayıp oyundan 649'u d = 2'ye, 127'si d = 3'e ulaştı.
- B2 c = 0,02, tohum 1: 634 kayıptan 535'i d = 2'ye ulaştı.

**Kayıp oyunlarda d = 2 sayfaları.**

- Hedefe bağlanan bağlantı sayısının medyanı 1; sayfadaki bağlantı sayısının medyanı 215–255.
- Bu bağlantının ilk 10 adayda olma oranı:
  - LightGBM ajanlarında %9–12;
  - Bilge açgözlüde %23;
  - TF-IDF açgözlüde %12.
- Tam sıralamadaki sırasının çeyrekleri (ilk aday = 1):
  - LightGBM, hiç göz atmayan: 26 / 61 / 123;
  - Bilge: 11 / 28 / 55.

### 2.4 Kararların türleri ve ilk yanlış adım

Her tıklama kararı şu ayrışık türlerden birine girer:

| Tür | Tanım |
|---|---|
| Optimum | Seçilen bağlantı hedefe bir adım daha yakın |
| Geçmiş | Hedefe bir adım yaklaştıran bağlantıların hepsi daha önce ziyaret edilmiş |
| Havuz | Böyle bir bağlantı var, ama sıralama onu ilk 10'un dışında bırakmış |
| Seçim | Böyle bir bağlantı adaylar arasında, ama seçilmemiş |

Hiç göz atmayan ajan:

| Katman | Kazanılan oyunlar: optimum / geçmiş / havuz / seçim | Kaybedilen oyunlar: optimum / geçmiş / havuz / seçim |
|---|---|---|
| 2 | 0,22 / 0,02 / 0,36 / 0,40 | 0,14 / 0,07 / 0,46 / 0,33 |
| 5+ | 0,35 / 0,02 / 0,30 / 0,33 | 0,15 / 0,06 / 0,46 / 0,33 |

**İlk yanlış adım** (kaybedilen oyunlar):

- d = 2'de kaybedilen 191 oyunun hepsinde ilk tık yanlış.
- d = 5+'da ilk yanlış adım çoğunlukla 1. ya da 2. tıkta (72 ve 89 oyun).

**Kapsama**, aynı karar durumlarında (hiç göz atmayan ajanın 112.634 durumu):

- Hedefe bir adım yaklaştıran bağlantının sıralamanın ilk k'sında olma oranı:

  | k | 1 | 3 | 5 | 10 | 20 | 50 | Hepsi |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Oran | 0,185 | 0,327 | 0,409 | 0,526 | 0,642 | 0,774 | 0,947 |

- Geçmiş yüzünden böyle bir bağlantı kalmayan durumlar: %5,3.
- Uzun kayıp oyunlar durum sayısını şişiriyor. Her oyunu eşit ağırlıklandırınca ilk 10 kapsaması kazanılan
  oyunlarda 0,83, kaybedilenlerde 0,47.
- Oyunun ilk kararında ilk 10 kapsaması (bütün LightGBM ajanlarında aynı durum): d = 2'de 0,647, d = 3'te 0,846,
  d = 4'te 0,970, d = 5+'da 0,999.
- 10. sırada eşitlik: durumların %0,9'unda. TF-IDF'de %64; TF-IDF'nin seyrek puanlarında eşitlikler düğüm sırasıyla
  bozuluyor.

## 3. Hub, risk ve sıralayıcı hatası hipotezleri

### 3.1 Sapma payları

**Kayıt.** Daha önce dile getirilen %38,9 değeri doğrulanmış kabul edilmedi. Bu bölümdeki paylar o hesaba benzer;
aynı tanımla hesaplandıkları varsayılmamalı.

Sapma: ilk aday dışında bir bağlantıyı tıklamak. Otomatik hedef tıklamaları karar sayılmadı.

| Ajan | Göz atılmayan sayfalar: sapma / karar | Göz atılan sayfalar: sapma / karar |
|---|---|---|
| B2 c = 0,02, tohum 0 / 1 / 2 | 0,308 (22.796 / 74.000) / 0,158 (5.451 / 34.562) / 0,359 (18.532 / 51.578) | 0,696 / 0,823 / 0,735 |
| B2 c = 0,03, tohum 0 / 1 / 2 | 0,397 (33.529 / 84.353) / 0,295 (13.648 / 46.192) / 0,457 (40.703 / 89.069) | 0,790 / 0,777 / 0,805 |
| 2. tur RL (6 model) | 0,000–0,023 | — |
| Hep göz atan, kapılı | 0 (tanım gereği) | 0,81–0,84 |

Hedef kümeli %95 aralıklar `report.json`'da; genişlikleri ±0,01'in altında. Sapmaların çoğu 6. adımdan sonraki uzun
oyunlarda.

### 3.2 Sapmalarda seçilen bağlantı, ilk aday ve ortalama aday

B2'nin göz atılmayan sayfalardaki sapmaları; altı model:

| Ölçü | Seçilen | İlk aday | Ortalama aday |
|---|---:|---:|---:|
| log(1 + çıkış derecesi) | 5,1–5,4 | 5,8–6,2 | 5,5–5,7 |
| log PageRank | −9,7 … −9,2 | −8,6 … −7,9 | — |
| TF-IDF benzerliği (hedefle) | 0,012–0,027 | 0,005–0,011 | — |
| Başlık puanı farkı (ilk − seçilen) | 0,027–0,049 | | |

Seçilen bağlantıya göre üç ölçü:

| Seçilen bağlantı | Oran |
|---|---:|
| Mevcut sayfadan yakın | %12–15 |
| İlk adaydan yakın | %10–15 |
| İlk adaydan uzak | %21–26 |
| En kısa yol üzerinde | %12–15 (aynı sayfalarda ilk aday için %18–24) |

**Sonuç.** RL göz atmadığı sayfalarda hub'a gitmiyor. Tersine, daha düşük dereceli ve hedefle metin benzerliği daha
yüksek sayfaları seçiyor. Anlık BFS ölçüsüyle bu seçim çoğu zaman ilk adaydan kötü.

**Adıma göre** (B2 c = 0,02, tohum 1, göz atılmayan sayfalar):

| Adım | Sapma oranı | İlk adaydan yakın | İlk adaydan uzak |
|---|---:|---:|---:|
| 0 | 0,05 | 0,34 | 0,14 |
| 6 ve sonrası | 0,17 | 0,14 | 0,22 |

Diğer tohumlarda da ilk adımlardaki sapmalar daha isabetli. Sapma oranının kazanılan oyunlarla sınırlanması
(yalnız kazananlara bakma yanlılığı) payı katman başına −0,09 ile +0,07 arasında değiştiriyor (`by_stratum`).

### 3.3 Karşıolgusal dallanma

**Yöntem.**

- Her oyunda, göz atılmamış bir sayfadaki sapmalardan biri sabit tohumla seçildi: `default_rng([50, oyun])`. Oyun
  başına bir karar.
- Durum birebir kopyalandı ve iki dal oynandı: RL'nin kendi tıkı ve zorlanan ilk aday. İki dal da aynı dondurulmuş
  politikayla devam etti.
- Tekrar oynatılan dal 9.975 örneğin hepsinde özgün oyunun başarısını, tık sayısını ve göz atma sayısını yeniden üretti (`reproduced`). Yol kaydı tutulmadığı için tam yol eşitliği ayrıca doğrulanmadı.
- İki dalda da çıkmaz görülmedi.
- Aralıklar hedef kümeli bootstrap'la (1.000 yeniden örnek) hesaplandı.

| Model | Örnek | Başarı farkı (RL − ilk) | SPL farkı (ortak önek dahil) | Kalan tık farkı (iki dal da kazandıysa) |
|---|---:|---|---|---|
| B2 c = 0,02, tohum 0 | 1.759 | +0,015 [+0,006, +0,026] | +0,020 [+0,012, +0,029] | −1,99 [−2,71, −1,30] (n = 1.043) |
| B2 c = 0,02, tohum 1 | 1.143 | +0,024 [+0,006, +0,044] | +0,022 [+0,013, +0,032] | −2,40 [−3,93, −0,83] (n = 465) |
| B2 c = 0,02, tohum 2 | 1.162 | +0,013 [0,000, +0,027] | +0,012 [+0,005, +0,018] | −2,32 [−3,21, −1,36] (n = 508) |
| B2 c = 0,03, tohum 0 | 2.143 | +0,015 [+0,007, +0,025] | +0,041 [+0,033, +0,049] | −3,00 [−3,84, −2,23] (n = 1.406) |
| B2 c = 0,03, tohum 1 | 1.606 | +0,032 [+0,020, +0,044] | +0,037 [+0,027, +0,048] | −2,12 [−3,11, −1,24] (n = 935) |
| B2 c = 0,03, tohum 2 | 2.162 | +0,019 [+0,009, +0,029] | +0,034 [+0,025, +0,045] | −2,83 [−3,65, −2,10] (n = 1.406) |

**Kırılımlar** (örnek: B2 c = 0,03, tohum 0):

| Kırılım | Grup | SPL farkı |
|---|---|---|
| Adım | 0 | +0,133 [+0,086, +0,182] |
| | 6 ve sonrası | +0,005 [+0,002, +0,008] |
| Seçilenin ilk adaya göre uzaklığı | Daha yakın | +0,21 |
| | Eşit | +0,016 |
| | Daha uzak | −0,039 |
| Katman | 2 | +0,079 |
| | 5+ | +0,025 |

c = 0,02, tohum 1'de de aynı yön görülüyor (adım 0: +0,143; uzak: −0,026).

**Sonuç.**

- RL'nin sapmaları ortalamada yararlı, ama kazanç küçük ve ilk adımlarda toplanıyor. Oyunların çoğunu oluşturan
  geç adımlı sapmaların etkisi sıfıra yakın.
- "Hub'a giden sapma zararlıdır" ya da "yararlıdır" hipotezi bu ajanlar için ölçülebilir değil, çünkü sapmalar
  hub'a yönelmiyor.
- Bu dallanma yalnız bu ajanların, bu grafiğin ve seçim kümesinin sonucudur.

## 4. Kurallar ve aday havuzu

4. aşama sıralayıcısı, k = 10, aynı 3.200 çift.

### 4.1 G1, G2a ve G2b

| Kural | SPL | Başarı | Not |
|---|---:|---:|---|
| G1 açgözlü | 0,418 | 0,755 | `PeekEnv`'deki hiç göz atmayan ajanla aynı |
| G2a açgözlü | 0,418 | 0,755 | Çıkmaz yok |
| G2b açgözlü (önceden sabit kural, pay 0) | 0,418 | 0,755 | Tetiklenmedi |

**G1 ile G2a karşılaştırması.**

- G1'in kazandığı 2.415 oyunun hepsinde G2a aynı rotayı izledi.
- G1'in bütçe kaybı olan 785 oyunu G2a'da da aynı.
- G2a'nın kurtardığı çıkmaz yok, dolayısıyla geri dönüş maliyeti de ölçülemedi.

**G2b günlüğü.**

- Kararların %96,9'unda (109.160 / 112.634) geçerli bir üst sayfa alternatifi var.
- Tetiklenme oranı 0; isteğe bağlı ve zorunlu geri dönüş sayısı 0.
- G2b ile G2a'nın kazanç ve kayıpları birebir aynı.

Neden: geri tahmini eksi ileri tahmini (2 + d̂(üst sayfanın en iyisi) − 1 − d̂(ilk aday)), dağılımın %1'inde bile
0,69'un üstünde. Yüzdelikler 1 / 5 / 25 / 50 / 75 / 95 / 99: 0,69 / 0,81 / 0,95 / 1,03 / 1,13 / 1,39 / 1,77. Yani
sıralayıcının uzaklık tahminleri komşu sayfalar arasında bir tıklık farkı neredeyse hiç göstermiyor. Kural bu
tahminciyle yapısal olarak etkisiz.

G3 yalnız tarihsel referanstır; bu pakette oynanmadı.

### 4.2 Aday havuzu ve kâhinler

| Kural | SPL | Başarı | Optimum oranı d = 2 / 3 / 4 / 5+ |
|---|---:|---:|---|
| G1 açgözlü, k = 10 | 0,418 | 0,755 | 0,23 / 0,20 / 0,18 / 0,17 |
| Kâhin, ilk 5 | 0,619 | 0,849 | 0,52 / 0,40 / 0,41 / 0,38 |
| Kâhin, ilk 10 | 0,704 | 0,889 | 0,65 / 0,51 / 0,48 / 0,47 |
| Kâhin, ilk 20 | 0,782 | 0,940 | 0,78 / 0,61 / 0,55 / 0,55 |
| Kâhin, ilk 50 | 0,871 | 0,988 | 0,89 / 0,75 / 0,64 / 0,64 |
| Kâhin, bütün bağlantılar | 1,000 | 1,000 | 1 / 1 / 1 / 1 |

```mermaid
xychart-beta
    title "BFS kâhininin aday sayısına göre SPL'si ve başarısı (açgözlü k=10: SPL 0,418, başarı 0,755)"
    x-axis ["k=5", "k=10", "k=20", "k=50", "hepsi"]
    y-axis "Oran" 0 --> 1
    line [0.619, 0.704, 0.782, 0.871, 1.0]
    line [0.849, 0.889, 0.940, 0.988, 1.0]
```

**Kâhinlerin anlamı.**

- **Bütün bağlantıları gören kâhin** 3.200 oyunun hepsinde en kısa yolu buldu (L = d). Bu bir doğrulamadır.
- **İlk k kâhinleri** k aday içinde açgözlüdür ve ileriye bakmaz. Bu koşuldaki optimumu temsil ettikleri
  kanıtlanmış değil; ulaşılabilir bir üst sınırın kabaca bir göstergesidirler.

## 5. Sınırlar

- Yalnız seçim kümesi kullanıldı. Bu belgedeki sayılar karar verirken kullanılacağı için sonraki teyit ve test
  adımlarının yerini tutmaz.
- RL'nin d ≥ 4 sonuçları dağılım dışıdır.
- RL ajanları 4. aşama sıralayıcısıyla eğitildi. Sıralayıcı değişirse bu ajanların davranışı geçerli kalmaz.
- Hedefin giriş derecesine göre kayıp analizi betimleyicidir: giriş derecesi düşük hedefler başka yönlerden de
  farklı olabilir (örneğin başlık türü, alt grafiğe nasıl girdikleri).
- Karşıolgusal dallanma oyun başına tek kararı örnekliyor ve yalnız göz atılmamış sayfaları kapsıyor. Göz atılan
  sayfalardaki sapmalar bu analizin dışında.

## 6. Düzeltmeler (üçüncü paket başında, 16 Aralık 2026)

Üçüncü paketin istemi ve Codex'in bağımsız kontrol betiği (`paket2-kontrol.py`) doğrultusunda denetlendi:

- **Sıra numaraları.** `best_good_rank` sıfır tabanlıdır (0 = ilk aday). İnsanlara gösterilen sıralar artık tek
  tabanlı: medyan 60 → 61, çeyrekler 25/60/122 → 26/61/123, Bilge 10/27/54 → 11/28/55. −1 "iyi bağlantı yok"
  anlamında kalıyor. İlk k kapsama oranları zaten "sıra < k" ile hesaplanmıştı ve değişmedi.
- **Tekrar üretme.** `reproduced` alanı yalnız başarı, tık ve göz atma toplamlarının eşleşmesini doğrular; yol
  eşitliği kaydedilmedi. Metin buna göre daraltıldı.
- **Hedef sayıları.** Giriş derecesi sınıflarına hedef sayıları eklendi. Derecesi 1 olan grup 32 hedeften oluşuyor.
- **Bağımsız kontrol.** Betiğin bütün çıktıları bu dosyadaki sayılarla uyumlu. Örneğin: hiç göz atmayan ajanda dört
  oyunun dördü kaybedilen 181 hedef ve bunlardaki 724 kayıp (785 kayıptan); kayıp oyunlarda d = 2'deki tek tabanlı
  medyan sıra 61 (Bilge 28).
