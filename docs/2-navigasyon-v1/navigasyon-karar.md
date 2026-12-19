# Navigasyon: sıralayıcı değerlendirmesi ve RL kararı (üçüncü paket)

Tarih: 16 Aralık 2026. Protokol: `docs/2-navigasyon-v1/navigasyon-protokolu.md` (v2). Bütün sonuçlar **seçim kümesinde**
(800 hedef × 4 katman = 3.200 oyun) alınmış geliştirme bulgularıdır. Teyit kümesi, yeni test kümesi, arşivlenen
test kümesi ve beşinci aşamanın nihai testi açılmadı. Yeni RL eğitimi, kısa pilot, taklit öğrenmesi, ince ayar ve
model yeniden eğitimi yapılmadı.

Oyun: G1 (otomatik hedef tıkı, geri dönüş yok), k = 10, bütçe 100, göz atma yok. Ajan yalnız protokolün ücretsiz
bilgisini kullanıyor: hedefin girişi, bulunduğu sayfanın girişi, aday başlıkları, adım ve izinli derece özelliği.
Gerçek BFS uzaklığı yalnız politika dışında, tanı kaydında hesaplandı.

Aralıklar keşif amaçlıdır: hedefler bütün oyunlarıyla (dört katman birlikte) yeniden örneklendi (2.000 tekrar).
Çiftler bağımsız sayılmadı. Kullanıcıya gösterilen sıralar tek tabanlıdır (1 = ilk aday).

## 0. Kısa özet

1. **N4 referansı: `C_lambdarank`** (temsil C = TF-IDF + iki çok dilli gömme + Bilge, LambdaRank, 10 özellik).
   Katman eşit SPL 0,441; başarı 0,780. Beşinci aşamanın başlık modeli 0,418 / 0,755. Fark +0,023
   [+0,011; +0,036] SPL, +0,025 [+0,008; +0,043] başarı.
2. **Bilge'nin katkısı amaçla etkileşiyor.** Regresyonda C − B ≈ 0 (−0,0005). LambdaRank'te +0,019
   [+0,009; +0,029]. Farkların farkı +0,019 [+0,007; +0,031].
3. **Kazanç çoğunlukla uzak görevlerde.** C_lambdarank − Aşama 4 SPL farkı d = 2'de +0,011 [−0,007; +0,029] ve
   aralık sıfırı kapsıyor. d = 3, 4 ve 5+'da +0,022 ile +0,032 arasında ve aralıklar sıfırı dışlıyor. Son
   yaklaşmada ilk 10'a girme arttı (+0,031), ilk sırada iyi bağlantı oranı artmadı (−0,006).
4. **Codex'in bulgusu doğrulandı ve keskinleşti.** d = 2 başlangıçlarında saf Bilge sıralaması en iyi bağlantıyı
   C_lambdarank'tan +0,099 [+0,063; +0,136] daha sık ilk sıraya koyuyor. d = 3 ve 4'te tersine C_lambdarank
   +0,33 ile +0,36 önde. Bilge'yi özellik olarak eklemek, onun yakın mesafedeki üstünlüğünü taşımadı.
5. **Kayıplar hâlâ hedeflerde kümeleniyor.** C_lambdarank'in 705 kaybının 652'si, dört oyunun dördünün de
   kaybedildiği 163 hedefte.
6. **Karar: KOŞULLU HAZIR.** Aşamaya göre "hangi sıralayıcıya güvenilir" sorusunun RL ile denenmesine değecek bir
   işaret var. Ancak bu işaretin basit bir kuralla da alınıp alınamayacağı henüz bilinmiyor. Koşullar §7'de.

## 1. Değerlendirme öncesi denetim

- **Dosya bütünlüğü.** Eğitim sonunda kaydedilen 16 dosyanın SHA-256'sı yeniden hesaplandı ve hepsi eşleşti
  (`nav_rankers.pre_evaluation_checks`). Dosyalar: sekiz model, Aşama 4 başlık modeli (`models/title.txt`), seçim
  kümesi ve altı gömme dosyası.
- **Sürümler.** LightGBM 4.7.0, NumPy 2.5.4; eğitimle aynı.
- **Model denetimi.** `audit_v2.json`'a göre özellik adları temsillerle ve eğitim kaydıyla eşleşiyor, ağaç sayıları
  tutuyor.
- **Ayrım.** Eğitim ve durdurma hedefleri seçim kümesine ve pilot hedeflerine karışmıyor.
- **Değerlendirme manifesti.** Aşama 4 başlık modeli artık değerlendirme manifestinde de var.
- **Tamlık denetimi.** Referans seçilmeden önce `check_records` çalıştı. Dokuz adayın her biri seçim kümesinin aynı
  sırada 3.200 görevini oynadı: eksik aday yok, yinelenen görev yok, her ana katmanda 800 oyun var. Denetim
  başarısız olsaydı seçim yapılmayacaktı.
- **Karar kaydı.** `DecisionRecorder` ve `ScoreRecorder` sarmalayıcıları politikanın verdiği eylemi değiştirmeden
  döndürüyor. Bunu bir test doğruluyor: 25 eşleştirilmiş oyunda yol, başarı ve tık sayısı aynı. Kaydedilenler:
  - oyun numarası (seçim kümesindeki çift sırası) ve adım;
  - gerçek d, ilk adayın d'si, bağlantı sayısı;
  - iyi bağlantı sayısı: tamamı ve ilk 10'dakiler;
  - en iyi iyi bağlantının sıfır tabanlı sırası;
  - eşitlik bilgisi: k ve k+1. adayın puanları eşit mi, en iyi iyi bağlantının puanını kaç bağlantı paylaşıyor;
  - başlangıç sayfasındaki bütün iyi bağlantıların kimlikleri ve sıraları.
- **Seçim kuralı.** Ağırlıklandırma ve eşitlik sırası `selection_eval.json`'a yazıldı. Ölçüt, dört ana katmanın
  SPL ortalamalarının eşit ağırlıklı ortalaması. Eşitlikte sırayla: daha az özellik, sonra regresyon, sonra sabit
  kimlik sırası.
- **Testler.** Sentetik testler eşitlik kuralını ve dokuzuncu adayın (Aşama 4) kazanabildiğini doğruluyor. Ayrıca
  eksik aday, yinelenen görev ve uyuşmayan görev sırası durumlarında seçimin reddedildiğini doğruluyor.
- **Eski raporun düzeltmesi.** İkinci paket raporu düzeltildi (`navigasyon-tani.md` §6):
  - sıralar tek tabanlı oldu (medyan 61; çeyrekler 26/61/123; Bilge 11/28/55);
  - `reproduced` alanının yalnız başarı, tık ve göz atma toplamlarını doğruladığı yazıldı;
  - giriş derecesi tablosuna hedef sayıları eklendi (derece 1: 32 hedef).

## 2. Dokuz aday: ana sonuçlar

### 2.1 Bütün adaylar

| Aday | Özellik | Katman eşit SPL | Başarı | 4/4 kayıp hedef | Kayıp (hepsi bütçe) | ms/oyun* |
|---|---:|---:|---:|---:|---:|---:|
| A_regression | 4 | 0,314 | 0,635 | 270 | 1.167 | 85 |
| A_lambdarank | 4 | 0,338 | 0,646 | 257 | 1.134 | 235 |
| B_regression | 8 | 0,417 | 0,757 | 178 | 777 | 137 |
| B_lambdarank | 8 | 0,422 | 0,757 | 179 | 779 | 212 |
| C_regression | 10 | 0,416 | 0,758 | 174 | 775 | 206 |
| **C_lambdarank** | 10 | **0,441** | **0,780** | **163** | **705** | 238 |
| D_regression | 6 | 0,340 | 0,632 | 260 | 1.177 | 212 |
| D_lambdarank | 6 | 0,414 | 0,718 | 204 | 901 | 320 |
| phase4_B_regression | 8 | 0,418 | 0,755 | 181 | 785 | 131 |

\* 8 paralel işçide oyun başına duvar saati; yalnız göreli karşılaştırma içindir.

Çıkmaz sokak ya da seçeneksiz kalma kaybı yok; bütün kayıplar bütçe kaybı. Seçim puanları eşit değil, bu yüzden
eşitlik kuralı devreye girmedi. **N4 referansı `C_lambdarank`**; SHA-256 `f02cecbb…cb094`.

**Yeniden eğitim kontrolü.** Aynı temsille yeniden eğitilen B_regression Aşama 4 modelini yeniden üretiyor. Fark
−0,0008 [−0,0019; +0,0004]; oyunların %93,8'inde başarı ve tık sayısı aynı.

### 2.2 C_lambdarank katmanlara göre (Aşama 4 başlık modeli parantez içinde)

| d | SPL | Başarı | En kısa yol oranı | Kazanılanlarda en kısa | Kazanılanlarda ≤ 1 fazla tık |
|---|---|---|---|---|---|
| 2 | 0,416 (0,405) | 0,792 (0,761) | 0,224 (0,230) | 0,282 (0,302) | 0,467 (0,473) |
| 3 | 0,425 (0,403) | 0,774 (0,754) | 0,211 (0,199) | 0,273 (0,264) | 0,444 (0,421) |
| 4 | 0,453 (0,422) | 0,774 (0,752) | 0,229 (0,185) | 0,296 (0,246) | 0,431 (0,402) |
| 5+ | 0,469 (0,441) | 0,779 (0,751) | 0,185 (0,169) | 0,238 (0,225) | 0,443 (0,401) |

İki modelin de kazandığı oyunlarda C_lambdarank ortalama şu kadar daha az tıkla bitiriyor:
- d = 2: 0,25 tık (591 ortak kazanç);
- d = 3: 1,26 tık;
- d = 4: 1,25 tık;
- d = 5+: 0,81 tık.

### 2.3 Ana 2×2 deney (katman eşit SPL)

| | Regresyon | LambdaRank | LambdaRank − regresyon |
|---|---:|---:|---|
| B | 0,417 | 0,422 | +0,005 [−0,007; +0,018] |
| C | 0,416 | 0,441 | **+0,024 [+0,011; +0,037]** |
| C − B (Bilge katkısı) | −0,0005 [−0,008; +0,007] | **+0,019 [+0,009; +0,029]** | farkların farkı **+0,019 [+0,007; +0,031]** |

Başarıda aynı tablo:
- regresyonda C − B +0,001 [−0,010; +0,012];
- LambdaRank'te C − B +0,023 [+0,009; +0,039];
- farkların farkı +0,023 [+0,004; +0,042].

LambdaRank'teki Bilge katkısı dört katmanın hepsinde sıfırdan büyük: SPL'de +0,016 ile +0,022, başarıda +0,019
ile +0,031.

**Ek Bilge karşılaştırması (D − A).**
- Regresyonda: SPL +0,027 [+0,018; +0,037], başarıda −0,003 [−0,021; +0,014]. Bilge daha kısa yol buluyor ama
  daha çok oyun kazandırmıyor.
- LambdaRank'te: SPL +0,077 [+0,064; +0,090], başarıda +0,073 [+0,053; +0,093].

**Yorum.**
- Bilge tek başına bilgi taşıyor (D − A).
- İki çok dilli gömmenin yanında (C − B) bu bilgi ancak LambdaRank ile kullanılabildi.
- Regresyon amacı fazladan özelliği değerlendiremedi.
- Bu bir seçim kümesi sonucudur. Etkileşimin aralığı geniş, alt sınırı +0,007.

### 2.4 Çevrim dışı Recall ile oyun sonuçları ayrı

Çevrim dışı ölçüm, seçim çiftlerindeki ε-açgözlü TF-IDF gezintilerinin 60.066 durumunda yapıldı. Değerler
@1 / @10 / @50:

| Model | Recall | Oyun SPL |
|---|---|---:|
| C_lambdarank | 0,555 / 0,833 / 0,933 | 0,441 |
| Aşama 4 | 0,521 / 0,819 / 0,928 | 0,418 |
| B_lambdarank | 0,552 / 0,828 / 0,930 | 0,422 |
| D_lambdarank | 0,542 / 0,821 / 0,930 | 0,414 |
| A_regression | 0,493 / 0,795 / 0,917 | 0,314 |

- C_lambdarank − Aşama 4 farkı çevrim dışında @1'de +0,034, @10'da +0,014.
- B_lambdarank çevrim dışında C_lambdarank'e çok yakın (@1 0,552'ye karşı 0,555), oyunda ise 0,019 SPL geride.
- Bu yüzden çevrim dışı Recall sıralamayı oyun sonucuna güvenilir biçimde çevirmiyor. Gezinti durumlarının
  dağılımı ajanın kendi yollarındaki durumlardan farklı.

### 2.5 BFS aday kâhini (C_lambdarank sıralaması)

Kâhin, ilk k aday arasından gerçek uzaklığı en küçük olanı seçiyor:

| k | SPL | Başarı | En kısa yol oranı |
|---|---:|---:|---:|
| 5 | 0,631 | 0,858 | 0,455 |
| 10 | 0,712 | 0,904 | 0,547 |
| 20 | 0,790 | 0,944 | 0,638 |
| 50 | 0,881 | 0,989 | 0,755 |
| hepsi | 1,000 | 1,000 | 1,000 |

- Aşama 4 sıralamasıyla k = 10 kâhini 0,704 / 0,889 idi. C_lambdarank'in aday kümesi biraz daha iyi.
- Bu kâhinler gerçek uzaklığı kullanır; **ulaşılabilir bir RL kazancı değildir**.
- G1 açgözlü politikada k ilk seçimi değiştirmez; k yalnız seçim yapan bir politikanın seçeneklerini belirler.

## 3. Son yaklaşma

### 3.1 Aynı başlangıç durumları (her katmanda 800)

d = 2 başlangıçlarında bir iyi bağlantının ilk k'da olma oranı (birden çok iyi bağlantı sayılır):

| Sıralayıcı | İlk 1 | İlk 5 | İlk 10 | İlk 20 | İlk 50 | İlk 10'daysa ilk sırada |
|---|---:|---:|---:|---:|---:|---|
| C_lambdarank | 0,224 | 0,552 | 0,679 | 0,790 | 0,906 | 179/543 = 0,330 |
| Aşama 4 | 0,230 | 0,516 | 0,648 | 0,780 | 0,885 | 184/518 = 0,355 |
| B_lambdarank | 0,219 | 0,527 | 0,659 | 0,776 | 0,904 | 175/527 = 0,332 |
| C_regression | 0,229 | 0,500 | 0,649 | 0,771 | 0,889 | 183/519 = 0,353 |
| Saf Bilge (2. paket) | 0,323 | — | 0,645 | — | — | — |

Eşleştirilmiş farklar (aynı durumlar, hedef kümeli aralık):
- C_lambdarank − Aşama 4: ilk 10'a girme **+0,031 [+0,011; +0,053]**, ilk sırada iyi bağlantı −0,006
  [−0,028; +0,015].
- C_lambdarank − B_lambdarank: ilk 10 +0,020 [+0,005; +0,035], ilk sıra +0,005 [−0,009; +0,019].
- **Saf Bilge − C_lambdarank, ilk sıra: +0,099 [+0,063; +0,136].** İkisinin de ilk 10'unda iyi bağlantı olan 438
  durumda Bilge 236 kez, C_lambdarank 163 kez en iyi bağlantıyı birinci koyuyor.

Kapsamanın ayrışması (ilk 10'da iyi bağlantı var mı):

| Çift | İkisi | Yalnız ilki | Yalnız ikincisi | Hiçbiri |
|---|---:|---:|---:|---:|
| Aşama 4 / C_lambdarank | 495 | 23 | 48 | 234 |
| B_lambdarank / C_lambdarank | 516 | 11 | 27 | 246 |
| B_regression / C_regression | 501 | 17 | 18 | 264 |
| C_lambdarank / saf Bilge | 438 | 105 | 78 | 179 |

- C_lambdarank ile saf Bilge'nin iki ilk 10 listesinin birleşimi 621/800 durumu kapsıyor (0,776). C_lambdarank tek
  başına 0,679.
- Bu birleşim en çok 20 bağlantıdır ve **k = 10 politikası değildir**. Yalnız tamamlayıcılığı gösterir.
- Bilge özellik olarak C'ye girince bu tamamlayıcılık büyük ölçüde kayboluyor (B/C: 11 ve 27).

Uzak katmanlarda ilk seçimin uzaklığı azaltma oranı:

| Katman | C_lambdarank | Aşama 4 | Saf Bilge |
|---|---:|---:|---:|
| d = 3 | 0,550 | 0,540 | 0,219 |
| d = 4 | 0,856 | 0,851 | 0,500 |
| d = 5+ | 0,986 | 0,985 | 0,887 |

Uzak katmanlarda C_lambdarank saf Bilge'den +0,33, +0,36 ve +0,10 önde.

**Eşitlikler.**
- C_lambdarank'in tam sıralamasında en iyi iyi bağlantı hiçbir d = 2 durumunda başka bir bağlantıyla aynı puanı
  paylaşmıyor. Aşama 4'te bu oran 0,003.
- Yalnız TF-IDF'li regresyonda (A_regression) eşitlikler yaygın: d = 2'de 0,346. Kararlı sıralama orada düğüm
  sırasına düşüyor.

### 3.2 Ajanın kendi yolları

Kapsam: BFS uzaklığı 2 olan kararlar, en az 2 tıklık bütçe kalmışken. Ağırlıklar ayrı tutuldu.

| | C_lambdarank | Aşama 4 |
|---|---|---|
| d = 2'de başlayan (800 durum): iyi bağlantı ilk 10'da | 0,679 | 0,647 |
| Sunulduysa seçilme | 0,330 | 0,355 |
| Sonradan d = 2'ye gelinen durumlar | 15.047 (2.850 oyun) | 16.813 (2.838 oyun) |
| Sunulma: durum / oyun / hedef ağırlıklı | 0,408 / 0,662 / 0,674 | 0,387 / 0,643 / 0,654 |
| Sunulduysa seçilme (durum ağırlıklı) | 0,377 | 0,343 |

Kaybedilen oyunlar üç ayrık gruba ayrıldı:

| Ajan | Kayıp | d = 2'ye hiç ulaşmadı | Ulaştı, iyi bağlantı hiç ilk 10'a girmedi | Girdi ama seçilmedi |
|---|---:|---:|---:|---:|
| C_lambdarank | 705 | 134 (%19) | 361 (%51) | 210 (%30) |
| Aşama 4 | 785 | 138 | 411 | 236 |
| Saf Bilge (2. paket) | 681 | 166 | 232 | 283 |

- C_lambdarank'in kazancı çoğunlukla "hiç sunulmadı" grubunda (−50 oyun). "Sunuldu ama seçilmedi" grubunda −26.
- Saf Bilge'de bu gruplar ters ağırlıkta: daha çok sunuyor, daha az uzak navigasyon başarıyor.
- Kayıp oyun kapsamından genel üstünlük çıkarılmadı. Saf Bilge'nin katman eşit SPL'si 0,363, C_lambdarank'inki
  0,441.

### 3.3 Hedeflere göre kümelenme

| Sıralayıcı | Hiç kaybı olmayan | 1/4 | 2/4 | 3/4 | 4/4 kayıp hedef | Kayıpların 4/4 hedeflerdeki payı |
|---|---:|---:|---:|---:|---:|---|
| C_lambdarank | 611 | 11 | 3 | 12 | 163 | 652 / 705 = %92,5 |
| Aşama 4 | 591 | 9 | 5 | 14 | 181 | 724 / 785 = %92,2 |

Hedefin giriş derecesine göre kayıp oranı (her sınıfta hedef ve oyun sayısı):

| Giriş derecesi | 1 | 2 | 3–5 | 6–10 | 11–30 | > 30 |
|---|---|---|---|---|---|---|
| Hedef / oyun | 32 / 128 | 23 / 92 | 73 / 292 | 105 / 420 | 246 / 984 | 321 / 1.284 |
| C_lambdarank | 0,750 | 0,620 | 0,418 | 0,395 | 0,214 | 0,041 |
| Aşama 4 | 0,836 | 0,674 | 0,459 | 0,471 | 0,227 | 0,048 |

Kümelenme sürüyor. Derecesi 1 olan yalnız 32 hedef var; bu sınıftaki oran bir hedefin dört oyunuyla 0,03 kadar
oynayabilir.

## 4. Eski B2 sapmaları (ikinci paketin karşıolgusal kayıtları)

Her örnek, RL'nin ilk adaydan farklı bir aday seçtiği tek bir karar anı. İki dal karşılaştırılıyor: RL'nin tıkı ve
zorlanan ilk aday; ikisi de aynı dondurulmuş politikayla devam ediyor. Değer: SPL farkı (RL − ilk aday), hedef
kümeli aralıkla.

| Model | d = 2 | d ≥ 3 | d = 2, ilk adım hariç | d ≥ 3, ilk adım hariç |
|---|---|---|---|---|
| c0,02 t0 | n 335: +0,072 [+0,043; +0,099] | n 1.424: +0,008 [+0,001; +0,016] | n 262: +0,046 [+0,022; +0,070] | +0,008 [+0,001; +0,015] |
| c0,02 t1 | n 270: +0,093 [+0,058; +0,128] | n 873: +0,000 [−0,006; +0,006] | n 235: +0,075 [+0,040; +0,112] | +0,001 [−0,005; +0,007] |
| c0,02 t2 | n 266: +0,035 [+0,015; +0,058] | n 896: +0,005 [−0,001; +0,010] | n 232: +0,028 [+0,014; +0,044] | +0,004 [−0,001; +0,009] |
| c0,03 t0 | n 643: +0,100 [+0,078; +0,126] | n 1.500: +0,015 [+0,008; +0,023] | n 544: +0,072 [+0,051; +0,096] | +0,014 [+0,007; +0,021] |
| c0,03 t1 | n 410: +0,131 [+0,096; +0,165] | n 1.196: +0,005 [−0,003; +0,012] | n 322: +0,100 [+0,065; +0,133] | +0,004 [−0,002; +0,011] |
| c0,03 t2 | n 683: +0,096 [+0,073; +0,122] | n 1.479: +0,006 [−0,001; +0,013] | n 564: +0,074 [+0,052; +0,100] | +0,003 [−0,003; +0,010] |

Kalan bütçe ve ilk karar ayrımı:
- **İlk karar.** Kazanç +0,073 ile +0,143 arasında (n 46–240); sonraki kararlarda +0,009 ile +0,030.
- **Kalan bütçe 90+.** +0,035 ile +0,077; 50–89'da +0,004 ile +0,009; 50'nin altında sıfır.

Sonuç:
- d = 2'deki sapmaların avantajı ilk adım hariç tutulunca küçülüyor ama altı modelin hepsinde sürüyor
  (+0,028 ile +0,100; aralıklar sıfırı dışlıyor).
- d ≥ 3'te etki sıfıra yakın.

Sınırlar:
- Her oyundan yalnız bir uygun sapma örneklendi.
- Farklı tohumlar aynı görevleri paylaşabilir; bu yüzden altı model bağımsız tekrar değil.
- Sonuç yalnız bu karar anlarındaki seçimin etkisidir; bütün oyunlara genellenemez.
- İlk adaydan daha az hub tercih edilmesi, bütün yolun hub'lardan kaçındığını göstermez.

## 5. Codex bulgularının bağımsız doğrulaması

Codex'in kontrol betiği salt okunur çalıştırıldı ve çıktıların hepsi ikinci paket kayıtlarıyla eşleşti.

1. **Aynı 800 d = 2 başlangıcında saf Bilge ile LightGBM (Aşama 4).** İlk 10 kapsaması benzer: −0,0025
   [−0,038; +0,033]. Bilge en iyi bağlantıyı ilk sıraya daha sık koyuyor: +0,093 [+0,059; +0,126].
   **Doğrulandı.**
2. **Bilge yakın hedeflerde, LightGBM uzak hedeflerde daha iyi.** Saf Bilge'nin SPL'si:
   - d = 2'de 0,487, Aşama 4'te 0,405;
   - d = 3, 4 ve 5+'da 0,320 / 0,308 / 0,337, Aşama 4'te 0,403 / 0,422 / 0,441.

   **Doğrulandı.**
3. **B2 sapmaları kararda d = 2 iken daha çok SPL kazandırıyor.** **Doğrulandı** (§4).
4. **İlk hamleler çıkarılınca bu avantaj sürüyor mu?** Evet: altı modelde +0,028 ile +0,100. Etki küçülüyor ama
   kaybolmuyor.
5. **Bilge LambdaRank ile birleşince avantajlar korunuyor mu?** **Kısmen.**
   - LightGBM'in uzak mesafe gücü korunuyor, hatta artıyor: d = 3–5+ SPL farkı +0,022 ile +0,032.
   - Bilge'nin d = 2'de ilk sıraya doğru bağlantıyı koyma üstünlüğü taşınmıyor: C_lambdarank'in ilk sıra oranı
     0,224, saf Bilge'ninki 0,323.
   - Birleşim çoğunlukla kapsamayı artırıyor (+0,031), seçimi iyileştirmiyor.

## 6. Kararın soruları

**Yeni sıralayıcı son yaklaşmada neyi düzeltti?**
- Doğru bağlantının ilk 10'a girmesini düzeltti: başlangıçta +0,031, yolda sunulma 0,387'den 0,408'e.
- Son yaklaşmadaki başarıyı düzeltti: d = 2'de başarı +0,031 [+0,013; +0,050].
- İlk sıradaki seçimi düzeltmedi: iyi bağlantı ilk 10'daysa onu birinci koyma oranı yaklaşık 1/3 olarak kaldı.
- d = 2 SPL kazancı belirsiz: +0,011 [−0,007; +0,029].

**Uzak görevlerde ne kazandı, ne kaybetti?**
- d = 3, 4 ve 5+'da SPL +0,022 ile +0,032, başarı +0,020 ile +0,028; aralıkların hepsi sıfırı dışlıyor.
- Ortak kazanılan oyunlarda 0,8–1,3 tık daha az.
- Aşama 4'e göre kaybettiği bir katman yok.

**Başarısızlıkların hedeflerde kümelenmesi sürüyor mu?**
- Evet. Kayıpların %92,5'i 4/4 kaybedilen 163 hedefte.
- Giriş derecesi 1–2 olan hedeflerde kayıp oranı hâlâ 0,62–0,75.

**Hangi sorun aday üretiminden, hangisi aday seçiminden?** C_lambdarank'in 705 kaybı:
- %51'i ilk 10'a hiç girmeyen iyi bağlantı. Bu aday üretimi ve sıralama derinliği sorunudur; k = 10 havuzu
  içinde çözülemez.
- %30'u sunulup seçilmeyen iyi bağlantı. Bu seçim sorunudur ve bir RL politikasının k = 10 içinde
  etkileyebileceği kısımdır.
- %19'u d = 2'ye hiç gelemeyen uzak navigasyon.

Gerçek uzaklığı kullanan k = 10 kâhini SPL'yi 0,441'den 0,712'ye çıkarıyor. Bu, mükemmel seçimin üst sınırıdır,
hedef değildir.

**RL gözleminde bu ayrımı yapabilecek bir sinyal var mı?**
- Hipotez: **"Hedefe yakınım" durumu ücretsiz bilgiden kestirilebilir. Yakın durumda saf Bilge sıralamasının ilk
  seçimine, uzak durumda C_lambdarank'e güvenmek SPL'yi artırır.**
- Gerçek d bilinmeden uygulanabilir bir ölçü: regresyon başlık modelinin ilk aday için tahmin ettiği uzaklık.
- Mevcut kayıtlarda ayırt ediciliği: hiç göz atmayan ajanın 112.634 kararında, "sayfa d = 2'de" ile "d ≥ 3"
  durumlarını AUC 0,741 ile ayırıyor. TF-IDF benzerliği 0,623'te kalıyor.
- Bu orta düzey bir sinyal. Durum ağırlıklıdır: uzun kayıp oyunlar çok durum katkılar.
- Saf Bilge ile C_lambdarank arasında oyun başına geriye dönük en iyiyi seçmek SPL'yi 0,534'e, başarıyı 0,861'e
  çıkarırdı. Bu ulaşılamaz bir sınırdır; politika değildir. Yine de iki sıralayıcının farklı görevlerde
  kazandığını gösteriyor.

**Merkezî soru: Bir ajan aşamaya göre hangi sıralayıcıya güveneceğini öğrenebilir mi?**
- Lehte veriler:
  - d = 2 başlangıçlarında saf Bilge'nin ilk sıra üstünlüğü (+0,099);
  - uzak katmanlarda C_lambdarank'in ezici üstünlüğü (+0,33);
  - B2 sapmalarının yalnız d = 2'de kazandırması;
  - aşamanın gözlemden orta düzeyde kestirilebilmesi (AUC 0,74).
- Aleyhte veriler:
  - Güçlü bir denetimli sıralayıcı (C_lambdarank), RL olmadan Aşama 4'ün üzerine +0,023 SPL ekledi.
  - Faydanın büyük kısmı tek bir eşik kuralıyla da alınabilir. O zaman RL'nin katkısı sıfıra yakın kalabilir.
  - d = 2 kararları, ajan yollarındaki kararların yalnız yaklaşık %16'sı.
- Yani soru açık. Önce RL'siz bir kuralla, sonra RL ile sınanmalı.

## 7. Önerilen RL deneyi (yalnız kâğıt üzerinde; eğitim başlatılmadı)

En küçük anlamlı deney: **G1, k = 10, bütçe 100, göz atma yok, N4 = C_lambdarank.**

- **Aday listesi.** C_lambdarank'in ilk 10 adayı. Protokolün k = 10 tanımı değişmiyor.
- **Eylem (2 seçenek).**
  - a0: listenin ilk adayı (N4 davranışı);
  - a1: aynı 10 aday içinde hedef girişine Bilge benzerliği en yüksek aday.

  İkisi aynıysa karar maskelenir. Eylem kümesi bilinçli olarak küçük tutuldu: beşinci aşama, 10 aday arasında
  serbest seçimin öğrenilmesinin zor olduğunu gösterdi. İkili eylem doğrudan merkezî soruyu sınıyor.
- **Gözlem (yalnız ücretsiz bilgi).**
  - Adım ve kalan bütçe.
  - C_lambdarank puanları: ilk iki aday arasındaki fark ve dağılımın entropisi.
  - Bilge benzerlikleri: en yüksek değer ve fark.
  - İki sıralayıcının uyumu: a0 = a1 mi, a0'ın Bilge sırası.
  - Regresyon başlık modelinin ilk aday için uzaklık tahmini (aşama kestirimi).
  - Sayfanın bağlantı sayısı, ziyaret edilen sayfa sayısı, izinli derece özelliği.
  - BFS, gerçek uzaklık, hedefin gelen komşuları ve ziyaret edilmemiş adayların girişleri yok.
- **Ödül.** Hedefe ulaşınca +1, her tıkta −0,01; uzaklığa dayalı şekillendirme yok. Gerçek uzaklık yalnız
  değerlendirmede SPL için kullanılır.
- **Algoritma.** Beşinci aşamanın MaskablePPO ayarları: öğrenme oranı 1e-4, kırpma 0,1, target_kl 0,02, entropi 0,
  4 paralel ortam. Taklitle başlatma yok; bu yasak kapsamda ve ayrıca onay gerektirir.
- **Veri.**
  - Eğitim: sıralayıcı eğitim bölümünün hedefleri. Seçim, teyit ve test hedefleri hariç.
  - Ara kayıt seçimi: eğitim bölümünden sabit tohumla ayrı çekilen 1.000 çift.
  - Seçim kümesi yalnız son geliştirme ölçümü içindir.
- **Erken durdurma.** En çok 300.000 adım; ara kayıtlar 50k, 100k, 200k ve 300k. Doğrulama SPL'si iki ardışık ara
  kayıtta "hep a0"ın 0,02'den fazla altına düşerse o tohum durdurulur.
- **Tohumlar.** 3.
- **Kontroller.**
  - Sabit politikalar: hep a0 (= N4), hep a1, önceden kaydedilmiş eşik kuralı.
  - **Negatif kontrol:** aynı PPO, gözlem özellikleri durumlar arasında karıştırılmış olarak. Öğrenilen geçiş
    oranında rastgele seçim de ikinci bir negatif kontroldür.
- **Hesap bütçesi ve tahmini süre.**
  - Beşinci aşamada 300k adımlık eğitim, Aşama 4 sıralayıcısıyla 18–22 dakika sürdü.
  - C_lambdarank oyun başına yaklaşık 1,8 kat yavaş (238 ms'ye karşı 131 ms). Bilge benzerliği ucuz.
  - Tohum başına yaklaşık 35–40 dakika eğitim. 3 tohum, ikişer paralel: yaklaşık 1,5 saat.
  - Ara kayıt ölçümleri yaklaşık 15 dakika; seçim kümesi ölçümleri yaklaşık 10 dakika.
  - **Toplam yaklaşık 2–2,5 saat.**
- **Başarı ölçütleri (önceden kayıt).**
  - (a) Üç tohumun ortalaması katman eşit SPL'de N4'ün en az +0,015 üzerinde ve hedef kümeli aralık sıfırı dışlıyor.
  - (b) Hiçbir katmanda 0,01'den fazla kayıp yok.
  - (c) Eşik kuralını ve iki negatif kontrolü geçiyor.
  - (d) Kazanç d = 2 kararlarında yoğunlaşıyor.

  Seçimde geçerse teyit kümesine yalnız ayrı onayla gidilir.
- **Dürüst uyarı.** Güçlü referans RL gerekçesini zayıflatıyor. Eşik kuralı ölçütlerin çoğunu tek başına
  sağlarsa RL'nin ek katkısı tartışmalı olur. O zaman doğru sonuç "denetimli sıralayıcı + basit aşama kuralı
  yeterli" olur.

## 8. Karar: **KOŞULLU HAZIR**

Gerekçe:
- Aşamaya bağlı güven işareti güçlü ve dört bağımsız ölçümde tutarlı (§6).
- Aşamanın gözlemden kestirilebilmesi orta düzeyde.
- a1 eyleminin, C_lambdarank'in ilk 10'u içinde Bilge'ye göre yeniden sıralama, değeri henüz ölçülmedi. Saf
  Bilge'nin üstünlüğü kısmen ilk 10'un dışındaki bağlantılardan geliyor olabilir.

Eğitimden önce sağlanması gereken koşullar; her biri ayrı onayla:

1. **Eylem tasarımının onayı.** k = 10 listesi içinde ikili "hangi sıralayıcı" eylemi protokole ek olarak
   kaydedilmeli.
2. **Eğitimsiz bir kural ve tavan ölçümü.** Bu bir değerlendirme koşusudur ve yaklaşık 10 dakika sürer:
   - seçim kümesinde "hep a1";
   - eşiği eğitim bölümünde önceden sabitlenmiş tek bir eşik kuralı;
   - ilk 10 içindeki Bilge yeniden sıralamasının d = 2 ilk sıra oranı.

   a1 d = 2'de a0'ı geçmiyorsa ya da kural N4'ü hiç geçmiyorsa karar **HAZIR DEĞİL**'e döner.
3. **Başarı ölçütlerinin ve negatif kontrolün önceden kaydı** (§7).

Bu koşullar sağlanmadan RL eğitimi başlatılmayacak.

## 9. Açık işler

- **Derece özelliği ablasyonu.** Protokoldeki derece özelliği ablasyonu yeni model eğitimi gerektirdiği için
  yapılmadı; açık iş olarak kalıyor.
- **N6.** Ücretli bilgi deneyi ek model gerektirdiği için yapılmadı. Literatür incelemesi bağımsız kaldı; N6 için
  doğrulanmamış bir özgünlük iddiası yok.
- **Kümelenen hedefler.** 163 hedefteki %92,5 kayıp payı için aday üretimini değiştiren yaklaşımlar ayrı bir
  soru. Örnekler: daha geniş havuz ya da ücretli bilgi.

## 10. Komutlar, dosyalar ve süreler

```
cd src
python -m nav_rankers evaluate --workers 8 --oracle-k 5,10,20,50,all   # 954,5 s, 9 aday + 5 kâhin
python -m nav_rankers_report                                           # 46 s
python -m nav_rankers_report --bilge                                   # ~10 s, 2. paket kayıtları
```

Çıktılar `data/interim/trwiki/20261001/nav/rankers_v1/` altında:

- `selection_eval.json` (sha256 `0d22d95e…891b`): seçim puanları, seçim kuralı, ön denetim, referans.
- `evaluate_manifest.json`: komut, sürümler (Python 3.13.7, NumPy 2.5.4, LightGBM 4.7.0) ve girdi dosyalarının
  SHA-256'sı (Aşama 4 başlık modeli dahil).
- `selection_games_{aday}.npz` (9) ve `selection_games_oracle{5,10,20,50,all}_C_lambdarank.npz` (5).
- `selection_decisions_{aday}.npz` (9): karar kayıtları; sıralar sıfır tabanlı, −1 = iyi bağlantı yok.
- `selection_analysis.json` (sha256 `d1074fd7…6cae`) ve `selection_bilge_comparison.json`
  (sha256 `e81505a7…73a1`).

Kod:
- `src/nav_rankers.py`: ön denetim, karar kaydı, tamlık denetimi.
- `src/nav_rankers_report.py`: analizler.

Testler: `tests/test_navigation_protocol.py` (+2) ve `tests/test_nav_rankers_report.py` (5).
