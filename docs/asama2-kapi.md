# Aşama 2 kapısı: Wikispeedia doğrulaması

Geliştirme Planı'ndaki kapı:

> Açgözlü TF-IDF ajanının sonuçları, West ve Leskovec'in aynı veride yayımladığı benzerlik tabanlı
> ajanla karşılaştırılmış ve fark açıklanabiliyor; değerlendirme aynı tohumla tekrarlandığında aynı
> sonucu veriyor.

Karşılaştırılan çalışma: R. West, J. Leskovec. *Automatic Versus Human Navigation in Information
Networks.* ICWSM 2012. Makaledeki benzerlik tabanlı ajan (SBN), bu projedeki
`greedy-tfidf-noloop` ajanıdır: hedefe TF-IDF kosinüsü en yüksek, daha önce ziyaret edilmemiş linke
gider; aday kalmazsa geri döner.

## 1. Kurulumun makaleyle aynı olduğunun kontrolü

| | Bu proje | Makale |
|---|---|---|
| Madde sayısı | 4.604 | 4.604 |
| En büyük güçlü bağlı bileşen | 4.051 | 4.051 |
| Bileşen içinde ortalama / medyan / en uzun en kısa yol | 3,18 / 3 / 9 | 3,18 / 3 / 9 |
| BFS ile veri setindeki mesafe matrisi | 4.604 × 4.604 hücrenin tamamı aynı | — |

Graf, BFS ve güçlü bağlı bileşen sıfırdan yazıldı (`src/wikirace/graph.py`); testlerde networkx ile
karşılaştırılıyor.

## 2. Protokol

Makaledeki iki test seti aynen kuruldu:

- **İnsan test seti:** En az 4 kez tamamlanmış görevler. Her görevin insan performansı, tamamlanan
  oyunların medyan uzunluğudur. Oyunu bırakma yok (ρ = 0).
- **Rastgele test seti:** En büyük güçlü bağlı bileşenden düzgün dağılımlı 100.000 çift. Ajan her
  adımda ρ = 0,005 olasılıkla oyunu bırakır; bırakılan oyunlar ek yük ve uzun yol hesabına girmez.

Ölçütler makaledekiyle aynıdır: ek yük = yol uzunluğu / en kısa yol uzunluğu; uzun yol = en kısa
yolun iki katından uzun yol. Yol uzunluğu geri dönüşleri de sayar.

## 3. Sonuçlar

Makale sayıları metinde yalnızca kısmen verilir (insanlar için "yaklaşık 2 kat" ve %29 uzun yol).
SBN değerleri makalenin 1. şeklindeki çubuklardan okunmuştur ve yaklaşıktır (yaklaşık ±0,1 ve ±2 puan).

| | Bu proje, proje kuralları | Bu proje, makalenin Algoritma 1'i | Makale |
|---|---|---|---|
| **İnsan test seti** (görev sayısı) | 1.949 | 1.949 | 1.200 |
| İnsanlar: ortalama ek yük | 1,97 | 1,97 | ≈ 2 |
| İnsanlar: uzun yol | %30,9 | %30,9 | %29 |
| SBN: ortalama ek yük | 1,62 | 1,89 | ≈ 1,8 |
| SBN: uzun yol | %12,5 | %14,4 | ≈ %16 |
| **Rastgele test seti** (100.000 çift) | | | |
| SBN: ortalama ek yük | 2,50 | 2,90 | ≈ 2,7 |
| SBN: uzun yol | %22,1 | %22,9 | ≈ %25 |
| SBN: bırakılan oyun | %5,8 | %8,2 | — |

## 4. Farkın açıklaması

**Adım sayımı (en büyük etken).** Makaledeki Algoritma 1 bir yığın kullanır. Bir sayfanın bütün
komşularını, daha önce ziyaret edilmiş olanlar dahil, yığına koyar. Yığından çıkan her sayfa, daha önce
ziyaret edilmiş olsa bile bir adım sayılır. Buna karşılık çıkmazdan geri dönüşü ayrıca saymaz. Bu
projenin kuralı (öneri belgesi) ise ziyaret edilmiş sayfaları hiç aday saymaz ve her geri dönüşü bir
adım sayar. Algoritma 1 harfiyen uygulandığında (`--rules west-leskovec`, `src/wikirace/westleskovec.py`)
insan test setinde SBN'nin ek yükü 1,62'den 1,89'a çıkar ve makaledeki ≈ 1,8'e yaklaşır. Rastgele
sette de makale değeri iki sayım kuralının sonuçları arasında kalır (2,50 ile 2,90 arası, makale ≈ 2,7).

**İnsan test setinin büyüklüğü.** Makale 2012'de 30 binden fazla yolla çalışmıştır. Bugünkü veri seti
51.318 tamamlanmış yol içerdiği için en az 4 kez oynanmış görev sayısı 1.200 değil 1.949'dur. İnsan
ölçütlerinin makaleyle neredeyse aynı çıkması (1,97 ile ≈ 2, %30,9 ile %29) iki setin karşılaştırılabilir
olduğunu gösterir.

**TF-IDF ayrıntıları.** Makale yalnızca "standart TF-IDF kosinüsü" der. Bu projede ağırlık
(1 + log tf) · log(N/df); sözcükler harf ve rakamlardan oluşur, kök bulma ve durak sözcük listesi
yoktur (`src/wikirace/tfidf.py`). Eşit puanlı adaylarda seçim sırası da makalede belirtilmez. Kalan
küçük farklar (ör. rastgele sette 2,90 ile ≈ 2,7) bu belirtilmemiş ayrıntılardan ve şekilden okuma
hassasiyetinden kaynaklanabilir.

**Sonuç.** Aynı veri ve aynı test setleriyle, makalenin sayım kuralı uygulandığında SBN sonuçları
makaledekilerle aynı aralıktadır. Proje kurallarıyla görülen daha iyi sonuç, geri dönüşlerin ve
ziyaret edilmiş sayfaların farklı sayılmasından kaynaklanır.

## 5. Tekrarlanabilirlik

Her oyunun rastgele üreteci (tohum, oyun no) çiftinden türetilir. Sonuçlar oyunların sırasından
bağımsızdır ve aynı tohumla aynen tekrarlanır. Kontrol: aynı tohumla iki çalıştırmada sonuç tablosu ve
oyun bazında CSV (8.000 satır) bayt bayt aynıdır; farklı tohum farklı sonuç verir. Bu özellik
`tests/test_pairs_and_evaluate.py` içinde de test edilir.

## 6. Proje protokolünde zorluk seviyelerine göre sonuçlar

Proje kuralları, 100 adım sınırı, her en kısa yol uzunluğundan 500 çift. Hücreler: başarı / ortalama
ek yük.

| ajan | genel başarı | ort. ek yük | uzun yol | ℓ*=1 | ℓ*=2 | ℓ*=3 | ℓ*=4 | ℓ*=5 | ℓ*=6 |
|---|---|---|---|---|---|---|---|---|---|
| random | %43,5 | 7,69 | %54,4 | %100 / 1,00 | %44 / 16,40 | %43 / 11,31 | %41 / 9,63 | %30 / 9,04 | %3 / 10,72 |
| greedy-tfidf | %75,0 | 1,19 | %2,4 | %100 / 1,00 | %90 / 1,21 | %77 / 1,31 | %74 / 1,24 | %66 / 1,21 | %43 / 1,24 |
| greedy-tfidf-noloop | %96,5 | 1,86 | %16,9 | %100 / 1,00 | %99 / 1,78 | %97 / 2,16 | %97 / 1,87 | %97 / 1,90 | %89 / 2,52 |
| bfs | %100 | 1,00 | %0 | %100 / 1,00 | %100 / 1,00 | %100 / 1,00 | %100 / 1,00 | %100 / 1,00 | %100 / 1,00 |

Hafızasız açgözlü ajan (`greedy-tfidf`) ya hedefe neredeyse en kısa yoldan varır ya da iki sayfa
arasında döngüye girip adım sınırına takılır; başarısı yol uzadıkça düşer. Döngü önleme başarıyı
%75'ten %96,5'e çıkarır, karşılığında geri dönüşler ek yükü artırır (bkz. Ebrahimi vd. 2025).

## 7. Yeniden üretmek için

```bash
wikirace eval --test-set human --max-steps 0 --agents random,greedy-tfidf-noloop,bfs
wikirace eval --test-set human --rules west-leskovec --agents random,greedy-tfidf-noloop,bfs
wikirace eval --test-set random --pairs 100000 --give-up 0.005 --max-steps 0 --agents random,greedy-tfidf-noloop,bfs
wikirace eval --test-set random --pairs 100000 --give-up 0.005 --rules west-leskovec --agents random,greedy-tfidf-noloop,bfs
wikirace eval --test-set stratified --per-level 500 --max-steps 100
```
