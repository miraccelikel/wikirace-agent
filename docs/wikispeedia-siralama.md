# Wikispeedia’da bağlantı sıralaması ve uzun rotalar

14 Aralık 2026

**LambdaRank, önceki mesafe regresyonuna göre rastgele görevlerde ortalama yol oranını 6,45–7,34’ten
3,03–3,33’e indirdi.** MiniLM eklenen model, insanların oynadığı görevlerde üç tohumda da 1,61–1,69
aralığında kaldı. Rastgele görevlerde ise SARSA üç tohumun ikisinde daha çok görevi tamamladı ve
ortak görevlerde daha kısa yollar buldu. Bu deney SARSA’ya karşı tutarlı bir üstünlük göstermiyor.

## 1. Aynı komşular arasında doğrudan sıralama

[Önceki deneyin](rl-oncesi-deneyler.md) hedef bölmesini, görevlerini, SARSA eğitimini ve
[West–Leskovec arama kurallarını](https://cs.stanford.edu/~jure/pubs/navigating-icwsm12.pdf) koruduk.
Başlangıç ve hedefi aynı olan görevlerde ajanlar aynı komşuları görebiliyor. Yığına en yüksek puanlı
aday en son giriyor ve ilk o ziyaret ediliyor. Hedef bağlantısı varsa otomatik seçiliyor.
İnsanların oynadığı 283 görev, mevcut veride test hedeflerine düşen alt küme. Makaledeki örneklem
farklı olduğu için karşılaştırma burada yeniden eğitilen SARSA ile yapıldı. Önceki SARSA öğrenme
hızı seçimi insan görevlerinden yararlandığı için bu alt kümedeki bulgular keşif amaçlıdır.

Her tohumda 20.000 eğitim, 2.000 doğrulama çifti kullanıldı. Her başlangıç sayfasının komşuları
tek sıralama grubu oluşturuyor. Tek seçenekli veya hedefe doğrudan bağlı durumlar eğitimden çıkarıldı.
BFS uzaklığını azaltan bağlantıya 2, koruyana 1, artırana veya hedeften kopuk olana 0 etiketi verildi.
Ajan oyun sırasında gerçek uzaklıkları görmüyor. Böylece önceki regresyona göre hem eğitim amacı
hem de zorunlu seçimlerin eğitimdeki payı değişti. SARSA kendi rotalarında deneyim topluyor.

LightGBM LambdaRank, doğrulama NDCG@1 ölçütünde 20 tur iyileşme görülmeyince durdu. Üst sınır 300
ağaç, sıralama kaybında kesme düzeyi 4. Eğitim tohumları 0, 1, 2. Hedef bölmesi ve rastgele test
çiftleri için tohum 0. Her oyunda bırakma kararı aynı oyun numarasından türetilen diziyi kullanıyor.

## 2. MiniLM ve E5’in katkısı

Klasik özellikler derece, tam metin TF-IDF, bağlantı benzerliği ve kategori uzaklığı.
Her bir gömme modelini bunlara ayrı ayrı ekledik. Başlığı ve giriş metnini birleştirerek 4.604 madde
için birim uzunlukta vektörler çıkardık. Ek üç özellik aday–hedef, sayfa–aday ve sayfa–hedef
kosinüsleri. Bu protokolde her adayın benzerliği ücretsiz. Türkçe oyundaki göz atma kuralı uygulanmıyor.

| Model | Girdi | Ağaç sayısı (0 / 1 / 2) | Doğrulama NDCG@1 (0 / 1 / 2) |
|---|---|---|---|
| LambdaRank | Klasik özellikler | 64 / 58 / 50 | 0,824 / 0,821 / 0,820 |
| + MiniLM | paraphrase-multilingual-MiniLM-L12-v2, 384 boyut | 65 / 88 / 35 | 0,823 / 0,820 / 0,818 |
| + E5 | multilingual-e5-base, 768 boyut, her metinde `query: ` öneki, en çok 256 belirteç | 46 / 64 / 55 | 0,822 / 0,820 / 0,820 |

### Yol uzunluğu ve tamamlama

Ek yük, her oyundaki tıklama sayısının en kısa yol uzunluğuna oranının ortalaması. Uzun yol oranı,
bu değerin 2’yi geçtiği oyunların payı. İnsan görevlerinin 283’ü de her koşulda tamamlandı.
5.000 rastgele görevde her adımda bırakma olasılığı 0,005. Her satırdaki oranlar o ajanın tamamladığı
görevler üzerinden hesaplandı. Zor görevlerin elenmesi ortalamayı düşürebildiği için tamamlanan
oyun sayısı da gösterildi.

| Tohum | Ajan | İnsan ek yük | İnsan uzun yol | Rastgele tamamlanan | Rastgele ek yük | Rastgele uzun yol |
|---|---|---:|---:|---:|---:|---:|
| 0 | LambdaRank | 3,330 | %16,96 | 4436 | 3,328 | %20,15 |
| 0 | + MiniLM | 1,652 | %15,90 | 4493 | 3,167 | %19,23 |
| 0 | + E5 | 1,671 | %14,49 | 4419 | 3,352 | %20,28 |
| 0 | SARSA | 1,605 | %15,90 | 4586 | 2,931 | %20,13 |
| 1 | LambdaRank | 1,676 | %15,19 | 4426 | 3,143 | %19,48 |
| 1 | + MiniLM | 1,613 | %13,78 | 4458 | 3,182 | %18,10 |
| 1 | + E5 | 1,665 | %14,13 | 4433 | 3,064 | %18,52 |
| 1 | SARSA | 1,681 | %14,49 | 4580 | 2,822 | %19,63 |
| 2 | LambdaRank | 2,952 | %14,49 | 4422 | 3,034 | %20,33 |
| 2 | + MiniLM | 1,692 | %15,19 | 4390 | 2,926 | %20,23 |
| 2 | + E5 | 2,760 | %12,37 | 4461 | 3,120 | %19,05 |
| 2 | SARSA | 19,240 | %14,49 | 4126 | 3,209 | %14,28 |

### Aynı rastgele görevlerde farklar

Her hücrede iki ajanın da bitirdiği görev sayısı, ardından satırdaki ajanın referansa göre ortalama
ek yük farkı ve %95 güven aralığı yer alıyor. Eksi değer satırdaki ajanın daha kısa yol bulduğunu
gösteriyor. Her tohumda hedef bazında 2.000 eşleştirilmiş önyükleme örneği kullanıldı. Aralıklar
eğitim tohumları arasındaki değişkenliği kapsamıyor. Çoklu karşılaştırma düzeltmesi uygulanmadı.

| Tohum | Ajan | SARSA’ya göre | Klasik LambdaRank’e göre |
|---|---|---|---|
| 0 | LambdaRank | 4372 / 0,612 [0,239 ile 1,014] | — |
| 0 | + MiniLM | 4412 / 0,428 [0,024 ile 0,837] | 4366 / -0,313 [-0,572 ile -0,065] |
| 0 | + E5 | 4356 / 0,572 [0,235 ile 0,916] | 4338 / -0,043 [-0,282 ile 0,193] |
| 1 | LambdaRank | 4366 / 0,590 [0,290 ile 0,917] | — |
| 1 | + MiniLM | 4385 / 0,572 [0,186 ile 1,055] | 4380 / -0,106 [-0,413 ile 0,234] |
| 1 | + E5 | 4372 / 0,545 [0,246 ile 0,893] | 4350 / 0,037 [-0,204 ile 0,298] |
| 2 | LambdaRank | 3981 / -0,520 [-0,910 ile -0,176] | — |
| 2 | + MiniLM | 3948 / -0,470 [-0,891 ile -0,077] | 4325 / -0,035 [-0,212 ile 0,142] |
| 2 | + E5 | 4007 / -0,496 [-0,892 ile -0,037] | 4370 / -0,044 [-0,275 ile 0,215] |

MiniLM, klasik LambdaRank ile ortak rastgele görevlerde üç tohumda da daha düşük ortalama verdi.
Yalnızca tohum 0’da aralık sıfırı dışladı. E5’in klasik modele göre üç aralığı da sıfırı içerdi.
İnsan görevlerinde MiniLM’in en kötü üç oyununun fazla tıklamalardaki payı %12,59–15,74 arasındaydı.
Klasik LambdaRank’te bu pay tohum 0 ve 2’de %75’i aştı. MiniLM’in daha istikrarlı ortalaması
özellikle bu uç örneklerdeki farkla birlikte değerlendirilmeli.

## 3. SARSA neden çok uzun rotalara sapıyor?

İnsan görevlerinde her ziyaretin sırasını kaydettik. Fazla tıklama, tıklama sayısından en kısa yolun
çıkarılmasıyla hesaplandı. Tekrar, daha önce görülen bir sayfanın yığından yeniden alınmasıdır.

| Tohum | Toplam fazla tıklama | Tekrar | En fazla fazlalık yaratan hedef | Bu hedefte fazla tıklama | Hedef hariç ek yük |
|---|---:|---:|---|---:|---:|
| 0 | 474 | 82 | Apple | 64 | 1,518 |
| 1 | 570 | 112 | Pac-Man | 85 | 1,612 |
| 2 | 19.694 | 16.833 | Pac-Man | 12.448 | 8,374 |

Tohum 2’de beş Pac-Man görevi bütün fazla tıklamaların %63,2’sini oluşturdu. Bu hedefe doğrudan
bağlanan altı madde var. Testteki farklı insan hedeflerinin medyanı 29,5. Aynı beş görevin tohum 1’de
yalnızca 85 fazla tıklama üretmesi, hedefin seyrek bağlantılarının tek başına açıklama sunmadığını gösteriyor.

| Başlangıç → Pac-Man (tohum 2) | En kısa | Tıklama | Tekrar | İlk seçim | İlk kez başlangıçtan daha yakın olduğu adım |
|---|---:|---:|---:|---|---:|
| Hirohito | 4 | 4.535 | 4.093 | United States | 1 |
| Fashion | 4 | 4.061 | 3.647 | Mass media | 1 |
| Prime Minister of the United Kingdom | 4 | 3.863 | 3.462 | Tony Blair | 2 |

İlk iki görevde ilk seçim hedefe kalan uzaklığı dörtten üçe indiriyor. Tohum 1 de aynı ilk
seçimleri yapıyor ve iki görevi 39’ar tıklamada bitiriyor. Büyük sapma sonraki kararlarda oluşuyor.
Algoritma 1 her sayfanın komşularını yalnızca ilk ziyarette yığına ekliyor. Buna rağmen aynı sayfa
birçok farklı komşudan yığına girebiliyor ve her çıkarılışı tıklama sayılıyor. Tohum 2’de tüm
fazla tıklamaların %85,5’i bu tekrarlardan geliyor.

Kayıtlı rotalarda tekrarları yalnızca sayımdan çıkarınca tohum 2’nin ek yükü 19,240’tan 3,829’a
iniyor. Bu bir tanı hesabı. Tekrarları engelleyen yeni bir ajan farklı yol konumlarına ve farklı
kararlara sahip olabilir. Resmî karşılaştırmada bütün ziyaretler sayıldı. Pac-Man çıkarıldığında
bile ortalamanın 8,374 olması başka hedeflerde de uzun sapmalar bulunduğunu gösteriyor.

## Yeniden çalıştırma

Wikispeedia metinleri, kategori ve insan yolu dosyaları ile projenin `embeddings` bağımlılıkları gerekir.
İlk komut MiniLM ve E5 vektörlerini madde sırasına göre önbelleğe alır. İkinci komut üç tohumu
paralel çalıştırır, SARSA rotalarını inceler ve bütün karşılaştırmaları yazdırır.

```powershell
python -m data.wikispeedia_embeddings
python -m learning_steps.ranking
python -m pytest -q tests/test_navigation_measurements.py
```

Türkçe grafta bilgi maliyetli RL eğitimi beklemede.
