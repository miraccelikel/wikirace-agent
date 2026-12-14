# Türkçe RL eğitimi öncesinde dört deney

14 Aralık 2026

Wikispeedia’da denediğimiz mesafe modeli, rastgele görevlerde üç tohumda da SARSA’nın gerisinde kaldı.
Türkçe kısa görevlerde ise Bilge başlık ajanı, dört metin temsili arasında en düşük cezalı maliyeti verdi.
Göz atmanın yararını önceden kestirmek kısmen mümkün. Canlı ölçümde özetlerin toplam veri hacmi
sayfaların %2,50’si kadardı. Bu değer ağda bekleme süresini temsil etmiyor.

## 1. West–Leskovec ile aynı arama kuralları altında karşılaştırma

[2012 çalışmasının](https://cs.stanford.edu/~jure/pubs/navigating-icwsm12.pdf) doğrusal SARSA
yeniden üretimiyle LightGBM mesafe regresyonunu aynı yığın tabanlı Algoritma 1 içinde çalıştırdık.
İki ajan da bütün komşuları aynı sırada alıyor, aynı geri dönüş ve hedefe tıklama kurallarını
kullanıyor. Göz atma bedeli yok. İki ajan da derece, tam metin TF-IDF benzerliği, bağlantı
benzerliği ve kategori uzaklığı özelliklerini görüyor. SARSA yol konumuna göre ayrı ağırlık kullanıyor.
LightGBM her komşuya tahmin edilen kalan uzaklığın eksisini veriyor.

Her tohumda aynı 20.000 eğitim çiftini kullandık. SARSA en fazla 300 ziyaretle oynadığı rotalardan
öğrendi. LightGBM başlangıçların bütün komşuları için BFS uzaklığını eğitim etiketi olarak aldı.
Ulaşılamayan komşulara ilgili hedefin en büyük sonlu uzaklığının bir fazlası verildi. Mutlak hata
kaybıyla en çok 300 ağaç eğitildi, 2.000 doğrulama çiftinde 20 tur iyileşme görülmeyince eğitim
durduruldu. Tohum sırasıyla 300, 300 ve 294 ağaç seçildi. Eğitim sinyali ve örneklenen durumlar
farklı olduğundan sonuç, iki yöntemin bütününü karşılaştırıyor.

4.051 maddelik bileşenin hedefleri %70/%15/%15 ayrıldı. Bölme tohumu 0, eğitim tohumları 0, 1, 2.
Özellik ölçekleri eğitim bölümünden hesaplandı. İnsanların oynadığı 1.949 görevin test hedeflerine
düşen 283’ü ile ayrıca 5.000 rastgele test görevi kullanıldı. Bunlar makaledeki 1.200 görevin
birebir tekrarı değildir. SARSA için önceki çalışmada insan görevleri de kullanılarak seçilen
öğrenme hızı 0,01 korundu. Bu nedenle insan alt kümesindeki sonucu keşif amaçlı yorumluyoruz.

### İnsan görevleri

Tüm ajanlar 283 görevi de tamamladı. Ek yük, gerçek tıklama sayısının en kısa yol uzunluğuna oranının
ortalaması. Uzun yol, bu oranın 2’yi aştığı oyun. Fark LightGBM eksi SARSA. Güven aralıkları
hedeflere göre 2.000 eşleştirilmiş önyükleme örneğinden hesaplandı.

| Tohum | SARSA ek yük | LightGBM ek yük | SARSA uzun yol | LightGBM uzun yol | Fark ve %95 güven aralığı |
|---|---:|---:|---:|---:|---:|
| 0 | 1,605 | 7,938 | %15,90 | %50,88 | +6,33 [2,92, 11,41] |
| 1 | 1,681 | 6,916 | %14,49 | %45,94 | +5,24 [2,56, 8,95] |
| 2 | 19,240 | 5,242 | %14,49 | %47,00 | −14,00 [−39,85, 0,21] |

Tohum 2’de SARSA’nın en fazla fazladan tıklama yaptığı üç oyun, bütün fazla tıklamaların %63,2’sini
oluşturdu. Diğer tohumlarda aynı pay %14,1 ve %18,3. Üçüncü tohumda uzun yol oranı düşük kalırken
ortalamanın sıçraması, birkaç aşırı uzun aramanın etkisini gösteriyor.

### Rastgele görevler

Her adımda bırakma olasılığı 0,005. Her oyun için iki ajana aynı rastgele sayı dizisi verildi.
Ek yük ve uzun yol oranı her ajanın kendi tamamladığı oyunlar üzerinden hesaplandı. Eşleştirilmiş
fark yalnızca ikisinin de tamamladığı görevleri kapsıyor. Bırakılan oyunlar bu nedenle ayrıca görünür.

| Tohum | Tamamlanan SARSA / LightGBM | Ek yük SARSA / LightGBM | Uzun yol SARSA / LightGBM | Ortak oyun | Fark ve %95 güven aralığı |
|---|---:|---:|---:|---:|---:|
| 0 | 4.586 / 4.069 | 2,931 / 7,338 | %20,13 / %58,47 | 3.996 | +4,60 [3,88, 5,34] |
| 1 | 4.580 / 4.148 | 2,822 / 7,067 | %19,63 / %53,91 | 4.063 | +4,35 [3,60, 5,11] |
| 2 | 4.126 / 4.151 | 3,209 / 6,452 | %14,28 / %55,55 | 3.744 | +2,87 [2,17, 3,61] |

Bu kurulumda uzaklık tahminiyle 2012 yöntemini geliştirdiğimizi gösteremedik. Regresyondaki
ortalama hata ile en iyi komşuyu ilk sıraya getirme başarısı farklı ölçütler. Aynı görevlerdeki
[LambdaRank, MiniLM ve E5 deneyleri](wikispeedia-siralama.md) bu ayrımı inceliyor.

## 2. Türkçe grafta metin temsilinin etkisi

29.178 maddelik grafta test hedeflerinden aynı 2.000 çift seçildi. En kısa yol en fazla üç tıklama,
tohum 0. Başlık ajanı ilk adaya tıklıyor. Giriş ajanı başlığın seçtiği en çok 10 adayın tümüne bakıyor.
Kaybedilen oyun 100 tıklama sayılıyor ve göz atma bedeli her oyunda ödeniyor. Metin temsili
aday havuzunu da değiştirebildiği için sonuçlar temsilin uçtan uca etkisini ölçüyor.
[Aşama 3’teki tüm uzaklıkları içeren deney](asama3-kapi.md) farklı bir görev dağılımı kullanıyor.

| Temsil | Başarı, başlık / giriş | Başlık maliyeti | Giriş cezalı tıklama | Göz atma / oyun | Giriş maliyeti, c = 0,01 |
|---|---:|---:|---:|---:|---:|
| TF-IDF | %84,00 / %88,85 | 27,081 | 21,3665 | 202,440 | 23,391 |
| Çok dilli | %82,65 / %85,45 | 31,431 | 28,0905 | 268,437 | 30,775 |
| BERTurk | %86,55 / %90,00 | 29,007 | 23,7155 | 224,411 | 25,960 |
| Bilge | %90,55 / %90,55 | 21,889 | 22,4645 | 211,039 | 24,575 |

Bilge başlık ajanı TF-IDF başlık ajanına göre 5,192 ± 1,336 tıklama eşdeğeri kazandı
(eşleştirilmiş %95 güven aralığı yarı genişliği). Giriş ajanları arasındaki Bilge eksi TF-IDF
farkı c = 0,01’de +1,184 ± 1,293. Bu ikinci aralık sıfırı içeriyor. Bilge başlık ajanının üstünlüğü,
her adaya göz atıldığında da aynı üstünlüğün süreceği anlamına gelmiyor.

## 3. Göz atmanın yararı önceden tahmin edilebiliyor mu?

Mevcut mesafe modelleriyle yalnızca başlığı izleyen ajanın kaydedilmiş karar durumlarını kullandık.
Eğitimde 3.000 oyundan 53.893, doğrulamada 1.000 oyundan 18.981 ve testte 2.000 oyundan 36.108
durum var. Hedef kümeleri ayrık. Her durumda bütün girişler açılsaydı seçilecek komşu ile başlık
ajanının seçimi karşılaştırıldı. BFS uzaklığı yalnızca etiketi belirliyor.

Test durumlarının %75,3’ünde tıklama değişiyor. %15,9’unda hedefe daha yakın, %9,6’sında daha
uzak bir komşu seçiliyor. Geri kalan durumlarda en kısa mesafe aynı kalıyor.

| Tahmin bilgisi | Yararlı seçimi ayırt etme AUC’si (%95) | Seçim değişikliği AUC’si (%95) |
|---|---:|---:|
| İlk iki başlık puanının farkı | 0,524 [0,514, 0,532] | 0,677 [0,670, 0,685] |
| Ajanın mevcut gözlemi | 0,606 [0,597, 0,615] | 0,724 [0,716, 0,731] |
| Ek metin benzerlikleriyle | 0,616 [0,607, 0,624] | 0,741 [0,733, 0,749] |

Aralıklar oyun bazında 500 önyükleme örneğine dayanıyor. Mevcut gözlemle yararı öngörme AUC’si,
başlık puanı farkına göre 0,082 arttı (%95 aralık 0,070–0,096). En yüksek puanlı %10 durumdaki
net mesafe kazancı, erişilebilir toplam pozitif kazancın puan farkıyla %5’ine, mevcut gözlemle
%10’una, genişletilmiş gözlemle %11’ine ulaştı. Gerçek kazancı bilen kâhin aynı bütçeyle %64’e
ulaşıyor. Bu hesap tek adımı kapsıyor. Göz atma bedelini ve değişen rotanın sonraki kararlarını
içermediğinden oyun maliyetinde kazanç kanıtı olarak kullanılamaz.

## 4. Canlı ölçümle bilgi maliyeti

Aşama 3’ün 2026 tohumuyla seçilmiş 20 maddesinde Türkçe Vikipedi’nin özet JSON yanıtı ile
madde HTML yanıtını ölçtük. Her madde için birer istek yapıldı. İstek sırası madde başına
değiştirildi, istekler arasında bir saniye beklendi ve aynı HTTP oturumu kullanıldı.
Gzip istendi. Baytlar açılmadan önce doğrudan yanıt gövdesinden sayıldı. HTTP başlıkları,
görseller, tarayıcıda sayfayı oluşturma ve insan okuma süresi kapsam dışında.
İlk denemede taşıma katmanının sayacı bazı dolu yanıtları sıfır gösterdi. O tur dışlandı.
Tekrarın 20 çiftinin tamamı geçerli. Önceki istekler önbelleği etkilemiş olabilir.

| Ölçüt | Özet medyanı | Sayfa medyanı | Toplamların oranı | Madde başına oran medyanı | Ortadaki %50 |
|---|---:|---:|---:|---:|---:|
| Gövde boyutu | 787 bayt | 25.936,5 bayt | 0,0250 | 0,0290 | 0,0237–0,0381 |
| Yanıt süresi | 225,54 ms | 214,02 ms | 1,5348 | 1,1780 | 0,6380–1,7218 |

**Veri hacmi için c ≈ 0,025** bu örnekte 40 özetin bir sayfa kadar veri taşıdığı anlamına geliyor.
Tek turdaki süreler ağ ve önbellek koşullarına duyarlı. Düşük c değerlerini gecikmeyle gerekçelendirmek
için bu ölçüm yeterli değil. Danışman onaylı 0,005 / 0,01 / 0,02 / 0,03 değerleri korunuyor.
0,025 ek bir duyarlılık noktası.

### Maliyet değişirse

İkinci deneydeki sabit giriş politikalarının ortalama maliyeti, cezalı tıklama ortalamasına
c ile ortalama göz atma sayısının çarpımı eklenerek hesaplandı. Başlık maliyetleri sabit.
Bu taramada her maliyet için yeniden eğitim gerekmedi.

| c | TF-IDF | Çok dilli | BERTurk | Bilge |
|---:|---:|---:|---:|---:|
| 0 | 21,37 | 28,09 | 23,72 | 22,46 |
| 0,005 | 22,38 | 29,43 | 24,84 | 23,52 |
| 0,01 | 23,39 | 30,77 | 25,96 | 24,57 |
| 0,02 | 25,42 | 33,46 | 28,20 | 26,69 |
| **0,025** | **26,43** | **34,80** | **29,33** | **27,74** |
| 0,03 | 27,44 | 36,14 | 30,45 | 28,80 |
| 0,05 | 31,49 | 41,51 | 34,94 | 33,02 |
| 0,1 | 41,61 | 54,93 | 46,16 | 43,57 |
| 0,2 | 61,85 | 81,78 | 68,60 | 64,67 |
| 0,5 | 122,59 | 162,31 | 135,92 | 127,98 |

c = 0,025’te TF-IDF giriş ajanı kendi başlık ajanından ortalama 0,65 daha ucuz.
Bilge giriş ajanı ise kendi başlık ajanından 5,85 daha pahalı. Aynı veri maliyetinde göz atmanın
değeri kullanılan temsile bağlı. Bu karşılaştırma seçici göz atmanın sağlayabileceği kazancı sınamıyor.

## Yeniden üretim

Wikispeedia verisi, Türkçe alt graf, dört metin temsili, Aşama 4 modelleri ve 20 örnek madde
gerekiyor. Öğrenilebilirlik komutu kayıtlı durumları kullanır, eksik bölümleri yeniden toplar.
Canlı ölçüm için internet bağlantısı gerekir. Yeni bir çalıştırmada ağ süreleri ve madde boyutları değişebilir.

```powershell
python -m learning_steps.navigation
python -m learning_steps.representations
python -m learnability
python -m data.peek_cost
```

Türkçe grafta bilgi maliyetli RL eğitimi bu dört deneyin dışında tutuldu.
