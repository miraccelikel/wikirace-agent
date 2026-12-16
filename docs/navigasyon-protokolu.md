# Yerel navigasyon araştırması: protokol

> **Onaylandı: sürüm v2 (16 Aralık 2026).** Kullanıcı revizyon v2'yi şu kararlarla onayladı:
>
> - İki aşamalı değerlendirmede seçenek 1: teyit 800 hedefte yön ve başarı kontrolü, nihai test 3.000 hedefte tam
>   karar kuralı.
> - Seçim ve teyit kümeleri `sets_v1`'deki 800'er hedefle korunur. `sets_v1`'in test kümesi kullanılmadan
>   arşivlenir. Yeni nihai test 3.000 hedef × 4 katman × 1 çift = 12.000 çifttir (`sets_v2`).
> - N4 başarı kaybı sınırı −0,02 (2 yüzde puanı): N4 için izin verilen azami kayıp payı. Özgün AS1'in "aynı ya da
>   daha yüksek başarı" iddiası ayrıca raporlanır.
> - 10. bölümdeki diğer öneriler kabul edildi. Eğitimi tamamlanmış sekiz denetimli model korunur; yeniden
>   eğitilmez. `nav_rankers.py`'deki referans seçim hatası düzeltilir (11. bölüm).
>
> Bu tarihten sonraki değişiklikler 11. bölümde gerekçesiyle kaydedilir.

> **Ek v2.1 (16 Aralık 2026; istem 07).** v2'nin kararları aynen geçerlidir. Bu ek yalnız şunları ekler:
>
> - N4 için PPO pilotunun ayarları ve ara kayıt kümesi. Ön kayıt `nav/ppo_pilot_v1/preregistration.md`; SHA-256
>   özeti `preregistration.json`'da ve 11. bölümde.
> - **İkincil aile.** Birincil nihai karar sağlanırsa üç pozitif etki birlikte sınanır:
>   - uzak etki ve H, v2'deki tanımlarıyla;
>   - PPO-Full − dondurulmuş tam eşik kuralı, dört katman eşit ağırlıklı SPL farkı.
>
>   Test tek yanlıdır, aile düzeyinde α = 0,025, hedef kümeli bootstrap p değerleriyle Holm. Ayrıntı ön kaydın 6.
>   bölümünde. v2'deki iki hipoteze ait güç sayıları bu üçlü aileye taşınmaz.
> - **Betimsel karşılaştırmalar:** ilk tık eşiği, PPO-First, rastgele geçiş, hep a1.
> - Teyit ve nihai test bu ekle açılmaz; her biri ayrı onay ister.

Hazırlık paketinin raporu (5. aşama kayıt denetimi, altyapı, testler, pilot ve güç analizi) belgenin sonunda,
Ek A'dadır.

## 1. Amaç ve 5. aşamayla ilişkisi

5. aşamanın nihai testi (16 Aralık 2026) bilgi maliyetli kapıyı sağladı (`asama5-kapi.md`, 9. bölüm). Bu kapı
cezalı maliyeti ölçer; ajanın kısa yol bulup bulmadığını ölçmez. Bu araştırmanın sorusu, Türkçe grafta yerel
bilgiyle navigasyonun ne kadar iyileştirilebileceği ve bu iyileşmenin hangi bileşenden geldiğidir:

- metin temsili,
- öğrenilmiş sıralama,
- aday havuzu ve geri dönüş kuralı,
- RL.

5. aşamanın kayıtları, kapısı ve test kümesi değiştirilmez.

## 2. Araştırma soruları ve kaynak eşlemesi

**Kaynaklar.** Özgün proje belgesinin 2. sayfası (*Wikirace Agent (Bilgi Maliyetli)*) ve geliştirme planının 6.
sayfası (7. aşama, Değerlendirme). Proje sahibinin yerel PDF kopyaları 16 Aralık 2026'da metin olarak okundu ve
aşağıdaki özetle karşılaştırıldı. Özgün AS1–AS5 numaraları değişmez.

| Özgün soru | Kapsam (özgün belgelerin özeti) | Bu araştırmayla ilişkisi |
|---|---|---|
| AS1 | RL ajanı, göz atma kuralı sabit ajanlardan (hiç, hep, eşik) daha düşük toplam maliyete aynı ya da daha yüksek başarıyla ulaşır mı? Plan, zorluk seviyesine göre kırılım da istiyor. | 5. aşamanın maliyet kapısı sağlandı. "Aynı ya da daha yüksek başarı" koşulu ve zorluk kırılımı ayrıca değerlendirilmeli; bu revizyonda ölçülmedi. N4 bu soruyu tek başına yanıtlamaz. |
| AS2 | c arttıkça öğrenilen strateji: göz atma oranı, yol uzunluğu (planda tıklama sayısı), genel maddelere yönelme | N5 (davranış) ve N6 (ekonomik değer) |
| AS3 | TF-IDF, çok dilli ve BERTurk temsillerinde başlık–giriş bilgi farkı ve göz atmanın değeri | N1 ve N6. Bilge ek bir temsildir. |
| AS4 | Wikispeedia'da insanlara ve yayımlanmış ajanlara göre tıklama bazında konum; West–Leskovec SARSA ajanının yeniden üretimiyle doğrudan kıyas | Ayrı tarihsel karşılaştırma. Türkçe SPL sonucu bu soruyu kapatmaz. |
| AS5 | Canlı Türkçe Vikipedi'de saf ajana göre istek ve bayt tasarrufu; dökümden canlıya geçişte başarı değişimi | Canlı uygulama ve nihai değerlendirme kapsamında açık kalır. |

Yeni alt sorular:

| No | Soru | İlk taslaktaki adı |
|---|---|---|
| N1 | Metin temsili: TF-IDF, mevcut çoklu temsil ve Bilge eklemesi navigasyonu ne kadar değiştiriyor? | AS1 |
| N2 | Sıralama amacı: mesafe regresyonu ve LambdaRank | AS2 |
| N3 | Aday havuzu (ilk k) ve geri dönüş kuralları (G1, G2a, G2b) | AS3 |
| N4 | Navigasyon RL'inin seçilen denetimli referansa göre katkısı ve uzaklıkla etkileşimi | AS4 |
| N5 | Navigasyon davranışı: optimum, ek yük, kayıp nedeni, geri dönüş, merkezî madde | AS5 |
| N6 | Ücretli bilginin (adayın giriş metni) değeri, güçlü temsil varken | AS6 |

**Ad çakışması notu.** İlk taslak ve sonraki promptlar navigasyon soruları için AS1–AS6 adlarını kullandı.

- Bu belgede ve sonraki promptlarda geçen "AS4 referansı", N4 için seçilen denetimli sıralayıcıdır. Özgün AS4
  (Wikispeedia ve West–Leskovec kıyası) ile ilgisi yoktur.
- `nav_rankers.py`'nin ilk sürümü ve commit `153a420`'nin iletisi "AS1/AS2" der; bunlar N1 ve N2'dir. Modülün
  açıklaması güncellendi; commit iletisi değiştirilmedi.
- Özgün soruları değiştirmek önerilmiyor.

Türkçe grafta insan verisi yok; bu araştırma Türkçe grafta insanlarla karşılaştırma taahhüt etmez.

## 3. Oyun koşulları ve bilgi rejimi

| Koşul | Kural | Kod |
|---|---|---|
| G1 | Mevcut oyun: geri dönüş yok, çıkmaz kayıptır | `nav_game.play(mode="g1")` |
| G2a | Çıkmazda zorunlu geri dönüş; başka geri dönüş yok. G1 ile aynı deterministik sıralayıcıyla tanı kontrolü | `mode="g2a"` |
| G2b | G2a + ileri aday varken isteğe bağlı geri dönüş; önceden sabitlenmiş tek kural, ızgara yok | `mode="g2b"` |
| G3 | West–Leskovec Algoritma 1 (yığın, bütün komşular, geri dönüş sayılmaz) | `westleskovec.py`, yalnız tarihsel referans |

Ortak kurallar:

- Her ileri ya da geri hareket bir tık sayılır. Yığın derinliği ve toplam tık ayrı izlenir.
- Geri dönüş yığından bir sayfa çıkarır; ziyaret edilmiş sayfalar bir daha aday olmaz. Peş peşe geri dönüş
  serbesttir; başlangıçta geri dönüş yoktur.
- Geri dönülen sayfada ziyaret edilmemiş bağlantılar yeniden sıralanır ve ilk k aday yeniden doldurulur.
- Hedefin bağlantısı sayfadaysa, geri dönüşten de önce, otomatik tıklanır.
- Son izinli tıkla hedefe ulaşmak başarıdır. Tık bütçesi 100'dür (5. aşamadaki gibi).
- Kayıp nedenleri ayrı tutulur:
  - başlangıçta seçenek kalmaması (G2'de arama başlangıca dönüp tükenmesi de buna dahil);
  - çıkmaz (yalnız G1);
  - bütçe.
- Oyunun çıkmazla bitmesi ile bir ara adımda ziyaret edilmemiş bağlantı kalmaması farklı olaylardır. İkincisi
  G2'de zorunlu geri dönüşe yol açar ve oyun kazanılabilir; bu yüzden geri dönüşler ve zorunlu geri dönüşler kayıp
  nedeninden ayrı sayılır.

Bilgi rejimi (önerilen, mevcut `information.py` ve `features.py` ile karşılaştırılabilir):

- **Ücretsiz:** hedefin girişi (mevcut kodda hedefin girişi her puanda kullanılıyor; bu korunur), mevcut sayfanın
  girişi ve görünen bağlantı başlıkları.
- **Kapalı:** ziyaret edilmemiş adayın girişi. Navigasyonda göz atma eylemi yoktur; ücretli bilgi yalnız N6'da
  ayrı ele alınır.
- **Yapısal önsel:** mevcut `log_degree` çıkış derecesidir. PageRank kullanılırsa yeni bir yapısal önsel olarak
  bildirilir. Önerim, bütün ızgarayı ikiye katlamadan tek bir yapısal özellik çıkarma deneyi yapmak: en iyi
  sıralayıcıdan derece özelliğini çıkarıp aynı seçim kümesinde SPL farkına bakmak.

## 4. Ölçütler

Her oyun ayrı saklanır (`nav_metrics.NavRecords`): anonim görev kimliği, hedef, tohum, d, L, başarı, kayıp
nedeni, geri dönüşler, en büyük yığın derinliği, kararlar, ilk adaydan sapmalar, süre.

| Ölçüt | Tanım | Payda |
|---|---|---|
| SPL | S × d / max(d, L); başarısız oyun 0 (Anderson ve ark. 2018) | Bütün oyunlar |
| Başarı | Hedefe ulaşılan oyunların oranı | Bütün oyunlar |
| Optimum oranı | L = d ile kazanılan oyunlar | Bütün oyunlar |
| Optimuma yakın | L ≤ d + 1 ile kazanılan oyunlar | Bütün oyunlar |
| Fazladan tık, L/d | Ortalama, medyan, %90 ve %95 yüzdelikleri | Ajanın kendi kazandığı oyunlar |
| Ortak kazanılan | İki ajanın da kazandığı oyunlarda tık farkı (koşullu ortalama) ve toplam farka katkısı | İkisinin de kazandığı oyunlar / bütün oyunlar |
| Geri dönüş, kayıp nedeni, süre | Oyun başına | Bütün oyunlar |

Bütün ölçütler d katmanına göre de verilir. L geri tıklamaları içerir; d grafın gerçek en kısa mesafesidir.

## 5. Görev çiftleri

### Katmanlar

- d = 1 yalnızca teknik kontroldür.
- Ana katmanlar d = 2, 3, 4 ve 5+'dır. 5+ katmanındaki mesafe dağılımı saklanır.
- Her hedef mümkünse dört ana katmanda birlikte kullanılır (`nav_pairs.stratified_draw`). Bir hedef, her
  katmanda yeterli başlangıç yoksa reddedilir; reddedilen hedef sayısı raporlanır.
- **Yanlılık uyarısı:** Yalnız uygun hedefleri seçmek, her mesafede çok başlangıcı olan hedeflere doğru bir
  kayma yaratabilir. Pilotta uygunluk oranı ölçüldü (Ek A.5).

### Eski kullanımlar

Hedefler 4. aşamada %70 eğitim / %15 doğrulama / %15 test olarak ayrıldı; ayırma tohumu `meta.json` içinde.

| Hedef bölümü | Kullanıldığı yerler |
|---|---|
| Eğitim (20.425) | 4. aşama mesafe modelleri, öğrenilebilirlik sınıflandırıcısının eğitimi, RL eğitim havuzu (11.459 hedef) |
| Doğrulama (4.376) | 4. aşama doğrulaması ve eşik tablosu, sınıflandırıcı eşiği, 1. turun doğrulama çiftleri (1.512 hedef), 2–3. turun seçim kümesi (A yarısı, 1.191 hedef) ve teyit kümesi (B yarısı, 1.876 hedef) |
| Test (4.377) | 4. aşama testi ve `wikirace eval`, eski kapı testi (1.515 hedef), ilk turun nihai testi (2.635 hedef), 2–3. turun nihai testi (3.826 hedef) |

Yalnız 5. aşamanın üç testi bile 4.377 test hedefinin en az 3.958'ini kullandı. Eski test hedeflerini
yeniden kullanmak ile aynı görev çiftlerini yeniden kullanmak farklı şeylerdir:

- **Aynı çift tekrar gelirse** aynı oyun yeniden oynanır ve önceki sonuç doğrudan bilinir.
- **Aynı hedef yeni bir başlangıçla gelirse** hedefe özgü bilgi (sayfanın çevresi, önceki ajanların o hedefte
  ne yaptığı) geliştirme kararlarına sızmış olabilir. Ama hedef hiçbir modelin eğitiminde kullanılmamıştır;
  bu eğitim sızıntısı değildir.
- **Eğitim sızıntısı** yalnız eğitim hedeflerinin değerlendirmeye girmesidir; bu otomatik olarak engellenir
  (bkz. "Kesişim denetimi").

### Kümeler (v2'de onaylandı)

| Küme | Hedefler | Kullanım |
|---|---|---|
| Pilot (`nav/pilot_v1`) | Doğrulama A yarısından 120 hedef | Geliştirme; kilitli kümelerden dışlanır |
| Seçim | Doğrulama A yarısından 800 hedef × 4 ana katman × 1 çift; pilot hedefleri ve bütün eski çiftler hariç | Model, kural ve eşik seçimi; tekrarlanabilir |
| Teyit | Doğrulama B yarısından 800 hedef × 4 × 1 = 3.200 çift (`sets_v1/confirmation.npz`) | Bir kez; yön ve başarı kontrolü |
| Test | Test hedeflerinden 3.000 hedef × 4 × 1 = 12.000 çift (`sets_v2/test.npz`) | Bir kez, teyit kontrolü sağlanırsa; hedeflerin daha önce kullanıldığı açıkça raporlanır |
| Arşiv | `sets_v1/test.npz` (800 hedef) | Kullanılmaz; yedek değerlendirme değildir |

Etkin kümelerin kaynak sürümleri, SHA-256 özetleri ve toplu bütünlük denetimi `nav/active_sets.json`'dadır
(`python -m nav_sets audit`). Geliştirme kodu kümeleri yalnız `nav_sets.load_development_set` ile yükler; bu işlev
teyit, test ve arşiv kümelerini reddeder.

**Yeni test kümesinin çekilişi (`python -m nav_sets test-v2`, bir kez).**

- Üretici akışı `[0, 33]` ve dışlanan çift dosyalarının SHA-256 özetleri çekilişten önce `sets_v2/registration.json`'a
  yazıldı.
- Dışlanan yönlü çiftler: 5. aşamanın bütün çift dosyaları, pilot ve `sets_v1`'in üç kümesi. Eski test hedefleri
  yasaklanmadı.
- Uygunluk denetimi: dışlamadan sonra 4.377 test hedefinin 4.244'ü her ana katmanda en az bir başlangıca sahip
  (eşik 3.300). Çekilişte 3.090 hedef denendi, 90'ı reddedildi (88'i 5+, 2'si d = 2 katmanında).
- Bütünlük: 12.000 benzersiz yönlü çift; her hedefte dört katmanda birer çift; hedeflerin hepsi test bölümünde;
  eğitim hedefi yok. Eski bütün çift dosyalarıyla ve `sets_v1`'le çift kesişimi sıfır. Hedef kesişimleri (dosya
  başına): 3. turun nihai testi 2.622, 1. turun nihai testi 1.776, eski kapı testi 1.038, arşivlenen test 534.
- 5+ katmanının mesafe dağılımı: d = 5'te 2.972, d = 6'da 27, d = 8'de 1 çift.

**`sets_v1`'in durumu.** İlk onay mesajından sonra, bu revizyon isteğinden önce, seçim, teyit ve test
kümeleri 800'er hedefle çekildi (11. bölüm).

- Hiçbir kümede oyun oynanmadı.
- Teyit ve test kümelerinin içeriğine bakılmadı. Yalnız otomatik bütünlük sayıları alındı: tekrar yok, kümeler
  arası çift ve hedef kesişimi yok, eski çift dosyalarıyla çift kesişimi yok.
- v2 kararıyla seçim ve teyit kümeleri korundu; test kümesi kullanılmadan arşivlendi. Dosyalar silinmedi,
  taşınmadı ve üzerine yazılmadı.

**Gerçek mesafe dağılımı.** Pilotun 5+ katmanındaki 240 görevin hepsi d = 5'ti; pilottan d ≥ 6 hakkında çıkarım
yapılmaz. Seçim kümesinin 5+ katmanında 800 çiftin 789'u d = 5, 9'u d = 6, 2'si d = 7. Reddedilen 23 hedefin
hepsi 5+ katmanında yeterli başlangıç bulunmadığı için reddedildi. Teyit ve test kümelerinin dağılımı
`report.json`'da kayıtlıdır; bu revizyonda açılmadı. 5+ katmanı pratikte "d = 5" katmanıdır; sonuçlar böyle
yorumlanır.

**Kilit öncesi uygunluk denetimi (karar 7).** Bir küme çekilmeden önce, havuzdaki her hedef için, bütün eski ve
kilitli çiftler çıkarıldıktan sonra her ana katmanda en az m uygun başlangıç olup olmadığı sayılır.

- Uygun hedef sayısı, istenen hedef sayısının 1,1 katından azsa çekiliş yapılmaz; durum raporlanır.
- Çekilişte reddedilen hedef sayısı ve katmanı kaydedilir.
- Uygunsuzluk çıkarsa yeni tohum denenmez; sorun bildirilir.

Kaba kapasite tahmini (eski çiftler çıkarılmadan sayılan uygunluk, eksi `sets_v1` çekilişlerindeki yaklaşık %2,7
ret oranı):

| Havuz | Uygun hedef (m = 1) | Tahmini kapasite |
|---|---:|---:|
| Doğrulama A, pilot hariç | 2.125 − 120 | ≈ 1.950 |
| Doğrulama B | 2.144 | ≈ 2.080 |
| Test | 4.284 | ≈ 4.170 |

**Eski test hedeflerinin yeniden kullanımı (karar 6).** `sets_v1` test kümesinin 800 hedefinin 693'ü 3. turun
nihai testinde, 475'i 1. turun nihai testinde, 291'i eski kapı testinde de kullanıldı (dosya başına sayılar;
birleşim sayılmadı). Yönlü çift kesişimi her dosyayla sıfır. 4. aşamadaki test değerlendirmesinin çiftleri
saklanmadığı için, test hedefleri için "hiç kullanılmamış" iddiası kurulmaz; yalnızca saklanan dosyalara göre
doğrulanabilen kesişimler raporlanır. Bu hedefler hiçbir modelin eğitiminde kullanılmadı, ama 5. aşamanın
yöntem geliştirmesi 1. turun test sonucundan etkilendi (`asama5-kapi.md`).

### Kesişim denetimi

`nav_pairs.fingerprint` her kümenin yönlü çiftlerini ve hedeflerini tuzlu SHA-256 özetleri olarak saklar.
`check_disjoint` yeni bir kümeyi kilitli kümelerin özetleriyle karşılaştırır ve yalnızca kesişim sayılarını
döndürür; kilitli kümelerin oyunlarına ya da sonuçlarına bakmaz. Kurallar:

- Değerlendirme kümelerinin hedefleri eğitim hedefleriyle kesişmez; kesişirse hata verilir.
- Aynı yönlü çift iki kümede olmaz.
- Pilot ve seçim kümeleri teyit ve test kümeleriyle hedef paylaşmaz.

## 6. N4: RL'nin katkısı

### Referans seçme kuralı (önerilen)

Referans ("N4 referansı"), aynı bilgi, aday sayısı k ve oyun koşulunda, seçim kümesinde dört ana katmanın eşit
ağırlıklı ortalama SPL'si en yüksek olan uygun denetimli sıralayıcıdır.

- **Adaylar:** N1 ve N2'nin bütün sıralayıcıları (A–D temsilleri × mesafe regresyonu ve LambdaRank) ve mevcut
  LightGBM başlık modeli; aynı G koşulunda açgözlü politikayla. G2b'de ayrıca sabit geri dönüş kuralı.
- **Eşitlik bozma:** Yalnız ham SPL değerleri birebir eşitse: önce daha az özellik, sonra mesafe regresyonu,
  sonra sabit kimlik sırası (A, B, C, D; regresyon, LambdaRank; mevcut model en sonda).
- **Yorum sınırı:** İki sıralayıcının farkının güven aralığının sıfırı içermesi eşdeğerlik kanıtı değildir;
  referans yine en yüksek ham SPL'ye göre seçilir.
- Seçilen modelin kimliği, özellikleri ve dosya özeti (SHA-256) kaydedilir. Model şimdiden seçilmez.

### Etkiler

- Δd = SPL(RL, d) − SPL(referans, d); tohumlar önce oyun içinde ortalanır.
- Genel etki: dört ana katmanın eşit ağırlıklı ortalaması.
- Uzak etki: (Δ4 + Δ5+) / 2.
- Etkileşim: H = (Δ4 + Δ5+) / 2 − (Δ2 + Δ3) / 2.

Pozitif H tek başına uzak görevlerde üstünlük kanıtı değildir. H, Δ2 ve Δ3 negatifken de pozitif olabilir.
Uzak görevlerde üstünlük için uzak etkinin kendisi sıfırdan büyük olmalıdır.

### Hipotezler ve karar kuralı (önerilen)

- **Birincil karar:** Genel etkinin iki taraflı %95 aralığının alt sınırı > 0 **ve** başarı farkının (RL −
  referans) iki taraflı %95 aralığının alt sınırı ≥ −0,02. Başarı koşulu birincil kararın parçasıdır.
- **+0,03 SPL:** Güç hesabının hedefi ve pratik önem referansıdır; anlamlılık eşiği değildir. "En az +0,03
  sağlandı" iddiası yalnız alt sınır +0,03'ü aşarsa kurulur. Gerçek etki tam +0,03 iken bu olasılık %2–4'tür
  (9. bölüm); bu yüzden nokta tahmini ve aralık birlikte raporlanır.
- **İkincil hipotezler:** Uzak etki > 0 ve H > 0. Yalnız birincil karar sağlanırsa sınanır; ikisi arasında Holm
  düzeltmesi uygulanır.
- **Güven aralığı:** Bütün katmanları birlikte yeniden örnekleyen hedef bootstrap'ı (`target_bootstrap`); ayrıca
  tohum bazlı rapor.

## 7. N1, N2, N3 ve N6: temsil, sıralayıcı, aday ve geri dönüş deneyleri (sonraki paketler)

| Temsil | İçerik |
|---|---|
| A | TF-IDF |
| B | Mevcut çoklu temsil: TF-IDF + çok dilli + BERTurk (4. aşama özellikleri) |
| C | B + Bilge |
| D | TF-IDF + Bilge (yalnız Bilge değildir) |

- **Katmanlar:** d = 2, 3, 4, 5+; seçim kümesinde.
- **Aday seçme ölçütü:** Recall@k ve ilk k aday içindeki BFS kâhininin SPL'si; k = 5, 10, 20, 50 ve bütün
  bağlantılar.
- **Bilgi rejimi:** 3. bölümdeki gibi.
- **Pilot sınırı:** Bu paketteki pilot yalnız güç analizi içindir; temsil karşılaştırması yapmaz.
- **İzinli kümeler:** Eğitim (model eğitimi) ve seçim kümesi (geliştirme).
- **Nihai değerlendirme:** Teyit ve test kümelerinde, karar kuralları önceden yazılmış olarak, birer kez.
- **G2b kuralının izlenmesi:** Pilotta kural hiç tetiklenmedi; nedeni belirlenemedi (Ek A.9). Sonraki pakette
  G2b oyunlarında her karar için geri dönmenin mümkün olup olmadığı, ileri ve geri tahminleri ve aralarındaki fark
  kaydedilecek. Raporlanacaklar: farkın dağılımı, geri dönmenin mümkün olduğu karar sayısı ve kuralın tetiklenme
  oranı.
- **N6:** En iyi temsille girişe göz atmanın değeri c ızgarasında ölçülür (3. aşamadaki c\* hesabının
  navigasyon koşullarındaki karşılığı). Değer sıfırsa bu bir bulgu olarak raporlanır.

## 8. Analiz

- Tohum (RL eğitim tohumu) başına oyunlar önce oyun içinde ortalanır. Tohumların güven aralıkları ortalanmaz.
- Birim hedeftir: bütün katmanlar hedefle birlikte yeniden örneklenir (eşleştirilmiş bootstrap, 2.000 tekrar).
- Tekrar eden çift olmaz (üretici bunu engeller); yine de kayıt ve benzersiz çift sayıları ayrı raporlanır.

## 9. Örneklem büyüklüğü: iki koşulu birlikte sınayan güç

**Neden yeniden hesaplandı.** İlk taslağın güç hesabı yalnız SPL'yi sınıyordu. Karar kuralı ise başarı farkı için de
bir alt sınır istiyor. Yeni hesap (`nav_power.joint_power`) iki koşulu aynı simülasyonda sınar.

**Yöntem.**

- Vekil: pilotta LightGBM G2a − TF-IDF G2a farkı (120 hedef × 4 katman × 2 oyun; SPL ve başarı farkı).
- Her hedef, her katmandaki iki oyunundan birer oyun seçmenin 16 yoluyla hedef düzeyinde bir vektör verir
  (`target_cells`). Bu, hedef içi katmanlar arası bağımlılığı ve SPL ile başarı arasındaki korelasyonu korur
  (hedef düzeyinde korelasyon 0,36).
- Vektörler ortalanır; varsayılan etkiler eklenir; n hedef yerine koymalı çekilir; iki taraflı %95 normal aralık
  kurulur. Her hücre 5.000 simülasyondur (Monte Carlo hatası ±0,7 puan).
- Varsayılan etki: her katmanda ΔSPL = +0,03. Başarı farkı için 0, +1 ve +2 puan.
- Revizyondaki duyarlılık betiği (`pilot-ortak-guc.py`) bağımsız olarak yeniden üretildi: 800 hedefte SPL tek
  başına %92,1, ortak güç %33,7 / %62,0 / %83,2 (revizyondaki değerler %91,9 / %34,1 / %62,6 / %83,1).

**İlk taslaktaki güç hesabının hatası.** Eski bileşen modeli (`simulate_power`) oyun gürültüsünü çıkarmak için hedef
ortalamalarını katman başına küçültüyordu. Bu, katmanlar arası kovaryansı da küçülttü. Oysa oyun gürültüsü
katmanlar arasında bağımsızdır ve kovaryansı etkilemez. Sonuç olarak hedef düzeyindeki genel etkinin varyansı
0,064 yerine 0,053 alındı. 800 hedefte +0,03 için güç %96 yerine yaklaşık %92 olmalıydı. 9. bölümün ilk
taslaktaki tablosu bu yüzden geçersizdir; yerine aşağıdakiler kullanılır.

**Ortak güç (m = 1, vekil varyansı, normal aralık).** "Ortak": SPL alt sınırı > 0 ve başarı alt sınırı ≥ −0,02.

| Hedef | Yalnız SPL | Ortak, başarı farkı 0 | Ortak, +1 puan | Ortak, +2 puan |
|---:|---:|---:|---:|---:|
| 800 | %92,5 | %34,5 | %62,5 | %83,4 |
| 1.200 | %98,6 | %49,3 | %82,6 | %96,6 |
| 2.000 | %99,9 | %70,2 | %96,9 | %99,7 |
| 2.600 | %100 | %81,6 | %98,9 | %100 |
| 3.000 | %100 | %86,5 | %99,6 | %100 |

Başarı koşulu darboğazdır: hedef düzeyindeki başarı farkının standart sapması (0,36), SPL farkınınkinden (0,25)
büyük.

**Duyarlılık (ortak güç, başarı farkı 0 / +1 puan).**

| Durum | 800 hedef | 2.000 hedef | 3.000 hedef |
|---|---:|---:|---:|
| Vekil varyansının yarısı | %61,0 / %92,2 | %95,2 / ≈%100 | %99,1 / %100 |
| Vekil varyansı | %34,5 / %62,5 | %70,2 / %96,9 | %86,5 / %99,6 |
| Vekil varyansının iki katı | %16,1 / %31,4 | %41,1 / %73,8 | %58,4 / %90,0 |
| Hedef başına ikinci çift (m = 2) | %35,8 / %65,5 | %71,9 / %97,1 | %87,9 / %99,8 |
| Hedef bootstrap'ı (1.000 simülasyon × 1.000 yeniden örnek) | %34,8 / %64,5 | — | %84,7 / %99,6 |

- İkinci çift neredeyse hiç güç kazandırmıyor; varyans büyük ölçüde hedefler arası.
- Bootstrap aralığı normal yaklaşımdan 1–3 puan daha temkinli.
- **Yanlış karar olasılıkları:** Gerçek SPL etkisi 0 iken birincil karar %2,0 (800) ve %2,3 (3.000) olasılıkla
  sağlanıyor. Başarı farkı tam −0,02 iken (sınırda) %2,8 ve %2,5.
- **"En az +0,03" iddiası:** Gerçek etki +0,03 iken alt sınırın +0,03'ü aşma olasılığı %2–4 (normal aralıkla %2,5–2,9, bootstrap'la %2,1–3,7).
- **Başarı sınırı −0,03 olsaydı** (karşılaştırma için; önerilmiyor): ortak güç 800 hedefte %62,5, 1.200 hedefte
  %82,6, 2.000 hedefte %96,9 (başarı farkı 0).

**İkincil etkiler ve çoklu karşılaştırma.** İkincil testler yalnız birincil karar sağlanırsa yapılır; uzak etki ile
H arasında Holm uygulanır.

| Senaryo (genel etki +0,03) | Hedef | Uzak etki: düzeltmesiz / Holm + kapı | H: düzeltmesiz / Holm + kapı |
|---|---:|---:|---:|
| Eşit etki (Δ2…Δ5+ = 0,03; gerçek H = 0) | 800 | %90,1 / %32,5 | %2,7 / %0,9 |
| Eşit etki | 3.000 | %100 / %86,5 | %2,7 / %2,1 |
| Yalnız uzak katmanlarda (Δ4 = Δ5+ = 0,06) | 800 | %100 / %34,5 | %100 / %34,5 |
| Yalnız uzak katmanlarda | 3.000 | %100 / %86,5 | %100 / %86,5 |

(Başarı farkı 0.) Düzeltme ve kapı, ikincil testlerin gücünü birincil kararın gücüne bağlar; düzeltmenin kendi
etkisi bu senaryolarda küçüktür. Gerçek H = 0 iken H'nin sağlanma oranı birinci tür hatadır (%1–3).

**İki aşama için seçenekler.** Teyit ve test birbirinden bağımsız kümelerdir; olasılıklar çarpılır.

| Seçenek | Teyit | Test | Her ikisini geçme olasılığı: başarı farkı 0 / +1 / +2 puan | Varyans iki katıyken |
|---|---|---|---:|---:|
| 1 (önerim) | 800 hedef; önceden tanımlı yön ve başarı kontrolü: ΔSPL tahmini > 0 ve başarı farkı tahmini ≥ −0,02 (aralık yok) | 3.000 hedef; tam karar kuralı, tek doğrulayıcı karar | %81,9 / %98,8 / %99,9 | %50,5 / %85,3 / %96,8 |
| 2 | 2.000 hedef; tam karar kuralı | 3.000 hedef; tam karar kuralı | %60,7 / %96,5 / %99,7 | %24,0 / %66,4 / %91,2 |
| 2' | 800 hedef; tam karar kuralı | 3.000 hedef; tam karar kuralı | %29,8 / %62,2 / %83,4 | %9,4 / %28,2 / %45,7 |

- Seçenek 1'de teyit kontrolü bir test değildir; amacı önceden sabitlenmiş yapılandırmanın yanlış yönde
  olmadığını, test kümesi açılmadan görmektir. Gerçek etki 0 iken kontrol yaklaşık %49 olasılıkla geçer; yanlış
  pozitifi test kümesinin karar kuralı (%2,3) sınırlar.
- Seçenek 2'de doğrulama B'nin kapasitesi (≈ 2.080 hedef) teyidi 2.000 hedefle sınırlar.
- Her iki seçenekte de seçim verisinde sabitlenen tek yapılandırma kullanılır. Teyit sonucuyla model ya da eşik
  ayarı yapılmaz. Teyit kontrolü ya da kuralı sağlanmazsa test kümesi açılmaz ve sonuç olumsuz bulgu olarak
  raporlanır.

**Sınırlılıklar.** Vekil fark iki denetimli sıralayıcı arasındadır; gerçek RL farkının büyüklüğünü, varyansını ve
SPL–başarı korelasyonunu temsil etmeyebilir. Pilot hedefleri geliştirme hedefleridir ve pilot tek tohumla
oynandı. Bu değerler gerçek gücü garanti etmez.

- **Kayıtlı çıktıyla doğrulama ve düzeltme (v2 onayından sonra).** Tablolar `joint_power.json`'dan anahtar
  adlarıyla yeniden üretildi.
  - Seçenek 1, başarı farkı 0: teyit `direction_check` (800, normal) × test `joint` (3.000, normal) = 0,819.
    Bootstrap'la aynı çarpım 0,799 (≈ %80).
  - Varyans iki katıyken seçenek 1: 0,505 / 0,853 / 0,968 (başarı farkı 0 / +1 / +2 puan).
  - **Bulunan rapor hatası:** Revizyon v2'nin ilk metninde "ortak güç" tablosu ve duyarlılık tablosu yanlış
    sütundan okunmuştu. Izgara ekrana basılırken sütun başlıklarından biri eksikti ve "yalnız başarı koşulu"
    sütunu "ortak karar" diye okundu. Örneğin 800 hedefte, başarı farkı 0 iken %35,5 yazıldı; doğrusu %34,5.
    Seçenek 2' ve iki kat varyans satırları da yuvarlanmış değerlerle çarpılmıştı. Bu bölümdeki tablolar
    düzeltildi.
  - 3.000 hedefte iki sütun aynı olduğu için seçenek 1'in değerlendirmesi (%81,9) ve onaylanan kararlar
    değişmedi. 800 hedefli satırlar ve seçenek 2' önceki metinde biraz iyimserdi.
- **Komut:** `cd src; python -m nav_power` (çıktı: `nav/power_v2/joint_power.json` ve `manifest.json`; tohum 1;
  süre 175 s).

## 10. Karar tablosu (v2; 16 Aralık 2026'da onaylandı)

| # | Karar | Önerim | Dayanak ve etkisi |
|---|---|---|---|
| 1 | Birincil etki | Eşit ağırlıklı genel ΔSPL; uzak etki ve H ikincil; başarı kaybı sınırı birincil kararın koşulu | Genel etki dört katmana dayanır; uzak etki yalnız ikisine |
| 2 | +0,03 SPL | Güç hesabının hedefi ve pratik önem referansı. Üstünlük: %95 alt sınır > 0. "En az +0,03" iddiası yalnız alt sınır > +0,03 ise | Gerçek etki +0,03 iken bu iddia %2–4 olasılıkla kurulabilir; nokta tahmini ve aralık birlikte raporlanır |
| 3 | N4 referansı | Aynı bilgi, k ve oyun koşulunda seçim SPL'si en yüksek uygun denetimli model; mevcut LightGBM de aday. Ham SPL eşitliğinde: az özellik, sonra regresyon, sonra sabit kimlik sırası | Aralığın sıfırı içermesi eşdeğerlik sayılmaz (6. bölüm) |
| 4 | Katman ağırlıkları | d = 2, 3, 4, 5+ eşit; d = 1 yalnız teknik kontrol | 5+ pratikte d = 5 (seçim kümesinde 789/800) |
| 5 | Örneklem | Seçim 800 hedef (A yarısı, pilot hedefleri ve eski çiftler hariç; `sets_v1` korunur). Teyit 800 hedef (B), test 3.000 hedef; m = 1 (seçenek 1) | Ortak güç: test tek başına %86,5 (başarı farkı 0); iki aşama birlikte %81,9. Test 3.000 × 4 = 12.000 çift |
| 6 | Test hedefleri | Eğitimden ayrılmış eski test hedefleri yeni yönlü çiftlerle kullanılır; eski test çiftleriyle sıfır kesişim, önceki hedef kullanımı ve yöntem geliştirme sınırları raporlanır | "Hiç kullanılmamış hedef" iddiası kurulmaz (4. aşama çiftleri saklanmadı) |
| 7 | Teyit ve geçiş | Seçim A'dan, teyit B'den. Kilit öncesi uygunluk denetimi (5. bölüm). Teste geçiş: teyit kontrolü (ΔSPL tahmini > 0 ve başarı farkı tahmini ≥ −0,02) sağlanırsa; sağlanmazsa test açılmaz | Seçenek 2 seçilirse teyit 2.000 hedef ve tam kural |
| 8 | Oyun koşulları | G1 ana koşul. G2a aynı deterministik sıralayıcıyla tanı kontrolü. G2b ikincil, tek sabit kural. Izgara büyütülmez | Pilotta G2a, G1 ile aynı oynadı; G2b kuralı hiç tetiklenmedi (Ek A.9) |
| 9 | Yapısal özellik | Tek bir derece çıkarma deneyi; PageRank şimdilik yalnız davranış analizinde | — |
| 10 | Başarı kaybı sınırı | Başarı farkının iki taraflı %95 alt sınırı ≥ −0,02 | Gerekçe: amaç başarıyı korurken yolu kısaltmak; SPL başarısız oyunu 0 sayar, ama kısa kazanılan oyunlardaki kazanç birkaç ek kaybı örtebilir. AS1'in "aynı ya da daha yüksek başarı" koşulunun pratik karşılığıdır. Güç: 3.000 hedefte %86,5, 800 hedefte %34,5 (başarı farkı 0) |

**v2'de verilen kararlar** (karar bekleyen seçenekler olarak sunulmuştu):

1. **İki aşama:** Seçenek 1 seçildi (teyit 800 kontrol + test 3.000 tam kural).
2. **`sets_v1`'in teyit ve test kümeleri:** Seçenek 1'de teyit kümesi (800, B) korunabilir. Test kümesi 800
   hedeflidir; kullanılmadan emekliye ayrılır ve 3.000 hedefle yeni bir sürüm çekilir (`sets_v2`, yeni üretici
   akışı, `sets_v1`'in bütün çiftleri dışlanır). Seçenek 2'de teyit de yeniden çekilir.
3. **Başarı sınırı:** −0,02 korundu.

## 11. Sürüm geçmişi ve revizyon isteğinden önce yapılanlar

| Tarih | Sürüm | Olay |
|---|---|---|
| 16 Aralık 2026 | Taslak v1 (`49f7467`) | Hazırlık paketiyle birlikte ilk taslak |
| 16 Aralık 2026 | v1 onayı (`69d7856`) | "Önerilerinin hepsini onaylıyorum" mesajıyla onaylandı olarak işaretlendi |
| 16 Aralık 2026 | — | Bu onaya dayanarak `sets_v1` çekildi (`2695600`); N1/N2 sıralayıcı modülü eklendi (`153a420`) ve 8 sıralayıcının eğitimi başlatıldı |
| 16 Aralık 2026 | Revizyon v2 | "Birinci onay öncesi revizyon" isteği: onay askıya alındı (`6e943d3`) |
| 16 Aralık 2026 | v2 onayı | Seçenek 1, 3.000 hedefli yeni test, −0,02 sınırı; sekiz model korunur; referans seçim hatası düzeltilir |
| 16 Aralık 2026 | — | `sets_v2` test kümesi bir kez çekildi; `nav/active_sets.json` yazıldı |
| 16 Aralık 2026 | — | `nav_rankers.py`: N4 referans seçimi protokole uyduruldu (bkz. aşağıda); sekiz modelin denetimi (`rankers_v1/audit_v2.json`) |
| 16 Aralık 2026 | — | RL öncesi çalışmalar (`7510f3b`) ve son hazırlık (`d10cf1d`): a0/a1 eylemleri, dondurulmuş eşik kuralı, adım adım G1 ortamı |
| 16 Aralık 2026 | v2.1 eki | PPO pilotu için ön kayıt (`nav/ppo_pilot_v1/preregistration.md`), ara kayıt kümesi kuralı (doğrulama A yarısı, seçim, pilot ve erken durdurma hedefleri hariç, `[0, 61]`), üç etkili ikincil aile ve Holm; v2 kararları ve eski güç tabloları değişmedi |

**Referans seçim hatasının düzeltilmesi.** `nav_rankers evaluate`'in ilk sürümü en iyi modeli `names[1:]` arasından,
oyun SPL'lerinin düz ortalamasıyla seçiyordu. Bu, mevcut 4. aşama modelini aday listesinden çıkarıyordu ve katmanları
eşit ağırlıklandırmıyordu. Düzeltilmiş sürüm dokuz adayın hepsini (sekiz yeni model ve mevcut model) dört ana
katmanın eşit ağırlıklı SPL'siyle karşılaştırır. Yalnız ham değerler birebir eşitse az özellik, sonra regresyon, sonra
sabit kimlik sırası (A, B, C, D; regresyon, LambdaRank; mevcut model en sonda) uygulanır. Seçilen modelin dosya
özeti kayda yazılır. `evaluate` aşaması henüz hiç çalıştırılmadı; hata hiçbir sonucu etkilemedi.

Revizyon isteğinden önce başlatılan işler:

- **`sets_v1`:** 5. bölümde. Hiçbir kümede oyun yok.
- **Sıralayıcı eğitimi (`nav/rankers_v1`):** Revizyon isteği geldiğinde sürüyordu. Kullanıcı bitmesini bekleme
  yönünde talimat verdiği için durdurulmadı. Eğitim yalnız eğitim hedeflerini ve erken durdurma için doğrulama
  A yarısından (seçim ve pilot hedefleri hariç) 1.000 çifti kullanır. Seçim kümesinde yalnız çevrim dışı ölçümler
  (Recall@k) üretir; hiçbir oyun oynatmaz. Seçim kümesindeki oyun değerlendirmesi (`nav_rankers evaluate`)
  başlatılmadı; modellerin kullanımı sonraki paketlerin onayına bağlıdır.
- **Eğitimin sonucu ve denetimi:** Eğitim 1.208 saniyede bitti (eğitim 5.566.452, erken durdurma 1.426.068, seçim
  9.437.191 satır). `audit_v2.json`: sekiz modelin bugünkü SHA-256 özetleri eğitim sonunda yazılan manifestoyla aynı.
  Özellik adları temsillerle, ağaç sayıları kayıtla uyumlu. Eğitim hedefleri eğitim bölümünde; erken durdurma
  hedefleri doğrulama A yarısında. Erken durdurma, seçim ve pilot hedefleri birbirinden ayrık; B yarısı
  kullanılmadı. Durdurma çiftleri kayıtlı üretici akışından yeniden üretilerek denetlendi. Çevrim dışı Recall@k
  değerleri, seçim çiftlerinde ε-açgözlü TF-IDF rotalarıyla üretilen durumlardandır; tam ajan oyunu değildir.

## Ek A. Hazırlık paketinin raporu (16 Aralık 2026)

### A.1. Git ve kapsam

- **Başlangıç durumu:** `main` = `origin/main` = `8af9ed7`; `.gitattributes` mevcut; izlenmeyen tek dosya
  `docs/yapilanlar-ve-kod-rehberi.pdf` (dokunulmadı).
- **Dal:** Çalışma `nav/protocol` adlı yerel dalda. `main`'e birleştirilmedi, push yapılmadı.
- **Kapsam dışı bırakılanlar:** 5. aşamanın testi yeniden çalıştırılmadı. Hiçbir model eğitilmedi; Bilge ya da
  LambdaRank kullanılmadı. Yeni teyit ya da test kümesi üretilmedi.

### A.2. 5. aşama kayıtlarının denetimi (salt okunur)

Denetim betiği oturumun geçici klasöründe çalıştırıldı; hiçbir oyun oynamadı.

- **Düzeltilmiş iki yorum kodla uyumlu.**
  - `clicks_won` her ajanın kendi kazandığı oyunlardaki ortalamadır (`peek_metrics.summary`).
  - `helped_share` ve `hurt_share` paydası ilk adaydan sapan bütün kararlardır; göz atılan ve atılmayan
    sayfalar birlikte sayılır, karşılaştırma ilk adayla yapılır.
  - `asama5-kapi.md`'deki metin bu tanımlarla ve `test_round3.json` değerleriyle (9,20; 10,22; 8,84; 9,87 ve
    %12,7 / %23,9, %18,1 / %14,9) uyumlu. Metne dokunulmadı.
- **Cezalı maliyet** her ajan, tohum ve küme için başarı × kazanınca ortalama tık + (1 − başarı) × 100 +
  c × oyun başına göz atılan aday sayısı olarak yeniden kuruldu.
  - Kayıtlarla en büyük fark 1,1 × 10⁻¹⁴.
  - Eşleştirilmiş farkın üç bileşeninin toplamı her satırda farka eşit.
- **Kapı (kayıtlı tam hassasiyetle):**

  | c | Referans | Tohum ortalaması RL − referans | %95 yarı genişlik | Üst sınır |
  |---|---|---:|---:|---:|
  | 0,02 | eşik τ = 0,2 | −1,430403 | 0,202794 | −1,227609 |
  | 0,03 | hiç göz atmayan | −1,668292 | 0,211819 | −1,456473 |

  - Kayıttaki RL maliyeti, üç tohumun maliyetlerinin ortalamasıyla aynı (17,156702 ve 17,988958).
  - Tohum bazlı üst sınırlar −0,934 ile −1,531 arasında.
  - Güven aralıkları oyun bazındaki kayıtlardan yeniden hesaplanmadı, çünkü bu kayıtlar saklanmamış. Kontrol,
    kayıtlı fark, yarı genişlik ve bileşenlerle sınırlı.
- **Modellerin kimliği:** Seçim kaydındaki altı modelin yolu ile model ayarları karşılaştırıldı.
  - c, tohum, seçilen adım, `peek_actions = page`, `privileged = false`, `bc_games = 0` ve `pair_set = round2`
    hepsi uyumlu. Seçilen adımlar: c = 0,02'de 1M, 1M, 1M; c = 0,03'te 250k, 1M, 500k.
  - Model dosyalarının değişiklik zamanı (15 Aralık 14:16–16:42), seçim kaydından (19:29) ve testten (21:56)
    önce.
  - Çalıştırma anında dosya karması kaydedilmemiş. Kimlik yol, ayar dosyası ve zaman damgası düzeyinde
    doğrulanabildi; bugün alınan SHA-256 özetleri sonradan alınmıştır.

### A.3. Örneklem denetimi

- **Nihai test çiftleri:** `round2_test_s0_20000_d3.npz` dosyasında 20.000 kayıt, 19.998 benzersiz yönlü çift
  ve 3.826 hedef var. İki çift ikişer kez geçiyor; fazladan kayıt sayısı 2.
  - d dağılımı: d = 1'de 62, d = 2'de 3.032, d = 3'te 16.906.
- **Diğer kümelerde tekrar:** Seçim kümesinde (2.000) ve teyit kümesinde (8.000) birer çift iki kez var. Eski
  kümelerde tekrar yok.
- **Eski testlerle kesişim:** Yönlü çift kesişimi sıfır.

  | Eski test | Hedef sayısı | Nihai testle ortak hedef |
  |---|---:|---:|
  | Eski kapı testi (2.000 çift) | 1.515 | 1.470 |
  | İlk turun nihai testi (5.000 çift) | 2.635 | 2.524 |
  | İkisinin birleşimi | 3.024 farklı hedef | 2.892 |

  Nihai testin 934 hedefi ilk kez kullanıldı.
- **Hedef ayrıklığı:** Test hedefleri eğitim havuzu, seçim, teyit ve ilk turun doğrulama hedefleriyle kesişmiyor.
- **Belgeleme:** Not, `asama5-kapi.md`'deki "Üçüncü turun nihai testi" bölümüne eklendi. Sonuçların ve kapının
  özgün 20.000 kayıt üzerinden hesaplandığı belirtildi; kayıtlar değiştirilmedi.
- **Kapsam dışı sorun:** Tekrarların nedeni `rl_evaluation.fresh_pairs`'in aynı çekilişte seçilen çiftleri
  dışlamaması. Eski çağrıların sonuçlarını değiştirmemek için düzeltilmedi; yeni üretici (`nav_pairs`) bunu
  ele alıyor.

### A.4. Altyapı

| Modül | İçerik |
|---|---|
| `nav_game.py` | G1, G2a, G2b; kayıp nedenleri; mesafe kâhini (`k=None` küresel BFS, `k=10` aday kâhini); sabit geri dönüş kuralı |
| `nav_metrics.py` | Oyun bazında kayıt (anonim görev kimliği: "başlangıç>hedef"in SHA-256'sının ilk 16 hanesi), SPL, paydaları ayrı özetler, ortak kazanılan tıklamalar, katman etkileri, hedef bootstrap'ı, çalıştırma manifestosu |
| `nav_pairs.py` | Katmanlı çift üreticisi (ayrı başlangıç ve hedef havuzları, parti içi ve partiler arası tekrarsızlık, dışlama listeleri, yetersiz havuzda hata), parmak iziyle kesişim denetimi |
| `nav_power.py` | Varyans bileşenleri ve hedef kümeli güç simülasyonu |
| `nav_pilot.py` | Sınırlı pilot (vekil ajanlar, doğrulama hedefleri) |
| `peek_metrics.py` | Eski ajanlar için ayrı sayımlar: göz atılan ve atılmayan sayfalardaki sapmalar; seçilen adayın ilk adayla ve mevcut sayfayla karşılaştırması (`classify_decision`, `decision_summary`). `summary()` ve eski kayıtların anahtarları değişmedi |

**Sabit geri dönüş kuralı (G2b):** Mesafe modeli puanlarıyla karşılaştırma yapılır:

- ileri = 1 + tahmini mesafe(en iyi aday);
- geri = 2 + tahmini mesafe(önceki sayfada puanlanmış, hâlâ ziyaret edilmemiş en iyi bağlantı).

Kural, geri + pay < ileri ise geri döner. Pay bu pakette 0; ayarı sonraki pakete bırakıldı.

**G3 karşılaştırması:** `westleskovec.py`'nin belgelediği Algoritma 1 ile G2 arasındaki farklar:

- Algoritma 1 ziyaret edilmiş komşuları da yığına koyar ve her yığından çıkışı bir adım sayar.
- Çıkmazdan sonra geri dönüş ayrıca sayılmaz: atadaki bir sonraki aday doğrudan çıkar. G2'de her geri adım bir
  tıktır.
- Aday sınırı yoktur ve vazgeçme olasılığı (ρ) vardır.

Makalenin bu pakette doğrudan bir kopyasına erişilemedi; bu nedenle karşılaştırma `westleskovec.py`'nin
docstring'ine ve 2. aşama belgesine dayanıyor. Makaleyle satır satır doğrulanmadı. G3 tarihsel referans olarak
kaldı; bu pakette değiştirilmedi.

**Testler:**

- `ruff check src tests` temiz. `pytest -m "not slow"`: 197 geçti, 2 seçilmedi (yavaş).
- `tests/test_navigation_protocol.py` 25 test içeriyor; 2'si gymnasium yoksa atlanır.
- Toplanan test sayısı 199; veri gerektirmeyen 186.
- CI'deki sayının 115 + 23 = 138 olması bekleniyor. Bu, CI'de değil, yerelde hesaplandı.

Yeni testlerin doğruladıkları:

- **Düzeltilmiş iki yorum:**
  - Ortak kazanılan tıklamalar: kendi kazanılan oyunlardaki ortalamalar, koşullu ortalama farkı ve bütün
    oyunlara bölünmüş katkı ayrı. Ortak oyun yoksa koşullu ortalama tanımsız, katkı 0.
    `paired_breakdown.clicks_both_won` katkıya eşit.
  - Mevcut sayfa 3, ilk aday 2, seçilen aday 3: seçilen aday ilk adaydan uzak, mevcut sayfayla eşit mesafede.
    Göz atılan ve atılmayan sayfa, ilk adayın seçilmesi, eşit mesafe ve ulaşılamaz aday ayrı ayrı sınandı.
- **Oyun kuralları:**
  - G1 açgözlüsü `game.py`'nin oyunlarını birebir oynuyor (40 rastgele çift).
  - Zorunlu ve isteğe bağlı geri dönüş, peş peşe geri dönüş, ziyaret edilmişlerin bir daha sunulmaması.
  - Hedefin geri dönüşten önce otomatik tıklanması, son izinli tıkta başarı, üç kayıp nedeni, geçersiz
    hamlelerin reddi.
  - Küresel BFS kâhininin en kısa yolu izlemesi.
- **Ölçütler:** SPL ve paydalar; kayıtların saklanıp okunması; katman etkileri ve hedef bootstrap'ı.
- **Çift üreticisi:** Parti içinde ve sonraki partilerde tekrar yok (iki ayrı test); yetersiz havuzda hata
  veriliyor; parmak iziyle kesişim denetimi çalışıyor.
- **Güç simülasyonu:** Varyans bileşenleri doğru kestiriliyor, güç hedef sayısıyla artıyor, hedef başına fazla
  oyun bağımsız hedefin yerini tutmuyor.

### A.5. Pilot: koşullar

- **Komut:** `cd src; python -m nav_pilot --targets 120 --per-cell 2 --workers 4`
- **Süre:** 595 saniye. Bunun çoğu uygunluk sayımı (yaklaşık 8.700 BFS); oyunlar ajan başına 10–22 saniye.
- **Çıktı:** `data/interim/trwiki/20261001/nav/pilot_v1/`:
  - `pairs.npz` ve `pairs_fingerprint.json`;
  - `games_<ajan>.npz`;
  - `summaries.json`, `power.json`, `eligibility.json`;
  - `manifest.json`: SHA-256 özetleri (alt graf, başlık ve giriş modelleri, `meta.json`, TF-IDF matrisleri,
    pilot çiftleri), parametreler, sürümler (Python 3.13.7, numpy 2.5.4, LightGBM 4.7.0), komut ve süre.
- **Hedefler:** Doğrulama A yarısından 120 hedef. Bunlar 2–3. turun seçim kümesinin hedef havuzu, yani geliştirme
  hedefleri.
  - 125 hedef denendi, 5'i reddedildi: 4'ü 5+ katmanında, 1'i d = 2'de yeterli başlangıç olmadığı için.
  - Her hedef × 4 ana katman × 2 çift = 960 çift; tekrar yok.
  - Eski doğrulama çiftleri dışlandı.
  - 5+ katmanındaki bütün çiftlerin mesafesi 5.
- **Başlangıç havuzu:** En büyük güçlü bağlı bileşen.
- **Ajanlar:** Eğitim ya da ince ayar yok.
  - LightGBM başlık modeliyle açgözlü G1, G2a ve G2b (geri dönüş kuralıyla);
  - TF-IDF başlık benzerliğiyle açgözlü G2a;
  - LightGBM'in ilk 10 adayı içinde gerçek BFS mesafesine göre seçen aday kâhini, G1 ve G2a.

### A.6. Pilot: sonuçlar (geliştirme kümesi, 120 hedef, bir tohum)

| Ajan | Başarı | SPL | Optimum | ≤ d + 1 | L/d medyan (kazanılan) | L − d ort. / %90 (kazanılan) | Kayıp: bütçe |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM, G1 | %79,8 | 0,451 | %21,5 | %34,3 | 1,75 | 11,8 / 36 | %20,2 |
| LightGBM, G2a | aynı | aynı | aynı | aynı | aynı | aynı | aynı |
| LightGBM, G2b (kural) | aynı | aynı | aynı | aynı | aynı | aynı | aynı |
| TF-IDF, G2a | %74,3 | 0,379 | %15,7 | %23,5 | 2,00 | 12,5 / 44 | %25,7 |
| Aday kâhini (ilk 10), G1 ve G2a | %89,6 | 0,728 | %52,2 | %67,3 | 1,00 | 3,0 / 6 | %10,4 |

Katmanlara göre SPL:

| Ajan | d = 2 | d = 3 | d = 4 | d = 5 |
|---|---:|---:|---:|---:|
| LightGBM, G1 | 0,447 | 0,434 | 0,458 | 0,463 |
| TF-IDF, G2a | 0,475 | 0,366 | 0,341 | 0,333 |
| Aday kâhini, G1 | 0,773 | 0,696 | 0,709 | 0,733 |

Gözlemler (revizyonla düzeltildi; ayrıntı Ek A.9):

- **Kayıp nedenleri ve geri dönüşler.** LightGBM'in üç koşulu da 960 oyunda 766 başarı, 194 bütçe kaybı ve sıfır
  geri dönüş verdi. TF-IDF G2a tek bir zorunlu geri dönüş yaptı ve o d = 2 oyununu 48 tıkta kazandı. Yani bir
  ara adımda ziyaret edilmemiş bağlantının kalmadığı durum pilotta en az bir kez oluştu. Hiçbir oyunun çıkmazla
  bitmemesi, grafta çıkmaz olmadığı anlamına gelmez.
- **G2b kuralı tetiklenmedi; nedeni belirlenemedi.** Kural, zorunlu geri dönüş dışında yalnız en iyi ileri
  adayın tahmini mesafesi, önceki sayfadaki en iyi denenmemiş bağlantınınkinden 1 + pay tıktan fazla kötüyse
  geri döner. Pilot kayıtlarında bu puan farklarının dağılımı yok; kuralın neden hiç tetiklenmediği bu
  kayıtlardan belirlenemez.
- **Aday kâhini bir ayrıcalıklı vekildir.** İlk 10 aday içinde gerçek BFS mesafesine göre seçen kâhin SPL'yi
  0,451'den 0,728'e çıkarıyor (+0,277). Bu, aynı aday filtresinde başka kararların daha iyi sonuç verebildiğini
  gösterir. Kâhin gerçek BFS bilgisi kullanır; fark, RL için kazanılabilir bir etki sayılmaz. Kâhinin 100 tıkta
  kaybettiği %10,4'lük oyunlar da hedefin erişilmez olduğunu kanıtlamaz.
- **5+ katmanı.** Pilotun 5+ katmanındaki 240 görevin hepsi d = 5; pilot d ≥ 6 hakkında bilgi vermez.
- **LightGBM sıralayıcısı TF-IDF'ten iyi.** Genel etki +0,072 SPL (hedef bootstrap'ı %95: +0,030 ile +0,112).
  - Fark uzak katmanlarda büyüyor: Δ2 −0,03, Δ3 +0,07, Δ4 +0,12, Δ5 +0,13.
  - Uzak etki +0,124 (+0,078 ile +0,166), H +0,104 (+0,067 ile +0,141).
  - Bu sonuç bir geliştirme kümesinde, 120 hedefle elde edildi; hipotez testi değildir.
- **Karşılaştırılabilirlik uyarısı:** Bu sayılar 5. aşamanın sayılarıyla (ör. hiç göz atmayan ajanın d ≤ 3'te
  %90 başarısı) doğrudan karşılaştırılamaz. Pilot her hedefe eşit sayıda çift veriyor. 5. aşamanın çiftleri ise
  rastgele çiftlerin d ≤ 3 süzgecinden geçmesiyle çekildi; bu, d ≤ 3'te çok başlangıcı olan hedefleri öne
  çıkarır. Bunun farkı açıkladığı bir varsayımdır; ölçülmedi.

### A.7. Güç analizi

- **Vekil seçimi:** RL olmadığı için iki gerçek ajanın oyun bazındaki SPL farkı vekil olarak kullanıldı.
  - "Sıralayıcı" vekili (LightGBM − TF-IDF, G2a) kullanılabilir tek vekil.
  - "Geri dönüş kuralı" ve "zorunlu geri dönüş" vekillerinin farkı her oyunda 0 çıktı; güç hesabına
    katılmadılar.
- **Varyans bileşenleri** (katman 2, 3, 4, 5+):
  - oyun içi varyans 0,118 / 0,043 / 0,038 / 0,043;
  - hedefler arası varyans 0,042 / 0,087 / 0,048 / 0,054.
- **Varsayımsal etkiler:**
  - genel etki için dört katmanda eşit Δ;
  - uzak etki ve H için yalnız d = 4 ve 5+'da Δ (Δ2 = Δ3 = 0).
- **Gerekli sayılar 9. bölümde.** Revizyon notu: bu bölümdeki bileşen modeli katmanlar arası kovaryansı
  küçülttüğü için gücü iyimser hesapladı; ilk taslaktaki 9. bölümün tablosu geçersiz sayıldı ve iki koşulu
  birlikte sınayan hesapla değiştirildi.

**Sınırlılıklar:**

- Vekil farkın büyüklüğü ve varyansı gerçek RL farkını temsil etmeyebilir.
- Pilot hedefleri geliştirme hedefleri. Mesafe modelleri eğitim hedeflerinde eğitildiği için SPL burada eğitim
  hedeflerindekinden düşük, varyans ise farklı olabilir.
- Pilot tek tohumla oynandı; RL'nin tohumlar arası varyansı modelde yok. Tohum ortalaması oyun içi varyansı
  azaltır; bu açıdan tahminler temkinli.
- Simülasyon normal yaklaşımla aralık kurar; nihai analiz hedef bootstrap'ı kullanacak.

### A.8. Commit'ler (`nav/protocol`, yerel)

- `docs: sample note for the round-3 final test (duplicates and overlaps with earlier tests)` (`3c41e45`)
- `Keep peek-page and current-page decision counts apart in peek_metrics` (`d665318`)
- `Add navigation research infrastructure: back-move game variants, per-game records, stratified pairs, power
  simulation` (`9319627`)
- `docs: draft navigation protocol with the preparation report; test that G1 greedy replays game.py`

### A.9. Birinci onay öncesi revizyon (16 Aralık 2026)

**Kapsam.** Mevcut pilot kayıtları, ilgili kod, küçük yapay testler ve simülasyonlar. Yeni oyun oynanmadı, küme
üretilmedi, eğitim başlatılmadı (sürmekte olan eğitim için 11. bölüm). 5. aşamanın testi yeniden oynanmadı.

**Kaynak eşlemesi.** Özgün belgenin 2. sayfası ve planın 6. sayfası yerel PDF'lerden metin olarak okundu
(`pypdf`); revizyon isteğindeki özetle uyumlu. Plan, AS1'e "zorluk seviyesine göre kırılım", AS4'e West–Leskovec
SARSA ajanının yeniden üretimiyle doğrudan kıyası ekliyor.

**Pilot kayıtlarının incelenmesi** (`games_*.npz`; `reason`, `backs`, `forced_backs`, `max_depth`):

| Ajan | Başarı | Bütçe kaybı | Diğer kayıp | Geri dönüş (zorunlu) | Geri dönüşlü oyun |
|---|---:|---:|---:|---:|---:|
| LightGBM G1, G2a, G2b | 766 | 194 | 0 | 0 (0) | 0 |
| TF-IDF G2a | 713 | 247 | 0 | 1 (1) | 1: d = 2, 48 tıkta kazanıldı, en büyük yığın derinliği 47 |
| Aday kâhini G1, G2a | 860 | 100 | 0 | 0 (0) | 0 |

**G2b kuralı (`nav_game.backtrack_rule`).** Geri dönüş, 2 + tahmin(önceki sayfadaki en iyi denenmemiş bağlantı)
+ pay < 1 + tahmin(en iyi aday) ise seçilir. Yani en iyi ileri adayın tahmini mesafesi, ebeveyndeki en iyi
denenmemiş seçeneğinkinden 1 + pay tıktan fazla büyük olmalıdır. Pay pilotta 0'dı.

**Güç.** 9. bölüm. Yeni kod: `nav_power.target_cells`, `joint_power`, `joint_grid`, `pilot_differences` ve
`python -m nav_power` komutu. Yeni test `test_target_cells_and_joint_power` şunları doğrular: hedef başına 16 ve 1
satır, bütün seçimlerin eşit sıklığı, eşit olmayan oyun sayısında hata, etkisizken düşük ret oranı, büyük etkide
yüksek güç, ortak kararın tek tek kararlardan büyük olmaması, Holm'un düzeltmesizden büyük olmaması ve bootstrap
yolu.
