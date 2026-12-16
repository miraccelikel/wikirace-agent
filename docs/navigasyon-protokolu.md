# Yerel navigasyon araştırması: protokol

> **Onaylandı (16 Aralık 2026).** Kullanıcı 10. bölümdeki önerilerin hepsini, 2. bölümdeki araştırma sorusu
> eşlemesini ve test hedeflerinin yeni çiftlerle yeniden kullanılmasını onayladı. Bu tarihten sonra yapılan
> değişiklikler 11. bölümde gerekçesiyle kaydedilir. Teyit ve test kümelerinde ajanlar, karar kuralları bu belgede
> yazılı olarak, birer kez oynatılır.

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

## 2. Araştırma soruları

Planın araştırma sorularından depoda üçünün konusu açıkça görülüyor:

- AS2: c'ye göre strateji değişimi;
- AS3: metin temsili;
- AS4: insanlarla ve West–Leskovec ile karşılaştırma.

Planın AS1 ve AS5 sorularının metni depodaki belgelerde yok; aşağıdaki eşleme 16 Aralık 2026'da onaylandı.

| Bu araştırma | Konu | Planın sorusuyla ilişkisi |
|---|---|---|
| AS1 | Metin temsili: TF-IDF, mevcut çoklu temsil ve Bilge eklemesi navigasyonu ne kadar değiştiriyor? | Planın AS3'ü |
| AS2 | Öğrenilmiş sıralama: mesafe regresyonu ile sıralama amacı (LambdaRank) | Yeni (Wikispeedia'daki tekrarsız deneyin Türkçe karşılığı) |
| AS3 | Aday havuzu ve geri dönüş: ilk k sınırı ve G1/G2a/G2b kuralları | Yeni |
| AS4 | RL'nin katkısı ve uzaklıkla etkileşimi | Planın 5. aşamasının navigasyon tarafı |
| AS5 | Navigasyon davranışı: optimum, ek yük, kayıp nedeni, geri dönüş | Planın AS4'ündeki ek yük ölçüleri |
| AS6 | Ücretli bilginin değeri: güçlü temsil varken girişe göz atmanın değeri | Planın AS2'si ve 3. aşamadaki Bilge bulgusu |

Türkçe grafta insan verisi yok; bu araştırma insanlarla karşılaştırma taahhüt etmez. Wikispeedia'daki insan
karşılaştırması tarihsel referans olarak kalır.

## 3. Oyun koşulları ve bilgi rejimi

| Koşul | Kural | Kod |
|---|---|---|
| G1 | Mevcut oyun: geri dönüş yok, çıkmaz kayıptır | `nav_game.play(mode="g1")` |
| G2a | Çıkmazda zorunlu geri dönüş; başka geri dönüş yok | `mode="g2a"` |
| G2b | G2a + ileri aday varken isteğe bağlı geri dönüş | `mode="g2b"` |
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

Bilgi rejimi (önerilen, mevcut `information.py` ve `features.py` ile karşılaştırılabilir):

- **Ücretsiz:** hedefin girişi (mevcut kodda hedefin girişi her puanda kullanılıyor; bu korunur), mevcut sayfanın
  girişi ve görünen bağlantı başlıkları.
- **Kapalı:** ziyaret edilmemiş adayın girişi. Navigasyonda göz atma eylemi yoktur; ücretli bilgi yalnız AS6'da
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

### Kümeler (onaylandı)

| Küme | Hedefler | Kullanım |
|---|---|---|
| Pilot (`nav/pilot_v1`) | Doğrulama A yarısından 120 hedef | Geliştirme; kilitli kümelerden dışlanır |
| Seçim | Doğrulama A yarısından 800 hedef (pilot hedefleri hariç) × 4 ana katman × 1 çift | Model ve eşik seçimi, tekrarlanabilir |
| Teyit | Doğrulama B yarısından 800 hedef × 4 × 1 = 3.200 çift | Bir kez |
| Test | Test hedeflerinden 800 hedef × 4 × 1 = 3.200 çift | Bir kez; hedeflerin daha önce kullanıldığı açıkça raporlanır |

Seçim kümesinin büyüklüğü (800 hedef) teyit ve testle aynı tutuldu; bu, onaylanan örneklem kararının seçim
kümesine uygulanmasıdır.

Alternatif: test hedeflerinden, 5. aşamanın testlerinde hiç kullanılmamış olanlar (en çok 419) ayrılabilir. Bu
daha temiz ama küçük bir kümedir (10. bölüm, karar 6).

### Kesişim denetimi

`nav_pairs.fingerprint` her kümenin yönlü çiftlerini ve hedeflerini tuzlu SHA-256 özetleri olarak saklar.
`check_disjoint` yeni bir kümeyi kilitli kümelerin özetleriyle karşılaştırır ve yalnızca kesişim sayılarını
döndürür; kilitli kümelerin oyunlarına ya da sonuçlarına bakmaz. Kurallar:

- Değerlendirme kümelerinin hedefleri eğitim hedefleriyle kesişmez; kesişirse hata verilir.
- Aynı yönlü çift iki kümede olmaz.
- Pilot ve seçim kümeleri teyit ve test kümeleriyle hedef paylaşmaz.

## 6. AS4: RL'nin katkısı

### Referans seçme kuralı (önerilen)

Referans, önceden tanımlanmış uygun denetimli sıralayıcılar arasından, aynı bilgi, aday ve geri dönüş
koşullarında, seçim kümesinde ana katmanların eşit ağırlıklı ortalama SPL'si en yüksek olandır.

- **Aday listesi:** AS1 ve AS2'nin bütün sıralayıcıları (A–D temsilleri × mesafe regresyonu ve LambdaRank), aynı
  G koşulunda açgözlü politikayla. G2b'de ayrıca sabit geri dönüş kuralı.
- **Eşitlik bozma:** SPL farkı seçim kümesinin hedef bootstrap'ında %95 aralık içinde kalıyorsa basit olan seçilir.
  Sıralama: daha az özellik, sonra mesafe regresyonu.
- **Seçim başarısızlığı:** Hiçbir sıralayıcı mevcut LightGBM başlık modelini geçemezse referans mevcut modeldir. Bu
  durum raporlanır.

Model şimdiden seçilmez.

### Etkiler

- Δd = SPL(RL, d) − SPL(referans, d); tohumlar önce oyun içinde ortalanır.
- Genel etki: dört ana katmanın eşit ağırlıklı ortalaması.
- Uzak etki: (Δ4 + Δ5+) / 2.
- Etkileşim: H = (Δ4 + Δ5+) / 2 − (Δ2 + Δ3) / 2.

Pozitif H tek başına uzak görevlerde üstünlük kanıtı değildir. H, Δ2 ve Δ3 negatifken de pozitif olabilir.
Uzak görevlerde üstünlük için uzak etkinin kendisi sıfırdan büyük olmalıdır.

### Hipotezler ve karar kuralları (seçenekler)

| Konu | Önerim | Alternatif |
|---|---|---|
| Birincil hipotez | Genel etki > 0 (RL, referanstan yüksek SPL) | Uzak etki > 0 |
| İkincil hipotezler | Uzak etki > 0; H > 0; başarı oranı farkı | Yalnız uzak etki |
| Minimum anlamlı etki | Genel etkide +0,03 SPL | +0,02 (daha çok hedef gerekir) ya da +0,05 |
| Başarı kaybı sınırı | RL − referans başarı farkının %95 alt sınırı ≥ −2 puan (eşdeğer olmayan alt sınır) | −1 puan |
| Çoklu karşılaştırma | Birincil tek test; ikinciller Holm düzeltmesiyle | Bonferroni |
| Güven aralığı | Bütün katmanları birlikte yeniden örnekleyen hedef bootstrap'ı (`target_bootstrap`), ayrıca tohum bazlı rapor | Tohumlar ayrı birimler olarak |

Karar kuralı (önerilen): Birincil hipotez, genel etkinin %95 aralığının alt sınırı sıfırın üstündeyse ve başarı
kaybı sınırı sağlanıyorsa kabul edilir. Minimum anlamlı etki raporlamada kullanılır; anlamlılık eşiği olarak
kullanılmaz.

## 7. AS1, AS2 ve AS6: temsil ve sıralayıcı deneyleri (bir sonraki paket)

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
- **AS6:** En iyi temsille girişe göz atmanın değeri c ızgarasında ölçülür (3. aşamadaki c\* hesabının
  navigasyon koşullarındaki karşılığı). Değer sıfırsa bu bir bulgu olarak raporlanır.

## 8. Analiz

- Tohum (RL eğitim tohumu) başına oyunlar önce oyun içinde ortalanır. Tohumların güven aralıkları ortalanmaz.
- Birim hedeftir: bütün katmanlar hedefle birlikte yeniden örneklenir (eşleştirilmiş bootstrap, 2.000 tekrar).
- Tekrar eden çift olmaz (üretici bunu engeller); yine de kayıt ve benzersiz çift sayıları ayrı raporlanır.

## 9. Örneklem büyüklüğü

Ek A.6'daki pilot ve simülasyona göre (vekil fark: LightGBM ile TF-IDF sıralayıcısı, G2a, SPL; %95 güven, %80 güç):

| Etki büyüklüğü (SPL) | Genel etki, m = 1 / 2 | Uzak etki, m = 1 / 2 | Etkileşim H, m = 1 / 2 |
|---|---:|---:|---:|
| 0,02 | 1.200 / 1.200 hedef | 1.200 / 1.200 | 1.600 / 1.200 |
| 0,03 | 600 / 400 | 600 / 600 | 800 / 600 |
| 0,05 | 200 / 150 | 200 / 200 | 300 / 200 |

- m, hedef başına ve ana katman başına çift sayısıdır. Bir kümedeki çift sayısı = hedef × 4 × m.
- Hedef sayıları kaba bir ızgaradan gelir (50, 100, 150, 200, 300, 400, 600, 800, 1.200, 1.600, …). Her
  hücre 500 simülasyondur; güç tahmininin Monte Carlo hatası yaklaşık ±2 puandır.
- Varyansın büyük kısmı hedefler arası. Bu yüzden hedef başına ikinci çift gerekli hedef sayısını en çok bir ızgara
  adımı azaltıyor; bağımsız hedefin yerini tutmuyor.
- Uygun hedef sayıları (her ana katmanda en az m başlangıç), m = 1 / 2 için:
  - doğrulama B yarısında 2.144 / 2.053;
  - test hedeflerinde 4.284 / 4.125;
  - doğrulama A yarısında 2.125 / 2.059 (pilotun 120 hedefi buna dahil).
- **Sınırlı hedef sayısında erişilebilir güç** (genel etki, m = 1, 2.000 simülasyon):

  | Hedef sayısı | Δ = 0,015 | Δ = 0,02 | Δ = 0,03 |
  |---:|---:|---:|---:|
  | 400 | %26 | %43 | %75 |
  | 800 | %46 | %69 | %96 |
  | 2.000 | %82 | %98 | %100 |

- **Duyarlılık:** Vekil farkın varyansı gerçek RL farkınınkinden farklı olabilir. Varyans iki katına çıkarsa,
  800 hedefte Δ = 0,03'ün gücü %96'dan %74'e düşer.

## 10. Karar tablosu (16 Aralık 2026'da önerilerin hepsi onaylandı)

| # | Karar | Önerim | Alternatif | Maliyet ve etkisi |
|---|---|---|---|---|
| 1 | Birincil hipotez | Genel etki > 0 (dört ana katmanın eşit ağırlıklı ortalaması) | Uzak etki > 0 | Uzak etki benzer hedef sayısı ister ama yalnız iki katmana dayanır |
| 2 | Minimum anlamlı etki | Genel etkide +0,03 SPL | +0,02 ya da +0,05 | 0,03 için 600 hedef (m = 1). 0,02 için 1.200; doğrulama B'de mümkün ama vekil varyansı yanlışsa sınırda. 0,05 için 200 |
| 3 | Referans seçme kuralı | 6. bölümdeki kural: uygun denetimli sıralayıcılar arasından, aynı koşullarda, seçim kümesinde eşit ağırlıklı SPL'si en yüksek olan; eşitlikte basit olan | En iyi sıralayıcı yerine mevcut LightGBM başlık modeli sabit referans | Kural daha zorlu bir referans verir; sabit referans RL'nin katkısını büyük gösterebilir |
| 4 | Katman ağırlıkları | 2, 3, 4 ve 5+ eşit ağırlık; d = 1 yalnız teknik kontrol | Grafın doğal mesafe dağılımına göre ağırlık | Eşit ağırlık uzak görevleri görünür kılar; doğal ağırlıkta 5. aşamaya benzer bir karışım çıkar |
| 5 | Örneklem sayıları | Teyit ve test kümelerinin her biri 800 hedef × 4 katman × m = 1 = 3.200 çift. Genel etki 0,03'te güç ≈ %96; etkileşim 0,03'te %83 | 600 hedef (2.400 çift; genel etki 0,03'te %80) ya da 1.200 hedef (4.800 çift; 0,02 için) | Oyun maliyeti küçük: pilotta 960 oyun ajan başına yaklaşık 20 saniye sürdü (4 süreç) |
| 6 | Test hedefleri | Test hedefleri yeniden kullanılır, yeni yönlü çiftlerle; 5. aşamanın test kümeleriyle çift kesişimi sıfır, hedef kesişimi raporlanır | 5. aşamanın testlerinde hiç kullanılmamış en çok 419 test hedefi | Alternatif daha temiz ama 419 hedef 0,03'ü %80 güçle saptamaya yetmez |
| 7 | Teyit kümesi | Doğrulama B yarısı (2.144 uygun hedef) | Doğrulama A'dan pilot hariç bir parça | B, 5. aşamanın teyit kümesinin hedeflerini paylaşır, ama çiftler yeni |
| 8 | Geri dönüş koşulları | G1 ana koşul; G2b ikincil (geri dönüşün değeri için). G2a yalnız raporda | G1/G2a/G2b'nin üçü de tam ızgara | Pilotta hiç çıkmaz olmadı: G2a, G1 ile birebir aynı oynadı (Ek A.6). G2a'yı ayrı koşul tutmak ızgarayı boşuna büyütür |
| 9 | Yapısal özellik | Tek bir derece çıkarma deneyi | PageRank'i yeni önsel olarak eklemek | PageRank yeni bir özelliktir ve ayrı raporlanmalı |
| 10 | Başarı kaybı sınırı | RL − referans başarı farkının %95 alt sınırı ≥ −2 puan | −1 puan | −1 puan, aynı hedef sayısında daha sık "sınır sağlanmadı" sonucu verir |

## 11. Onaydan sonraki değişiklikler

(Henüz yok.)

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

Gözlemler:

- **Hiç çıkmaz olmadı.** Bütün kayıplar bütçe kaybı. G2a bu yüzden G1 ile birebir aynı oynadı.
  - Sabit geri dönüş kuralı 960 oyunda bir kez bile tetiklenmedi.
  - TF-IDF ajanı 960 oyunda tek bir geri dönüş yaptı.
  - Bu grafta kayıplar çıkmazdan değil, 100 tıklık bütçe içinde dolaşmaktan geliyor. Zorunlu geri dönüş tek
    başına bir şey değiştirmiyor; geri dönüşün değeri ancak isteğe bağlı ve daha agresif bir kuralla
    ölçülebilir.
- **İlk 10 aday sınırı içinde bile büyük bir pay var.** Aday kâhini SPL'yi 0,451'den 0,728'e çıkarıyor. Ortak
  kazanılan 766 oyunda kâhin 10,3 tık daha az kullanıyor; bu, bütün oyunlara bölünmüş katkıda −8,2 tık ediyor.
  - Aday kâhini de oyunların %10,4'ünü bütçede kaybediyor. İlk 10 sınırı ve açgözlü seçim birlikte bazı
    hedefleri erişilmez kılıyor.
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
- **Gerekli sayılar 9. bölümde.**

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
