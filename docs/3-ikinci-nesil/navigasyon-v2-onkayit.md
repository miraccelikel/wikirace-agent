# İkinci nesil navigasyon çalışması · Ön kayıt

18 Aralık 2026 · **ONAYLANDI (18 Aralık 2026, 11:22), bitiş tarihi hariç.** Kullanıcı 10. bölümdeki önerilerin
hepsini kabul etti. Onay anında P1 dışında yeni bir sonuç görülmemişti.

[Çalışma planı](../arsiv/navigasyon-v2-calisma-plani.md) · [v1 rota tanısı](../2-navigasyon-v1/navigasyon-v1-rota-tanisi.md) ·
[v1 nihai testi](../2-navigasyon-v1/navigasyon-ppo-nihai-test.md) · [P1 raporu](raporlar/09-p1-v1-kapanis.md)

Bu belge P1–P5 için karşılaştırma kurallarını sonuçlardan önce sabitler. 7. bölümdeki üç eşik ve 10. bölümdeki
maddeler kullanıcının 18 Aralık 2026 tarihli yazılı kararıyla ("Önerilerini kabul ediyorum") onaylandı. Onaydan
sonra yapılan her değişiklik gerekçesiyle değişiklik kaydına yazılır.

**Adlandırma.** Bu belgede "v1", protokol v2 / Ek v2.1 altında eğitilip test edilen birinci nesil ajanlardır
(N4 ve PPO-Full). Mevcut "protokol v2" ile karışmaması için P5'te yazılacak yeni protokole
**"ikinci nesil protokol"** denir (10. bölüm, madde 1).

## 1. Dondurulmuş referanslar

18 Aralık 2026'da `python -m nav_v2_checks` ile doğrulandı (kayıt `nav/v2_local/09/checks.json`).

| Ajan | Dosya | SHA-256 | Eğitim adımı | Girdi |
|---|---|---|---:|---|
| N4 | `rankers_v1/C_lambdarank.txt` | `f02cecbb…` | — | 10 başlık özelliği (2. bölüm) |
| PPO-Full tohum 0 | `ppo_pilot_v1/seeds/seed0/checkpoint_200k.zip` | `3bcf3f77…` | 200.000 | 12 serbest gözlem |
| PPO-Full tohum 1 | `ppo_pilot_v1/seeds/seed1/checkpoint_300k.zip` | `9d5f88dd…` | 300.000 | 12 serbest gözlem |
| PPO-Full tohum 2 | `ppo_pilot_v1/seeds/seed2/checkpoint_300k.zip` | `ba03b7c1…` | 300.000 | 12 serbest gözlem |

Üç PPO dosyası `checkpoint_choice.json` kaydındaki seçimle aynı. Bu modeller yeniden eğitilmez, değiştirilmez.
Seçim kümesindeki kayıtları (`ppo_pilot_v1/selection/seed*_full.npz`, `pre_rl_v1/selection/a0_*.npz`,
`route_audit_v1/`) A ve D ajanlarının doğrulanmış referansıdır.

## 2. Bilgi rejimleri

### 2.1 N4'ün mevcut girdisi (R0'ın parçası)

`C_lambdarank.txt` başlığındaki özellikler: dört aday başlığı–hedef girişi benzerliği (TF-IDF, MiniLM, BERTurk,
Bilge), aynı dört temsilde mevcut sayfa girişi–hedef girişi benzerliği, adayın **çıkış** derecesinin logaritması
ve adım sayısı. **Hedef girişinde adayın bağlantı olarak geçtiğini gösteren bir özellik yok** (t → v yok). Giriş
derecesi, BFS uzaklığı, görev kimliği ve hedefe gelen bağlantılar da yok. Metin benzerlikleri, adayın hedef
girişinde adı geçiyorsa dolaylı bir sinyal taşıyabilir. Bu bulgu `tests/test_nav_v2_p1.py` ile model başlığından,
`features.py` kodundan ve küçük bir sentetik grafta derecenin çıkış derecesi olduğu sınanarak doğrulandı.

PPO-Full'un 12 gözlemi (`nav_env.FEATURES`) yalnız N4 puanları, iki önerinin Bilge benzerlikleri, sıralar, tık
sayısı, bağlantı ve aday sayısıdır. Uzaklık, d₀, hedef girişi bağlantısı ve görev kimliği yoktur.

### 2.2 Rejimler

| Rejim | Ajana açık | Ajana kapalı | Kullanıldığı yer |
|---|---|---|---|
| R0 | Mevcut sayfanın girişi, görünen bağlantı başlıkları, hedefin düz metin girişi, v1 önselleri ve 2.1'deki özellikler | Adayların girişleri ve tam metinleri, hedefe gelen bağlantılar, BFS uzaklığı, graf gömmeleri | H1–H6, P4'teki dört ajan |
| R1 | R0 + açılmış mevcut sayfanın tüm görünür metni, bağlantıların bölüm, cümle, konum ve tekrar bilgisi + hedefin **giriş bölümündeki giden** bağlantıların kimlikleri (t → v) | R0'daki kapalı alanlar; hedefin giriş dışındaki metni ve bağlantıları | H7, H8, koşullu N4+ |
| R2 | R1 + kayıtlı durumlarda adayların girişleri | Oyun oynatılmaz | Yalnız 18B'deki AS6 tanısı |

- **Yön kuralı.** t → v (hedefin girişinden adaya bağlantı) R1'de gözlenebilir. v → t (adaydan hedefe bağlantı)
  H7'nin etiketi, d(v, t) ise bütün modellerin etiketidir. Hiçbiri özellik olamaz. Ters komşuluk listesi, giriş
  derecesi ve BFS uzaklık dizileri özellik üreten koda verilmez. Her yeni özellik üreticisi bu iki yönü ayıran
  sentetik bir testle gelir.
- **Bellek yok.** Açılmış sayfalardan yeni bir geçmiş belleği kurulmaz. Önbellek yalnız o durumda izinli alanları
  döndürür. R1'de tıklama bedeli değişmez, göz atma yoktur.

### 2.3 Metin ve bağlantı eşleme kuralları (P2 dizini için)

P2'deki dizin mevcut çıkarıcıyla (`src/data/wikitext.py`) uyumlu olmalı. Önerilen kurallar:

1. **Giriş sınırı:** ilk bölüm başlığından önceki vikimetin (`lead_section`). Giriş boşsa ilk bölüm kullanılır
   (`intro_text` ile aynı).
2. **Bağlantı hedefi:** `[[Hedef|etiket]]` içindeki hedef. Baştaki `:` ve boşluklar atılır, ilk harf büyütülür,
   alt çizgiler boşluğa çevrilir, `#çapa` kısmı atılır ve bağlantı maddenin kendisine bağlanır. Hedef, graf
   kurulurken kullanılan sayfa ve yönlendirme tablolarıyla (en fazla 5 yönlendirme adımı) sayfa kimliğine
   çözülür. Yalnız 29.178 oyun maddesine çözülenler sayılır.
3. **Görünen etiket:** son `|` sonrasındaki metin. Etiket yoksa hedef başlığı.
4. **Kapsam dışı:** HTML yorumları, `<ref>` dipnotları, dosya, kategori ve diller arası bağlantılar. Bunlar
   kullanıcıya görünen bağlam sayılmaz.
5. **Şablonlar:** `{{…}}` içindeki bağlantılar düz metinde görünmez. Ham metinde bağlantı olarak geçiyorsa
   "şablon içi" diye ayrı kodlanır. Graf bağlantısı `pagelinks` tablosundan geldiği için, şablonun genişletilmesiyle
   oluşan bağlantılar (örneğin gezinti kutuları) ham vikimetinde hiç geçmeyebilir. **Ham metinde bulunmayan bir
   graf bağlantısı şablon bağlantısı sayılmaz.** Bunlar "kaynağı çözülemedi" olarak ayrılır.
6. **Tablolar ve bilgi kutuları:** tablo (`{| … |}`) ve bilgi kutusu içindeki bağlantılar görünür bağlam
   kategorisinden ayrı tutulur.
7. **Tekrar:** aynı hedefe birden fazla bağlantı tek aday sayılır. İlk göreli konum (sayfa metnindeki ilk geçişin
   konumu / metin uzunluğu), ilk geçişin bölümü ve geçiş sayısı saklanır. Anlamsal puanlarda en yüksek benzerlik
   alınır.
8. **Eksik bağlam:** bağlamı bulunamayan graf bağlantısı adaylardan silinmez. Eksiklik ayrı bir gösterge olarak
   kodlanır.
9. **t → v göstergesi (R1):** hedefin giriş bölümünde, şablon dışında, kural 2 ile adaya çözülen en az bir bağlantı
   varsa 1. Giriş içindeki bilgi kutusu ve diğer şablon içi bağlantılar göstergeye **girmez**, ayrı bir sayı olarak raporlanır
   (10. bölüm, madde 4; onaylandı).

Dizin, görev, hedef etiketi, gerçek uzaklık veya ters bağlantı listesi içermez. Döküm kimliği:
`trwiki-20261001-pages-articles.xml.bz2`, SHA-1 `ddad2845…` (Wikimedia listesiyle aynı), SHA-256 `0c77ec62…`.

## 3. Hedef ayrımı ve veri kullanımı

| Küme | Kaynak | Kullanım |
|---|---|---|
| Eğitim örneklemi (önerilen) | Faz 4 eğitim bölümündeki hedefler | H7, H8, N4+, B, B′, C ve isteğe bağlı DAgger/CMA-ES öğrenmesi |
| Eğitim iç doğrulaması | Eğitim örnekleminin ayrılmış hedefleri | Eşikler, model seçimi, gömme kararı |
| Durdurma kümesi | Eğitim örnekleminin ayrılmış hedefleri | LightGBM erken durdurma |
| Seçim kümesi | `sets_v1/selection.npz`, 800 hedef × 4 katman | Yalnız ölçüm. `load_development_set("selection")` ile açılır |
| Teyit, nihai test, arşiv, 5. aşama kapalı dosyaları | — | **Açılmaz, taranmaz, karması hesaplanmaz** |

- Seçim oyunlarından etiket öğrenilmez, eşik ayarlanmaz, özellik seçilmez.
- Aynı hedefin bütün görevleri, adımları ve PPO tohumları aynı bölümde kalır.
- Seçim kümesi daha önce incelendiği için bütün seçim sonuçları keşifseldir. Bağımsız üstünlük iddiası kurulmaz.

## 4. Örneklem ve tohumlar

**Eğitim örneklemi.** 800 eğitim hedefi × 4 katman (d₀ = 2, 3, 4, 5+) = 3.200 görev. Hedef kaynağı **B seçeneği olarak onaylandı** (10. bölüm, madde 2):

- **A seçeneği (plan):** PPO eğitim havuzundaki 5.000 hedeften 800'ü. Havuzdaki katmanlı başlangıçlar hazır.
  Ancak PPO bu görevleri eğitimde gördü. C ağacının taklit ettiği davranış ve B'nin durum dağılımı görülmemiş
  görevlerdekinden farklı olabilir.
- **B seçeneği:** Faz 4 eğitim bölümünde olup PPO havuzunda, N4'ün eğitim çiftlerinde ve kalibrasyon kümesinde
  bulunmayan hedeflerden 800'ü. Bu tür yaklaşık 12.500 hedef var (eğitim bölümü 20.425; PPO havuzu 5.000; N4
  eğitim çiftlerinin hedefleri 3.633, PPO havuzuyla kesişim 887). Başlangıçlar aynı katmanlı çekim koduyla
  çekilir.

**Önerim B seçeneği.** Hem PPO'nun hem N4'ün görmediği hedefler seçim kümesine daha çok benzer.

**Bölme.** Hedefler sabit tohumla karıştırılır: %70 eğitim (560 hedef), %10 durdurma (80), %20 iç doğrulama (160).
Bütün modeller aynı bölmeyi kullanır.

| Kullanım | Tohum |
|---|---|
| Hedef çekimi ve başlangıçlar | `numpy.random.default_rng([20261218, 1])` |
| Eğitim / durdurma / iç doğrulama bölmesi | `default_rng([20261218, 2])` |
| LightGBM (H7, H8, N4+, B, B′) | `seed = 0`, `deterministic = true` |
| C ağaçları | Her PPO tohumu için `random_state = 0` |
| Bootstrap | Tekrar 2.000, tohum 0 (v1 ile aynı) |
| PPO oyunları | Deterministik çıkarım; yeni tohum yok |

**Ölçüm örneklemi.** Seçim kümesinin 3.200 görevi. P4'te 16.000 yeni seçim oyunu (B, B′ ve üç C).

## 5. Aday kuralları

| Havuz | Tanım | Rejim |
|---|---|---|
| H1 | N4 ilk 10 | R0 |
| H2 / H3 | N4 ilk 20 / ilk 50 (ayrı bütçe) | R0 |
| H4 | Tüm geçerli bağlantılardan Bilge (aday başlığı – hedef girişi) ilk 10 | R0 |
| H5 | N4 ve Bilge sıralarından sırayla, henüz alınmamış en üst aday; 10 benzersiz | R0 |
| H6 | N4, Bilge ve A_lambdarank (TF-IDF) sıralarından sırayla; 10 benzersiz | R0 |
| H7 | Tüm geçerli adaylarda P(v → t) puanına göre ilk 10 | R1 |
| H8 | H7 + bağlam sinyalleriyle ilk 10 | R1 |
| N4+ | Koşul sağlanırsa genişletilmiş LambdaRank ilk 10 | R1 |

- Ziyaret edilen sayfalar sıralamadan önce elenir. Hedef bağlantısı görünürse filtrelemeden önce otomatik
  tıklanır.
- **Eşitlik:** her kaynakta kararlı sıralama (`argsort(-puan, kind="stable")`), eşit puanlar bağlantı listesindeki
  sırayı korur. Dönüşümlü havuzlarda sıra N4 → Bilge → TF-IDF.
- **Kısa listeler:** en fazla 10 geçerli bağlantılı sayfalar ayrı raporlanır.
- **İki öneri (P4 ve N4+ geçişi):** a0 = sıralayıcının birincisi, a1 = aynı sıralayıcının ilk 10'u içinde Bilge
  birincisi (eşitlikte sıralama). Anlaşmada otomatik ilerlenir.
- H7, gerçek kalan uzaklık bilinmeden her adımda uygulanır. "Yalnız iki tık kala" açılan bir H7 kurulmaz.

## 6. Eğitim iç doğrulaması ve modeller

- **H7:** LightGBM ikili sınıflandırıcı, etiket `1[d(v, t) = 1]`, girdiler N4'ün 10 özelliği + t → v göstergesi.
  Göstergesiz sürüm de aynı koşullarla eğitilir, fark raporlanır. Sınıf ağırlığı yok. Her görevin toplam ağırlığı
  eşit, görev içinde her durum eşit, durum içinde her aday eşit ağırlıklı.
- **H8:** H7 + ilk göreli konum, bölüm türü, geçiş sayısı, bağlam bulunurluğu ve eksiklik göstergesi. Gömme
  sürümleri (Bilge ve MiniLM) yalnız 15'teki fayda eşiğini geçerse.
- **N4+:** N4'ün eğitim düzeni (Faz 4 eğitim çiftleri, en fazla 100 aday/durum, durdurma çiftleri, LambdaRank
  ayarları) korunarak eklenen R1 özellikleriyle. Eğitim örneği veya kod değişirse aynı yeni düzende özelliksiz bir
  N4 kontrolü de eğitilir.
- **B / B′ / C:** planın P4.1 bölümündeki etiketler. B ve B′ için LightGBM, eşik 0,5, eşitlikte a0. C için azami
  derinliği 3 olan karar ağacı, her PPO tohumu için ayrı.
- **Hiperparametre arama yok.** Ayarlar 13/14/19 oturumlarının başında kayda geçer, iç doğrulama sonuçlarına göre
  değiştirilmez. Erken durdurma yalnız durdurma hedeflerinde.
- **İç doğrulama ölçütleri:** ilk doğru adayın ortalama ters sırası (doğru aday yoksa 0), ilk 2 ve ilk 10 kapsamı,
  kalan uzaklık 2, 3 ve 4+ katmanları. Aralıklar hedef bazlı bootstrap ile.

## 7. Karar eşikleri (**18 Aralık 2026'da onaylandı**)

| Eşik | Aşama | Önerilen kural |
|---|---|---|
| **N4+ kurulum eşiği** | 17 | İç doğrulamada, kalan uzaklık 2 ve 3 olan durumlarda (iki katman eşit ağırlıklı) H7 veya H8'in ilk 10 kapsamı N4'e göre **en az +2 yüzde puan** ve hedef bazlı %95 aralığın alt sınırı **> 0**. Sağlanmazsa N4+ kurulmaz. |
| **Gömme fayda eşiği** | 15 | İç doğrulamada, kalan uzaklık 2 olan durumlarda ilk doğru adayın ortalama ters sırası gömmesiz H8'e göre **en az +0,02** ve hedef bazlı %95 aralığın alt sınırı **> 0**; ilk 10 kapsamındaki değişimin alt sınırı **−1 yüzde puanın altına düşmez**. Bilge ve MiniLM için ayrı ayrı. İkisi de geçer ve fark Bilge'nin aralığı içinde kalırsa MiniLM. |
| **N4+ geçiş eşiği** | 18A | Seçim kümesinde iki öneriyle tam optimum rota erişilebilirliğinde N4+ − N4 **≥ +2 yüzde puan** (3.200 görevde net en az 64 görev) ve hedef bazlı eşleştirilmiş %95 aralığın alt sınırı **> 0**. Referans N4 değeri 1.228 / 3.200 (%38,38). Geliştirme kararıdır, bağımsız üstünlük testi değildir. |
| İkincil ölçüm (karar kuralı değil) | 18A | Açgözlü N4+ ile açgözlü N4'ün seçim oyunlarında SPL, başarı, Optimal@0 ve Optimal@1 farkı. Erişilebilirlikle aynı yönde olup olmadığı raporlanır. |

Eşiklerin bağlamı için hesaplanmış değerler: N4 ilk 10'u ile tam rota 2.137 / 3.200 (%66,78). Seçimde iki tık kala
ilk hata oranı %58,42 (3.528 / 6.039 adım). +2 yüzde puan seçimde hedef başına ortalama 0,08 ek görev demektir.

## 8. Karşılaştırmalar

- **P3 havuz seçimi:** önce tam optimum rota erişilebilirliği, eşitlikte kalan uzaklık 2 ve 3'te eşit ağırlıklı
  kapsama, sonra düşük işlem süresi. R0 ve R1 ayrı tablolarda. H1 dahil bütün havuzlar gösterilir. H7 veya H8 öne
  çıkarsa kendi adıyla raporlanır.
- **P4 dört ajan:** öncelik D − B; ardından aynı tohumla D − C, D − A, B − A, C − A, B′ − B. Oyun başına ölçütler
  önce hesaplanır, çok sürümlü ajanlarda görev içinde ortalanır. Dört katman eşit ağırlıklı. Hedef ve dört görevi
  birlikte yeniden örneklenir. Aralıklar betimseldir.
- **P5 ölçütleri:** SPL (birincil), başarı, Optimal@0, Optimal@1, kazanılanlarda medyan ve p90 ek tık, ortak
  kazanılanlarda eşleştirilmiş tık farkı, ağır sapma (kayıp veya 10'dan fazla ek tık), tanı ve uygulama maliyeti.
- **Etkileşim tasarımı (yalnız P5'te yazılır):** G(R) = SPL(PPO, R) − SPL(B, R), I = G(N4+) − G(N4).

## 9. Sonuçlar ne zaman görülebilir?

| Aşama | Görülebilen | Bu sırada sabit kalan |
|---|---|---|
| 09 (P1) | Yalnız v1 kayıtları | Bu belge |
| 10 | Dizin kapsamı (oyun yok) | Eşleme kuralları (2.3) |
| 11 | Seçim kayıplarının tanısı (keşifsel) | H7, H8 ve N4+ tarifleri bu sonuçlara göre değiştirilmez |
| 12 | Seçim kümesinde R0 havuzları | Havuz tanımları (5. bölüm) |
| 13–14 | Yalnız eğitim ve iç doğrulama | Örneklem, bölme, tohumlar, model ayarları |
| 15–17 | İç doğrulamada gömme ve N4+ kurulumu | Onaylanan iki eşik |
| 18A | Seçim kümesinde R1 havuzları ve N4+ | Tek H7, tek H8, varsa tek N4+ sürümü (17'de dondurulur) |
| 18B | R2 tanısı | Temsil, puan ve eşitlik kuralı önceden kaydedilir |
| 19 | Seçicilerin iç doğrulaması | Gözlem alanları ve etiketler |
| 20A–20D | Seçim oyunları | Seçiciler 19'da dondurulur |
| 21 | Bütün raporlar | Yeni PPO, teyit ve nihai test yok |

## 10. Kararlar (18 Aralık 2026)

Kullanıcı 1–5 ve 7. maddelerde önerileri kabul etti. Madde 6 açık kaldı.

1. **Ad:** yeni protokol "ikinci nesil protokol" diye anılır.
2. **Eğitim örneklemi:** B seçeneği (PPO havuzunda, N4 eğitim çiftlerinde ve kalibrasyon kümesinde olmayan eğitim
   hedefleri).
3. **Eşikler:** 7. bölümdeki üç eşik önerildiği gibi.
4. **t → v göstergesi:** hedef girişindeki bilgi kutusu ve diğer şablon içi bağlantılar göstergeye girmez, ayrı bir
   sayı olarak raporlanır.
5. **Bölme ve bootstrap:** %70 eğitim / %10 durdurma / %20 iç doğrulama; 2.000 bootstrap tekrarı.
6. **Bitiş tarihi:** açık. `00-OKU.md`'de boş. 20A'ya yetişilmezse 20C ve 20D atlanır.
7. **GPU bütçesi:** 15'teki küçük Bilge örneklemi bir saatin altında kalmalı. 16 (tam gömme) ayrıca onay ister.

## Değişiklik kaydı

| Tarih | Değişiklik |
|---|---|
| 18 Aralık 2026 | İlk taslak (oturum 09). |
| 18 Aralık 2026 | Kullanıcı önerileri kabul etti: ad "ikinci nesil protokol", eğitim örneklemi B seçeneği, üç eşik önerildiği gibi, t → v göstergesine şablon içi bağlantılar girmez, bölme %70/%10/%20 ve 2.000 bootstrap tekrarı, GPU kuralı. Bitiş tarihi açık. Kayıt oturum 10'un başında yapıldı. |
