# Aşama 2 kapısı: Wikispeedia prototipi

Geliştirme Planı (Bilgi Maliyetli) 2. aşama kapısı:

> Başlık ve giriş açgözlü ajanlarının farkı ölçülmüş (ilk göz atma değeri sinyali); açgözlü ajan
> West ve Leskovec'in sonucuyla karşılaştırılmış; değerlendirme aynı tohumla aynı sonucu veriyor.

| Kapı koşulu | Durum | Kanıt |
|---|---|---|
| Başlık ve giriş açgözlü ajanlarının farkı ölçülmüş | Sağlandı | 3. bölüm |
| Açgözlü ajan West ve Leskovec'in sonucuyla karşılaştırılmış | Sağlandı | 5. bölüm, `test_game.py` |
| Değerlendirme aynı tohumla aynı sonucu veriyor | Sağlandı | 6. bölüm, `test_pairs_and_evaluate.py` |

Aşamanın çıktısı plandaki gibi bir grafı, ajan listesini ve c değerlerini alıp sonuç tablosu üreten
`wikirace eval` komutudur. Ölçümler 30 Ekim 2026'da 4. aşamada onaylanan göz atma maliyetleriyle
(c = 0,005 / 0,01 / 0,02 / 0,03) yeniden alındı. Başarı, tıklama ve göz atma sonuçları 23 Ekim'deki
ölçümle birebir aynı çıktı.

## 1. Kurulumun doğrulanması

Graf (NumPy dizileriyle CSR), ters grafta BFS ve güçlü bağlı bileşen (Kosaraju) sıfırdan yazıldı
(`src/graph.py`).

| | Bu proje | West ve Leskovec (2012) |
|---|---|---|
| Madde / link | 4.604 / 119.882 (110 kendine link grafa alınmaz) | 4.604 / ≈ 120 bin |
| En büyük güçlü bağlı bileşen | 4.051 | 4.051 |
| Bileşen içinde en kısa yol: ortalama / medyan / en uzun | 3,18 / 3 / 9 | 3,18 / 3 / 9 |
| BFS ile veri setinin mesafe matrisi | 4.604 × 4.604 hücrenin tamamı aynı | — |

En kısa yol istatistikleri bileşen içindeki 16.406.550 çift üzerinden hesaplandı.

## 2. Bilgi maliyetli oyun ve karşılaştırma ajanları

Oyun öneri belgesindeki tanımla kuruldu (`src/game.py`):

- Ajan hedefi ve bulunduğu sayfanın giriş metnini bilir; aday linklerin başlık bilgisini bedavaya görür.
- Her adımda başlık puanı en yüksek 10 ziyaret edilmemiş link aday olur.
- Bir adaya göz atmak (maliyet c) adayın giriş metni bilgisini açar; tıklamanın maliyeti 1'dir.
  Toplam maliyet = tıklama + c × göz atma.
- Geri dönüş eylemi yoktur. Çıkmazda ya da 100 tıklamada oyun başarısız biter.

**Metin temsilleri** (`src/data/wikispeedia.py`, `src/tfidf.py`):

- **Başlık:** madde adı ("Wolfgang Amadeus Mozart").
- **Giriş:** düz metindeki ilk bölüm başlığından önceki düzyazı paragrafları. Bilgi kutusu, resim altları
  ve tablolar atlanır. 4.604 maddenin hepsinde boş olmayan giriş var (medyan 175 sözcük).
- **TF-IDF** (sıfırdan): ağırlık (1 + log tf) · log(N/df), birim uzunluğa normalleştirme ve ters indeks.
  Sözlük ve IDF giriş metinlerinden öğrenilir; başlıklar aynı modelle aynı uzaya taşınır.
- **Puanlar:** başlık puanı adayın başlığının, giriş puanı adayın girişinin hedefin girişine kosinüs
  benzerliğidir. 4. aşamada bu puanların yerini başlık ve giriş mesafe modelleri aldı.

**Ajanlar** (`src/agents.py`):

| Ajan | Davranış |
|---|---|
| random | 10 aday arasından rastgele birine tıklar |
| title-greedy (hiç göz atmayan) | Başlık puanı en yüksek adaya tıklar |
| intro-greedy (hep göz atan) | 10 adayın hepsine göz atar, giriş puanı en yüksek adaya tıklar |
| bfs | Grafın tamamını bilir; tıklama için alt sınırdır, aday sınırına tabi değildir |

## 3. İlk göz atma değeri sinyali

En büyük güçlü bağlı bileşenden 10.000 rastgele çift, tohum 0. Tıklama, göz atma, maliyet ve ek yük
her ajanın kazandığı oyunlar üzerinden ortalanmıştır.

| Ajan | Başarı | Tıklama | Göz atma | c = 0,005 | c = 0,01 | c = 0,02 | c = 0,03 | Ort. ek yük | Medyan ek yük |
|---|---|---|---|---|---|---|---|---|---|
| random | %56,5 | 29,54 | 0 | 29,54 | 29,54 | 29,54 | 29,54 | 10,28 | 7,33 |
| title-greedy | %78,3 | 15,11 | 0 | 15,11 | 15,11 | 15,11 | 15,11 | 4,88 | 2,25 |
| intro-greedy | %89,2 | 12,57 | 113,12 | **13,14** | **13,70** | **14,84** | **15,97** | 3,92 | 2,00 |
| bfs | %100 | 3,17 | 0 | 3,17 | 3,17 | 3,17 | 3,17 | 1,00 | 1,00 |

Başarı oranları farklı olduğu için ajanlar ayrıca **cezalı maliyetle** de karşılaştırıldı: bütün
oyunlar sayılır ve kazanılamayan oyun 100 tıklama sayılır (4. aşamada eşik kuralı bu ölçütle ayarlandı).

| Ajan | c = 0,005 | c = 0,01 | c = 0,02 | c = 0,03 |
|---|---|---|---|---|
| random | 60,21 | 60,21 | 60,21 | 60,21 |
| title-greedy | 33,54 | 33,54 | 33,54 | 33,54 |
| intro-greedy | **23,05** | **24,05** | **26,06** | **28,07** |
| bfs | 3,17 | 3,17 | 3,17 | 3,17 |

Ajanlar farklı oyunları kazandığı için iki açgözlü ajan aynı çiftlerde eşleştirilmiş olarak da
karşılaştırıldı:

- **Başarı:** giriş açgözlüsünün kazanıp başlık açgözlüsünün kaybettiği 1.190 oyun var; tersi 102.
- **Tıklama** (ikisinin de kazandığı 7.727 oyun): başlık 14,77, giriş 9,89. Fark 4,88 ± 0,42 tıklama
  (%95 güven aralığı); giriş bilgisi tıklamayı üçte bir azaltıyor.
- **Bedel:** bu oyunlarda oyun başına ortalama 86,9 göz atma. Her şeye göz atmanın kendini amorti ettiği
  maliyet c\* = tıklama farkı / göz atma ≈ 0,056.

| En kısa yol ℓ* | Ortak oyun | Tıklama başlık / giriş | Göz atma | c\* |
|---|---|---|---|---|
| 2 | 1.563 | 8,29 / 5,06 | 40,0 | 0,081 |
| 3 | 4.518 | 14,30 / 9,68 | 85,0 | 0,054 |
| 4 | 1.429 | 22,43 / 15,19 | 138,0 | 0,052 |
| 5 | 136 | 29,96 / 20,25 | 184,9 | 0,052 |

**Yorum.**

- Giriş metni başlıktan anlamlı ölçüde fazla bilgi taşıyor: başarı %78'den %89'a çıkıyor, ortak
  oyunlarda tıklama üçte bir azalıyor.
- Wikispeedia'da c\* ≈ 0,056 olduğu için onaylı c aralığının (0,005–0,03) tamamında her şeye göz atmak
  hiç göz atmamaktan ucuz; cezalı maliyette de fark büyük. Takas bu grafta henüz görünmüyor.
- Takas Türkçe grafta ortaya çıkıyor. Orada c\* 0,013–0,027'ye iniyor (3. aşama). Aday derecesi gibi
  bedava bilgiyi de kullanan başlık mesafe modeliyle, hep göz atmanın kendini amorti ettiği sınır
  cezalı maliyette c ≈ 0,016 (4. aşama). Planın ilk c değerleri (0,05 / 0,2 / 0,5) bu bulgular üzerine
  değiştirildi.

Planın ilk c değerleriyle intro-greedy'nin maliyeti 18,23 / 35,20 / 69,13 idi. Bu değerler
`--cost 0.05,0.2,0.5` ile yeniden üretilebilir.

## 4. İnsanlarla tıklama karşılaştırması

İnsanların en az dört kez tamamladığı 1.949 görev. İnsanlar sayfanın tamamını gördüğü ve geri
dönebildiği için yalnızca tıklama karşılaştırılır (AS4).

| | Başarı | Ort. tıklama | Ort. ek yük | Medyan ek yük |
|---|---|---|---|---|
| İnsanlar | %100 (tamamlanmış yollar) | 5,63 | 1,97 | 1,83 |
| title-greedy | %90,2 | 13,94 | 4,79 | 2,00 |
| intro-greedy | %97,6 | 9,85 | 3,29 | 2,00 |
| bfs | %100 | 2,89 | 1,00 | 1,00 |

Medyan ek yükte ajanlar insanlara yakın (2,00 ile 1,83). Ortalamayı, geri dönüş olmadığı için yolunu
kaybedip uzun dolaşan oyunlar yükseltiyor.

## 5. West ve Leskovec ile karşılaştırma

Makaledeki benzerlik tabanlı ajan (SBN) madde metninin tamamının TF-IDF kosinüsünü kullanır ve göz atma
maliyeti yoktur. Bu yüzden karşılaştırma ayrı bir protokolle yapıldı (`--rules west-leskovec`,
`src/westleskovec.py`): makalenin Algoritma 1'i harfiyen, aynı iki test setiyle.

- **İnsan test seti:** en az dört kez tamamlanmış görevler. İnsan performansı görev başına medyan
  uzunluktur; oyunu bırakma yoktur.
- **Rastgele test seti:** en büyük güçlü bağlı bileşenden 100.000 çift. Her adımda ρ = 0,005 olasılıkla
  oyun bırakılır.

| | Bu proje (Algoritma 1) | Makale |
|---|---|---|
| İnsan test seti, görev sayısı | 1.949 | 1.200 |
| İnsanlar: ortalama ek yük / uzun yol | 1,97 / %30,9 | ≈ 2 / %29 |
| SBN: ortalama ek yük / uzun yol | 1,89 / %14,4 | ≈ 1,8 / ≈ %16 |
| Rastgele test seti: SBN ortalama ek yük / uzun yol | 2,90 / %22,9 | ≈ 2,7 / ≈ %25 |

Uzun yol, en kısa yolun iki katından uzun yoldur. Makaledeki SBN değerleri 1. şekildeki çubuklardan
okunmuştur ve yaklaşıktır (≈ ±0,1 ve ±2 puan). Rastgele test setinde oyunların %8,2'si bırakıldı.

**Farkların açıklaması.**

- *Adım sayımı.* Algoritma 1 bir yığın kullanır. Daha önce ziyaret edilmiş komşular da yığına konur ve
  yığından çıktıklarında adım sayılır; çıkmazdan geri tıklama ise ayrıca sayılmaz. Bu sayım harfiyen
  uygulanmadan önce SBN'nin ek yükü insan setinde 1,62, rastgele sette 2,50 çıkıyordu. Harfiyen
  uygulamayla sonuçlar makaledeki aralığa oturdu. Sayım kuralları `test_game.py`'deki üç testle
  korunur (8. bölüm).
- *İnsan test setinin büyüklüğü.* Makale 2012'de 30 binden fazla yolla çalıştı. Bugünkü veri seti
  51.318 tamamlanmış yol içerdiği için en az dört kez oynanmış görev sayısı 1.949'dur. İnsan ölçütlerinin
  makaleyle neredeyse aynı çıkması iki setin karşılaştırılabilir olduğunu gösterir.
- *TF-IDF ayrıntıları.* Makale yalnızca "standart TF-IDF kosinüsü" der. Bu projede ağırlık
  (1 + log tf) · log(N/df); kök bulma ve durak sözcük listesi yok. Kalan küçük farklar bu
  belirtilmemiş ayrıntılardan ve şekilden okuma hassasiyetinden kaynaklanabilir.

Makalenin doğrusal SARSA ajanının yeniden üretimi RL öğrenme basamaklarındadır ve henüz yapılmadı.

## 6. Tekrarlanabilirlik

Her oyunun rastgele üreteci (tohum, oyun no) çiftinden türetilir; sonuçlar oyun sırasından bağımsızdır.
Aynı tohumla iki çalıştırmada sonuç tablosu ve oyun bazında CSV (2.000 çift × 4 ajan = 8.000 satır)
bayt bayt aynıdır, farklı tohum farklı sonuç verir. 30 Ekim'deki yeniden ölçüm de 23 Ekim'deki başarı,
tıklama ve göz atma değerlerini birebir verdi.

## 7. Oyun tanımı kararları (danışman onaylı, 23 Ekim 2026)

Öneri belgesinin açık bıraktığı ayrıntılarda verilen kararlar, 1. aşamadaki oyun tanımı onayıyla
birlikte danışman tarafından onaylandı:

1. **Hedefin linki sayfadaysa ona tıklanır.** Hedefin başlığı bedava bilgi olduğu için bu kural ajanın
   öğrenmesine bırakılmadı; makaledeki Algoritma 1 de aynı kuralı uygular.
2. **Başlık puanı, adayın başlığının hedefin *girişine* benzerliğidir.** Ajan hedefin giriş metnini
   bildiği için hedef taraf giriş metniyle temsil edildi. Başlıkla başlığı karşılaştırmak çoğu çiftte
   ortak sözcük bulamaz.
3. **Aday seçici 2. ve 3. aşamada başlık TF-IDF benzerliğidir;** 4. aşamadan itibaren başlık mesafe
   modelidir.
4. **Rastgele ajan 10 aday arasından seçer** (oyunun eylem uzayındaki rastgele politika). BFS ise aday
   sınırına tabi değildir, yalnızca tıklama alt sınırıdır.
5. **Çıkmazda oyun başarısız biter;** geri dönüş eylemi esnetme hedefidir.
6. **Maliyet ve ek yük kazanılan oyunlar üzerinden ortalanır;** ajanlar ortak kazanılan oyunlarda
   eşleştirilmiş olarak da karşılaştırılır. 4. aşamada buna cezalı maliyet eklendi.

## 8. Testler

```bash
pytest tests/test_graph.py tests/test_graph_wikispeedia.py tests/test_tfidf.py tests/test_game.py \
       tests/test_pairs_and_evaluate.py tests/test_wikispeedia_data.py
```

**`tests/test_graph.py`**, 7 test (parametrelerle 19). Rastgele graflarda networkx ile karşılaştırma.

| Test | Doğruladığı |
|---|---|
| `test_from_edges_drops_duplicates_and_self_loops` | Tekrarlanan kenarlar ve kendine kenarlar atılıyor; komşular sıralı. |
| `test_from_edges_rejects_unknown_nodes` | Graf dışı düğüme giden kenar hata veriyor. |
| `test_reversed_flips_every_edge` | Ters graf her kenarı çeviriyor; iki kez ters çevirmek aynı grafı veriyor. |
| `test_bfs_matches_networkx` (5 graf) | Bir kaynaktan bütün düğümlere BFS uzaklıkları networkx ile aynı. |
| `test_distances_to_target_match_networkx` (5 graf) | Ters grafta BFS ile hedefe uzaklıklar networkx ile aynı. |
| `test_shortest_path_is_valid_and_shortest` | Bulunan yol gerçek kenarlardan oluşuyor ve uzunluğu en kısa yol uzaklığına eşit. |
| `test_strongly_connected_components_match_networkx` (5 graf) | Kosaraju bileşenleri ve en büyük bileşen networkx ile aynı. |

**`tests/test_graph_wikispeedia.py`**, 5 test. Gerçek Wikispeedia verisiyle; veri yoksa atlanır.

| Test | Doğruladığı |
|---|---|
| `test_edge_count` | Graf 119.882 − 110 = 119.772 kenar içeriyor (kendine linkler atılmış). |
| `test_distances_to_matches_matrix_sample` | Rastgele 50 hedefe uzaklıklar veri setinin mesafe matrisiyle aynı. |
| `test_bfs_matches_matrix_all_sources` (yavaş) | 4.604 kaynağın hepsinde BFS, mesafe matrisinin tamamıyla aynı. |
| `test_shortest_path_is_valid` | 100 rastgele çiftte yol geçerli ve uzunluğu matristeki uzaklığa eşit. |
| `test_largest_scc_size` | En büyük güçlü bağlı bileşen 4.051 madde (makaleyle aynı). |

**`tests/test_tfidf.py`**, 2. aşamaya ait 7 test (dosyanın geri kalanı 3. aşamadadır).

| Test | Doğruladığı |
|---|---|
| `test_tokenize_lowercases_and_splits` | Metin küçük harfli sözcüklere bölünüyor; alt çizgi ve noktalama ayırıcı. |
| `test_weights_match_hand_computation` | Ağırlıklar ve benzerlikler elle hesaplanan (1 + log tf) · log(N/df) değerleriyle aynı. |
| `test_similarity_properties` | Kendine benzerlik 1, ortak terimsiz benzerlik 0, benzerlik simetrik. |
| `test_terms_in_every_document_are_ignored` | Her belgede geçen terimin ağırlığı sıfır. |
| `test_titles_and_intros_share_one_space` | Başlıklar giriş metinlerinden öğrenilen modelle aynı uzaya taşınıyor; sözlükte olmayan başlık sözcüğü benzerlik üretmiyor. |
| `test_unknown_terms_are_skipped` | Sözlükte olmayan terimler vektöre girmiyor. |
| `test_similarities_match_brute_force_cosine` | Ters indeksle hesaplanan benzerlikler yoğun matrisle hesaplanan kosinüsle aynı. |

**`tests/test_game.py`**, 11 test. Oyun kuralları ve West–Leskovec protokolü, elle kurulan küçük
graflarda.

| Test | Doğruladığı |
|---|---|
| `test_title_greedy_never_peeks_and_dies_in_dead_end` | Hiç göz atmayan ajan yanıltıcı başlığa uyup çıkmaza giriyor; geri dönüş olmadığı için oyun bitiyor. |
| `test_intro_greedy_peeks_every_candidate` | Hep göz atan ajan doğru yolu buluyor; göz atma sayısı ve toplam maliyet doğru hesaplanıyor. |
| `test_target_link_is_clicked_without_peeking` | Hedefin linki sayfadaysa göz atmadan ona tıklanıyor (karar 1). |
| `test_candidates_are_limited_to_best_titles` | Yalnızca başlık puanı en yüksek adaylar görülüyor; aynı adaya ikinci kez göz atmak sayılmıyor. |
| `test_visited_pages_are_not_candidates` | Ziyaret edilmiş sayfa yeniden aday olmuyor (döngü önleme). |
| `test_click_limit` | Tıklama sınırında oyun başarısız bitiyor. |
| `test_random_agent_stays_within_candidates` | Rastgele ajan aday listesinin dışına çıkmıyor (karar 4). |
| `test_bfs_agent_ignores_candidate_limit` | BFS aday sınırına tabi değil ve hiç göz atmıyor. |
| `test_algorithm1_does_not_count_the_back_click` | Algoritma 1: çıkmazdan sonra yığından bir sonraki aday çıkıyor, geri tıklama ayrıca sayılmıyor. |
| `test_algorithm1_counts_popping_a_visited_node` | Algoritma 1: daha önce ziyaret edilmiş sayfanın yığından çıkması bir adım sayılıyor. |
| `test_algorithm1_give_up` | ρ olasılığıyla oyun bırakılıyor. |

**`tests/test_pairs_and_evaluate.py`**, 8 test. Test çiftleri ve değerlendirme aracı.

| Test | Doğruladığı |
|---|---|
| `test_random_pairs_are_solvable_and_reproducible` | Çiftler en büyük güçlü bağlı bileşenden, kaydedilen uzaklık doğru, aynı tohum aynı çiftleri veriyor. |
| `test_stratified_pairs_fill_each_level` | Katmanlı test setinde her en kısa yol uzunluğundan eşit sayıda çift var. |
| `test_summarize_definitions` | Başarı, ortalama tıklama, göz atma, maliyet, ek yük ve uzun yol oranı tanımlara göre hesaplanıyor; bırakılan oyun paydaya girmiyor. |
| `test_bfs_agent_is_optimal` | BFS her oyunu en kısa yol uzunluğunda bitiriyor. |
| `test_evaluation_is_reproducible_with_same_seed` | Aynı tohum aynı oyunları, farklı tohum farklı oyunları veriyor. |
| `test_peeking_helps_on_homophilous_graph` | Girişlerin komşuluk bilgisi taşıdığı sentetik grafta hep göz atan ajan daha çok kazanıyor. |
| `test_human_missions_count_back_clicks_and_filter_rare_missions` | İnsan yollarında geri tıklama tıklama sayılıyor, görevin medyanı alınıyor, az oynanmış görevler eleniyor. |
| `test_paired_comparison_and_break_even_cost` | Eşleştirilmiş karşılaştırma ve c\* = tıklama farkı / göz atma doğru hesaplanıyor. |

**`tests/test_wikispeedia_data.py`**, 2. aşamaya ait 3 test (parametrelerle 6). Gerçek veriyle; veri
yoksa atlanır.

| Test | Doğruladığı |
|---|---|
| `test_every_article_has_an_intro` | 4.604 maddenin hepsinde boş olmayan giriş çıkarılıyor. |
| `test_intro_extraction` (4 madde) | Tide, Zebra, David Attenborough ve Carboniferous maddelerinde giriş doğru başlıyor; resim altları, bilgi kutusu satırları ve paragrafa yapışık tablolar girişe girmiyor. |
| `test_intro_stops_at_first_section` | Giriş ilk bölüm başlığında bitiyor ve girişin ikinci paragrafını içeriyor. |

**`tests/test_cli.py`**, 2. aşamaya ait 2 test (dosyanın üçüncü testi 4. aşamadadır).

| Test | Doğruladığı |
|---|---|
| `test_help_survives_a_legacy_code_page` | Çıktı bir dosyaya ya da başka bir komuta yönlendirildiğinde (Windows'ta cp1254) yardım metni τ ve ρ yüzünden çökmüyor. |
| `test_eval_prints_tables_and_writes_csv` | `wikirace eval` küçük sentetik bir grafta beş ajanı oynatıyor; sonuç, cezalı maliyet ve eşleştirilmiş karşılaştırma tablolarını basıyor ve oyun bazında CSV'yi yazıyor. |

**Testlerin kapsamadıkları:** West–Leskovec karşılaştırmasının sayıları gerçek veriyle çalıştırılarak
alınır, testte değil.

## 9. Yeniden üretmek için

```bash
wikirace eval --pairs 10000 --csv sonuc.csv
wikirace eval --pairs 10000 --cost 0.05,0.2,0.5
wikirace eval --test-set human
wikirace eval --rules west-leskovec --test-set human
wikirace eval --rules west-leskovec --pairs 100000 --give-up 0.005
```

İkinci komut planın ilk c değerleriyle maliyetleri verir. Varsayılan c değerleri onaylı aralıktır
(0,005 / 0,01 / 0,02 / 0,03).
