# Belgeler

Bilgi maliyetli Wikirace Ajanı'nın aşama belgeleri. Her aşama, Geliştirme Planı'ndaki (Bilgi
Maliyetli, 21 Ekim 2026; 24 Ekim güncellemesi ve 4 Kasım birleşik sürümü) bir kapıyla biter. Her belge kapı koşullarını, yapılanları,
ölçülen sonuçları, o aşamayı doğrulayan testleri ve sonuçları yeniden üretmek için gereken komutları
içerir.

| Belge | İçerik |
|---|---|
| [asama1-kapi.md](asama1-kapi.md) | Hazırlık: Wikispeedia ve Türkçe Vikipedi verisi, döküm ayrıştırıcı, fizibilite denemesi |
| [asama2-kapi.md](asama2-kapi.md) | Wikispeedia prototipi: graf, TF-IDF, oyun, değerlendirme aracı, ilk göz atma değeri sinyali, West–Leskovec karşılaştırması |
| [asama3-kapi.md](asama3-kapi.md) | Türkçe veri hattı: görüntülenme verisi, 29.178 maddelik alt graf, giriş metinleri, gömmeler, Türkçe grafta açgözlü ajanlar; ek deneme: Bilge-embedding-1B ve aday seçimi analizi |
| [asama4-kapi.md](asama4-kapi.md) | Mesafe modelleri, sabit kurallı ajanlar ve göz atma değeri karar noktası |
| [asama5-kapi.md](asama5-kapi.md) | Türkçe grafta RL ajanı: taklit + PPO, kapılı ajan, ilk nihai test (kapı sağlanmadı), 3. tur: sayfa düzeyinde göz atma, taklitsiz PPO, 20.000 çiftte nihai test (kapı sağlandı) |
| [ogrenme-basamaklari.md](ogrenme-basamaklari.md) | RL öğrenme basamakları: CartPole, küçük grafta Q-learning, West–Leskovec SARSA, Wikispeedia'da maskeli PPO |
| [RL öncesi dört deney](rl-oncesi-deneyler.md) | Eşleştirilmiş SARSA karşılaştırması, Türkçe gömmeler, göz atmanın öğrenilebilirliği ve canlı maliyet ölçümü |
| [Wikispeedia’da bağlantı sıralaması](wikispeedia-siralama.md) | LambdaRank, MiniLM ve E5 karşılaştırması ile SARSA’nın uzun rotalarının incelenmesi |
| [Wikispeedia’da tekrarsız arama](wikispeedia-tekrarsiz-arama.md) | Aynı görevlerde orijinal SARSA, tekrarsız SARSA ve LambdaRank + MiniLM karşılaştırması |
| [navigasyon-protokolu.md](navigasyon-protokolu.md) | Türkçe grafta yerel navigasyon araştırmasının protokolü (v2, 16 Aralık 2026'da onaylandı); ekinde 5. aşama kayıt denetimi, navigasyon altyapısı ve güç analizi pilotu |
| [navigasyon-tani.md](navigasyon-tani.md) | Navigasyon tanısı (protokol v2, ikinci paket): mevcut ajanların seçim kümesinde nerede tık kaybettiği, karşıolgusal dallanma, G1/G2a/G2b, aday havuzu kâhinleri; üçüncü paket için üç karar önerisi |
| [navigasyon-karar.md](navigasyon-karar.md) | Sıralayıcı değerlendirmesi ve RL kararı (üçüncü paket): dokuz adayın seçim kümesinde karşılaştırılması, N4 referansı (C_lambdarank), 2×2 deney, son yaklaşma analizleri, kâğıt üzerinde RL tasarımı ve KOŞULLU HAZIR kararı |
| [navigasyon-rl-oncesi.md](navigasyon-rl-oncesi.md) | RL öncesi üç çalışma (deney notu): aynı ilk 10 içinde Bilge yeniden sıralaması (a0/a1), eğitim hedeflerinde dondurulan tek eşik kuralı ve rastgele geçiş kontrolü, ödül fonksiyonunun matematiksel denetimi; KOŞULLU HAZIR |
| [navigasyon-rl-son-hazirlik.md](navigasyon-rl-son-hazirlik.md) | RL öncesi son hazırlık: ilk tık sinyalinin kayıtlarla denetimi, yeni özellikler, yalnız ilk tıkta eşik kontrolü, adım adım G1 ortamı ve Gymnasium bağdaştırıcısı, γ düzeltmesi, eğitim taslağı; teknik HAZIR, bilimsel KOŞULLU HAZIR |
| [navigasyon-ppo-pilot.md](navigasyon-ppo-pilot.md) | Navigasyon PPO pilotu (istem 07): üç tohum × 300.000 adım, ara kayıt seçimi, seçim kümesinde PPO-Full/PPO-First ve kontroller; teyit önerisi (onay bekliyor) |
| [navigasyon-ppo-teyit.md](navigasyon-ppo-teyit.md) | Navigasyon PPO teyidi (istem 08): dondurulmuş üç PPO-Full modeli ve N4 teyit kümesinde bir kez; TEYİT GEÇTİ (ΔSPL +0,063, başarı +3,93 yp); nihai test ayrı onay bekliyor |
| [navigasyon-ppo-nihai-test.md](navigasyon-ppo-nihai-test.md) | Navigasyon PPO nihai testi (sets_v2, 12.000 görev, bir kez): NİHAİ TEST GEÇTİ — PPO-Full − N4 ΔSPL +0,060 [+0,054; +0,067], başarı +3,4 yp [+2,6; +4,0]; uzak etki ve eşik farkı Holm ile reddedildi, H reddedilemedi |
| [En kısa yola yaklaşmak](navigasyon-kisa-yol-notlari.md) | Türkçe graf ve PPO veri büyüklükleri, Optimal@0 ve Optimal@1, iki eylemin ilk tıktaki sınırı ve pilot sonrası araştırma önerileri |
| [navigasyon-v1-tani-plani.md](navigasyon-v1-tani-plani.md) | PPO v1 için seçim kümesi tanı planı (17 Aralık 2026): koşullu doğruluk, ilk hata, iç içe aday kümeleri ve davranış kontrollerinin tanımları |
| [navigasyon-v1-rota-tanisi.md](navigasyon-v1-rota-tanisi.md) | PPO v1 rota tanısı (seçim kümesi): iki öneriyle tam optimum rota 1.228 / 3.200, ilk hataların %87,87'si iki veya üç tık kala, koşullu doğruluk ve SPL ayrıştırması |
| [navigasyon-v2-calisma-plani.md](navigasyon-v2-calisma-plani.md) | İkinci nesil P1–P5 çalışma planı (18 Aralık 2026): aday üretimi (H1–H8, N4+), dört ajan karşılaştırması, kaynak ve süre planı |
| [navigasyon-v2-onkayit.md](navigasyon-v2-onkayit.md) | İkinci nesil çalışmanın ön kayıt taslağı: bilgi rejimleri R0–R2, eşleme kuralları, örneklem, tohumlar, onay bekleyen üç eşik |
| [navigasyon-v2-oturumlar/](navigasyon-v2-oturumlar/) | P1–P5 oturum devir raporları (09'dan başlayarak) |

## Aşamaların durumu

| Aşama | Durum | Açık iş |
|---|---|---|
| 1. Hazırlık | Tamamlandı | Literatür taraması (kapı koşulu değil) |
| 2. Wikispeedia prototipi | Tamamlandı | — |
| 3. Türkçe veri hattı | Tamamlandı, elle kontrol bekliyor | 20 örnek maddenin linklerinin canlı sayfayla elle onayı |
| 4. Mesafe modelleri ve sabit kurallı ajanlar | Tamamlandı, karar verildi | — |
| 5. RL ajanı | 3. turun nihai testinde **kapı sağlandı** (asama5-kapi.md, 9. bölüm); ilk turun testinde sağlanmamıştı | Yön kararı: navigasyonun iyileştirilmesi (Bilge) ya da 6. aşama |
| Navigasyon araştırması (protokol v2 / Ek v2.1) | v1 tamamlandı: teyit ve nihai test geçti (17 Aralık 2026); ikinci nesil P1–P5 çalışması başladı (18 Aralık, [ön kayıt taslağı](navigasyon-v2-onkayit.md)) | Ön kayıttaki eşiklerin onayı |
| 6. Uygulama (Oyna, İzle, Canlı) | Başlamadı | — |
| 7. Değerlendirme (AS1–AS5) | Başlamadı | Bilge özellikli ikinci mesafe modeli takımı: eşik kuralı ve RL'nin kazancı iki ortamda yan yana (asama3-kapi.md, 4.1) |

Göz atma maliyetleri 4. aşamadaki danışman onaylı kararla c = 0,005 / 0,01 / 0,02 / 0,03'tür. Plan
belgelerinde hâlâ planın ilk değerleri (0,05 / 0,2 / 0,5) yazıyor; geçerli olan onaylı değerlerdir. Daraltma
gerekirse c taraması tek değere 0,2 yerine 0,01 ile iner.

## Testler

Projede 174 test var. CI iş akışı (`.github/workflows/ci.yml`) bunları ruff denetimiyle birlikte
GitHub'a her gönderimde çalıştırır. Testlerin çoğu küçük, elle kurulmuş ya
da rastgele üretilmiş graflar ve gerçek döküm biçimini taklit eden sahte dosyalarla çalışır; veri
gerektirmez. Gerçek Wikispeedia verisini kullanan 13 test `data` işaretlidir ve veri indirilmemişse
atlanır. BFS'i bütün kaynaklarda doğrulayan test ve komut satırından eğitimi deneyen test `slow` işaretlidir.

| Test dosyası | Aşama | Test | Veri gerekir mi | Kapsadığı |
|---|---|---|---|---|
| `test_trwiki.py` | 1 | 7 | Hayır | SQL döküm ayrıştırıcı, fizibilite hattı, madde metni XML'i |
| `test_wikispeedia_data.py` | 1 ve 2 | 8 | Evet | İnsan yolları, okunur başlıklar, giriş metni çıkarma |
| `test_graph.py` | 2 | 19 | Hayır | Graf, BFS, en kısa yol, güçlü bağlı bileşen (networkx ile karşılaştırma) |
| `test_graph_wikispeedia.py` | 2 | 5 | Evet | BFS'in veri setinin mesafe matrisiyle karşılaştırılması, 4.051'lik bileşen |
| `test_tfidf.py` | 2 ve 3 | 11 | Hayır | TF-IDF ağırlıkları ve benzerlik, Türkçe harf kuralları, gömme puanları |
| `test_game.py` | 2 ve 4 | 14 | Hayır | Bilgi maliyetli oyunun kuralları, West–Leskovec Algoritma 1 sayımı, kâhin ajan |
| `test_pairs_and_evaluate.py` | 2, 4 ve 5 | 11 | Hayır | Test çiftleri (en kısa yol sınırlı çiftler dahil), ölçütler, tekrarlanabilirlik, eşleştirilmiş karşılaştırma ve c\*, eşleştirilmiş cezalı maliyet farkı |
| `test_trwiki_pipeline.py` | 3 | 13 | Hayır | Vikimetin temizleme, bzip2 dosyasının ortasından okuma, alt graf seçimi, gömme modeli ayarları (Bilge) |
| `test_candidate_analysis.py` | 3 (ek deneme) | 6 | Hayır | Eşitliklerin rastgele bozulması ve eşitlik oranı, tüm linklerden seçen rastgele ajan, aday oranlarının ölçülmesi, düğüm sırasına göre gelen link |
| `test_distance_models.py` | 4 | 11 | Hayır | Hedefe göre bölme, özellikler, mesafe modelleri, recall@10, eşik kuralı ve eşik seçimi |
| `test_cli.py` | 2 ve 4 | 3 | Hayır | Çıktı kodlaması; `wikirace eval` ve `wikirace train` sentetik grafta uçtan uca |
| `test_learning_steps.py` | RL öğrenme basamakları | 16 | Hayır (`rl` paketleri yoksa atlanır) | CartPole'un tekrarlanabilirliği; küçük ortamın `game.py` kurallarına uyması, eylem maskesi, Q güncellemesi ve c arttıkça göz atmanın azalması; SARSA'nın Algoritma 1'e uyması, TD güncellemesi ve özellikler; PPO değerlendirmesinin değerlendirme aracıyla aynı maliyeti vermesi, aday ağının boş yuvaları yok sayması ve girdileri ölçeklemesi, eğitimin tekrarlanabilirliği |
| `test_peek_env.py` | RL öğrenme basamağı 4 ve 5 | 5 | Hayır (`rl` paketleri yoksa atlanır) | Gymnasium ortamının `game.play` oyunlarını birebir oynaması ve getirinin eksi cezalı maliyet olması, potansiyel tabanlı ödül şekillendirme, eylem maskesi ve gözlem, eğitim çiftlerinin örnekleyiciden gelmesi, özellik ölçekleme |
| `test_navigation_measurements.py` | RL öncesi deneyler | 6 | Hayır | Mesafe öncelikli arama, canlı ölçümde bayt sayımı, sıralama grupları, tekrar ziyaret süzgeci |
| `test_learnability.py` | 5 | 5 | Hayır | AUC hesabı, eksik adayların doldurulması, etiket tutarlılığı, durumların kaydedilip okunması, önyükleme |
| `test_peek_gate.py` | 5 | 3 | Hayır | Kapılı ajanın kapalıyken hiç göz atmayan, açıkken hep göz atan ajan gibi oynaması; “top3” kipi; eşleştirilmiş fark |
| `test_rl_agent.py` | 5 | 21 | Hayır (`rl` paketleri yoksa atlanır) | Eşik uzmanı, gösterimler, taklit, göreli başlık girdisi, paralel oyun ve ölçümün tek süreçle aynı olması, çift önbelleği, γ = 1 iken getirinin eksi cezalı maliyet olması, taklit modelinin saklanması, pozitif kontrol etiketi, sayfa düzeyinde göz atma, üçüncü turun değerlendirme kuralları |
| `test_peek_metrics.py` | 5 | 10 | Hayır (4'ü `rl` paketleri yoksa atlanır) | Ajanların ortamda `game.py` ile aynı oyunları oynaması, karar metrikleri, eşleştirilmiş fark dökümü, nihai test çiftleri, eşik dosyası denetimi, tohum ortalamalı kapı kararı, ikinci turun kümelerinin kesişmezliği |
| `test_navigation_protocol.py` | Navigasyon protokolü | 32 | Hayır (2'si `rl` paketleri yoksa atlanır) | G1/G2a/G2b kuralları (zorunlu ve isteğe bağlı geri dönüş, peş peşe geri dönüş, otomatik hedef tıklaması, son tıkta başarı, kayıp nedenleri), G1 açgözlüsünün `game.py` oyunlarını birebir oynaması, kâhinler, SPL ve paydalar, ortak kazanılan tıklamalar, kayıtların saklanması, hedef bootstrap'ı, ilk adayla ve mevcut sayfayla karşılaştırmanın ayrı sayılması, katmanlı çift üreticisinde tekrarsızlık ve yetersiz havuzda hata, parmak izi kesişim denetimi, üç kümenin birbirinden, eski çiftlerden ve pilot hedeflerinden ayrıklığı, sıralayıcı etiketleri ve iki amacın (regresyon, LambdaRank) sinyali öğrenmesi, güç simülasyonu ve SPL ile başarıyı birlikte sınayan ortak güç, yeni test kümesinin dışlama ve uygunluk denetimi ile korunan kümelerin geliştirme kodundan reddedilmesi, N4 referans seçiminin dokuz adayı ve eşitlik sırası, değerlendirme kaydının tıklama kararını değiştirmemesi ve tam sıralamayı doğru özetlemesi, eksik ya da uyuşmayan oyunlarda referans seçiminin reddedilmesi |
| `test_nav_pre_rl.py` | RL öncesi çalışmalar | 4 | Hayır | a0/a1 eylemleri ve Bilge eşitliğinde sıranın korunması, eşikte eşitliğin a1'e gitmesi, rastgele kontrolün yeniden üretilebilirliği ve yalnız anlaşmazlıkta geçmesi, a0'ın açgözlü oyunu birebir oynaması ve gerçek uzaklık kaydı, eşik adayları ve seçim kuralı |
| `test_nav_pre_rl_report.py` | RL öncesi çalışmalar | 4 | Hayır | Aynı başlangıçta dört hücre, karar durumlarının durum ve oyun ağırlıkları, ağırlıklı AUC ve yakınlık göstergesi, son adım seçimi, iyimser karşılaştırma, ödül sıralaması |
| `test_nav_reward.py` | RL öncesi çalışmalar | 5 | Hayır | R1 ile SPL'nin farklı politika seçmesi, başarı ödünleşimi, elle doğrulanabilir oyunlar, zorunlu tıkların politika adımı ve ek ödül üretmemesi, γ < 1'in gruplamaya bağlılığı, R2 = d₀·R3 |
| `test_nav_rankers_report.py` | Navigasyon kararı | 5 | Hayır | Aday tablosunda hedef ve giriş derecesi sayımı, hedef kümeli karşıtlıklar, tamamlayıcılık ve kayıp oyunların üç ayrık gruba bölünmesi, karşıolgusal kayıtların uzaklığa ve ilk karara göre ayrılması, AUC, aynı başlangıç karşılaştırması ve geriye dönük tavan |
| `test_nav_diagnosis.py` | Navigasyon tanısı | 10 | Hayır (`rl` paketleri yoksa atlanır) | PageRank, sıralama önbelleği, kaydedilen oyunların ortamla aynı olması ve karar türlerinin ayrışması, karşıolgusal dallanmanın oyunu yeniden üretmesi ve ilk adayı zorlaması, durum kopyası, G2b karar günlüğü, bütün bağlantıları gören kâhinin en kısa yolu bulması, oranların paydaları, hedef kümeli bootstrap, hedef başına kayıp sayımı |

Aşamalara göre: 1. aşama 9, 2. aşama 58, 3. aşama 23, 4. aşama 17 test (5'i kâhin ajan ölçümü için), RL öğrenme basamakları ve ortam 21 test, RL öncesi deneyler 6 test, 5. aşama 31 test (1'i kısa yol çiftleri), navigasyon protokolü 32 test, navigasyon tanısı 10 test, navigasyon kararı 5 test, RL öncesi çalışmalar 13 test. Her testin ne doğruladığı ilgili
aşama belgesinin (öğrenme basamakları için ogrenme-basamaklari.md) "Testler" bölümündedir.

```bash
pytest                    # hepsi (234)
pytest -m "not slow"      # yavaş testler hariç (232)
pytest -m "not data"      # veri gerektirmeyenler (221); CI'de rl paketleri kurulmadığı için 163 (yerel hesap)
ruff check src tests
```

**Testlerin genel olarak kapsamadıkları.** Ağ gerektiren kısımlar (döküm indirme, canlı sayfa
karşılaştırması) ve gömme modellerinin çalıştırılması birim testinde yoktur; gerçek verilerle
çalıştırılarak doğrulandı. Gerçek veriyle yapılan ölçümler (görüntülenme verisinin 1.000/1.000
doğrulaması, model eğitimi, değerlendirme tabloları) testlerin değil, aşama belgelerindeki komutların
ürünüdür. Ayrıntılar her belgenin "Testlerin kapsamadıkları" kısmındadır.
