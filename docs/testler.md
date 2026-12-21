# Testler

Eski raporlarda `tests/test_*.py` olarak geçen dosyalar artık aynı adla üç dizinde bulunuyor.
`tests/unit/` temel bileşenleri, `tests/integration/` komut satırını, veriyi ve oyun arayüzünü,
`tests/experiments/` ise deney protokollerini sınar. Ortak test verileri `tests/conftest.py` içinde.
Örneğin eski `pytest tests/test_nav_env.py` komutunun karşılığı `pytest tests/experiments/test_nav_env.py`.
[Kurulu paket denetimi ve oyun örneği](architecture/README.md) ayrıca belgelenmiştir.

**Güncel durum (19 Aralık 2026):** depoda 440'tan fazla test var (`pytest --collect-only`; `rl` ve `lightgbm`
paketleri kurulu değilse bazı dosyalar toplanmadan atlanır). CI iş akışı (`.github/workflows/ci.yml`) testleri
ruff denetimiyle birlikte her gönderimde çalıştırır.

Aşağıdaki tablo ve sayılar 5. aşamadan navigasyon tanısına kadar olan dönemi kapsar. Sonraki navigasyon
modüllerinin testleri `tests/experiments/test_nav_*.py` dosyalarındadır; her birinin neyi doğruladığı ilgili raporun
"Testler" bölümünde anlatılır.

## 5. aşama ve navigasyon tanısına kadar

Testlerin çoğu küçük, elle kurulmuş ya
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
