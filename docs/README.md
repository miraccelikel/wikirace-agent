# Belgeler

Bilgi maliyetli Wikirace Ajanı'nın aşama belgeleri. Her aşama, Geliştirme Planı'ndaki (Bilgi
Maliyetli, 21 Ekim 2026; 24 Ekim güncellemesi ve 4 Kasım birleşik sürümü) bir kapıyla biter. Her belge kapı koşullarını, yapılanları,
ölçülen sonuçları, o aşamayı doğrulayan testleri ve sonuçları yeniden üretmek için gereken komutları
içerir.

| Belge | İçerik |
|---|---|
| [asama1-kapi.md](asama1-kapi.md) | Hazırlık: Wikispeedia ve Türkçe Vikipedi verisi, döküm ayrıştırıcı, fizibilite denemesi |
| [asama2-kapi.md](asama2-kapi.md) | Wikispeedia prototipi: graf, TF-IDF, oyun, değerlendirme aracı, ilk göz atma değeri sinyali, West–Leskovec karşılaştırması |
| [asama3-kapi.md](asama3-kapi.md) | Türkçe veri hattı: görüntülenme verisi, 29.178 maddelik alt graf, giriş metinleri, gömmeler, Türkçe grafta açgözlü ajanlar |
| [asama4-kapi.md](asama4-kapi.md) | Mesafe modelleri, sabit kurallı ajanlar ve göz atma değeri karar noktası |
| [ogrenme-basamaklari.md](ogrenme-basamaklari.md) | RL öğrenme basamakları: CartPole, küçük grafta Q-learning, West–Leskovec SARSA, Wikispeedia'da maskeli PPO |

## Aşamaların durumu

| Aşama | Durum | Açık iş |
|---|---|---|
| 1. Hazırlık | Tamamlandı | Literatür taraması (kapı koşulu değil) |
| 2. Wikispeedia prototipi | Tamamlandı | — |
| 3. Türkçe veri hattı | Tamamlandı, elle kontrol bekliyor | 20 örnek maddenin linklerinin canlı sayfayla elle onayı |
| 4. Mesafe modelleri ve sabit kurallı ajanlar | Tamamlandı, karar verildi | — |
| 5. RL ajanı | Başlamadı | — |
| 6. Uygulama (Oyna, İzle, Canlı) | Başlamadı | — |
| 7. Değerlendirme (AS1–AS5) | Başlamadı | — |

Göz atma maliyetleri 4. aşamadaki danışman onaylı kararla c = 0,005 / 0,01 / 0,02 / 0,03'tür. Plan
belgelerinde hâlâ planın ilk değerleri (0,05 / 0,2 / 0,5) yazıyor; geçerli olan onaylı değerlerdir. Daraltma
gerekirse c taraması tek değere 0,2 yerine 0,01 ile iner.

## Testler

Projede 120 test var. CI iş akışı (`.github/workflows/ci.yml`) bunları ruff denetimiyle birlikte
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
| `test_trwiki_pipeline.py` | 3 | 10 | Hayır | Vikimetin temizleme, bzip2 dosyasının ortasından okuma, alt graf seçimi |
| `test_distance_models.py` | 4 | 11 | Hayır | Hedefe göre bölme, özellikler, mesafe modelleri, recall@10, eşik kuralı ve eşik seçimi |
| `test_cli.py` | 2 ve 4 | 3 | Hayır | Çıktı kodlaması; `wikirace eval` ve `wikirace train` sentetik grafta uçtan uca |
| `test_learning_steps.py` | RL öğrenme basamakları | 16 | Hayır (`rl` paketleri yoksa atlanır) | CartPole'un tekrarlanabilirliği; küçük ortamın `game.py` kurallarına uyması, eylem maskesi, Q güncellemesi ve c arttıkça göz atmanın azalması; SARSA'nın Algoritma 1'e uyması, TD güncellemesi ve özellikler; PPO değerlendirmesinin değerlendirme aracıyla aynı maliyeti vermesi, aday ağının boş yuvaları yok sayması ve girdileri ölçeklemesi, eğitimin tekrarlanabilirliği |
| `test_peek_env.py` | RL öğrenme basamağı 4 ve 5 | 5 | Hayır (`rl` paketleri yoksa atlanır) | Gymnasium ortamının `game.play` oyunlarını birebir oynaması ve getirinin eksi cezalı maliyet olması, potansiyel tabanlı ödül şekillendirme, eylem maskesi ve gözlem, eğitim çiftlerinin örnekleyiciden gelmesi, özellik ölçekleme |

Aşamalara göre: 1. aşama 9, 2. aşama 58, 3. aşama 14, 4. aşama 17 test (5'i kâhin ajan ölçümü için), RL öğrenme basamakları ve ortam 21 test, 5. aşama 1 test (kısa yol çiftleri). Her testin ne doğruladığı ilgili
aşama belgesinin (öğrenme basamakları için ogrenme-basamaklari.md) "Testler" bölümündedir.

```bash
pytest                    # hepsi (120)
pytest -m "not slow"      # yavaş testler hariç (118)
pytest -m "not data"      # veri gerektirmeyenler (107); CI'de rl paketleri kurulmadığı için 86
ruff check src tests
```

**Testlerin genel olarak kapsamadıkları.** Ağ gerektiren kısımlar (döküm indirme, canlı sayfa
karşılaştırması) ve gömme modellerinin çalıştırılması birim testinde yoktur; gerçek verilerle
çalıştırılarak doğrulandı. Gerçek veriyle yapılan ölçümler (görüntülenme verisinin 1.000/1.000
doğrulaması, model eğitimi, değerlendirme tabloları) testlerin değil, aşama belgelerindeki komutların
ürünüdür. Ayrıntılar her belgenin "Testlerin kapsamadıkları" kısmındadır.
