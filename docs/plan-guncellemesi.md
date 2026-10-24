# Plan güncellemesi (24 Ekim 2026) ve projeye etkisi

Dayanak belgeler, *Wikirace Agent (Bilgi Maliyetli)* ve *Wikirace Ajanı — Geliştirme Planı (Bilgi
Maliyetli)*, 24 Ekim'de güncellendi. Bu belge güncellemenin ne değiştirdiğini ve projenin bugünkü
durumuna etkisini özetler.

## 1. Değişenler

- **Gerçek dünya karşılığı.** Göz atma, Vikipedi'de sayfa önizlemelerinin de dayandığı hafif özet
  isteğine; tıklama tam sayfa isteğine karşılık gelir.
- **AS5.** Canlı Türkçe Vikipedi'de ajan, her sayfayı okuyan saf ajana göre istek ve bayt sayısında ne
  kadar tasarruf sağlar? Dökümden canlıya geçişte başarı oranı nasıl değişir?
- **6. aşama: Uygulama (Hafta 11–13).** Önceki web arayüzünün yerini üç ekranlı bir uygulama alır:
  - Oyna: insan, ajanla aynı maliyet kurallarıyla oynar.
  - İzle: ajanın dökümdeki oyunu adım adım gösterilir.
  - Canlı: Wikimedia REST API'nin özet ve tam sayfa uç noktalarıyla ajan ve saf ajan aynı çifti
    oynar.

  Kapı: üç ekran uçtan uca çalışıyor ve Canlı ekranda en az 50 çiftin istek ve bayt sayıları
  kaydedilmiş. "Ajana karşı oyna" ve canlı mod esnetme hedeflerinden minimum kapsama alındı.
- **7. aşama.** AS5 ölçümü eklendi.
- **Varsayımlar.**
  - Kodun önemli bir kısmı yapay zekâ desteğiyle yazılır. Bir modül, geliştirici tarafından satır
    satır açıklanabildiğinde tamamlanmış sayılır (bkz. 5. bölüm).
  - Canlı mod Wikimedia API kurallarına uyar: kendini tanıtan User-Agent, düşük istek hızı ve önbellek.
- **Esnetme hedefleri.** "LLM ile seçici önizleme" eklendi: linki bir dil modeli seçer, hangi
  önizlemelerin getirileceğine RL politikası karar verir.

## 2. Biten aşamalara etkisi

Güncelleme 1–4. aşamaların maddelerini ve kapılarını değiştirmez. Yapılan işin yeniden yapılması
gerekmez.

| Aşama | Durum | Güncellemenin etkisi |
|---|---|---|
| 1. Hazırlık | Tamamlandı; literatür taraması açık | Yok |
| 2. Wikispeedia prototipi | Tamamlandı | Yok |
| 3. Türkçe veri hattı | Tamamlandı; 20 maddenin elle kontrolü açık | Yok |
| 4. Mesafe modelleri ve sabit kurallı ajanlar | Tamamlandı; c kararı danışman onaylı | Yok |
| 5. RL ajanı | Başlamadı | Yok; c değerleri için 3. bölüme bakın |
| 6. Uygulama | Başlamadı | Kapsam genişledi (Oyna, İzle, Canlı); 11–13. haftalar |
| 7. Değerlendirme | Başlamadı | AS5 eklendi |

**Canlı API kuralı mevcut kodda zaten uygulanıyor.** Wikimedia'ya istek atan üç modül kendini tanıtan
User-Agent kullanır (`src/data/download.py`, `pageviews.py`, `compare_live.py`). İletişim bilgisi
`WIKIRACE_CONTACT` ortam değişkeniyle verilir. `compare_live.py` istekler arasında 1 saniye bekler ve
hız sınırında (429) sunucunun söylediği kadar bekleyip yeniden dener. Önbellek 6. aşamadaki canlı
istemciyle birlikte yazılacak.

## 3. Göz atma maliyetleri

Güncellenmiş belgelerde göz atma maliyetleri hâlâ **c = 0,05 / 0,2 / 0,5** olarak geçiyor:

- geliştirme planı: Varsayımlar, 5. aşama 4. madde ve daraltma tablosu (tek değer olarak 0,2);
- öneri belgesi: oyun tanımındaki eylem tablosu. Proje, 4. aşama karar noktasında danışman onayıyla
alınan kararı uygular: **c = 0,005 / 0,01 / 0,02 / 0,03** (gerekçe: [asama4-kapi.md](asama4-kapi.md),
6. bölüm). 24 Ekim güncelleme notu c değerlerini değişiklikler arasında saymıyor. Plan belgelerinin bu
karara göre güncellenmesi gerekiyor. Daraltma tablosundaki tek değer de buna göre seçilmeli. 0,2'de sabit
kural hiç göz atmaz. Tek değer, eşik kuralının göz atarak kazanç sağladığı 0,005 ya da 0,01 olmalıdır.

Yeni gerçek dünya karşılığı bu kararı destekler. c, bir özet isteğinin tam sayfa isteğine göre
maliyetidir. Özet, tam sayfanın küçük bir kesridir; bu yüzden 0,005–0,03 aralığı keyfi değil, gerçek
maliyete yakın bir aralıktır. Oranın alt graftaki maddelerde bayt olarak ölçülmesi (özet ve tam sayfa
uç noktaları) bu gerekçeyi veriyle destekler. Ölçüm canlı API'ye istek attığı için henüz yapılmadı.

## 4. 6. aşama için notlar

- **Canlı ile döküm farkı.** 3. aşamadaki 20 maddelik karşılaştırmada dökümden sonra taşınan, yönlendirmeye
  çevrilen ve eklenen linkler görüldü ([asama3-kapi.md](asama3-kapi.md), 2. bölüm). Plan maddesi 6.5
  bu farkların güvenli şekilde ele alınmasını ister:
  - grafta olmayan sayfa,
  - taşınmış başlık,
  - yeni link.
- **Özet ile giriş bölümü farkı.** REST özet uç noktası maddenin yalnızca ilk paragrafını döndürür.
  Modeller ise ilk bölüm başlığına kadarki giriş bölümünün tamamıyla eğitildi (medyan 65 sözcük).
  Canlıda giriş puanlarının dağılımı dökümdekinden farklı olabilir. Bu fark AS5'teki "dökümden canlıya
  geçişte başarı oranı" sorusunun bir parçası olarak ölçülmeli.
- **Karşılaştırma ajanları.** AS5'te saf ajana ek olarak hiç göz atmayan, hep göz atan ve eşik kuralı
  ajanlarının da canlıda ölçülmesi önerilir. Böylece tasarrufun ne kadarının göz atma kararından
  geldiği görülür.
- **Takvim.** 6. aşama (11–13. hafta) ile 7. aşama (12–14. hafta) iki hafta çakışıyor. 1–4. aşamalar
  plandan önde bittiği için pay var. Plan gereği 6. aşama, 5. aşamanın kapısından sonra başlar.

## 5. Modül açıklama listesi (tamamlanma ölçütü)

Planın yeni varsayımına göre bir modül, geliştirici onu satır satır açıklayabildiğinde tamamlanmış
sayılır. Liste önce plan gereği sıfırdan yazılan çekirdek modüllerle başlar. Geliştirici bir modülü
açıklayabildiğinde kutuyu işaretler.

**Çekirdek (sıfırdan)**

- [ ] `src/graph.py`: CSR graf, ters grafta BFS, güçlü bağlı bileşen (152 satır)
- [ ] `src/tfidf.py`: TF-IDF, ters indeks, Türkçe harf kuralları (157)
- [ ] `src/game.py`: bilgi maliyetli oyunun kuralları (122)
- [ ] `src/data/sqldump.py`: MediaWiki SQL döküm ayrıştırıcı (125)
- [ ] `src/data/articles.py`: madde metni XML akışı (39)
- [ ] `src/data/wikitext.py`: vikimetinden giriş bölümü (115)
- [ ] `src/features.py`: mesafe modellerinin özellikleri (49)
- [ ] `src/distance.py`: örnek üretimi, başlık ve giriş mesafe modelleri (219)

**Ajanlar ve değerlendirme**

- [ ] `src/agents.py`: random, title-greedy, intro-greedy, threshold, bfs (103)
- [ ] `src/information.py`: başlık ve giriş puanlarının kaynağı (50)
- [ ] `src/pairs.py`: test çiftleri ve zorluk seviyeleri (95)
- [ ] `src/evaluate.py`: oyun döngüsü, ölçütler, eşleştirilmiş karşılaştırma (235)
- [ ] `src/westleskovec.py`: Algoritma 1'in harfiyen uygulaması (98)
- [ ] `src/splits.py`: hedefe göre bölme (20)
- [ ] `src/training.py`: eğitim, ölçüm ve eşik ayarı (152)
- [ ] `src/cli.py`: `wikirace` komutu (268)
- [ ] `src/datasets.py`, `src/paths.py`: veri yükleme ve dosya yolları (56)

**Veri hattı**

- [ ] `src/data/download.py`: indirme, kaldığı yerden devam, SHA-1 doğrulama (165)
- [ ] `src/data/pageviews.py`: bzip2 bloklarında arama ve görüntülenme verisi (252)
- [ ] `src/data/trwiki.py`, `trwiki_graph.py`: tam graf ve alt graf (304)
- [ ] `src/data/trwiki_texts.py`: giriş metinleri ve TF-IDF (98)
- [ ] `src/data/embeddings.py`: gömmeler (65)
- [ ] `src/data/wikispeedia.py`: Wikispeedia okuyucusu (184)
- [ ] `src/data/trwiki_feasibility.py`, `trwiki_samples.py`, `compare_live.py`: fizibilite ve canlı karşılaştırma (252)
- [ ] `src/data/extract.py`, `inspect_trwiki.py`, `inspect_wikispeedia.py`: açma ve inceleme betikleri (195)
