# Belgeler · Okuma rehberi

*[English version](README.md)*

Bu klasör, Türkçe Vikipedi'de oynanan Wikirace oyunu için geliştirilen ajanın bütün araştırma kaydını tutar.
Proje iki dönemden oluşuyor:

1. **Bilgi maliyetli ajan (1.–5. aşama).** İlk hedef, bir bağlantının giriş metnine "göz atmanın" bedeli olduğu
   bir oyunda, ne zaman göz atacağını öğrenen bir RL ajanıydı. Ajan sonunda kapı ölçütünü geçti, ama göz atmanın
   kazancı küçük kaldı ve asıl zorluğun başka yerde olduğu görüldü: hedefe giden doğru bağlantıyı bulmak.
2. **Navigasyon (v1 ve ikinci nesil).** Soru şuna dönüştü: ajan en kısa yola ne kadar yaklaşabilir, RL bunda ne
   katkı sağlar? v1'de PPO ajanı, güçlü bir sıralayıcıya (N4) göre önceden kayıtlı nihai testte anlamlı
   ölçüde daha iyi çıktı. İkinci nesil, kalan açığın kaynağını aradı ve RL'nin değil, aday üretiminin ve yerel
   bilginin darboğaz olduğunu gösterdi.

## Nereden başlamalı?

**Hızlı okuma (yaklaşık 30 dakika):**

1. [Proje özeti](proje-ozeti.md): bütün hikâye tek sayfada.
2. [Navigasyon protokolü](2-navigasyon-v1/navigasyon-protokolu.md): 1. bölüm (amaç, oyun, ölçütler). Projenin son hâlindeki soru.
3. [Nihai test](2-navigasyon-v1/navigasyon-ppo-nihai-test.md): ana sonuç. PPO-Full v1, N4'e göre SPL'de +0,060
   [+0,054, +0,067], başarıda +3,4 yüzde puan.
4. [Ajan oyunlarda ne yapıyor?](2-navigasyon-v1/navigasyon-v1-ajan-davranisi.md): kazanılan ve kaybedilen oyunların dökümü.
   Ajan hedefe yaklaşıyor ama son bağlantıyı bulamıyor.
5. [İkinci nesil karar raporu](3-ikinci-nesil/navigasyon-v2-karar.md): neden yeni bir PPO eğitilmedi; etkilerin ayrımı.
6. [5. aşama kapısı](1-bilgi-maliyetli/asama5-kapi.md): baştaki son durum notu ve 9. bölüm. Bilgi maliyetli ajanın ilk turda
   neden geçemediği ve üçüncü turda nasıl geçtiği.

**Ayrıntılı okuma:** aşağıdaki üç bölüm kronolojik sıradadır. Her belge, kendinden öncekilerin kararlarına
dayanır.

## Bilinmesi gereken birkaç terim

| Terim | Anlamı |
|---|---|
| d | Başlangıçtan hedefe en kısa yol uzunluğu (tık). Görevler d = 2, 3, 4, 5+ katmanlarına eşit bölünür. |
| SPL | Başarı × d / max(d, rota uzunluğu). En kısa yoldan kazanmak 1, kaybetmek 0. |
| G1 | Ana oyun: geri dönüş yok, en fazla 100 tık, hedef görünürse otomatik tıklanır. |
| N4 | Referans sıralayıcı (`C_lambdarank`): TF-IDF, iki çok dilli gömme ve Bilge özellikleriyle LambdaRank. |
| a0, a1 | Ajanın iki seçeneği: N4'ün ilk adayı ve ilk 10 içinde Bilge gömmesinin en iyisi. |
| PPO-Full v1 | a0 ile a1 arasında seçim yapan, nihai testten geçen RL ajanı. Uygulamada kullanılan ajan. |
| Seçim / teyit / test | Geliştirme, bir kez yapılan doğrulama ve bir kez açılan nihai test kümeleri. |
| H1–H8, N4+ | İkinci nesilde denenen aday havuzları ve güçlendirilmiş sıralayıcı. |
| R0, R1, R2 | Bilgi rejimleri: v1'in bilgisi; tüm sayfa metni ve hedefin bağlantıları; aday girişleri (tanı için). |
| A, B, C, D | İkinci nesildeki dört ajan: N4, gözetimli seçici, PPO'yu taklit eden ağaç, PPO. |

**Kanıt düzeyi.** Ön kayıtlı ve bir kez açılan kümelerdeki sonuçlar (5. aşama nihai testi, navigasyon teyidi ve
nihai testi) doğrulayıcıdır. Seçim kümesindeki bütün sonuçlar, ikinci nesil dahil, keşif niteliğindedir.

## 1. Bilgi maliyetli ajan (1.–5. aşama)

| Sıra | Belge | Ne anlatıyor |
|---|---|---|
| 1 | [Aşama 1: Hazırlık](1-bilgi-maliyetli/asama1-kapi.md) | Wikispeedia ve Türkçe Vikipedi verisi, döküm ayrıştırıcı, fizibilite. |
| 2 | [Aşama 2: Wikispeedia prototipi](1-bilgi-maliyetli/asama2-kapi.md) | Graf, TF-IDF, oyun, değerlendirme aracı; göz atmanın değerine ilk işaret; West–Leskovec karşılaştırması. |
| 3 | [Aşama 3: Türkçe veri hattı](1-bilgi-maliyetli/asama3-kapi.md) | Görüntülenme verisi, 29.178 maddelik alt graf, giriş metinleri, gömmeler (Bilge dahil). |
| 4 | [Aşama 4: Mesafe modelleri](1-bilgi-maliyetli/asama4-kapi.md) | Mesafe modelleri, sabit kurallı ajanlar ve göz atma değeri karar noktası. |
| 4a | [RL öğrenme basamakları](1-bilgi-maliyetli/ogrenme-basamaklari.md) | CartPole, küçük grafta Q-learning, West–Leskovec SARSA, Wikispeedia'da maskeli PPO. |
| 4b | [RL öncesi dört deney](1-bilgi-maliyetli/rl-oncesi-deneyler.md) | Eşleştirilmiş SARSA, Türkçe gömmeler, göz atmanın öğrenilebilirliği, canlı maliyet ölçümü. |
| 4c | [Wikispeedia'da bağlantı sıralaması](1-bilgi-maliyetli/wikispeedia-siralama.md) | LambdaRank, MiniLM ve E5 karşılaştırması; SARSA'nın uzun rotaları. |
| 4d | [Wikispeedia'da tekrarsız arama](1-bilgi-maliyetli/wikispeedia-tekrarsiz-arama.md) | Tekrarlanan ziyaretlerin etkisi. |
| 5 | [Aşama 5: Bilgi maliyetli RL ajanı](1-bilgi-maliyetli/asama5-kapi.md) | Taklit + PPO, kapılı ajan, ilk nihai test (kapı sağlanmadı), üçüncü tur ve 20.000 çiftte nihai test (kapı sağlandı). |

Göz atma maliyetleri 4. aşamadaki danışman onaylı kararla c = 0,005 / 0,01 / 0,02 / 0,03'tür. Eski plan
belgelerindeki 0,05 / 0,2 / 0,5 değerleri geçersizdir.

## 2. Navigasyon v1

| Sıra | Belge | Ne anlatıyor |
|---|---|---|
| 6 | [Protokol](2-navigasyon-v1/navigasyon-protokolu.md) | Yeni soru, oyun kuralları (G1/G2), SPL, kümeler, güç analizi; 16 Aralık 2026'da onaylandı. |
| 7 | [Tanı](2-navigasyon-v1/navigasyon-tani.md) | Mevcut ajanlar tıkları nerede kaybediyor; karşıolgusal dallanma, geri dönüşlü oyunlar, aday havuzu kâhinleri. |
| 8 | [Sıralayıcılar ve RL kararı](2-navigasyon-v1/navigasyon-karar.md) | Dokuz sıralayıcı adayı, N4'ün seçilmesi, son yaklaşma analizleri, RL tasarımı. |
| 9 | [RL öncesi üç çalışma](2-navigasyon-v1/navigasyon-rl-oncesi.md) | a0/a1 eylemleri, tek eşik kuralı, ödül fonksiyonunun denetimi. |
| 10 | [RL öncesi son hazırlık](2-navigasyon-v1/navigasyon-rl-son-hazirlik.md) | İlk tık sinyali, G1 ortamı, γ düzeltmesi, eğitim taslağı. |
| 11 | [PPO pilotu](2-navigasyon-v1/navigasyon-ppo-pilot.md) | Üç tohum × 300.000 adım; seçim kümesinde PPO-Full ve kontroller. |
| 12 | [PPO teyidi](2-navigasyon-v1/navigasyon-ppo-teyit.md) | Dondurulmuş modeller teyit kümesinde bir kez: ΔSPL +0,063, teyit geçti. |
| 13 | [**PPO nihai testi**](2-navigasyon-v1/navigasyon-ppo-nihai-test.md) | 12.000 görev, bir kez: ΔSPL +0,060 [+0,054, +0,067], başarı +3,4 yp; nihai test geçti. |
| 14 | [**Ajan oyunlarda ne yapıyor?**](2-navigasyon-v1/navigasyon-v1-ajan-davranisi.md) | Kazanma, en kısa yola yakınlık, uzun rotalar ve kaybedilen oyunların hedef çevresindeki dökümü. |
| 15 | [Rota tanısı](2-navigasyon-v1/navigasyon-v1-rota-tanisi.md) | Ajan en kısa rotayı hangi adımda kaybediyor; iki seçenekle erişilebilen tam rota 1.228 / 3.200. |

## 3. İkinci nesil (v2)

Çalışma bir planla ([arşivde](arsiv/navigasyon-v2-calisma-plani.md)) ve sonuçlar görülmeden yazılan bir ön kayıtla başladı. Ardından 15 adımda yürütüldü ve bir
karar raporuyla kapandı.

| Belge | Ne anlatıyor |
|---|---|
| [Ön kayıt](3-ikinci-nesil/navigasyon-v2-onkayit.md) | Bilgi rejimleri, örneklem, eşikler; 18 Aralık 2026'da onaylandı. |
| [**Karar raporu**](3-ikinci-nesil/navigasyon-v2-karar.md) | Etkilerin ayrımı, güç hesabı ve sonuç. Önce bunu okuyun. |

<a id="v2-raporlar"></a>

### Adım raporları

Her rapor kendi ölçümlerini, kimlik ve karma kayıtlarını, komutlarını ve testlerini içerir. Raporlarda
"oturum" kelimesi, o adımın yürütüldüğü çalışma oturumunu anlatır.

| Adım | Rapor | Sonuç |
|---|---|---|
| P1 | [09 · v1 denetimi ve ön kayıt](3-ikinci-nesil/raporlar/09-p1-v1-kapanis.md) | v1 kayıtları ve kimlikleri doğrulandı; ön kayıt taslağı yazıldı. |
| P2 | [10 · Metin ve bağlantı dizini](3-ikinci-nesil/raporlar/10-p2-metin-dizini.md) | 29.178 maddenin tamamı metin ve bağlantı bağlamıyla dizinlendi. |
| P2 | [11 · Son yaklaşma hata analizi](3-ikinci-nesil/raporlar/11-p2-son-yaklasma.md) | İlk hataların kalan uzaklığa göre dağılımı; d = 2'de doğru ve yanlış adayların bağlamı. |
| P3 | [12 · R0 aday havuzları](3-ikinci-nesil/raporlar/12-p3-r0-havuzlari.md) | H1–H6 karşılaştırıldı; ön kayıtlı kurala göre en iyi R0 havuzu H6. |
| P3 | [13 · Eğitim durumu kayıtları](3-ikinci-nesil/raporlar/13-p3-egitim-durumlari.md) | 9.600 oyun, 277.201 karar durumu; sonraki adımların ortak eğitim verisi. |
| P3 | [14 · H7 ve gömmesiz H8](3-ikinci-nesil/raporlar/14-p3-h7-h8.md) | H7, d = 2'de N4'ü geçiyor; d ≥ 3'te geride. |
| P3 | [15 · MiniLM ve Bilge pilotu](3-ikinci-nesil/raporlar/15-p3-bilge-pilot.md) | Bağlam gömmeleri ön kayıtlı fayda eşiğini geçmedi. |
| P3 | [17 · N4+ kurulum kararı](3-ikinci-nesil/raporlar/17-p3-n4-arti.md) | Koşul sağlanmadı: H7 +0,58, H8 +0,04 puan; eşik +2 puan. N4+ eğitilmedi. |
| P3 | [18A · R1 havuzlarının ölçümü](3-ikinci-nesil/raporlar/18A-p3-r1-olcum.md) | Tam rota erişilebilirliği H8'de 2.353 / 3.200, H1'de 2.137. |
| P3 | [18B · Aday girişleri tanısı (AS6)](3-ikinci-nesil/raporlar/18B-p3-as6.md) | Aday girişlerini görmek, başlığa göre tutarlı bir kazanç sağlamıyor. |
| P4 | [19 · B, B′, C seçicileri](3-ikinci-nesil/raporlar/19-p4-seciciler.md) | Gözetimli seçiciler ve PPO'yu taklit eden ağaçlar eğitildi. |
| P4 | [20A · Dört ajan](3-ikinci-nesil/raporlar/20A-p4-dort-ajan.md) | PPO − gözetimli seçici: SPL +0,0014 [−0,0061, +0,0088]. RL ≈ gözetimli seçim. |
| P4 | [20B · Eylem alanı](3-ikinci-nesil/raporlar/20B-p4-eylem-alani.md) | Daha çok seçenek erişilebilirliği artırıyor (4→10: +643 görev), ama R0 özellikleriyle öğrenilemiyor. |
| P4 | [20C · DAgger seçicisi](3-ikinci-nesil/raporlar/20C-p4-dagger.md) | DAgger SPL'yi değiştirmedi: G − B −0,0002. |
| P5 | [21 · Son değerlendirme](3-ikinci-nesil/raporlar/21-p5-karar.md) | Yeni v2 PPO önerilmedi; güç hesabı. |

16 (Bilge ile H8) ve 20D (CMA-ES) adımları kararla atlandı.

## Klasör düzeni

| Klasör | İçerik |
|---|---|
| [1-bilgi-maliyetli/](1-bilgi-maliyetli/) | 1.–5. aşama kapı belgeleri ve yan deneyler |
| [2-navigasyon-v1/](2-navigasyon-v1/) | Navigasyon protokolü, tanı, PPO pilotu, teyit, nihai test ve ajan davranışı |
| [3-ikinci-nesil/](3-ikinci-nesil/) | Ön kayıt, karar raporu ve [adım raporları](3-ikinci-nesil/raporlar/) |
| [arsiv/](arsiv/) | Yerini başka belgelere bırakmış planlar ve notlar (aşağıda) |

İngilizce özetler (`*.en.md`) Türkçe asıllarının yanında durur. Ayrıntılı raporların asıl dili Türkçedir.

## Arşiv

Bu belgeler çalışırken yazılmış planlar ve ara notlardır. İçerikleri sonraki raporlara geçti; tarihsel kayıt olarak
değiştirilmeden tutuluyor.

| Belge | Ne anlatıyor | Yerini alan |
|---|---|---|
| [Rota tanısı planı](arsiv/navigasyon-v1-tani-plani.md) | Rota tanısının ölçütleri, çalışmadan önce yazıldı. | [Rota tanısı](2-navigasyon-v1/navigasyon-v1-rota-tanisi.md) |
| [En kısa yola yaklaşmak](arsiv/navigasyon-kisa-yol-notlari.md) | Veri büyüklükleri, Optimal@0 ve Optimal@1, iki eylemin sınırı, araştırma önerileri. | [Ön kayıt](3-ikinci-nesil/navigasyon-v2-onkayit.md) |
| [İkinci nesil çalışma planı](arsiv/navigasyon-v2-calisma-plani.md) | P1–P5 aşamaları, dört ajan karşılaştırması, süre ve kaynak planı. | [Adım raporları](3-ikinci-nesil/raporlar/) ve [karar raporu](3-ikinci-nesil/navigasyon-v2-karar.md) |

## Projenin durumu

| Bölüm | Durum |
|---|---|
| 1.–4. aşama | Tamamlandı. 3. aşamada 20 örnek maddenin bağlantılarının canlı sayfayla elle onayı açık. |
| 5. aşama: bilgi maliyetli RL ajanı | Üçüncü turun nihai testinde kapı sağlandı. |
| Navigasyon v1 | Tamamlandı: teyit ve nihai test geçti (17 Aralık 2026). |
| İkinci nesil | Tamamlandı (19 Aralık 2026). Ön kayıtlı N4+ koşulu sağlanmadığı için RL katkısının değişimi ölçülemedi. |
| Uygulama | Başlıyor: aynı depoda `app/` altında statik site (İzle ve Oyna), yalnız dışa aktarılmış oyun kayıtlarını okur. |

## Diğer

- [Testler](testler.md): test dosyalarının dökümü ve çalıştırma komutları.
- Kurulum ve veri indirme: depo kökündeki [README](../README.md).
