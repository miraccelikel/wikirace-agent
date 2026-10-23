# Aşama 2 kapısı: Wikispeedia prototipi (bilgi maliyetli plan)

Geliştirme Planı (Bilgi Maliyetli, 21 Ekim 2026) 2. aşama kapısı:

> Başlık ve giriş açgözlü ajanlarının farkı ölçülmüş (ilk göz atma değeri sinyali); açgözlü ajan
> West ve Leskovec'in sonucuyla karşılaştırılmış; değerlendirme aynı tohumla aynı sonucu veriyor.

## 1. Kurulumun doğrulanması

| | Bu proje | West ve Leskovec (2012) |
|---|---|---|
| Madde / link | 4.604 / 119.882 (110 kendine link grafa alınmaz) | 4.604 / ≈ 120 bin |
| En büyük güçlü bağlı bileşen | 4.051 | 4.051 |
| Bileşen içinde ortalama / medyan / en uzun en kısa yol | 3,18 / 3 / 9 | 3,18 / 3 / 9 |
| BFS ile veri setindeki mesafe matrisi | 4.604 × 4.604 hücrenin tamamı aynı | — |

Graf, ters grafta BFS ve güçlü bağlı bileşen sıfırdan yazıldı (`src/graph.py`); testlerde networkx
ve veri setinin kendi mesafe matrisiyle karşılaştırılıyor.

## 2. Bilgi maliyetli oyun ve karşılaştırma ajanları

Oyun öneri belgesindeki tanımla kuruldu (`src/game.py`): ajan hedefi ve bulunduğu sayfanın giriş
metnini bilir, aday linklerin başlık bilgisini bedavaya görür, bir adaya göz atınca (maliyet c) giriş
metni bilgisi açılır, tıklama maliyeti 1'dir. Her adımda başlık puanı en yüksek 10 ziyaret edilmemiş
link aday olur. Geri dönüş eylemi yoktur; çıkmazda ya da 100 tıklamada oyun başarısız biter.

Metin temsilleri (`src/data/wikispeedia.py`, `src/tfidf.py`):

- **Başlık:** madde adı ("Wolfgang Amadeus Mozart").
- **Giriş:** düz metindeki ilk bölüm başlığından önceki düzyazı paragrafları; bilgi kutusu, resim
  altları ve tablolar atlanır. 4.604 maddenin hepsinde boş olmayan giriş bulunur (medyan 175 sözcük).
- Sıfırdan TF-IDF; sözlük ve IDF giriş metinlerinden öğrenilir, başlıklar aynı modelle aynı uzaya
  taşınır. Başlık puanı = adayın başlığının hedefin girişine kosinüsü; giriş puanı = adayın girişinin
  hedefin girişine kosinüsü. 4. aşamada bu iki puanın yerini başlık ve giriş mesafe modelleri alır.

Ajanlar (`src/agents.py`): **random** (adaylardan rastgele), **title-greedy** (hiç göz atmaz, başlık
puanı en yüksek adaya tıklar), **intro-greedy** (10 adayın hepsine göz atar, giriş puanı en yüksek
adaya tıklar), **bfs** (grafın tamamını bilir; tıklama için alt sınır).

## 3. İlk göz atma değeri sinyali

En büyük güçlü bağlı bileşenden 10.000 rastgele çift, tohum 0. Tıklama, göz atma, maliyet ve ek yük
her ajanın kazandığı oyunlar üzerinden ortalanmıştır.

| ajan | başarı | tıklama | göz atma | maliyet c=0,05 | c=0,2 | c=0,5 | ort. ek yük | medyan ek yük |
|---|---|---|---|---|---|---|---|---|
| random | %56,5 | 29,54 | 0 | 29,54 | 29,54 | 29,54 | 10,28 | 7,33 |
| title-greedy | %78,3 | 15,11 | 0 | 15,11 | 15,11 | 15,11 | 4,88 | 2,25 |
| intro-greedy | %89,2 | 12,57 | 113,12 | 18,23 | 35,20 | 69,13 | 3,92 | 2,00 |
| bfs | %100 | 3,17 | 0 | 3,17 | 3,17 | 3,17 | 1,00 | 1,00 |

Ajanlar farklı oyunları kazandığı için ortalamalar doğrudan karşılaştırılamaz. İki açgözlü ajanın
aynı çiftlerdeki eşleştirilmiş karşılaştırması:

- **Başarı:** giriş açgözlüsünün kazanıp başlık açgözlüsünün kaybettiği 1.190 oyun var; tersi 102.
- **Tıklama (ikisinin de kazandığı 7.727 oyun):** başlık 14,77, giriş 9,89; fark 4,88 ± 0,42
  tıklama (%95 güven aralığı), yani giriş bilgisi tıklamayı üçte bir azaltıyor. Giriş açgözlüsü
  oyunların %48'inde daha az, %21'inde eşit, %31'inde daha çok tıklıyor.
- **Maliyet:** bu oyunlarda oyun başına ortalama 86,9 göz atma yapılıyor. Her şeye göz atmanın
  kendini amorti ettiği maliyet c\* = tıklama farkı / göz atma ≈ 0,056.

| en kısa yol ℓ* | ortak oyun | tıklama başlık / giriş | göz atma | c\* |
|---|---|---|---|---|
| 2 | 1.563 | 8,29 / 5,06 | 40,0 | 0,081 |
| 3 | 4.518 | 14,30 / 9,68 | 85,0 | 0,054 |
| 4 | 1.429 | 22,43 / 15,19 | 138,1 | 0,052 |
| 5 | 136 | 29,96 / 20,25 | 185,0 | 0,052 |

**Yorum.** Giriş metni başlıktan anlamlı ölçüde fazla bilgi taşıyor: hem başarıyı (%78 → %89) hem
tıklama sayısını belirgin şekilde iyileştiriyor. Ama "hep göz at" kuralı pahalı: yalnızca c ≈ 0,05
civarında ve altında kendini amorti ediyor; c = 0,2 ve 0,5'te hiç göz atmamak daha ucuz. Yani bilginin
değeri var ve doğru strateji ikisinin arasında: seçerek göz atmak. Bu, 4. aşamadaki eşik kuralının
ve 5. aşamadaki RL ajanının öğrenmesi gereken takastır. Kesin ölçüm 4. aşamada mesafe modelleriyle
yapılacak (karar noktası).

**İnsanlarla tıklama karşılaştırması** (insanların en az 4 kez tamamladığı 1.949 görev). İnsanlar
sayfanın tamamını gördüğü ve geri dönebildiği için yalnızca tıklama karşılaştırılır:

| | başarı | ort. tıklama | ort. ek yük | medyan ek yük |
|---|---|---|---|---|
| insanlar | %100 (tamamlanmış yollar) | 5,63 | 1,97 | 1,83 |
| title-greedy | %90,2 | 13,94 | 4,79 | 2,00 |
| intro-greedy | %97,6 | 9,85 | 3,29 | 2,00 |
| bfs | %100 | 2,89 | 1,00 | 1,00 |

Medyan ek yükte ajanlar insanlara yakın (2,00 ile 1,83); ortalamayı, geri dönüş olmadığı için yolunu
kaybedip uzun dolaşan oyunlar yükseltiyor.

## 4. West ve Leskovec ile karşılaştırma

Makaledeki benzerlik tabanlı ajan (SBN) madde metninin tamamının TF-IDF kosinüsünü kullanır ve göz
atma maliyeti yoktur; bu yüzden karşılaştırma ayrı bir protokolle yapılır (`--rules west-leskovec`,
`src/westleskovec.py`): makalenin Algoritma 1'i harfiyen, aynı iki test setiyle.

- **İnsan test seti:** en az 4 kez tamamlanmış görevler; insan performansı görev başına medyan
  uzunluk; oyunu bırakma yok.
- **Rastgele test seti:** en büyük güçlü bağlı bileşenden 100.000 çift; her adımda ρ = 0,005
  olasılıkla bırakma.

Makaledeki SBN değerleri 1. şekildeki çubuklardan okunmuştur ve yaklaşıktır (≈ ±0,1, ±2 puan).

| | Bu proje (Algoritma 1) | Makale |
|---|---|---|
| İnsan test seti, görev sayısı | 1.949 | 1.200 |
| İnsanlar: ortalama ek yük / uzun yol | 1,97 / %30,9 | ≈ 2 / %29 |
| SBN: ortalama ek yük / uzun yol | 1,89 / %14,4 | ≈ 1,8 / ≈ %16 |
| Rastgele test seti: SBN ortalama ek yük / uzun yol | 2,90 / %22,9 | ≈ 2,7 / ≈ %25 |

**Farkların açıklaması.**

- *Adım sayımı.* Algoritma 1 bir yığın kullanır: daha önce ziyaret edilmiş komşular da yığına konur
  ve yığından çıktıklarında adım sayılır, çıkmazdan geri tıklama ise ayrıca sayılmaz. Bu sayım
  harfiyen uygulanmadan önce (ziyaret edilmiş sayfaları aday saymayan, her geri dönüşü bir adım sayan
  kurallarla) SBN'nin ek yükü insan setinde 1,62, rastgele sette 2,50 çıkıyordu. Harfiyen uygulamayla
  sonuçlar makaledeki aralığa oturdu.
- *İnsan test setinin büyüklüğü.* Makale 2012'de 30 binden fazla yolla çalıştı; bugünkü veri seti
  51.318 tamamlanmış yol içerdiği için en az 4 kez oynanmış görev sayısı 1.949'dur. İnsan
  ölçütlerinin makaleyle neredeyse aynı çıkması iki setin karşılaştırılabilir olduğunu gösterir.
- *TF-IDF ayrıntıları.* Makale yalnızca "standart TF-IDF kosinüsü" der; bu projede ağırlık
  (1 + log tf) · log(N/df), kök bulma ve durak sözcük listesi yok. Kalan küçük farklar bu belirtilmemiş
  ayrıntılardan ve şekilden okuma hassasiyetinden kaynaklanabilir.

## 5. Tekrarlanabilirlik

Her oyunun rastgele üreteci (tohum, oyun no) çiftinden türetilir; sonuçlar oyun sırasından bağımsızdır.
Aynı tohumla iki çalıştırmada sonuç tablosu ve oyun bazında CSV (2.000 çift × 4 ajan = 8.000 satır)
bayt bayt aynıdır; farklı tohum farklı sonuç verir. Bu özellik `tests/test_pairs_and_evaluate.py`
içinde de test edilir.

## 6. Oyun tanımı kararları (danışman onaylı, 23 Ekim 2026)

Öneri belgesinin bıraktığı ayrıntılarda verilen kararlar; 1. aşamadaki oyun tanımı onayıyla birlikte
danışman tarafından onaylandı:

1. **Hedefin linki sayfadaysa ona tıklanır.** Hedefin başlığı bedava bilgi olduğu için bu kural
   ajanın öğrenmesine bırakılmadı (makaledeki Algoritma 1 de aynı kuralı uygular).
2. **Başlık puanı, adayın başlığının hedefin *girişine* benzerliğidir.** Ajan hedefin giriş metnini
   bildiği için hedef taraf giriş metniyle temsil edildi. Başlıkla başlığı karşılaştırmak çoğu çiftte
   ortak sözcük bulamaz.
3. **Aday seçici 2. aşamada başlık TF-IDF benzerliğidir;** 4. aşamada başlık mesafe modeli olur.
4. **Rastgele ajan 10 aday arasından seçer** (oyunun eylem uzayındaki rastgele politika); BFS ise aday
   sınırına tabi değildir, yalnızca tıklama alt sınırıdır.
5. **Çıkmazda oyun başarısız biter;** geri dönüş eylemi esnetme hedefidir.
6. **Maliyet ve ek yük kazanılan oyunlar üzerinden ortalanır;** ajanların karşılaştırması bu yüzden
   ortak kazanılan oyunlarda eşleştirilmiş olarak da verilir.

## 7. Yeniden üretmek için

```bash
wikirace eval --pairs 10000 --csv sonuc.csv
wikirace eval --test-set human
wikirace eval --rules west-leskovec --test-set human
wikirace eval --rules west-leskovec --pairs 100000 --give-up 0.005
```
