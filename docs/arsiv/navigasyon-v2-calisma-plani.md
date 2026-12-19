# Türkçe Wikirace · P1–P5 çalışma planı ve dört ajan karşılaştırması

18 Aralık 2026 · **Güncellenmiş uygulama ve kaynak planı**

> **Bu belge çalışma başlamadan yazılan plandır; tarihsel kayıt olarak değiştirilmeden tutulur.** Planın nasıl
> uygulandığını [adım raporları](../README.tr.md#v2-raporlar), sonucunu [karar raporu](../3-ikinci-nesil/navigasyon-v2-karar.md) anlatır.
> Plandaki "oturum" ve "prompt", her adımın bir yapay zekâ kodlama ajanına (Claude Code) ayrı bir görev olarak
> verildiği çalışma düzenini anlatır; kararlar ve onaylar proje sahibine aittir.

**Oturum bütçesi** varsayılan olarak en fazla 60 dakikadır. Kullanıcı daha kısa süre belirleyebilir. 14 ana promptun tahminleri toplam 6 sa 20 dk – 13 sa 35 dk eder. Bu toplama N4+ için ayrılan koşullu çalışma dahildir. Tam Bilge işlemi, isteğe bağlı iki yöntem ve inceleme araları ayrıca bütçelenir. [Önceki toplu tahmin ve kaynak hesabı](#süre-ve-kaynak-planı) aşağıdadır.

| Sıra | Yapılacak iş | Sonuç |
|---|---|---|
| P1 | v1 kayıtlarını ve bilgi sınırlarını doğrula. Küçük eğitim örneğiyle kaynak tahminini güncelle. | Sabit karşılaştırma kuralları ve çalıştırma bütçesi |
| P2 | P3.1'deki ortak metin dizinini bir kez üret. İki ve üç tık kala doğru ve yanlış bağlantıları karşılaştır. | Aday eksikliği, yanlış seçim ve önceki dal etkisinin ayrımı |
| P3 | H1–H8 havuzlarını ölç. Uygunsa N4+ kur. Aday girişlerini yalnız AS6 tanısında kullan. | Bilgi rejimine göre kapsam, erişilebilirlik ve maliyet tablosu |
| P4 | N4, doğrudan denetimli B, taklit ağacı C ve dondurulmuş PPO D'yi aynı iki öneride karşılaştır. B′ etiket deneyini ekle. | Eşleştirilmiş oyun sonuçları ve genişlemenin potansiyeli |
| P5 | N4+ ile devam koşulunu değerlendir. RL katkısındaki değişim için güç hesabını ve protokolü yaz. | Devam veya durma gerekçesi. **Yeni RL eğitiminden önce dur.** |

## Amaç ve kapsam

Hedefimiz, yalnızca oyun sırasında izin verilen bilgileri kullanarak Türkçe Vikipedi'de hedefe mümkün olduğunca kısa bir rotayla ulaşmak. İkinci neslin ana sorusu **sıralayıcı güçlendiğinde RL’nin ek katkısının nasıl değiştiğidir.** P1–P5 bu sorunun sınanmasına hazırlık olarak iki soruyu ele alır.

1. **Aday üretimi.** Hedefe son iki veya üç tık kala, doğru bağlantıyı sınırlı sayıda öneri arasına daha sık alabilir miyiz?
2. **Karar verme.** Aynı iki bağlantı arasından seçim yaparken PPO, doğrudan optimum adımı öğrenen bir sınıflandırıcıdan veya PPO'yu taklit eden basit bir karar ağacından daha iyi oyun sonuçları üretiyor mu?

### Oturum düzeni ve yetki sınırı

Kodlama, deneyler ve raporlama Claude Code tarafından yalnız yerel bilgisayarda yürütülür. Colab, bulut işlemi, dışa aktarım ve ağdan indirme yoktur. Codex yalnız inceleme kapılarında (09, 11, 15, 18A, 20A ve 21) kodu, raporu ve yerel kayıtları değerlendirir; aradaki oturumlar Claude Code'un testleri ve raporlarıyla ilerler. Oturumlar `nav/v2` dalında yürütülür; bu plan belgesi 09'dan önce commit edilir. Kullanıcı bir sonraki promptu kendisi verir. Bu plan tek başına çalıştırma onayı değildir.

| Paket | Promptlar | İnceleme noktası |
|---|---|---|
| P1 | 09 | Ön kayıt ve henüz onaylanmamış eşikler |
| P2 | 10, 11 | Metin dizini ve son yaklaşma tanısı |
| P3 | 12, 13, 14, 15, koşullu 16, 17, 18A, 18B | Havuzlar, eğitim kayıtları, Bilge, N4+ ve AS6 |
| P4 | 19, 20A, 20B, isteğe bağlı 20C ve 20D | Seçiciler, oyun sonuçları, eylem alanı, ayrı ek çalışmalar |
| P5 | 21 | Nihai karar raporu ve olası v2 protokolü |

**Her prompt sonunda dur.** Süre yetmezse son 5–10 dakikada işi güvenle kapat ve doğrulanmış parçaları koru. Arka planda veya zamanlanmış iş bırakma. Aynı prompt tekrar verildiğinde kaldığın yerden devam et. Yalnız bu oturumun raporunu `docs/3-ikinci-nesil/raporlar/` altında prompt ile aynı dosya adıyla sakla. Raporun başında durum, süre, sonraki inceleme ve varsa engel bulunsun. Kod ve çıktı kimlikleri, komutlar, testler, değişen dosyalar ve kalan işler kaydedilsin.

**Git yalnız okunur.** Hiçbir aşamada dosya hazırlama alanına eklenmez, commit atılmaz, dal değiştirilmez, push veya birleştirme yapılmaz. Yalnızca ilgili dosyaları ve önerilen İngilizce commit mesajını kullanıcıya bildir. Commit kararını ve işlemini kullanıcıya bırak. Commit olmaması sonraki oturumun önünde engel değildir. Yeni PPO eğitimi, teyit ve nihai test bu planın tamamının dışında kalır.

## Başlangıç noktası

| Ölçüm | Sonuç | Kaynak ve anlam |
|---|---:|---|
| Başarı | %81,33 | v1 nihai testi, tüm görevler |
| SPL | 0,5008 | v1 nihai testi, üç tohum ortalaması |
| Optimal@0 | %25,67 | v1 nihai testi, en kısa yolda biten görevler |
| Optimal@1 | %40,53 | v1 nihai testi, en fazla bir fazla tık |
| İlk hatanın kalan uzaklık 2 veya 3'te görülmesi | %87,87 | Seçimde optimum tamamlanamayan oyunlar |
| İki öneriyle erişilebilen tam optimum rota | %38,38 | Seçimde teorik üst sınır |
| İlk 10 ile erişilebilen tam optimum rota | %66,78 | Seçimde teorik üst sınır |

[Resmî v1 sonucu](../2-navigasyon-v1/navigasyon-ppo-nihai-test.md), [rota tanısı](../2-navigasyon-v1/navigasyon-v1-rota-tanisi.md) ve [önceki tanı planı](navigasyon-v1-tani-plani.md) başlangıç kaynaklarıdır. Seçim kümesindeki sınırlar nihai test performansına uygulanmayacak. Yeni karşılaştırmada tüm farklar aynı görevlerde yeniden hesaplanacak.

## Ortak deney kuralları

- **Ortam.** Aynı 29.178 maddelik graf, G1, 100 gerçek tık, geri dönüş ve göz atma yok. Ziyaret edilen sayfalar sıralamadan önce elenir. Hedef bağlantısı görünürse filtrelemeden önce otomatik tıklanır. 100. tıkta hedefe varmak başarıdır.
- **Bilgi.** P1'de kaydedilen rejim sınırları geçerlidir. Politika girdileri, aday üretimi ve yalnız tanı için tutulan alanlar ayrı saklanır. Kalan uzaklığa göre tablolar hazırlanır. Gerçek uzaklığa bakıp uzman değiştiren veya H7'yi açan bir ajan kurulmaz.
- **Geliştirme.** Eğitim hedefleri içinden denetimli modeller için sabit bir örneklem alınır. Başlangıç önerisi 800 eğitim hedefi × 4 katman. Önce mevcut eğitim havuzunun uygunluğu doğrulanır. Kullanılan hedefler, çekiliş tohumu ve hedef bazında iç doğrulama ayrımı koşudan önce kaydedilir. Aynı hedefin görevleri ve tüm rota adımları aynı bölümde kalır. Seçim oyunlarından etiket öğrenilmez veya eşik ayarlanmaz.
- **Ölçüm.** Mevcut seçim kümesindeki 800 hedef × 4 katman = 3.200 görev kullanılır. Katmanlar d₀ = 2, 3, 4, 5+ ve eşit ağırlıklıdır. 5+ için gerçek uzaklık kullanılır. Seçim kümesi önceki çalışmalarda incelendiğinden sonuçların tamamı keşifseldir.
- **Korumalı veriler.** Önceki teyit, nihai test ve arşiv kümeleri açılmaz. Bunları okuyan genel denetim ve üretim komutları çalıştırılmaz. Eski raporlardan yalnız yayımlanmış özetler alınır. Mevcut modeller, kayıtlar ve kullanıcı değişiklikleri korunur.
- **Kayıt.** Koşudan önce aday listeleri, sıra eşitlikleri, model ayarları, amaçlar, hesaplama bütçesi ve karşılaştırma kuralları ayrı bir tarihli kayıtta sabitlenir. Dosya karmaları, sürümler, çalışma süreleri, bellek ve sapmalar raporlanır. Kod, yorumlar ve konsol İngilizce, Markdown raporları Türkçe olur. Büyük çıktılar Git dışında tutulur.

## P1 — v1 kapanışı ve yeniden üretilebilirlik

**Soru:** Yeni sonuçları hangi dondurulmuş referansla ve hangi güvenilir kayıtlarla karşılaştıracağız?

1. Dalı, çalışma ağacını, mevcut değişiklikleri ve cihaz kaynaklarını denetle. Önceki dosyaları topluca biçimlendirme veya kaydetme.
2. N4 ve üç PPO-Full modelinin kimliğini pilot seçim kayıtlarından doğrula. Tohum 0 için 200 bin, tohum 1 ve 2 için 300 bin adımlık kayıtlar korunur.
3. Rota tanısı, koşullu doğruluk, tam rota erişilebilirliği ve SPL ayrıştırmasını kayıtlı seçim çıktılarından doğrula. Uyumlu sonuçlar için oyunları tekrarlama. Eksik testleri ekle.
4. Kısa yol notlarındaki eski durum ifadelerini tarihsel bağlamıyla güncelle. Belge dizinine rota tanısı ve çalışma planı bağlantılarını ekle. Hep Bilge kıyasını pilotun seçim sonucu olarak kaynaklandır.
5. İlk ve sonraki kararların kullanımını, kayıtların görev eşleşmesini ve bilgi sızıntısı önlemlerini test et. Yalnız bu çalışmaya ait değişiklikler için dosya grubu ve İngilizce commit mesajı öner. Git'e yazma.

### P1.1 — Bilgi rejimlerini koşudan önce kaydet

| Rejim | İzin verilen ek bilgi | Kullanım |
|---|---|---|
| R0 · v1 | Mevcut sayfanın girişi, görünen bağlantı başlıkları, hedefin düz metin girişi, v1 yapısal önselleri ve izinli özellikleri | H1–H6 ve P4'ün ana dört ajan karşılaştırması |
| R1 · bulunulan sayfanın tamamı | R0'a ek olarak tıklanıp açılmış mevcut sayfanın tüm görünür metni, bağlantıların konumu ve bağlamı, hedefin ücretsiz girişindeki **giden** bağlantı kimlikleri | H7, H8 ve koşullu N4+ |
| R2 · aday girişleri | Kayıtlı durumlarda adayların girişleriyle yeniden sıralama | Yalnız AS6 tanısı, oyun oynatılmaz |

R1'de bir tıklamanın tam sayfayı açtığı varsayılır. Ek göz atma bedeli yoktur. Aday sayfaların girişleri ve tam metinleri R0 ve R1'de kapalıdır. R1'de hedefin yalnız tanımlanmış giriş bölümü açıktır. Açılmış sayfalardan yeni bir geçmiş belleği oluşturulmaz. Önbellek yalnızca o durumda izinli alanları döndürür. Hedefe bağlantı verenler listesi, graf gömmeleri ve gerçek BFS uzaklıkları politika ve sıralayıcı özelliklerine giremez. Bunlar yalnız etiket veya tanı için kullanılabilir.

**Yön denetimi.** Hedef t, aday v iken hedefin girişinde t → v bağlantısı gözlenebilir. v → t bağlantısı H7'nin saklı etiketidir. Birini diğerinin yerine kullanmak veri sızıntısıdır. İki yönü ayıran sentetik testler yaz. Grafın ters komşuluk listesini özellik üreticisine verme.

**Ön inceleme bulgusu, 18 Aralık.** [Özellik üreticisi](../../src/features.py), [N4 başlık puanlaması](../../src/nav_rankers.py) ve kayıtlı `rankers_v1/C_lambdarank.txt` dosyasının başlığında on özellik doğrulandı. Dört aday başlığı–hedef girişi benzerliği, dört mevcut sayfa girişi–hedef girişi benzerliği, çıkış derecesinin logaritması ve adım sayısı. Hedef girişinde adayın bağlantı olarak geçmesine ait açık bir gösterge yok. Metin benzerlikleri dolaylı bir sinyal taşıyabilir. P1 raporunda bu bulguyu model kimliğiyle birlikte kaydet.

**Metin hazırlığı.** [Düz metin çıkarıcı](../../src/data/wikitext.py) iç bağlantıları görünen yazıya dönüştürüyor ve şablonları kaldırıyor. `texts.tsv` bu ölçüm için tek başına yeterli değil. Yerel 1 Ekim 2026 XML ve yönlendirme dökümlerinden, v1 dosyalarını değiştirmeden, bağlantı kimliğini koruyan ayrı bir dizin üret. P1'de giriş sınırı, boş girişte ilk bölüm kullanımı, yönlendirme, çapa, görünen etiket ve aynı bağlantının tekrarları için eşleme kurallarını dondur. Kullanıcıya görünmeyen yorum, kaynak kodu ve şablon parametrelerini gözlemden çıkar. P3'te tanımlı tek seferlik ayrıştırmayı P2 tablolarından önce tamamla.

**Çıktı:** Doğrulanmış v1 karşılaştırma kayıtları, kısa kapanış notu, test ve sürüm kaydı. Kritik bir model veya görev uyuşmazlığı varsa ilgili kıyas durur. Diğer güvenli işler sürer.

## P2 — Son yaklaşmada kaybın nedenini belirleme

**Soru:** Hedefe iki ve üç tık kala hangi durumda doğru ara bağlantı bulunamıyor?

1. Mevcut rota çıktısını kullan. Eksik özellikleri yalnız gerekli seçim durumlarında yeniden hesapla. Başlangıçtan iki tıklık görevleri daha önceki adımlardan iki tık mesafeye gelenlerden ayır.
2. İlk hatayı, gerçek uzaklığın bir azalmadığı ilk tık olarak koru. Her uzaklıkta riskteki adım sayısını ve ilk hata oranını ver. Hataları ilk 10 dışında, ilk 10 içinde ama iki öneri dışında ve doğru öneri varken yanlış seçim olarak ayır.
3. Hedefin giriş derecesi, doğru bağlantının N4 sırası, Bilge ve TF-IDF benzerliği, bağlantının çıkış derecesi, aday sayısı ve puan farklarını incele. Hedefin giriş derecesi yalnız tanıda kalır. Birden fazla doğru aday varsa tümünü hesaba kat. Eşit puanları ayrıca göster.
4. Bir önceki tık optimum ilerlediği hâlde tercih edilen dalın kısıtlı adaylarla tamamlanamadığı örnekleri ayır. Önceki adımda tamamlanabilir başka dal olup olmadığını sına.
5. Kazanılan kısa rotaları, 10'dan fazla ek tıkla kazanılanları ve kaybedilenleri ayrı göster. Kayıplarda yeterli bütçe varken ulaşılan en yakın uzaklığı ve doğru bağlantının en az bir kez sunulup sunulmadığını ölç. Kayıplara tamamlanmış rota uzunluğu atama.

### P2.1 — Doğru ve yanlış bağlantıların bağlamı

Kaybedilmiş seçim oyunlarında, kalan bütçe en az iki tık ve gerçek kalan uzaklık iki iken **tüm geçerli bağlantıları** incele. Doğru adayın hedefe bağlantısı vardır. Aynı durumdaki diğer adayları karşılaştırma grubu olarak al. Daha önceki optimum rota kaybından bağımsız bu tabloyu, ilk hata tablosundan ayrı göster. Başlangıçta iki tık uzakta olanları sonradan gelenlerden ayır.

- Her iki grup için hedefin girişinde bağlantı olarak geçme oranı, görünür cümle bağlamı, doğrulanmış yalnız şablon kaynağı, ilk göreli konum, bölüm türü ve geçiş sayısını raporla. Çoklu kaynakları ayrıca işaretle.
- Ham vikimetinde bulunmayan bir graf bağlantısını kendiliğinden şablon bağlantısı sayma. Görünür bağlam, doğrulanmış yalnız şablon, diğer doğrulanmış kaynak ve çözülemeyen kaynak kategorilerini ayır. Şablon genişletmesi kanıtlanamıyorsa yalnız şablon oranı için doğrulanmış alt sınırı ve bilinmeyen payını ver.
- Birincil analiz birimi durum–benzersiz aday çiftidir. Tekrarlanan bağlantılar tek aday olarak sayılır. Pay ve paydalarla birlikte durum başına eşit ağırlıklı oranları ve doğru eksi yanlış farkını göster. Doğru veya yanlış adayı olmayan durumları ayrıca say. Konum ve bölüm istatistikleri için kapsamı bildir. Kayıp durumlarıyla sınırlı ilişkilerden nedensel sonuç çıkarma.

**Çıktı:** Kalan uzaklık × hata nedeni tablosu, hedef zorluğu dökümü ve sonraki deneyde sınanacak açıklamalar.

## P3 — Aday üretimini karşılaştırma

**Soru:** Aynı aday sayısında farklı kaynakları birleştirmek doğru bağlantıyı daha sık havuza sokuyor mu?

| Havuz | Tanım | Amaç |
|---|---|---|
| H1 | N4 ilk 10 | Mevcut referans |
| H2 | N4 ilk 20 | Daha geniş aday bütçesi |
| H3 | N4 ilk 50 | Ek kapsamanın ve maliyetin ölçümü |
| H4 | Tüm geçerli bağlantılardan Bilge ilk 10 | Anlamsal sıralama |
| H5 | N4 ve Bilge sıralarından dönüşümlü 10 benzersiz aday | İki kaynağı birleştirme |
| H6 | N4, Bilge ve TF-IDF temsilli A LambdaRank sıralarından dönüşümlü 10 benzersiz aday | Üç kaynağı birleştirme |
| H7 | Tüm geçerli adaylar için hedefe doğrudan bağlantı olasılığına göre ilk 10 | Son yaklaşma, R1 |
| H8 | Bağlantı bağlamıyla puanlanan ilk 10 | Yerel bağlamın katkısı, R1 |
| N4+ | N4'e yararlı yeni özellikler ekleyen LambdaRank ilk 10 | Genişletilmiş sıralayıcı, koşullu R1 |

Dönüşümlü seçimde her kaynaktan tablodaki sırayla henüz eklenmemiş en üst aday alınır. Bağlantılar tükenene veya bütçe dolana kadar devam edilir. Eşitlikte mevcut kararlı sıralama kullanılır. H1, H4, H5, H6 ve çalıştırılan H7, H8, N4+ aynı aday bütçesindedir. R0 ve R1 ayrı tablolarda, aynı ölçütlerle değerlendirilir. Rejimler arası fark ayrıca belirtilir. H2 ve H3 ayrıca raporlanır. En fazla 10 bağlantılı sayfalar ayrılır.

- Aynı kayıtlı durumlarda en az bir optimum bağlantı içeren havuz oranını, bütün optimum bağlantıların ne kadarının kapsandığını ve en iyi doğru adayın sıra dağılımını ayrı ölç. İlk tık, bozulmamış optimum rotalar ve tüm ziyaretler ayrı verilir.
- Tam rota erişilebilirliğini her havuzun kendi dalları üzerinde hesapla. Bir optimum devam yolu bulmak yeterlidir. Ziyaret geçmişi ve adım sayısını koru. Önceki H1–H3 sonuçlarını tanımlar ve kayıtlar eşleşiyorsa kullan. Hesaplama yarıda kalırsa çözülemeyen görevleri erişilemez sayma.
- Temel karşılaştırmayı hedef başına eşleştir. Aday üretim süresi, p95 gecikme ve bellek maliyetini de ver. Teorik kapsamanın oyun başarısına dönüşeceği varsayılmayacak.

### P3.1 — H7 ve H8

**H7.** Eğitim hedeflerinde her geçerli aday için y = 1[d(v,t) = 1] etiketli LightGBM ikili sınıflandırıcısı kur. N4'ün izinli özelliklerine hedefin girişinde t → v bağlantısı bulunması göstergesini ekle. Hedefin girişinden çıkan bağlantıları hedefin tam sayfasındaki bağlantılarla karıştırma. Eğitimde pozitif olmayan durumları ve sınıf dengesini kaydet. Hedef bazlı iç doğrulamada bu göstergeyi çıkaran sürümle farkı ölç. H7, gerçek kalan uzaklık bilinmeden her adımda uygulanır. Uzak adımlardaki gerileme ayrıca raporlanır.

**H8.** Aşağıdaki sırayı izle.

1. P2 için gereken hazırlık olarak 29.178 maddenin vikimetnini bir kez ayrıştır. Sayfa, bölüm, cümle, bağlantı hedefi ve konumu arasındaki bağı sakla. Döküm ve ayrıştırıcı sürümünü kaydet. İçerik önbelleği görev veya hedef etiketi içermesin.
2. Grafın benzersiz yönlü bağlantıları içinde görünür metin bağlamı bulunanların oranını, eşleşmeyenleri, benzersiz cümle ve bölüm sayılarını ver. Madde içindeki bölüm örnekleriyle benzersiz başlık metinlerini ayır. Eksik bağlamı ayrı kodla, bağlantıyı adaylardan silme. Küçük bir eğitim örneğinde elle kontrol et.
3. Önce gömmesiz puanlama yap. H7 ile aynı etiket ve model ailesini kullanarak ek konum, bölüm türü, tekrar sayısı ve bağlam bulunurluğu özelliklerinin katkısını ayır. Hedef girişinde geçme özelliği iki modelde de aynı olsun. Tekrarlarda ilk konum ve sayım, anlamsal puanlarda en yüksek benzerlik gibi birleştirme kurallarını çalışmadan önce sabitle.
4. Bilge ile yalnız eğitim hedeflerinin küçük bir örnekleminde bölüm başlığı ve bağlantı cümlesini hedefin girişiyle karşılaştır. Ayrı iç doğrulama hedeflerinde ilk doğru bağlantının ortalama ters sırası ile ilk 10 kapsamasını gömmesiz H8'e karşı ölç. Aynı örneklemi projede yerel olarak bulunan çok dilli MiniLM ile de göm ve aynı ölçütlerle karşılaştır. Tam veri için koşul, 09'da kullanıcının onayladığı sayısal gömme fayda eşiğidir (önerilen: kalan uzaklık 2'de ortalama ters sırada gömmesiz H8'e göre en az +0,02 ve hedef bazlı %95 alt sınır > 0; ilk 10 kapsamındaki değişimin alt sınırı −1 yüzde puanın altına düşmez). İki model de eşiği geçer ve fark belirsizlik içinde kalırsa daha ucuz olan MiniLM tercih edilir. Koşul sağlanmazsa gömmesiz H8 ile devam et. Aynı cümleyi bir kez göm, float16 sakla. Gerekirse boyut indirgemeyi yalnız eğitim verisinde uyarla. Disk ve bellek ihtiyacını önce hesapla.
5. **GPU gerekiyorsa ve öngörülen toplam GPU süresi bir saati aşıyorsa ilgili işi başlatmadan dur ve kullanıcıya sor.** Bu kontrolü küçük deneme ve tam çalışmadan önce yap. İşleri bölerek süre sınırını aşma. GPU yalnız 15 ve 16 numaralı oturumlarda kullanılabilir. Başka aşamaya otomatik geçme. Bilge bağlamı kullanılmazsa bunu raporla.
6. Hedef girişindeki bağlantı veya bağlam sinyalleri eğitim iç doğrulamasında 09'da onaylanan N4+ kurulum eşiğini sağlarsa (önerilen: kalan uzaklık 2 ve 3'te H7 veya H8'in ilk 10 kapsamı N4'e göre en az +2 yüzde puan, alt sınır > 0) N4+ LambdaRank'i yalnız eğitim hedefleriyle kur. N4'ün aday grupları, dereceleme etiketleri, ayarları ve veri ayrımını mümkün olduğunca eşleştir. Eğitim örnekleri veya kod değişmişse aynı yeni düzenekte ek özellik içermeyen N4 kontrolü de kur. Yeni sinyallerin etkisini eğitim düzeni değişikliğinden ayır. N4 v1 dosyalarını koru.

**Seçim disiplini.** Gömme ve N4+ özellik kararları eğitim iç doğrulamasında verilir. P2 seçim analizinden doğan ek fikirleri sonradan denenmiş olarak kaydet. Tek bir H8 ve varsa tek bir N4+ tarifini seçim karşılaştırmasından önce dondur.

### P3.2 — Aday girişi tanısı ve AS6

R2'de kayıtlı d = 2 ve d = 3 durumlarını sabit tut. Aynı geçerli adaylar üzerinde başlık ve giriş puanlamalarını eşleştir. Kullanılacak metin temsilini, puan ve eşitlik kuralını önce kaydet. Optimum bağlantı ölçütü d(v,t) = d(u,t) − 1. İlk 2 ve ilk 10 için dışarıdan içeri alınan, içeriden dışarı düşen ve yerini koruyan durumları say. Düzelme oranının paydası başlangıçta kaçırılan durumlardır. Net kapsam değişimini tüm durumlarda ayrıca ver. İlk iki sıra, N4 ve Bilge'nin iki önerisiyle karıştırılmaz. Bu ölçüm AS6'ya bağlanır. Oyun, havuz seçimi veya v2 kararı için aday giriş bilgisi kullanılmaz.

**Seçim kuralı önerisi:** Aynı bütçeli yöntemlerde ilk ölçüt tam optimum rota erişilebilirliği, eşitlikte kalan uzaklık 2 ve 3'te eşit ağırlıklı kapsama, yine eşitlikte düşük işlem süresi. H1 dahil tüm sonuçlar gösterilir. Bu kural R0 ve R1'in her birinde uygulanır. N4+ için ayrıca P5 koşulu aranır. H7 veya H8 kazanırsa bu bulgu kendi adıyla raporlanır. Seçim sonucu bağımsız üstünlük iddiasına dönüşmez.

**Çıktı:** Rejimlere göre ayrı aday havuzu tabloları, AS6 tanısı, H8 kapsam ve maliyet raporu, N4+ için devam veya durma gerekçesi.

## P4 — Dört ajan ve eylem alanı

### P4.1 — Aynı seçeneklerle dört ajan

**Soru:** Aynı bilgiyi ve aynı eylemleri kullanan ajanlar arasında uzun vadeli oyun ödülüyle öğrenmenin ek getirisi var mı?

PPO-Full v1 yalnız iki eylem destekler. Bu yüzden dört ajan da H1 içinde aynı iki öneriyi görecek. a0 N4 birincisi, a1 N4 ilk 10 içinde Bilge birincisi. Öneriler aynıysa otomatik ilerlenir. Farklıysa yalnız bu iki öneri arasında seçim yapılır. B, C ve D için aynı 12 serbest gözlem özelliği erişilebilir olur. A kendi N4 sırasını izler.

| Ajan | Karar mekanizması | Öğrenme ve karşılaştırma amacı |
|---|---|---|
| A — N4 | Her anlaşmazlıkta a0 | Dondurulmuş açgözlü referans |
| B — Denetimli seçim | İki öneriden hangisinin optimum ilerleme sağlayacağını tahmin eder | Eğitim hedeflerinde BFS etiketleriyle ikili sınıflandırıcı. Tek adımlı öğrenmeyi sınar |
| C — Karar ağacı | PPO'nun hangi öneriyi seçeceğini tahmin eder | Her dondurulmuş PPO tohumu için küçük bir taklit ağacı. Basit bir kuralın ne kadar performans koruduğunu ölçer |
| D — PPO-Full v1 | Her anlaşmazlıkta dondurulmuş politika | Mevcut üç tohum, deterministik değerlendirme, yeni RL eğitimi yok |

**B ve C'nin hazırlanması**

- Dondurulmuş üç PPO modelinin yalnız eğitim hedeflerinde ürettiği durumlardan ortak bir gözlem bankası oluştur. Uygun mevcut kayıt varsa doğrulayarak kullan. Bölmeyi hedef bazında yap. Çok uzun oyunların ağırlığını sınırlamak için görev başına toplam eğitim ağırlığını eşitle.
- B için yalnız iki öneri farklı ve tam biri kalan uzaklığı bir azaltıyorsa etiket üret. Doğru öneri a1 ise 1, a0 ise 0. İkisi de uygun veya ikisi de uygunsuz durumlar eğitime yanlış etiket olarak girmez. Oyunda tüm anlaşmazlıklarda model karar verir. Başlangıç modeli LightGBM ikili sınıflandırıcı, karar eşiği 0,5 ve eşitlikte a0. Gerçek uzaklık hiçbir gözlemde bulunmaz.
- C için her tohumun kendi eylemlerini, o tohuma ait tüm anlaşmazlıklarda etiket olarak kullan. Önerilen azami derinlik 3. Yalnız PPO'ya uyumu ölçen geçmiş ağaçtan farklı olarak C, oyunları baştan sona kendi kararlarıyla oynayacak. Yeni durumlarda biriken hatalar da ölçülecek.
- Özellikleri, örneklem büyüklüğünü, eğitim tohumlarını ve model ayarlarını seçim oyunlarından önce sabitle. İç doğrulamayı yalnız eğitim hedeflerinde yap. Ağaç kütüphanesi bulunmazsa proje içindeki eşdeğer küçük ağaç uygulamasını değerlendir. Sessizce farklı algoritmaya geçme.

**Oyun karşılaştırması**

A ve D için doğrulanmış seçim kayıtlarını kullan. Mevcut kayıtlar eksiksizse B için 3.200, C'nin üç sürümü için 9.600, B′ için 3.200 yeni oyun gerekir. Toplam 28.800 oyun kaydının 16.000'i yeni olur. Eğitim durumlarını toplamak için gereken oyunlar ve isteğe bağlı kollar bu sayıya dahil değildir. Sabit durumlarda ölçülen doğruluk ile baştan sona oynanan oyunların sonuçlarını ayrı göster.

| Fark | Cevapladığı soru |
|---|---|
| D − B | PPO, aynı seçeneklerle doğrudan denetimli seçime göre ne katıyor? |
| D − C | PPO davranışı basit bir kurala indirgenince ne kadar performans değişiyor? |
| D − A | Bilinen v1 üstünlüğü aynı ölçüm koduyla yeniden elde ediliyor mu? |
| B − A ve C − A | Daha basit yöntemler N4'ü ne ölçüde geçiyor? |

Ana karşılaştırma D − B olacak. D − C aynı tohumla eşleştirilecek. C, PPO'dan öğrenildiği için başarısı PPO olmadan aynı sonucun elde edilebileceğini kanıtlamaz. B'nin öğretim durumları da PPO rotalarından gelir. Bu nedenle sonuçlar seçilen durum dağılımına ve iki önerili oyuna koşulludur.

#### P4.1 ek karşılaştırması — B′

B'nin ana tanımı korunur. B′ aynı özellikler, model ailesi, hedef ayrımı ve başlangıç durumlarıyla iki önerinin kalan uzaklıklarını karşılaştırır. İkisi de optimum ilerleme sağlamıyorsa ancak uzaklıkları farklıysa yakın olanı etiketle. Eşit uzaklıkları eğitimden çıkar ve oranını raporla. Oyunda her anlaşmazlıkta karar ver. B′ − B için ek eğitim örneği sayısını, SPL, başarı ve optimum rota farklarını yaz. Etiket değişikliği eğitim kapsamını da değiştirdiğinden farkı yalnızca etiket kalitesine bağlama. D − B ana karşılaştırması korunur.

### P4.2 — Eylem alanının genişletilmesi

Bu bölümde yalnız aday kapsamı, hesaplama maliyeti ve öğrenilebilirlik incelenir. Dört ajan kıyasına yeni eylem eklenmez.

| Yapı | Adaylar |
|---|---|
| İkili | N4 birincisi ve H1 içinden Bilge birincisi |
| Üçlü | İkiliye N4 ikincisi eklenir |
| Dörtlü | Üçlüye H1 içinden A LambdaRank birincisi eklenir |
| Onlu | H1'in tamamı |
| Yeni havuz | P3 seçim kuralıyla önerilen havuz, H1 ile aynıysa tekrar edilmez |

Uzmanlar aynı adayı önerirse yerine yedek eklenmez. Hazır erişilebilirlik kayıtları korunur. Yeni adayların ulaşılabilir optimum rotaya katkısını, yalnızca yeni önerinin doğru olduğu durum sayısını ve ücretsiz özelliklerle bu durumların ayırt edilebilirliğini ölç. Öğrenilebilirlik için eğitim hedeflerinde aday bazlı basit bir denetimli puanlayıcıyı iç doğrulamayla sınamak mümkündür. Bu tanı modeli dört ajan yarışmasına eklenmez. Sınıf sıklığı ve sabit tercih karşılaştırmaları olmadan öğrenilebilirlik iddiası kurma.

### P4.3 — Yalnız ana karşılaştırmalar bittikten sonra

Önceden ayrılan ek süre kalıyorsa sırasıyla (1) BFS uzmanıyla DAgger seçiciyi, (2) birkaç parametreli bir karar kuralının SPL için CMA-ES ile ayarlanmasını değerlendir. Her ikisi de aynı iki eylemle, yalnız eğitim hedeflerinde öğrenir. DAgger kendi ziyaret ettiği durumlarda uzman etiketi alır. CMA-ES'in arama bütçesi, başlangıçları ve parametreleri önceden kaydedilir. Seçim hedefleri optimizasyona girmez. Bu kollar ana kıyası, P5 teslimini veya duruş noktasını değiştirmez. Süre yetersizse ertelenen işi belirt.

**Çıktı:** Dört ajan için eşleştirilmiş oyun tablosu, ikili ve genişletilmiş eylemlerin karşılaştırması, en fazla bir v2 mimari önerisi.

## P5 — Karar raporu ve olası v2 protokolü

### Ölçütler

Her oyunda S hedefe ulaşma göstergesi, d₀ başlangıçtaki BFS uzaklığı, L otomatik hedef tıkı dahil gerçek tık sayısıdır.

| Rol | Ölçüt |
|---|---|
| Birincil | SPL = ortalama[S × d₀ / max(d₀, L)] |
| Başarı koruması | Ortalama S. v1'e karşı izin verilen azami düşüş önerisi 2 yüzde puan |
| İkincil | Optimal@0 = P(S = 1 ve L = d₀), Optimal@1 = P(S = 1 ve L ≤ d₀ + 1) |
| Rota maliyeti | Kazanılanlarda medyan ve p90 ek tık, ortak kazanılanlarda eşleştirilmiş tık farkı |
| Ağır sapma | Tüm görevlerde kayıp veya 10'dan fazla ek tıkla galibiyet oranı |
| Tanı | Kalan uzaklığa göre ilk hata, koşullu doğruluk, tam rota erişilebilirliği, hedef zorluğu |
| Uygulama | Eğitim süresi, oyun başına süre, karar gecikmesi ve bellek |

Her oyunda başarı ve SPL ayrı hesaplanır. Üç sürümü olan ajanlarda önce görev içi ölçütler ortalanır. Ardından eşleştirilmiş farklar dört katmanda eşit ağırlıkla birleştirilir. Her hedefin dört görevini birlikte örnekleyen eşleştirilmiş bootstrap ile %95 aralıklar, kullanılan tekrar sayısı ve tohum kaydedilir. Eğitim tohumları bağımsız görev olarak sayılmaz. Seçim aralıkları betimseldir. Fark çıkmaması eşdeğerlik kanıtı sayılmaz.

### v2 önerisi — Sıralayıcı güçlendiğinde RL'nin katkısı nasıl değişiyor?

P5 yalnız tasarımı ve devam kararını teslim eder. Aşağıdaki deney P1–P5 içinde çalıştırılmaz.

**Önerilen geçiş kuralı, henüz onaylanmadı.** P1'de sonuçları görmeden önce “belirgin” sözcüğünü sayısallaştır. Ana ölçü olarak iki eylemle tam optimum rota erişilebilirliğini kullan. Her sıralayıcı kendi birincisini ve kendi ilk 10'u içindeki Bilge birincisini sunar. N4+ eksi N4 farkının en az +2 yüzde puan olması ve hedef bazında eşleştirilmiş %95 aralığın alt sınırının sıfırın üzerinde olması önerilir. Bu büyüklük 3.200 görevde net 64 ek erişilebilir rota demektir. Geliştirme kararıdır, bağımsız bir üstünlük testi sayılmaz. İlk 10 erişilebilirliği ve son yaklaşma kapsamı ayrıca verilir. İkincil ölçüm olarak açgözlü N4+ seçim kümesinde oynatılır ve açgözlü N4 ile SPL, başarı, Optimal@0 ve Optimal@1 üzerinden karşılaştırılır; bu ölçüm karar kuralı değildir, erişilebilirlik ile oyun sonucunun aynı yönde olup olmadığını gösterir. N4+ üretilemezse veya koşulu sağlamazsa v2 PPO eğitimi önerilmez. Sonuç gerekçesiyle raporlanır.

| Sıralayıcı | Açgözlü | Denetimli seçici | RL |
|---|---|---|---|
| N4 | N4 birincisi | B, N4 önerileriyle | PPO, N4 önerileriyle |
| N4+ | N4+ birincisi | B, N4+ önerileriyle | PPO, N4+ önerileriyle |

İki satırda da aynı eğitim görevleri, tohumlar, iki eylem tanımı, 12 gözlem alanı, ödül, γ = 1, tık ve eğitim bütçesi, kayıt seçimi ve değerlendirme kullanılır. B ve PPO her sıralayıcı için kendi önerileriyle eğitilir. N4 kolunda v1 kayıtları ancak tüm koşullar eşleşiyorsa kullanılabilir. Aksi hâlde iki kol aynı protokolle yeniden eğitilir. Puan ölçeği uyumu eğitimde denetlenir. Bağlam yalnız sıralayıcı üzerinden yansır. R0 ve R1 farklı bilgi içerdiği için satırlar arası fark, ek bilgi içeren sıralayıcının birlikte etkisini gösterir. Salt model mimarisine atfedilmez.

Her sıralayıcı R için **G(R) = SPL(PPO, R) − SPL(B, R)** hesaplanır. Ana etkileşim **I = G(N4+) − G(N4)** olarak önerilir. I pozitifse B'ye göre RL farkı büyür, negatifse küçülür. Aynı hesabı açgözlüye karşı ikincil olarak ver. İki ayrı anlamlılık sonucunu karşılaştırmak yerine farkların farkını aynı görevlerde doğrudan sınayacak güç ve belirsizlik hesabı yap. Her satırdaki mutlak başarı ve SPL sonuçlarını da göster. RL farkının küçülmesi toplam performansın düşmesini gerektirmez.

### Karar dalları

- **B, D'ye yakınsa veya öndeyse** denetimli seçimi güçlü referans olarak koru. Yeni PPO'nun çözmesi beklenen ek sorunu somutlaştırmadan eğitim önerme.
- **C, D'nin performansını koruyorsa** uygulamada daha küçük modeli değerlendirmeye al. Taklit ağacının PPO'ya bağımlılığını raporla.
- **D, B ve C'yi istikrarlı biçimde geçiyorsa** N4+ koşulu da sağlandığında aynı iki eylemli v2 tasarımını öncele. Eylem genişlemesini ayrı bir sonraki çalışma olarak tut.
- **Aday kaynağı baskın sorunsa** hangi kaynağın erişilebilirliği yükselttiğini ve bunun yeni bilgi gerektirip gerektirmediğini raporla. Ödül, bellek ve eylem sayısını aynı anda değiştirme.
- **Açık bir gelişme alanı yoksa** v1 ile araştırma hattını kapatmak ve uygulamaya geçmek geçerli sonuçtur.

### Yeni eğitim öncesindeki teslim

Koşulu sağlarsa önerilen tek v2 deneyinin eylemleri, gözlemi, ödülü, eğitim bütçesi, model seçimi, güçlü referansı ve durdurma koşulları yazılacak. v1 ile süreklilik için öncelik mevcut ödül, γ = 1 ve aynı tık bütçesini korumak. Referanslar v1 ve uygun en güçlü denetimli ajan olacak. Yeni bir doğrulayıcı deney için daha önce kullanılmamış hedeflerin yeterliliği, veri ayrımı ve ortak güç hesabı değerlendirilecek. Hedef sayısı yetersizse yeni graf sürümü veya açıkça belirtilen daha sınırlı genelleme iddiası önerilecek.

Yeni sistemin mutlak performansı için ayrıca önerilen koşul, v1'e karşı ΔSPL için iki taraflı %95 aralığın alt sınırının 0'ı aşması ve başarı farkı alt sınırının −0,02'nin altında kalmamasıdır. Bu koşul, RL katkısındaki değişimi ölçen I için karar kuralı değildir. I için iki yönlü hipotez, anlamlı etki büyüklüğü, örneklem ve hata düzeyi koşudan önce sabitlenir. Rakipler ve ikincil sınamaların çoklu karşılaştırma yöntemi önceden belirlenecek. Güç hesabı farklı etki büyüklükleri, başarı değişimleri ve hedefler arası değişkenlik için yapılacak. Bu aşamada yeni teyit veya test kümesi çekilmeyecek, kilitlenmeyecek veya açılmayacak.

Araştırma hedefleri %85 başarı, 0,55 SPL, %32 Optimal@0 ve %50 Optimal@1. Bunlar yön gösterir. Geçiş kararı, yeni protokolde önceden belirlenen göreli ölçütlere dayanır. Wikispeedia'da insan görevleriyle karşılaştırma ileriki bir çalışmadır ve bu plana dahil değildir.

## Süre ve kaynak planı

### Başlangıçtaki toplu süre tahmini

Bu tablo ilk planın tek akışlı hesabıdır. Günlük planlamada kısa oturumların tahminleri geçerlidir. Aşağıdaki süreleri oturumların toplamına yeniden ekleme.

18 Aralık tahminleri mevcut makinede bir veya iki işçiyle, ağır aşamalar sırayla ve mevcut kayıtlar yeniden kullanılabildiği varsayımıyla verilmiştir. İlk sütun otomatik hesaplama süresidir. İkinci sütun bu süreyi ve kodlama, test, hata incelemesi, belge yazımı gibi işleri birlikte kapsar. İki sütun toplanmaz. Kullanıcı yanıtı beklenen süreler hariçtir.

| Paket | Hesaplama | Uçtan uca | Dahil olan başlıca işler |
|---|---:|---:|---|
| P1 | 5–10 dk | 20–40 dk | Kayıt ve model kimliği, testler, kısa kaynak ölçümü ve ön kayıt |
| P2 | 20–55 dk | 60–120 dk | 29.178 madde için tek geçişli XML ayrıştırma, bağlantı dizini, kapsam ve hata analizi |
| P3 | 65–155 dk | 120–240 dk | H1–H6, H7, gömmesiz H8, küçük Bilge denemesi uygunsa bu deneme, AS6 ve yeni havuzların optimum dal taraması |
| P4 | 40–100 dk | 75–150 dk | Eğitim durumlarını toplama, B, C ve B′, 16.000 yeni seçim oyunu ve eylem analizi |
| P5 | 5–15 dk | 30–50 dk | Eşleştirilmiş belirsizlik, etkileşim için güç senaryoları, karar raporu |
| **Toplam** | **135–335 dk** | **305–600 dk** | **Yaklaşık 5–10 saat** |

Bunlar iş planlama aralıklarıdır. XML bağlam ayrıştırma, yeni havuzlar ve yeni seçiciler için henüz doğrudan süre ölçülmedi. P2'ye yazılan tek seferlik dizin P3'te yeniden üretilmez. P4 için eğitim hedeflerindeki gözlem üretimi ile seçim oyunları ayrı tutulur. N4+ koşulu sağlanırsa aşağıdaki ek süre gerekir.

### Sürenin dayanakları

| Bu bilgisayarda daha önce ölçülen iş | Süre ve çıkarım |
|---|---|
| [PPO teyidi](../2-navigasyon-v1/navigasyon-ppo-teyit.md), 12.800 oyun | 2 işçiyle 889,6 sn. Python süreçlerinin toplam çalışma belleği yaklaşık 1,65 GB. |
| [PPO nihai testi](../2-navigasyon-v1/navigasyon-ppo-nihai-test.md), 60.000 oyun | 2 işçiyle 4.424 sn. İki geçmiş koşunun hızında 16.000 yeni seçim oyunu yaklaşık 19–20 dk sürer. Yeni ajanların rota boyu ve puanlama maliyeti farklı olabilir. |
| [Rota tanısı](../2-navigasyon-v1/navigasyon-v1-rota-tanisi.md) | Kayıtlı rota kontrolü 567 sn, iç içe aday gruplarında erişilebilirlik 211 sn. Yeni bağımsız havuzlarda bu taramayı paylaşmak her zaman mümkün olmayabilir. |
| [Sekiz sıralayıcı](../2-navigasyon-v1/navigasyon-tani.md) | Önceki model grubu 1.208 sn sürdü. Yeni bağlam çıkarımı ve ek özellikler bu ölçümün dışındadır. |
| [Bilge gömmeleri](../1-bilgi-maliyetli/asama3-kapi.md) | 29.178 başlık 95 sn, aynı sayıda giriş 592 sn. Yaklaşık 307 kısa veya 49 daha uzun metin/sn. Bağlam metinlerinin gerçek hızı örneklemde ölçülecek. |

### Koşullu ve isteğe bağlı işler

- **N4+** için koşul sağlanırsa özellik birleştirme, eğitim, gerekiyorsa eşlenmiş N4 kontrolü ve erişilebilirlik için **30–90 dk ek** ayır. Böylece tam bağlam gömmeleri ve isteğe bağlı kollar hariç toplam **yaklaşık 5,5–11,5 saat** olur.
- **Tam Bilge bağlamı** için önce benzersiz cümle ve bölüm başlığı sayısını bul. Yalnız iç doğrulamada yarar gösterirse tam gömmeyi değerlendir. Aşağıdaki süreler GPU'da yalnız vektör üretimine ait örneklerdir. Tam gömme kullanılırsa veri aktarımı, puanların birleştirilmesi ve H8'i tekrar değerlendirmek için ayrıca yaklaşık 15–45 dk ayır. Model yükleme ve örneklemde üretilmiş vektörlerin yeniden kullanımı tahminde dikkate alınır.
- **DAgger ve CMA-ES** ana işlerden sonra, yalnız ayrılmış zaman kalırsa bu sırayla ele alınır. Planlama için önerilen ek süre tavanları sırasıyla 60 ve 120 dk. Bunlar tamamlanma tahmini değildir. Ön ölçümde tam karşılaştırma bütçeye sığmıyorsa yöntem ertelenir. P5'in zamanı korunur.
- **Yeni PPO eğitimi, teyit ve nihai test** süreye dahil değildir. P5'te yalnız protokol ve kaynak önerisi hazırlanır.

### Bilge için GPU ve depolama hesabı

Bir 2.048 boyutlu float16 vektör 4.096 bayt tutar. Aşağıda N, tekrarlardan arındırılmış cümle ve bölüm başlıklarının toplamıdır. Satırlar senaryodur. Gerçek N henüz bilinmiyor. İki süre sütunu eski başlık ve giriş hızlarından elde edilen karşılaştırma değerleridir. Kesin alt ve üst sınır sayılmaz.

| Örnek N | Vektör dosyası | Başlık hızında | Giriş hızında |
|---:|---:|---:|---:|
| 100.000 | 0,38 GiB | 5 dk | 34 dk |
| 500.000 | 1,91 GiB | 27 dk | 2 sa 49 dk |
| 1.000.000 | 3,81 GiB | 54 dk | 5 sa 38 dk |

**GPU onayı.** P1'de küçük denemenin öngörülen süresini, sonra P3'te örneklem dahil toplam GPU süresini kontrol et. Toplam bir saati aşacaksa ilgili çalışmayı başlatmadan dur ve onay iste. Tahmin aralığı bir saat eşiğini aşıyorsa belirsizliği bildir, tam işi otomatik başlatma. Kullanılmış süreyi toplamdan düşerek sınırı yeniden başlatma. Gömmesiz bağımsız işlere devam et.

### Yerel kaynaklar ve çalışma sırası

| Kaynak | 18 Aralık'ta gözlenen | Önerilen kullanım |
|---|---|---|
| CPU | Intel Core i7-12700H, 20 mantıksal işlemci | Başlangıçta 1 işçi. Bellek ölçümüne göre 2 işçi. Ağır işlemleri aynı anda başlatma. |
| RAM | 15,71 GiB toplam, kontrol anında 2,58 GiB kullanılabilir | Rahat çalışma için 5–6 GiB kullanılabilir bellek hedefle. Mevcut düşük boşlukta tek işçiyle küçük parçalar kullan. Bellek baskısı artarsa parça ve işçi sayısını azalt. |
| GPU | RTX 3060 Laptop, 6.144 MiB VRAM, kontrol anında 5.992 MiB boş | Yalnız Bilge metin kodlaması. Önceki bf16 modeli kullan. Önce küçük gruplarla başla, ölçüme göre yükselt. GPU kapasitesi sabit, kullanılabilir alan değişkendir. |
| C sürücüsü | Yaklaşık 174 GiB boş | Geçici dosyalar, dizin, aday özellikleri, model ve günlükler için başlangıçta 10–15 GiB ayır. Tam gömme düşünülüyorsa 20–30 GiB çalışma payı önerilir. Gerçek N'ye göre yeniden hesapla. |
| Girdi ve ağ | Sıkıştırılmış XML 1,06 GB, yerel Bilge ağırlıkları 2,54 GB | Ana girdiler yerelde. Modeli veya dökümü tekrar indirmek, bulut GPU kiralamak ya da ücretli API çağırmak planlanmıyor. |

Disk ve RAM rakamları kullanım hedefidir, ölçülmüş tepe gereksinimi değildir. XML'i akış halinde işle, metin ve bağlantı dizinlerini parçalı yaz. Mevcut Bilge hesaplama kodu float32 çıktı üretiyor. Yeni bağlam önbelleğinde her parçayı normalizasyondan sonra float16'ya dönüştür ve diske yaz. Tüm gömmeleri float32 olarak aynı anda RAM'e alma. Bir milyon vektörün tek float32 kopyası yaklaşık 7,63 GiB tutar.

### İlk kaynak kontrolü ve teslim

Uygulama onayından sonra ilk 20–40 dakikalık P1 çalışmasında donanım durumunu yenile. Küçük eğitim örnekleminde XML okuma, özellik üretimi ve karar süresini ayrı ölç. Tam istatistikler P2'de, gömme hızı P3'te belli olunca kalan süreyi güncelle. Önceden belirlenen görev ve tohum sayıları korunur. P1, P2 ve P3 çıktılarını doğrulanabilir ara kayıtlarla sakla. Uzun işlerin kesilmesi halinde tamamlanmış kayıtları tekrarlama.

Son teslimde tek bir ana Türkçe karar raporu, destekleyici tablolar, yeniden üretim komutları, kayıt yolları, test sonuçları ve ölçülen kaynak kullanımını sun. **P5 tamamlandığında yeni RL eğitiminden önce dur.**
