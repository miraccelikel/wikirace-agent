# PPO v1 hangi adımda en kısa rotayı kaybediyor?

17 Aralık 2026 · [Tanı planı](../arsiv/navigasyon-v1-tani-plani.md) · [Pilot](navigasyon-ppo-pilot.md)

**Seçim kümesinde iki öneriyle tam optimum bir rota yalnızca 1.228 / 3.200 görevde mümkün.** Üç PPO tohumu ortalama 837 görevde optimuma ulaştı. Optimum tamamlanamayan 2.363 görevin 1.972'sinde (%83,45) iki öneri arasında kusursuz karar veren bir politika bile optimumu yakalayamazdı. Bu sonuç başarısız oyunlara özel değildir. Kazanılıp gereğinden uzun süren oyunlar da bu paydada.

## 1. İlk hatanın gerçekleştiği uzaklık

**İlk hataların %87,87'si hedefe iki veya üç tık kala gerçekleşti.** İki tık tek başına %49,77. Bu aşamada sadece aday sayısı sorununu görmek yeterli değil. Üç tık kala da ilk 10 içindeki uygun bağlantıların iki öneriye girememesi belirgin.

Üç tohumun 9.600 oyun kaydını topladık. Her oyun en fazla bir ilk hata verir. Önceki bütün tıkları optimum olan bir sayfada, seçilen bağlantı gerçek kalan uzaklığı bir azaltmazsa optimum rota ilk kez kaybedilmiş olur. Anlaşmalı tıklamalar dahil, otomatik hedef tıkı hariç. 5+ grubunda bir oyun farklı uzaklıklarda birden fazla adım sağlayabilir. Hata oranının paydası o uzaklığa kadar optimum kalmış adımlardır.

| Kalan uzaklık | Riskteki adım | İlk hata | Hata oranı | İlk 10 dışında | İki öneri dışında, ilk 10 içinde | Yanlış seçim |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 6.039 | 3.528 | %58,42 | 1.792 | 1.238 | 498 |
| 3 | 6.340 | 2.701 | %42,60 | 998 | 1.160 | 543 |
| 4 | 4.713 | 773 | %16,40 | 140 | 371 | 262 |
| 5+ | 2.433 | 87 | %3,58 | 12 | 27 | 48 |
| Genel | 19.525 | 7.089 | %36,31 | 2.942 | 2.796 | 1.351 |

İki tık kala 3.528 hatanın 3.030'unda (%85,88) iki öneriden hiçbiri uygun değildi. Üç tık kala 2.701 hatanın 2.158'inde aynı sorun var. İki ve üç tık birlikte ele alındığında bu pay %83,29. Bu sınıflandırma mevcut sayfadaki seçeneklere dayanıyor. Daha önce başka bir optimum dalın seçilebilmiş olması mümkündür.

| Başlangıç uzaklığı | Hatasız biçimde iki tık kalmış | Burada ilk hata | Hata oranı |
|---|---:|---:|---:|
| 2 | 2.400 | 1.644 | %68,50 |
| 3 | 1.300 | 660 | %50,77 |
| 4 | 1.225 | 627 | %51,18 |
| 5+ | 1.114 | 597 | %53,59 |

Başlangıçta iki tık uzaktaki görevleri çıkarınca da iki tık kalmış 3.639 rotadan 1.884'ü burada bozuluyor (%51,77). Bunların 1.021'inde ilk 10'da uygun bağlantı yok, 611'inde uygun aday iki öneriye girmiyor, 252'sinde PPO yanlış seçiyor. Bu 1.884 hata, ilk tıktan sonraki 3.894 ilk hatanın %48,38'idir. İki tık tek başına çoğunluk oluşturmuyor. Uzaklık grupları önceki adımları geçmiş farklı oyunlardan oluştuğu için farklar nedensel bir uzaklık etkisi olarak yorumlanamaz.

## 2. PPO gerçekten seçim yaptığında ne kadar doğru?

İki öneri ayrı ve yalnızca biri BFS uzaklığını bir azaltıyorsa bu kararı saydık. N4 her seferinde sıralama birincisini, Bilge aynı ilk 10 içinde hedefin girişine en benzer başlığı seçer. İki kural da PPO'nun gördüğü **aynı durumlarda** puanlandı. Bunlar bağımsız ajanların kendi rotalarındaki sonuçları değildir.

Önceki %91,59, iki öneriden en az birinin uygun olduğu 2.331 başlangıçta doğru yönde atılan 2.135 tıkın oranıydı. Bunların 1.534'ünde iki öneri de optimum ilerleme sağlıyor. Bu sayı anlaşmaları da içeriyor. Ayırt edici 797 başlangıçta PPO'nun doğru seçim sayıları 604, 602 ve 597. Ortalama 601 / 797, yani **%75,41**.

| İlk tıkta kalan uzaklık | Ayırt edici görev | N4 | Bilge | PPO |
|---|---:|---:|---:|---:|
| 2 | 210 | %26,19 | %73,81 | %60,95 |
| 3 | 286 | %82,87 | %17,13 | %80,54 |
| 4 | 235 | %86,81 | %13,19 | %81,13 |
| 5+ | 66 | %95,45 | %4,55 | %78,79 |
| Toplam | 797 | %70,14 | %29,86 | %75,41 |

PPO iki sabit kuralı genel ortalamada geçiyor. Her uzaklıkta o katmanın daha iyi kuralının gerisinde kalıyor. Hangi kuralın avantajlı olduğu d = 2 ile d ≥ 3 arasında değişiyor. Ajan gerçek uzaklığı görmediği için bu tablo doğrudan uygulanabilir bir karar kuralı sunmuyor.

### Tüm kararlar

| Kalan uzaklık | Karar sayısı | N4 | Bilge | PPO |
|---|---:|---:|---:|---:|
| 2 | 5.820 | %41,56 | %58,44 | %61,87 |
| 3 | 23.698 | %69,08 | %30,92 | %47,32 |
| 4 | 21.384 | %74,83 | %25,17 | %44,20 |
| 5+ | 3.364 | %77,05 | %22,95 | %46,85 |
| Genel | 54.266 | %68,89 | %31,11 | %47,62 |

Uzun süren bir oyun bu tabloda çok sayıda satır üretebilir. Karar başına hesaplandığında PPO %47,62 ile N4'ün altında. Ayırt edici karar içeren 8.044 oyun-tohum kaydının her birinde önce doğruluğu hesaplayıp her kayda eşit ağırlık verince sıralama değişiyor. PPO %65,27, N4 %59,57, Bilge %40,43. Ayırt edici karar içermeyen kayıtları bu ortalamaya eklemedik. Üç tohumda karar başına PPO oranları %46,48, %47,81 ve %48,62.

### Optimum henüz kaybedilmemişken

| Kalan uzaklık | Karar sayısı | N4 | Bilge | PPO |
|---|---:|---:|---:|---:|
| 2 | 1.494 | %31,66 | %68,34 | %66,67 |
| 3 | 2.214 | %81,17 | %18,83 | %75,47 |
| 4 | 1.415 | %88,20 | %11,80 | %81,48 |
| 5+ | 204 | %94,12 | %5,88 | %76,47 |
| Genel | 5.327 | %69,65 | %30,35 | %74,64 |

Bu alt küme en kısa yolu koruma sorusuna doğrudan karşılık verir. Her katmanda daha iyi uzmanı seçen bir kural, gerçek uzaklığı kullanırsa bilgi sınırını ihlal eder. Aynı oyunun devamında yapılan seçimlerle bu tabloyu karıştırmamak gerekir. Tüm kararlarda ilerleme, daha önce ziyaret edilmiş bir sayfaya dönmeyi gerektirebilecek küresel BFS uzaklığına göre tanımlıdır. Bu nedenle her yerel ilerleme ölçümü daha iyi oyun sonu anlamına gelmez.

## 3. Bütün rota boyunca aday kısıtının etkisi

Her hücrede en az bir tam optimum yolun erişilebildiği görev sayısı var. Katman başına 800, toplam 3.200 görev. Aday kümeleri iç içe. İkili grup N4 birincisi ve N4 ilk 10 içindeki Bilge birincisi. Üçlüye N4 ikincisi, dörtlüye aynı ilk 10 içindeki TF-IDF temsilli A LambdaRank birincisi eklendi. Aynı öneri iki kez gelirse yerine yeni aday konmadı.

| İzin verilen öneriler | d₀ = 2 | 3 | 4 | 5+ | Toplam | Optimum üst sınırı |
|---|---:|---:|---:|---:|---:|---:|
| İkili | 334 | 259 | 316 | 319 | 1.228 | %38,38 |
| Üçlü | 374 | 302 | 383 | 409 | 1.468 | %45,88 |
| Dörtlü | 376 | 312 | 389 | 417 | 1.494 | %46,69 |
| N4 ilk 10 | 543 | 484 | 534 | 576 | 2.137 | %66,78 |
| N4 ilk 20 | 632 | 578 | 608 | 673 | 2.491 | %77,84 |
| N4 ilk 50 | 725 | 681 | 704 | 745 | 2.855 | %89,22 |
| Tüm bağlantılar | 800 | 800 | 800 | 800 | 3.200 | %100 |

Başlangıçta doğru tıkın mevcut olması ile bütün doğru tıkların ardışık olarak erişilebilmesi farklı ölçüler. İkili grubun ilk tık kapsamı %72,84 iken tam rota kapsamı %38,38. d₀ = 5+ için 792 başlangıçta uygun bir ilk tık var, 319'unda optimum bir yol tamamlanabiliyor.

**Yöntem.** Gerçek uzaklığı bir azaltan her dal olasıdır. Her bağlantının maliyetini o bağlantıyı içeren en dar grubun sırası olarak tanımladık. Bir yolun gerektirdiği grup, yol üzerindeki en geniş gereksinimdir. Tüm optimum yollar arasından bu değerin en küçüğünü bulduk. Daha iyi bir sonuç veremeyecek dallar elendi. Adımlar ve ziyaret geçmişi dal bazında korundu, ziyaret edilenler sıralamadan önce elendi. Hedef görünüyorsa doğrudan tıklandı. Tüm bağlantılar satırı güçlü bağlı graftaki BFS tanımından gelir. Gerçek uzaklık yalnızca tanıda kullanıldı.

**Tam rota için birbirini dışlayan üç durum** (ortalama 2.363 kaçırılmış optimum üzerinden)

| Durum | Görev | Pay |
|---|---:|---:|
| N4 ilk 10 ile bile tam optimum rota yok | 1.063 | %44,99 |
| İlk 10 ile mümkün, iki öneriyle mümkün değil | 909 | %38,47 |
| İki öneriyle mümkün, PPO optimum tamamlayamadı | 391 | %16,55 |

Bu ayrım, ilk hatanın gözlendiği adımdan farklı bir soruyu cevaplar. Örneğin bir ajan iki uygun ilk adımdan yalnızca birinin tam optimum yola izin verdiği durumda, öbürünü seçip daha sonra aday yetersizliği yaşayabilir. Bu nedenle son hatanın sınıfını tek başına neden olarak yorumlamıyoruz. Tablodaki ek erişim, öğrenilebilir kazanç garantisi vermez.

## 4. Davranış kontrolleri

[Pilotta](navigasyon-ppo-pilot.md) hep Bilge, seçim kümesinde %82,00 başarı, 0,4431 SPL ve %17,03 optimum rota elde etmişti. Bu sonuç tekrar oynatılmadı. Nihai test için hep Bilge karşılaştırması yok.

Aşağıdaki iki ek kontrol **aynı kayıtlı PPO durumlarında** tek adım doğruluğunu ölçer. Her tohumun kendi a1 sıklığıyla bağımsız rastgele eylemler üretildi. İkinci kontrolde ilk tık ve diğer tıklar ayrı tutularak tüm anlaşmazlıkların kayıtlı eylemleri kendi grubu içinde karıştırıldı. Sabit, deterministik ve belleksiz politika için bu işlem gözlem satırlarını bütün olarak permüte edip aynı modele vermeye eşdeğerdir. Eşleştirme ve permütasyon uygunluk etiketini kullanmadan önce yapıldı. Her tohumda bir çekiliş kullanıldı. Bu kontrollerde yeni rotalar oynatılmadı. SPL katkısı veya belirli bir özelliğin nedensel etkisi ölçülmedi.

| Durum | Gerçek PPO | Aynı a1 oranıyla rastgele | İlk tık ve sonrası ayrı karıştırma |
|---|---:|---:|---:|
| İlk tık | %75,41 | %43,91 | %56,96 |
| Optimum rotadayken | %74,64 | %43,27 | %49,09 |
| Tüm adımlar | %47,62 | %42,57 | %42,93 |

**Karar ağacıyla davranış özeti.** Bu ek incelemede ilk ayrım ilk tık ile devamı. Her dalda N4'ün iki öneri için verdiği puan farkı bir eşiğin altındaysa veya eşiğe eşitse Bilge, üstündeyse N4 seçiliyor. Eşik, dört hedef grubunda PPO'nun eylemine uyumu en yükseğe çıkaracak şekilde hesaplandı, beşinci grupta ölçüldü. Beş grup dönüşümlü kullanıldı. BFS etiketi veya oyun sonucu kullanılmadı. Bu küçük ağaç yalnızca davranışı betimliyor.

| Tohum | İlk tıkta uyum | İlk tıkta çoğunluk kuralı | Sonraki uyum | Sonraki çoğunluk kuralı |
|---|---:|---:|---:|---:|
| 0 | %94,20 | %72,50 | %83,88 | %76,25 |
| 1 | %93,02 | %63,75 | %81,83 | %72,40 |
| 2 | %91,58 | %67,17 | %71,19 | %64,06 |

İlk tıkta puan farkı PPO davranışının önemli kısmını açıklıyor. Devamında uyum azalıyor. Bu oranlar PPO'nun doğru karar oranı değildir.

## 5. SPL kazancının anlamı

PPO ve N4 için aynı görevde SPL farkına Δᵢ, iki ajanın da kazandığı görev göstergesine Cᵢ diyelim. Her tohum ve görev eşleşmesinde hesapladığımız özdeşlik

**ortalama(Δ) = ortalama(C × Δ) + ortalama((1 − C) × Δ)**

İki terimde de payda bütün eşleşmelerdir. İlk terim ortak galibiyetlerdeki rota verimliliği farkını, ikinci terim tek taraflı galibiyetlerin net SPL katkısını verir. Ortak kayıplar sıfırdır. Bu ayrımda çarpanları sırayla değiştirmiyoruz. Dolayısıyla bir sıra tercihi yok. Başarı ile rota kalitesi arasında nedensel ayrıştırma iddiası taşımıyor. İkinci terim yalnızca başarı oranı farkı değildir, tek taraflı galibiyetlerin yollarına da bağlıdır.

| Aşama | ΔSPL | Ortak kazanç katkısı | Tek taraflı net katkı | Ortakların payı |
|---|---:|---:|---:|---:|
| Seçim | 0,064360 | 0,052408 | 0,011952 | %81,43 |
| Teyit | 0,063043 | 0,051861 | 0,011182 | %82,26 |
| Nihai test | 0,060241 | 0,049158 | 0,011083 | %81,60 |

Seçim satırı görev kimliğiyle yeniden eşleştirildi. Diğer iki satır, önceki incelemede tamamlanmış sonuçlardan hesaplanmış betimsel değerlerdir. Bu tanıda teyit ve test kayıtları tekrar açılmadı. Bu ek hesap, önceden kaydedilmiş bir hipotez sınaması değildir.

## 6. Öneri ve sınırlar

**Öncelik, mevcut bilgiyle son iki ve üç adımda doğru bağlantıyı adaylar arasına sokmak.** İlk denetim için N4 ikincisini eklemek tam rota kapsamını 240 görev artırıyor. Belirlenen TF-IDF önerisi bunun üzerine 26 görev ekliyor. İlk 10'u genişletme ve ilk 10 içinden daha çeşitli öneri seçme etkileri ayrı tutulmalı. İki öneriyle erişilebilir %38,38'lik sınırın içinde bile 391 görevlik alan var. Politikayı iyileştirme seçeneği açık kalıyor.

- İki öneriyle tamamlanabilen fakat kaçırılan 1.173 oyun-tohum kaydında ilk hatanın 777'si yanlış seçim. Kalan 396'sında bir önceki optimum dal farklı seçilseydi erişilebilecek bir devam yolu var. Bu bulgu, tek adımda doğru görünen tüm hamlelerin eşdeğer olmadığını gösteriyor.
- Hedefin gelen bağlantılarını açmak iki tık kalmış bir sayfada doğru ara maddeyi doğrudan belirleyebilir. Bu bilgi v1'de kapalıdır. Denenecekse ayrı bir bilgi rejiminde ve kendi referanslarıyla ölçülmeli. Gerçek kalan uzaklık da politika girdisi olamaz.
- Sonraki çalışma için önce sadece geliştirme verisinde aday önerilerini karşılaştırmayı, model ve eylem alanı kararını bundan sonra vermeyi öneriyorum. Yeni protokolde v1'e karşı SPL ve başarı koruması, önceden belirlenmiş Optimal@0 ve Optimal@1 ile birlikte değerlendirilmelidir. Yeni bağımsız değerlendirme planı ve güç hesabı gereklidir.
- Bu analiz seçime özgü ve keşifseldir. 9.600 oyun aynı 3.200 görevin üç modelle oynanmasıdır. Oyunlar, adımlar veya tohumlar bağımsız örnekler sayılmadı. Önceki teyit ve nihai test yeniden kullanılamaz.

### Yeniden üretim

Proje kökünden, mevcut verilerle ve sanal ortam etkinken aşağıdaki komutlar kullanılabilir. İlk ikisi mevcut çıktıların üzerine yazmaz. Sonuncusu yalnız kayıtlı verileri okur.

```powershell
python src/nav_route_audit.py --workers 2
python src/nav_route_limits.py --workers 1
python src/nav_route_report.py
```

Kayıtlar `data/interim/trwiki/20261001/nav/route_audit_v1/` içinde. Rota kontrolü 567 saniye, erişilebilirlik hesabı 211 saniye sürdü. Kaydedilmiş her politika kararındaki Bilge sırası ve puan farkı, oyunların karar sayıları, galibiyetleri, tık sayıları ve optimum göstergeleri doğrulandı. PPO tekrar eğitilmedi. İlk tık ve katman sayıları kayıtlarla uyuştu.
