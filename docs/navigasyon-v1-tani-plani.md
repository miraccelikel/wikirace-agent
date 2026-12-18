# PPO v1 için seçim kümesi tanı planı

17 Aralık 2026. Bu çalışma keşifseldir. İlk tık tablosu görüldü. Aşağıdaki
tanımlar, tüm adımların ayrıştırması ve erişilebilirlik hesaplanmadan önce
belirlendi. Pilot, teyit ve nihai test kararlarını değiştirmez.

## Kapsam

Yalnız 3.200 seçim görevi ve dondurulmuş üç PPO-Full politikasının bu görevlerdeki
kayıtları kullanılacak. Yeni eğitim yok. Birincil karşılaştırma aynı durumdaki
iki öneri arasında. Gerçek uzaklık, ajana verilmeyen tanı bilgisidir.

- Koşullu doğruluk için yalnız iki farklı öneriden tam birinin gerçek uzaklığı
  bir azalttığı durumları say. İlk tık, tüm adımlar ve hâlâ optimum ilerlenen
  adımlar ayrı olsun. Aynı durumlarda N4, ilk 10 içinden Bilge ve PPO'yu karşılaştır.
  Tüm adımlarda uzun oyunların ağırlığı fazladır. Oyun başına ortalamayı da ver.
- İlk hata, gerçek uzaklığın bir azalmadığı ilk tıktır. Öncesindeki her durum
  risk kümesindedir. Kalan uzaklığa göre riskteki oyun, ilk hata sayısı ve oranı
  ver. İlk 10'da uygun bağlantı yok, ilk 10'da var ama iki öneride yok ve doğru
  öneri varken yanlış seçim sınıfları ayrı olsun. Zorunlu anlaşmalar dahil.
  Başlangıçtaki iki tıklık görevlerle sonradan iki tık kalmış durumları ayır.
- Tek adımda doğru olan bir bağlantı sonraki adımlarda kısıtlı politikayla
  tamamlanamayabilir. Ayrı olarak, her görevde geçerli en az bir tam optimum
  dal bulunup bulunmadığını sına. Ziyaret edilenleri sıralamadan önce ele.
  G1, otomatik hedef tıkı ve N4'ün kararlı sıralaması korunsun.
- Sabit aday kümeleri iç içedir. İkili grup N4 birinci ve N4 ilk 10 içindeki
  Bilge birincisidir. Üçlüye N4 ikinci, dörtlüye ilk 10 içinden A_LambdaRank
  (TF-IDF temsili) birincisi eklenir. Eşitlikte N4 sırası korunur. Çakışan
  önerilere yedek atanmaz. Ardından N4 ilk 10, 20, 50. Bütün bağlantılar
  için BFS gereği %100. İkili grup N4'ün ilk iki sırası anlamına gelmez.
- Ek davranış kontrollerinde her tohum için kendi a1 oranına göre bağımsız
  Bernoulli seçimi ve ilk tık / sonrası ayrı tutularak tüm gözlem satırlarının
  karıştırılmasına eşdeğer eylem permütasyonu kullanılacak. Deterministik,
  belleksiz modelde kayıtlı çıktılar satırlarla aynı sırada karıştırılabilir.
  Havuz tükenirse yeniden karıştır. Her kontrol ve tohum için bir tekrar,
  başlangıç rastgelelik anahtarı 1701. Bunlar betimseldir, tek tek özelliklerin
  nedensel etkisini belirlemez. Hep Bilge sonucu pilot raporundan alınacak.

SPL birincil ölçüt olarak korunur. Optimal@0, Optimal@1 ve başarı ayrıca
izlenir. Yeni bir modelin geçiş kuralı bu analizle belirlenmez. Yeni eğitim,
teyit, nihai test, dışarıya gönderim ve birleştirme bu kapsamın dışındadır.
