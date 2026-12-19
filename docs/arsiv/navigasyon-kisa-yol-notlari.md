# Türkçe Wikirace'de en kısa yola yaklaşmak

17 Aralık 2026 · Araştırma notu

> **Güncelleme, 18 Aralık 2026.** Bu not PPO pilotu sürerken yazıldı. Pilot, teyit ve nihai test o günden sonra
> tamamlandı: [pilot](../2-navigasyon-v1/navigasyon-ppo-pilot.md), [teyit](../2-navigasyon-v1/navigasyon-ppo-teyit.md) ve
> [nihai test](../2-navigasyon-v1/navigasyon-ppo-nihai-test.md). Nihai testte PPO-Full (üç tohum ortalaması) başarı %81,33, SPL 0,5008,
> Optimal@0 %25,67 ve Optimal@1 %40,53 elde etti. Pilot sonrası rota incelemesi
> [v1 rota tanısında](../2-navigasyon-v1/navigasyon-v1-rota-tanisi.md), sonraki çalışma [P1–P5 planında](navigasyon-v2-calisma-plani.md).
> Aşağıdaki "devam eden", "onay bekliyor" ve "pilot tamamlandığında" ifadeleri 17 Aralık'taki durumu anlatır.

**Amaç** yerel bilgiyle hareket eden RL ajanının hedefe mümkün olduğunca kısa bir
rotayla ulaşmasıdır. Bu not, devam eden iki eylemli PPO pilotundan sonraki deney
önerilerini kaydeder. [Protokol v2.1](../2-navigasyon-v1/navigasyon-protokolu.md), ödül, model
seçimi ve kapalı kümelerin kullanım koşulları değişmedi.

## Veri büyüklüğü

1 Ekim 2026 Türkçe Vikipedi dökümünde ana ad alanındaki yönlendirmeler çözüldü.
Eylül 2026 görüntülenme sayılarına göre ana sayfa hariç en çok okunan 30.000
madde seçildi. Bu maddelerin kendi aralarındaki bağlantılardan oluşan grafın en
büyük güçlü bağlı bileşeni oyun ortamıdır.

| Kapsam | Madde | Yönlü bağlantı |
|---|---:|---:|
| Türkçe tam graf | 701.619 | 55.167.711 |
| Türkçe oyun grafı | 29.178 | 1.660.743 |
| Önceki Wikispeedia grafı | 4.604 | 119.882 |

Türkçe oyun grafı, tam graftaki maddelerin %4,16'sını içeriyor. Madde başına
ortalama 56,9, medyan 36 çıkış var. Başlangıç ve hedef farklı olduğunda
29.178 × 29.177 = **851.326.506** olası yönlü görev bulunuyor. Güçlü bağlılık
graf üzerinde erişilebilirliği sağlar. Aday filtresi ve tık bütçesi altında
ajanın her görevi çözebileceğini garanti etmez. Popüler maddelerden oluşan bu
örneklemden tüm Vikipedi'ye doğrudan genelleme yapılamaz.

Yerel sıkıştırılmış Türkçe döküm dosyaları yaklaşık 1,63 GB tutuyor. Alt graf,
metinler, TF-IDF verisi ve başlık/giriş gömmeleri birlikte yaklaşık 802 MB.
İkinci toplam tam grafı, eğitilmiş ajanları ve deney kayıtlarını içermiyor.
Boyutlar ondalık birimlerle verildi.

## PPO pilotu hangi görevleri kullanıyor?

| Küme | Benzersiz hedef | Görev | Kullanım |
|---|---:|---:|---|
| Eğitim havuzu | 5.000 | 20.000 | Üç tohumun ortak havuzu, iadeli örnekleme |
| Ara kayıt | 200 | 800 | Her tohum için model seçimi |
| Seçim | 800 | 3.200 | Geliştirme karşılaştırması |
| Teyit | 800 | 3.200 | Ayrı onay bekliyor (17 Aralık'ta bir kez oynandı, geçti) |
| Nihai test | 3.000 | 12.000 | Ayrı onay bekliyor (17 Aralık'ta bir kez oynandı, geçti) |

Eğitim havuzunda 12.417 farklı başlangıç ve 5.000 farklı hedef var. İki rolün
birleşiminde 15.303 madde yer alıyor. Rotalar oyun grafındaki diğer maddelerden
de geçebilir. Her hedef için 2, 3, 4 ve 5+ uzaklıklarından birer başlangıç seçildi.
Her katmanda 5.000 benzersiz çift var. 5+ grubunda 4.951 çiftin uzaklığı 5,
44'ünün 6, dördünün 7 ve birinin 8. Dolayısıyla bu katman ağırlıkla beş tıklık
görevleri temsil ediyor.

3 × 300.000 = 900.000 planlanan politika adımı, iki önerinin ayrıştığı kararların
sayısıdır. Bir görev birden çok karar içerebilir, hiç karar gerektirmeyebilir veya
eğitim boyunca birden çok kez oynanabilir.

## En kısa yol için ölçütler

Her görevde d başlangıçtan hedefe BFS uzaklığı, L otomatik hedef tıkı dahil
toplam tık, S başarı göstergesi olsun. Başarısız oyunlar bütün oranların
paydasında kalır.

- **Başarı** = ortalama S.
- **SPL** = ortalama S × d / max(d, L). Pilotun birincil ölçütüdür.
- **Optimal@0** = S = 1 ve L = d olan oyunların tüm görevlere oranı.
- **Optimal@1** = S = 1 ve L ≤ d + 1 olan oyunların tüm görevlere oranı.

| Seçim kümesi, 3.200 görev | Başarı | SPL | Optimal@0 | Optimal@1 |
|---|---:|---:|---:|---:|
| N4 / LambdaRank | %77,97 | 0,4406 | %21,22 | %34,81 |
| Aynı ilk 10 içinden Bilge | %82,00 | 0,4431 | %17,03 | %28,31 |
| Yalnız ilk tıkta eşik | %78,34 | 0,4513 | %21,75 | %35,72 |
| Tam eşik | %78,97 | 0,4599 | %21,31 | %34,41 |

Değerler [pilot raporunun](../2-navigasyon-v1/navigasyon-ppo-pilot.md) seçim kümesi tablosundan alındı. "Aynı ilk 10 içinden
Bilge" satırı pilottaki **hep a1** kontrolüdür ve yalnız seçim kümesinde ölçüldü. Teyitte ve nihai testte hep
Bilge oynatılmadı. Bu değerler sabit kontrollere ait. Eğitim günlüğündeki değişen politika
ortalamalarıyla doğrudan karşılaştırılmamalı. Pilot tamamlandığında PPO-Full ve
PPO-First için aynı ölçümleri genel ve uzaklık katmanları bazında karşılaştır.

## Mevcut iki eylemin sınırı

Bir optimum rotada her tık gerçek uzaklığı bir azaltır. İlk tıkta N4'ün ve
Bilge'nin önerilerinden hiçbiri bu koşulu sağlamıyorsa oyun yine kazanılabilir,
ancak en kısa yolda tamamlanamaz.

| Başlangıç uzaklığı | Görev | İki öneriden en az biri optimum | İlk 10'da optimum var |
|---|---:|---:|---:|
| 2 | 800 | 334 | 543 |
| 3 | 800 | 489 | 687 |
| 4 | 800 | 716 | 776 |
| 5+ | 800 | 792 | 799 |
| Toplam | 3.200 | 2.331 | 2.805 |

Bu seçim kümesinde iki eylemli politikanın **Optimal@0 üst sınırı %72,84**
(2.331 / 3.200). Bu yalnız ilk tıktan gelen bir sınırdır. SPL veya başarı için
geçerli değildir. Sonraki kararlar erişilebilen optimum oranını daha da
düşürebilir. 869 görevin 474'ünde ilk 10'da uygun bir bağlantı var ama iki
öneri de onu kaçırıyor. Kalan 395'inde ilk 10 da yetersiz. Özellikle d = 2'de
iki önerinin kapsaması %41,75, ilk 10'un kapsaması %67,88.

## Pilottan sonra değerlendirilecek öneriler

1. Önce aynı ağırlıklarla PPO-Full ve PPO-First sonuçlarını karşılaştır.
   Sonraki kararların katkısını, başarı değişimini ve rota uzunluklarını incele.
2. İkinci deney fikri, adayların her birini ortak bir ağla puanlayan maskeli
   PPO. İlk 10'dan doğrudan bağlantı seçimiyle başla. Aday üretimi ve yeniden
   sıralama etkilerini ayırmak için 20 ve 50 aday seçeneklerini daha sonra incele.
3. Geçmiş bilgisinin katkısını ayrı bir deneyde ölç. Son sayfaların temsilleri,
   hedef benzerliğinin seyri ve kalan bütçe incelenebilir. Bellekli politika
   veya ücretli geri dönüş eklenirse her değişikliğin etkisini ayrı değerlendir.

Önerilen ilk araştırma hedefleri başarıda %85, SPL'de 0,50, Optimal@0'da
%25 ve Optimal@1'de %40. Daha ileri hedefler sırasıyla %90, 0,60, %40 ve %60.
Bunlar araştırma hedefleridir. Pilotun kayıtlı karar ölçütlerine eklenmez.
Yeni deneyler ayrıca kararlaştırılacak.

*18 Aralık notu:* Nihai testte SPL, Optimal@0 ve Optimal@1 için ilk hedeflere ulaşıldı, başarı (%81,33) %85'in
altında kaldı. [P1–P5 planı](navigasyon-v2-calisma-plani.md) yön gösterici hedefleri %85 başarı, 0,55 SPL,
%32 Optimal@0 ve %50 Optimal@1 olarak güncelledi.

## Kaynaklar

- [Türkçe veri hattı](../1-bilgi-maliyetli/asama3-kapi.md) ve [Wikispeedia grafı](../1-bilgi-maliyetli/asama2-kapi.md)
- [İlk tıkta aday kapsamı](../2-navigasyon-v1/navigasyon-rl-oncesi.md) ve [sabit kontroller](../2-navigasyon-v1/navigasyon-rl-son-hazirlik.md)
- [Kâhin ve aday sayısı karşılaştırması](../2-navigasyon-v1/navigasyon-karar.md)
- Yerel veri kökü `data/interim/trwiki/20261001/`. Graf boyutları
  `full_graph.npz` ve `subgraph.npz` dizi başlıklarından, eğitim sayıları
  `nav/ppo_pilot_v1/train_pool.npz` ve `draw_report.json` kayıtlarından
  doğrulandı. Kapalı küme sayıları protokolden alındı.
