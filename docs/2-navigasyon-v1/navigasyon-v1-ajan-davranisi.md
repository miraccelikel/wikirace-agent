# Ajan oyunlarda ne yapıyor? PPO-Full v1'in oyun sonuçları

*[English version](navigasyon-v1-ajan-davranisi.en.md)*

Bu belge, nihai testten geçen PPO-Full v1 ajanının oyunlarını betimler. Sorulan sorular şunlar: kaç oyunu
kazanıyor, kazandıklarında en kısa yola ne kadar yakın, kaybettiklerinde nerede takılıyor?

**Kısaca:** Ajan hedefe yaklaşmakta başarılı, son bağlantıyı bulmakta zorlanıyor. Oyunların %81'ini kazanıyor.
Kazandıklarının yaklaşık yarısında en kısa yolu ya da yalnız bir tık uzununu buluyor. Kaybettiği oyunların
%82'sinde ise hedefe iki tık mesafeye kadar geliyor. Bu kayıpların %92'sinde, doğru bağlantı ajanın seçebileceği
iki seçenek arasına hiç girmemiş.

> **Kanıt düzeyi.** 1–4. ve 6. bölümler nihai test kayıtlarından hesaplanan betimsel dökümlerdir. Ön kayıtlı
> karar ölçütü (SPL farkı) [nihai test raporundadır](navigasyon-ppo-nihai-test.md). 5. bölüm seçim kümesinin
> oyunlarından gelir ve keşif niteliğindedir; çünkü nihai test kayıtlarında adım adım kalan uzaklık saklanmadı.

## Oyunun kuralları (hatırlatma)

- Türkçe Vikipedi'nin en çok okunan 29.178 maddelik bağlı grafı. Başlangıç ve hedef rastgele seçilir; en kısa
  yol uzunluğu d 2, 3, 4 veya 5+ tıktır (dört katman eşit sayıda).
- G1 oyunu: geri dönüş yok, en fazla 100 tık. Hedef sayfada görünür olunca otomatik tıklanır.
- Ajan her adımda iki seçenekten birini seçer: N4 sıralayıcısının ilk adayı (a0) veya ilk 10 aday içinde Bilge
  gömmesinin en iyi bulduğu (a1). PPO yalnız bu ikisi arasında karar verir.
- Ölçüt SPL = başarı × d / max(d, rota uzunluğu). En kısa yoldan kazanılan oyun 1, kaybedilen oyun 0 alır.

Sayılar: 12.000 görev × 3 eğitim tohumu = **36.000 oyun**. Karşılaştırma için aynı görevlerde N4 açgözlü
ajanının (deterministik, 12.000 oyun) değerleri de verilmiştir.

## 1. Kazanma oranı

| Sonuç | Oyun | Oran |
|---|---:|---:|
| Kazanılan | 29.280 | %81,33 |
| Kaybedilen | 6.720 | %18,67 |
| **Toplam** | **36.000** | %100 |

Her 100 oyundan yaklaşık 81'i kazanılıyor. N4 aynı görevlerde %77,98 kazanıyor.

## 2. Kazanılan oyunlar en kısa yola ne kadar yakın?

Payda yalnız kazanılan 29.280 oyundur. "Fazla tık" = rota uzunluğu − en kısa yol uzunluğu.

| En kısa yoldan sapma | Oyun | Oran |
|---|---:|---:|
| Tam en kısa yol | 9.241 | %31,56 |
| 1 fazla tık | 5.351 | %18,28 |
| 2 fazla tık | 2.651 | %9,05 |
| 3–5 fazla tık | 3.276 | %11,19 |
| 6–10 fazla tık | 2.283 | %7,80 |
| 11–20 fazla tık | 2.192 | %7,49 |
| 21 ve üzeri fazla tık | 4.286 | %14,64 |

Birikimli olarak:

| Kazanılan oyunlarda | PPO-Full v1 | N4 |
|---|---:|---:|
| En kısa yol | %31,56 | %26,56 |
| En fazla 1 fazla tık | %49,84 | %44,45 |
| En fazla 2 fazla tık | %58,89 | %52,72 |
| En fazla 5 fazla tık | %70,08 | %64,69 |
| En fazla 10 fazla tık | %77,88 | %72,89 |

Kazanılan oyunların yaklaşık yarısında ajan en kısa yolu ya da bir tık uzununu buluyor.

## 3. Ortalama ve medyan rota: uzun kuyruk

| Kazanılan oyunlarda | PPO-Full v1 | N4 |
|---|---:|---:|
| En kısa yol ortalaması | 3,49 tık | 3,50 tık |
| Rota ortalaması | 12,83 tık | 15,74 tık |
| Ortalama fazla tık | 9,34 | 12,24 |
| Rota medyanı | 5 tık | 6 tık |
| Medyan fazla tık | 2 | 2 |
| Medyan rota / en kısa yol | 1,50 kat | 1,67 kat |

Medyan 5 tıkken ortalama 12,83 tık. Aradaki fark, ajanın bazı oyunlarda uzun süre dolanmasından geliyor:

- kazanılan oyunların en uzun %25'inde fazla tık 8 veya daha çok;
- en uzun %10'unda 32 veya daha çok;
- en uzun %5'inde 53 veya daha çok (N4'te 63).

Yani dağılımın büyük kısmı iyi, ama ortalamayı bozan uzun rotalar var.

## 4. Başlangıç uzaklığına göre

| En kısa yol | Kazanma | Kazanılanlarda en kısa yol | Kazanılanlarda en fazla +1 | Kazanılanlarda rota ortalaması |
|---|---:|---:|---:|---:|
| 2 tık | %82,69 | %38,75 | %56,68 | 10,06 |
| 3 tık | %81,14 | %28,80 | %47,31 | 12,75 |
| 4 tık | %80,81 | %30,26 | %48,11 | 13,81 |
| 5+ tık | %80,69 | %28,27 | %47,09 | 14,78 |

Kazanma oranı başlangıç uzaklığıyla neredeyse değişmiyor. Hedefe yalnız iki tık uzaktan başlanan görevlerin bile
%17,31'i kaybediliyor. Zorluk yolun uzunluğunda değil, hedefin çevresinde, son yaklaşmada.

## 5. Kaybedilen oyunlarda hedefe ne kadar yaklaşılıyor? (seçim kümesi, keşifsel)

Nihai test kayıtları adım adım kalan uzaklığı saklamıyor. Bu yüzden ayrıntılı karar kayıtlarının bulunduğu seçim
kümesindeki (3.200 görev × 3 tohum) **1.800 kaybedilmiş PPO oyunu** incelendi.

| Kayıp oyunda ajan… | Oyun | Oran |
|---|---:|---:|
| en az bir kez hedefe 3 veya daha az tık uzaklıktaydı | 1.770 | %98,33 |
| en az bir kez hedefe 2 tık uzaklıktaydı | 1.475 | %81,94 |
| ilk tıktan sonra 2 tık uzaklığa ulaştı | 1.394 | %77,44 |

- Zaten iki tık uzaktan başlayan görevler çıkarılınca kalan 1.374 kaybın 1.049'unda (%76,35) ajan iki tık
  mesafeye ulaşıyor.
- Ajan kaybedilen oyun başına, bitirmeye yetecek bütçe varken ortalama **7,13 kez** hedefe iki tık mesafede
  bulunuyor. Yalnız bu mesafeye ulaşan 1.475 oyunda bu sayı 8,70.

**Neden kazanamıyor?** İki tık mesafeye ulaşan 1.475 kayıp oyunda, bütçe yeterliyken ziyaret edilen bütün o
durumlar birlikte incelendi. Her oyun, o durumların en iyisine göre bir sınıfa girdi:

| Durum | Oyun | Oran |
|---|---:|---:|
| Hedefe götüren bağlantı N4'ün ilk 10 adayına hiç girmedi | 1.018 | %69,02 |
| İlk 10'a girdi ama iki seçenekten (a0, a1) birine hiç girmedi | 338 | %22,92 |
| İki seçenekten birindeydi ama PPO seçmedi | 119 | %8,07 |

Bu kayıpların **%91,93'ünde** doğru bağlantı, ajanın seçebileceği iki seçeneğe hiç girmedi. Karar verenin
(PPO) payı %8'de kalıyor. Bu, [rota tanısının](navigasyon-v1-rota-tanisi.md) bulgusuyla aynı yönde ve ikinci
nesil çalışmanın neden aday üretimine odaklandığını açıklıyor ([karar raporu](../3-ikinci-nesil/navigasyon-v2-karar.md)).

## 6. Bütün oyunlar tek tabloda

Nihai testteki 36.000 oyunun dağılımı:

| Sonuç | Oran |
|---|---:|
| En kısa yoldan kazanılan | %25,67 |
| 1 fazla tıkla kazanılan | %14,86 |
| 2 fazla tıkla kazanılan | %7,36 |
| 3–5 fazla tıkla kazanılan | %9,10 |
| 6–10 fazla tıkla kazanılan | %6,34 |
| 11 ve daha fazla fazla tıkla kazanılan | %17,99 |
| Kaybedilen | %18,67 |

## Yeniden üretme

```bash
cd src
python nav_v1_behaviour.py
```

- Yalnız mevcut kayıtları okur; oyun oynatmaz, model eğitmez:
  - `nav/ppo_final_v1/results.npz` (nihai test sonuçları);
  - `nav/ppo_pilot_v1/selection/seed{0,1,2}_full.npz` ve `nav/route_audit_v1/replay.npz` (seçim kümesi).
- Çıktı: `nav/v1_behaviour/summary.json`. Bu belgedeki bütün sayılar o dosyayla aynıdır.
- Testler: `tests/test_nav_v1_behaviour.py` (sentetik, veri gerektirmez).
- "İlk 10'a girdi" ve "iki seçenekte" sınıfları rota tanısının `pool_ok`, `a0_ok` ve `a1_ok` alanlarından
  gelir: o durumda hedefe uzaklığı bir azaltan bağlantının ilgili kümede bulunup bulunmadığı.

---

← [Nihai test](navigasyon-ppo-nihai-test.md) · [Okuma rehberi](../README.tr.md) · [Rota tanısı](navigasyon-v1-rota-tanisi.md) →
