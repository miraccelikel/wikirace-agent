# İkinci nesil ajanların oyun sonuçları

*[English version](ikinci-nesil-oyun-sonuclari.en.md)*

[v1 ajanının oyun sonuçlarındaki](../2-navigasyon-v1/navigasyon-v1-ajan-davranisi.md) dökümün aynısı, ikinci nesilde
karşılaştırılan altı ajan için. Soru: PPO'nun yerine denetimli bir seçici ya da basit bir ağaç kullanılınca oyunlar
nasıl değişiyor?

**Kısaca:** Altı ajanın oyunları birbirine çok benziyor. Hepsi oyunların %78–81'ini kazanıyor ve kaybettikleri
oyunların yaklaşık %82'sinde hedefe iki tık yaklaşıyor. Fark ayrıntıda: denetimli seçici B daha az oyun kazanıyor
ama kazandıklarında en kısa yolu daha sık buluyor; PPO (D) daha çok oyun kazanıyor ama bu fazladan galibiyetler
uzun rotalar. Hedefin iki tık yakınında kaybedilen oyunlarda doğru bağlantı, seçicilerin hepsinde vakaların
%90'ı civarında iki seçeneğe hiç girmiyor.

> **Kanıt düzeyi.** Bütün sayılar seçim kümesinden (3.200 görev) ve keşif niteliğinde. Ajanların hiçbiri için
> bağımsız bir test yapılmadı. Ön kayıtlı karşılaştırmalar ve aralıklar [20A](raporlar/20A-p4-dort-ajan.md) ve
> [karar raporundadır](navigasyon-v2-karar.md).

## Ajanlar

Altı ajanın hepsi aynı oyunu (G1), aynı bilgiyle (R0) ve aynı iki seçenekle (a0: N4'ün ilk adayı, a1: ilk 10 içinde
Bilge'nin en iyisi) oynar. Yalnız iki seçenek arasında nasıl karar verdikleri farklı.

| Ajan | Nasıl karar veriyor | Oyun |
|---|---|---:|
| A | Her zaman a0 (N4 açgözlüsü) | 3.200 |
| B | Tek adımlı denetimli seçici (BFS etiketleri) | 3.200 |
| B′ | B + ek etiketler | 3.200 |
| C | PPO'yu taklit eden derinliği 3 ağaç (3 tohum) | 9.600 |
| G | DAgger ile kendi durumlarında yeniden etiketlenen B (20C) | 3.200 |
| D | PPO-Full v1 (3 tohum) | 9.600 |

## 1. Kazanma ve SPL

| Ajan | Kazanma | SPL | d = 2 | d = 3 | d = 4 | d = 5+ |
|---|---:|---:|---:|---:|---:|---:|
| A | %77,97 | 0,4406 | %79,25 | %77,38 | %77,38 | %77,88 |
| B | %79,31 | 0,5035 | %81,25 | %79,38 | %78,25 | %78,38 |
| B′ | %79,72 | 0,5018 | %81,00 | %80,13 | %79,25 | %78,50 |
| C | %80,94 | 0,5030 | %82,08 | %81,04 | %80,42 | %80,21 |
| G | %80,28 | 0,5033 | %81,50 | %80,50 | %80,00 | %79,13 |
| D | %81,25 | 0,5049 | %82,25 | %81,54 | %80,54 | %80,67 |

Kazanma oranı, v1'de olduğu gibi, başlangıç uzaklığıyla neredeyse değişmiyor. SPL'de A dışındaki beş ajan
birbirinden en çok 0,0031 farklı.

## 2. Kazanılan oyunlar en kısa yola ne kadar yakın?

Payda her ajanın kazandığı oyunlardır.

| Ajan | En kısa yol | En fazla +1 | En fazla +2 | En fazla +5 | Rota ortalaması | Rota medyanı | En uzun %5'in sınırı |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | %27,21 | %44,65 | %53,27 | %64,13 | 15,12 | 6 | 57 fazla tık |
| B | **%33,85** | **%51,81** | %61,35 | %73,64 | **12,92** | 5 | 58 |
| B′ | %33,05 | %51,16 | %60,64 | %73,54 | 13,05 | 5 | 59 |
| C | %31,88 | %50,30 | %60,26 | %71,56 | 13,26 | 5 | 58 |
| G | %33,32 | %50,49 | %59,63 | %73,10 | 13,28 | 5 | 59 |
| D | %32,19 | %50,44 | %60,00 | %71,44 | 13,08 | 5 | 56 |

Seçicilerin hepsi A'nın uzun rotalarını kısaltıyor: rota medyanı 6'dan 5'e, ortalama 15'ten 13'e iniyor. Uzun
kuyruk ise hiçbirinde kaybolmuyor; en uzun %5'lik galibiyetlerin sınırı her ajanda 56–59 fazla tık.

## 3. Bütün oyunlar tek tabloda

Payda bütün oyunlardır.

| Ajan | En kısa yoldan kazanılan | En fazla +1 ile kazanılan | 11+ fazla tıkla kazanılan | Kaybedilen |
|---|---:|---:|---:|---:|
| A | %21,22 | %34,81 | %21,72 | %22,03 |
| B | **%26,84** | **%41,09** | **%15,72** | %20,69 |
| B′ | %26,34 | %40,78 | %16,12 | %20,28 |
| C | %25,80 | %40,71 | %17,41 | %19,06 |
| G | %26,75 | %40,53 | %16,59 | %19,72 |
| D | %26,16 | %40,98 | %17,58 | **%18,75** |

Bu tablo, karar raporundaki "D − B: SPL'de fark yok, başarıda +1,94 puan" sonucunun oyunlardaki karşılığı. D'nin B'ye
göre fazladan kazandığı oyunlar uzun rotalı galibiyetlere gidiyor (11+ fazla tık: %17,58'e karşı %15,72); en kısa
yoldan kazanılan oyunlarda ise B biraz önde. Bu yüzden SPL'leri neredeyse aynı.

## 4. Kaybedilen oyunlarda hedefin yakınında ne oluyor?

v1 belgesindeki sınıflama: hedefe iki tık mesafede, bitirmeye yetecek bütçe varken ziyaret edilen durumların en
iyisine göre.

| Ajan | Kayıp | Hedefe 2 tık yaklaşan | Doğru bağlantı ilk 10'da hiç yok | İlk 10'da ama iki seçenekte hiç yok | Seçenekteydi, seçilmedi |
|---|---:|---:|---:|---:|---:|
| A | 705 | 573 (%81,28) | %63,22 | %18,21 | %18,56 |
| B | 662 | 542 (%81,87) | %67,72 | %21,89 | %10,39 |
| B′ | 649 | 530 (%81,66) | %68,11 | %21,70 | %10,19 |
| C | 1.830 | 1.512 (%82,62) | %67,68 | %23,64 | %8,68 |
| G | 631 | 522 (%82,73) | %67,62 | %22,99 | %9,39 |
| D | 1.800 | 1.475 (%81,94) | %69,02 | %22,92 | %8,07 |

Son üç sütunun paydası, hedefe iki tık yaklaşan kayıplardan bütçe yeterliyken o mesafeye ulaşanlardır (A'da 571,
diğerlerinde ikinci sütunla aynı).

- **Seçici öğrenmek, seçilebilecek hataları yarıya indiriyor.** "Seçenekteydi ama seçilmedi" payı A'da %18,6;
  bütün öğrenilmiş seçicilerde %8–10.
- **Kalan hataların neredeyse hepsi seçicinin elinde değil.** Öğrenilmiş seçicilerin hepsinde kayıpların
  %90–92'sinde doğru bağlantı iki seçenekten birine hiç girmiyor. Kusursuz bir seçici bile bu kayıpları
  kurtaramaz.
- Ajanlar farklı rotalar izlediği için kayıp sayıları ve paydalar farklı. Oranlar bu yüzden kaba karşılaştırma
  içindir.

## Ne anlama geliyor?

v1'in sorusu "RL açgözlü sıralayıcıya bir şey katar mı?" idi; cevap evet. İkinci neslin oyunları bu katkının
neredeyse tamamının **iki seçenek arasında öğrenilmiş bir seçimden** geldiğini gösteriyor; o seçimi PPO'nun ya da
tek adımlı denetimli bir modelin yapması oyunları pek değiştirmiyor. Daha iyi oyunlar için gereken şey daha iyi bir
seçici değil, doğru bağlantıyı seçeneklere sokan daha iyi aday üretimi ([karar raporu](navigasyon-v2-karar.md),
2.5. bölüm).

## Yeniden üretme

```bash
cd src
python nav_v2_behaviour.py
```

- Yalnız mevcut oyun kayıtlarını okur; yükleyiciler kayıtların karmalarını denetler:
  - A: `nav/pre_rl_v1/selection/a0_games.npz`, `a0_decisions.npz`;
  - B, B′, C: `nav/v2_local/20A/chunks/`;
  - G: `nav/v2_local/20C/chunks/selection_G3_*` (20C'de seçilen sürüm);
  - D: `nav/ppo_pilot_v1/selection/` ve `nav/route_audit_v1/replay.npz`.
- Çıktı: `nav/v2_behaviour/summary.json`. Bu belgedeki bütün sayılar o dosyayla aynıdır.
- Kazanma oranları ve SPL'ler 20A ve 20C raporlarındaki değerlerle aynı; D'nin kayıp dökümü v1 belgesinin 5.
  bölümüyle aynı.
- Testler: `tests/test_nav_v2_behaviour.py` (sentetik).

---

← [Karar raporu](navigasyon-v2-karar.md) · [Okuma rehberi](../README.tr.md) · [v1 ajanının oyunları](../2-navigasyon-v1/navigasyon-v1-ajan-davranisi.md) →
