# Navigasyon PPO teyidi (istem 08)

17 Aralık 2026. Protokol v2, karar 7 ve Ek v2.1 ([navigasyon-protokolu.md](navigasyon-protokolu.md)). Pilot:
[navigasyon-ppo-pilot.md](navigasyon-ppo-pilot.md).

## Karar özeti

**TEYİT GEÇTİ.** Dondurulmuş üç PPO-Full modeli (pilotta seçilen kayıtlar) ve N4, doğrulama B yarısındaki teyit
kümesinin 3.200 görevinde birer kez oynadı. Önceden yazılmış iki koşul da sağlandı.

| Ölçüt | Ham fark (yuvarlanmamış) | Eşik | Sonuç |
|---|---|---|---|
| Genel ΔSPL = PPO-Full − N4 | +0,0630427470 | > 0 | **geçti** |
| Genel Δbaşarı = PPO-Full − N4 | +0,0392708333 (= 377/9.600; **+3,93 yp**) | ≥ −0,02 (−2 yp) | **geçti** |

- Başarı koşulunun tam sayı denetimi: PPO galibiyetleri toplamı − 3 × N4 galibiyeti = 8.072 − 3 × 2.565 = **377**.
  Sınır −192; denetim geçti.
- Her iki fark, kayıtların tümünden kesirli sayılarla yapılan bağımsız ikinci bir hesapla da birebir aynı çıktı.
- Teyit bir yön ve başarı kontrolüdür, istatistiksel test değildir. Genelleme hakkındaki karar nihai testin
  işidir. **Nihai test açılmadı**; ayrı onay gerekiyor.

## 1. Koşullar

Karar kuralı koşudan önce `registration.json`'a yazıldı:
- Her görevde üç tohumun ayrı hesaplanmış SPL ve başarısının ortalaması alındı ve aynı görevin N4 değeri çıkarıldı.
- Her katmandaki 800 fark ortalandı; dört katman (2, 3, 4, 5+) eşit ağırlıkla birleştirildi.
- SPL = S × d₀ / max(d₀, L); kaybedilen oyunda 0. Ortalama tıktan SPL üretilmedi. 9.600 PPO kaydı bağımsız görev
  sayılmadı.

| Koşul | Değer | Kural | Sonuç |
|---|---|---|---|
| ΔSPL | +0,06304 | kesinlikle > 0 | geçti |
| Δbaşarı | +0,03927 (+3,93 yp) | ≥ −0,02 | geçti |
| **Genel karar** | | iki koşul birlikte | **TEYİT GEÇTİ** |

Tohumlara ayrı geçiş şartı, güven aralığı, asgari etki, uzaklık etkileşimi ya da kısa yol eşiği eklenmedi. Holm
sınamaları ve çıkarımsal analizler nihai teste bırakıldı.

## 2. Ölçümler

Teyit kümesi, 3.200 görev. Oranların paydası tüm görevlerdir; kaybedilen oyunlar paydada kalır. Kısaltmalar:
- **Optimal**: kazanılıp L = d₀ olan görevler.
- **≤ 1 fazla**: kazanılıp L ≤ d₀ + 1 olan görevler.

Genel değerler dört katmanın eşit ağırlıklı ortalamasıdır.

| Politika | Başarı | SPL | Optimal | ≤ 1 fazla |
|---|---|---|---|---|
| N4 | 0,8016 | 0,4513 | 0,2163 | 0,3531 |
| PPO-Full tohum 0 (200k) | 0,8425 | 0,5137 | 0,2672 | 0,4053 |
| PPO-Full tohum 1 (300k) | 0,8381 | 0,5140 | 0,2647 | 0,4056 |
| PPO-Full tohum 2 (300k) | 0,8419 | 0,5151 | 0,2672 | 0,4059 |
| **PPO-Full ortalaması** | **0,8408** | **0,5143** | **0,2664** | **0,4056** |

Tohum düzeyinde N4'e göre fark (betimsel; karar kuralının parçası değil):

| Tohum | ΔSPL | Δbaşarı (yp) |
|---|---|---|
| 0 | +0,0625 | +4,09 |
| 1 | +0,0628 | +3,66 |
| 2 | +0,0639 | +4,03 |

**Uzaklık katmanlarına göre** (PPO-Full üç tohum ortalaması; her hücrede N4 → PPO):

| d₀ | Başarı | SPL | Optimal | ≤ 1 fazla | ΔSPL | Δbaşarı (yp) |
|---|---|---|---|---|---|---|
| 2 | 0,819 → 0,860 | 0,436 → 0,532 | 0,243 → 0,340 | 0,389 → 0,485 | +0,0963 | +4,08 |
| 3 | 0,794 → 0,833 | 0,429 → 0,482 | 0,199 → 0,239 | 0,344 → 0,386 | +0,0535 | +3,96 |
| 4 | 0,801 → 0,837 | 0,463 → 0,510 | 0,228 → 0,248 | 0,343 → 0,371 | +0,0470 | +3,54 |
| 5+ | 0,793 → 0,834 | 0,477 → 0,533 | 0,196 → 0,239 | 0,338 → 0,381 | +0,0554 | +4,13 |

5+ katmanında 800 görevin 791'i d₀ = 5, 7'si d₀ = 6, 2'si d₀ = 7. SPL gerçek uzaklıkla hesaplandı.

## 3. Tıklar ve kayıplar

**Kazanılan oyunlarda medyan ek tık (L − d₀).**
- N4'te bütün katmanlarda 2.
- PPO-Full'da üç tohumun kazanılan 8.072 oyununda genel medyan 2; katmanlara göre d₀ = 2'de 1, diğerlerinde 2.
- Her tohum ayrı ayrı aynı değerleri veriyor.

**Kayıp nedenleri.**
- Bütün kayıplar bütçeden (100 tık).
- N4: 635 kayıp. PPO-Full: 504, 518 ve 506 kayıp.
- Çıkmaz sayfa ya da seçeneksiz kayıp yok.

**Kendi kazandıkları ve ortak kazanılanlar** ayrı tutuldu:
- "Kendi kazandığı oyunlarda ortalama tık" her ajanın kendi galibiyetleri üzerindendir; iki ajan farklı oyun
  kümelerine dayanır.
- "Ortak kazanılan" sütunları yalnız her iki ajanın da kazandığı görevlerdir (eşleştirilmiş fark; payda ortak
  kazanılan görev sayısı).

| Tohum | Katman | Ortak kazanılan (payda) | Eşleştirilmiş tık farkı PPO − N4 | PPO kendi kazandıklarında ort. tık | N4 kendi kazandıklarında ort. tık |
|---|---|---|---|---|---|
| 0 | tümü | 2.523 / 3.200 | −3,11 | 12,82 | 14,87 |
| 1 | tümü | 2.517 / 3.200 | −3,16 | 12,59 | 14,87 |
| 2 | tümü | 2.520 / 3.200 | −3,06 | 12,63 | 14,87 |
| 0 | 2 / 3 / 4 / 5+ | 646 / 621 / 631 / 625 | −3,47 / −2,55 / −3,25 / −3,16 | | |
| 1 | 2 / 3 / 4 / 5+ | 645 / 622 / 626 / 624 | −3,85 / −2,70 / −3,13 / −2,93 | | |
| 2 | 2 / 3 / 4 / 5+ | 646 / 623 / 627 / 624 | −3,54 / −2,41 / −3,14 / −3,15 | | |

Karar gerektirmeyen (yalnız zorunlu tıklardan oluşan) 143 görev her politikada korundu. Bu görevlerde PPO-Full ile
N4'ün sonuçları birebir aynı.

## 4. Seçim ile teyidin karşılaştırması

Seçim ve teyit verileri havuzlanmadı. Seçimdeki değerler yalnız bağlam içindir.

| | Seçim (A yarısı) | Teyit (B yarısı) |
|---|---|---|
| N4 SPL → PPO-Full SPL | 0,4406 → 0,5049 | 0,4513 → 0,5143 |
| Genel ΔSPL | +0,0644 | +0,0630 |
| Δbaşarı | +3,28 yp | +3,93 yp |
| Optimal: N4 → PPO | 0,212 → 0,262 (+5,0 yp) | 0,216 → 0,266 (+5,0 yp) |
| ≤ 1 fazla: N4 → PPO | 0,348 → 0,410 (+6,2 yp) | 0,353 → 0,406 (+5,2 yp) |
| ΔSPL, d₀ = 2 / 3 / 4 / 5+ | +0,094 / +0,067 / +0,049 / +0,048 | +0,096 / +0,054 / +0,047 / +0,055 |
| Kazanılanlarda medyan ek tık, N4 / PPO | 2 / 1 | 2 / 2 |

**Betimleme.**
- Kazanç hem başarı artışıyla hem daha sık optimum rotayla birlikte görülüyor. Başarı +3,9 yp, optimal oran
  +5,0 yp, "≤ 1 fazla" oranı +5,2 yp arttı.
- Ortak kazanılan görevlerde PPO ortalama ~3 tık daha az kullandı.
- Seçimde kazanılanlarda medyan ek tık 1'e inmişti. Teyitte genel medyan 2'de kaldı; yalnız d₀ = 2'de 1.
- Seçimde olduğu gibi en büyük SPL farkı d₀ = 2'de. d₀ = 3, 4 ve 5+'da fark +0,047 ile +0,055 arasında ve
  birbirine yakın.
- Bu teyit uzaklıkla ilgili bir hipotez sınamaz.
- SPL artışı tek başına ajanın en kısa yolu daha sık bulduğunun ya da uzun vadeli plan yaptığının kanıtı sayılmaz.
  Optimum oran artışı ölçüldü, ama bunun nedeni bu ölçümden çıkarılamaz.

## 5. Kapsam, bütünlük ve yeniden üretim

**Kapsam.**
- Teyitte yalnız N4 (hep a0) ve pilotta seçilen üç PPO-Full modeli oynadı.
- PPO-First, eşik kuralları, rastgele kontrol, hep a1, kâhin ve karıştırılmış özellik kontrolleri çalıştırılmadı.
- Tek tohum seçme, oylama ya da olasılık birleştirme yapılmadı.
- Yeni eğitim, ince ayar veya veri çekimi yapılmadı.
- `sets_v2/test.npz`, arşivlenmiş `sets_v1/test.npz` ve 5. aşamanın korunan verileri açılmadı ve karmaları
  hesaplanmadı. `nav_sets audit` çağrılmadı.

**Ön kontrol** (teyit verisi açılmadan):
- Dal `nav/protocol`, başlangıçta HEAD `635d293`.
- Başlangıçta kullanıcıya ait değişiklikler vardı ve dokunulmadı: README'deki kısa yol notları satırı,
  `docs/navigasyon-kisa-yol-notlari.md`, literatür dosyası ve PDF. `tests/test_nav_ppo_report.py` commit'liydi ve
  değişmedi.
- Protokol v2/v2.1, pilot ön kaydı ve raporlarıyla karar kuralı arasında çelişki yok.
- Doğrulanan kayıtlar:
  - modeller: N4 `f02cecbb…`, PPO `3bcf3f77…` / `9d5f88dd…` / `ba03b7c1…`. Üç tohumda da başarı koruması geçti,
    300.000 adım tamam ve seçim kaydı manifestle aynı;
  - pilot kilidi (`train_lock.json`) ve on kilitli kod dosyası;
  - ön kayıt;
  - `active_sets.json`'daki teyit yolu ve karması;
  - sıralayıcı manifestindeki gömme ve `title.txt` karmaları.
- **Eksik kanıt.** `subgraph.npz` ve TF-IDF dosyalarının karması daha önce hiçbir manifeste yazılmamıştı.
  Değiştirilme tarihleri 24 Ekim 2026'dır, yani pilottan öncedir. Bu dosyaların ve ek kod dosyalarının karmaları
  yalnız `registration.json`'da ilk kez kayda geçti.

**Güvenli çalıştırıcı** `src/nav_ppo_confirm.py` (commit `9775bed`; `nav_sets` ve pilotun kilitli kodu
değişmedi).
- `precheck` kapalı veri açmaz.
- `run`, `sets_v1/confirmation.npz` dosyasını yalnız çözümlenmiş yol ve SHA-256 `420fd007…` kayıtla eşleşirse
  açar. Doğrulanan baytları belleğe okuyup yükler.
- Komut satırı alternatif küme, yol veya model kabul etmez.
- `active.lock` dosyası aynı anda iki koşuyu engeller.
- Sonuçlar 50 görevlik bitmiş parçalar hâlinde atomik olarak yazıldı; her parçanın karması günlüğe kaydedildi.
- Sonuçlar ve karar dosyası üzerine yazılamaz.

**Veri bütünlüğü** (`integrity.json`, yalnız toplu sayılar):
- 3.200 kayıt, 3.200 benzersiz yönlü çift, 800 hedef; her hedefte 2, 3, 4 ve 5+ katmanlarından birer görev.
- d₀ = 1 yok. Kayıtlı katmanlar uzaklıklarla tutarlı ve uzaklıkların hepsi BFS ile aynı.
- Hedeflerin hepsi doğrulama B yarısında; A yarısında ve eğitimde hedef yok.
- Seçim kümesiyle hedef ya da çift kesişimi 0; ara kayıt kümesi ve eğitim havuzuyla hedef kesişimi 0.
- Başlangıçların hepsi en büyük güçlü bağlı bileşende.

**Koşu bütünlüğü.**
- 256 parçanın hepsi bir kez gönderildi ve bir kez kaydedildi; parça karmaları günlükle eşleşiyor.
- 4 politika × 3.200 = 12.800 oyun; her politikada her görev tam bir kez (görev kimliğiyle eşleştirildi).
- NaN yok. Hiçbir kazanılan oyunda 100'den fazla tık ya da d₀'dan az tık yok.
- Kesinti, yeniden deneme ya da yeniden oynatma olmadı.
- PPO kararları ve model çağrıları her tohumda eşit: 72.529, 73.374 ve 72.375 karar.

**Kayıtlar** (`data/interim/trwiki/20261001/nav/ppo_confirmation_v1/`, yerel, Git dışında):

| Dosya | SHA-256 |
|---|---|
| `registration.json` | `ba494c9d3062eb4baf027536c0403a4e486d8ba6ab79f8ddee6dddac0df2d23f` |
| `integrity.json` | `4805597984073b2bbbc3159797254390fc784718a63dd21030f8eaac86514207` |
| `results.npz` | `3107598542705d08916b34e115886216b515d1d7d2c7e3567dab879f26da5088` |
| `run_manifest.json` | `4dc36497afe27ee7e91b93d7c96807987c703fef1dc2c3871cae252c312886cc` |
| `decision.json` | `dc6ec038c731996558b9cb037f5b1261db7a407e6141653afcb65ea4ce4926b4` |
| `journal.jsonl` | `8d7a32c72d25edba998eaad0460ca728ccc02a8ece1074573daacaa023f99f97` |

`parts/` dizininde 256 parça (2,1 MB) duruyor.

`results.npz` her oyun için şunları saklar:
- anonim görev ve hedef kimliği, katman, d₀;
- politika, tohum ve model kimliği (`run_manifest.json`);
- başarı, kayıp nedeni, gerçek tık, ileri seçim, karar sayısı, model çağrısı, a1 sayıları;
- SPL, optimal ve ≤ 1 fazla tık.

Ham düğüm kimlikleri sonuç dosyalarına yazılmadı.

**Komutlar** (`src/` içinden):

```
python -m nav_ppo_confirm precheck --workers 2
python -m nav_ppo_confirm run --workers 2
python -m nav_ppo_confirm report
```

**Süre ve kaynaklar.**
- Koşu 889,6 s: 2 işçi, yalnız CPU. Bitiş 17 Aralık 2026 11:14.
- Python süreçlerinin toplam çalışma belleği ~1,65 GB. Boş RAM 1,7–2,2 GB arasındaydı.
- Ön kontrol ve rapor birkaç saniye sürdü.

**Sürümler.** Python 3.13.7, NumPy 2.5.4, torch 2.14.1+cu132 (CPU), Stable-Baselines3 2.9.2, LightGBM 4.7.0,
Gymnasium 1.4.0.

**Testler.**
- `tests/test_nav_ppo_confirm.py`: 9 sentetik test. Kapsadığı durumlar:
  - yanlış yol ve karma reddi;
  - tekrar çalıştırma ve eşzamanlılık korumaları;
  - yalnız gönderilmemiş parçalarla devam;
  - küme bütünlüğü;
  - görev kimliğiyle eşleştirme;
  - eksik ve yinelenen kayıtlar;
  - tohum ve katman ortalaması;
  - kararsız oyunlar ve 100. tıkta başarı;
  - ΔSPL = 0 ve Δbaşarı = −0,02 sınırları.
- Toplam 58 test geçti: `test_nav_ppo_confirm`, `test_nav_ppo`, `test_nav_ppo_report`, `test_nav_env`,
  `test_nav_reward`, `test_nav_pre_rl`, `test_game`. `ruff check src tests` temiz.
- Karar kodu, oyun oynatmadan kayıtlı seçim sonuçlarına uygulandı ve pilot raporunun N4 farkını birebir verdi
  (ΔSPL 0,064360; Δbaşarı 0,032812). Teyit verisi geliştirme ya da hız denemesi için kullanılmadı.

**Yerel commit'ler** (push yok):
- `9775bed`: teyit çalıştırıcısı ve testleri; teyitten önce;
- bu rapor ve README bağlantısı ayrı bir commit'te.

**Sapmalar.** Yok. Koşu tek seferde tamamlandı; önceden kaydedilen kapsam ve karar kuralı değişmedi.

**Sınırlılıklar.**
- Teyit 800 hedefte bir yön ve başarı kontrolüdür. Protokole göre gerçek etki sıfır olsa bile yaklaşık %49
  olasılıkla geçer, yani tek başına üstünlük kanıtı değildir.
- Seçim kümesi N4'ün seçiminde de kullanılmıştı. Teyit kümesi bu seçimlerin hiçbirinde kullanılmadı.
- Sonuçlar üç eğitilmiş tohuma ve 5+ katmanının pratikte d₀ = 5 olmasına koşulludur.
- Türkçe oyun grafı en çok okunan 30.000 maddeden oluşuyor. Tüm Vikipedi'ye doğrudan genelleme yapılmaz.

## 6. Öneri ve duruş

Teyit geçti. Protokole göre bir sonraki adım, `sets_v2` nihai testinde (3.000 hedef × 4 = 12.000 görev) aynı
dondurulmuş modellerle önceden yazılmış tam karar kuralının uygulanmasıdır:
- birincil koşul: ΔSPL ve başarı farkı için iki taraflı %95 alt sınırlar (> 0 ve ≥ −0,02);
- ikincil aile: uzak etki, H ve PPO-Full − tam eşik; Holm.

Bunu öneriyorum, ama **nihai test için ayrı ve açık onay gerekiyor**. Nihai test dosyası açılmadı, okunmadı,
karması hesaplanmadı ve hiçbir iş kuyruğa konmadı.
