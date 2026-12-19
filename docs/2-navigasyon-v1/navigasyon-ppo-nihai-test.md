# Navigasyon PPO nihai testi

*[English version](navigasyon-ppo-nihai-test.en.md)*

17 Aralık 2026. Protokol v2 (6. bölüm, karar 7) ve Ek v2.1 ([navigasyon-protokolu.md](navigasyon-protokolu.md)).
Önceki adımlar: [pilot](navigasyon-ppo-pilot.md) ve [teyit](navigasyon-ppo-teyit.md). Nihai test, teyit geçtikten
sonra kullanıcının 17 Aralık 2026'daki ayrı onayıyla bir kez çalıştırıldı.

## Karar özeti

**NİHAİ TEST GEÇTİ.** `sets_v2` test kümesinde (3.000 test hedefi × 4 katman = 12.000 görev) dondurulmuş üç
PPO-Full modeli, N4'ü SPL'de geçti ve başarıyı korudu.

| Birincil ölçüt (PPO-Full − N4) | Tahmin | İki taraflı %95 aralık | Koşul | Sonuç |
|---|---|---|---|---|
| Genel ΔSPL | **+0,0602** | [+0,0537; +0,0667] | alt sınır > 0 | **geçti** |
| Başarı farkı | **+3,36 yp** | [+2,61; +4,05] yp | alt sınır ≥ −2 yp | **geçti** |

- SPL alt sınırı +0,0537, pratik önem referansı olan +0,03'ü aşıyor. Protokole göre **"en az +0,03 SPL"** iddiası
  kurulabilir.
- Üç tohumun her biri ayrı ayrı da aynı yönde. ΔSPL alt sınırları +0,053 ile +0,055 arasında.

**İkincil aile** (birincil karar sağlandığı için sınandı; tek yanlı, aile düzeyinde α = 0,025, Holm):

| Etki | Tahmin | Tek yanlı p | Holm sırası ve sınırı | Sonuç |
|---|---|---|---|---|
| E1 uzak etki, PPO-Full − N4 (d = 4 ve 5+) | +0,0514 | 0,0001 | 1; 0,0083 | **reddedildi: uzak görevlerde üstünlük** |
| E3 PPO-Full − dondurulmuş tam eşik | +0,0450 | 0,0001 | 2; 0,0125 | **reddedildi: eşik kuralına üstünlük** |
| E2 H (uzak etki − yakın etki) | −0,0176 | 1,0000 | 3; 0,025 | reddedilemedi |

p = 0,0001 = 1/(B + 1); yani 10.000 bootstrap çekilişinin hiçbiri sıfıra ya da altına inmedi.

H hipotezi reddedilemedi: **"kazanç uzaklıkla büyür" iddiası kurulamaz**. H'nin tahmini negatif. Kazanç d = 2'de
en büyük, d = 3, 4 ve 5+'da birbirine yakın. Bu son gözlem sınanmış bir hipotez değil, betimlemedir.

## 1. Birincil karar ve katmanlar

**Yöntem.**
- Her görevde üç tohumun SPL ve başarısı önce oyun içinde ortalandı, sonra aynı görevin N4 değeri çıkarıldı.
- Dört katman eşit ağırlıkla birleştirildi.
- Aralıklar `nav_metrics.target_bootstrap` ile alındı: hedefler dört katmanıyla birlikte yeniden örneklendi,
  2.000 tekrar, tohum 0, yüzdelik aralık.
- Karar kuralı, tohumlar ve uygulama ayrıntıları test açılmadan önce `registration.json`'a yazıldı.

| d₀ | ΔSPL [%95] | Başarı farkı, yp [%95] |
|---|---|---|
| 2 | +0,0872 [+0,0780; +0,0964] | +3,82 [+3,04; +4,62] |
| 3 | +0,0509 [+0,0434; +0,0589] | +3,51 [+2,70; +4,27] |
| 4 | +0,0500 [+0,0422; +0,0576] | +3,14 [+2,32; +3,97] |
| 5+ | +0,0529 [+0,0448; +0,0607] | +2,96 [+2,17; +3,72] |
| **Genel** | **+0,0602 [+0,0537; +0,0667]** | **+3,36 [+2,61; +4,05]** |

**Tohum düzeyi** (her tohum N4'e karşı, aynı bootstrap; aralıklar ortalanmadı):

| Tohum (kayıt) | ΔSPL [%95] | Başarı farkı, yp [%95] | Uzak etki | H |
|---|---|---|---|---|
| 0 (200k) | +0,0593 [+0,0526; +0,0660] | +3,23 [+2,45; +3,98] | +0,0525 | −0,0137 |
| 1 (300k) | +0,0616 [+0,0552; +0,0681] | +3,64 [+2,86; +4,38] | +0,0513 | −0,0207 |
| 2 (300k) | +0,0597 [+0,0531; +0,0663] | +3,21 [+2,45; +3,93] | +0,0505 | −0,0185 |

## 2. Ölçümler

Oranların paydası tüm görevlerdir. **Optimal** kazanılıp L = d₀ olan görevler, **≤ 1 fazla** kazanılıp L ≤ d₀ + 1
olan görevlerdir. Genel değerler dört katmanın eşit ağırlıklı ortalamasıdır.

| Politika | Başarı | SPL | Optimal | ≤ 1 fazla | Kazanılanda medyan ek tık |
|---|---|---|---|---|---|
| N4 | 0,7798 | 0,4406 | 0,2071 | 0,3466 | 2 |
| Dondurulmuş tam eşik (τ = 2,630) | 0,7849 | 0,4558 | 0,2092 | 0,3414 | 2 |
| PPO-Full tohum 0 | 0,8120 | 0,4999 | 0,2569 | 0,4037 | 2 |
| PPO-Full tohum 1 | 0,8162 | 0,5022 | 0,2579 | 0,4079 | 2 |
| PPO-Full tohum 2 | 0,8118 | 0,5003 | 0,2553 | 0,4044 | 2 |
| **PPO-Full ortalaması** | **0,8133** | **0,5008** | **0,2567** | **0,4053** | 2 |

**Katmanlara göre** (N4 → PPO-Full ortalaması):

| d₀ | Başarı | SPL | Optimal | ≤ 1 fazla | Medyan ek tık |
|---|---|---|---|---|---|
| 2 | 0,789 → 0,827 | 0,420 → 0,507 | 0,231 → 0,320 | 0,374 → 0,469 | 2 → 1 |
| 3 | 0,776 → 0,811 | 0,423 → 0,474 | 0,198 → 0,234 | 0,341 → 0,384 | 2 → 2 |
| 4 | 0,777 → 0,808 | 0,453 → 0,503 | 0,214 → 0,245 | 0,343 → 0,389 | 2 → 2 |
| 5+ | 0,777 → 0,807 | 0,466 → 0,519 | 0,185 → 0,228 | 0,329 → 0,380 | 2 → 2 |

5+ katmanında 3.000 görevin 2.972'si d₀ = 5, 27'si d₀ = 6, biri d₀ = 8. SPL gerçek uzaklıkla hesaplandı.

**Eşik kuralı.** N4'e göre farkı +0,0153 (betimsel). Seçimde bu fark +0,0193'tü. Kazancının çoğu d = 2'den
geliyor; d = 3 ve 4'te N4'ün altında.

**Kayıplar.**
- Bütün kayıplar bütçeden (100 tık); çıkmaz sayfa ya da seçeneksiz kayıp yok.
- Kayıp sayıları: N4 2.643, eşik 2.581, PPO-Full 2.256 / 2.206 / 2.258.

**Kendi kazandıkları ve ortak kazanılanlar** ayrı tutuldu. Ortak kazanılanlarda paydalar her iki ajanın da
kazandığı görevlerdir.

| Tohum | Ortak kazanılan (payda) | Eşleştirilmiş tık farkı PPO − N4 | PPO kendi kazandıklarında ort. tık | N4 kendi kazandıklarında ort. tık |
|---|---|---|---|---|
| 0 | 9.175 / 12.000 | −3,37 | 12,86 | 15,74 |
| 1 | 9.214 / 12.000 | −3,62 | 13,03 | 15,74 |
| 2 | 9.212 / 12.000 | −3,53 | 12,62 | 15,74 |

Katmanlara göre eşleştirilmiş fark her tohumda −3,3 ile −3,9 tık arasında. Paydalar katman başına yaklaşık 2.280–2.340
görev.

**Davranış.**
- PPO-Full kararlarının ~%61–74'ünde a1'i seçti: ilk tıkta 2.465–3.263, sonraki kararlarda 182.776–220.837 kez.
  Pilottaki davranışla uyumlu.
- Karar gerektirmeyen 627 görev her politikada aynı sonuçlandı.

## 3. Yorum ve sınırlar

- **Kazanç nereden geliyor?** Başarı (+3,4 yp), optimal oran (+5,0 yp) ve "≤ 1 fazla" oranı (+5,9 yp) birlikte
  arttı. Ortak kazanılan görevlerde PPO ~3,5 tık daha az kullandı.
- **SPL artışı ne anlama gelmiyor?** Ajanın uzun vadeli plan yaptığının kanıtı sayılmaz. PPO yalnız N4'ün ilk
  adayıyla Bilge'nin adayı arasında seçim yapıyor. Pilotta bu seçim sıralama farkına sıkı bağlıydı.
- **Kazancın kaynağı ayrıştırılmadı.** Pilotta önerilen karıştırılmış özellik kontrolü çalıştırılmadı. Kazancın ne
  kadarının özelliklerden, ne kadarının yüksek a1 oranından geldiği bilinmiyor.
- **Önceki tahminlerle tutarlılık.** Seçim (+0,064), teyit (+0,063) ve nihai test (+0,060) genel farkları birbirine
  çok yakın.
- **Test hedeflerinin önceki kullanımı.** Protokol bunun açıkça raporlanmasını istiyor.
  - Yönlü çift kesişimi bütün eski dosyalarla sıfır.
  - Hedef kesişimleri (dosya başına; `active_sets.json`):
    - 5. aşama 3. turun nihai testi: 2.622;
    - 1. turun nihai testi: 1.776;
    - eski kapı testi: 1.038;
    - arşivlenmiş `sets_v1` testi: 534.
  - Bu hedefler hiçbir modelin eğitiminde kullanılmadı.
  - 4. aşamanın test çiftleri saklanmadığı için "hiç kullanılmamış hedef" iddiası kurulmaz.
- **Genelleme sınırı.** Sonuçlar Türkçe Vikipedi'nin en çok okunan 30.000 maddesinden oluşan grafa, G1 oyun
  koşuluna (k = 10, bütçe 100, geri dönüş yok) ve üç eğitilmiş tohuma koşulludur. 5+ katmanı pratikte d = 5'tir.

## 4. Bütünlük ve yeniden üretim

**Ön kontrol** (test verisi açılmadan):
- Doğrulananlar:
  - modeller ve başarı korumaları;
  - pilot kilidi ve kilitli kod;
  - teyit kararının "geçti" olması;
  - `threshold.json` (`837ca785…`, τ = 2,6296);
  - `active_sets.json`'daki test yolu ve karması (`21c2bbaf…`).
- Yeni kod yalnız geliştirme verisinde doğrulandı:
  - karar kodu kayıtlı seçim sonuçlarında pilot raporunun aralıklarını birebir verdi;
  - eşik kuralı sarmalayıcısı 200 seçim görevinde kayıtlı eşik oyunlarıyla aynı sonucu verdi.

**Güvenli çalıştırıcı** `src/nav_ppo_final.py` (commit `013a2b7`).
- `run`, `sets_v2/test.npz` dosyasını yalnız çözümlenmiş yol ve karma kayıtla eşleşirse açar.
- Komut satırı alternatif küme, yol veya model kabul etmez.
- Kilit dosyaları, parça günlüğü ve üzerine yazma koruması teyitteki gibi çalışır.

**Veri bütünlüğü** (`integrity.json`):
- 12.000 kayıt ve benzersiz çift, 3.000 hedef; her hedefte dört katmandan birer görev.
- Uzaklıklar BFS ile aynı.
- Hedeflerin hepsi test bölümünde; eğitim ve doğrulamada hedef yok.
- Seçim, ara kayıt ve eğitim havuzuyla kesişim 0. Teyitle kesişim manifest kaydına göre 0; teyit kümesi yeniden
  açılmadı.

**Koşu bütünlüğü.**
- 1.200 parçanın hepsi bir kez gönderildi ve kaydedildi; parça karmaları günlükle eşleşiyor.
- 5 politika × 12.000 = 60.000 oyun; her görev her politikada tam bir kez.
- NaN yok; kazanılan oyunlarda 100'den fazla ya da d₀'dan az tık yok.
- Kesinti, yeniden deneme ya da yeniden oynatma olmadı.

**Kayıtlar** (`data/interim/trwiki/20261001/nav/ppo_final_v1/`, yerel, Git dışında):

| Dosya | SHA-256 |
|---|---|
| `registration.json` | `c51d31984c77b09426b940868895a1fa2d2cbe0b777e18be5497ef7d57f047dc` |
| `integrity.json` | `d60eaab2e81b0ac17465a241b0ab3ccb6bbd72e587a83d7ba304b5525722b3cb` |
| `results.npz` | `9c8d3ed678803390377ef60c6133a7b05375265e6d9e7623a5943d7d330f2d20` |
| `run_manifest.json` | `3e24b5ff8f057e6c08ce7b95966520959af45caa36b34a6205c607d0818671cf` |
| `decision.json` | `00fad55881add014832d3a2414b1e2b0c75506369f50fea938df24413784c545` |
| `journal.jsonl` | `3a402e0b9ac72d87a3f8f81a4568706e812cf8cfbdbecefbe1b84d2a4e2ff9d9` |

Modeller:
- N4 `f02cecbb…`;
- PPO-Full `3bcf3f77…` (tohum 0, 200k), `9d5f88dd…` (tohum 1, 300k), `ba03b7c1…` (tohum 2, 300k).

**Komutlar** (`src/` içinden):

```
python -m nav_ppo_final precheck --workers 2
python -m nav_ppo_final run --workers 2
python -m nav_ppo_final report
```

**Süre ve kaynaklar.**
- Koşu 4.424 s (~74 dk): 2 işçi, yalnız CPU, 11:35–12:48.
- Rapor hesabı 56 s.
- Boş RAM 1,8–3,2 GB arasındaydı.

**Testler.**
- `tests/test_nav_ppo_final.py`: 6 sentetik test. Kapsadığı durumlar:
  - hedef × katman matrisi;
  - kendi bootstrap çekilişlerinin `target_bootstrap` ile aynı aralıkları vermesi;
  - tek yanlı p;
  - Holm'un adım adım durması;
  - birincil karar sınırları;
  - ikincil aile;
  - tekrar çalıştırma korumaları.
- İlgili toplam 64 test geçti; `ruff check src tests` temiz.

**Uygulama notu.** Tohum ortalaması kayan noktada ~1e-17 kadar sapabilir. Bu yüzden bir sınıra 1e-12'den yakın
değerler sınıra eşit sayılır. Bu kural testten önce kaydedildi; sonuçlar sınırlardan çok uzak olduğu için kararı
etkilemedi.

**Sapmalar.** Yok.

**Yerel commit'ler** (push yok):
- `013a2b7`: nihai test çalıştırıcısı ve testleri; testten önce;
- `ba4249a`: bu rapor ve README bağlantısı.

## 5. Sonuç

Önceden kaydedilmiş kurallarla:
- RL ile eğitilmiş iki eylemli PPO-Full politikası, aynı bilgi ve oyun koşulunda en iyi denetimli sıralayıcıyı
  (N4) SPL'de geçti.
- Başarıyı korudu; aslında başarı da arttı.
- Uzak görevlerde ve dondurulmuş eşik kuralına karşı üstünlük gösterdi.
- Kazancın uzaklıkla büyüdüğü gösterilemedi.

Protokolün bu hattındaki teyit ve nihai test adımları tamamlandı. Yeni bir deney ya da eğitim başlatılmadı.
