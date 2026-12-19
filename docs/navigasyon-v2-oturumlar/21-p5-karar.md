# 21 · P5 · Son değerlendirme ve v2 protokolü · devir raporu

19 Aralık 2026 · Oturum 12:10–12:16 · Dal `nav/v2`, HEAD `d3c8b33` · Yalnız CPU

**Oturum durumu: TAMAMLANDI.**

**Ana sonuçlar:**

- Karar belgesi: [navigasyon-v2-karar.md](../navigasyon-v2-karar.md).
- **Yeni v2 PPO eğitimi önerilmiyor.**
  - Ön kayıttaki N4+ kurulum eşiği 17'de sağlanmadı: H7 +0,58, H8 +0,04 puan; eşik +2 puan ve alt sınır > 0.
  - Bu yüzden I = G(N4+) − G(N4) ölçülemez. İki sıralayıcı × üç karar yöntemi tasarımı plan gereği yazılmadı.
- **Etkiler birbirinden ayrıldı.**
  - **Erişilebilirlik:** iki öneri 1.228, H1 2.137 görev.
  - **Aday üretimi:** H6 +159, H8 +216 görev. Tek adım kazancı yalnız d = 2'de.
  - **Bilgi rejimi:** H8 − H6 +57 [+10, +102].
  - **Seçici:** D − B SPL +0,0014 [−0,0061, +0,0088], başarı +1,94; D − C SPL +0,0019; G − B SPL −0,0002.
  - **Kayıpların kaynağı:** ilk optimum kayıplarının %80–83'ü aday sınırından geliyor.
- **Güç senaryoları** (vekil varyans: 20A D − B, hedef SE'si SPL 0,384 puan).
  - Etkileşim I için 800 hedefte en küçük saptanabilir etki, %80 güçle, korelasyon ρ'ya göre:
    - yalnız görev belirsizliği: 0,76–1,52 SPL puanı;
    - yeni tohumlar dahil: 1,0–1,7 SPL puanı.
  - Gerçek veriden bir "plasebo" etkileşim kuruldu: (D − B) − (C − B′). Sonuç +0,03 ± 0,27 puan, ρ = 0,75.
  - Ölçülen G(N4) yalnız +0,14 SPL puanı.
  - Henüz eğitilmemiş PPO veya N4+ için hiçbir sonuç tahmin edilmedi.
- **Önerilen tek sonraki karar** (yalnız öneri):
  - İkinci nesil RL-katkısı hattı kapatılsın; v1 PPO-Full uygulama referansı olarak dondurulmuş kalsın.
  - Aday üretimi ancak ayrı bir yeni plan ve ön kayıtla ele alınsın.
- **Kullanıcı kararları** bu oturumda kayda geçti: 20D (CMA-ES) atlandı; G "ek kanıt" olarak girdi.
- Yeni oyun, veri kümesi, RL, teyit, nihai test veya Git yazma işlemi yok.

## 1. Başlangıç

- 12:10'da başladı. Dal `nav/v2`, HEAD `d3c8b33`. Kullanıcı 20B ve 20C'yi bu commit'le kaydetti.
- **Önceden kalan, bu oturuma ait olmayan değişiklikler:**
  - `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`;
  - `docs/navigasyon-v2-oturumlar/18B-p3-as6.md` ve `pyproject.toml` (20A'dan kalan);
  - kullanıcının iki dosyası: `docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`.
- **Önkoşul.** 09–20C raporlarının hepsi TAMAMLANDI durumunda.
  - 16 ve 20D kullanıcı kararıyla atlandı.
  - 17'deki N4+ KOŞUL SAĞLANMADI kararı kayıtlı.
  - Eksik zorunlu aşama yok.
- **Süre.** Kullanıcı "zaman sorunumuz yok" dedi; 60 dakikalık varsayılan sınır kaldırıldı. Oturum yaklaşık 6
  dakika sürdü.
- 1 işçi kullanıldı. GPU, ağ ve arka planda iş yok.

## 2. Bütünlük denetimi

- Yalnız yayımlanmış raporlar ve 21'in kullandığı geliştirme kayıtları okundu. Korumalı teyit, test, arşiv ve
  5. aşama dosyaları açılmadı, taranmadı, karmaları hesaplanmadı.
- Okunan kayıtların karmaları 20C'nin `check.json` kaydıyla aynı:

  | Kayıt | Karma |
  |---|---|
  | 20A bildirimi | `204feafc…` |
  | D tohum 0 / 1 / 2 | `118cac6e…` / `5bd4d7ef…` / `6b62bbc6…` |
  | 20C bildirimi | `625c82ee…` |
  | 20C sürüm seçimi | `5e9fc26a…` |

- **Kayıtlardan yeniden hesaplanan kontrol değerleri** (SPL × 100; raporlarla aynı):
  - D − B: SPL +0,14, başarı +1,94;
  - G − B: SPL −0,02, başarı +0,97;
  - D − C: SPL +0,19;
  - D − A: SPL +6,44, başarı +3,28;
  - B′ ile C'den kurulan karşıtlıklar da raporlarla uyumlu.

## 3. Güç hesabı (`v2_local/21/power.json`)

**Komut:** `python -m nav_v2_decision power`. 1,6 sn sürdü; yeni oyun yok.

**Yöntem.**

- Bütün karşıtlıklar 20A ile aynı biçimde toplandı:
  - görev içi ortalama;
  - dört katman eşit ağırlıklı;
  - 800 hedef, 2.000 ortak çekim, tohum 0.
- Senaryo ızgarası:

  | Parametre | Değerler |
  |---|---|
  | ρ | 0 / 0,25 / 0,5 / 0,75 |
  | Hedef sayısı | 800 / 1.600 / 3.000 |
  | PPO kolu başına tohum | 3 / 5 |
  | Etki | 0,5 / 1 / 2 / 3 SPL puanı |

- Hesap normal yaklaşımla yapıldı: iki yönlü %5, güç %80 ve %90.
- **Tohum bileşeni.** D_s − B nokta tahminlerinin SD'si (SPL 0,30 puan), her PPO kolu için 2σ²/k olarak eklendi. B
  deterministik.

**Tablolar** karar belgesinin 5. bölümünde.

**Sınırlar.**

- Vekil varyans, aynı iki eylem ve R0 koşullarından geliyor.
- N4+ ile rotalar değişeceği için gerçek varyans ve ρ farklı olabilir.
- Tohum SD'si yalnız üç değerden.
- **Yeni bağımsız görev planı.** Yayımlanmış sayılara göre hiç kullanılmamış test hedefi en çok 419. Senaryoların
  1 SPL puanı için gerektirdiği yaklaşık 900–1.900 hedefe yetmiyor. Kesin sayım korumalı dosyaları gerektirdiği için
  yapılmadı.

## 4. Dosyalar, çıktılar, komutlar ve testler

**Bu oturumda yeni:**

- `src/nav_v2_decision.py` (`8d751850…`)
- `tests/test_nav_v2_decision.py` (`994fdc10…`)
- `docs/navigasyon-v2-karar.md`
- `docs/navigasyon-v2-oturumlar/21-p5-karar.md`

**Bu oturumda değiştirilen:** `docs/README.md`. Yalnız karar belgesine giden bir satır eklendi; başka satır
değişmedi.

**Yerel çıktı:** `data/interim/trwiki/20261001/nav/v2_local/21/power.json` (`ee16f65b…`).

**Testler ve statik denetim:**

```
python -m pytest -q tests/test_nav_v2_decision.py tests/test_nav_dagger.py tests/test_nav_four_agents.py
python -m ruff check src/nav_v2_decision.py tests/test_nav_v2_decision.py
```

- 29 test geçti; 5'i yeni.
- Ruff temiz.
- Yeni testlerin kapsadığı alanlar:
  - MDE ile güç arasındaki tutarlılık;
  - etkileşim SE'sinin sınırları;
  - SE ölçeklemesi ve gereken hedef sayısı;
  - tohum SE'si ve başarı marjı gücü;
  - ortak çekimlerde fark-farkı SE'sinin bootstrap tekrarlarıyla aynı çıkması.

## 5. Commit önerisi (yalnız öneri)

```
Write the second-generation decision report and power scenarios for the RL-contribution interaction (P5, session 21)
```

**Önerilen dosyalar:**

- `src/nav_v2_decision.py`
- `tests/test_nav_v2_decision.py`
- `docs/navigasyon-v2-karar.md`
- `docs/navigasyon-v2-oturumlar/21-p5-karar.md`
- `docs/README.md` (tek satır)

Veri önerilmiyor.

20A'dan kalan `18B-p3-as6.md` ve `pyproject.toml` ayrı commit olabilir. 10 raporundaki değişiklik ve kullanıcının
iki dosyası dışarıda kalmalı.

## 6. Codex incelemesi

**İncelenecek:**

- `docs/navigasyon-v2-karar.md`
- bu rapor
- `src/nav_v2_decision.py`

**En önemli bulgu.** N4+ kurulmadığı için ikinci neslin ana sorusu (I) bu çalışmada ölçülemez. Ölçülebilen RL katkısı
G(N4) SPL'de +0,14 puan. Saptanabilir bir I için bunun yaklaşık yedi katı bir değişim gerekir.

**Codex şunlara bakmalı:**

- Plasebo etkileşimin (D − B) − (C − B′) SE'si ve ρ dayanağı.
- Tohum bileşeninin 2σ²/k olarak eklenmesi.
- Yayımlanmış sayılardan çıkarılan 419 test hedefi sınırının yalnız üst sınır olması.

**Kullanıcı kararı.** İkinci nesil RL-katkısı hattı kapatılsın mı? v1 PPO-Full (ya da eşdeğer C ağacı) uygulama
referansı olarak dondurulsun mu?

**21 burada bitti.** Bu son duraktır. Yeni veri kümesi, PPO, teyit, nihai test veya Git işlemi yok. Kullanıcı yeni
prompt vermeden başka aşamaya geçilmeyecek.
