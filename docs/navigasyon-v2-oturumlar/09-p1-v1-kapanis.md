# 09 · P1 · v1 denetimi ve ön kayıt · devir raporu

18 Aralık 2026 · Oturum 11:02–11:20 (yaklaşık 20 dakika; süre sınırı yok) · Dal `nav/v2`, HEAD `fbdf048`

**Durum: TAMAMLANDI.** Sonraki inceleme: Codex (09 kapısı). **Engel yok.** Ön kayıttaki eşikler ve 7 açık madde
kullanıcı kararı bekliyor. 10 numaralı aşama bu kararlar olmadan da başlayabilir (dizin hazırlığı eşiklere bağlı
değil).

## 1. Başlangıç denetimi (Git salt okunur)

- Dal `nav/v2`, HEAD `fbdf048` ("Define navigation v2 research plan…"). `docs/navigasyon-v2-calisma-plani.md`
  izleniyor ve commit'li. Rota tanısı kodu, raporu, tanı planı ve kısa yol notları da commit'li (`21f7572`,
  `4ed3ce2`, `fbdf048`).
- Oturum başında izlenmeyen yalnız kullanıcının iki dosyası vardı: `docs/literatur-incelemesi.md` ve
  `docs/yapilanlar-ve-kod-rehberi.pdf`. İkisine dokunulmadı.
- README'de çalışma kopyası CRLF satır sonu kullanıyor. Git bunu LF'ye çevireceği uyarısını veriyor. Bu durum
  oturumdan önce de vardı. Eklenen satırlar aynı satır sonuyla yazıldı.
- `nav/v2` dalı oturumdan önce, kullanıcının sohbetteki açık isteğiyle açıldı. Oturum içinde hiçbir Git yazma
  işlemi yapılmadı.

## 2. v1 kimlikleri (P1.2)

`python -m nav_v2_checks` (src içinden) ile doğrulandı. Kayıt `nav/v2_local/09/checks.json`
(SHA-256 `8222dc7e…`).

| Model | SHA-256 | Kayıtlı adım | Pilot seçimi |
|---|---|---:|---|
| N4 `rankers_v1/C_lambdarank.txt` | `f02cecbb109f…` = kayıtlı değer | — | Protokol v2 referansı |
| PPO-Full tohum 0 `checkpoint_200k.zip` | `3bcf3f77cd99…` = kayıtlı | 200.000 | 200k |
| PPO-Full tohum 1 `checkpoint_300k.zip` | `9d5f88dd726d…` = kayıtlı | 300.000 | 300k |
| PPO-Full tohum 2 `checkpoint_300k.zip` | `ba03b7c1ac3c…` = kayıtlı | 300.000 | 300k |

- Adım sayıları Stable-Baselines3 dosyasındaki `num_timesteps` alanından okundu. PPO gözlem uzayı 12 boyutlu, eylem
  sayısı 2, γ = 1. Model yüklenmedi.
- Her karma `checkpoint_choice.json`'daki seçili satırla tek başına eşleşiyor. Teyit ve nihai test
  çalıştırıcılarındaki (`nav_ppo_confirm.py`) sabitlerle de aynı.
- Seçim kümesi `load_development_set("selection")` ile açıldı: 3.200 görev, 800 hedef, katman başına 800.
  Üç PPO seçim kaydı (`seed*_full.npz`) ve N4 kaydı aynı başlangıç, hedef ve uzaklıkları taşıyor.

## 3. N4'te t → v göstergesi yok (P1.1)

- `C_lambdarank.txt` başlığındaki 10 özellik: `tfidf/multilingual/berturk/bilge_title_sim`,
  `tfidf/multilingual/berturk/bilge_page_sim`, `log_degree`, `step`.
- Kodda (`features.py`) `log_degree` adayın **çıkış** derecesidir (`graph.out_degree()`). Bu, giriş derecesi
  farklı olan sentetik bir grafta test edildi.
- Hedef girişinde aday bağlantısı göstergesi, giriş derecesi, BFS uzaklığı ve görev kimliği yok. PPO'nun 12
  gözlemi (`nav_env.FEATURES`) de bu alanları içermiyor.
- Metin benzerlikleri dolaylı bir sinyal taşıyabilir (adayın adı hedef girişinde geçiyorsa). Bu
  [ön kayıtta](../navigasyon-v2-onkayit.md) 2.1'de kayıtlı.

## 4. Rota tanısının denetimi (P1.3)

Oyunlar tekrar oynatılmadı. `nav_route_report.py`, kayıtlı `route_audit_v1/replay.npz` ve `limits.npz`
dosyalarından yeniden çalıştırıldı (çıktı `nav/v2_local/09/route_report.json`, SHA-256 `7b0ca6ee…`).
[Rota tanısı](../navigasyon-v1-rota-tanisi.md) raporundaki bütün sayılar birebir yeniden elde edildi.
**Kanıtlanmış bir hata bulunmadı. Önceki sonuçlarda değişiklik yapılmadı.**

| Denetlenen iddia | Yeniden hesaplanan | Payda |
|---|---|---|
| İlk hataların iki veya üç tık kala gerçekleşme oranı | %87,87 (6.229 / 7.089) | Üç tohumda ilk hatalar |
| İki tık kala ilk hata oranı | %58,42 (3.528 / 6.039) | O ana kadar optimum kalmış adımlar, anlaşmalar dahil |
| Sonradan iki tık kalmışlarda ilk hata | 1.884 / 3.639 (%51,77) | d₀ ≥ 3, iki tıka hatasız gelen rotalar |
| İlk tıkta tek doğru öneri | 797 görev; PPO 604 / 602 / 597 doğru (%75,41) | Öneriler farklı ve yalnız biri uygun |
| Doğru yönde ilk tık | 2.135 / 2.331 (%91,59) | En az bir öneri uygun; 1.534'ünde ikisi de uygun |
| Tüm kararlarda PPO doğruluğu | %47,62 (karar başına), %65,27 (8.044 kayıtta oyun başına) | 54.266 ayırt edici karar |
| İki öneriyle tam optimum rota | 1.228 / 3.200 (%38,38) | Katman başına 334 / 259 / 316 / 319 |
| N4 ilk 10 ile tam optimum rota | 2.137 / 3.200 (%66,78) | — |
| Kaçırılan optimumların üç sınıfı | 1.063 / 909 / 391 (ortalama 2.363) | 7.089 kayıt / 3 tohum |
| SPL ayrıştırması (seçim) | 0,064360 = 0,052408 + 0,011952 (%81,43) | Bütün tohum × görev eşleşmeleri |
| Davranış kontrolleri (ilk tık) | PPO %75,41; rastgele %43,91; karıştırma %56,96 | 3 × 797 |

**Paydalar ve tanımlar test edildi.**

- **Tek doğru öneri koşulu:** anlaşmalar ve iki önerinin de uygun ya da uygunsuz olduğu durumlar dışarıda.
- **Kalan uzaklık paydaları:** riskteki adımlar anlaşmaları içeriyor, ilk hatadan sonraki adımları içermiyor.
  5 ve üzeri kalan uzaklık tek satırda.
- **Başlangıç ile kalan uzaklığın ayrımı.**
- **Alternatif optimum dallar:** küçük graflarda tam tarama ile karşılaştırıldı. Önceki optimum dal farklı
  seçilseydi daha ucuz bir devam yolunun bulunabildiği durum da sınandı.
- **SPL ayrıştırması:** iki terimin paydası bütün eşleşmeler; ortak kayıplar da dahil.

**Kayıtlara dair notlar.**

- Davranış kontrolleri tablosunda "Tüm adımlar" satırı tohumların birleştirilmiş oranı. Tohum ortalaması ilk tıkta
  aynı, tüm adımlarda en çok 0,02 yüzde puan farklı. Rapor tutarlı, düzeltme gerekmiyor.
- Teyit ve nihai test satırlarındaki SPL ayrıştırması bu oturumda doğrulanamadı; kapalı kayıtlar açılmadı.
  Genel farkları (0,063043 ve 0,060241) yayımlanmış raporlarla aynı.

## 5. Raporların karşılaştırılması

| Kaynak | Kullanılan sayı | Tutarlılık |
|---|---|---|
| Plan "Başlangıç noktası" | Başarı %81,33, SPL 0,5008, Optimal@0 %25,67, Optimal@1 %40,53 | Nihai test raporuyla aynı |
| Plan | %87,87, %38,38, %66,78 | Rota tanısıyla ve yeniden hesapla aynı |
| Kısa yol notları | N4, hep Bilge, eşik ve ilk tık eşiği satırları | Pilot tablosuyla aynı (yuvarlama içinde) |
| Kısa yol notları | Optimal@0 üst sınırı %72,84 (2.331 / 3.200) | Kayıtla aynı |
| Teyit ve nihai test | ΔSPL +0,0630 ve +0,0602 | Rota tanısındaki genel farklarla aynı |

**Adlandırma çakışması.** Planın "v2 protokolü", mevcut "protokol v2" (16 Aralık) ile aynı adı taşıyor. Ön kayıtta
yeni protokol için "ikinci nesil protokol" adı önerildi (açık madde 1).

## 6. Belge güncellemeleri

- [Kısa yol notları](../navigasyon-kisa-yol-notlari.md):
  - 18 Aralık tarihli bir güncelleme kutusu eklendi;
  - teyit ve nihai test satırlarına "17 Aralık'ta bir kez oynandı, geçti" eklendi;
  - hep Bilge satırı pilotun seçim sonucu olarak kaynaklandı;
  - araştırma hedefleri için tarihsel not eklendi.

  Eski ifadeler silinmedi.
- [Belge dizini](../README.md):
  - beş yeni bağlantı eklendi: tanı planı, rota tanısı, çalışma planı, ön kayıt ve oturum klasörü;
  - "Aşamaların durumu" tablosuna navigasyon araştırması satırı eklendi.

  Kullanıcının kısa yol notları satırı korundu.

## 7. Kaynaklar ve döküm (P1.4)

| Kaynak | Ölçülen |
|---|---|
| CPU | Intel i7-12700H, 20 mantıksal işlemci |
| RAM | 15,71 GiB toplam; ölçüm anında 4,11–4,2 GiB kullanılabilir |
| GPU | RTX 3060 Laptop, 6.144 MiB, 5.994 MiB boş, sürücü 610.47, CUDA kullanılabilir (torch 2.14.1+cu132) |
| Disk | C: 173 GiB boş |
| Döküm | `trwiki-20261001-pages-articles.xml.bz2`, 1.058.277.475 bayt, SHA-1 Wikimedia listesiyle aynı (`ddad2845…`), SHA-256 `0c77ec62…`; yönlendirme, sayfa ve pagelinks tabloları yerelde ve doğrulanmış |
| Bilge | `data/raw/models/Bilge-embedding-1B` (2,4 GB) yerelde |
| MiniLM | `paraphrase-multilingual-MiniLM-L12-v2` Hugging Face önbelleğinde (470,6 MB ağırlık) |

**Okuma denemesi** (40 MiB sıkıştırılmış önek, tek işçi):

- 5,6 sn sürdü; 20.229 sayfa okundu, 11.476'sı ana madde.
- Bunların 3.761'i oyun grafındaki maddelerden. Bu maddelerin ortalama vikimetni 26.428 karakter, sayfa başına
  ortalama 147 bağlantı işareti.
- Akış hızına göre tam dökümün yalnız okunması **yaklaşık 2–3 dakika** (ölçülmüş hızdan tahmin).
- Önekteki 3.761 sayfanın giriş ayrıştırması 0,85 sn sürdü.

**Tahminler (ölçülmedi):**

- **P2 dizini toplamı 5–15 dakika:** tam sayfa cümle ve bağlantı ayrıştırması giriş ayrıştırmasından 5–10 kat
  ağır kabul edildi.
- **Gömme yükü büyük olabilir:** dökümün başındaki maddeler uzun olduğundan ortalama karakter sayısı muhtemelen
  yüksek. Graf bağlantılarını taşıyan benzersiz cümle sayısı birkaç yüz bin ile bir milyon arasında olabilir. Bu
  durumda tam Bilge gömmesi plandaki tabloya göre bir saati aşar ve 16 ayrı onay ister. Gerçek N 10'da ölçülecek.
- **15'teki küçük Bilge denemesi bir saatin altında kalmalı:** 10.000–30.000 benzersiz metinde, eski 49–307
  metin/sn hızlarıyla 1–10 dk.

**Bağımlılıklar.**

- Projede numpy 2.5.4, lightgbm 4.7.0, torch 2.14.1+cu132, stable-baselines3 2.9.2, gymnasium 1.4.0,
  sentence-transformers 6.2.0, transformers 5.20.2, scikit-learn 1.9.1 ve scipy 1.18.1 var.
- **mwparserfromhell, pandas ve lxml kurulu değil.** Ağdan paket indirmek yasak olduğundan P2 ayrıştırıcısı standart
  kütüphane ve mevcut `src/data/articles.py` ile `wikitext.py` üzerine kurulmalı. Karar ağacı için scikit-learn
  mevcut.

## 8. Değiştirilen dosyalar ve çıktılar

| Dosya | Durum | Not |
|---|---|---|
| `docs/navigasyon-v2-onkayit.md` | Yeni | Ön kayıt taslağı |
| `docs/navigasyon-v2-oturumlar/09-p1-v1-kapanis.md` | Yeni | Bu rapor |
| `src/nav_v2_checks.py` | Yeni | Salt okunur kimlik, rota özeti, kaynak ve döküm denetimi; üzerine yazmaz |
| `tests/test_nav_v2_p1.py` | Yeni | 8 test |
| `docs/navigasyon-kisa-yol-notlari.md` | Değişti | Yalnız eklemeler ve parantez içi notlar |
| `docs/README.md` | Değişti | 6 satır eklendi |

Yerel çıktılar (Git dışında), `data/interim/trwiki/20261001/nav/v2_local/09/`:

- `checks.json`, SHA-256 `8222dc7e…`. Şunları içerir:
  - model kimlikleri, döküm karması ve okuma denemesi, kaynaklar ve sürümler;
  - kod karmaları: `nav_v2_checks.py` `d67cc44d…`.
- `route_report.json`, SHA-256 `7b0ca6ee…`.

Önceden var olan ve bu oturuma ait olmayan: `docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`.

## 9. Komutlar ve testler

```powershell
cd src
..\.venv\Scripts\python.exe -m nav_v2_checks --probe-mb 40
cd ..
.venv\Scripts\python.exe -m pytest -q tests/test_nav_v2_p1.py tests/test_nav_route_audit.py
.venv\Scripts\python.exe -m ruff check src/nav_v2_checks.py tests/test_nav_v2_p1.py
```

**19 test geçti** (8 yeni, 11 mevcut rota tanısı testi). Ruff temiz. Geniş test komutu ve kapalı verileri okuyan
denetimler çalıştırılmadı.

Yeni testlerin kapsadığı durumlar:

- N4 özellik adları ve yön göstergesinin yokluğu;
- derecenin çıkış derecesi olması;
- yerel N4 model başlığı (dosya yoksa atlanır);
- PPO'nun 12 gözlemi;
- başlangıç ve kalan uzaklık ayrımı;
- 5+ birleştirmesi ile ilk ve sonraki kararların ayrı sayımı;
- SB3 adım sayısı ve LightGBM başlığının dosyadan okunması;
- döküm denemesinin bayt sınırında durması.

## 10. Commit önerisi (yalnız öneri)

```
P1 checks for the second-generation navigation work and a draft preregistration
```

Önerilen dosyalar:

- `src/nav_v2_checks.py`
- `tests/test_nav_v2_p1.py`
- `docs/navigasyon-v2-onkayit.md`
- `docs/navigasyon-v2-oturumlar/09-p1-v1-kapanis.md`
- `docs/navigasyon-kisa-yol-notlari.md`
- `docs/README.md`: yalnız bu oturumun eklediği 6 satır

Veri ve model önerilmiyor.

## 11. Codex incelemesi ve kullanıcı kararları

İncelenecek rapor bu dosya ve [ön kayıt taslağı](../navigasyon-v2-onkayit.md).

**En önemli kontrol: P2 bağlam ölçümünün yorumu.** Graf bağlantıları `pagelinks` tablosundan geliyor, ham
vikimetinden değil. Bu yüzden şablonla oluşan bağlantılar metinde görünmeyebilir.

- Ön kayıttaki 2.3 eşleme kurallarının bu durumu doğru ayırıp ayırmadığı kontrol edilmeli.
- Ham metinde bulunmayan bağlantı "kaynağı çözülemedi" olarak ayrılıyor, şablon sayılmıyor.
- Bu ayrım yanlış kurulursa P2'deki bağlam ve şablon oranları yanlış yorumlanır.

**Karar bekleyen maddeler** (ön kayıt, 10. bölüm):

1. Yeni protokolün adı.
2. Eğitim örnekleminin kaynağı: PPO havuzu mu, görülmemiş eğitim hedefleri mi (önerilen)?
3. Üç eşik: N4+ kurulum (17), gömme faydası (15), N4+ geçişi (18A).
4. Hedef girişindeki bilgi kutusu bağlantılarının t → v göstergesine girip girmeyeceği.
5. Bölme oranları ve bootstrap tekrar sayısı.
6. Bitiş tarihi.
7. GPU bütçesi.

**09 burada bitti.** Sonraki aşama yalnız kullanıcı 10 numaralı promptu verdiğinde başlar.
