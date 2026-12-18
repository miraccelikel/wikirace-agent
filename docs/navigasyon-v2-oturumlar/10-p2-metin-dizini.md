# 10 · P2 · Yerel metin ve bağlantı dizini · devir raporu

18 Aralık 2026 · Oturum 11:22–12:17 (yaklaşık 55 dakika; süre sınırı yok) · Dal `nav/v2`, HEAD `c35a62f`

**Durum: TAMAMLANDI.** 29.178 maddenin tamamı dizinlendi (eksik sayfa yok). Kapsam ölçüldü. Sonraki inceleme:
Codex (10 kapısı). **Engel yok.** Ajan oyunu, sınıflandırma, gömme ve GPU hesabı yapılmadı.

## 1. Başlangıç denetimi ve kararlar

- Dal `nav/v2`, HEAD `c35a62f` (09'un commit'i). Oturum başında izlenmeyen yalnız kullanıcının iki dosyası vardı
  (`docs/literatur-incelemesi.md`, `docs/yapilanlar-ve-kod-rehberi.pdf`); ikisine dokunulmadı.
- **09 sonrası kullanıcı kararları** [ön kayda](../navigasyon-v2-onkayit.md) işlendi (10. bölüm, değişiklik
  günlüğü). Ön kayıt 18 Aralık 2026 11:22'de onaylandı. 1–5. ve 7. maddeler önerildiği gibi kabul edildi, 6. madde
  (bitiş tarihi) açık. Bu oturumda ön kayıtta başka değişiklik yapılmadı.
- Oturum boyunca Git'te yazma işlemi yapılmadı.

## 2. Girdiler ve kimlikler

| Girdi | Kimlik |
|---|---|
| `trwiki-20261001-pages-articles.xml.bz2` | 1.058.277.475 bayt, SHA-1 `ddad2845…` (Wikimedia listesiyle aynı; 09'da doğrulandı) |
| `trwiki-20261001-page.sql.gz`, `…-redirect.sql.gz` | Grafın kurulduğu tablolar (başlık → sayfa kimliği, en fazla 5 yönlendirme adımı) |
| `subgraph.npz` | 29.178 düğüm, 1.660.743 yönlü bağlantı. Okundu, değiştirilmedi |
| `src/nav_text_index.py` | SHA-256 `fe4faf45…` (son koşunun kodu; `manifest.json`'da kayıtlı) |
| `src/data/wikitext.py` | SHA-256 `46e0cbf3…`. Değiştirilmedi; v1 metinleri ve ana graf yerinde |

Döküm akış halinde okundu (`data.articles.iter_pages`, `iterparse` + `root.clear()`). Sıkıştırılmış dosyanın
ortasından devam edilemediği için biten parçalar korunuyor. Yarıda kalan bir koşu akışı yeniden tarar ve tamamlanmış
sayfa kimliklerini atlar. Parça dosyalarının SHA-256'sı `manifest.json`'da. Girdi veya kod kimliği değişirse koşu
eski parçalarla birleştirmeyi reddediyor.

## 3. Eşleme kuralları ve sentetik testler (P3.1 1–2)

Kurallar ön kayıttaki 2.3 ile aynı. Uygulamada netleşen noktalar:

- **Giriş sınırı:** `lead_section` (v1). Giriş boşsa ilk bölüm (`intro_text` ile aynı). 86 maddede giriş ilk
  bölümden geliyor.
- **Düz metin:** `to_plain_text` adımları aynı sırayla uygulanıyor. Kaldırılan bölgelerdeki bağlantılar
  kaybolmuyor, türüyle kaydediliyor. **Girişin düz metni 29.178 / 29.178 maddede v1 çıkarıcısıyla birebir aynı.**
- **Bağlantı türleri:**

  | Tür | Anlamı |
  |---|---|
  | `prose` | Görünür akan metin |
  | `template` | Ham metindeki bir şablon çağrısının içinde `[[…]]` (bilgi kutusu parametresi vb.) |
  | `table` | Tablo içinde |
  | `ref` | Dipnot içinde |
  | `caption` | Dosya altyazısı içinde |
  | `template_arg` | Bağlantı sözdizimi olmayan şablon parametresi (`{{Bayraksimge\|Brezilya}}`). Kanıt sayılmaz, yalnız iz |

- Yorumlar, `<nowiki>`, `<math>`, `<timeline>`, `<pre>` gibi etiketlerin içindeki `[[…]]` bağlantı sayılmıyor.
  Metinleri v1'deki gibi kalıyor. Yorum içindeki bölüm başlıkları bölüm açmıyor.
- **Yön:** dizin yalnız sayfanın kendi metninde görünen u → v bağlantılarını tutuyor. Ters liste, giriş derecesi,
  uzaklık, görev ve etiket yazılmadı.
- **Tekrar:** her geçiş ayrı satır (sıra, bölüm, cümle ve göreli konum ile). Aday düzeyinde tek sayma sonraki
  aşamalarda bu satırlardan yapılır.

**15 sentetik test** (`tests/test_nav_text_index.py`) şu durumları kapsıyor:

- başlık normalleştirme (Türkçe büyük harf, `#çapa`, `:`, alt çizgi, yönlendirme, oyun dışı madde, çözülemeyen hedef);
- görünen etiket;
- iç içe şablon, bilgi kutusu, tablo, dipnot, yorum, dosya altyazısı ve kategori;
- tekrarlı bağlantı, boş giriş ve bölüm başlıkları;
- cümle bölme;
- `<noinclude>`/`<onlyinclude>` ve iç içe şablon kapanışı (döngü ve yönlendirme dahil);
- kenar sınıflarının öncelik sırası ("çözülemedi" asla şablon sayılmıyor);
- ters yönün dizine yazılmaması;
- `<nowiki>`/`<math>` ile tırnak ve noktalama çevresinde v1 metniyle birebirlik.

## 4. Önce küçük eğitim örneği (bağlantı eşleme denetimi)

Eğitim bölmesinden 40 madde (`training.load_trained` → `splits["train"]`, tohum `[20261218, 10]`). Bu maddelerin
graf çıkış bağlantıları ile metinden çıkarılan `[[…]]` bağlantıları karşılaştırıldı. Kayıt: `sample_check.json`.

| Ölçü | Değer |
|---|---|
| Graf çıkış bağlantısı | 2.038 |
| Metinde oyun maddesine çözülen ayrı hedef | 1.163 |
| Bunlardan graf bağlantısı olan (kesinlik) | 1.153 (%99,14) |
| Graf bağlantılarının metinde bulunma oranı (duyarlık) | %56,58; yalnız görünür metin %41,41 |
| Girişin v1 ile aynı olduğu madde | 40 / 40 |

Graf bağlantısı olmayan 10 hedef iki maddede çıktı. Cezâyir-i Garp (eyalet) maddesinde 7 hedef var (Arapça,
Osmanlıca, İslam…): bilgi kutusu parametresinde yazılmış ama şablonun göstermediği alanlar. Dean Winchester
maddesinde 1 hedef var. Düşük duyarlık beklenen bir durum: grafın yaklaşık yarısı şablon genişlemesinden geliyor
(5. bölüm).

## 5. Tam koşu ve kapsam (P1.1 ve P3.1 1–4)

Komutlar `src` içinden çalıştırıldı:

- `python -m nav_text_index sample`: 193 sn;
- `run`: 448 sn (başlık çözümü 37 sn);
- `report`: 7 sn.

Tek işçi kullanıldı ve döküm bir kez tarandı. Çıktı 30 madde parçası (1.000'er) ve 8 şablon parçası (146.037
şablon sayfası, 13.384'ü yönlendirme).

**Kapsam, 1.660.743 benzersiz yönlü graf bağlantısı üzerinden** (`coverage.json`). Her bağlantı tek sınıfa,
öncelik sırasıyla atandı:

| Sınıf | Bağlantı | Pay |
|---|---:|---:|
| **Doğrudan bağlamlı** (görünür metinde `[[…]]`) | 610.239 | %36,74 |
| **Şablon olduğu kanıtlanmış** (u'nun ham metnindeki şablon çağrısında `[[…]]`) | 95.622 | %5,76 |
| **Diğer doğrulanmış kaynak** (tablo 155.569 · dipnot 18.812 · altyazı 16.486 bağlantıda var) | 137.596 | %8,29 |
| **Kaynağı belirsiz** (ham metinde `[[…]]` yok) | 817.286 | %49,21 |
| ↳ u'nun kullandığı bir şablonun kendi kaynağında `[[v]]` var (3 kat iç içe) | 702.135 | %42,28 |
| ↳ yalnız şablon parametresi olarak adı geçiyor | 21.561 | %1,30 |
| ↳ hiçbir iz yok | 93.590 | %5,64 |

- Toplam 1.660.743 ediyor. 226.323 bağlantının birden fazla kaynağı var. Sınıf, öncelikteki ilk kaynağa göre
  belirlendi.
- **Şablon kaynağında geçmek kanıt değil.** Şablonlar koşullu dallar ve parametre içerdiği için o bağlantının
  sayfada gerçekten üretildiği kesin değil. Bu nedenle ön kayıttaki 2.3/5. kurala uygun olarak "kaynağı
  belirsiz" altında tutuldu ve şablon bağlantısı sayılmadı.
- **İzsiz bağlantıların çoğu Lua modüllerinden geliyor.** En sık hedefler:
  - Otorite kontrolü: 14.378;
  - Wayback Machine: 13.055 (kaynak şablonlarının arşiv bağlantısı);
  - ISBN: 4.797;
  - TDV İslâm Ansiklopedisi: 2.006;
  - Türkiye: 1.763;
  - Zaman dilimi: 1.485;
  - ülke adları (bayrak ve kadro şablonları).

  Modül çıktısı ham metinden çözülemez.
- **Sayfa başına görünür bağlam payı** (çıkış bağlantılarının görünür metinde geçen oranı):

  | Dilim | Pay |
  |---|---:|
  | %10 | 0,11 |
  | %25 | 0,23 |
  | %50 (ortanca) | 0,44 |
  | %75 | 0,69 |
  | %90 | 0,84 |

  242 maddede hiçbir çıkış bağlantısının görünür bağlamı yok.

**Tamamlanan ve eksik sayfalar:** 29.178 / 29.178 tamamlandı, eksik yok. 30 parçanın SHA-256 karmaları rapor
adımında yeniden doğrulandı.

**Örnek eşleme hataları** (metinde oyun maddesine çözülen ama graf bağlantısı olmayan çiftler). Metindeki 845.679
çiftin 2.222'si (%0,26) bu durumda:

- **754'ü maddenin kendine bağlantı.** `pagelinks` kendine bağlantıyı yazmıyor.
- **1.628'i şablon içinde.** Bunlar çoğunlukla şablonun göstermediği bilgi kutusu alanları (Jane Eyre → İngilizce,
  Elon Musk → Los Angeles).
- **Görünür metinde kendine bağlantı dışında yalnız 29 çift var.** Bunların bir kısmı aynı maddede toplanıyor
  (Bayağı doğan → Komorlar, İklim, Orta Doğu, Tür). Diğer örnekler: Almanya → Schutzstaffel,
  Danone → Anonim şirket. Bunlar büyük olasılıkla metin sürümü ile `pagelinks` anı arasındaki farktan kaynaklanıyor.
- Bir çiftin birden çok türü olabildiği için türlere göre sayılar toplamı aşar.

**Ara koşular (gizlenmedi):**

- **İlk koşu:** `<timeline>` içindeki bağlantıları ve yorumla bölünen başlıkları görünür metin saydı.
  Örnekler: Malatya → Dulkadiroğulları Beyliği, Max Payne → Amaury Nolasco. Bu koşuda 637 görünür metin çifti
  graf dışıydı.
- **İkinci koşu:** bu etiketlerin metnini de sildiği için 271 maddenin girişi v1'den ayrıldı. Bu maddeler
  `<nowiki>`, `<math>` ve link etiketiyle bölünen tırnak/noktalama içeriyordu.
- **Kod düzeltildi.** 271 madde tek tek yeniden denetlendi ve hepsi v1 ile aynı çıktı. Ardından üçüncü ve son
  koşu yapıldı.
- **Eski koşular silinmedi.** `10/onceki_kod_1/` (40 MB) ve `10/onceki_kod_2/` (41 MB) altında duruyorlar ve
  sürümler birleştirilmedi. Geçerli çıktı `10/` kökündeki dosyalar.

## 6. Cümleler, bölümler ve R1 girdisi

| Ölçü | Değer |
|---|---:|
| Sayılan cümle (tüm bölümler) | 2.107.378 |
| Oyun bağlantısı taşıyan, metni saklanan cümle | 524.640 |
| Benzersiz bağlantılı cümle | 487.750 (ortalama 117,6 karakter, ortanca 105, %95'lik 256) |
| Bölüm başlığı / benzersiz başlık | 245.624 / 79.808 |
| Ham `[[…]]` geçişi (oyun maddesi / oyun dışı madde / çözülemeyen) | 1.406.159 / 952.228 / 363.482 |

- **Cümle bölme kuralı:** satır sonu ile `.!?…` sonrasında büyük harf veya rakam. Türkçe kısaltmalarda ("Dr. ",
  "vb. Ankara") fazla bölebilir. Bu sınır biliniyor ve henüz ölçülmedi.
- **Görünür bağlamda tekrar:** 837.821 geçiş 610.748 benzersiz çifte düşüyor.
- **R1 için t → v girdisi** (`intro_links.npz`, CSR, SHA-256 `97d15d1d…`): her maddenin kendi giriş bölümündeki
  görünür metinden 185.101 çift (28.315 maddede en az bir; ortanca 5, %90'lık 13, en çok 96).
  - 184.964'ü graf bağlantısı.
  - **133'ü maddenin kendine bağlantısı.** Bunlar sonraki aşamada atılmalı.
  - Ön kayıt kararı 4'e uygun olarak girişteki şablon içi bağlantılar göstergeye girmedi. Yalnız şablonla gelen
    106.728 çift ayrı sayıldı.
  - Bu dosya ters liste değil: yalnız t'nin kendi metninde görünenleri tutuyor.

## 7. Disk ve olası gömme maliyeti

- **Disk:**
  - Geçerli dizin yaklaşık 40 MB (madde parçaları 37 MB, şablon parçaları 3,1 MB, R1 dosyası ve JSON'lar küçük).
  - Eski iki koşu ile birlikte `10/` klasörü 125 MB.
- **Gömme yapılmadı.** Aşama 3'te ölçülen Bilge hızları:
  - kısa metinde yaklaşık 307 metin/sn;
  - giriş uzunluğunda yaklaşık 49 metin/sn.

| Metin | Sayı | Bilge (2.048 boyut, float16) | Bilge süre (307–49/sn) | MiniLM (384, float16) |
|---|---:|---:|---:|---:|
| Benzersiz bağlantılı cümle | 487.750 | 2,0 GB | 26 dk – 2,8 sa | 375 MB |
| Benzersiz bölüm başlığı | 79.808 | 327 MB | 4 – 27 dk | 61 MB |

Cümleler (ortalama 118 karakter) başlıklardan uzun, girişlerden kısa. Tüm cümleler için Bilge süresinin
**bir saati aşması olası**. Bu durumda kurallar gereği 15'te ayrı bütçe onayı gerekir. Alternatifler:

- yalnız seçim ve eğitim oyunlarında ziyaret edilen sayfaların cümleleri;
- önce MiniLM ile süre ölçümü.

## 8. Çıktılar (`data/interim/trwiki/20261001/nav/v2_local/10/`)

| Dosya | İçerik | SHA-256 |
|---|---|---|
| `manifest.json` | Girdi ve kod kimlikleri, parça listesi ve karmaları, koşu süresi | `0bbd740f…` |
| `articles/article_0000–0029.npz` | Bölümler; bağlantılı cümle metinleri; bağlantı satırları; şablon çağrıları; sayfa sayımları | manifest'te |
| `templates/template_0000–0007.npz` | Şablon başlığı, yönlendirmesi, kaynağındaki oyun bağlantıları, iç içe çağrılar | manifest'te |
| `sample_check.json` | 40 eğitim maddesinde eşleme denetimi | `d23f09ef…` |
| `coverage.json` | Kapsam, sınıflar, örnek hatalar, cümle ve başlık sayıları, disk | `79ccac0d…` |
| `intro_links.npz` | R1 t → v girdisi (giriş içi görünür bağlantılar) | `97d15d1d…` |
| `onceki_kod_1/`, `onceki_kod_2/` | Geçersiz kılınan iki ara koşu (5. bölüm) | — |

Bağlantı satırlarının alanları:

- kaynak ve hedef düğüm;
- tür, bölüm, cümle;
- göreli konum (sayfa düz metnindeki karakter yeri / toplam uzunluk);
- sıra;
- şablon adı.

Metinler UTF-8 bayt dizisi ve konum dizisi olarak tutuluyor; pickle kullanılmadı. Görev, eğitim etiketi, uzaklık ve
ters bağlantı listesi yazılmadı.

## 9. Testler ve denetimler

```
.venv\Scripts\python.exe -m pytest -q tests/test_nav_text_index.py
.venv\Scripts\python.exe -m ruff check src/nav_text_index.py tests/test_nav_text_index.py
```

**15 test geçti.** Ruff temiz. Geniş test komutu ve kapalı verileri okuyan denetimler çalıştırılmadı. Teyit, test,
arşiv ve 5. aşama dosyaları açılmadı.

## 10. Commit önerisi (yalnız öneri)

```
Local text and link index of the game articles with edge-source coverage (P2)
```

Önerilen dosyalar:

- `src/nav_text_index.py`
- `tests/test_nav_text_index.py`
- `docs/navigasyon-v2-onkayit.md` (09 sonrası kararlar)
- `docs/navigasyon-v2-oturumlar/10-p2-metin-dizini.md`

Veri ve model önerilmiyor.

## 11. Codex incelemesi ve kullanıcı kararları

İncelenecek: bu rapor, `src/nav_text_index.py` ve `coverage.json`.

**En önemli kontrol: "kaynağı belirsiz" sınıfının alt kırılımı.**

- Graf bağlantılarının %42,28'i ham metinde yok, ama u'nun kullandığı bir şablonun kaynağında `[[v]]` geçiyor.
- Bu kanıt değil (koşullu dallar, parametreler). Bu yüzden şablon sayılmadı.
- Codex şunlara bakmalı:
  - `template_closure` (yönlendirme takibi, 3 kat derinlik, döngü koruması);
  - `classify_edges` öncelik sırası;
  - sonraki aşamalarda bu alt sınıfın "bağlam var" diye yorumlanmaması.
- **İkincil kontrol:** `intro_links.npz` içindeki 133 kendine bağlantı R1 göstergesinde atılmalı.

**Kullanıcı kararları:**

1. `10/onceki_kod_1/` ve `10/onceki_kod_2/` (81 MB) saklansın mı, silinsin mi? Ben silmedim.
2. 15 için gömme bütçesi: tüm 487.750 cümle Bilge ile bir saati aşabilir. Ayrı bütçe onayı mı, yoksa
   sınırlandırma mı (yalnız ziyaret edilen sayfalar veya önce MiniLM)?
3. Ön kayıttaki bitiş tarihi (madde 6) hâlâ açık.

**10 burada bitti.** Sonraki aşama yalnız kullanıcı 11 numaralı promptu verdiğinde başlar.
