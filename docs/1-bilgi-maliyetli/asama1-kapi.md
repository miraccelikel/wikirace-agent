# Aşama 1 kapısı: Hazırlık

Geliştirme Planı (Bilgi Maliyetli) 1. aşama kapısı:

> Oyun tanımı yazılı ve danışman onaylı; Wikispeedia grafı ve metinleri yükleniyor; Türkçe dökümden
> küçük bir graf doğru çıkarılabiliyor.

| Kapı koşulu | Durum | Kanıt |
|---|---|---|
| Oyun tanımı yazılı ve danışman onaylı | Sağlandı (23 Ekim 2026) | [asama2-kapi.md](asama2-kapi.md), 6. bölüm |
| Wikispeedia grafı ve metinleri yükleniyor | Sağlandı | 1. bölüm, `test_wikispeedia_data.py` |
| Türkçe dökümden küçük bir graf doğru çıkarılabiliyor | Sağlandı | 3. bölüm, `test_trwiki.py` |

Planın bu aşamadaki tek açık maddesi literatür taramasıdır (madde 1). Kapı koşulu değildir; öğrenci
tarafından yürütülür.

## 1. Wikispeedia verisi

Stanford SNAP'teki Wikispeedia veri seti indirilip açıldı ve okuyucusu yazıldı
(`src/data/wikispeedia.py`).

| | Değer |
|---|---|
| Madde / link | 4.604 / 119.882 |
| Kendine link (grafa alınmaz) | 110 |
| Çıkan linki olmayan / gelen linki olmayan madde | 17 / 469 |
| Tamamlanmış / tamamlanmamış insan yolu | 51.318 / 24.875 |
| Hazır en kısa yol matrisi | 4.604 × 4.604 |

Çıkmaz ve ulaşılamaz maddeler olduğu için oyunlar grafın en büyük güçlü bağlı bileşeninde oynanır
(2. aşama).

## 2. Türkçe Vikipedi dökümü

1 Ekim 2026 anlık görüntüsünün beş tablosu `data/raw/trwiki/20261001/` altına indirildi. Her dosya
Wikimedia'nın yayımladığı SHA-1 özetiyle doğrulandı.

| Dosya | Boyut | İçerik |
|---|---|---|
| page | 106 MB | Sayfa kimliği, ad alanı, başlık, yönlendirme bayrağı |
| linktarget | 111 MB | Link hedefleri (ad alanı ve başlık) |
| pagelinks | 345 MB | Sayfadan link hedefine bağlantılar |
| redirect | 4,7 MB | Yönlendirmelerin hedefleri |
| pages-articles | 1.058 MB | Maddelerin güncel vikimetni (XML, bzip2) |

- **İndirme aracı** (`src/data/download.py`) her döküm tarihini kendi klasörüne indirir. Kesintide
  kaldığı yerden devam eder ve doğrulanan dosyayı işaret dosyasıyla işaretler, böylece büyük dosyalar
  her çalıştırmada yeniden hash'lenmez. Ana sunucu bir dönem yaklaşık 6 KB/s hız verdiği için Umeå
  (İsveç) yansısı da kullanıldı; doğrulama her durumda ana sunucudaki özetlerle yapılır.
- **SQL döküm ayrıştırıcı** (`src/data/sqldump.py`, sıfırdan) dosyayı akış hâlinde okur ve sütun sırasını
  `CREATE TABLE` tanımından alır. INSERT komutunun tek satırda yazıldığı eski biçimi de, gerçek
  dökümlerdeki satır başına bir kayıt biçimini de okur. Değer sayısı tabloyla uyuşmayan satırda hata
  verir, böylece ayrıştırma hatası sessizce yanlış veri üretmez. Yalnızca tamsayı sütunlu `pagelinks`
  için ayrı ve hızlı bir okuyucu vardır.
- **Madde metni okuyucusu** (`src/data/articles.py`) 1 GB'lık XML'i belleğe almadan, sayfa sayfa okur.

## 3. Fizibilite denemesi

`python -m data.trwiki_feasibility`, dökümden ana ad alanındaki maddelerin tam link grafını kurar.
Yönlendirmeler hedeflerine çözülür; kırmızı linkler, başka ad alanları ve kendine linkler atılır.

| Tam graf | Değer |
|---|---|
| Ana ad alanındaki maddeler | 701.619 |
| Yönlendirmeler (çözülen) | 336.744 (336.450, %99,9) |
| Çözülen link hedefleri | 876.064 |
| Linkler | 55.167.711 (madde başına 78,6) |
| Oluşturma süresi | ≈ 180 saniye |

- **Alt graf:** en çok link alan 1.000 madde arasında 53.208 link.
- **Şablon kaynaklı merkezler:** tam grafta en çok link alanlar şablonlardan link alan sayfalardır:
  Otorite kontrolü (212.856 gelen link), Wayback Machine (145.615), Wikimedia Commons (137.138). Alt
  graftaki ele alınışları [asama3-kapi.md](asama3-kapi.md), 1. bölümdedir.
- **Canlı sayfayla karşılaştırma:** beş örnek maddenin linkleri canlı sayfalarla tutarlı çıktı. Tek
  fark Birleşik Arap Emirlikleri maddesindeydi: dökümden sonra, 14 Ekim'de yapılan "Acman Emirliği →
  Acmân (emirlik)" taşıması ve sayfanın kendine verdiği bir link.
- **Madde metni dökümü:** ilk 2.000 sayfa (1.548 madde, 90 yönlendirme) sayfa tablosuyla karşılaştırıldı
  (`python -m data.inspect_trwiki`). Sayfa numarası, ad alanı, başlık ve yönlendirme durumu hepsinde
  aynı.

## 4. Oyun tanımı

Bilgi maliyetli oyun tanımı ve öneri belgesinin açık bıraktığı altı ayrıntı kararı 23 Ekim 2026'da
danışman tarafından onaylandı. Kararların listesi ve gerekçeleri [asama2-kapi.md](asama2-kapi.md),
6. bölümdedir. Göz atma maliyetleri daha sonra 4. aşamanın karar noktasında güncellendi
([asama4-kapi.md](asama4-kapi.md), 6. bölüm).

## 5. Testler

```bash
pytest tests/test_trwiki.py tests/test_wikispeedia_data.py
```

**`tests/test_trwiki.py`**, 7 test. Gerçek döküm biçimini taklit eden küçük sahte dökümlerle çalışır,
veri gerektirmez.

| Test | Doğruladığı |
|---|---|
| `test_read_columns` | Sütun adları `CREATE TABLE` tanımından sırasıyla okunuyor. |
| `test_rows_in_both_insert_formats_with_escapes` | İki INSERT biçimi de okunuyor. Kaçışlı tırnak (`Rock_'n'_roll`), ters bölü, Türkçe karakter, virgül ve parantez içeren başlıklar ile `NULL` doğru çözülüyor. |
| `test_int_chunks_select_columns` | `pagelinks` okuyucusu istenen sütunları istenen sırayla veriyor. |
| `test_missing_column_is_reported` | Tabloda olmayan bir sütun istenince açık bir hata veriliyor. |
| `test_wrong_value_count_is_an_error` | Değer sayısı tabloyla uyuşmayan satır sessizce geçilmiyor. |
| `test_feasibility_builds_the_expected_graph` | Fizibilite hattı uçtan uca çalışıyor. İki ayrı yönlendirmeden gelen linkler tek linke iniyor; çift yönlendirme çözülüyor; kırmızı link, başka ad alanı, yönlendirme sayfasından çıkan link ve yönlendirme üzerinden kendine link atılıyor; en çok link alan maddeler eşitlikte sayfa numarasına göre seçiliyor. |
| `test_iter_pages_reads_the_article_dump` | Madde metni XML'inden sayfa numarası, ad alanı, başlık, yönlendirme hedefi ve metin okunuyor; boş metinli sayfa hata vermiyor. |

**`tests/test_wikispeedia_data.py`** dosyasının iki testi veri setinin yüklendiğini doğrular (dosyanın
geri kalanı 2. aşamadadır). Veri indirilmemişse atlanır.

| Test | Doğruladığı |
|---|---|
| `test_human_paths` | 51.318 tamamlanmış insan yolu okunuyor ve geri tıklamalar (`<`) yolda duruyor. |
| `test_display_titles` | URL kodlu madde adları okunur başlığa çevriliyor (`%C3%85land` → `Åland`). |

**Testlerin kapsamadıkları:** indirme ve SHA-1 doğrulaması (`download.py`), ağ bağlantısı gerektirdiği
için birim testinde yoktur; gerçek dosyalarla çalıştırılarak doğrulandı. Canlı sayfa karşılaştırması
(`compare_live.py`) da ağa bağlıdır ve elle çalıştırılır.

## 6. Yeniden üretmek için

```bash
python src/data/download.py wikispeedia
python -m data.extract
python -m data.wikispeedia
python src/data/download.py trwiki --date 20261001
python -m data.inspect_trwiki
python -m data.trwiki_feasibility
python -m data.compare_live
```
