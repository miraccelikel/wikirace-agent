# Wikirace Ajanı

Türkçe Vikipedi'de yalnızca bulunduğu sayfayı görerek, linklere tıklaya tıklaya bir başlangıç
maddesinden hedef maddeye en az adımla ulaşmayı öğrenen ajan (bitirme projesi). Boru hattı önce
Wikispeedia veri setinde kurulup doğrulanır, ardından Türkçe Vikipedi'ye taşınır.

## Kurulum

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
```

## Veri

```bash
python -m wikirace.data.download wikispeedia
python -m wikirace.data.extract
python -m wikirace.data.wikispeedia
```

Türkçe Vikipedi dökümü (2026-10-01 anlık görüntüsü, yaklaşık 567 MB). Ana sunucu yavaşsa resmî bir
ayna `WIKIRACE_DUMP_MIRROR` ile verilebilir; dosyalar her durumda resmî SHA-1 özetleriyle doğrulanır.

```bash
python -m wikirace.data.download trwiki
python -m wikirace.data.inspect_trwiki
python -m wikirace.data.trwiki_feasibility
```

Veriler `data/` altına iner ve depoya girmez.

## Değerlendirme

```bash
wikirace eval --graph wikispeedia --agents random,greedy-tfidf,greedy-tfidf-noloop,bfs --pairs 1000
```

Test setleri: `random` (en büyük güçlü bağlı bileşenden rastgele çiftler), `stratified` (her en kısa
yol uzunluğundan eşit sayıda çift), `human` (insanların en az 4 kez oynadığı görevler). Aynı tohum
(`--seed`) aynı sonucu verir. Bütün seçenekler: `wikirace eval --help`.

West ve Leskovec (2012) ile karşılaştırma: [docs/asama2-kapi.md](docs/asama2-kapi.md).

## Testler

```bash
pytest
ruff check src tests
```

Veri gerektiren testler, veri indirilmemişse atlanır.
