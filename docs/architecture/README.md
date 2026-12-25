# Wikirace uygulama arayüzü

Uygulama tek bir `Navigator` örneğini yükleyip farklı oyunlarda kullanabilir.
Her oyun kendi ziyaret listesini ve yolunu oluşturur. Aynı süreçte eşzamanlı
model çağrılarının güvenliği sınanmadı.

## Yerel kullanım

Python 3.11 veya üzeriyle depo kökünde `python -m pip install -e ".[rl]"` çalıştırın.
N4 ve B için `python -m pip install -e .` yeterlidir. Paket model ağırlıklarını,
grafı ve metin matrislerini içermez. Başka bir dizinden kurulu paketi kullanırken
Python başlamadan önce `WIKIRACE_DATA_DIR` değerini yerel `data` klasörünün tam yoluna ayarlayın.

```python
from wikirace.inference import Navigator

navigator = Navigator.load(agent="ppo_v1", seed=1)
result = navigator.play(start="Aile (dizi)", target="Golden Retriever")
print(result.path, result.clicks, result.success, result.reason)
```

Bu örnekte yol Aile (dizi) → Türkiye → Anadolu çoban köpeği → Köpek → Golden Retriever.
Dört tıklamanın üçünde iki öneri arasında seçim yapılır. Hedef bağlantısı görülünce son tıklama otomatiktir.
Bu örnek bir işlev kontrolüdür. Genel başarı için [deney raporlarına](../README.tr.md) bakın.

| Ajan | Karar |
|---|---|
| `n4` | N4 LambdaRank sıralamasının ilk adayı |
| `b` | 19. aşamadaki B seçicisi, 12 ham özellik ve 0,5 üstü olasılıkta Bilge önerisi |
| `ppo_v1` | Ölçeklenmiş 12 özellik, CPU üzerinde deterministik karar. Varsayılan tohum 0, diğerleri 1 ve 2 |

PPO her çağrıda seçilen tek modeli kullanır. Araştırmada raporlanan üç tohum ortalaması ayrı bir ölçümdür.
İki öneri aynı olduğunda politika çağrılmaz. Bilge, N4'ün ilk 10 adayı içinde seçim yapar.
Başlıklar grafın özgün biçimiyle döner. Girdi için boşluk ve alt çizgi kabul edilir.
Tam eşleşme önceliklidir. Bilinmeyen başlık `KeyError`, belirsiz başlık ya da aynı başlangıç ve hedef `ValueError` üretir.

`Result.path` ve `node_ids` başlangıcı içerir. `clicks` gerçek tıklama sayısıdır.
`policy_steps` yalnızca iki farklı öneri arasında karar verilen adımları sayar.
`reason` değerleri `reached`, `budget`, `no_options` veya `dead_end` olabilir.
Kayıpta da yol korunur. Arayüz en kısa yolu hesaplamaz.

## Sorumluluklar

| Konum | Görev |
|---|---|
| `src/wikirace/core` | Türkçe başlıkların graf kimliğine çevrilmesi |
| `src/wikirace/data` ve `features` | Kayıtlı kaynaklar, metin matrislerinin paylaşımı ve özellik sırası |
| `src/wikirace/navigation` | Ortak modellerden her çağrı için yeni G1 oyunu |
| `src/wikirace/agents` | N4, B ve PPO kararları |
| `src/wikirace/inference` | Uygulamanın kullandığı Navigator, Result ve model kayıtları |
| `src/wikirace/trace.py` | Bir oyunun karar izi: her kararda 10 aday, puanlar, iki öneri ve seçim. Dışa aktarma ve ileride canlı oyun servisi aynı işlevi çağırır |
| `src/wikirace/export` | Sunum uygulamasının verisi: graf, makale metni, seçim görevleri, ajan oyunları, özet sonuçlar ve doğrulama |
| `app/` | Statik sunum uygulaması (Vite, TypeScript, Svelte): Oyna, İzle, Karşılaştır, Sonuçlar, Araştırma |
| `src/data` ve `src/learning_steps` | Veri hazırlama ve öğretici deneyler |
| `src/nav_env.py`, `graph.py`, `nav_rankers.py` | Sürümlenmiş motor ve sıralama kodu |
| `src/nav_gym.py`, `nav_ppo.py`, `training.py` | Eğitim ortamı, PPO ve mesafe modelleri |
| `src/peek_*.py`, `rl_*.py`, `nav_*.py` | Bilgi maliyeti ve navigasyon deneyleri, analizler ve raporlar |

Deneyler kaynak kimliğini dosya adı ve SHA-256 ile denetlediği için mevcut modüller yerinde kalır.
Yeni arayüz aynı `NavCore` motorunu kullanır. Eğitim havuzu, seçim, teyit ve test kayıtları yüklenmez.
Eski `python -m` komutlarında modül adları korunur. Eski test yolları için [test dizinine](../testler.md) bakın.

## Sunum uygulaması

Uygulama sunucusuz çalışır; tarayıcı yalnız `app/public/data` altındaki gzip'li dosyaları okur.
Bu dosyalar `python -m wikirace.export <aşama>` ile yerel kayıtlardan üretilir (`PYTHONPATH=src`).
Aşamalar `graph`, `tasks`, `shortest`, `content`, `infobox`, `replay`, `validate`, `agents`, `results` ve `manifest` sırasıyla çalışır.
Bütün görevler seçim kümesinden gelir; teyit, test ve arşiv kümeleri açılmaz.

- **Yeniden oynatma ve doğrulama.** Sıralayıcıya uyan ajan, denetimli seçici ve PPO'nun üç tohumu `Navigator` ile
  yeniden oynatılır. Sonuçları mevcut seçim kayıtlarıyla birebir karşılaştırılır; tek uyuşmazlık dışa aktarmayı durdurur.
  Ek etiketli seçici, taklit ağacı ve DAgger seçicisi kendi kayıt dosyalarından alınır.
- **Uzaklık ayrımı.** Oyna ekranının yüklediği dosyalarda (`tasks/play`, `routes`, `content`, `infobox`, `graph`) gerçek
  uzaklık yoktur. Uzaklıklar ve en kısa yollar yalnız `watch/` altında durur; oyun bitince okunur. İpucu,
  oyuncu istediğinde bağlantı grafından tarayıcıda hesaplanır.
- **Küçük dosyalar.** Derleme, `content`, `infobox` ve `watch` parçalarını sitede `pages/` ve `games/` altındaki küçük
  dosyalara böler (`app/tools/split.ts`); depodaki veri değişmez.
- **Bilgi kutusu.** Girişteki ilk bilgi kutusu şablonu dökümün ham metninden satır satır yeniden kurulur.
  MediaWiki çalıştırılmadığı için görseller yoktur, alan adları parametre adlarıdır; sık kullanılan tarih, bayrak,
  liste ve evlilik şablonları açılır, diğer iç içe şablonlar makale metnindeki gibi düşer.
- **Belirlenimlilik.** Aynı girdiden bayt düzeyinde aynı dosyalar çıkar. `manifest.json` her dosyanın karmasını,
  her aşamanın kaynak dosyalarını ve karmalarını listeler.
- **Veri katmanı.** Ön yüz görev ve oyun verisini yalnız `app/src/lib/data` üzerinden okur (`GameData`).
  İleride bir canlı oyun servisi aynı arayüzü uygulayabilir.

```bash
cd app && npm ci && npm run dev      # http://localhost:5173
npm test && npm run check && npm run build
```

Ayrıntılar ve dışa aktarma sırası [uygulama rehberinde](../../app/README.md). GitHub Pages iş akışı
(`.github/workflows/pages.yml`) yalnız elle çalıştırılır.

## Model kimliği ve bakım

[Model listesi](../../src/wikirace/inference/models.json) kurulu pakete dahildir.
Yollar `data/interim/trwiki/20261001` altına göredir. Graf, mesafe modelleri, üstveri, N4 ve seçilen
politikanın dosyaları yüklenirken doğrulanır. TF-IDF ve gömme matrislerinin karmaları bu listede yoktur.
Yalnız güvenilir yerel dosyalar kullanılmalıdır. Dosya eksikse veya karma uyuşmazsa yükleme durur.
Yeni bir model eklerken kayıtla uyumu denetleyin ve ayrı ad verin.

## Denetim

```bash
python -m pytest -q -m "not slow and not data"
python -m ruff check src tests
python -m pip wheel --no-cache-dir --no-deps . -w dist
cd app && npm ci && npm test && npm run check && npm run build
```

Kurulu paket denetiminde wheel dosyasını ayrı bir ortama kurup depo dışında
`from wikirace.inference import Navigator` ve `python -m nav_ppo --help` komutlarını sınayın.
Yeni bağımsız bir eski düzen modülü eklenirse `pyproject.toml` listesini de güncelleyin.
`wikirace` altındaki paketler otomatik bulunur.
