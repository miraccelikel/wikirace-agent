# Aşama 5 kapısı: Türkçe grafta bilgi maliyetli RL ajanı

Geliştirme Planı (Bilgi Maliyetli) 5. aşama kapısı (8 Aralık 2026 kararıyla):

> RL ajanı, kısa yollu (en kısa yol ≤ 3 tık) test oyunlarında en az bir c değerinde kapı referansını
> eşleştirilmiş %95 güven aralığıyla geçmeli.

| Kapı koşulu | Durum | Kanıt |
|---|---|---|
| RL, en az bir c değerinde referanstan anlamlı biçimde ucuz | **Sağlanmadı.** Dört c değerinde de güven aralığı sıfırı içeriyor | 3. bölüm |
| Nihai test bir kez, yeni çiftlerde | Sağlandı: 5.000 yeni çift, 14 Aralık 2026, tek çalıştırma | 1. bölüm |
| Referanslar aynı çiftlerde yeniden ölçülmüş | Sağlandı | 3. bölüm |

**Özet.** Tohum ortalamasındaki RL ajanı her c değerinde referansla aynı düzeyde kaldı. Fark
−0,37 ile +0,10 tık arasında değişti ve hiçbirinde güven aralığı sıfırı dışarıda bırakmadı.
Doğrulamada görülen kazançlar, özellikle c = 0,02'deki −0,37 ve c = 0,03'teki −1,67, yeni çiftlerde
büyük ölçüde kayboldu. Göz atma zamanlamasında hâlâ büyük bir pay var: kâhin her c değerinde
referanstan 0,7–3,5 tık daha ucuz. Bu payın bir kısmını anlamlı biçimde alan tek oynanabilir ajan,
öğrenilebilirlik sınıflandırıcısıyla göz atan kapılı ajan oldu: c = 0,03'te −1,02 ± 0,46. Bu ajan RL
değildir, bu yüzden kapıyı geçirmez.

Graf: Türkçe alt graf (29.178 madde), döküm 20261001. Bir oyunun cezalı maliyeti şöyle hesaplanır:
tık sayısı + c × göz atılan sayfa sayısı. Kaybedilen oyun 100 tık sayılır.

## 1. Değerlendirme protokolü

| Adım | Çiftler | Ne seçildi |
|---|---|---|
| Eşik taraması | 2.000 doğrulama çifti (doğrulama hedefleri, üreteç [0, 3], en kısa yol ≤ 3) | Her c için eşik kuralının τ değeri (“kısa doğr.”) |
| RL eğitimi | 20.000 eğitim çifti havuzu (eğitim hedefleri, üreteç [0, 4]) | — |
| Model ve kapılı ajan seçimi | Aynı 2.000 doğrulama çifti | Her eğitimin en iyi ara kaydı; kapılı ajanın θ değeri ve kipi |
| **Nihai test** | **5.000 yeni çift** (test hedefleri, üreteç [0, 5]); eski 2.000 kapı test çifti dışlandı | Hiçbir şey; tek ölçüm |

**Neden yeni test çiftleri.** Eski 2.000 kapı test çiftine c = 0,02 için iki kez bakıldı: önce pilot
eğitimde, sonra tanı denemesinde (1M adım; fark −0,07 ± 0,56). Bu yüzden kapı kararı için yeni ve
daha büyük bir test kümesi çekildi. Referans ajanlar (8 Aralık kararı) aynı kaldı. Maliyetleri yeni
çiftlerde yeniden ölçüldü; bu yüzden kapının referans *değerleri* önceki ölçümlerden farklı. Bu
değişiklik kullanıcı onaylıdır; danışmana bildirilmesi gerekiyor.

**Kapı referansları:**

| c | Referans |
|---|---|
| 0,005 ve 0,01 | Eşik kuralı, τ = 0,5 |
| 0,02 | Eşik kuralı, τ = 0,2 |
| 0,03 | Hiç göz atmayan ajan |

**Kapı istatistiği.** Her oyunda üç tohumun maliyeti ortalandı. Bu ortalama, referansın aynı oyundaki
maliyetiyle karşılaştırıldı. Fark için eşleştirilmiş %95 güven aralığı normal yaklaşımla hesaplandı.

## 2. RL ajanı ve eğitim

- **Ortam.** Her adımda 10 aday var. 0–9 arası eylemler adaya tıklar, 10–19 arası eylemler adayın
  girişine göz atar. BFS uzaklığı gözlemde hiç yer almaz.
- **Politika.** Deep Sets aday ağı (CandidatePolicy). Başlık puanları en iyi adaya göre göreli verilir.
- **Başlangıç.** Önce eşik kuralının (kısa doğrulamada seçilen τ) 3.000 oyunu taklit edildi. Sonra
  MaskablePPO ile 300.000 adım eğitildi.
- **Ayarlar.** Öğrenme oranı 1e-4, kırpma 0,1, target_kl 0,02, entropi katsayısı 0, 4 paralel ortam,
  ödül şekillendirme yok.
- **Ara kayıtlar.** 50k, 100k, 200k ve 300k adımda kaydedildi ve doğrulama çiftlerinde ölçüldü.
  Taklitle elde edilen başlangıç modeli de aday olarak ölçüldü (0 adım).
- **Ölçek.** 4 c değeri × 3 tohum = 12 eğitim. Her eğitim 18–22 dakika sürdü; ikişer eğitim paralel
  çalıştı.

| c | Uzman τ | Taklit uyumu | Seçilen adım (tohum 0 / 1 / 2) | Doğrulama: RL (tohum 0 / 1 / 2) | Doğrulama: uzman |
|---|---:|---:|---|---|---:|
| 0,005 | 0,75 | %99,8–99,9 | 100k / 200k / 0 | 16,09 / 16,06 / 16,13 | 16,16 |
| 0,01 | 0,75 | %99,8–99,9 | 100k / 50k / 0 | 16,74 / 16,79 / 16,85 | 16,87 |
| 0,02 | 0,2 | %99,2–99,6 | 100k / 300k / 50k | 17,88 / 17,77 / 17,64 | 18,14 |
| 0,03 | 0,2 | %99,2–99,6 | 0 / 100k / 0 | 19,13 / 18,86 / 19,06 | 19,27 |

12 eğitimin 4'ünde en iyi aday taklit modeli oldu; PPO onu doğrulamada geçemedi. Diğerlerinde PPO
politikayı uzmandan çok az uzaklaştırdı. Doğrulama sayıları iyimserdir, çünkü τ, model ve ara kayıt
aynı 2.000 çiftte seçildi.

## 3. Nihai test (5.000 yeni çift)

### Kapı kararı

| c | RL (3 tohum ort.) | Referans | Referans maliyeti | Fark (± %95 GA) | Kapı |
|---|---:|---|---:|---:|---|
| 0,005 | 16,88 | Eşik τ = 0,5 | 17,00 | −0,12 ± 0,13 | Geçmedi |
| 0,01 | 17,66 | Eşik τ = 0,5 | 17,73 | −0,07 ± 0,14 | Geçmedi |
| 0,02 | 18,67 | Eşik τ = 0,2 | 18,57 | +0,10 ± 0,21 | Geçmedi |
| 0,03 | 19,69 | Hiç göz atmayan | 20,06 | −0,37 ± 0,54 | Geçmedi |

**Ek: RL'nin kısa doğrulamada ayarlanan eşik kuralıyla karşılaştırması.** Bu satırlar kapı ölçütü
değildir. RL ajanı bu kuralı taklit ederek başladığı için asıl soru şudur: RL kurala bir şey ekledi mi?

| c | Ayarlı kural | Kural maliyeti | RL − kural (± %95 GA) |
|---|---|---:|---:|
| 0,005 | τ = 0,75 | 16,96 | −0,08 ± 0,08 |
| 0,01 | τ = 0,75 | 17,71 | −0,05 ± 0,08 |
| 0,02 | τ = 0,2 (referansla aynı) | 18,57 | +0,10 ± 0,21 |
| 0,03 | τ = 0,2 | 19,72 | −0,03 ± 0,14 |

c = 0,03'te RL'nin hiç göz atmayan ajana göre −0,37'lik farkının neredeyse tamamı ayarlı eşik
kuralından geliyor (−0,34). RL'nin kurala kattığı yalnızca −0,03 ± 0,14.

### Tüm ajanlar: referansa göre eşleştirilmiş fark (± %95 GA)

| Ajan | c = 0,005 | c = 0,01 | c = 0,02 | c = 0,03 |
|---|---:|---:|---:|---:|
| Hiç göz atmayan | +3,06 ± 0,55 | +2,32 ± 0,56 | +1,49 ± 0,54 | referans |
| Hep göz atan | −0,02 ± 0,12 | +0,01 ± 0,12 | +0,70 ± 0,38 | +0,74 ± 0,63 |
| Eşik, ayarlı τ (kısa doğr.) | −0,04 ± 0,11 | −0,02 ± 0,12 | referans | −0,34 ± 0,56 |
| Kapılı ajan (sınıflandırıcı, kip “all”) | +0,00 ± 0,37 | −0,28 ± 0,38 | −0,22 ± 0,38 | **−1,02 ± 0,46** |
| RL tohum 0 | **−0,25 ± 0,18** | −0,13 ± 0,16 | +0,23 ± 0,25 | −0,27 ± 0,57 |
| RL tohum 1 | −0,06 ± 0,14 | −0,06 ± 0,14 | −0,05 ± 0,29 | −0,45 ± 0,57 |
| RL tohum 2 | −0,04 ± 0,15 | −0,02 ± 0,15 | +0,12 ± 0,26 | −0,38 ± 0,56 |
| Kâhin (alt sınır, oynanabilir değil) | −0,72 ± 0,12 | −1,40 ± 0,14 | −2,12 ± 0,36 | −3,49 ± 0,55 |

Kapılı ajanın θ değeri 0,160 (c = 0,005–0,02) ve 0,179 (c = 0,03) idi.

RL tohum 0, c = 0,005'te tek başına anlamlı. Ancak kapı ölçütü önceden tohum ortalaması olarak
sabitlendi. 12 tohum–c karşılaştırması arasından en iyisini sonradan seçmek çoklu karşılaştırma
sorunu yaratır. Bu sonuç kapı kanıtı sayılmaz.

### Karar metrikleri (nihai test, oyun başına)

| Ajan (c) | Başarı | Kazanılan oyunda tık | Göz atma | Göz atılan sayfa payı | Değişen tık | Yararlı | Zararlı | Boşa göz atma |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hiç göz atmayan | %90,0 | 11,15 | 0 | %0 | %0 | %0 | %0 | %0 |
| Eşik τ = 0,5 (0,005 ve 0,01 referansı) | %92,5 | 9,43 | 147,4 | %99,2 | %77,2 | %18,4 | %15,6 | %20,4 |
| Eşik τ = 0,2 (0,02 referansı) | %92,5 | 9,43 | 115,3 | %92,0 | %73,2 | %18,6 | %14,7 | %16,5 |
| Kapılı ajan θ = 0,179 | %91,4 | 9,30 | 63,5 | %39,2 | %32,2 | %23,8 | %12,3 | %17,9 |
| RL tohum 0–2 (c = 0,005) | %92,6–92,7 | 9,27–9,54 | 148–151 | %100 | %76,5–77,4 | %18,7–18,8 | %15,5–15,7 | %21,9–22,4 |
| RL tohum 0–2 (c = 0,03) | %92,4–92,8 | 9,36–9,76 | 112–116 | %89,9–92,6 | %71,9–73,7 | %18,3–18,6 | %14,5–14,9 | %16,4–16,6 |
| Kâhin | %92,6 | 9,52 | 11,8 | %77,3 | %77,3 | %18,6 | %15,6 | %0 |

“Yararlı” ve “zararlı”, tıklanan adayın BFS uzaklığının başlık sıralamasındaki ilk adayınkinden kısa
ya da uzun olduğu kararlardır. Uzaklık yalnızca oyun bittikten sonra, analiz için hesaplanır.

## 4. Bulgular

- **RL, uzmanının kopyası olarak kaldı.** Taklit uyumu %99,2–99,9. Seçilen ara kayıtlar uzmana çok
  yakın: c = 0,005 ve 0,01'de sayfaların %100'üne göz atıyor, c = 0,02 ve 0,03'te τ = 0,2 kuralı
  kadar göz atıyor. 300.000 adımlık PPO, göz atmanın yarar sağlayacağı sayfaları ayırt etmeyi
  öğrenmedi. RL'nin göz atılan sayfa payı ve yararlı/zararlı oranları uzmanınkiyle neredeyse aynı.
- **Doğrulamadaki kazançlar seçim yanlılığıydı.** Her eğitimde beş aday aynı 2.000 doğrulama
  çiftinde karşılaştırıldı ve en iyisi seçildi. Doğrulamadaki c = 0,02 farkı (−0,37 ± 0,36) yeni
  çiftlerde +0,10 ± 0,21'e döndü. Yeni test çiftleri tam da bu yüzden gerekliydi.
- **Gözlemde sinyal var, RL onu kullanamadı.** Öğrenilebilirlik sınıflandırıcısı denetimli bir
  modeldir; yararlı göz atmayı tahmin etmede AUC'si 0,606'dır. Bu sınıflandırıcıyla göz atan kapılı
  ajan, c = 0,03'te sayfaların yalnızca %39'una göz atarak hiç göz atmayan ajanı −1,02 ± 0,46 tık
  geçti. Bu ajanın θ değeri doğrulamada seçildi, ölçümü yeni test çiftlerinde yapıldı; sonuç
  temizdir. Düşük c değerlerinde fark anlamlı değil: göz atma ucuz olduğunda “hep göz at” zaten
  iyi bir kural.
- **Pay büyük ve büyük kısmı alınamadı.** Kâhine göre kalan fark c = 0,03'te yaklaşık 3,5 tık. En
  iyi oynanabilir ajan (kapılı ajan) bunun 1,0 tıkını alıyor. Payın çoğu, mevcut gözlemle
  ayırt edilemeyen sayfalarda.

## 5. Sınırlar ve açıklamalar

- Eski kapı test çiftlerine c = 0,02 için iki kez bakıldı (pilot ve tanı denemesi). Bu çiftler nihai
  testten dışlandı.
- Nihai test tek bir kez çalıştırıldı. Çalıştırmadan sonra hiçbir ayar değiştirilmedi.
- Kapılı ajan 5. aşamanın RL olmayan bir ara adımıdır. Kapı ölçütü RL'yi şart koştuğu için sonucu
  kapıyı geçirmez; ayrı bir bulgu olarak raporlanır.
- Ölçümler yalnızca kısa yollu çiftlerde (en kısa yol ≤ 3) yapıldı. Uzun oyunlara genelleme
  ölçülmedi.
- RL'de yalnızca tek bir ayar takımı denendi (taklitle başlangıç + temkinli PPO); bkz. 2. bölüm. 1M
  adımlık tanı denemesi (c = 0,02; öğrenme oranı 3e-4, entropi 0,01, KL sınırı yok) da doğrulamada
  taklit modeliyle aynı düzeyde kaldı: 18,00'den 17,98'e.

## 6. Karar gerekiyor

Kapı sağlanmadı. Devam etmeden önce bir karar gerekiyor. Seçenekler:

1. **Negatif sonucu raporla ve 6. aşamaya geç.** RL'nin eşik kuralını geçemediği ana bulgu olur.
   Kapılı ajan, öğrenilmiş en iyi göz atma kuralı olarak raporda ve uygulamada yer alır.
2. **RL'ye ikinci bir deneme.** Örnek: kapılı ajanı taklit ederek başlamak ya da göz atma yararını
   doğrudan öğreten bir yardımcı kayıp eklemek. 5.000 test çiftine artık bakıldı. Yeni bir deneme
   için yeni ve ayrı bir test kümesi gerekir, bu yüzden test çiftlerinin sayısı ve kullanımı önceden
   sabitlenmeli.
3. **Kapı ölçütünü genişletmek** (“öğrenilmiş bir ajan” ifadesine). Bu sonradan yapılan bir ölçüt
   değişikliği olur; ancak danışman onayıyla ve raporda açıkça belirtilerek yapılabilir.

## 7. Testler

```bash
pytest tests/test_peek_metrics.py tests/test_rl_agent.py tests/test_peek_gate.py tests/test_learnability.py
```

| Test | Doğruladığı |
|---|---|
| `test_peek_metrics.py::test_game_agents_play_the_same_games_in_the_environment` | Eşik (τ = 0; 0,2; ∞) ve kâhin ajanları ortamda `game.py` ile aynı oyunları oynuyor. |
| `test_peek_metrics.py::test_decision_metrics` | Değişen, yararlı, zararlı ve boşa göz atma sayıları elle hesaplananla aynı. |
| `test_peek_metrics.py::test_paired_breakdown_parts_add_up` | Göz atma bedeli, ortak kazanılan oyunlar ve sonuç farkı toplamda eşleştirilmiş farkı veriyor. |
| `test_peek_metrics.py::test_final_pairs_skip_the_old_test_pairs` | Nihai test çiftleri eski kapı test çiftlerini içermiyor. |
| `test_peek_metrics.py::test_thresholds_file_must_match_the_validation_pairs` | Eşik dosyası başka çiftlerde üretildiyse değerlendirme duruyor. |
| `test_peek_metrics.py::test_gate_decision_averages_the_seeds_game_by_game` | Kapı kararı tohumları oyun oyun ortalıyor ve aralığı buna göre hesaplıyor. |
| `test_rl_agent.py::test_threshold_expert_plays_the_threshold_agents_games` | Uzman, eşik ajanıyla aynı oyunları oynuyor. |
| `test_rl_agent.py::test_demonstrations_follow_the_masks_and_discount_the_rewards` | Gösterimler eylem maskesine uyuyor, getiriler doğru indirimli. |
| `test_rl_agent.py::test_behaviour_cloning_learns_the_never_peek_rule` | Taklit, basit bir kuralı öğrenebiliyor. |
| `test_rl_agent.py::test_relative_title_input_is_the_gap_to_the_best_and_ignores_empty_slots` | Göreli başlık girdisi en iyi adaya göre hesaplanıyor, boş yuvalar yok sayılıyor. |
| `test_rl_agent.py::test_parallel_play_and_demonstrations_match_one_process` | Paralel oyun ve gösterimler tek süreçle aynı sonucu veriyor. |
| `test_rl_agent.py::test_parallel_measurement_of_the_oracle_matches_one_process` | Kâhinin paralel ölçümü tek süreçle aynı. |
| `test_rl_agent.py::test_cached_pairs_are_drawn_once_and_read_back` | Çift önbelleği bir kez çekiliyor, sonra okunuyor. |
| `test_rl_agent.py::test_undiscounted_demonstration_returns_are_minus_the_penalized_cost` | İkinci tur: γ = 1 iken gösterimlerin ilk adımdaki getirisi, oyunun eksi cezalı maliyetinin 100'de biri. |
| `test_rl_agent.py::test_checkpoints_keep_the_best_and_the_cloned_policy` | İkinci tur: en iyi ara kayıt ve taklit modeli saklanıyor, diğer ara kayıtlar siliniyor. |
| `test_peek_metrics.py::test_round2_sets_do_not_overlap_each_other_or_the_earlier_pairs` | İkinci tur: seçim ve teyit kümelerinin hedefleri ayrık; hiçbir küme önceki çiftlerle kesişmiyor; kümeler tekrarlanabilir. |
| `test_peek_gate.py::test_gate_closed_plays_like_never_peek_and_open_like_always_peek` | Kapı kapalıyken ajan hiç göz atmayan, açıkken hep göz atan ajan gibi oynuyor. |
| `test_peek_gate.py::test_top3_mode_peeks_at_most_three_per_page` | “top3” kipinde sayfa başına en çok üç göz atma yapılıyor. |
| `test_peek_gate.py::test_paired_difference_matches_evaluate` | Eşleştirilmiş fark, değerlendirme aracınınkiyle aynı. |
| `test_learnability.py` (5 test) | AUC hesabı, eksik adayların doldurulması, etiket tutarlılığı, durumların kaydedilip okunması, önyükleme. |

**Testlerin kapsamadıkları:** gerçek Türkçe veriyle eğitim ve değerlendirme. Bu belgedeki sayılar bu
çalıştırmalardan geliyor; aynı kod yolu testlerde sentetik graf üzerinde çalışır.

## 8. Yeniden üretmek için

`src/` klasöründen:

```bash
python -m rl_evaluation --stage thresholds --workers 8
python -m rl_agent --costs 0.005,0.01 --seed 0 --workers 3 --skip-existing --tensorboard ../data/interim/trwiki/20261001/models/rl/tb
python -m rl_agent --costs 0.02,0.03 --seed 0 --workers 3 --skip-existing --tensorboard ../data/interim/trwiki/20261001/models/rl/tb
python -m rl_evaluation --stage validation --workers 8
python -m rl_evaluation --stage final --workers 8
```

- `rl_agent` komutları 1 ve 2 numaralı tohumlar için de çalıştırılır. Komut çiftleri paralel
  çalıştırıldı; her eğitim yaklaşık 20 dakika sürdü.
- Doğrulama aşaması yaklaşık 28 dakika, nihai test yaklaşık 50 dakika sürer.
- Çift tohumu 0'dır. Eğitim çifti havuzunun ilk çekimi BFS nedeniyle yaklaşık 16 dakika sürer;
  sonraki çalıştırmalar önbellekten okur.
- Sonuçlar `models/rl/` altındaki `thresholds.json`, `selection.json` ve `final.json` dosyalarına
  yazılır. Nihai test `final.json` varken yeniden çalışmaz; yeniden çalıştırmak için `--again`
  gerekir (önerilmez).

## 9. İkinci tur: önceden sabitlenen plan

14 Aralık 2026'da, ikinci turun ilk eğitiminden önce yazıldı. İlk turun sonucu (1–6. bölüm) raporda
olduğu gibi kalır; ikinci tur onun yerine geçmez, yanında raporlanır.

### Gerekçe: indirim katsayısı göz atmayı sübvanse ediyordu

İlk turda γ = 0,999 kullanıldı ve her göz atma ayrı bir adımdı. Kalan beklenen maliyeti C tık olan
bir durumda “göz at, sonra tıkla” ile “doğrudan tıkla” arasındaki fark, göz atma kararı
değiştirmese bile yaklaşık şudur:

> eğitimdeki etkin göz atma bedeli ≈ c − (1 − γ)(1 + C)

| Kalan maliyet C | c = 0,005 | c = 0,01 | c = 0,02 | c = 0,03 |
|---:|---:|---:|---:|---:|
| 5 | −0,001 | 0,004 | 0,014 | 0,024 |
| 10 | −0,006 | −0,001 | 0,009 | 0,019 |
| 20 | −0,016 | −0,011 | −0,001 | 0,009 |
| 50 | −0,046 | −0,041 | −0,031 | −0,021 |

Eğitim hedefi ölçtüğümüz maliyetle aynı değildi: düşük c değerlerinde göz atmak ödüllendiriliyor,
yüksek c değerlerinde bedeli kabaca yarıya ya da üçte bire iniyordu. Bu uyumsuzluğun ilk turun
sonucunu ne kadar açıkladığını ancak deney gösterir. Oyun sonlu olduğu için düzeltme γ = 1'dir;
γ = 1 ile bir oyunun getirisi tam olarak eksi cezalı maliyetidir. Ödüllerin eğitimde 100'e
bölünmesi en iyi politikayı değiştirmez ve aynı kalır.

### Kümeler

Bütün kümeler en kısa yolu ≤ 3 tık olan çiftlerdir ve çift tohumu 0'dır.

| Küme | Hedefler | Üreteç | Dışlanan çiftler | Çift | Kullanım |
|---|---|---|---|---:|---|
| Eğitim havuzu | Eğitim hedefleri | [0, 4] | — | 20.000 | İlk turla aynı havuz |
| Seçim | Doğrulama hedeflerinin yarısı (A) | [0, 6] | İlk turun 2.000 doğrulama çifti | 2.000 | Basamakların ve ara kayıtların seçimi; istenildiği kadar bakılabilir |
| Teyit | Doğrulama hedeflerinin diğer yarısı (B) | [0, 9] | İlk turun 2.000 doğrulama çifti | 2.000 | Seçilen tek yapılandırma, bir kez |
| Test | Test hedefleri | [0, 10] | Eski 2.000 kapı test çifti ve ilk turun 5.000 nihai test çifti | 5.000 | Kapı kararı, bir kez |

- Doğrulama hedefleri, [0, 8] üreteciyle karıştırılıp ikiye bölünür. Böylece seçim ve teyit kümeleri
  hedef düzeyinde de ayrıktır.
- İlk tur bütün doğrulama ve test hedeflerini kullandı. Bu yüzden yeni kümeler önceki kümelerden yalnızca
  çift düzeyinde ayrıktır. Önceki kümelerde hedeflere özgü bir ayar yapılmadı; yine de bu bir sınırdır.
- Kesişmezlik kodda denetlenir. Kümeler eğitimden önce bir kez üretilip saklanır.

### Sabit kalanlar

- c = 0,02 ve 0,03. Tohumlar 0, 1 ve 2.
- 300.000 PPO adımı. Ara kayıtlar 50k, 100k, 200k ve 300k adımda alınır, taklit modeli de aday olarak ölçülür.
- Taklit için 3.000 uzman oyunu ve 10 epok.
- Öğrenme oranı 1e-4, kırpma 0,1, target_kl 0,02, entropi 0, 4 ortam.
- Ağ: aday ağı (göreli başlık girdisiyle).
- Taklit edilen eşik kuralı: kısa doğrulamada seçilen τ = 0,2.
- Kapılı ajanın θ değeri: ilk turun seçimi (0,160 ve 0,179). Yeniden ayarlanmaz.
- Kapı referansları: 8 Aralık kararı (c = 0,02 için eşik τ = 0,2, c = 0,03 için hiç göz atmayan).

### Basamaklar

| | Basamak 1 | Basamak 2 | Basamak 3 |
|---|---|---|---|
| γ | 1 | 1 | 1 |
| Başlangıç (öğretmen) | Eşik kuralı τ = 0,2 | Kapılı ajan | Kapılı ajan |
| Bilgi değeri yardımcı kaybı | Yok | Var (sayfa düzeyinde `gain` etiketi) | Var |
| Mimari | Mevcut | Mevcut + yardımcı çıkış | İki politika |
| Ne zaman | Şimdi | Basamak 1'in seçim sonuçlarından sonra, birlikte karar verilirse | Yalnızca Basamak 2 umut verirse |

Basamak 2 başarılı olursa, katkıları ayırmak için yalnızca kapılı ajanı taklit eden bir kontrol
koşulu da eğitilir.

### Raporlanacak karşılaştırmalar

Her karşılaştırmada tohum ortalaması alınır ve eşleştirilmiş %95 güven aralığı verilir.

| Karşılaştırma | Cevapladığı soru |
|---|---|
| RL − kapı referansı | Resmî kapı ölçütü sağlandı mı? (değişmedi) |
| RL − öğretmen | RL, taklit ettiği kurala bir şey kattı mı? |
| RL − taklit modeli | PPO, taklitle başladığı ağa bir şey kattı mı? |
| γ = 1 − γ = 0,999 | Düzeltme fayda sağladı mı? (ilk turun modelleri aynı seçim kümesinde) |

Bunların yanında oyun başına göz atma, yararlı ve zararlı karar oranları ile başarı oranı da raporlanır.

### Dur/devam kuralları

1. **Seçim kümesi.** Her basamaktan sonra sonuçlara birlikte bakılır ve bir sonraki basamağa karar verilir.
2. **Teyit kümesi.** Bütün basamaklar bitince seçim kümesinde en iyi olan tek yapılandırma, teyit kümesinde
   bir kez oynanır. Teyitte RL − referans farkı hiçbir c değerinde anlamlı biçimde negatif değilse ikinci
   tur burada biter. Test kümesine dokunulmaz; sonuç olumsuz olarak raporlanır.
3. **Test kümesi.** Yalnızca teyit geçilirse bir kez oynanır. Kapı ölçütü değişmez: en az bir c değerinde
   RL'nin tohum ortalaması referanstan anlamlı biçimde ucuz olmalı. RL − öğretmen ve RL − taklit modeli de
   aynı tabloda raporlanır.
4. **Her bakış kayıtlıdır.** Teyit ya da test kümesine yapılan her bakış bu belgeye yazılır.
