# Aşama 5 kapısı: Türkçe grafta bilgi maliyetli RL ajanı

> **Son durum: kapı sağlandı (16 Aralık 2026).** Önceden yazılmış plana göre yapılan üçüncü turda, 20.000 yeni
> test çiftinde RL ajanı kapı referansından anlamlı biçimde ucuz çıktı (9. bölüm). İlk turun sonucu (kapı
> sağlanmadı) aşağıda değiştirilmeden duruyor; ilk turdan üçüncü tura ne değiştiğini 9. bölüm anlatır.

Geliştirme Planı (Bilgi Maliyetli) 5. aşama kapısı (8 Aralık 2026 kararıyla):

> RL ajanı, kısa yollu (en kısa yol ≤ 3 tık) test oyunlarında en az bir c değerinde kapı referansını
> eşleştirilmiş %95 güven aralığıyla geçmeli.

İlk tur (14 Aralık 2026):

| Kapı koşulu | Durum | Kanıt |
|---|---|---|
| RL, en az bir c değerinde referanstan anlamlı biçimde ucuz | **Sağlanmadı.** Dört c değerinde de güven aralığı sıfırı içeriyor | 3. bölüm |
| Nihai test bir kez, yeni çiftlerde | Sağlandı: 5.000 yeni çift, 14 Aralık 2026, tek çalıştırma | 1. bölüm |
| Referanslar aynı çiftlerde yeniden ölçülmüş | Sağlandı | 3. bölüm |

**Güncelleme (16 Aralık 2026):** Önceden yazılan plana göre yapılan üçüncü turda kapı sağlandı. 20.000 yeni test
çiftinde RL − referans farkı c = 0,02'de −1,43 ± 0,20, c = 0,03'te −1,67 ± 0,21 çıktı (9. bölüm, "Üçüncü turun
nihai testi"). Aşağıdaki 1–8. bölümler ilk turun sonucudur ve değiştirilmedi.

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
| `test_rl_agent.py::test_privileged_label_is_the_helps_label_and_changes_nothing_else` | Pozitif kontrol: ayrıcalıklı etiket, bağımsız bir BFS hesabıyla aynı; gözlemin geri kalanı ve oyunlar değişmiyor. |
| `test_rl_agent.py::test_labelled_rule_peeks_only_where_the_label_says_so` | Etiketli sabit kural yalnızca etiketli sayfalarda göz atıyor; etiket kullanım sayımı doğru. |
| `test_rl_agent.py::test_candidate_policy_reads_the_extra_privileged_feature` | Ağ ek etiket özelliğini alıyor ve etiket aktörün çıktısını değiştiriyor. |
| `test_rl_agent.py::test_page_mode_never_and_always_peek_play_the_same_games` | Sayfa düzeyinde kipte hiç göz atmayan ve hep göz atan kurallar adaya özel kiptekiyle aynı oyunları oynuyor. |
| `test_rl_agent.py::test_page_mode_peeks_at_every_candidate_once_per_page` | "Hepsine göz at" eylemi her adayı açıyor, aday başına c tutuyor, sayfa başına bir kez kullanılabiliyor. |
| `test_rl_agent.py::test_page_mode_policy_and_labelled_rule` | Sayfa düzeyinde kipte ağ 11 eylem üretiyor, taklit çalışıyor, etiketli kural %100 / %0 göz atıyor. |
| `test_rl_agent.py::test_workers_play_page_level_models_in_their_own_mode_next_to_the_references` | Üçüncü tur: değerlendirme, sayfa düzeyindeki modelleri kendi kiplerinde, referansları adaya özel kipte aynı çiftlerde oynatıyor. |
| `test_rl_agent.py::test_confirmation_and_gate_rules` | Üçüncü tur: teyit kuralı (iki nokta tahmini negatif) ve kapı ölçütü (güven aralığı tamamen sıfırın altında). |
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

### Basamak 1 sonuçları (seçim kümesi, 14 Aralık 2026)

γ = 1, eşik kuralı τ = 0,2 öğretmen, 3 tohum. Ara kayıtlar bu kümede seçildiği için sayılar iyimserdir.
Komut: `python -m rl_evaluation --stage selection2 --costs 0.02,0.03` (2.000 çift, çift tohumu 0).

| γ = 1 RL (tohum ort.) − | c = 0,02 | c = 0,03 |
|---|---:|---:|
| Kapı referansı | −0,33 ± 0,34 | −0,64 ± 0,82 |
| Öğretmen (eşik τ = 0,2) | −0,33 ± 0,34 | −0,38 ± 0,35 |
| Taklit modeli | −0,18 ± 0,30 | −0,21 ± 0,31 |
| γ = 0,999 RL (ilk tur) | +0,02 ± 0,28 | −0,29 ± 0,30 |

c = 0,03'te üç tohum da daha az göz attı (119 yerine 109,5 / 118,4 / 113,8). Kapılı ajan bu kümede
c = 0,03'te hiç göz atmayan ajanı geçemedi (+0,10 ± 0,74); nihai testte −1,02 ± 0,46 idi.

### Değişiklik: güç hesabı ve teyit kuralı (15 Aralık 2026, teyit ve test kümeleri açılmadan önce)

Teyit ve test kümelerine henüz hiç bakılmadı; yalnızca çift sayıları ve kesişimleri raporlandı. Aşağıdaki
değişiklikler sonuçlardan değil, ölçümün gücünden kaynaklanıyor.

**Güç hesabı.** İlk turun nihai testindeki (5.000 çift) güven aralıklarından, oyun başına farkların
standart sapması yaklaşık şöyledir:

| Karşılaştırma | Standart sapma |
|---|---:|
| c = 0,03'te RL − hiç göz atmayan | 19,5 tık |
| c = 0,02'de RL − eşik τ = 0,2 | 7,6 tık |
| RL − öğretmen | 5,0 tık |

Kaybedilen oyunlar (100 tık) bu dağılımı belirliyor. Buna göre %95 güven aralığının yarı genişliği ve
%80 güçle görülebilecek en küçük fark:

| Çift sayısı | c = 0,03 (hiç göz atmayana karşı) | c = 0,02 (eşik τ = 0,2'ye karşı) |
|---:|---|---|
| 2.000 | ±0,85; en küçük fark 1,22 | ±0,33; en küçük fark 0,48 |
| 5.000 | ±0,54; en küçük fark 0,77 | ±0,21; en küçük fark 0,30 |
| 8.000 | ±0,43; en küçük fark 0,61 | ±0,17; en küçük fark 0,24 |
| 20.000 | ±0,27; en küçük fark 0,39 | ±0,11; en küçük fark 0,15 |

Beklenen etkiler 0,2–0,5 tık büyüklüğünde. 5.000 çiftlik bir test, gerçek bir kazancı bile büyük
olasılıkla “anlamlı değil” diye raporlar.

**Değişiklikler:**

1. **Teyit kümesi 2.000'den 8.000 çifte, test kümesi 5.000'den 20.000 çifte çıkarıldı.** Hedefler,
   üreteçler ve dışlanan çiftler aynı kaldı; kümeler yeniden çekildi. Seçim kümesi değişmedi.
2. **Teyit kuralı.** 2.000 çiftte anlamlılık şartı c = 0,03'te pratikte geçilemezdi. Yeni kural: en az bir
   c değerinde hem RL − referans hem RL − öğretmen farkının ortalaması negatifse test kümesine geçilir.
   Anlamlılık yalnızca test kümesinde aranır. Kapı ölçütü değişmedi.

### Tanı deneyi: pozitif kontrol (15 Aralık 2026)

Bu deneyin amacı, ilk turdaki başarısızlığın kaynağını ayırt etmektir: gözlemdeki sinyal mi zayıf, yoksa
eğitim düzeneği (taklitle başlama + PPO, 300.000 adım) bu bütçeyle seçici göz atmayı öğrenemiyor mu?

- **Ne yapılır.** Gözleme, yalnızca bu deney için, her sayfada “bütün girişlere göz atmak tıkı
  iyileştirir mi” etiketi eklenir. Etiket BFS uzaklıklarından gelir ve öğrenilebilirlik testindeki
  “yararlı” etiketiyle aynıdır.
- **Neyle karşılaştırılır.** Bu etiketi kullanan sabit kural: etiket varsa bütün adaylara göz atar,
  yoksa göz atmadan başlıktaki ilk adaya tıklar. Bu kural RL'nin ulaşabileceği somut bir hedef verir.
- **Ayarlar.** c = 0,03, tohum 0. Diğer her şey Basamak 1 ile aynı: γ = 1, öğretmen τ = 0,2, 300.000 adım.
  Ölçüm seçim kümesinde yapılır.
- **Yorum.** RL, etiketli sayfalarda göz atıp diğerlerinde göz atmamayı öğreniyorsa düzenek çalışıyor
  demektir; darboğaz sinyaldir ve Basamak 2 sinyali ajana taşımaya odaklanır. Öğrenmiyorsa önce
  düzenek (bütçe, eylem yapısı) düzeltilir.
- **Sınır.** Bu ajan oynanabilir değildir, kapı ya da rapor karşılaştırmalarında kullanılmaz. Teyit ve
  test kümelerinde hiç oynanmaz.

#### Pozitif kontrolün sonucu (15 Aralık 2026)

Komut: `python -m rl_agent --costs 0.03 --seed 0 --gamma 1 --pair-set round2 --privileged --save
../data/interim/trwiki/20261001/models/rl2/privileged`. Ölçüm seçim kümesinde yapıldı (2.000 çift).

| Ajan | Maliyet | Göz atma | Etiketli sayfalarda göz atma | Etiketsiz sayfalarda göz atma |
|---|---:|---:|---:|---:|
| Öğretmen (eşik τ = 0,2) | 20,33 | 119,9 | — | — |
| Taklit modeli | 20,19 | 119,0 | %96,1 | %92,3 |
| RL, etiketli gözlemle (200k adımda seçildi) | 19,85 | 111,7 | %95,4 | %90,6 |
| Etiketli sabit kural | 15,06 | 19,8 | %100 | %0 |
| Kâhin (karşılaştırma için) | 16,50 | 11,7 | — | — |

Sayfaların %15'inde etiket vardı (4.586 / 31.153).

- **Etiket büyük bir kazanç sunuyordu.** Yalnızca etiketli sayfalarda göz atan sabit kural, öğretmenden
  5,3 tık daha ucuz. Kâhinden de ucuz, çünkü etiket girişlerin yanılttığı sayfaları da ayırt ediyor.
- **PPO etiketi kullanmayı öğrenmedi.** Etiketli ve etiketsiz sayfalardaki göz atma oranları arasındaki
  fark 4,8 puan; taklit modelinde zaten 3,8 puandı. Maliyetin gidişatı da etiketsiz Basamak 1 eğitimiyle
  (tohum 0) neredeyse aynı.
- **Sonuç: pozitif kontrolde darboğaz eğitim düzeneğinde.** Tek bir ikili özellik oyun başına 5 tık
  değerindeyken bile bu düzenek (taklitle başlama, temkinli PPO, 300.000 adım, yaklaşık 146 güncelleme) onu
  öğrenemedi. Gözlemdeki sinyali güçlendirmek (Basamak 2'nin ilk hali) tek başına yetmez; önce düzenek
  düzeltilmeli. Gerçek gözlemde ise hem düzenek hem de sinyalin zayıflığı darboğaz olabilir.
- **15,06 ulaşılabilecek en iyi maliyet değildir.** Etiket tek adımlık bir BFS iyileşmesine dayanır; göz
  atmanın sonraki sayfalardaki değerini ölçmez. Etiketli kural yalnızca bu etiketi kusursuz kullanan bir
  karşılaştırma noktasıdır.
- **Sınır.** Tek tohum ve tek ayar takımı.

#### Düzenek tezgâhı (15 Aralık 2026, pozitif kontrolden sonra)

Pozitif kontrol, darboğazın eğitim düzeneğinde olduğunu gösterdi. Bu yüzden Basamak 2'den önce düzenek, etiketli
ortamda (c = 0,03, tohum 0, γ = 1) düzeltilecek. Ölçüm yalnızca seçim kümesinde yapılır; teyit ve test kümelerine
dokunulmaz, kapı ölçütü değişmez.

| Deney | Değişiklik | Sınadığı neden |
|---|---|---|
| A1 | lr 3e-4, kırpma 0,2, KL sınırı yok, entropi 0,01, 1M adım; taklitle başlar | az güncelleme, temkinli ayarlar |
| A2 | A1 ile aynı, taklit yok (`--bc-games 0`) | taklide bağlılık |
| B | `--peek-actions page`: sayfada tek "hepsine göz at" eylemi, sonra tıklama; öğretmen sayfa düzeyindeki eşik kuralı | eylem yapısı, kredi ataması |

Başarı ölçütü: etiketsiz sayfalarda göz atma payı belirgin biçimde düşer ve etiketli sayfalardakinden açıkça
ayrılır; maliyet etiketli sabit kurala (15,06) yaklaşır. Etiketi öğrenen düzenek, etiketsiz ortamda Basamak 2'de
kullanılır.

Sonuçlar (seçim kümesi, c = 0,03, tohum 0):

| Deney | 0 adım | 100k | 250k | 500k | 750k | 1M | Etiketli / etiketsiz sayfalarda göz atma |
|---|---:|---:|---:|---:|---:|---:|---|
| A1 (taklitle başlar) | **20,19** | 20,38 | 21,02 | 20,57 | 20,59 | 21,22 | %96,1 / %92,3 (0 adımda kalan model, yani taklit) |
| A2 (taklit yok) | 73,73 | 21,32 | 21,14 | 20,16 | 19,30 | **17,96** | %98,5 / %78,5 |

- **A1:** gevşek ayarlar taklit modelini iyileştirmedi, hatta göz atmayı artırdı (119 → 133–142). Az güncelleme
  ve temkinli ayarlar tek başına neden değil.
- **A2:** taklitsiz PPO etiketi öğrenmeye başladı. Etiketli ve etiketsiz sayfalar arasındaki fark 20 puan
  (taklitte 3,8). Maliyet öğretmenden 2,4 tık daha düşük ve 1M adımda hâlâ düşüyor; etiketli sabit kural
  (15,06) henüz yakalanmadı.
- **Sonuç:** bu deneylerde taklitle başlamak öğrenmeyi sınırladı. Taklit modeli "neredeyse her sayfada göz at"
  davranışında kaldı ve gevşek PPO oradan çıkamadı.

B (sayfa düzeyinde eylem, taklit yok, A2'nin ayarları):

| Adım | 0 | 100k | 250k | 500k | 750k | 1M |
|---|---:|---:|---:|---:|---:|---:|
| Maliyet | 19,46 | 18,49 | 16,07 | **15,14** | 15,35 | 16,42 |
| Göz atma | 42,0 | 9,8 | 21,8 | 18,9 | 21,3 | 32,1 |

- Sayfa düzeyindeki öğretmenin (τ = 0,2) maliyeti 20,40; etiketli sabit kuralınki 15,06.
- 500k adımda seçilen model etiketli sayfaların %98,9'unda, etiketsiz sayfaların %0,8'inde göz atıyor
  (başlangıç modeli %64,3 / %18,3). **RL etiketli kuralı neredeyse tam olarak öğrendi** (maliyet farkı 0,08 tık).
- 1M adımda hafif bir bozulma var (16,42): KL sınırı olmadan politika kayabiliyor; kontrol noktası seçimi
  bunu karşılıyor.
- **Tezgâhın sonucu:** incelenen pozitif kontrol deneylerinde taklitle başlamak öğrenmeyi sınırladı (A1);
  taklitsiz başlatma tek başına yavaş öğrendi (A2); taklitsiz başlatma ve sayfa düzeyinde eylem birlikte
  yüksek seçicilik sağladı (B). Bu, PPO'nun **göz atmanın yararlı olduğu bilindiğinde** buna uygun davranmayı
  öğrenebildiğini gösterir. Göz atmanın yararlı olup olmayacağını kendi gözleminden çıkarabildiği henüz
  gösterilmedi; bu, araştırmanın asıl sorusu olarak kalıyor. Tek tohum ve tek maliyetle ölçüldü.

#### Üçüncü tur: B düzeneği, etiket olmadan (15 Aralık 2026, sonuçlardan önce yazıldı)

**Gerekçe.** Tezgâh, taklitle başlamanın ve adaya özel göz atma eylemlerinin öğrenmeyi engellediğini gösterdi.
Önceden kaydedilen ikinci turun Basamak 2'si (taklit öğretmenine VOI yardımcı kaybı) taklitle başlamaya
dayandığı için ertelenir. Yerine B düzeneği etiket olmadan sınanır.

**Düzenek.** `--peek-actions page --bc-games 0 --gamma 1 --learning-rate 3e-4 --clip-range 0.2 --target-kl 0
--ent-coef 0.01 --timesteps 1000000 --eval-at 100000,250000,500000,750000,1000000 --pair-set round2`.
Kontrol noktası seçim kümesinde seçilir.

**Sıra.**

1. Pilot: c = 0,03 ve 0,02, tohum 0. Seçim kümesinde öğretmen, hiç göz atmayan ajan ve kapılı ajanla
   karşılaştırılır. Kapılı ajan aynı politika türündedir (sayfa başına göz at / atma).
2. Pilot öğretmeni ya da hiç göz atmayan ajanı seçim kümesinde geçerse kalan tohumlar (1 ve 2) eğitilir.
3. Teyit (8.000 çift) ve test (20.000 çift), 15 Aralık'ta yazılan teyit kuralı ve kapı ölçütüyle.

**Ek ölçümler (eğitimsiz).** B modelinin ve referansların navigasyon ölçümleri (başarı, kazanılan oyunlarda
tıklama, BFS ek yükü, en kısa yolu bulma oranı, iki katından uzun yollar) ve ilk 10 aday kısıtının maliyeti
(ilk 10 aday içinden BFS'e göre seçen kâhin; en kısa yolun bir sonraki adımı adaylar arasında olmayan sayfaların
payı). Bunlar seçim kümesinde ölçülür.

**İleride (gerekirse).** B3: etiketin yerine öğrenilebilirlik sınıflandırıcısının olasılığı (AUC 0,606).
Tahmini bir fayda bilgisinin öğrenmeyi kolaylaştırıp kolaylaştırmadığını sınar.

#### Navigasyon ölçümleri (15 Aralık 2026, seçim kümesi, c = 0,03, eğitimsiz)

Seçim kümesindeki 2.000 çiftin en kısa yolu %16'sında 2, %83'ünde 3. Ek yük, kazanılan oyunlarda tıklama
sayısının en kısa yola oranıdır. "En kısa" sütunu kazanılan oyunlarda en kısa yolu bulma oranını, "> 2 kat"
sütunu en kısa yolun iki katından uzun oyunların payını gösterir.

| Ajan | Maliyet | Başarı | Tıklama (kazanılan) | Ek yük ort. / medyan | En kısa | > 2 kat | Göz atma |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hiç göz atmayan | 20,59 | %89,6 | 11,42 | 4,01 / 1,50 | %34,1 | %35,5 | 0 |
| Öğretmen (τ = 0,2) | 20,33 | %92,2 | 9,64 | 3,38 / 1,33 | %37,4 | %30,2 | 119,9 |
| Hep göz atan | 20,71 | %92,8 | 9,64 | 3,39 / 1,33 | %37,4 | %30,1 | 152,0 |
| Kâhin (girişler bedava) | 16,50 | %92,8 | 9,64 | 3,39 / 1,33 | %37,4 | %30,1 | 11,7 |
| RL γ = 1 (2. tur, tohum 0) | 19,85 | %92,1 | 9,41 | 3,29 / 1,33 | %37,1 | %31,0 | 109,5 |
| B (etiketli, tanı) | 15,14 | %93,2 | 8,34 | 2,94 / 1,33 | %42,1 | %25,1 | 18,9 |
| Etiketli sabit kural | 15,06 | %93,1 | 8,13 | 2,87 / 1,33 | %44,7 | %25,4 | 19,8 |
| İlk 10 aday BFS kâhini | 9,12 | %96,2 | 5,58 | 1,94 / 1,00 | %65,3 | %12,8 | 0 |

- **Navigasyon zayıf ve maliyetin büyük kısmı oradan geliyor.** En iyi gerçekçi ajanlar bile kazanılan
  oyunların yalnızca %37'sinde en kısa yolu buluyor; %30'unda en kısa yolun iki katından uzun yol kullanıyor.
- **Göz atma kararının payı sınırlı.** Girişler bedava olsa bile (kâhin) maliyet 16,50; kusursuz etiketle
  15,06. Aynı adaylar arasından BFS'e göre seçen kâhin ise 9,12. Yani maliyetin büyük kısmı göz atma
  kararından değil, adayların sıralanması ve seçilmesinden geliyor.
- **İlk 10 aday kısıtı da pahalı.** BFS kâhininin gezdiği sayfaların %72,5'inde en kısa yolun bir sonraki
  adımı 10 adayın dışında (11.827 / 16.323). Bu oran sayfa ağırlıklı: uzun ve kaybedilen oyunlar çok sayfa
  ekliyor. Yine de kâhin kazanılan oyunların ancak %65'inde en kısa yolu bulabiliyor.
- **Araştırma sorusu açısından:** 5. aşamanın kapısı göz atma kararının değerini ölçüyor; bu doğru. Ama
  raporda navigasyon kalitesinin ayrı bir başarı ölçütü olarak verilmesi gerekiyor. Mesafe modelinin ve aday
  seçicinin iyileştirilmesi (örneğin 7. aşamadaki Bilge özellikli mesafe modelleri) göz atmadan çok daha büyük
  bir kazanç alanı.

#### Üçüncü turun pilotu, c = 0,03 (15 Aralık 2026, seçim kümesi)

Kontrol noktaları: 100k 19,22 · **250k 18,59** · 500k 19,10 · 750k 18,99 · 1M 19,02 (göz atma 6 → 24 → 60 → 60 → 80).
Seçilen 250k. Kontrol noktası bu kümede seçildiği için aşağıdaki farklar iyimserdir.

| Ajan | Maliyet | Başarı | Tıklama (kazanılan) | En kısa | > 2 kat | Göz atma | Göz atılan sayfa | 1. adaydan başkası | Daha yakın / uzak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Hiç göz atmayan | 20,59 | %89,6 | 11,42 | %34,1 | %35,5 | 0 | %0 | %0 | — |
| Öğretmen (τ = 0,2) | 20,33 | %92,2 | 9,64 | %37,4 | %30,2 | 119,9 | %92,4 | %73,4 | %18,3 / %15,3 |
| Kapılı ajan | 20,69 | %90,6 | 10,18 | %35,6 | %30,4 | 70,5 | %39,9 | %33,0 | %22,4 / %13,0 |
| RL γ = 1 (2. tur, tohum 0) | 19,85 | %92,1 | 9,41 | %37,1 | %31,0 | 109,5 | %94,9 | %75,0 | %17,8 / %15,9 |
| **B2 (3. tur pilotu)** | **18,59** | %91,0 | 9,69 | %34,2 | %31,6 | 24,3 | %14,3 | %44,2 | %12,4 / %24,4 |

Eşleştirilmiş farklar (B2 − ajan; fark = göz atma maliyeti + ikisinin de kazandığı oyunlarda tıklama + kayıplar):

| Karşılaştırma | Fark | Göz atma | Ortak kazanılan oyunlarda tıklama | Kayıplar |
|---|---:|---:|---:|---:|
| − hiç göz atmayan | −1,99 ± 0,76 | +0,73 | −1,35 | −1,37 |
| − öğretmen | −1,73 ± 0,85 | −2,87 | +0,83 | +0,31 |
| − kapılı ajan | −2,10 ± 0,81 | −1,39 | −0,14 | −0,57 |
| − 2. tur RL | −1,26 ± 0,81 | −2,56 | +0,79 | +0,51 |

- B2 sayfaların yalnızca %14'ünde göz atıyor. Öğretmene ve 2. tur RL'ye karşı kazancı göz atmayı azaltmaktan
  geliyor; navigasyonu onlardan biraz kötü.
- Hiç göz atmayan ajana karşı kazancı navigasyondan geliyor: daha az kayıp ve kazanılan oyunlarda daha az tıklama.
- Göz atmadığı sayfaların %38,9'unda sıralamanın ilk adayından başkasına tıklıyor. Bu tıklamalar tek adımlık BFS
  ölçüsünde daha çok uzaklaştırıyor (%26,7 uzak, %10,3 yakın), ama oyun düzeyinde kayıpları azaltıyor. Olası
  açıklama: başlık puanı yerine derecesi yüksek (hub) sayfaları seçmek. Bu henüz doğrulanmadı.
- Pilot, plandaki ölçütü (seçim kümesinde öğretmeni ya da hiç göz atmayan ajanı geçmek) karşıladı; tohum 1
  başlatıldı.

#### Üçüncü turun pilotu, c = 0,02 (15 Aralık 2026, seçim kümesi)

Kontrol noktaları: 100k 19,79 · 250k 19,99 · 500k 19,23 · 750k 18,42 · **1M 18,26** (göz atma 0 → 0 → 2 → 37 → 42).
Eğri 1M adımda hâlâ düşüyordu. c = 0,02'nin kapı referansı eşik kuralı τ = 0,2 (öğretmen).

| Ajan | Maliyet | Başarı | Tıklama (kazanılan) | En kısa | > 2 kat | Göz atma | Göz atılan sayfa | 1. adaydan başkası |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hiç göz atmayan | 20,59 | %89,6 | 11,42 | %34,1 | %35,5 | 0 | %0 | %0 |
| Öğretmen (τ = 0,2), kapı referansı | 19,13 | %92,2 | 9,64 | %37,4 | %30,2 | 119,9 | %92,4 | %73,4 |
| Kapılı ajan | 19,19 | %91,6 | 9,72 | %36,1 | %30,5 | 94,5 | %57,7 | %47,3 |
| RL γ = 1 (2. tur, tohum 0) | 18,59 | %92,3 | 9,32 | %37,0 | %30,0 | 116,8 | %88,4 | %71,6 |
| **B2 (3. tur pilotu)** | **18,26** | %91,2 | 9,50 | %35,5 | %29,6 | 42,2 | %25,7 | %40,3 |

| Karşılaştırma (B2 − ajan) | Fark | Göz atma | Ortak kazanılan oyunlarda tıklama | Kayıplar |
|---|---:|---:|---:|---:|
| − hiç göz atmayan | −2,33 ± 0,82 | +0,84 | −1,60 | −1,57 |
| − öğretmen (kapı referansı) | −0,87 ± 0,75 | −1,55 | +0,36 | +0,32 |
| − kapılı ajan | −0,93 ± 0,77 | −1,05 | −0,07 | +0,19 |
| − 2. tur RL | −0,33 ± 0,74 | −1,49 | +0,68 | +0,48 |

- Örüntü c = 0,03 ile aynı: öğretmene karşı kazanç daha az göz atmaktan geliyor, navigasyonu biraz kötü.
- Göz atmadığı sayfaların %30,9'unda ilk adaydan başkasına tıklıyor (%9,8 yakın, %27,8 uzak).
- Pilot, plandaki ölçütü karşıladı; tohum 1 başlatıldı. Eğitim süresi plandaki gibi 1M adımda kalır; seçim
  kümesine göre ayar yapmamak için uzatılmaz.

#### Üçüncü turun eğitimleri tamamlandı (15 Aralık 2026)

Seçim kümesinde seçilen kontrol noktaları (maliyet, adım). Modeller `models/rl3/` klasöründe. Bu klasördeki
`_bc.zip` dosyaları taklit modeli değil, rastgele başlatılmış başlangıç politikasıdır.

| c | Tohum 0 | Tohum 1 | Tohum 2 |
|---|---:|---:|---:|
| 0,02 | 18,26 (1M) | 18,26 (1M) | 17,71 (1M) |
| 0,03 | 18,59 (250k) | 18,64 (1M) | 18,41 (500k) |

Tohum 1'in c = 0,03 eğitimi ilk denemede bellek yetersizliğinden çöktü (aynı anda üç ağır süreç). Baştan yeniden
çalıştırıldı; çöken eğitimle aynı ara değerleri verdi. Sıradaki adım: `python -m rl_evaluation --stage round3
--set selection --costs 0.02,0.03`.

#### Üçüncü turun seçim değerlendirmesi (15 Aralık 2026)

Komut: `python -m rl_evaluation --stage round3 --set selection --costs 0.02,0.03` (2.000 çift, çift tohumu 0).
Kontrol noktaları bu kümede seçildiği için farklar iyimserdir. Tohum ortalaması: her oyunun cezalı maliyeti
üç tohumun modelleri üzerinden ortalanır, karşılaştırılan ajanla oyun oyun eşleştirilir.

| c | 3. tur RL (3 tohum) | − kapı referansı | − öğretmen | − kapılı ajan | − 2. tur RL (3 tohum) |
|---|---:|---:|---:|---:|---:|
| 0,02 | 18,08 | −1,05 ± 0,63 | −1,05 ± 0,63 | −1,11 ± 0,66 | −0,72 ± 0,54 |
| 0,03 | 18,55 | −2,04 ± 0,72 | −1,78 ± 0,74 | −2,14 ± 0,72 | −1,40 ± 0,64 |

Tohumlar tek tek (referansa göre fark; göz atma bedeli / ortak kazanılan oyunlarda tıklama / sonuç farkı):

| c | Tohum 0 | Tohum 1 | Tohum 2 |
|---|---|---|---|
| 0,02 | −0,87 ± 0,75 (−1,55 / +0,36 / +0,32) | −0,87 ± 0,68 (−0,43 / −0,29 / −0,15) | −1,42 ± 0,73 (−0,99 / −0,56 / +0,13) |
| 0,03 | −1,99 ± 0,76 (+0,73 / −1,35 / −1,37) | −1,95 ± 0,88 (+2,35 / −2,22 / −2,08) | −2,18 ± 0,76 (+0,65 / −1,70 / −1,12) |

- Her iki c'de üç tohum da referansın altında; tohum ortalamasının farkları iki c'de de sıfırdan uzak.
- Tohumlar göz atma miktarında ayrışıyor (c = 0,03'te sayfaların %13–51'i; c = 0,02'de %26–64'ü), maliyetleri ise
  birbirine yakın. Farklı göz atma / navigasyon dengeleri benzer maliyete ulaşıyor.
- 3. tur, 2. tur RL'yi de iki c'de geçiyor (−0,72 ve −1,40).
- Sıradaki adım: teyit kümesi (8.000 çift, bir kez), kullanıcı onayıyla.

#### Üçüncü turun teyit değerlendirmesi (15 Aralık 2026)

Komut: `python -m rl_evaluation --stage round3 --set confirmation --costs 0.02,0.03` (8.000 çift, çift tohumu 0,
bir kez oynandı). Modeller seçim aşamasında `rl3/selection_round3.json` içine yazılanlarla aynıdır. Sonuç
`rl3/confirmation_round3.json` dosyasında.

| c | 3. tur RL (3 tohum) | − kapı referansı | − öğretmen | − kapılı ajan | − 2. tur RL (3 tohum) |
|---|---:|---:|---:|---:|---:|
| 0,02 | 17,53 | −1,19 ± 0,31 | −1,19 ± 0,31 | −1,20 ± 0,31 | −1,07 ± 0,27 |
| 0,03 | 18,40 | −1,70 ± 0,33 | −1,49 ± 0,36 | −1,00 ± 0,34 | −1,18 ± 0,32 |

Tohumlar tek tek (referansa göre fark; göz atma bedeli / ortak kazanılan oyunlarda tıklama / sonuç farkı):

| c | Tohum 0 | Tohum 1 | Tohum 2 |
|---|---|---|---|
| 0,02 | −1,03 ± 0,37 (−1,55 / +0,31 / +0,22) | −1,10 ± 0,34 (−0,45 / −0,53 / −0,12) | −1,46 ± 0,36 (−0,96 / −0,36 / −0,14) |
| 0,03 | −1,74 ± 0,37 (+0,71 / −1,40 / −1,05) | −1,78 ± 0,39 (+2,27 / −2,49 / −1,56) | −1,60 ± 0,36 (+0,65 / −1,37 / −0,87) |

- **Teyit kuralı sağlandı** (iki c'de de RL − referans ve RL − öğretmen nokta tahminleri negatif).
- Seçim kümesine göre küçülme: c = 0,03'te referans farkı −2,04'ten −1,70'e, öğretmen farkı −1,78'den −1,49'a
  indi; c = 0,02'de küçülme yok (−1,05 → −1,19). Seçimdeki iyimserlik payı küçük çıktı.
- Teyit kümesinde anlamlılık şart değildi; yine de bütün tohum ortalaması farklarının güven aralıkları sıfırı
  dışarıda bırakıyor. Bu, testin sonucunu belirlemez; kapı yalnızca test kümesinde değerlendirilir.
- Kazancın kaynağı iki c'de farklı. c = 0,02'de daha az göz atma (göz atma bedeli −0,45 ile −1,55 arası). c = 0,03'te
  ise referans hiç göz atmadığından kazanç navigasyondan geliyor: ortak kazanılan oyunlarda daha az tık, daha az
  kayıp oyun.
- Kapılı ajan c = 0,03'te teyit kümesinde güçlü bir rakip (19,40); 3. tur onu da −1,00 ± 0,34 ile geçiyor.
- Sıradaki adım: test kümesi (20.000 çift, bir kez), kullanıcı onayıyla:
  `python -m rl_evaluation --stage round3 --set test --costs 0.02,0.03`.

#### Üçüncü turun nihai testi (16 Aralık 2026)

Komut: `python -m rl_evaluation --stage round3 --set test --costs 0.02,0.03` (20.000 yeni çift, test hedefleri,
çift tohumu 0, bir kez oynandı, 15 Aralık 21:56 – 16 Aralık 00:27). Modeller seçim aşamasında dondurulanlarla
aynıdır. Sonuç `rl3/test_round3.json` dosyasında.

**Örneklem notu (16 Aralık 2026'da kayıtlardan denetlendi).**

- **Kayıtlar ve benzersiz çiftler:** `rl/pairs/round2_test_s0_20000_d3.npz` 20.000 kayıt içeriyor; bunlar
  19.998 benzersiz yönlü başlangıç–hedef çiftine karşılık geliyor. İki çift ikişer kez çekilmiş; fazladan kayıt
  sayısı 2.
- **Hedefler ve mesafeler:** 3.826 farklı hedef var, hepsi test hedefi. En kısa yol dağılımı: d = 1'de 62,
  d = 2'de 3.032, d = 3'te 16.906 kayıt.
- **Tekrarın nedeni:** `fresh_pairs` önceki kümeleri dışlıyor ama aynı çekilişte seçilen çiftleri dışlamıyor.
  Seçim kümesinde (2.000 kayıt) ve teyit kümesinde (8.000 kayıt) de birer çift iki kez var.
- **Hesaplama:** Bütün sonuçlar ve kapı, özgün 20.000 kayıt üzerinden hesaplandı; tekrar eden çiftler iki kez
  sayıldı. Kayıtlar değiştirilmedi, kapı yeniden hesaplanmadı.
- **Eski testlerle kesişim:** Eski 2.000 çiftlik kapı testiyle ve ilk turun 5.000 çiftlik nihai testiyle ortak
  yönlü çift yok. Hedefler ise büyük ölçüde ortak:
  - eski kapı testinin 1.515 hedefinden 1.470'i;
  - ilk nihai testin 2.635 hedefinden 2.524'ü;
  - iki eski testin birleşimindeki 3.024 farklı hedeften 2.892'si.

  Nihai testin 3.826 hedefinden 934'ü daha önce hiçbir testte kullanılmamıştı.
- **Hedef ayrıklığı:** Test hedefleri eğitim havuzunun, seçim kümesinin, teyit kümesinin ve ilk turun doğrulama
  çiftlerinin hedefleriyle hiç kesişmiyor.
- **Hedeflerin tekrar kullanılması eğitim sızıntısı değil:** Bu hedefler hiçbir modelin eğitiminde
  kullanılmadı. Ancak ilk turun nihai test sonucu 2. ve 3. turun tasarımını etkiledi. Bu nedenle nihai test,
  geliştirme sürecine tamamen kapalı bir hedef kümesinde yapılmış sayılmaz; tamamen yeni olan 934 hedef bu
  durumun dışında kalıyor.

**Kapı sağlandı:** iki c'de de tohum ortalamasındaki RL − referans farkının %95 güven aralığı tamamen sıfırın
altında.

| c | 3. tur RL (3 tohum) | Referans | − referans | − öğretmen | − kapılı ajan | − 2. tur RL (3 tohum) |
|---|---:|---:|---:|---:|---:|---:|
| 0,02 | 17,16 | 18,59 (eşik τ = 0,2) | **−1,43 ± 0,20** | −1,43 ± 0,20 | −1,17 ± 0,20 | −1,47 ± 0,18 |
| 0,03 | 17,99 | 19,66 (hiç göz atmayan) | **−1,67 ± 0,21** | −1,75 ± 0,22 | −1,16 ± 0,21 | −1,68 ± 0,20 |

Tohumlar tek tek (referansa göre fark; göz atma bedeli / ortak kazanılan oyunlarda tıklama / sonuç farkı):

| c | Tohum 0 | Tohum 1 | Tohum 2 |
|---|---|---|---|
| 0,02 | −1,37 ± 0,25 (−1,55 / +0,10 / +0,08) | −1,15 ± 0,22 (−0,46 / −0,35 / −0,35) | −1,76 ± 0,23 (−0,96 / −0,32 / −0,49) |
| 0,03 | −1,68 ± 0,23 (+0,66 / −0,92 / −1,43) | −1,64 ± 0,26 (+2,22 / −1,96 / −1,90) | −1,68 ± 0,23 (+0,60 / −1,07 / −1,22) |

Üç kümede tohum ortalamasının referansa göre farkı:

| c | Seçim (2.000) | Teyit (8.000) | Test (20.000) |
|---|---:|---:|---:|
| 0,02 | −1,05 ± 0,63 | −1,19 ± 0,31 | −1,43 ± 0,20 |
| 0,03 | −2,04 ± 0,72 | −1,70 ± 0,33 | −1,67 ± 0,21 |

- Altı modelin her biri tek başına da referansı anlamlı olarak geçiyor. 2. tur RL test kümesinde referansla aynı
  düzeyde kaldı (−0,06 ile +0,16 arası); kazanç 3. turun düzeneğinden (taklitsiz başlangıç, sayfa düzeyinde göz
  atma, gevşek PPO) geliyor.
- Seçimdeki iyimserlik payı c = 0,03'te yaklaşık 0,4 tık; c = 0,02'de test farkı seçimdekinden büyük.
- **Kazancın kaynağı** c = 0,02'de ağırlıklı olarak daha az göz atmadır. c = 0,03'te RL, hiç göz atmayan
  referansa göre daha az oyun kaybetti ve iki ajanın da kazandığı oyunlarda daha az tıkladı.
- **Öğretmenle karşılaştırma.** c = 0,03'te her ajanın kendi kazandığı oyunlardaki ortalama tıklama sayısı
  öğretmende 9,20, üçüncü tur RL'de tohum 0, 1 ve 2 için sırasıyla 10,22, 8,84 ve 9,87 oldu. Ajanların
  kazandığı oyunlar farklı olabildiğinden bu ortalamalar, ikisinin de kazandığı oyunlarda hangisinin daha
  kısa rota izlediğini göstermez. Nihai test kaydında RL ile öğretmen için bu eşleştirilmiş tıklama hesabı yok.
- **Sınırlar:**
  - Kapı üçüncü turda sağlandı. İlk turun nihai testi (5.000 çift, 14 Aralık) kapıyı sağlamamıştı; o sonuç
    1–8. bölümlerde olduğu gibi duruyor. 2. ve 3. turun planı, test kümesi açılmadan önce yazıldı; geliştirme
    yalnızca seçim kümesinde yapıldı, teyit ve test kümeleri birer kez oynandı.
  - Kapı, RL'nin bu ortamda sabit kurallardan daha düşük cezalı maliyete ulaştığını gösteriyor. En kısa
    yolu bulma ve doğru zamanda göz atma ayrıca ölçülmeli. Seçim kümesindeki navigasyon ölçümlerinde
    gerçekçi ajanlar kazandıkları oyunların %34–37'sinde en kısa yolu buldu. İlk 10 aday içinden seçim
    yapan BFS kâhininin maliyeti 9,12 tıktı.
  - Nihai testte c = 0,03 için başlık sıralamasındaki ilk adayın seçilmediği kararlar incelendi.
    Üçüncü tur RL'de (tohum 0) seçilen aday, bu kararların %12,7'sinde hedefe ilk adaydan daha yakın,
    %23,9'unda daha uzaktı. Öğretmende bu oranlar sırasıyla %18,1 ve %14,9 oldu. Kalan kararlarda
    iki adayın hedefe BFS mesafesi eşitti. Hesap, göz atılan ve göz atılmayan sayfaları birlikte kapsıyor.
    Bu oranlardan ajanın mevcut sayfaya göre hedefe yaklaşıp yaklaşmadığı çıkarılamaz.
