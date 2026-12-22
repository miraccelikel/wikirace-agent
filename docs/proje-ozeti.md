# Proje özeti

*[English](overview.md)*

**Türkçe Vikipedi'de Wikirace ajanı.** Wikirace'te bir Vikipedi maddesinden başlanır ve yalnız bağlantılara
tıklayarak hedef maddeye ulaşılmaya çalışılır. Bu proje, oyunu Türkçe Vikipedi'de oynayan bir ajan geliştiriyor ve
pekiştirmeli öğrenmenin (RL) oyunu iyi oynamaya gerçekte ne kattığını soruyor. Yazılım Mühendisliği bitirme
projesidir.

## Soru bir kez değişti

**1. dönem: bilgi maliyetli ajan (1.–5. aşama).** Oyunun ilk biçiminde bilginin bedeli vardı. Ajan bağlantı
başlıklarını bedavaya görür, ama bir adayın giriş metnini okumanın ("göz atmanın") bedeli c'dir. Toplam maliyet:
tık + c × göz atma. Amaç, göz atmanın *ne zaman* değdiğini öğrenen bir RL ajanıydı.

- Önce İngilizce Wikispeedia verisinde bir prototip kuruldu. Ardından en çok okunan Türkçe Vikipedi maddelerinden
  29.178 maddelik bir alt grafa geçildi (1 Ekim 2026 dökümü).
- Mesafe modelleri, sabit kurallı ajanlar, taklit öğrenmesi ve PPO adım adım kuruldu.
- İlk nihai test (14 Aralık 2026) kapıyı **geçemedi**. Önceden planlanan üçüncü tur geçti: 20.000 yeni çiftte RL
  ajanı kapı referansından c = 0,02'de 1,43 ± 0,20, c = 0,03'te 1,67 ± 0,21 tık daha ucuzdu.
  ([5. aşama raporu](1-bilgi-maliyetli/asama5-kapi.md).)

Bu kazançlar, ajanların hedefe hiç ulaşamadığı oyunların sıklığı yanında küçük kaldı. Asıl zor sorun navigasyonun
kendisiydi: doğru bağlantıyı bulmak.

**2. dönem: navigasyon (v1).** Yeni soru: ajan en kısa yola ne kadar yaklaşabilir, RL güçlü bir denetimli
sıralayıcıya bir şey katar mı?

- Ana oyun G1: geri dönüş yok, en fazla 100 tık. Ölçüt: SPL = başarı × d / max(d, rota uzunluğu); d en kısa yol
  uzunluğu.
- Referans sıralayıcı N4: TF-IDF, iki çok dilli gömme ve Bilge (Türkçe bir gömme modeli) özellikleriyle LambdaRank.
- RL ajanı PPO-Full: her adımda N4'ün ilk adayıyla ilk 10 içinde Bilge'nin en iyisi arasında seçim yapar.
- Önceden kayıtlı, bir kez çalıştırılan nihai test (12.000 görev): PPO-Full, N4'ü **SPL'de +0,060 [+0,054, +0,067]**
  ve **başarıda +3,4 puan** geçti. ([Nihai test](2-navigasyon-v1/navigasyon-ppo-nihai-test.md).)
- Ajan oyunların %81'ini kazanıyor ama son bağlantıda zorlanıyor: hedefe iki tık yaklaşıp kaybettiği oyunların
  %92'sinde doğru bağlantı iki seçeneğinden biri hiç olmadı.
  ([Ajan ne yapıyor?](2-navigasyon-v1/navigasyon-v1-ajan-davranisi.md).)

**3. dönem: ikinci nesil (v2).** Kalan açık nereden geliyor ve sıralayıcı güçlenince RL daha çok katkı verir mi?

- Eşikler, sonuçlar görülmeden bir ön kayıtla sabitlendi.
- Güçlü aday havuzları (H6, H8) tam optimum rotanın erişilebilir olduğu görev sayısını artırdı. Ama güçlü
  sıralayıcıyı (N4+) kurmanın ön kayıtlı eşiği sağlanmadı.
- Aynı iki seçenekte tek adımlı denetimli seçici, SPL'de PPO'ya yetişti (fark +0,0014 [−0,0061, +0,0088]). PPO
  yalnız başarıda öndeydi (+1,94 puan); bu da uzun galibiyetlerden geliyordu.
- Sonuç: darboğaz karar algoritması değil, yerel bilgi ve aday üretimi. Yeni PPO eğitilmedi.
  ([Karar raporu](3-ikinci-nesil/navigasyon-v2-karar.md).)

## Proje ne gösteriyor?

1. **RL yardım ediyor, ama göründüğünden az.** RL, açgözlü sıralayıcıyı önceden kayıtlı kurallarla açıkça geçti.
   Bu kazancın çoğuna basit denetimli seçimle de ulaşılabiliyor.
2. **Adaylar, seçiciden daha önemli.** İki seçenek arasında seçim yapan bir ajan, seçimleri ne kadar iyi olursa
   olsun 3.200 seçim görevinin en çok 1.228'inde tam optimum rotayı tamamlayabilir.
3. **Süreç.** Her kapı, ön kayıt ve nihai test sonuçlar görülmeden yazıldı; korumalı test kümeleri bir kez açıldı.
   Olumsuz sonuçlar geldiği gibi raporlandı.

## Nasıl geliştirildi?

Çalışmayı yazar tasarladı ve bütün kararları verdi. Kodlama, deneyler ve rapor taslakları yapay zekâ kodlama
ajanlarıyla (Claude Code ve GPT Codex) yürütüldü; bağımsız denetimler ikinci bir ajanla yapıldı.

## Sonra nereye?

- [Okuma rehberi](README.tr.md): bütün belgeler, sırasıyla.
- Uygulama: `app/` altında ajanların oyunlarını yeniden oynatan, karşılaştıran ve aynı görevleri oynamanı sağlayan
  statik site ([kılavuz](../app/README.md)).
