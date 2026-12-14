# Wikispeedia’da tekrarlanan ziyaretlerin etkisi

14 Aralık 2026

**Tekrarsız arama, üç eğitim tohumunda da hem SARSA’nın hem LambdaRank + MiniLM’in tamamladığı
rastgele görev sayısını artırdı.** İki sürümün de bitirdiği görevlerde yol oranı düştü.
İnsanların oynadığı 283 görevde en düşük ortalamayı tekrarsız LambdaRank + MiniLM verdi.
5.000 rastgele görevde tekrarsız eğitim alan SARSA, iki tohumda daha kısa yollarla daha çok görev bitirdi.

## Arama kuralı

[Önceki deneyde](wikispeedia-siralama.md) aynı sayfa farklı bağlantılardan yığına giriyor, her çıkarılışı
bir ziyaret sayılıyordu. Yeni kural, daha önce ziyaret edilen komşuları sıralama öncesinde eliyor.
Yığında beklerken başka bir dal üzerinden ziyaret edilmiş sayfalar da tepeye geldiklerinde atılıyor.
Bu işlem SARSA’nın sonraki durum değerini hesaplamasından, adım sayımından ve bırakma çekilişinden
önce yapılıyor. Henüz ziyaret edilmemiş bir sayfa daha öncelikli bir daldan seçilebiliyor.

Bütün tekrarsız koşullarda, bırakılan oyunlar dahil, kaydedilen her rotanın benzersiz sayfalardan
oluştuğu doğrulandı. Yığın önceki dallara dönebildiği için bu deneyde bir adım, aramanın seçtiği
sayfa ziyaretidir. Geri dönüşlere ayrıca ücret eklenmiyor. Bu değişiklik arama protokolünü
değiştiriyor. Sonuçlar aynı veri üzerindeki yerel yeniden üretimle karşılaştırılmalı.

## Deney düzeni

Önceki hedef bölmesi, 20.000 eğitim ve 2.000 doğrulama çifti, üç eğitim tohumu ve aynı test görevleri
kullanıldı. Her tohumda beş koşul çalıştırıldı.

- Orijinal SARSA önceki arama kuralıyla eğitildi ve değerlendirildi.
- Sabit SARSA aynı ağırlıklarla tekrarsız aramayı kullandı. Arama kuralının tek başına etkisini ölçüyor.
- Yeni SARSA aynı başlangıç ağırlıkları ve eğitim çiftleriyle tekrarsız aramada yeniden eğitildi.
- LambdaRank + MiniLM için her tohumda tek bir model eğitildi ve iki arama kuralıyla ayrı ayrı oynatıldı.
  Modelin eğitiminde en kısa yol etiketleri kullanıldı. Oyun sırasında bu uzaklıklar ajanlara verilmedi.

İnsan görevlerinde her ajan 283 görevin tamamını bitirdi. Rastgele görevlerde her ziyaret için bırakma
olasılığı 0,005. Aynı oyunda bütün ajanlara aynı rastgele sayı dizisi verildi. Ek yük, tamamlanan
oyunlarda ziyaret sayısının (başlangıç hariç) en kısa yol uzunluğuna oranının ortalaması.
Uzun yol oranı bu oranın 2’yi geçtiği oyunların payı.

| Tohum | Ajan | İnsan ek yük | İnsan uzun yol | Rastgele tamamlanan | Rastgele ek yük | Rastgele uzun yol |
|---|---|---:|---:|---:|---:|---:|
| 0 | Orijinal SARSA | 1,605 | %15,90 | 4586 | 2,931 | %20,13 |
| 0 | SARSA, sabit ağırlıklarla tekrarsız | 1,497 | %13,07 | 4732 | 2,376 | %20,54 |
| 0 | SARSA, tekrarsız yeniden eğitim | 1,486 | %11,66 | 4743 | 2,316 | %20,41 |
| 0 | LambdaRank + MiniLM | 1,652 | %15,90 | 4493 | 3,167 | %19,23 |
| 0 | LambdaRank + MiniLM, tekrarsız | 1,468 | %12,37 | 4687 | 2,527 | %19,63 |
| 1 | Orijinal SARSA | 1,681 | %14,49 | 4580 | 2,822 | %19,63 |
| 1 | SARSA, sabit ağırlıklarla tekrarsız | 1,557 | %12,01 | 4718 | 2,545 | %20,77 |
| 1 | SARSA, tekrarsız yeniden eğitim | 1,504 | %13,43 | 4736 | 2,409 | %21,77 |
| 1 | LambdaRank + MiniLM | 1,613 | %13,78 | 4458 | 3,182 | %18,10 |
| 1 | LambdaRank + MiniLM, tekrarsız | 1,432 | %11,66 | 4676 | 2,699 | %19,23 |
| 2 | Orijinal SARSA | 19,240 | %14,49 | 4126 | 3,209 | %14,28 |
| 2 | SARSA, sabit ağırlıklarla tekrarsız | 3,781 | %13,43 | 4404 | 3,564 | %18,28 |
| 2 | SARSA, tekrarsız yeniden eğitim | 1,606 | %12,72 | 4628 | 2,817 | %18,54 |
| 2 | LambdaRank + MiniLM | 1,692 | %15,19 | 4390 | 2,926 | %20,23 |
| 2 | LambdaRank + MiniLM, tekrarsız | 1,471 | %10,95 | 4628 | 2,832 | %20,76 |

### Sonuçları nasıl yorumlamalı?

- Orijinal SARSA’ya göre yeni SARSA sırasıyla 157, 156 ve 502 ek rastgele görev tamamladı.
  Tekrarsız LambdaRank + MiniLM’de kendi eski sürümüne göre artış 194, 218 ve 238 görev.
- Yeni görevler tamamlanan kümeyi değiştirdi. Örneğin tohum 2’de sabit SARSA 278 ek rastgele
  görev bitirirken ortalama ek yük 3,209’dan 3,564’e çıktı. Ortak 4.125 görevde ise ortalama
  ek yük 1,306 azaldı. Bu yüzden tamamlanma sayısı ile ortak görev farkı birlikte değerlendirilmeli.
- İnsan görevlerinde tekrarsız LambdaRank + MiniLM, yeni SARSA’dan ortalama 0,018–0,135 daha düşük
  ek yük verdi. Üç güven aralığı da sıfırı içeriyor. Rastgele görevlerde yeni SARSA tohum 0 ve 1’de
  ortak görevlerde daha kısa yollar buldu. Tohum 2’de iki yöntem de 4.628 görev tamamladı,
  ortak görevlerdeki fark belirsiz kaldı.

## Pac-Man örneği

Tohum 2’deki üç görevin de en kısa yolu dört adım. Tablodaki değerler yeni aramada gerçekten
oynanan oyunların adım sayılarıdır.

| Başlangıç | Orijinal SARSA | Sabit SARSA | Yeni SARSA | MiniLM | Tekrarsız MiniLM |
|---|---:|---:|---:|---:|---:|
| Hirohito | 4.535 | 442 | 19 | 4 | 4 |
| Fashion | 4.061 | 414 | 39 | 6 | 6 |
| Prime Minister of the United Kingdom | 3.863 | 401 | 12 | 5 | 5 |

Sabit SARSA’da bu üç oyunun her biri hâlâ 400 adımı aşıyor. Yeniden eğitim sonrasında en uzunu 39 adım.
Önceki raporda tohum 2’nin insan görevlerindeki tekrarlarını sonradan sayımdan çıkarınca 3,829 ek yük
hesaplanmıştı. Sabit ağırlıklarla tekrarları oynarken engellediğimizde 3,781 ölçtük. SARSA’nın
adaylara verdiği ağırlıklar yol konumuna bağlı olduğundan adım sayısı değişince seçim de değişebiliyor.

## Eşleştirilmiş farklar

İlk ajanın ek yükünden ikinci ajanınki çıkarıldı. Negatif değer ilk ajanın daha kısa yol bulduğunu
gösteriyor. Rastgele sütununda önce ortak tamamlanan görev sayısı veriliyor. %95 güven aralıkları
her tohum için hedef bazında 2.000 önyükleme örneğinden hesaplandı. Eğitim tohumları arasındaki
belirsizliği kapsamıyor. Çoklu karşılaştırma düzeltmesi uygulanmadı. MiniLM satırları LambdaRank + MiniLM’i ifade ediyor.

| Tohum | Karşılaştırma | İnsan görevleri | Rastgele görevler |
|---|---|---|---|
| 0 | Sabit SARSA − orijinal | -0,109 [-0,227 ile -0,040] | 4585 / -1,070 [-1,407 ile -0,766] |
| 0 | Yeni SARSA − orijinal | -0,119 [-0,308 ile 0,018] | 4562 / -1,015 [-1,410 ile -0,675] |
| 0 | Yeni SARSA − sabit SARSA | -0,011 [-0,100 ile 0,075] | 4693 / -0,098 [-0,275 ile 0,062] |
| 0 | Tekrarsız MiniLM − MiniLM | -0,185 [-0,318 ile -0,080] | 4493 / -1,347 [-1,720 ile -1,000] |
| 0 | Tekrarsız MiniLM − orijinal SARSA | -0,138 [-0,324 ile 0,007] | 4526 / -0,712 [-1,102 ile -0,334] |
| 0 | Tekrarsız MiniLM − yeni SARSA | -0,018 [-0,108 ile 0,072] | 4646 / 0,385 [0,163 ile 0,636] |
| 1 | Sabit SARSA − orijinal | -0,123 [-0,240 ile -0,032] | 4580 / -0,846 [-1,124 ile -0,604] |
| 1 | Yeni SARSA − orijinal | -0,177 [-0,393 ile -0,022] | 4547 / -0,816 [-1,106 ile -0,548] |
| 1 | Yeni SARSA − sabit SARSA | -0,054 [-0,170 ile 0,024] | 4672 / -0,202 [-0,370 ile -0,028] |
| 1 | Tekrarsız MiniLM − MiniLM | -0,181 [-0,330 ile -0,073] | 4458 / -1,370 [-1,815 ile -0,971] |
| 1 | Tekrarsız MiniLM − orijinal SARSA | -0,248 [-0,493 ile -0,055] | 4515 / -0,447 [-0,786 ile -0,103] |
| 1 | Tekrarsız MiniLM − yeni SARSA | -0,071 [-0,170 ile 0,030] | 4643 / 0,422 [0,182 ile 0,683] |
| 2 | Sabit SARSA − orijinal | -15,459 [-38,872 ile -3,034] | 4125 / -1,306 [-1,653 ile -0,980] |
| 2 | Yeni SARSA − orijinal | -17,634 [-43,694 ile -3,735] | 4097 / -1,501 [-1,949 ile -1,106] |
| 2 | Yeni SARSA − sabit SARSA | -2,175 [-4,665 ile -0,668] | 4370 / -1,237 [-1,597 ile -0,922] |
| 2 | Tekrarsız MiniLM − MiniLM | -0,222 [-0,390 ile -0,095] | 4390 / -1,157 [-1,444 ile -0,884] |
| 2 | Tekrarsız MiniLM − orijinal SARSA | -17,769 [-44,020 ile -3,744] | 4040 / -1,053 [-1,469 ile -0,613] |
| 2 | Tekrarsız MiniLM − yeni SARSA | -0,135 [-0,311 ile 0,014] | 4506 / -0,045 [-0,431 ile 0,332] |

## Yeniden çalıştırma

Wikispeedia verileri ve MiniLM önbelleği gerekir. Vektörler eksikse önce
`python -m data.wikispeedia_embeddings` çalıştırılır. Karşılaştırma yalnızca Wikispeedia kullanır.

```powershell
python -m learning_steps.revisits
python -m pytest -q tests/test_navigation_measurements.py
```
