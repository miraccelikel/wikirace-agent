// Text of the research screen. Every section names the passages of the reports its numbers come from;
// tests/research.test.ts checks that each number on the screen stands in one of them.
export const REPO_URL = 'https://github.com/miraccelikel/wikirace-agent';
export const PROFILE_URL = 'https://github.com/miraccelikel';
export const reportUrl = (file: string): string => `${REPO_URL}/blob/main/${file}`;

export type SectionId = 'amac' | 'sorular' | 'graf' | 'algoritmalar' | 'bilgi-maliyeti' | 'navigasyon' | 'rl' | 'sinirlar' | 'raporlar' | 'gelistirici';
export interface Source { file: string; quotes: string[] }

const OVERVIEW = 'docs/proje-ozeti.md';
const GRAPH = 'docs/1-bilgi-maliyetli/asama3-kapi.md';
const COST = 'docs/1-bilgi-maliyetli/asama5-kapi.md';
const DECISION = 'docs/2-navigasyon-v1/navigasyon-karar.md';
const FINAL = 'docs/2-navigasyon-v1/navigasyon-ppo-nihai-test.md';
const BEHAVIOUR = 'docs/2-navigasyon-v1/navigasyon-v1-ajan-davranisi.md';
const SECOND = 'docs/3-ikinci-nesil/navigasyon-v2-karar.md';
const GUIDE = 'docs/README.tr.md';

export const SECTIONS: { id: SectionId; title: string }[] = [
  { id: 'amac', title: 'Projenin amacı' },
  { id: 'sorular', title: 'Araştırma soruları' },
  { id: 'graf', title: 'Türkçe Vikipedi grafı' },
  { id: 'algoritmalar', title: 'Kullanılan algoritmalar' },
  { id: 'bilgi-maliyeti', title: 'Bilgi maliyetli deneyler' },
  { id: 'navigasyon', title: 'Navigasyon deneyleri' },
  { id: 'rl', title: 'RL’nin katkısı' },
  { id: 'sinirlar', title: 'Sınırlılıklar' },
  { id: 'raporlar', title: 'Teknik raporlar' },
  { id: 'gelistirici', title: 'Geliştirici ve kaynak kod' },
];

export const HERO = {
  title: 'Yalnız önündeki sayfayı gören bir ajan, en kısa yola ne kadar yaklaşabilir?',
  lead: 'Oyunun arkasında bir araştırma var. Türkçe Vikipedi’de gezinen ajanlar geliştirildi ve pekiştirmeli öğrenmenin (RL) onlara gerçekte ne kattığı, kuralları önceden yazılan deneylerle ölçüldü.',
};

export const KEY_FIGURES: { value: string; label: string; set: string }[] = [
  { value: '%81,33', label: 'PPO ajanının hedefe ulaştığı oyunlar', set: 'Nihai test' },
  { value: '+0,060', label: 'PPO ajanının sıralayıcıya göre SPL farkı', set: 'Nihai test' },
  { value: '12.000', label: 'nihai testteki görev; küme bir kez açıldı', set: 'Nihai test' },
  { value: '29.178', label: 'maddelik Türkçe Vikipedi grafı', set: 'Veri' },
];

export const TEXT: Record<'amac' | 'graf' | 'algoritmalar' | 'bilgi-maliyeti' | 'navigasyon' | 'rl', string[]> = {
  amac: [
    'Wikirace’te bir Vikipedi maddesinden başlanır ve yalnız bağlantılara tıklanarak hedef maddeye ulaşılır. Bu proje, oyunu Türkçe Vikipedi’de oynayan bir ajan geliştiriyor ve RL’nin oyunu iyi oynamaya ne kattığını soruyor.',
    'Ajan haritayı görmez. Bulunduğu sayfaya, bağlantıların başlıklarına ve bağlantı sayılarına, hedef maddenin girişine bakar; bir bağlantının arkasındaki metni açmadan bilemez. Geri dönemez ve en çok 100 tıklayabilir.',
    'Ana ölçü SPL’dir: kazanılan oyunda en kısa yol ÷ tık sayısı, kaybedilen oyunda 0. En kısa yoldan kazanan ajan 1 alır.',
  ],
  graf: [
    'Graf, Vikipedi’nin 1 Ekim 2026 dökümünden kuruldu. Yönlendirmeler asıl maddelerine bağlandı, sonra en çok okunan maddeler seçildi. Son adımda yalnız her maddesinden her maddesine ulaşılabilen en büyük parça bırakıldı; böylece her görevin bir çözümü var.',
    'Bir maddeden ortalama 56,9, ortanca 36 bağlantı çıkıyor. Navigasyon görevleri en kısa yola göre dört eşit gruba ayrıldı: 2, 3, 4 ve 5+ tık.',
  ],
  algoritmalar: [
    'Ajan her sayfada aynı sırayla karar verir. RL’nin işi son adımdaki seçimdir: iki öneriden hangisine gidileceği.',
  ],
  'bilgi-maliyeti': [
    'Projenin ilk sorusu şuydu: bir bağlantının giriş metnine göz atmanın bedeli varsa, ajan ne zaman göz atacağını öğrenebilir mi? Toplam maliyet, tık sayısı + c × göz atma sayısı olarak ölçüldü.',
    'İlk nihai test önceden konan başarı koşulunu geçemedi. Önceden planlanan üçüncü turda, 20.000 yeni görevde RL ajanı RL kullanmayan referanstan daha ucuza oynadı: c = 0,02’de 1,43 ± 0,20, c = 0,03’te 1,67 ± 0,21 tık.',
    'Kazanç gerçekti ama küçüktü. Asıl zorluk göz atmak değil, hedefe giden doğru bağlantıyı bulmaktı. Araştırma bu yüzden navigasyona yöneldi.',
  ],
  navigasyon: [
    'Önce dokuz sıralayıcı denendi ve en iyisi referans seçildi. PPO ajanı üç kez, farklı rastgele başlangıçlarla eğitildi; sonra dondurulup önce teyit kümesinde, ardından nihai testte birer kez ölçüldü.',
    'Ajan hedefe yaklaşmakta iyi, son bağlantıyı bulmakta zorlanıyor. Seçim kümesinde kaybettiği 1.800 oyunun %81,94’ünde hedefe iki tık kadar yaklaştı. Bu oyunların %91,93’ünde doğru bağlantı iki önerisinden biri hiç olmadı.',
    'İkinci dönemde bu açığın kaynağı arandı. İki öneriyle, seçimler kusursuz olsa bile 3.200 seçim görevinin en çok 1.228’inde en kısa yol tamamlanabiliyor. Yani belirleyici olan, ajanın önüne hangi bağlantıların geldiği.',
  ],
  rl: [
    'PPO ajanı, hep ilk sıradakine giden sıralayıcıyı nihai testte açıkça geçti: SPL farkı +0,060, başarı farkı +3,4 puan.',
    'Ama aynı iki öneri arasında seçim yapan, RL kullanmayan basit bir denetimli seçici SPL’de PPO’ya yetişti. Aradaki fark +0,0014 ve belirsizlik aralığı sıfırı içeriyor. PPO yalnız başarıda öndeydi (+1,94 puan); bu da uzun yoldan kazanılan oyunlardan geliyor.',
    'Sonuç: RL yardım ediyor ama göründüğünden az. Darboğaz karar algoritması değil, aday bağlantılar ve yerel bilgi.',
  ],
};

export const QUESTIONS: { q: string; a: string; to: SectionId }[] = [
  { q: 'Bilginin bedeli varken ajan ne zaman bakacağını öğrenebilir mi?', a: 'Evet, ama kazancı küçük. İlk deneme başarısızdı, üçüncü tur koşulu geçti.', to: 'bilgi-maliyeti' },
  { q: 'Ajan en kısa yola ne kadar yaklaşabilir?', a: 'Kazandığı oyunların %49,84’ünde en kısa yolu ya da bir tık uzununu buluyor (nihai test).', to: 'navigasyon' },
  { q: 'RL, güçlü bir sıralayıcıya bir şey katar mı?', a: 'Evet: nihai testte +0,060 SPL ve +3,4 puan başarı.', to: 'rl' },
  { q: 'Aynı kazanca RL olmadan ulaşılabilir mi?', a: 'SPL’de büyük ölçüde evet. Bu bulgu seçim kümesinden, yani keşif niteliğinde.', to: 'rl' },
];

export const GRAPH_STEPS: { value: string; unit: string; note: string }[] = [
  { value: '701.619', unit: 'madde', note: 'Dökümdeki bütün maddeler, 55,2 milyon bağlantı' },
  { value: '30.000', unit: 'madde', note: 'Eylül 2026’da en çok okunanlar' },
  { value: '29.178', unit: 'madde', note: 'Hepsi birbirine ulaşabilen en büyük parça, 1.660.743 bağlantı' },
];

export const DECISION_STEPS: { title: string; text: string }[] = [
  { title: 'Bağlantılar', text: 'Sayfadaki, daha önce gidilmemiş bütün bağlantılar toplanır.' },
  { title: 'Sıralayıcı', text: 'Hepsini puanlar ve ilk 10 adayı bırakır.' },
  { title: 'İki öneri', text: 'Biri sıralayıcının ilk adayı, öteki Bilge modeline göre hedefe en benzeyen aday.' },
  { title: 'Seçim', text: 'PPO ajanı iki öneriden birini seçer ve o sayfaya gider.' },
];

export const METHODS: { name: string; text: string }[] = [
  { name: 'TF-IDF ve metin gömmeleri', text: 'Başlıkların hedefe benzerliğini ölçer: iki çok dilli model ve Türkçe Bilge modeli.' },
  { name: 'LambdaRank', text: 'Bu benzerlikleri birleştirip bağlantıları sıralamayı öğrenir (LightGBM).' },
  { name: 'PPO', text: 'RL yöntemi. Seçmeyi oyunları oynayarak ve sonuçlarını görerek öğrenir.' },
  { name: 'Denetimli seçici', text: 'Aynı seçimi, doğru cevabı bilinen örneklerden öğrenir. RL’nin katkısını ölçmek için karşılaştırma ajanıdır.' },
  { name: 'Taklit ağacı', text: 'PPO’nun kararlarını taklit eden küçük bir karar ağacı.' },
  { name: 'DAgger seçicisi', text: 'Denetimli seçicinin, kendi oyunlarında karşılaştığı durumlarla yeniden eğitilmişi.' },
  { name: 'BFS', text: 'En kısa yolu bulur. Yalnız ölçmek ve eğitim etiketi için kullanılır; ajanlar oynarken bu bilgiyi görmez.' },
];

/** Final test, ranker against PPO. */
export const FINAL_TABLE: { name: string; ranker: string; ppo: string }[] = [
  { name: 'Başarı', ranker: '%77,98', ppo: '%81,33' },
  { name: 'En kısa yoldan kazanılan (galibiyetler içinde)', ranker: '%26,56', ppo: '%31,56' },
  { name: 'En çok bir fazla tıkla kazanılan (galibiyetler içinde)', ranker: '%44,45', ppo: '%49,84' },
];

/** SPL differences with their 95% intervals; the texts are what the reports print. */
export const EFFECTS: { name: string; set: string; value: number; low: number; high: number; text: string; range: string }[] = [
  { name: 'PPO ajanı − sıralayıcı', set: 'Nihai test, 12.000 görev', value: 0.06, low: 0.054, high: 0.067, text: '+0,060', range: '[+0,054, +0,067]' },
  { name: 'PPO ajanı − denetimli seçici', set: 'Seçim kümesi, 3.200 görev', value: 0.0014, low: -0.0061, high: 0.0088, text: '+0,0014', range: '[−0,0061, +0,0088]' },
];

export const LIMITS: { title: string; text: string }[] = [
  { title: 'Tek dil, tek graf', text: 'Sonuçlar Türkçe Vikipedi’nin en çok okunan maddeleri, bu oyun kuralları ve üç eğitim için geçerli. Başka dillere ya da graflara genellenemez.' },
  { title: 'Kazancın kaynağı ayrıştırılmadı', text: 'PPO’nun kazancının ne kadarının öğrendiği özelliklerden geldiği bilinmiyor. Sonuç, ajanın uzun vadeli plan yaptığını da kanıtlamaz.' },
  { title: 'Uzak görevlerde daha büyük kazanç gösterilemedi', text: 'Kazancın hedef uzaklaştıkça büyüdüğü varsayımı nihai testte desteklenmedi.' },
  { title: 'İkinci dönem keşif niteliğinde', text: 'RL kullanmayan seçiciyle karşılaştırma seçim kümesinde yapıldı; bağımsız bir kümede sınanmadı.' },
  { title: 'Daha güçlü sıralayıcı kurulmadı', text: 'Önceden yazılan koşul sağlanmadığı için eğitilmedi. Sıralayıcı güçlenince RL’nin katkısının değişip değişmediği bilinmiyor.' },
  { title: 'Test hedeflerinin bir kısmı eski testlerde de vardı', text: 'Başlangıç–hedef çiftleri yeniydi ve bu hedefler hiçbir modelin eğitiminde kullanılmadı, ama tamamen yeni sayılmazlar.' },
];

export const REPORTS: { group: string; items: { title: string; file: string; english?: string }[] }[] = [
  { group: 'Buradan başla', items: [
    { title: 'Proje özeti', file: OVERVIEW, english: 'docs/overview.md' },
    { title: 'Okuma rehberi: bütün belgeler', file: GUIDE, english: 'docs/README.md' },
  ] },
  { group: 'Bilgi maliyetli ajan', items: [
    { title: 'Türkçe veri hattı', file: GRAPH },
    { title: 'Mesafe modelleri', file: 'docs/1-bilgi-maliyetli/asama4-kapi.md' },
    { title: 'Bilgi maliyetli RL ajanı', file: COST },
  ] },
  { group: 'Navigasyon', items: [
    { title: 'Deney protokolü', file: 'docs/2-navigasyon-v1/navigasyon-protokolu.md' },
    { title: 'Sıralayıcılar ve RL kararı', file: DECISION },
    { title: 'Nihai test', file: FINAL, english: 'docs/2-navigasyon-v1/navigasyon-ppo-nihai-test.en.md' },
    { title: 'Ajan oyunlarda ne yapıyor?', file: BEHAVIOUR, english: 'docs/2-navigasyon-v1/navigasyon-v1-ajan-davranisi.en.md' },
  ] },
  { group: 'İkinci dönem', items: [
    { title: 'Ön kayıt', file: 'docs/3-ikinci-nesil/navigasyon-v2-onkayit.md' },
    { title: 'Karar raporu', file: SECOND, english: 'docs/3-ikinci-nesil/navigasyon-v2-karar.en.md' },
    { title: 'Bütün ajanların oyun sonuçları', file: 'docs/3-ikinci-nesil/ikinci-nesil-oyun-sonuclari.md', english: 'docs/3-ikinci-nesil/ikinci-nesil-oyun-sonuclari.en.md' },
  ] },
];

/** Where the numbers above stand in the reports. */
export const SOURCES: Source[] = [
  { file: OVERVIEW, quotes: ['geri dönüş yok, en fazla 100 tık', '29.178 maddelik bir alt grafa geçildi (1 Ekim 2026 dökümü)', '20.000 yeni çiftte RL',
    'c = 0,02\'de 1,43 ± 0,20, c = 0,03\'te 1,67 ± 0,21 tık', 'nihai test (12.000 görev)', '**SPL\'de +0,060 [+0,054, +0,067]**', '**başarıda +3,4 puan**',
    '(fark +0,0014 [−0,0061, +0,0088])', '(+1,94 puan)', '3.200 seçim görevinin en çok 1.228\'inde'] },
  { file: GRAPH, quotes: ['701.619 madde, 55,2 milyon link', 'En çok okunan 30.000 madde', '**29.178 madde, 1.660.743 link** (madde başına ortalama 56,9, medyan 36 çıkan link)',
    'Görüntülenme dönemi: Eylül 2026'] },
  { file: BEHAVIOUR, quotes: ['%81,33', 'N4 aynı görevlerde %77,98 kazanıyor', '| En kısa yol | %31,56 | %26,56 |', '| En fazla 1 fazla tık | %49,84 | %44,45 |',
    '**1.800 kaybedilmiş PPO oyunu**', '%81,94', '**%91,93\'ünde**', 'ilk 10 aday içinde'] },
];
