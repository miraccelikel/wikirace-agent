// Tasks offered on the opening screen: selection tasks between widely known pages, picked by hand from those whose
// start and target both have many incoming links. A few of them are drawn at random on every visit.
import type { Group, Task } from './data/types';

export const STARTER_POOL: Record<Group, number[]> = {
  '2': [52, 108, 208, 420, 480, 596, 604, 808, 828, 932, 1180, 1332, 1584, 1644, 1648, 1788, 1820, 1852, 2032, 2224, 2332, 2504,
    2508, 2592, 2696, 2760, 2908, 2912, 2968, 2972, 2984, 3028, 3032],
  '3': [345, 357, 505, 561, 597, 605, 757, 769, 833, 905, 1233, 1265, 1425, 1513, 1605, 1881, 1889, 2085, 2213, 2405, 2425, 2473, 2593,
    2969, 3029, 3053],
  '4': [26, 282, 370, 462, 598, 630, 690, 758, 802, 810, 1298, 1454, 1522, 1770, 2334, 2426, 2510, 2814, 2970, 3054],
  '5+': [359, 371, 935, 1571, 2047, 2619],
};

/** How many tasks of each distance are shown together. */
export const STARTER_MIX: [Group, number][] = [['2', 3], ['3', 2], ['4', 2], ['5+', 1]];

export function drawStarters(tasks: Task[], random: () => number = Math.random): Task[] {
  return STARTER_MIX.flatMap(([group, count]) => {
    const left = [...STARTER_POOL[group]];
    return Array.from({ length: count }, () => tasks[left.splice(Math.floor(random() * left.length), 1)[0]]);
  });
}

/** A shuffled copy, so that a list opens in another order on every visit. */
export function shuffle<T>(items: readonly T[], random: () => number = Math.random): T[] {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/** Pages about sex, violence or drugs. Their tasks stay in the list and in the search, but at its end. */
const LATE_PATTERN = new RegExp(['(^| )porn', 'cinsel', 'seks', 'erot', 'fetişi', 'penis', 'vajin', 'klitor', 'koital', 'penetrasyon', 'lgbt', 'katliam',
  'cinayet', 'soykırım', 'saldırı', 'suikast', 'terör', 'operasyon'].join('|'));
const LATE_TITLES = new Set(['Shemale', 'Twink', 'Trans erkek', 'Kural 34', 'Şişme bebek', 'Köpek pozisyonu', 'Meme gelişimi', 'Göğüs', 'Testis', 'Prepüs',
  'Kasık kılı', 'Anal vibratör', 'Erojen bölge', 'Kırmızı ışık bölgesi', 'Fuhuş', 'Çıplak fotoğrafçılık', 'Çıplak parti', 'Nudizm', 'Ecchi', 'Yaoi', 'Sadomazoşizm',
  'Hâkimiyet ve teslimiyet', 'Lubunca', 'Bang Bros', 'Fake Taxi', 'Celeb Jihad', 'Piper Perri', 'Alexis Texas', 'Sara Jay', 'Riley Reid', 'Mia Khalifa',
  'Johnny Sins', 'Foxy Di', 'Aidra Fox', 'Rocco Siffredi', 'Reagan Foxx', 'Natasha Nice', 'Dana Vespoli', 'Anikka Albrite', 'Kayden Kross', 'Chanel Preston',
  'Ron Jeremy', 'Rosa Caracciolo', 'Şahin K', 'Piledriver', 'Deep web', 'Amfetamin', 'Ekstazi', 'Psilosibin', 'Irkçılık', 'Kölelik', 'Dolunay Katilleri',
  'Zodiac (seri katil)', 'Cemil Bayık', 'Joseph Goebbels', 'SS-Obergruppenführer', 'Asarak idam', 'Türkiye-DHKP-C çatışması',
  'Irak ve Şam İslam Devleti - Türkiye Vilayeti']);

export function comesLate(title: string): boolean {
  return LATE_TITLES.has(title) || LATE_PATTERN.test(title.toLocaleLowerCase('tr-TR'));
}

/** All tasks in a fresh random order, those with a page that comes late at the end. */
export function taskOrder(tasks: Task[], titles: string[], random: () => number = Math.random): { order: Task[]; early: number } {
  const late = (t: Task) => comesLate(titles[t.start]) || comesLate(titles[t.target]);
  const early = shuffle(tasks.filter((t) => !late(t)), random);
  return { order: [...early, ...shuffle(tasks.filter(late), random)], early: early.length };
}
