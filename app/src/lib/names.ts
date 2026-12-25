// Display names. Code names (n4, a0, a1, B, C, D, G, R0, H1 ...) never reach the screen.
import type { Reason, RunId } from './data/types';

export type Family = 'ranker' | 'supervised' | 'extra_label' | 'tree' | 'dagger' | 'ppo';

export const FAMILY_NAMES: Record<Family, string> = {
  ranker: 'Sıralayıcıya uyan ajan',
  supervised: 'Denetimli seçici',
  extra_label: 'Ek etiketli seçici',
  tree: 'Taklit ağacı',
  dagger: 'DAgger seçicisi',
  ppo: 'PPO ajanı',
};

export const RUNS: Record<RunId, { family: Family; seed: number | null }> = {
  n4: { family: 'ranker', seed: null },
  b: { family: 'supervised', seed: null },
  ppo0: { family: 'ppo', seed: 0 },
  ppo1: { family: 'ppo', seed: 1 },
  ppo2: { family: 'ppo', seed: 2 },
  bp: { family: 'extra_label', seed: null },
  c0: { family: 'tree', seed: 0 },
  c1: { family: 'tree', seed: 1 },
  c2: { family: 'tree', seed: 2 },
  g: { family: 'dagger', seed: null },
};

export function runName(run: RunId): string {
  const { family, seed } = RUNS[run];
  return seed === null ? FAMILY_NAMES[family] : `${FAMILY_NAMES[family]} · tohum ${seed}`;
}

/** Name of a line on the map. */
export const lineName = (id: RunId | 'best'): string => (id === 'best' ? 'En kısa yol' : runName(id));

/** Name of several runs of one agent together: "PPO ajanı · tohum 0, 1, 2". */
export function runsName(runs: RunId[]): string {
  if (runs.length === 1) return runName(runs[0]);
  return `${FAMILY_NAMES[RUNS[runs[0]].family]} · tohum ${runs.map((r) => RUNS[r].seed).join(', ')}`;
}

export const RANKER = 'Sıralayıcı';
export const PROPOSALS = { ranker: 'Sıralayıcının önerisi', bilge: "Bilge'nin önerisi" } as const;

export const REASON_NAMES: Record<Reason, string> = {
  reached: 'Hedefe ulaştı',
  budget: 'Başarısız: 100 tıkta ulaşamadı',
  dead_end: 'Başarısız: çıkmaz sayfada kaldı',
  no_options: 'Başarısız: başlangıçta bağlantı yok',
};

/** Where a graph link that is not in the visible text comes from (OTHER_KINDS in src/wikirace/export/content.py). */
export const OTHER_KIND_NAMES = ['Diğer bağlantılar', 'Şablon', 'Tablo', 'Kaynakça', 'Görsel açıklaması'] as const;

export const SET_NAMES = { selection: 'Seçim kümesi', final_test: 'Nihai test' } as const;

export function formatNumber(x: number, digits = 2): string {
  return x.toLocaleString('tr-TR', { minimumFractionDigits: digits, maximumFractionDigits: digits });
}
