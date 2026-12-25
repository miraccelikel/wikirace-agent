const LETTERS: Record<string, string> = { ı: 'i', ø: 'o', đ: 'd', ł: 'l', ß: 'ss', æ: 'ae', œ: 'oe', '’': "'", '‘': "'" };

/** Text as the search compares it: no case, no accents, no Turkish letters, so "ataturk" and "IZMIR" find their pages. */
export function fold(s: string): string {
  return s.toLocaleLowerCase('tr-TR').normalize('NFD').replace(/\p{M}/gu, '').replace(/[ıøđłßæœ’‘]/g, (c) => LETTERS[c]);
}
