// Credit for the article text, as its licence asks: a link to the original (with its authors and history) and to the licence.
export const LICENCE_URL = 'https://creativecommons.org/licenses/by-sa/4.0/deed.tr';

/** The Bilge licence asks public applications that use the model for this notice and link. */
export const BILGE_URL = 'https://bilge.gov.tr/license';

export function wikipediaUrl(title: string): string {
  return `https://tr.wikipedia.org/wiki/${encodeURIComponent(title.replaceAll(' ', '_'))}`;
}
