// Fetching gzipped data files. A server may already have decoded the gzip (Content-Encoding), so the gzip magic
// bytes decide whether to decompress.

export function isGzip(bytes: Uint8Array): boolean {
  return bytes.length > 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
}

export async function gunzip(bytes: Uint8Array): Promise<Uint8Array> {
  if (!isGzip(bytes)) return bytes;
  const stream = new Blob([bytes as BlobPart]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export type Fetcher = (path: string) => Promise<Uint8Array>;

/** Waits before the second and the third try of a download that failed. */
export const RETRY_MS = [300, 900];
const TIMEOUT_MS = 60_000; // a stalled download fails instead of hanging for ever

/** Downloads a data file; a lost connection or a server error is tried again, a missing file is not. */
export function httpFetcher(base: string): Fetcher {
  return async (path) => {
    for (let attempt = 0; ; attempt++) {
      let lasting = false;
      try {
        const res = await fetch(base + path, { signal: AbortSignal.timeout(TIMEOUT_MS) });
        // A development server answers a missing file with the app's own page.
        const page = res.headers.get('content-type')?.startsWith('text/html') ?? false;
        lasting = page || (res.status >= 400 && res.status < 500);
        if (!res.ok || page) throw new Error(`${path}: ${page ? 'not a data file' : `HTTP ${res.status}`}`);
        return new Uint8Array(await res.arrayBuffer());
      } catch (e) {
        if (lasting || attempt >= RETRY_MS.length) throw e;
        await new Promise((done) => setTimeout(done, RETRY_MS[attempt]));
      }
    }
  };
}

export async function readJson<T>(fetcher: Fetcher, path: string): Promise<T> {
  return JSON.parse(new TextDecoder().decode(await gunzip(await fetcher(path)))) as T;
}
