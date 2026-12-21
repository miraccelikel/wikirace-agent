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

export function httpFetcher(base: string): Fetcher {
  return async (path) => {
    const res = await fetch(base + path);
    if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
    return new Uint8Array(await res.arrayBuffer());
  };
}

export async function readJson<T>(fetcher: Fetcher, path: string): Promise<T> {
  return JSON.parse(new TextDecoder().decode(await gunzip(await fetcher(path)))) as T;
}
