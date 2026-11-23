"""Monthly pageview counts of the Turkish Wikipedia (Phase 3, item 2).

The source is Wikimedia's monthly "pageview complete" file (all wikis, ~6 GB). Its lines
are sorted alphabetically by wiki code, so the tr.wikipedia lines sit in one contiguous
range of ~35 MB; only that range is downloaded instead of the whole file:

1. bzip2 starts every block with a fixed 48-bit magic number (0x314159265359).
   In a chunk taken from anywhere in the file this magic is searched for at bit level;
   the chunk is aligned to it and prefixed with "BZh9" so that it decompresses as an
   independent stream, and the wiki code of the first complete line is read.
2. With this read, the start and the end of the tr.wikipedia range are found by binary search.
3. Only that range is downloaded and decompressed, and views are summed per page.

The period is fixed to the month before the dump so that results are reproducible.
The result is validated against Wikimedia's list of the 1000 most read articles (REST API).
"""
import bz2
import gzip
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import requests

from data.download import USER_AGENT
from paths import RAW_DIR

MONTH = "2026-09"  # the full month before the dump (2026-10-01)
WIKI = "tr.wikipedia"
# If the main server is slow, one of the official mirrors can be given,
# e.g. WIKIRACE_OTHER_MIRROR=https://ftp.acc.umu.se/mirror/wikimedia.org/other
OTHER_BASE_URL = os.environ.get("WIKIRACE_OTHER_MIRROR", "https://dumps.wikimedia.org/other").rstrip("/")
OUT_PATH = RAW_DIR / "pageviews" / f"pageviews-{MONTH.replace('-', '')}-user-{WIKI}.tsv.gz"

BLOCK_MAGIC = 0x314159265359
PROBE_BYTES = 1_000_000  # a compressed bzip2 block is smaller than this
CHUNK_BYTES = 4_000_000
TOP_API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/{wiki}/all-access/{year}/{month}/all-days"


def monthly_url(month: str = MONTH) -> str:
    year, mm = month.split("-")
    return f"{OTHER_BASE_URL}/pageview_complete/monthly/{year}/{month}/pageviews-{year}{mm}-user.bz2"


def block_offsets(data: bytes) -> list[int]:
    """All bit positions of the bzip2 block magic in data (sorted).

    The magic may not fall on a byte boundary; for each of the 8 possible shifts the
    fully determined middle 5 bytes of the magic are searched for and the edge bytes
    are checked with a mask.
    """
    found = []
    for shift in range(8):
        pattern = (BLOCK_MAGIC << (8 - shift)).to_bytes(7, "big")
        first_mask, last_mask = 0xFF >> shift, (0xFF << (8 - shift)) & 0xFF
        middle = pattern[1:6]
        i = data.find(middle, 1)
        while i != -1 and i + 5 < len(data):
            if (data[i - 1] & first_mask == pattern[0] & first_mask
                    and data[i + 5] & last_mask == pattern[6] & last_mask):
                found.append((i - 1) * 8 + shift)
            i = data.find(middle, i + 1)
    return sorted(found)


def align(data: bytes, bit: int) -> bytes:
    """Shifts data onto a byte boundary so that it starts at bit position `bit`."""
    start, shift = divmod(bit, 8)
    if shift == 0:
        return data[start:]
    a = np.frombuffer(data, dtype=np.uint8)[start:].astype(np.uint16)
    return (((a[:-1] << shift) | (a[1:] >> (8 - shift))) & 0xFF).astype(np.uint8).tobytes()


def decode_from_middle(data: bytes) -> tuple[str, int]:
    """Decompresses the complete blocks in a chunk taken from the middle of the file.

    Returns (text, bit position of the block magic used). The magic can also occur by
    chance in compressed data; candidates that fail to decompress are skipped.
    """
    for bit in block_offsets(data):
        try:
            text = bz2.BZ2Decompressor().decompress(b"BZh9" + align(data, bit))
        except OSError:
            continue
        return text.decode("utf-8", errors="replace"), bit
    return "", -1


class RangeReader:
    def __init__(self, url: str):
        self.url = url
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.size = int(self.session.head(url, timeout=(10, 60), allow_redirects=True).headers["Content-Length"])

    def read(self, start: int, end: int, retries: int = 10) -> bytes:
        """Byte range [start, end); resumes where it left off if the connection drops."""
        parts, position = [], start
        for attempt in range(retries):
            try:
                headers = {"Range": f"bytes={position}-{end - 1}"}
                with self.session.get(self.url, headers=headers, stream=True, timeout=(10, 60)) as response:
                    response.raise_for_status()
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        parts.append(chunk)
                        position += len(chunk)
                if position >= end:
                    return b"".join(parts)[: end - start]
            except requests.exceptions.RequestException:
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** min(attempt, 4))
        raise IOError(f"Aralık indirilemedi: {start}-{end}")

    def first_wiki(self, offset: int) -> str:
        """Wiki code of the first complete line after offset."""
        text, _ = decode_from_middle(self.read(offset, min(offset + PROBE_BYTES, self.size)))
        lines = text.split("\n")
        return lines[1].split(" ", 1)[0] if len(lines) > 2 else ""


def find_region(reader: RangeReader, wiki: str = WIKI) -> tuple[int, int]:
    """Byte range [start, end) that covers the lines of wiki."""

    def last_offset_where(condition) -> int:
        lo, hi = 0, reader.size - PROBE_BYTES
        while hi - lo > PROBE_BYTES:
            mid = (lo + hi) // 2
            if condition(reader.first_wiki(mid)):
                lo = mid
            else:
                hi = mid
        return lo

    start = last_offset_where(lambda code: code < wiki)
    end = last_offset_where(lambda code: code <= wiki) + 2 * PROBE_BYTES
    return start, min(end, reader.size)


def wiki_lines(lines, wiki: str = WIKI) -> tuple[list[tuple[str, str, str, int]], int, int]:
    """Lines of wiki as (title, page_id, access_type, monthly_total).

    Line format: wiki_code title page_id access_type monthly_total daily_counts.
    The page id belongs to the served page, not to the requested title: views of a
    redirect are recorded under the target article's id; for non-existent pages it is "null".
    Counts of lines outside wiki are returned too, to show that the range starts before
    and ends after the wiki.
    """
    rows, before, after = [], 0, 0
    for line in lines:
        code, _, rest = line.partition(" ")
        if code != wiki:
            if code < wiki:
                before += 1
            else:
                after += 1
            continue
        fields = rest.split(" ")
        if len(fields) >= 4:
            rows.append((fields[0], fields[1], fields[2], int(fields[3])))
    return rows, before, after


def extract(month: str = MONTH, wiki: str = WIKI) -> list[tuple[str, str, str, int]]:
    reader = RangeReader(monthly_url(month))
    started = time.perf_counter()
    start, end = find_region(reader, wiki)
    print(f"{wiki} aralığı: {start / 1e9:.3f}–{end / 1e9:.3f} GB ({(end - start) / 1e6:.1f} MB), "
          f"{time.perf_counter() - started:.0f} sn", flush=True)

    data = bytearray()
    for chunk_start in range(start, end, CHUNK_BYTES):
        data += reader.read(chunk_start, min(chunk_start + CHUNK_BYTES, end))
        print(f"  indirildi: {len(data) / 1e6:.0f} / {(end - start) / 1e6:.0f} MB", flush=True)

    first_block = block_offsets(bytes(data[:PROBE_BYTES]))[0]
    text = bz2.BZ2Decompressor().decompress(b"BZh9" + align(bytes(data), first_block))
    lines = text.decode("utf-8", errors="replace").split("\n")[1:-1]  # the ends may be cut mid-line at block boundaries
    rows, before, after = wiki_lines(lines, wiki)
    if not before or not after:
        raise RuntimeError("Aralık wiki satırlarının tamamını kapsamıyor; PROBE_BYTES büyütülmeli")
    print(f"{len(rows)} satır ({time.perf_counter() - started:.0f} sn)", flush=True)
    return rows


def top_from_api(month: str = MONTH, wiki: str = WIKI) -> list[tuple[str, int]]:
    """The 1000 most read pages Wikimedia published for that month (human users)."""
    year, mm = month.split("-")
    url = TOP_API.format(wiki=wiki, year=year, month=mm)
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=(10, 60))
    response.raise_for_status()
    return [(a["article"], a["views"]) for a in response.json()["items"][0]["articles"]]


def save(rows: list[tuple[str, str, str, int]], path: Path = OUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(f"# {WIKI} {MONTH} insan kullanıcı görüntülenmeleri (pageview complete)\n")
        f.write("# FORMAT: başlık\tsunulan_sayfa_no\terişim_türü\taylık_toplam\n")
        for title, page_id, access, count in rows:
            f.write(f"{title}\t{page_id}\t{access}\t{count}\n")


def read_rows(path: Path = OUT_PATH) -> Iterator[tuple[str, str, str, int]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                title, page_id, access, count = line.rstrip("\n").split("\t")
                yield title, page_id, access, int(count)


def views_by_page(path: Path = OUT_PATH) -> dict[int, int]:
    """Served page id -> monthly views, including views through redirects."""
    views: dict[int, int] = defaultdict(int)
    for _, page_id, _, count in read_rows(path):
        if page_id != "null":
            views[int(page_id)] += count
    return dict(views)


def views_by_title(path: Path = OUT_PATH) -> dict[str, int]:
    """Requested title -> monthly views (the same definition as Wikimedia's published lists)."""
    views: dict[str, int] = defaultdict(int)
    for title, _, _, count in read_rows(path):
        views[title] += count
    return dict(views)


def main() -> None:
    if OUT_PATH.exists():
        print(f"Zaten mevcut: {OUT_PATH}")
    else:
        save(extract())
        print(f"Yazıldı: {OUT_PATH}")

    # Validation: per-title counts must match Wikimedia's list of the 1000 most read pages
    by_title = views_by_title()
    top = top_from_api()
    exact = sum(by_title.get(title) == count for title, count in top)
    print(f"Wikimedia en çok okunan {len(top)} sayfa: {exact} tanesi birebir aynı")
    for title, count in top[:5]:
        print(f"  {title}: API {count:,}, bizim {by_title.get(title, 0):,}")
    print(f"Sayfa başına: {len(views_by_page())} sayfa")


if __name__ == "__main__":
    main()
