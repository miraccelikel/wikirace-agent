"""Türkçe Vikipedi'nin aylık görüntülenme sayıları (3. aşama, 2. madde).

Kaynak, Wikimedia'nın "pageview complete" aylık dosyasıdır (bütün vikiler, ~6 GB).
Dosya satırları viki koduna göre alfabetik sıralı olduğu için tr.wikipedia
satırları bitişik ~35 MB'lık bir aralıktadır; dosyanın tamamı yerine yalnızca bu
aralık indirilir:

1. bzip2 her bloğu 48 bitlik sabit bir işaretle (0x314159265359) başlatır.
   Dosyanın herhangi bir yerinden alınan bir parçada bu işaret bit düzeyinde
   aranır, parça işarete hizalanıp başına "BZh9" eklenerek bağımsız bir akış
   gibi çözülür ve ilk tam satırın viki kodu okunur.
2. Bu okuma ile tr.wikipedia aralığının başı ve sonu ikili aramayla bulunur.
3. Yalnızca o aralık indirilir, çözülür ve sayfa başına görüntülenmeler toplanır.

Dönem, sonuçların tekrarlanabilir olması için dökümden önceki aya sabitlenir.
Sonuç Wikimedia'nın en çok okunan 1000 madde listesiyle (REST API) doğrulanır.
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

MONTH = "2026-09"  # döküm (2026-10-01) öncesindeki tam ay
WIKI = "tr.wikipedia"
# Ana sunucu yavaşsa resmî aynalardan biri verilebilir,
# ör. WIKIRACE_OTHER_MIRROR=https://ftp.acc.umu.se/mirror/wikimedia.org/other
OTHER_BASE_URL = os.environ.get("WIKIRACE_OTHER_MIRROR", "https://dumps.wikimedia.org/other").rstrip("/")
OUT_PATH = RAW_DIR / "pageviews" / f"pageviews-{MONTH.replace('-', '')}-user-{WIKI}.tsv.gz"

BLOCK_MAGIC = 0x314159265359
PROBE_BYTES = 1_000_000  # bir bzip2 bloğu sıkıştırılmış hâlde bundan küçüktür
CHUNK_BYTES = 4_000_000
TOP_API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/{wiki}/all-access/{year}/{month}/all-days"


def monthly_url(month: str = MONTH) -> str:
    year, mm = month.split("-")
    return f"{OTHER_BASE_URL}/pageview_complete/monthly/{year}/{month}/pageviews-{year}{mm}-user.bz2"


def block_offsets(data: bytes) -> list[int]:
    """data içinde bzip2 blok işaretinin bütün bit konumları (sıralı).

    İşaret bayt sınırına denk gelmeyebilir; 8 olası kaydırmanın her biri için
    işaretin tam belirli orta 5 baytı aranır, kenar baytları maskeyle doğrulanır.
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
    """data'yı bit. konumdan başlayacak şekilde bayt sınırına kaydırır."""
    start, shift = divmod(bit, 8)
    if shift == 0:
        return data[start:]
    a = np.frombuffer(data, dtype=np.uint8)[start:].astype(np.uint16)
    return (((a[:-1] << shift) | (a[1:] >> (8 - shift))) & 0xFF).astype(np.uint8).tobytes()


def decode_from_middle(data: bytes) -> tuple[str, int]:
    """Dosyanın ortasından alınmış bir parçadaki tam blokları çözer.

    (metin, kullanılan blok işaretinin bit konumu) döndürür. Sıkıştırılmış
    veride işaret rastlantısal olarak da geçebilir; çözülemeyen aday atlanır.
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
        """[start, end) bayt aralığı; bağlantı koparsa kaldığı yerden sürdürür."""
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
        """offset'ten sonraki ilk tam satırın viki kodu."""
        text, _ = decode_from_middle(self.read(offset, min(offset + PROBE_BYTES, self.size)))
        lines = text.split("\n")
        return lines[1].split(" ", 1)[0] if len(lines) > 2 else ""


def find_region(reader: RangeReader, wiki: str = WIKI) -> tuple[int, int]:
    """wiki satırlarını kapsayan bayt aralığı [başlangıç, bitiş)."""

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
    """wiki satırları (başlık, sayfa_no, erişim_türü, aylık_toplam).

    Satır biçimi: viki_kodu başlık sayfa_no erişim_türü aylık_toplam günlük_sayılar.
    Sayfa numarası, istenen başlığın değil sunulan sayfanındır: bir yönlendirmenin
    görüntülenmeleri hedef maddenin numarasıyla yazılır; var olmayan sayfalarda "null"dır.
    Aralığın wiki'nin öncesinden başlayıp sonrasında bittiğini göstermek için wiki
    dışı satır sayıları da döner.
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
    lines = text.decode("utf-8", errors="replace").split("\n")[1:-1]  # uçlar blok sınırında yarım kalabilir
    rows, before, after = wiki_lines(lines, wiki)
    if not before or not after:
        raise RuntimeError("Aralık wiki satırlarının tamamını kapsamıyor; PROBE_BYTES büyütülmeli")
    print(f"{len(rows)} satır ({time.perf_counter() - started:.0f} sn)", flush=True)
    return rows


def top_from_api(month: str = MONTH, wiki: str = WIKI) -> list[tuple[str, int]]:
    """Wikimedia'nın o ay için yayımladığı en çok okunan 1000 sayfa (insan kullanıcılar)."""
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
    """Sunulan sayfa no -> aylık görüntülenme; yönlendirmeler üzerinden gelenler dahil."""
    views: dict[int, int] = defaultdict(int)
    for _, page_id, _, count in read_rows(path):
        if page_id != "null":
            views[int(page_id)] += count
    return dict(views)


def views_by_title(path: Path = OUT_PATH) -> dict[str, int]:
    """İstenen başlık -> aylık görüntülenme (Wikimedia'nın yayımladığı listelerle aynı tanım)."""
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

    # Doğrulama: başlık başına sayılar Wikimedia'nın en çok okunan 1000 sayfa listesiyle aynı olmalı
    by_title = views_by_title()
    top = top_from_api()
    exact = sum(by_title.get(title) == count for title, count in top)
    print(f"Wikimedia en çok okunan {len(top)} sayfa: {exact} tanesi birebir aynı")
    for title, count in top[:5]:
        print(f"  {title}: API {count:,}, bizim {by_title.get(title, 0):,}")
    print(f"Sayfa başına: {len(views_by_page())} sayfa")


if __name__ == "__main__":
    main()
